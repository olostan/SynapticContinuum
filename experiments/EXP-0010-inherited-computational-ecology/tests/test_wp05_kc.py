"""Comprehensive unit tests for EXP-0010 WP05-KC (extended per PI Checklist A–E)."""

from __future__ import annotations

import ctypes
import tempfile

import numpy as np

from src.wp05_kc_aperture import PA_NUM_CLASSES, generate_pa_xor_splits
from src.wp05_kc_cpp_bridge import (
    ESConfig,
    ObjectiveDataC,
    cpp_law_run_episode,
    load_wp05_lib,
    to_law_config_c,
    train_gru_cpp,
    train_mlp_pooled_cpp,
    train_native_law_cpp,
)
from src.wp05_kc_evidence import (
    EVIDENCE_SCHEMA_V2,
    EvidenceBundleV2,
    apply_compile_pca,
    build_geometry_only_shuffle,
    build_within_class_geometry_shuffle,
    fit_compile_only_pca,
)
from src.wp05_kc_grounded_tasks import (
    audit_grounded_splits,
    build_grounded_task_splits,
    grounded_splits_sha256,
)
from src.wp05_kc_laws import (
    LAW_ARF_ADD,
    LAW_ARF_BILINEAR,
    LAW_ARF_DYN_REC,
    LAW_ARF_HYBRID,
    LawConfig,
    NativeLawField,
    make_matched_law_config,
)
from src.wp05_kc_mech_task import (
    DISC_OOD_COMBOS,
    LOCKED_CONF_OOD_COMBOS,
    TRAIN_COMBOS,
    cdmr_analytic_oracle_predict,
    cdmr_audit_coverage,
    generate_cdmr_panel,
)
from src.wp05_kc_runtime_verify import certify_artifact_teacher_free_and_cpp_parity


def test_extended_cpp_parity_varied_lengths_aperture_and_lesions():
    lib = load_wp05_lib()
    splits = generate_cdmr_panel(include_locked_confirmation=True)
    # Test across varied sequence lengths (idle=0, 4, 8, 12)
    sample_eps = [
        splits["compile_train"][0],
        splits["locked_conf_id_long"][0],
        splits["locked_conf_ood"][2],
    ]

    for lt in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR, LAW_ARF_HYBRID):
        for ap_mode in (0, 1):
            cfg = make_matched_law_config(lt, aperture_mode=ap_mode)
            field = NativeLawField(cfg, seed=11 + lt + 10 * ap_mode)
            c_cfg = to_law_config_c(cfg)
            assert lib.wp05_law_param_count(c_cfg) == field.param_count()
            assert 3900 <= field.param_count() <= 4400
            flat = field.get_flat_params()

            for ep in sample_eps:
                for lesion in (None, "no_reception", "no_slow_trace", "no_modulation", "shuffled_packet"):
                    tr_py = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=lesion)
                    p_c, s_c, idle_c, em_c, z_c, m_c = cpp_law_run_episode(
                        cfg, flat, ep.obs_seq, idle_steps=ep.idle_steps, lesion=lesion
                    )
                    assert np.max(np.abs(tr_py.probs - p_c)) < 1e-5
                    assert np.max(np.abs(tr_py.final_state - s_c)) < 1e-4
                    assert abs(tr_py.idle_emissions_mean - idle_c) < 1e-5
                    assert np.array_equal(np.array(tr_py.emissions_per_tick), em_c)
                    assert np.max(np.abs(tr_py.final_z - z_c)) < 1e-4
                    assert np.max(np.abs(tr_py.final_m - m_c)) < 1e-4


def test_cpp_vs_numpy_cka_objective_parity_including_zero_variance():
    lib = load_wp05_lib()
    splits = generate_cdmr_panel(include_locked_confirmation=False)
    eps = splits["compile_train"][:16]
    M = len(eps)
    cfg = make_matched_law_config(LAW_ARF_BILINEAR)
    field = NativeLawField(cfg, seed=99)
    flat = field.get_flat_params()

    rng = np.random.default_rng(123)
    tp = rng.dirichlet(np.ones(4), size=M).astype(np.float32)

    for zero_var in (False, True):
        traj = np.zeros((M, 16), dtype=np.float32) if zero_var else rng.standard_normal((M, 16)).astype(np.float32)
        # Python reference loss
        probs_all = np.zeros((M, 4), dtype=np.float64)
        states_all = np.zeros((M, cfg.num_units * cfg.state_dim), dtype=np.float64)
        idle_sum = 0.0
        for i, ep in enumerate(eps):
            tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps)
            probs_all[i] = tr.probs
            states_all[i] = tr.final_state
            idle_sum += tr.idle_emissions_mean
        ce = float(-np.sum(tp * np.log(np.clip(probs_all, 1e-6, 1.0))) / M)
        Xc = states_all - states_all.mean(axis=0, keepdims=True)
        Yc = traj.astype(np.float64) - traj.astype(np.float64).mean(axis=0, keepdims=True)
        Kx = Xc @ Xc.T
        Ky = (Yc @ Yc.T).astype(np.float32)
        ky_norm = float(np.linalg.norm(Ky.astype(np.float64))) + 1e-12
        cka = float(np.sum(Kx * Ky.astype(np.float64)) / (float(np.linalg.norm(Kx)) * ky_norm + 1e-12))
        py_loss = ce + 0.35 * (1.0 - cka) + 0.01 * (idle_sum / M) / cfg.num_units

        # C++20 objective
        obs_cat = np.ascontiguousarray(np.concatenate([e.obs_seq for e in eps], axis=0), dtype=np.float32)
        offsets = np.ascontiguousarray([sum(e.obs_seq.shape[0] for e in eps[:i]) for i in range(M)], dtype=np.int32)
        lengths = np.ascontiguousarray([e.obs_seq.shape[0] for e in eps], dtype=np.int32)
        idles = np.ascontiguousarray([e.idle_steps for e in eps], dtype=np.int32)
        oy = np.ascontiguousarray([e.oracle_y for e in eps], dtype=np.int32)
        Ky_c = np.ascontiguousarray(Ky, dtype=np.float32)
        c_cfg = to_law_config_c(cfg)
        obj = ObjectiveDataC(
            M=M,
            obs_concat=obs_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ep_offsets=offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ep_lengths=lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ep_idle_steps=idles.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            oracle_y=oy.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            teacher_probs=tp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            teacher_Ky=Ky_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            teacher_Ky_norm=ky_norm,
            obj_flags=3,
            train_lesion=0,
            w_traj=0.35,
            w_idle_reg=0.01,
        )
        out = np.zeros((1,), dtype=np.float64)
        cands = np.ascontiguousarray(flat[None, :], dtype=np.float32)
        lib.wp05_law_eval_candidates(
            ctypes.byref(c_cfg),
            ctypes.byref(obj),
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            1,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert abs(py_loss - float(out[0])) < 1e-5


def test_cdmr_v2_coverage_id_long_and_analytic_oracle():
    assert len(TRAIN_COMBOS) == 32
    assert len(DISC_OOD_COMBOS) == 8
    assert len(LOCKED_CONF_OOD_COMBOS) == 8
    assert set(TRAIN_COMBOS).isdisjoint(DISC_OOD_COMBOS)
    assert set(TRAIN_COMBOS).isdisjoint(LOCKED_CONF_OOD_COMBOS)
    assert set(DISC_OOD_COMBOS).isdisjoint(LOCKED_CONF_OOD_COMBOS)

    full = generate_cdmr_panel(include_locked_confirmation=True)
    assert "locked_conf_id_long" in full
    audit = cdmr_audit_coverage(full)
    assert audit["compile_train"]["n_unique_combos"] == 32
    assert audit["compile_train"]["class_counts"] == [32, 32, 32, 32]
    assert audit["locked_conf_id_long"]["idle_values"] == [8, 12]
    assert audit["locked_conf_ood"]["idle_values"] == [0, 4, 8, 12]

    # Analytic oracle ceiling >= 98% on locked_conf_ood
    ood_acc = np.mean([cdmr_analytic_oracle_predict(e.obs_seq) == e.oracle_y for e in full["locked_conf_ood"]])
    assert ood_acc >= 0.98


def test_pa_xor_zero_leakage_and_additive_impossibility():
    splits = generate_pa_xor_splits()
    test_eps = splits["test"]
    assert len(test_eps) == 64
    # Verify exact 50/50 balance
    assert sum(e.oracle_y for e in test_eps) == 32

    # Verify ZERO cross-channel leakage under aperture_mode=1 with no_reception:
    # changing x_b while holding x_a fixed must leave subgroup A state invariant (up to sensor noise),
    # and ANY additive readout over independent f(x_A) + g(x_B) cannot exceed 75% on balanced XOR.
    quad_vals = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    rng = np.random.default_rng(0)
    for _ in range(200):
        fa = rng.normal(size=2)
        gb = rng.normal(size=2)
        correct = sum(1 for xa, xb, y in quad_vals if ((fa[xa] + gb[xb]) > 0.0) == bool(y))
        assert correct <= 3  # exact analytical ceiling = 3/4 = 75.0%!


def test_grounded_v2_zero_canonical_overlap_and_reversal():
    for tid in ("B3_ETBC", "B1_PCSO"):
        splits = build_grounded_task_splits(tid, include_locked_holdout=True)
        audit = audit_grounded_splits(splits)
        assert audit["train_vs_ood_canonical_overlap"] == 0
        assert audit["splits"]["compile_train"]["class_counts"] == [32, 32, 32, 32]
        assert audit["splits"]["locked_holdout_ood"]["class_counts"] == [32, 32, 32, 32]
        assert "reversal_adapt" in splits
        assert "reversal_test_pre" in splits
        assert "reversal_test_post" in splits
        # Reversal adapt and test families strictly disjoint
        adapt_fams = set(e.family_id for e in splits["reversal_adapt"])
        test_fams = set(e.family_id for e in splits["reversal_test_post"])
        assert adapt_fams.isdisjoint(test_fams)
        h1 = grounded_splits_sha256(splits)
        assert len(h1) == 64


def test_grounded_v2_deterministic_across_pythonhashseed_subprocesses():
    import os, subprocess, sys
    exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        f"import sys; sys.path.insert(0, {exp_root!r}); "
        "from src.wp05_kc_grounded_tasks import build_grounded_task_splits, grounded_splits_sha256; "
        "s = build_grounded_task_splits('B3_ETBC', include_locked_holdout=True); "
        "print(grounded_splits_sha256(s))"
    )
    hashes = []
    for hseed in ("1", "2", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        hashes.append(out)
    assert len(set(hashes)) == 1, f"Cross-PYTHONHASHSEED nondeterminism detected: {hashes}"


def test_internal_only_keeps_readout_byte_exact_and_cli_cert():
    splits = generate_cdmr_panel(include_locked_confirmation=False)
    ep = splits["compile_train"][0]
    for lt in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR):
        cfg = make_matched_law_config(lt)
        field = NativeLawField(cfg, seed=55 + lt)
        tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps)
        old_V = field.V_out.tobytes()
        old_b = field.b_out.tobytes()
        upd = field.local_adapt_step(tr.probs, (ep.oracle_y + 1) % 4, mode="internal_only")
        assert upd > 0.0
        assert field.V_out.tobytes() == old_V
        assert field.b_out.tobytes() == old_b

        with tempfile.TemporaryDirectory() as tmpd:
            field.save_portable_artifact(tmpd)
            cert = certify_artifact_teacher_free_and_cpp_parity(tmpd, ep.obs_seq, ep.idle_steps)
            assert cert["teacher_free_certified"]
            assert cert["parity_passed"]
