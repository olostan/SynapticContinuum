"""Deterministic zero-model-compute unit tests for EXP-0010 WP04-KC."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from src.wp04_kc_compiler import (
    CompilerConfig,
    ConventionalGRUBaseline,
    compile_arf,
    evaluate_arf_on_episodes,
    evaluate_online_local_reversal,
)
from src.wp04_kc_evidence import (
    PortableEvidenceBundle,
    RawTeacherRecord,
    build_evidence_bundle,
    make_shuffled_teacher_bundle,
)
from src.wp04_kc_substrate import ARFConfig, AsynchronousReceptiveField
from src.wp04_kc_task import (
    ALL_COMBINATIONS,
    OOD_COMBINATIONS,
    TRAIN_COMBINATIONS,
    AnalyticFSMBaseline,
    build_counterfactual_pairs,
    build_hmcr_splits,
    dataset_sha256,
    is_reversed_rule_state,
    oracle_outcome,
)


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_hmcr_exact_class_balance_and_disjoint_ood():
    assert len(ALL_COMBINATIONS) == 24
    assert len(TRAIN_COMBINATIONS) == 16
    assert len(OOD_COMBINATIONS) == 8
    assert set(TRAIN_COMBINATIONS).isdisjoint(set(OOD_COMBINATIONS))

    all_counts = Counter(oracle_outcome(*c) for c in ALL_COMBINATIONS)
    train_counts = Counter(oracle_outcome(*c) for c in TRAIN_COMBINATIONS)
    ood_counts = Counter(oracle_outcome(*c) for c in OOD_COMBINATIONS)

    assert dict(all_counts) == {0: 6, 1: 6, 2: 6, 3: 6}
    assert dict(train_counts) == {0: 4, 1: 4, 2: 4, 3: 4}
    assert dict(ood_counts) == {0: 2, 1: 2, 2: 2, 3: 2}


def test_hmcr_splits_disjoint_families_and_deterministic_hash():
    s1 = build_hmcr_splits(sensory_seed=20261204)
    s2 = build_hmcr_splits(sensory_seed=20261204)
    assert dataset_sha256(s1) == dataset_sha256(s2)

    fams = {k: {ep.family_id for ep in eps} for k, eps in s1.items()}
    assert fams["compile_train"].isdisjoint(fams["dev_val"])
    assert fams["compile_train"].isdisjoint(fams["holdout_id"])
    assert fams["compile_train"].isdisjoint(fams["holdout_comp_ood"])
    assert fams["dev_val"].isdisjoint(fams["holdout_id"])
    assert fams["dev_val"].isdisjoint(fams["holdout_comp_ood"])
    assert fams["holdout_id"].isdisjoint(fams["holdout_comp_ood"])

    # Verify dev_val has ZERO OOD combinations (strict dev composition leakage guard)
    dev_combos = {(ep.d, ep.c, ep.r, ep.p) for ep in s1["dev_val"]}
    assert dev_combos.isdisjoint(set(OOD_COMBINATIONS))

    # Verify reversal adapt & test families are strictly disjoint from each other and all other splits
    assert fams["reversal_adapt"].isdisjoint(fams["reversal_test_post"])
    for other in ("compile_train", "dev_val", "holdout_id", "holdout_comp_ood"):
        assert fams["reversal_adapt"].isdisjoint(fams[other])
        assert fams["reversal_test_post"].isdisjoint(fams[other])

    # Verify unseen idle=8 only in holdout_comp_ood / holdout_id_long / holdout_ood_long
    assert all(ep.idle_steps in (0, 2, 4) for ep in s1["compile_train"])
    assert any(ep.idle_steps == 8 for ep in s1["holdout_comp_ood"])
    assert all(ep.idle_steps == 8 for ep in s1["holdout_id_long"])
    assert all(ep.idle_steps in (0, 4) for ep in s1["holdout_ood_short"])
    assert all(ep.idle_steps == 8 for ep in s1["holdout_ood_long"])


def test_counterfactual_pairs_are_minimal():
    splits = build_hmcr_splits()
    pairs = build_counterfactual_pairs(splits["compile_train"])
    assert len(pairs) > 50
    for ep_a, ep_b, factor in pairs:
        assert ep_a.family_id == ep_b.family_id
        assert ep_a.idle_steps == ep_b.idle_steps
        diffs = [
            int(ep_a.d != ep_b.d),
            int(ep_a.c != ep_b.c),
            int(ep_a.r != ep_b.r),
            int(ep_a.p != ep_b.p),
        ]
        assert sum(diffs) == 1
        assert factor in ("D", "C", "R", "P")
    factors_seen = {f for _, _, f in pairs}
    assert factors_seen == {"D", "C", "R", "P"}


def test_local_rule_reversal_affects_only_two_states():
    changed = 0
    unchanged = 0
    for d, c, r, p in ALL_COMBINATIONS:
        y0 = oracle_outcome(d, c, r, p, reversed_rule=False)
        y1 = oracle_outcome(d, c, r, p, reversed_rule=True)
        if is_reversed_rule_state(d, c, r, p):
            assert y0 != y1
            assert y1 == 2  # SILENT
            changed += 1
        else:
            assert y0 == y1
            unchanged += 1
    assert changed == 2
    assert unchanged == 22


def test_analytic_fsm_ceiling_100_percent():
    splits = build_hmcr_splits()
    fsm = AnalyticFSMBaseline()
    for sp_name in ("compile_train", "dev_val", "holdout_id", "holdout_id_long", "holdout_comp_ood", "reversal_adapt", "reversal_test_pre", "reversal_test_post"):
        for ep in splits[sp_name]:
            probs = fsm.predict_episode(
                np.array(ep.obs_seq, dtype=np.float32), reversed_rule=ep.reversed_rule
            )
            assert int(np.argmax(probs)) == ep.oracle_y


def test_arf_determinism_bounds_quiescence_and_local_adapt():
    cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8, top_k_receptive=4)
    arf = AsynchronousReceptiveField(cfg, seed=7)
    splits = build_hmcr_splits()
    ep = splits["compile_train"][0]
    obs = np.array(ep.obs_seq, dtype=np.float32)

    t1 = arf.run_episode(obs, idle_steps=ep.idle_steps)
    t2 = arf.run_episode(obs, idle_steps=ep.idle_steps)
    assert np.allclose(t1.probs, t2.probs, atol=0.0)
    assert np.max(np.abs(t1.pooled_states)) <= cfg.state_bound + 1e-5
    assert np.isclose(np.sum(t1.probs), 1.0, atol=1e-5)

    # Quiescence check: high threshold + zero input -> zero emissions
    arf_quiet = arf.clone()
    arf_quiet.thresh[:] = 2.0
    arf_quiet.reset_state()
    zero_obs = np.zeros((6, cfg.obs_dim), dtype=np.float32)
    tq = arf_quiet.run_episode(zero_obs, idle_steps=4)
    assert sum(tq.emissions_per_tick) == 0

    # Local three-factor adaptation modifies only local V_out, b_out, b_loc
    w_loc_before = arf.W_loc.copy()
    q_rec_before = arf.q_rec.copy()
    v_out_before = arf.V_out.copy()
    unorm = arf.local_adapt_step(ep.oracle_y, t1.probs)
    assert unorm > 0.0
    assert np.array_equal(arf.W_loc, w_loc_before)
    assert np.array_equal(arf.q_rec, q_rec_before)
    assert not np.array_equal(arf.V_out, v_out_before)


def test_portable_artifact_roundtrip_and_tamper_detection(tmp_path):
    cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8)
    arf = AsynchronousReceptiveField(cfg, seed=11)
    art_dir = str(tmp_path / "art")
    manifest = arf.save_portable_artifact(art_dir, metadata={"arm": "test"})
    assert manifest["weights_bytes"] < 100_000

    loaded, loaded_meta = AsynchronousReceptiveField.load_portable_artifact(art_dir)
    assert loaded_meta["weights_sha256"] == manifest["weights_sha256"]
    assert np.array_equal(arf.get_flat_params(), loaded.get_flat_params())

    # Tamper detection
    npz_path = os.path.join(art_dir, "arf_weights.npz")
    with open(npz_path, "ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        AsynchronousReceptiveField.load_portable_artifact(art_dir)


def test_evidence_bundle_and_shuffled_control_invariants(tmp_path):
    splits = build_hmcr_splits()
    eps = splits["compile_train"][:32]
    rng = np.random.default_rng(123)
    raw_recs = []
    for ep in eps:
        logits = rng.standard_normal(4).astype(np.float32)
        logits[ep.oracle_y] += 2.0
        ex = np.exp(logits - np.max(logits))
        probs = (ex / np.sum(ex)).astype(np.float32)
        raw_recs.append(
            RawTeacherRecord(
                episode_id=ep.episode_id,
                split=ep.split,
                family_id=ep.family_id,
                logits_4=logits,
                probs_4=probs,
                restricted_mass=0.98,
                global_top1_matches=True,
                teacher_pred=int(np.argmax(probs)),
                teacher_entropy=float(-np.sum(probs * np.log(probs + 1e-12))),
                teacher_correct=(int(np.argmax(probs)) == ep.oracle_y),
                raw_slice_states=rng.standard_normal((4, 32)).astype(np.float32),
                wall_ms=1.0,
            )
        )

    bundle = build_evidence_bundle(
        episodes=eps,
        raw_records=raw_recs,
        model_provenance={"alias": "synthetic_test"},
        depth_quantiles=(0.25, 0.50, 0.75, 0.90),
        resolved_layer_indices=[1, 2, 3, 4],
        ds_sha256="deadbeef",
        proj_dim=8,
    )
    bdir = str(tmp_path / "bundle")
    bundle.save(bdir)
    loaded = PortableEvidenceBundle.load(bdir)
    assert np.allclose(loaded.teacher_probs, bundle.teacher_probs)
    assert np.allclose(loaded.internal_traj, bundle.internal_traj)
    assert loaded.cf_pair_indices.shape[0] > 0

    shuf = make_shuffled_teacher_bundle(loaded, seed=99)
    # Exact marginal class distribution & sorted vector norms preserved
    assert np.allclose(loaded.teacher_probs.mean(axis=0), shuf.teacher_probs.mean(axis=0), atol=1e-6)
    orig_norms = np.sort(np.linalg.norm(loaded.internal_traj.reshape(len(eps), -1), axis=1))
    shuf_norms = np.sort(np.linalg.norm(shuf.internal_traj.reshape(len(eps), -1), axis=1))
    assert np.allclose(orig_norms, shuf_norms, atol=1e-5)
    # Alignment broken
    assert not np.allclose(loaded.teacher_probs, shuf.teacher_probs)


def test_micro_compiler_all_arms_and_teacher_free_subprocess(tmp_path):
    splits = build_hmcr_splits()
    eps = splits["compile_train"][:16]
    rng = np.random.default_rng(77)
    raw_recs = []
    for ep in eps:
        p = np.full(4, 0.05, dtype=np.float32)
        p[ep.oracle_y] = 0.85
        raw_recs.append(
            RawTeacherRecord(
                episode_id=ep.episode_id,
                split=ep.split,
                family_id=ep.family_id,
                logits_4=np.log(p),
                probs_4=p,
                restricted_mass=0.99,
                global_top1_matches=True,
                teacher_pred=ep.oracle_y,
                teacher_entropy=0.5,
                teacher_correct=True,
                raw_slice_states=rng.standard_normal((4, 16)).astype(np.float32),
                wall_ms=1.0,
            )
        )
    bundle = build_evidence_bundle(
        episodes=eps,
        raw_records=raw_recs,
        model_provenance={"alias": "synthetic"},
        depth_quantiles=(0.25, 0.5, 0.75, 0.9),
        resolved_layer_indices=[1, 2, 3, 4],
        ds_sha256="abc",
        proj_dim=6,
    )
    shuf = make_shuffled_teacher_bundle(bundle, seed=5)
    cfg = ARFConfig(num_units=8, state_dim=4, sig_dim=4)

    for arm in (
        "A1_native_scratch",
        "A2_distill_behavior",
        "A3_compile_trajectory",
        "A4_compile_causal_only",
        "A5_compile_full",
        "A6_shuffled_teacher_control",
    ):
        ccfg = CompilerConfig(arm=arm, generations=3, pop_size=4, seed=1)
        b_in = None if arm == "A1_native_scratch" else (shuf if arm == "A6_shuffled_teacher_control" else bundle)
        arf, stats = compile_arf(cfg, eps, b_in, ccfg)
        assert stats["best_loss"] <= stats["init_loss"] + 1e-6
        ev = evaluate_arf_on_episodes(arf, eps)
        assert 0.0 <= ev["accuracy"] <= 1.0

    # Online reversal evaluation smoke check on disjoint adapt vs test splits
    rev_res = evaluate_online_local_reversal(
        arf,
        splits["reversal_adapt"][:24],
        test_pre_episodes=splits["reversal_test_pre"][:24],
        test_post_episodes=splits["reversal_test_post"][:24],
        adapt_passes=1,
    )
    assert rev_res["n_reversed"] == 2
    assert rev_res["n_unaffected"] == 22
    assert set(rev_res["modes"].keys()) == {"frozen", "readout_only", "full_local"}
    assert rev_res["modes"]["frozen"]["mean_local_update_norm"] == 0.0

    # Save portable artifact and verify teacher-free subprocess certification
    art_dir = str(tmp_path / "cert_art")
    arf.save_portable_artifact(art_dir, metadata={"arm": "A5_smoke"})
    proc = subprocess.run(
        [sys.executable, "-m", "src.wp04_kc_runtime_verify", "--artifact-dir", art_dir, "--n-episodes", "4"],
        cwd=EXP_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    cert = json.loads(proc.stdout)
    assert cert["teacher_free_certified"] is True
    assert cert["determinism_max_abs_diff"] == 0.0

    # GRU baseline smoke check
    gru = ConventionalGRUBaseline(hidden_dim=16)
    p_gru = gru.run_episode(np.array(eps[0].obs_seq, dtype=np.float32))
    assert p_gru.shape == (4,)
    assert np.isclose(np.sum(p_gru), 1.0, atol=1e-5)


def test_vectorized_parallel_and_mlx_gpu_equivalence():
    from src.wp04_kc_compiler import compile_arf_jobs_parallel

    splits = build_hmcr_splits()
    eps = splits["compile_train"][:32]
    cfg = ARFConfig(num_units=12, state_dim=6, sig_dim=6, top_k_receptive=4)
    arf = AsynchronousReceptiveField(cfg, seed=19)

    # 1. Exact scalar vs vectorized batch equivalence
    idle0_eps = [ep for ep in eps if ep.idle_steps == 0]
    batch = np.stack([np.array(ep.obs_seq, dtype=np.float32) for ep in idle0_eps], axis=0)
    v_probs, v_states, v_idle = arf.run_episodes_batch(batch, idle_steps=0)
    for i, ep in enumerate(idle0_eps):
        tr = arf.run_episode(np.array(ep.obs_seq, dtype=np.float32), idle_steps=0)
        assert np.allclose(tr.probs, v_probs[i], atol=1e-5)
        assert np.allclose(tr.pooled_states[-1], v_states[i], atol=1e-5)
        assert tr.idle_emissions_mean is None and float(v_idle[i]) == 0.0

    # 2. Bit-exact determinism: sequential P1 vs parallel candidates P2 vs parallel jobs P3
    c1 = CompilerConfig(arm="A1_native_scratch", generations=4, pop_size=6, seed=7, use_vectorized=True, num_workers=1)
    c2 = CompilerConfig(arm="A1_native_scratch", generations=4, pop_size=6, seed=7, use_vectorized=True, num_workers=2)
    arf1, st1 = compile_arf(cfg, eps, None, c1)
    arf2, _ = compile_arf(cfg, eps, None, c2)
    assert np.array_equal(arf1.get_flat_params(), arf2.get_flat_params())

    out_jobs = compile_arf_jobs_parallel([(cfg, eps, None, c1)], max_workers=2)
    assert np.array_equal(arf1.get_flat_params(), out_jobs[0][0].get_flat_params())

    # 3. Compile-time MLX/Metal GPU single-pass loss parity with CPU vectorized
    c4 = CompilerConfig(arm="A1_native_scratch", generations=1, pop_size=6, seed=7, use_vectorized=True, use_mlx_gpu=True)
    _, st4 = compile_arf(cfg, eps, None, c4)
    assert abs(float(st1["init_loss"]) - float(st4["init_loss"])) < 1e-4


def test_cpp20_backend_parity_lesions_a6b_gru_and_standalone_cli(tmp_path):
    from src.wp04_kc_compiler import PooledShortcutBaseline, train_gru_baseline
    from src.wp04_kc_cpp_bridge import DEFAULT_CLI_PATH, CppPopulationEvaluator, cpp_run_episode
    from src.wp04_kc_evidence import make_aligned_behavior_shuffled_aux_bundle

    splits = build_hmcr_splits()
    eps = splits["compile_train"][:32]
    cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8, top_k_receptive=4)
    arf = AsynchronousReceptiveField(cfg, seed=23)
    flat = arf.get_flat_params()

    # 1. Exact episode rollout parity (clean + all 3 frozen-artifact lesions)
    for lesion in (None, "no_reception", "no_slow_trace", "no_modulation"):
        for ep in eps[:6]:
            obs = np.array(ep.obs_seq, dtype=np.float32)
            tr_py = arf.run_episode(obs, idle_steps=ep.idle_steps, lesion=lesion)
            p_c, s_c, idle_c, em_c, z_c, _ = cpp_run_episode(cfg, flat, obs, idle_steps=ep.idle_steps, lesion=lesion)
            assert np.allclose(tr_py.probs, p_c, atol=1e-5), f"probs mismatch on lesion={lesion}"
            assert np.allclose(tr_py.pooled_states[-1], s_c, atol=1e-5), f"state mismatch on lesion={lesion}"
            assert np.allclose(tr_py.final_eligibility, z_c, atol=1e-5), f"z mismatch on lesion={lesion}"
            assert list(tr_py.emissions_per_tick) == list(em_c), f"emissions mismatch on lesion={lesion}"
            if ep.idle_steps == 0:
                assert tr_py.idle_emissions_mean is None
            else:
                assert abs(float(tr_py.idle_emissions_mean) - idle_c) < 1e-5

    # 2. A6b aligned-behavior shuffled-aux bundle invariants + C++20 full A5/A6b objective parity
    rng = np.random.default_rng(55)
    raw_recs = []
    for ep in eps:
        p = np.full(4, 0.05, dtype=np.float32)
        p[ep.oracle_y] = 0.85
        raw_recs.append(
            RawTeacherRecord(
                episode_id=ep.episode_id,
                split=ep.split,
                family_id=ep.family_id,
                logits_4=np.log(p),
                probs_4=p,
                restricted_mass=0.99,
                global_top1_matches=True,
                teacher_pred=ep.oracle_y,
                teacher_entropy=0.5,
                teacher_correct=True,
                raw_slice_states=rng.standard_normal((4, 16)).astype(np.float32),
                wall_ms=1.0,
            )
        )
    bundle = build_evidence_bundle(eps, raw_recs, {"alias": "syn"}, (0.25, 0.5, 0.75, 0.9), [1, 2, 3, 4], "sha", proj_dim=8)
    a6b = make_aligned_behavior_shuffled_aux_bundle(bundle, seed=998)
    assert np.array_equal(a6b.teacher_probs, bundle.teacher_probs)
    assert a6b.model_provenance["shuffle_audit"]["row_fixed_points"] == 0
    assert a6b.model_provenance["shuffle_audit"]["pair_fixed_points"] == 0
    assert not np.allclose(a6b.internal_traj, bundle.internal_traj)

    # Fixed-candidate A5 & A6b objective parity: Python vectorized vs C++20 (1 thread & 4 threads)
    for arm, b_in in (("A5_compile_combined", bundle), ("A6b_aligned_beh_shuf_aux", a6b)):
        c_py = CompilerConfig(arm=arm, generations=1, pop_size=4, seed=9, use_vectorized=True, num_workers=1)
        c_cpp1 = CompilerConfig(arm=arm, generations=1, pop_size=4, seed=9, use_cpp_backend=True, num_workers=1)
        c_cpp4 = CompilerConfig(arm=arm, generations=1, pop_size=4, seed=9, use_cpp_backend=True, num_workers=4)
        _, st_py = compile_arf(cfg, eps, b_in, c_py)
        _, st_c1 = compile_arf(cfg, eps, b_in, c_cpp1)
        _, st_c4 = compile_arf(cfg, eps, b_in, c_cpp4)
        assert abs(float(st_py["init_loss"]) - float(st_c1["init_loss"])) < 1e-5
        assert float(st_c1["init_loss"]) == float(st_c4["init_loss"])
        assert float(st_c1["best_loss"]) == float(st_c4["best_loss"])

    # 3. Trained A7 GRU (H=29 -> 4,122 params) Python vs C++20 parity + A8 Pooled Shortcut
    g_py, sg_py = train_gru_baseline(eps, hidden_dim=29, generations=2, pop_size=4, seed=5, use_cpp_backend=False)
    g_cpp, sg_cpp = train_gru_baseline(eps, hidden_dim=29, generations=2, pop_size=4, seed=5, use_cpp_backend=True, num_threads=2)
    assert g_py.param_count() == 4122
    assert abs(float(sg_py["init_loss"]) - float(sg_cpp["init_loss"])) < 1e-5

    pool_base = PooledShortcutBaseline()
    pool_base.fit(eps, steps=50)
    assert 0.0 <= pool_base.evaluate(eps)["accuracy"] <= 1.0

    # 4. Standalone zero-Python / zero-MLX / zero-LLM C++20 CLI artifact verification
    art_dir = str(tmp_path / "cpp_art")
    man = arf.save_portable_artifact(art_dir, metadata={"arm": "cpp_test"})
    bin_path = os.path.join(art_dir, man["flat_bin_file"])
    proc = subprocess.run(
        [DEFAULT_CLI_PATH, bin_path, str(cfg.num_units), str(cfg.state_dim), str(cfg.sig_dim)],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_cert = json.loads(proc.stdout)
    assert cli_cert["cpp_standalone_verified"] is True
    assert cli_cert["python_mlx_llm_free"] is True
    assert cli_cert["all_finite"] is True
    assert cli_cert["determinism_max_abs_diff"] == 0.0
