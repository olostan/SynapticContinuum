"""Unit tests for EXP-0010 WP05-KC native laws, C++20 parity, tasks, and evidence v2."""

from __future__ import annotations

import os
import tempfile

import numpy as np

from src.wp05_kc_cpp_bridge import (
    ESConfig,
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
    build_discovery_screen,
    build_grounded_task_splits,
)
from src.wp05_kc_laws import (
    LAW_ARF_ADD,
    LAW_ARF_BILINEAR,
    LAW_ARF_DYN_REC,
    LAW_ARF_HYBRID,
    NativeLawField,
    NonlinearPooledMLP,
    ReferenceGRU,
    make_matched_law_config,
)
from src.wp05_kc_mech_task import (
    DISC_OOD_COMBOS,
    LOCKED_CONF_OOD_COMBOS,
    TRAIN_COMBOS,
    generate_cdmr_panel,
)
from src.wp05_kc_runtime_verify import certify_artifact_teacher_free_and_cpp_parity


def test_law_param_counts_and_cpp_parity():
    lib = load_wp05_lib()
    splits = generate_cdmr_panel(include_locked_confirmation=False)
    ep = splits["dev_val"][0]

    for lt in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR, LAW_ARF_HYBRID):
        cfg = make_matched_law_config(lt)
        field = NativeLawField(cfg, seed=11 + lt)
        c_cfg = to_law_config_c(cfg)
        assert lib.wp05_law_param_count(c_cfg) == field.param_count()
        # Parameter counts matched within ~6% of 4,116
        assert 3900 <= field.param_count() <= 4400

        flat = field.get_flat_params()
        for lesion in (None, "no_reception", "no_slow_trace", "no_modulation"):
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


def test_cdmr_panel_balance_and_disjoint_partitions():
    assert len(TRAIN_COMBOS) == 32
    assert len(DISC_OOD_COMBOS) == 8
    assert len(LOCKED_CONF_OOD_COMBOS) == 8
    assert set(TRAIN_COMBOS).isdisjoint(DISC_OOD_COMBOS)
    assert set(TRAIN_COMBOS).isdisjoint(LOCKED_CONF_OOD_COMBOS)
    assert set(DISC_OOD_COMBOS).isdisjoint(LOCKED_CONF_OOD_COMBOS)

    disc_only = generate_cdmr_panel(include_locked_confirmation=False)
    assert "locked_conf_id" not in disc_only
    assert "locked_conf_ood" not in disc_only

    full = generate_cdmr_panel(include_locked_confirmation=True)
    fam_sets = [set(e.family_id for e in full[k]) for k in full]
    for i in range(len(fam_sets)):
        for j in range(i + 1, len(fam_sets)):
            assert fam_sets[i].isdisjoint(fam_sets[j])


def test_grounded_tasks_balance_and_zero_rule_table():
    for tid in ("B1_PCSO", "B2_EMTA", "B3_ETBC"):
        disc = build_discovery_screen(tid, per_class=6)
        assert len(disc) == 24
        counts = np.bincount([e.oracle_y for e in disc], minlength=4)
        assert np.all(counts == 6)
        for ep in disc:
            # Verify no rule-table language in prompts and anon prompt differs
            assert "truth table" not in ep.prompt_text.lower()
            assert "rule:" not in ep.prompt_text.lower()
            assert ep.prompt_text != ep.anon_prompt_text

        splits = build_grounded_task_splits(tid, include_locked_holdout=True)
        train_combos = set(e.combo_key for e in splits["compile_train"])
        ood_combos = set(e.combo_key for e in splits["locked_holdout_ood"])
        assert train_combos.isdisjoint(ood_combos)


def test_evidence_bundle_v2_pca_persistence_and_shuffles():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((24, 4, 32)).astype(np.float32)
    means, bases, recon = fit_compile_only_pca(raw, proj_dim=8)
    proj = apply_compile_pca(raw, means, bases)
    assert proj.shape == (24, 4, 8)
    assert 0.0 <= recon <= 1.0

    labels = np.array([i % 4 for i in range(24)], dtype=np.int32)
    flat = proj.reshape(24, -1)
    shuf_g, perm_g = build_geometry_only_shuffle(flat, seed=1)
    shuf_wc, perm_wc = build_within_class_geometry_shuffle(flat, labels, seed=2)
    assert not np.array_equal(perm_g, np.arange(24))
    assert not np.array_equal(perm_wc, np.arange(24))
    assert np.array_equal(labels[perm_wc], labels)  # class preserved!

    def gram_norm(X: np.ndarray) -> float:
        Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
        return float(np.linalg.norm(Xc @ Xc.T))

    assert abs(gram_norm(flat) - gram_norm(shuf_g)) < 1e-4
    assert abs(gram_norm(flat) - gram_norm(shuf_wc)) < 1e-4

    bundle = EvidenceBundleV2(
        schema_version=EVIDENCE_SCHEMA_V2,
        task_id="B1_PCSO",
        model_provenance={"alias": "unit_test"},
        depth_quantiles=[0.25, 0.5, 0.75, 0.9],
        resolved_layer_indices=[1, 2, 3, 4],
        proj_dim=8,
        pca_fit_split="compile_train",
        pca_recon_rel_l2=recon,
        dataset_sha256="abc",
        episode_ids=[f"e{i}" for i in range(24)],
        splits=["compile_train"] * 24,
        family_ids=["f0"] * 24,
        oracle_y=labels,
        teacher_probs=np.full((24, 4), 0.25, dtype=np.float32),
        teacher_logits=np.zeros((24, 4), dtype=np.float32),
        teacher_entropy=np.full((24,), 1.386, dtype=np.float32),
        teacher_pred=labels,
        restricted_mass=np.ones((24,), dtype=np.float32),
        global_top1_matches=np.ones((24,), dtype=np.bool_),
        internal_traj=proj,
        pca_means=means,
        pca_bases=bases,
    )
    with tempfile.TemporaryDirectory() as tmpd:
        bundle.save(tmpd)
        loaded = EvidenceBundleV2.load(tmpd)
        assert np.allclose(loaded.pca_means, means)
        assert np.allclose(loaded.pca_bases, bases)


def test_cpp_es_smoke_and_teacher_free_cli_certification():
    splits = generate_cdmr_panel(include_locked_confirmation=False)
    eps = splits["compile_train"][:16]
    obs_list = [e.obs_seq for e in eps]
    idle_list = [e.idle_steps for e in eps]
    y = np.array([e.oracle_y for e in eps], dtype=np.int32)
    es = ESConfig(generations=4, pop_size=8, seed=101, num_threads=1)

    for lt in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR, LAW_ARF_HYBRID):
        cfg = make_matched_law_config(lt)
        field, stats = train_native_law_cpp(cfg, obs_list, idle_list, y, es)
        assert stats["best_loss"] <= stats["init_loss"] + 1e-6
        with tempfile.TemporaryDirectory() as tmpd:
            field.save_portable_artifact(tmpd)
            cert = certify_artifact_teacher_free_and_cpp_parity(tmpd, eps[0].obs_seq, eps[0].idle_steps)
            assert cert["teacher_free_certified"]
            assert cert["parity_passed"]

    gru, g_stats = train_gru_cpp(obs_list, y, es, hidden_dim=29)
    assert gru.param_count() == 4122
    assert g_stats["best_loss"] <= g_stats["init_loss"] + 1e-6

    mlp, m_stats = train_mlp_pooled_cpp(obs_list, y, es, hidden_dim=60)
    assert mlp.param_count() == 4144
    assert m_stats["best_loss"] <= m_stats["init_loss"] + 1e-6
