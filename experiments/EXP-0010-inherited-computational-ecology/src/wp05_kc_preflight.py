"""EXP-0010 WP05-KC — Bounded Discovery-Only Preflight (<= 10 min, Zero Holdout Access).

Executes four bounded discovery checks without touching ANY locked confirmation
or holdout split:
  1. Native C++20 vs Python parity across all 4 laws (L0–L3) & lesions.
  2. Part A discovery screen on fresh CDMR discovery splits (3 paired seeds x 150 gens,
     C++20 backend) comparing L0_ADD, L1_DYN_REC, L2_BILINEAR, L3_HYBRID,
     L0_NO_REC_TRAINED, A7_GRU, A8_NONLINEAR_POOLED + frozen lesions + timing profile.
  3. Part B tiny discovery-only teacher competence screen on cached Qwen3.5-27B-4bit
     (B=1) across B1_PCSO, B2_EMTA, B3_ETBC + anonymized-entity pretrained-knowledge
     ablation + EvidenceBundleV2 PCA persistence & shuffle invariants check.
  4. Portable artifact v2 teacher-free subprocess & standalone C++20 CLI shared-episode
     parity certification across all 4 native laws.

Usage:
  python -m src.wp05_kc_preflight
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .wp05_kc_cpp_bridge import (
    ESConfig,
    cpp_law_run_episode,
    train_gru_cpp,
    train_mlp_pooled_cpp,
    train_native_law_cpp,
)
from .wp05_kc_evidence import (
    DEFAULT_DEPTH_QUANTILES,
    EVIDENCE_SCHEMA_V2,
    EvidenceBundleV2,
    apply_compile_pca,
    build_geometry_only_shuffle,
    build_within_class_geometry_shuffle,
    fit_compile_only_pca,
)
from .wp05_kc_grounded_tasks import (
    GroundedEpisode,
    NUM_CLASSES,
    OUTCOME_LETTERS,
    build_discovery_screen,
)
from .wp05_kc_laws import (
    LAW_ARF_ADD,
    LAW_ARF_BILINEAR,
    LAW_ARF_DYN_REC,
    LAW_ARF_HYBRID,
    LAW_NAMES,
    NativeLawField,
    make_matched_law_config,
)
from .wp05_kc_mech_task import (
    CDMREpisode,
    cdmr_panel_sha256,
    generate_cdmr_panel,
)
from .wp05_kc_runtime_verify import certify_artifact_teacher_free_and_cpp_parity


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(EXP_ROOT, "results", "wp05_kc_preflight_summary.json")


def _eval_law_split(
    field: NativeLawField,
    episodes: Sequence[CDMREpisode],
    lesion: str | None = None,
) -> Dict[str, float]:
    correct = 0
    ce = 0.0
    idle_vals: List[float] = []
    for ep in episodes:
        tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=lesion)
        pred = int(np.argmax(tr.probs))
        if pred == ep.oracle_y:
            correct += 1
        p = float(np.clip(tr.probs[ep.oracle_y], 1e-6, 1.0))
        ce -= float(np.log(p))
        if ep.idle_steps > 0:
            idle_vals.append(tr.idle_emissions_mean)
    return {
        "acc": correct / max(1, len(episodes)),
        "nll": ce / max(1, len(episodes)),
        "idle_em_mean": float(np.mean(idle_vals)) if idle_vals else 0.0,
    }


def _eval_baseline_split(model: Any, episodes: Sequence[CDMREpisode]) -> Dict[str, float]:
    correct = 0
    ce = 0.0
    for ep in episodes:
        probs = model.predict_probs(ep.obs_seq)
        if int(np.argmax(probs)) == ep.oracle_y:
            correct += 1
        ce -= float(np.log(float(np.clip(probs[ep.oracle_y], 1e-6, 1.0))))
    return {"acc": correct / max(1, len(episodes)), "nll": ce / max(1, len(episodes))}


def stage1_parity_check(sample_ep: CDMREpisode) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    all_ok = True
    for law_type in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR, LAW_ARF_HYBRID):
        cfg = make_matched_law_config(law_type)
        field = NativeLawField(cfg, seed=77 + law_type)
        flat = field.get_flat_params()
        max_p_diff = 0.0
        max_s_diff = 0.0
        for lesion in (None, "no_reception", "no_slow_trace", "no_modulation"):
            tr_py = field.run_episode(sample_ep.obs_seq, idle_steps=sample_ep.idle_steps, lesion=lesion)
            p_c, s_c, idle_c, em_c, z_c, m_c = cpp_law_run_episode(
                cfg, flat, sample_ep.obs_seq, idle_steps=sample_ep.idle_steps, lesion=lesion
            )
            max_p_diff = max(max_p_diff, float(np.max(np.abs(tr_py.probs - p_c))))
            max_s_diff = max(max_s_diff, float(np.max(np.abs(tr_py.final_state - s_c))))
            assert int(np.max(np.abs(np.array(tr_py.emissions_per_tick) - em_c))) == 0
        ok = bool(max_p_diff < 1e-5 and max_s_diff < 1e-4)
        all_ok = all_ok and ok
        out[LAW_NAMES[law_type]] = {
            "num_units": cfg.num_units,
            "param_count": field.param_count(),
            "probs_max_abs_diff": max_p_diff,
            "state_max_abs_diff": max_s_diff,
            "passed": ok,
        }
    return {"all_passed": all_ok, "laws": out}


def _run_part_a_job(args: Tuple[str, int, int, int]) -> Dict[str, Any]:
    arm_name, seed, generations, pop_size = args
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env_var] = "1"

    splits = generate_cdmr_panel(include_locked_confirmation=False)
    train_eps = splits["compile_train"]
    dev_eps = splits["dev_val"]
    disc_ood_eps = splits["disc_ood"]

    obs_tr = [e.obs_seq for e in train_eps]
    idle_tr = [e.idle_steps for e in train_eps]
    y_tr = np.array([e.oracle_y for e in train_eps], dtype=np.int32)

    es_cfg = ESConfig(
        generations=generations,
        pop_size=pop_size,
        sigma=0.08,
        lr=0.04,
        w_idle_reg=0.01,
        seed=seed,
        num_threads=1,
    )

    law_map = {
        "L0_ARF_ADD": (LAW_ARF_ADD, None),
        "L1_ARF_DYN_REC": (LAW_ARF_DYN_REC, None),
        "L2_ARF_BILINEAR": (LAW_ARF_BILINEAR, None),
        "L3_ARF_HYBRID": (LAW_ARF_HYBRID, None),
        "L0_NO_REC_TRAINED": (LAW_ARF_ADD, "no_reception"),
    }

    if arm_name in law_map:
        lt, tr_lesion = law_map[arm_name]
        cfg = make_matched_law_config(lt)
        field, stats = train_native_law_cpp(
            cfg, obs_tr, idle_tr, y_tr, es_cfg, train_lesion=tr_lesion
        )
        eval_les = tr_lesion
        dev_m = _eval_law_split(field, dev_eps, lesion=eval_les)
        ood_m = _eval_law_split(field, disc_ood_eps, lesion=eval_les)
        lesions = {}
        if tr_lesion is None:
            for les in ("no_reception", "no_slow_trace", "no_modulation"):
                lm = _eval_law_split(field, disc_ood_eps, lesion=les)
                lesions[les] = {"acc": lm["acc"], "drop_pp": (ood_m["acc"] - lm["acc"]) * 100.0}
        return {
            "arm": arm_name,
            "seed": seed,
            "param_count": stats["param_count"],
            "wall_s": stats["wall_s"],
            "sec_per_gen": stats["wall_s"] / generations,
            "train_best_loss": stats["best_loss"],
            "dev_acc": dev_m["acc"],
            "disc_ood_acc": ood_m["acc"],
            "disc_ood_nll": ood_m["nll"],
            "disc_ood_idle_em": ood_m["idle_em_mean"],
            "lesions": lesions,
            "flat_params": field.get_flat_params().tolist() if seed == 101 else None,
        }

    if arm_name == "A7_GRU":
        gru, stats = train_gru_cpp(obs_tr, y_tr, es_cfg, hidden_dim=29)
        dev_m = _eval_baseline_split(gru, dev_eps)
        ood_m = _eval_baseline_split(gru, disc_ood_eps)
        return {
            "arm": arm_name,
            "seed": seed,
            "param_count": stats["param_count"],
            "wall_s": stats["wall_s"],
            "sec_per_gen": stats["wall_s"] / generations,
            "train_best_loss": stats["best_loss"],
            "dev_acc": dev_m["acc"],
            "disc_ood_acc": ood_m["acc"],
            "disc_ood_nll": ood_m["nll"],
        }

    if arm_name == "A8_NONLINEAR_POOLED":
        mlp, stats = train_mlp_pooled_cpp(obs_tr, y_tr, es_cfg, hidden_dim=60)
        dev_m = _eval_baseline_split(mlp, dev_eps)
        ood_m = _eval_baseline_split(mlp, disc_ood_eps)
        return {
            "arm": arm_name,
            "seed": seed,
            "param_count": stats["param_count"],
            "wall_s": stats["wall_s"],
            "sec_per_gen": stats["wall_s"] / generations,
            "train_best_loss": stats["best_loss"],
            "dev_acc": dev_m["acc"],
            "disc_ood_acc": ood_m["acc"],
            "disc_ood_nll": ood_m["nll"],
        }

    raise ValueError(f"Unknown arm: {arm_name}")


def stage2_part_a_discovery(
    seeds: Sequence[int] = (101, 102, 103),
    generations: int = 150,
    pop_size: int = 24,
    max_workers: int = 7,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    arms = [
        "L0_ARF_ADD",
        "L1_ARF_DYN_REC",
        "L2_ARF_BILINEAR",
        "L3_ARF_HYBRID",
        "L0_NO_REC_TRAINED",
        "A7_GRU",
        "A8_NONLINEAR_POOLED",
    ]
    jobs = [(arm, s, generations, pop_size) for arm in arms for s in seeds]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_run_part_a_job, jobs))
    wall_s = time.perf_counter() - t0

    seed101_params: Dict[str, np.ndarray] = {}
    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for r in rows:
        fp = r.pop("flat_params", None)
        if fp is not None:
            seed101_params[r["arm"]] = np.array(fp, dtype=np.float32)
        by_arm[r["arm"]].append(r)

    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        ar = by_arm[arm]
        entry: Dict[str, Any] = {
            "param_count": ar[0]["param_count"],
            "dev_acc_mean": float(np.mean([x["dev_acc"] for x in ar])),
            "disc_ood_acc_mean": float(np.mean([x["disc_ood_acc"] for x in ar])),
            "disc_ood_acc_per_seed": [round(x["disc_ood_acc"], 4) for x in ar],
            "disc_ood_nll_mean": float(np.mean([x["disc_ood_nll"] for x in ar])),
            "mean_job_wall_s": float(np.mean([x["wall_s"] for x in ar])),
            "mean_sec_per_gen": float(np.mean([x["sec_per_gen"] for x in ar])),
        }
        if ar[0].get("lesions"):
            entry["lesions_drop_pp_mean"] = {
                les: float(np.mean([x["lesions"][les]["drop_pp"] for x in ar]))
                for les in ("no_reception", "no_slow_trace", "no_modulation")
            }
        summary_arms[arm] = entry

    return {
        "total_wall_s": wall_s,
        "generations": generations,
        "pop_size": pop_size,
        "seeds": list(seeds),
        "max_workers": max_workers,
        "arms": summary_arms,
    }, seed101_params


def stage3_part_b_teacher_screen() -> Dict[str, Any]:
    """Tiny discovery-only teacher competence screen on cached Qwen3.5-27B-4bit (B=1)."""
    import mlx.core as mx
    from .dataset_push_affordance import format_chat_prompt
    from .mlx_hooks import CaptureSpec
    from .wp04_kc_evidence import MLXTeacherAdapter

    t0 = time.perf_counter()
    adapter = MLXTeacherAdapter(model_alias="qwen3_5_27b_4bit")
    layer_indices = adapter.resolve_layers(DEFAULT_DEPTH_QUANTILES)
    specs = [CaptureSpec(layer_idx=li, site="resid_post", pos=-1) for li in layer_indices]

    def eval_prompts(eps: Sequence[GroundedEpisode], use_anon: bool = False, capture: bool = False):
        preds, truths, gtop1s, masses, entropies, probs_list, logits_list, raw_states = [], [], [], [], [], [], [], []
        fwd_ms_list = []
        for ep in eps:
            ptxt = ep.anon_prompt_text if use_anon else ep.prompt_text
            chat_str = format_chat_prompt(adapter.tokenizer, ptxt)
            tok_ids = adapter.tokenizer.encode(chat_str, add_special_tokens=False)
            inp = mx.array([tok_ids], dtype=mx.int32)
            tf0 = time.perf_counter()
            logits, captured = adapter.inst.forward(
                inp,
                captures=specs if capture else [],
                return_last_logits_only=True,
                enforce_batch_size_one=True,
            )
            mx.eval(logits)
            logits_1d = logits[0, :].astype(mx.float32)
            mx.eval(logits_1d)
            logits_np = np.array(logits_1d)
            fwd_ms_list.append((time.perf_counter() - tf0) * 1000.0)

            c_logits = np.array([logits_np[tid] for tid in adapter.choice_ids], dtype=np.float32)
            max_all = float(np.max(logits_np))
            log_z_all = max_all + float(np.log(np.sum(np.exp(logits_np - max_all)) + 1e-12))
            restricted_mass = float(np.sum(np.exp(c_logits - log_z_all)))
            shifted = c_logits - float(np.max(c_logits))
            p4 = np.exp(shifted)
            p4 = (p4 / (np.sum(p4) + 1e-12)).astype(np.float32)
            t_pred = int(np.argmax(c_logits))
            g_ok = int(np.argmax(logits_np)) == adapter.choice_ids[t_pred]

            preds.append(t_pred)
            truths.append(ep.oracle_y)
            gtop1s.append(g_ok)
            masses.append(restricted_mass)
            entropies.append(float(-np.sum(p4 * np.log(p4 + 1e-12))))
            probs_list.append(p4)
            logits_list.append(c_logits)
            if capture:
                raw_states.append(
                    np.stack([np.asarray(captured[(li, "resid_post", -1)], dtype=np.float32).reshape(-1) for li in layer_indices], axis=0)
                )

        preds_arr = np.array(preds, dtype=np.int32)
        truths_arr = np.array(truths, dtype=np.int32)
        per_class = {}
        for c in range(NUM_CLASSES):
            mask = truths_arr == c
            per_class[OUTCOME_LETTERS[c]] = float(np.mean(preds_arr[mask] == truths_arr[mask])) if np.any(mask) else 0.0
        return {
            "n": len(eps),
            "acc": float(np.mean(preds_arr == truths_arr)),
            "per_class_acc": per_class,
            "min_class_acc": float(min(per_class.values())),
            "global_top1_match_rate": float(np.mean(gtop1s)),
            "mean_restricted_mass": float(np.mean(masses)),
            "mean_entropy": float(np.mean(entropies)),
            "mean_fwd_ms": float(np.mean(fwd_ms_list)),
            "probs": np.stack(probs_list, axis=0),
            "logits": np.stack(logits_list, axis=0),
            "preds": preds_arr,
            "entropies": np.array(entropies, dtype=np.float32),
            "masses": np.array(masses, dtype=np.float32),
            "gtop1s": np.array(gtop1s, dtype=np.bool_),
            "raw_states": np.stack(raw_states, axis=0) if capture else None,
        }

    candidates_out: Dict[str, Any] = {}
    best_task_id = None
    best_score = -1.0
    best_bundle_data = None

    for task_id in ("B1_PCSO", "B2_EMTA", "B3_ETBC"):
        disc_eps = build_discovery_screen(task_id, per_class=6)  # 24 balanced episodes
        real_res = eval_prompts(disc_eps, use_anon=False, capture=True)

        # Anonymized-entity ablation on 16 balanced episodes (4/class)
        anon_eps = [e for c in range(NUM_CLASSES) for e in [x for x in disc_eps if x.oracle_y == c][:4]]
        anon_res = eval_prompts(anon_eps, use_anon=True, capture=False)

        delta_pretrained_pp = (real_res["acc"] - anon_res["acc"]) * 100.0
        gate_passed = bool(
            real_res["acc"] >= 0.80
            and real_res["min_class_acc"] >= 0.70
            and real_res["global_top1_match_rate"] >= 0.98
            and delta_pretrained_pp >= 20.0
        )

        candidates_out[task_id] = {
            "n_disc": real_res["n"],
            "real_acc": real_res["acc"],
            "per_class_acc": real_res["per_class_acc"],
            "min_class_acc": real_res["min_class_acc"],
            "global_top1_match_rate": real_res["global_top1_match_rate"],
            "mean_restricted_mass": real_res["mean_restricted_mass"],
            "mean_entropy": real_res["mean_entropy"],
            "mean_fwd_ms": real_res["mean_fwd_ms"],
            "anon_ablation_n": anon_res["n"],
            "anon_ablation_acc": anon_res["acc"],
            "pretrained_knowledge_delta_pp": delta_pretrained_pp,
            "discovery_gate_passed": gate_passed,
        }

        score = real_res["acc"] + 0.5 * real_res["min_class_acc"] + 0.002 * delta_pretrained_pp
        if score > best_score:
            best_score = score
            best_task_id = task_id
            best_bundle_data = (disc_eps, real_res)

    peak_metal_gb = float(mx.get_peak_memory()) / (1024.0 ** 3)

    # Verify EvidenceBundleV2 PCA persistence & geometry-only / within-class shuffle invariants
    bundle_check: Dict[str, Any] = {}
    if best_bundle_data is not None and best_task_id is not None:
        eps_b, res_b = best_bundle_data
        means, bases, recon_err = fit_compile_only_pca(res_b["raw_states"], proj_dim=16)
        proj = apply_compile_pca(res_b["raw_states"], means, bases)
        bundle = EvidenceBundleV2(
            schema_version=EVIDENCE_SCHEMA_V2,
            task_id=best_task_id,
            model_provenance=adapter.model_provenance(),
            depth_quantiles=list(DEFAULT_DEPTH_QUANTILES),
            resolved_layer_indices=layer_indices,
            proj_dim=proj.shape[2],
            pca_fit_split="disc_screen",
            pca_recon_rel_l2=recon_err,
            dataset_sha256="discovery_screen_only",
            episode_ids=[e.episode_id for e in eps_b],
            splits=[e.split for e in eps_b],
            family_ids=[e.family_id for e in eps_b],
            oracle_y=np.array([e.oracle_y for e in eps_b], dtype=np.int32),
            teacher_probs=res_b["probs"],
            teacher_logits=res_b["logits"],
            teacher_entropy=res_b["entropies"],
            teacher_pred=res_b["preds"],
            restricted_mass=res_b["masses"],
            global_top1_matches=res_b["gtop1s"],
            internal_traj=proj,
            pca_means=means,
            pca_bases=bases,
        )
        with tempfile.TemporaryDirectory() as tmpd:
            man = bundle.save(tmpd)
            loaded = EvidenceBundleV2.load(tmpd)
            assert np.allclose(loaded.pca_means, means)
            assert np.allclose(loaded.pca_bases, bases)

            # Verify exact geometry-only & within-class shuffle Frobenius-norm invariance
            flat_t = loaded.internal_traj.reshape(len(eps_b), -1)
            shuf_g, _ = build_geometry_only_shuffle(flat_t, seed=42)
            shuf_wc, _ = build_within_class_geometry_shuffle(flat_t, loaded.teacher_pred, seed=43)

            def gram_norm(X: np.ndarray) -> float:
                Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
                return float(np.linalg.norm(Xc @ Xc.T))

            gn_orig = gram_norm(flat_t)
            gn_shuf = gram_norm(shuf_g)
            gn_wc = gram_norm(shuf_wc)
            bundle_check = {
                "task_id": best_task_id,
                "bundle_tensors_bytes": man["tensors_bytes"],
                "pca_means_shape": list(means.shape),
                "pca_bases_shape": list(bases.shape),
                "pca_recon_rel_l2": recon_err,
                "gram_norm_orig": gn_orig,
                "gram_norm_shuf_diff": abs(gn_orig - gn_shuf),
                "gram_norm_within_class_shuf_diff": abs(gn_orig - gn_wc),
            }

    return {
        "total_wall_s": time.perf_counter() - t0,
        "model_provenance": adapter.model_provenance(),
        "resolved_layer_indices": layer_indices,
        "peak_metal_gb": peak_metal_gb,
        "candidates": candidates_out,
        "top_candidate_task": best_task_id,
        "evidence_bundle_v2_check": bundle_check,
    }


def stage4_runtime_certification(
    seed101_params: Dict[str, np.ndarray],
    shared_ep: CDMREpisode,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as tmpd:
        for law_type in (LAW_ARF_ADD, LAW_ARF_DYN_REC, LAW_ARF_BILINEAR, LAW_ARF_HYBRID):
            name = LAW_NAMES[law_type]
            cfg = make_matched_law_config(law_type)
            field = NativeLawField(cfg, seed=101)
            if name in seed101_params:
                field.set_flat_params(seed101_params[name])
            art_dir = os.path.join(tmpd, name)
            man = field.save_portable_artifact(art_dir, metadata={"stage": "wp05_preflight"})
            cert = certify_artifact_teacher_free_and_cpp_parity(
                art_dir, shared_ep.obs_seq, idle_steps=shared_ep.idle_steps
            )
            ok = bool(cert["teacher_free_certified"] and cert["parity_passed"])
            all_ok = all_ok and ok
            out[name] = {
                "weights_bin_bytes": man["weights_bin_bytes"],
                "weights_npz_bytes": man["weights_npz_bytes"],
                "teacher_free_certified": cert["teacher_free_certified"],
                "shared_episode_probs_max_abs_diff": cert["shared_episode_probs_max_abs_diff"],
                "shared_episode_state_l2_diff": cert["shared_episode_state_l2_diff"],
                "adapt_norm_readout_only": cert["py_runtime"]["adapt_norm_readout_only"],
                "adapt_norm_internal_only": cert["py_runtime"]["adapt_norm_internal_only"],
                "adapt_norm_full_local": cert["py_runtime"]["adapt_norm_full_local"],
                "parity_passed": cert["parity_passed"],
            }
    return {"all_certified": all_ok, "laws": out}


def main() -> None:
    t_start = time.perf_counter()
    splits = generate_cdmr_panel(include_locked_confirmation=False)
    sample_ep = splits["dev_val"][0]
    cdmr_sha = cdmr_panel_sha256(splits)

    print("[WP05-KC Preflight] Stage 1: Native C++20 vs Python parity check across L0–L3...", flush=True)
    s1 = stage1_parity_check(sample_ep)
    assert s1["all_passed"], f"Parity check failed: {s1}"
    print(f"  -> Stage 1 PASSED: {json.dumps(s1['laws'])}", flush=True)

    print("[WP05-KC Preflight] Stage 2: Part A discovery screen on fresh CDMR (3 seeds x 250 gens, C++20)...", flush=True)
    s2, seed101_params = stage2_part_a_discovery(seeds=(101, 102, 103), generations=250, pop_size=24, max_workers=7)
    print(f"  -> Stage 2 DONE in {s2['total_wall_s']:.2f}s", flush=True)
    for arm, info in s2["arms"].items():
        print(
            f"     {arm:20s} params={info['param_count']} dev={info['dev_acc_mean']*100:5.1f}% "
            f"disc_ood={info['disc_ood_acc_mean']*100:5.1f}% sec/gen={info['mean_sec_per_gen']:.4f}s",
            flush=True,
        )

    print("[WP05-KC Preflight] Stage 3: Part B discovery-only teacher competence screen (Qwen3.5-27B-4bit, B=1)...", flush=True)
    s3 = stage3_part_b_teacher_screen()
    print(f"  -> Stage 3 DONE in {s3['total_wall_s']:.2f}s (peak Metal {s3['peak_metal_gb']:.2f} GB)", flush=True)
    for tid, info in s3["candidates"].items():
        print(
            f"     {tid}: real_acc={info['real_acc']*100:5.1f}% min_cls={info['min_class_acc']*100:5.1f}% "
            f"anon_acc={info['anon_ablation_acc']*100:5.1f}% delta={info['pretrained_knowledge_delta_pp']:+5.1f}pp "
            f"top1={info['global_top1_match_rate']:.3f} gate={info['discovery_gate_passed']}",
            flush=True,
        )

    print("[WP05-KC Preflight] Stage 4: Portable artifact v2 & standalone C++20 CLI shared-episode certification...", flush=True)
    s4 = stage4_runtime_certification(seed101_params, sample_ep)
    assert s4["all_certified"], f"Runtime certification failed: {s4}"
    print(f"  -> Stage 4 PASSED (all 4 laws teacher-free & C++20 CLI shared-episode parity verified)", flush=True)

    total_wall = time.perf_counter() - t_start
    summary = {
        "schema": "wp05_kc_preflight_v1",
        "holdout_touched": False,
        "locked_confirmation_touched": False,
        "cdmr_discovery_sha256": cdmr_sha,
        "total_wall_s": total_wall,
        "stage1_parity": s1,
        "stage2_part_a_discovery": s2,
        "stage3_part_b_teacher_screen": s3,
        "stage4_runtime_certification": s4,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[WP05-KC Preflight] COMPLETE in {total_wall:.2f}s -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
