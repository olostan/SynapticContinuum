#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 6B: End-to-End Live CUDA continuum_v4_run on Real
Qwen3-Embedding-0.6B Conjunctive Prose (Weather x Tide Harbour World + Linear/Shuffled Controls)

Tests whether live I104 reflective bifurcation (c11_refl_bifurcations >= 1) unlocks END-TO-END
inside the FULL living CUDA ContinuumEngine (Tier 4 evidence!) on real Qwen3-0.6B conjunctive prose,
while maintaining ZERO false positives (c11_refl_bifurcations == 0) on matched REAL_LIN_PROSE
and REAL_SHUF_PROSE controls!
"""

import json
import os
import pathlib
import struct
import subprocess
import sys

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
PROSE_DIR = "/mnt/work/v4_scratch/campaign09/real_prose_worlds"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave6b_live_cuda_conj_prose.json")


def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        raw = struct.unpack(f"<{n*d}f", f.read(n * d * 4))
    return n, d, [raw[i * d : (i + 1) * d] for i in range(n)]


def build_devworld_fixture(name, prev_bin, curr_bin, prev_txts, curr_txts, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    n, d, pv = load_bin(prev_bin)
    _, _, cv = load_bin(curr_bin)
    # Interleave 192 train pairs + 48 eval pairs: each pair (prev_i, curr_i) shares episode_id!
    vecs = []
    items = []
    idx = 0
    for i in range(n):
        split = "train_dev" if i < 192 else "eval_heldout"
        ep_id = f"{name}_ep_{i:03d}"
        for step_k, (vec, txt) in enumerate([(pv[i], prev_txts[i]), (cv[i], curr_txts[i])]):
            vecs.append(vec)
            items.append({
                "id": idx,
                "split": split,
                "family": "HARBOUR_PROSE",
                "subgroup": "scene" if step_k == 0 else "outcome",
                "episode_id": ep_id,
                "text": txt,
                "rel_role": "EVENT",
                "source_id": "direct_world",
                "independent_group_key": f"{ep_id}_{step_k}",
                "suffix_swap_pair_id": "",
                "pair_branch": "",
                "prefix_hash": f"{idx:016x}",
                "suffix_hash": "",
                "parent_scope_idx": -1,
                "revision_target_idx": -1,
                "signed_rep_time_ms": i * 1000 + step_k * 400,
                "utterance_time_ms": i * 1000 + step_k * 400,
                "time_domain_id": 1,
                "scope_kind_id": 1,
                "assessment_role_id": 0,
                "rep_time_known": 1,
                "utterance_known": 1,
                "is_revision": 0,
                "revision_kind_id": -1,
                "is_self_echo": 0,
                "is_silence": 0,
                "hidden_entity_ids": [],
            })
            idx += 1

    mv_path = out_dir / f"{name}_mv.bin"
    with open(mv_path, "wb") as f:
        f.write(struct.pack("<II", len(vecs), d))
        for v in vecs:
            f.write(struct.pack(f"<{d}f", *v))
        f.write(struct.pack(f"<{len(vecs)}I", *([0] * len(vecs))))
    items_path = out_dir / f"{name}_items.json"
    items_path.write_text(json.dumps({"items": items}, indent=2))
    return str(mv_path), str(items_path)


def run_one(name, mv_path, items_path, gpu_idx, duration_sec=65):
    run_dir = WORK_DIR / f"run_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    cmd = [
        BIN,
        "--backend", "cuda", "--device", "0",
        "--fixture", mv_path,
        "--c02-items", items_path,
        "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto",
        "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev",
        "--c09-func-geom",
        "--c11-reflective",
        "--enable-silence-consolidation",
        "--seed", "11602",
        "--duration-sec", str(duration_sec),
        "--no-telemetry",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    t = {}
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                t = json.loads(line)
                break
            except Exception:
                pass
    if not t:
        return {"world": name, "rc": res.returncode, "stderr": res.stderr[-500:]}
    return {
        "world": name,
        "rc": res.returncode,
        "lifetime_ms": t.get("lifetime_ms"),
        "finite_ok": t.get("finite_ok", True),
        "cmod_obs_writes": t.get("cmod_obs_writes"),
        "c08_durable_slots": t.get("c08_durable_slots"),
        "c09_bilin_ops": t.get("c09_bilin_ops"),
        "c09_meta_phi_ops": t.get("c09_meta_phi_ops"),
        "c11_refl_bifurcations": t.get("c11_refl_bifurcations"),
        "c11_refl_inadequacy": t.get("c11_refl_inadequacy"),
        "c11_refl_pred_hits": t.get("c11_refl_pred_hits"),
        "c11_metabolic_sweeps": t.get("c11_metabolic_sweeps"),
        "c11_earned_quiet_ticks": t.get("c11_earned_quiet_ticks"),
        "c11_novel_consolidations": t.get("c11_novel_consolidations"),
        "c11_readmission_turnover": t.get("c11_readmission_turnover"),
        "selected_policy_cos_error": t.get("selected_policy_cos_error"),
        "mean_cos_error": t.get("mean_cos_error"),
    }


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    prev_txts = [f"harbour_scene_{i:03d}" for i in range(240)]
    conj_txts = [f"harbour_conj_outcome_{i:03d}" for i in range(240)]
    lin_txts  = [f"harbour_lin_outcome_{i:03d}" for i in range(240)]
    shuf_txts = [f"harbour_shuf_outcome_{i:03d}" for i in range(240)]
    fix_dir = WORK_DIR / "fixtures"
    worlds = [
        ("REAL_CONJ_PROSE", "conj_prev.bin", "conj_curr.bin", conj_txts),
        ("REAL_LIN_PROSE",  "lin_prev.bin",  "lin_curr.bin",  lin_txts),
        ("REAL_SHUF_PROSE", "shuf_prev.bin", "shuf_curr.bin", shuf_txts),
    ]
    results = []
    print(f"=== Campaign 11 Wave 6B: Live CUDA continuum_v4_run on Real Qwen3-0.6B Prose (gpu{gpu_idx}) ===")
    for name, pb, cb, ctxts in worlds:
        mv_p, it_p = build_devworld_fixture(
            name,
            os.path.join(PROSE_DIR, pb),
            os.path.join(PROSE_DIR, cb),
            prev_txts,
            ctxts,
            fix_dir,
        )
        r = run_one(name, mv_p, it_p, gpu_idx, duration_sec=65)
        results.append(r)
        print(f"  [{name:16s}] rc={r.get('rc')} obs={r.get('cmod_obs_writes')} bops={r.get('c09_bilin_ops')} "
              f"mphi={r.get('c09_meta_phi_ops')} refl_bif={r.get('c11_refl_bifurcations')} "
              f"refl_inad={r.get('c11_refl_inadequacy')} rfHits={r.get('c11_refl_pred_hits')} "
              f"metSw={r.get('c11_metabolic_sweeps')} sel={r.get('selected_policy_cos_error')} fin={r.get('finite_ok')}")

    OUT_JSON.write_text(json.dumps({"experiment": "c11_wave6b_live_cuda_conj_prose", "gpu": gpu_idx, "results": results}, indent=2))
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
