#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 3A (Tier 4 Living CUDA Engine, gpu0):
Matched-Ancestor Closed Endogenous Life Twin Forks + Identical Frozen Read-Only Probes.

All 3 twins fork from the EXACT same 3-world childhood checkpoint (C12-REF-V17 ckpt_e3):
  1. TWIN_V17_BASE          : V4SF v17 baseline (--c11-reflective)
  2. TWIN_V18_SELF_TRANSFORM: V4SF v18 full (--c11-reflective --c12-self-transform)
  3. TWIN_V18_NO_CATALYSIS  : Surgical ablation (--c11-reflective --c12-self-transform --c12-disable-catalysis)

Each twin lives 600s (10 min) of strictly CLOSED endogenous life (zero observations, zero organs,
15s independent telemetry), analyzed by I122 RQA Viability & I119 Plateau Microscope.
Then each twin's post-silence checkpoint (plus the pre-silence ancestor ckpt_e3!) is evaluated
on an IDENTICAL FROZEN READ-ONLY PROBE (--freeze-learning) on Real Qwen3-0.6B Conjunctive Prose
and StoryWorld C05 to measure true post-silence capability change without evaluation-time learning!
"""

import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as i119
import v4_rqa_viability as i122

BIN_V18 = "/mnt/work/v4_scratch/campaign12/builds_v18/continuum_v4_run"
ANCESTOR_CKPT = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/ckpt_e3")
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
C05_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave3a_matched_forks_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave3a_matched_forks_gpu0.json")


def run_cmd(cmd, env, label):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-500:]}")
    return dt


def eval_frozen_probe(ckpt_dir: pathlib.Path, out_dir: pathlib.Path, fixture, items, extra_flags, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--fixture", fixture, "--c02-items", items, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt_dir),
        "--freeze-learning", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", "123001", "--duration-sec", "35",
    ] + extra_flags
    run_cmd(cmd, env, label)
    lat = json.loads((out_dir / "v4_telemetry_latest.json").read_text())
    return {
        "observed_ingested": lat.get("observed_ingested"),
        "selected_policy_cos_error": lat.get("selected_policy_cos_error"),
        "mean_cos_error": lat.get("mean_cos_error"),
        "c11_refl_pred_hits": lat.get("c11_refl_pred_hits"),
        "c09_bilin_pred_hits": lat.get("c09_bilin_pred_hits"),
        "finite_ok": lat.get("finite_ok", True),
    }


def main():
    if not ANCESTOR_CKPT.exists():
        print(f"ERROR: Ancestor checkpoint {ANCESTOR_CKPT} not ready yet!", file=sys.stderr)
        sys.exit(1)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "45m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 3A: Matched-Ancestor Closed Life Twin Forks (gpu0, 600s/arm) ===", flush=True)

    # 0. Frozen read-only baseline probe on the PRE-SILENCE ancestor ckpt_e3
    anc_probe_conj = eval_frozen_probe(ANCESTOR_CKPT, WORK_DIR / "probe_ancestor_conj", CONJ_FIX, CONJ_IT, [], env, "anc_conj")
    anc_probe_c05  = eval_frozen_probe(ANCESTOR_CKPT, WORK_DIR / "probe_ancestor_c05",  C05_FIX,  C05_IT,  [], env, "anc_c05")
    print(f"  [Ancestor ckpt_e3 Frozen Probe] CONJ sel={anc_probe_conj['selected_policy_cos_error']:.5f} "
          f"| C05 sel={anc_probe_c05['selected_policy_cos_error']:.5f}", flush=True)

    arms = [
        ("TWIN_V17_BASE", []),
        ("TWIN_V18_SELF_TRANSFORM", ["--c12-self-transform"]),
        ("TWIN_V18_NO_CATALYSIS", ["--c12-self-transform", "--c12-disable-catalysis"]),
    ]

    results = {}
    for name, flags in arms:
        run_dir = WORK_DIR / name
        ckpt_out = WORK_DIR / f"ckpt_{name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            BIN_V18, "--backend", "cuda", "--device", "0",
            "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
            "--ckpt-in", str(ANCESTOR_CKPT),
            "--ckpt-out", str(ckpt_out), "--ckpt-interval-sec", "300", "--ckpt-burst-mb", "256",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
            "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
            "--obs-interval-sec", "999999", "--telemetry-interval", "15",
            "--microscope-interval-sec", "60",
            "--individual-dir", str(run_dir), "--seed", "123001", "--duration-sec", "600",
        ] + flags

        wall_s = run_cmd(cmd, env, name)
        lat = json.loads((run_dir / "v4_telemetry_latest.json").read_text())
        tel_p = run_dir / "telemetry.jsonl"
        rqa_res = i122.analyze_jsonl(tel_p)
        i119_res = i119.classify_trace(tel_p)

        # Frozen read-only post-silence probes
        p_conj = eval_frozen_probe(ckpt_out, WORK_DIR / f"probe_{name}_conj", CONJ_FIX, CONJ_IT, flags, env, f"{name}_conj")
        p_c05  = eval_frozen_probe(ckpt_out, WORK_DIR / f"probe_{name}_c05",  C05_FIX,  C05_IT,  flags, env, f"{name}_c05")

        results[name] = {
            "wall_sec": round(wall_s, 2),
            "closed_life_final": {
                "in_silence": lat.get("in_silence"),
                "observed_ingested": lat.get("observed_ingested"),
                "organ_queries_dispatched": lat.get("organ_queries_dispatched"),
                "c11_metabolic_sweeps": lat.get("c11_metabolic_sweeps"),
                "c11_productive_sweeps": lat.get("c11_productive_sweeps"),
                "c11_novel_consolidations": lat.get("c11_novel_consolidations"),
                "c11_readmission_turnover": lat.get("c11_readmission_turnover"),
                "c09_bilin_ops": lat.get("c09_bilin_ops"),
                "c11_refl_bifurcations": lat.get("c11_refl_bifurcations"),
                "c11_refl_inadequacy": lat.get("c11_refl_inadequacy"),
                "c08_region_law_tv": lat.get("c08_region_law_tv"),
                "c12_catalytic_transfers": lat.get("c12_catalytic_transfers"),
                "c12_sloop_reopens": lat.get("c12_sloop_reopens"),
                "c12_sloop_unlocks": lat.get("c12_sloop_unlocks"),
                "c12_regime2_inad_triggers": lat.get("c12_regime2_inad_triggers"),
                "vram_allocated_bytes": lat.get("vram_allocated_bytes"),
                "finite_ok": lat.get("finite_ok", True),
            },
            "i122_rqa": rqa_res,
            "i119_microscope": i119_res,
            "frozen_probe_conj": p_conj,
            "frozen_probe_c05": p_c05,
        }
        cf = results[name]["closed_life_final"]
        print(f"  [{name:24s}] sil={cf['in_silence']} obs={cf['observed_ingested']} sw={cf['c11_metabolic_sweeps']} "
              f"nov={cf['c11_novel_consolidations']} turn={cf['c11_readmission_turnover']} "
              f"refl={cf['c11_refl_bifurcations']} cat={cf['c12_catalytic_transfers']} "
              f"slRe={cf['c12_sloop_reopens']} slUn={cf['c12_sloop_unlocks']} "
              f"lawTV={cf['c08_region_law_tv']:.4f}", flush=True)
        print(f"    I122={rqa_res.get('regime_hypothesis')} (haz={rqa_res.get('stagnation_hazard')}) "
              f"| Frozen CONJ sel={p_conj['selected_policy_cos_error']:.5f} "
              f"| Frozen C05 sel={p_c05['selected_policy_cos_error']:.5f}", flush=True)

    out = {
        "wave": "3A",
        "experiment": "matched_ancestor_closed_life_twins_v17_vs_v18_gpu0",
        "ancestor_ckpt": str(ANCESTOR_CKPT),
        "ancestor_frozen_probes": {"conj": anc_probe_conj, "c05": anc_probe_c05},
        "arms": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
