#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 6D: 45-Minute Uninterrupted Real-Time Multi-World Life
(Charter #126 — Real Physical Wall-Clock Longevity, Earned Quiet, Plasticity Persistence & Retention)

One continuously developing individual across 4 real-time eras (45 real physical minutes total):
  - Era 1 ( 5m =  300s): StoryWorld C05 + LookChannel ledger -> save V4SF v17 ckpt_e1
  - Era 2 (30m = 1800s): Riverbend Long + ~27m continuous physical silence -> save ckpt_e2
                         (monitors 30-min trajectory: novel vs turnover, earned quiet, lawTV, VRAM stability)
  - Era 3 ( 5m =  300s): Real Qwen3-0.6B Conjunctive Prose (Weather x Tide) -> save ckpt_e3
                         (tests whether a 35-minute-old experienced individual retains plasticity to unlock I104!)
  - Era 4 ( 5m =  300s): Return to StoryWorld C05 (retention & stability check)

All runs use real physical wall clock (--sim-clock is retired), sensory-intake gated I105 metabolism,
and Wave 6A slab_meta_ver_ CUDA optimization.
"""

import json
import os
import pathlib
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RIV_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_ITEMS = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave6d_45min_realtime")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave6d_45min_realtime_life_gpu0.json")


def parse_era(run_dir: pathlib.Path, era_name: str, wall_s: float):
    latest = json.loads((run_dir / "v4_telemetry_latest.json").read_text())
    tl_path = run_dir / "telemetry.jsonl"
    tl_lines = [json.loads(l) for l in tl_path.read_text().splitlines() if l.strip()] if tl_path.exists() else []
    ms_path = run_dir / "microscope_samples.jsonl"
    ms_count = sum(1 for l in ms_path.read_text().splitlines() if l.strip()) if ms_path.exists() else 0
    step = max(1, len(tl_lines) // 24)
    traj = []
    for rec in tl_lines[::step]:
        traj.append({
            "lifetime_ms": rec.get("lifetime_ms"),
            "in_silence": rec.get("in_silence"),
            "obs_writes": rec.get("cmod_obs_writes"),
            "met_sweeps": rec.get("c11_metabolic_sweeps"),
            "quiet_ticks": rec.get("c11_earned_quiet_ticks"),
            "novel": rec.get("c11_novel_consolidations"),
            "turnover": rec.get("c11_readmission_turnover"),
            "slots": rec.get("c08_durable_slots"),
            "bops": rec.get("c09_bilin_ops"),
            "refl_bif": rec.get("c11_refl_bifurcations"),
            "xwk": rec.get("c08_cross_region_wakes"),
            "law_tv": rec.get("c08_region_law_tv"),
            "sel_err": rec.get("selected_policy_cos_error"),
            "vram_bytes": rec.get("vram_allocated_bytes"),
        })
    return {
        "era": era_name,
        "wall_sec": round(wall_s, 2),
        "lifetime_ms": latest.get("lifetime_ms"),
        "finite_ok": latest.get("finite_ok", True),
        "cmod_obs_writes": latest.get("cmod_obs_writes"),
        "c08_durable_slots": latest.get("c08_durable_slots"),
        "c09_bilin_ops": latest.get("c09_bilin_ops"),
        "c09_meta_phi_ops": latest.get("c09_meta_phi_ops"),
        "c11_refl_bifurcations": latest.get("c11_refl_bifurcations"),
        "c11_refl_inadequacy": latest.get("c11_refl_inadequacy"),
        "c11_refl_pred_hits": latest.get("c11_refl_pred_hits"),
        "c11_metabolic_sweeps": latest.get("c11_metabolic_sweeps"),
        "c11_earned_quiet_ticks": latest.get("c11_earned_quiet_ticks"),
        "c11_novel_consolidations": latest.get("c11_novel_consolidations"),
        "c11_readmission_turnover": latest.get("c11_readmission_turnover"),
        "c08_cross_region_wakes": latest.get("c08_cross_region_wakes"),
        "c08_region_law_tv": latest.get("c08_region_law_tv"),
        "selected_policy_cos_error": latest.get("selected_policy_cos_error"),
        "mean_cos_error": latest.get("mean_cos_error"),
        "vram_allocated_bytes": latest.get("vram_allocated_bytes"),
        "microscope_count": ms_count,
        "telemetry_rows": len(tl_lines),
        "trajectory_samples": traj,
    }


def run_era(era_name, gpu_idx, duration_sec, fixture, items, extra_args, ckpt_in, ckpt_out):
    run_dir = WORK_DIR / era_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_out:
        ckpt_out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    cmd = [
        BIN,
        "--backend", "cuda", "--device", "0",
        "--fixture", fixture, "--c02-items", items, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--obs-interval-sec", "15", "--microscope-interval-sec", "30",
        "--individual-dir", str(run_dir),
        "--seed", "11604",
        "--duration-sec", str(duration_sec),
    ] + extra_args
    if ckpt_in:
        cmd += ["--world-reset-cursor", "--ckpt-in", str(ckpt_in)]
    if ckpt_out:
        cmd += ["--ckpt-out", str(ckpt_out)]

    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{era_name} failed (rc={p.returncode}): {p.stderr[-500:]}")
    rec = parse_era(run_dir, era_name, dt)
    sel_s = f"{rec['selected_policy_cos_error']:.5f}" if rec["selected_policy_cos_error"] is not None else "None"
    tv_s = f"{rec['c08_region_law_tv']:.4f}" if rec["c08_region_law_tv"] is not None else "None"
    print(f"  [{era_name:22s}] wall={dt:6.1f}s life_s={rec['lifetime_ms']/1000:7.1f} obs={rec['cmod_obs_writes']} "
          f"metSw={rec['c11_metabolic_sweeps']} quietTk={rec['c11_earned_quiet_ticks']} "
          f"novel={rec['c11_novel_consolidations']} turn={rec['c11_readmission_turnover']} "
          f"bops={rec['c09_bilin_ops']} refl={rec['c11_refl_bifurcations']} rfHits={rec['c11_refl_pred_hits']} "
          f"lawTV={tv_s} sel={sel_s} fin={rec['finite_ok']}", flush=True)
    return rec


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ckpt1 = WORK_DIR / "ckpt_e1"
    ckpt2 = WORK_DIR / "ckpt_e2"
    ckpt3 = WORK_DIR / "ckpt_e3"

    print(f"=== Campaign 11 Wave 6D: 45-Minute Uninterrupted Real-Time Multi-World Life (gpu{gpu_idx}) ===", flush=True)
    eras = []
    eras.append(run_era("era1_c05_5m", gpu_idx, 300, C05_FIX, C05_ITEMS,
                        ["--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER], None, ckpt1))
    eras.append(run_era("era2_riverbend_sil_30m", gpu_idx, 1800, RIV_FIX, RIV_ITEMS, [], ckpt1, ckpt2))
    eras.append(run_era("era3_conj_prose_5m", gpu_idx, 300, CONJ_FIX, CONJ_ITEMS, [], ckpt2, ckpt3))
    eras.append(run_era("era4_return_c05_5m", gpu_idx, 300, C05_FIX, C05_ITEMS,
                        ["--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER], ckpt3, None))

    out = {
        "experiment": "c11_wave6d_45min_realtime_life",
        "gpu_index": gpu_idx,
        "clock_mode": "REAL_PHYSICAL_WALL_CLOCK (sim-clock retired)",
        "total_wall_sec": round(sum(e["wall_sec"] for e in eras), 2),
        "eras": eras,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
