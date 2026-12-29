#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 11A:
60-Minute Uninterrupted Real-Time Pure-Silence Longevity, Earned Quiet & Reflective Survival (gpu1)

Tests whether a single continuously developing individual on RTX 5060 Ti (sm_120) under REAL
PHYSICAL WALL CLOCK (--sim-clock retired):
  - Era 1 ( 3m =  180s): Real Qwen3-0.6B Conjunctive Prose (unlocks refl_bif=1, bops=5, mphi=1) -> ckpt_e1
  - Era 2 (52m = 3120s): 52 UNINTERRUPTED REAL PHYSICAL MINUTES of pure zero-input silence
                         (monitoring every 30s: does refl_bif survive without drift or hallucination?
                          Does earned quiet converge? Does VRAM stay strictly flat? Does turnover stay low?)
  - Era 3 ( 5m =  300s): Wake-up return to Real Conjunctive Prose (retention & rfHits check!)
"""

import json
import os
import pathlib
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_ITEMS = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave11a_60min_silence_gpu1")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave11a_60min_silence_survival_gpu1.json")


def parse_era(run_dir: pathlib.Path, era_name: str, wall_s: float):
    latest = json.loads((run_dir / "v4_telemetry_latest.json").read_text())
    tl_path = run_dir / "telemetry.jsonl"
    tl_lines = [json.loads(l) for l in tl_path.read_text().splitlines() if l.strip()] if tl_path.exists() else []
    ms_path = run_dir / "microscope_samples.jsonl"
    ms_count = sum(1 for l in ms_path.read_text().splitlines() if l.strip()) if ms_path.exists() else 0
    step = max(1, len(tl_lines) // 26)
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
            "mphi": rec.get("c09_meta_phi_ops"),
            "refl_bif": rec.get("c11_refl_bifurcations"),
            "refl_inad": rec.get("c11_refl_inadequacy"),
            "rf_hits": rec.get("c11_refl_pred_hits"),
            "xwk": rec.get("c08_cross_region_wakes"),
            "law_tv": rec.get("c08_region_law_tv"),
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


def run_era(era_name, gpu_idx, duration_sec, extra_args, ckpt_in, ckpt_out):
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
        "--fixture", CONJ_FIX, "--c02-items", CONJ_ITEMS, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--obs-interval-sec", "30", "--microscope-interval-sec", "60",
        "--individual-dir", str(run_dir),
        "--seed", "111101",
        "--duration-sec", str(duration_sec),
    ] + extra_args
    if ckpt_in:
        cmd += ["--ckpt-in", str(ckpt_in)]
    if ckpt_out:
        cmd += ["--ckpt-out", str(ckpt_out), "--ckpt-burst-mb", "256"]

    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{era_name} failed (rc={p.returncode}): {p.stderr[-500:]}")
    rec = parse_era(run_dir, era_name, dt)
    sel_s = f"{rec['selected_policy_cos_error']:.5f}" if rec["selected_policy_cos_error"] is not None else "None"
    tv_s = f"{rec['c08_region_law_tv']:.4f}" if rec["c08_region_law_tv"] is not None else "None"
    print(f"  [{era_name:24s}] wall={dt:6.1f}s life_s={rec['lifetime_ms']/1000:7.1f} obs={rec['cmod_obs_writes']} "
          f"metSw={rec['c11_metabolic_sweeps']} quietTk={rec['c11_earned_quiet_ticks']} "
          f"novel={rec['c11_novel_consolidations']} turn={rec['c11_readmission_turnover']} "
          f"bops={rec['c09_bilin_ops']} refl={rec['c11_refl_bifurcations']} inad={rec['c11_refl_inadequacy']} "
          f"rfHits={rec['c11_refl_pred_hits']} lawTV={tv_s} sel={sel_s} fin={rec['finite_ok']}", flush=True)
    return rec


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ckpt1 = WORK_DIR / "ckpt_e1"
    ckpt2 = WORK_DIR / "ckpt_e2"

    print(f"=== Campaign 11 Wave 11A: 60-Min Real-Time Pure-Silence Reflective Survival (gpu{gpu_idx}) ===", flush=True)
    eras = []
    # Era 1: 3m experience on real conjunctive prose (ingests all 480 items + brief silence -> unlocks refl_bif=1)
    eras.append(run_era("era1_conj_prose_3m", gpu_idx, 180, [], None, ckpt1))
    # Era 2: 52m PURE ZERO-INPUT SILENCE (do NOT pass --world-reset-cursor so cursor stays at EOF -> 0 new obs!)
    eras.append(run_era("era2_pure_silence_52m", gpu_idx, 3120, [], ckpt1, ckpt2))
    # Era 3: 5m wake-up return to real conjunctive prose (--world-reset-cursor -> fresh pass after 52m silence!)
    eras.append(run_era("era3_wakeup_conj_5m", gpu_idx, 300, ["--world-reset-cursor"], ckpt2, None))

    out = {
        "experiment": "c11_wave11a_60min_silence_survival",
        "gpu_index": gpu_idx,
        "clock_mode": "REAL_PHYSICAL_WALL_CLOCK (sim-clock retired)",
        "total_wall_sec": round(sum(e["wall_sec"] for e in eras), 2),
        "eras": eras,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
