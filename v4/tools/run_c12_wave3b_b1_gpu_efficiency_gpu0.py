#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 3B (Tier 3 Living-Engine B=1 GPU Efficiency, gpu0):
Direct A/B measurement of baseline (V4SF v17) vs optimized (V4SF v18 with 1-in-16 sampled
cudaEventRecord timing in cuda_backend.cu) on the ACTUAL living B=1 CUDA ContinuumEngine.

Measures:
  - nsys CUDA API breakdown (cudaEventRecord count & time, cudaMemcpyAsync count & time, cudaLaunchKernel)
  - Engine telemetry (batches completed, host_prep_ms, kernel_ms, h2d_ms, d2h_ms, sweeps)
  - Real GPU power draw (W) and GPU utilization (%) in Active Intake vs Closed Silence.
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

BIN_BASE = "/mnt/work/v4_scratch/builds/continuum_v4_run"
BIN_OPT  = "/mnt/work/v4_scratch/campaign12/builds_v18_final/continuum_v4_run"
C05_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave3b_b1_gpu_efficiency_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave3b_b1_gpu_efficiency_gpu0.json")


def sample_gpu_power(gpu_idx: int, stop_ev: threading.Event, out_samples: list):
    while not stop_ev.is_set():
        p = subprocess.run(
            ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().split(",")]
            if len(parts) == 2:
                try:
                    out_samples.append((float(parts[0]), float(parts[1])))
                except Exception:
                    pass
        stop_ev.wait(1.0)


def parse_nsys_cuda_api(stats_text: str):
    api = {}
    for line in stats_text.splitlines():
        m = re.match(r"^\s*([0-9.]+)\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,.]+)\s+.*\s+(cuda\w+)\s*$", line)
        if m:
            name = m.group(5)
            api[name] = {
                "time_pct": float(m.group(1)),
                "total_ns": int(m.group(2).replace(",", "")),
                "calls": int(m.group(3).replace(",", "")),
                "avg_ns": float(m.group(4).replace(",", "")),
            }
    return api


def run_profiled_arm(label: str, bin_path: str, extra_flags: list, env: dict):
    arm_dir = WORK_DIR / label
    arm_dir.mkdir(parents=True, exist_ok=True)
    nsys_rep = arm_dir / "nsys_active"

    cmd = [
        "nsys", "profile", "--trace=cuda", "--force-overwrite=true",
        "-o", str(nsys_rep),
        bin_path, "--backend", "cuda", "--device", "0",
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(arm_dir / "active"),
        "--ckpt-out", str(arm_dir / "ckpt"), "--ckpt-interval-sec", "15", "--ckpt-burst-mb", "256",
        "--seed", "123101", "--duration-sec", "20",
    ] + extra_flags

    samples = []
    stop_ev = threading.Event()
    th = threading.Thread(target=sample_gpu_power, args=(0, stop_ev, samples), daemon=True)
    th.start()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    stop_ev.set()
    th.join(timeout=3)
    if p.returncode != 0:
        raise RuntimeError(f"{label} active failed: {p.stderr[-400:]}")

    st = subprocess.run(
        ["nsys", "stats", "--report", "cuda_api_sum", f"{nsys_rep}.nsys-rep"],
        capture_output=True, text=True
    )
    api = parse_nsys_cuda_api(st.stdout)
    lat = json.loads((arm_dir / "active" / "v4_telemetry_latest.json").read_text())

    # Silence phase (20s restored closed silence, real power draw)
    sil_samples = []
    stop_ev2 = threading.Event()
    th2 = threading.Thread(target=sample_gpu_power, args=(0, stop_ev2, sil_samples), daemon=True)
    th2.start()
    p2 = subprocess.run([
        bin_path, "--backend", "cuda", "--device", "0",
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--ckpt-in", str(arm_dir / "ckpt"),
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
        "--obs-interval-sec", "99999", "--telemetry-interval", "5",
        "--individual-dir", str(arm_dir / "silence"),
        "--seed", "123101", "--duration-sec", "20",
    ] + extra_flags, env=env, capture_output=True, text=True)
    stop_ev2.set()
    th2.join(timeout=3)
    if p2.returncode != 0:
        raise RuntimeError(f"{label} silence failed: {p2.stderr[-400:]}")
    lat_sil = json.loads((arm_dir / "silence" / "v4_telemetry_latest.json").read_text())

    mean_w_act = sum(x[0] for x in samples) / max(1, len(samples))
    mean_u_act = sum(x[1] for x in samples) / max(1, len(samples))
    mean_w_sil = sum(x[0] for x in sil_samples) / max(1, len(sil_samples))
    mean_u_sil = sum(x[1] for x in sil_samples) / max(1, len(sil_samples))

    return {
        "active_20s": {
            "batches": lat.get("batches_completed"),
            "obs_ingested": lat.get("observed_ingested"),
            "mean_power_w": round(mean_w_act, 2),
            "mean_gpu_util_pct": round(mean_u_act, 2),
            "vram_bytes": lat.get("vram_allocated_bytes"),
            "cuda_api": api,
        },
        "silence_20s": {
            "in_silence": lat_sil.get("in_silence"),
            "obs_ingested": lat_sil.get("observed_ingested"),
            "metabolic_sweeps": lat_sil.get("c11_metabolic_sweeps"),
            "productive_sweeps": lat_sil.get("c11_productive_sweeps"),
            "mean_power_w": round(mean_w_sil, 2),
            "mean_gpu_util_pct": round(mean_u_sil, 2),
        },
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "10m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 3B: Living B=1 GPU Efficiency A/B (gpu0, nsys + real power) ===", flush=True)
    base_res = run_profiled_arm("baseline_v17", BIN_BASE, [], env)
    opt_res  = run_profiled_arm("optimized_v18", BIN_OPT, ["--c12-self-transform"], env)

    for k, r in [("baseline_v17", base_res), ("optimized_v18", opt_res)]:
        ev = r["active_20s"]["cuda_api"].get("cudaEventRecord", {})
        mc = r["active_20s"]["cuda_api"].get("cudaMemcpyAsync", {})
        kl = r["active_20s"]["cuda_api"].get("cudaLaunchKernel", {})
        print(f"  [{k:14s}] batches={r['active_20s']['batches']} "
              f"evRec={ev.get('calls', 0)} ({ev.get('time_pct', 0):.1f}%) "
              f"memcpy={mc.get('calls', 0)} ({mc.get('time_pct', 0):.1f}%) "
              f"launch={kl.get('calls', 0)} | "
              f"actW={r['active_20s']['mean_power_w']}W -> silW={r['silence_20s']['mean_power_w']}W "
              f"(sil={r['silence_20s']['in_silence']})", flush=True)

    out = {"wave": "3B", "experiment": "living_b1_gpu_efficiency_ab_gpu0", "baseline_v17": base_res, "optimized_v18": opt_res}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
