#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 15C:
Real B=1 Living-Engine GPU Efficiency, Sync/Transfer Breakdown & Useful-Activity Ratio.

Measures the ACTUAL B=1 living ContinuumEngine (continuum_v4_run --backend cuda) across:
  Phase A: 30s Active Intake + Endogenous Reflection (StoryWorld, obs-interval 1s)
  Phase B: 30s Post-Settling Silence / Genuine Earned Quiet (ckpt-in from Phase A, obs-interval 999s)
  Phase C: 15s nsys CUDA API + Kernel + Memcpy profile on real B=1 living engine

Uses native V4 GPU leasing (rlease) cleanly without overriding V4_GPU_LEASE.
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LED = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave15c_b1_gpu_efficiency")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave15c_living_b1_gpu_efficiency.json")


def parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {}


def sample_gpu_util(gpu_idx, proc):
    samples = []
    while proc.poll() is None:
        try:
            r = subprocess.run(
                ["nvidia-smi", f"--id={gpu_idx}",
                 "--query-gpu=utilization.gpu,memory.used,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().split(",")]
                if len(parts) >= 3:
                    samples.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except Exception:
            pass
        time.sleep(1.0)
    if not samples:
        return {"gpu_util_mean_pct": 0.0, "vram_used_mean_mb": 0.0, "power_mean_w": 0.0, "n_samples": 0}
    n = len(samples)
    return {
        "gpu_util_mean_pct": round(sum(s[0] for s in samples) / n, 2),
        "vram_used_mean_mb": round(sum(s[1] for s in samples) / n, 1),
        "power_mean_w": round(sum(s[2] for s in samples) / n, 2),
        "n_samples": n,
    }


def extract_metrics(j, wall_s, smi):
    met = int(j.get("c11_metabolic_sweeps", 0))
    prod = int(j.get("c11_productive_sweeps", 0))
    batches = int(j.get("batches_executed", 0))
    b_safe = max(1, batches)
    return {
        "wall_s": round(wall_s, 2),
        "tick": int(j.get("tick", 0)),
        "obs_ingested": int(j.get("observed_ingested", 0)),
        "cmod_obs_writes": int(j.get("cmod_obs_writes", 0)),
        "c11_metabolic_sweeps": met,
        "c11_productive_sweeps": prod,
        "productive_sweep_ratio": round(prod / max(1, met), 4),
        "c11_earned_quiet_ticks": int(j.get("c11_earned_quiet_ticks", 0)),
        "c11_refl_bifurcations": int(j.get("c11_refl_bifurcations", 0)),
        "batches": batches,
        "batches_per_sec": round(batches / max(0.1, wall_s), 2),
        "host_prep_us_per_batch": round(1000.0 * float(j.get("host_prep_ms", 0.0)) / b_safe, 2),
        "h2d_us_per_batch": round(1000.0 * float(j.get("h2d_ms", 0.0)) / b_safe, 2),
        "kernel_us_per_batch": round(1000.0 * float(j.get("kernel_ms", 0.0)) / b_safe, 2),
        "d2h_us_per_batch": round(1000.0 * float(j.get("d2h_ms", 0.0)) / b_safe, 2),
        "poll_wait_us_per_batch": round(1000.0 * float(j.get("poll_wait_ms", 0.0)) / b_safe, 2),
        "prep_ms_total": round(float(j.get("prep_ms", 0.0)), 2),
        "idle_ms_total": round(float(j.get("idle_ms", 0.0)), 2),
        "vram_allocated_mb": round(float(j.get("vram_allocated_bytes", 0)) / (1024.0 * 1024.0), 2),
        "nvidia_smi": smi,
        "all_finite": bool(j.get("finite_ok", False)),
    }


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    pA_dir = WORK_DIR / "phaseA_active"
    pB_dir = WORK_DIR / "phaseB_quiet"
    ckA = WORK_DIR / "ckpt_A"
    for d in [pA_dir, pB_dir, ckA]:
        d.mkdir(parents=True, exist_ok=True)

    # Acquire a single clean rlease for the entire Wave 15C script and pass V4_GPU_LEASE=off to child processes
    res_name = f"gpu{gpu_idx}"
    lease_proc = subprocess.run(
        ["/home/olostan/.local/bin/rlease", "acquire", res_name, "--ttl", "10m"],
        capture_output=True, text=True
    )
    if lease_proc.returncode != 0:
        print(f"Failed to acquire {res_name}: {lease_proc.stderr}", file=sys.stderr)
        sys.exit(1)
    lease_id = lease_proc.stdout.strip().splitlines()[0].strip()
    print(f"=== Campaign 11 Wave 15C: Real B=1 Living-Engine GPU Efficiency ({res_name}, lease={lease_id}) ===")

    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    try:
        common = [
            BIN, "--backend", "cuda", "--device", "0",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
            "--c11-reflective", "--enable-silence-consolidation", "--seed", "111530",
        ]

        # Phase A: 30s Active Intake + Reflection
        cmdA = common + [
            "--fixture", C05_FIX, "--c02-items", C05_IT,
            "--c02-split", "all", "--obs-interval-sec", "1", "--microscope-interval-sec", "10",
            "--individual-dir", str(pA_dir), "--ckpt-out", str(ckA),
            "--ckpt-interval-sec", "20", "--ckpt-burst-mb", "256",
            "--duration-sec", "30",
        ]
        t0 = time.monotonic()
        pA = subprocess.Popen(cmdA, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        smiA = sample_gpu_util(gpu_idx, pA)
        outA, errA = pA.communicate()
        wA = time.monotonic() - t0
        jA = json.loads((pA_dir / "v4_telemetry_latest.json").read_text()) if (pA_dir / "v4_telemetry_latest.json").exists() else {}
        mA = extract_metrics(jA, wA, smiA)
        print(f"  [Phase A Active 30s] batches={mA['batches']} ({mA['batches_per_sec']}/s) "
              f"prep={mA['host_prep_us_per_batch']}us h2d={mA['h2d_us_per_batch']}us "
              f"kern={mA['kernel_us_per_batch']}us d2h={mA['d2h_us_per_batch']}us "
              f"prod={mA['c11_productive_sweeps']}/{mA['c11_metabolic_sweeps']} ({mA['productive_sweep_ratio']:.1%}) "
              f"GPU={smiA['gpu_util_mean_pct']}% {smiA['power_mean_w']}W")

        # Phase B: 30s Pure Silence / Genuine Earned Quiet
        cmdB = common + [
            "--fixture", C05_FIX, "--c02-items", C05_IT,
            "--c02-split", "all", "--ckpt-in", str(ckA), "--obs-interval-sec", "999",
            "--microscope-interval-sec", "10", "--individual-dir", str(pB_dir), "--duration-sec", "30",
        ]
        t0 = time.monotonic()
        pB = subprocess.Popen(cmdB, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        smiB = sample_gpu_util(gpu_idx, pB)
        outB, errB = pB.communicate()
        wB = time.monotonic() - t0
        jB = json.loads((pB_dir / "v4_telemetry_latest.json").read_text()) if (pB_dir / "v4_telemetry_latest.json").exists() else {}
        mB = extract_metrics(jB, wB, smiB)
        print(f"  [Phase B Quiet  30s] batches={mB['batches']} ({mB['batches_per_sec']}/s) "
              f"prod={mB['c11_productive_sweeps']}/{mB['c11_metabolic_sweeps']} "
              f"quietTk={mB['c11_earned_quiet_ticks']} GPU={smiB['gpu_util_mean_pct']}% {smiB['power_mean_w']}W")

        # Phase C: 12s nsys profile on real B=1 Active Living Engine (if nsys is available)
        nsys_summary = {"available": False}
        nsys_bin = "/usr/local/cuda/bin/nsys"
        if not os.path.exists(nsys_bin):
            nsys_bin = "nsys"
        rep_base = str(WORK_DIR / "b1_living_nsys")
        try:
            cmdC = [
                nsys_bin, "profile", "--force-overwrite=true", "-o", rep_base,
                "--stats=true", "--trace=cuda"
            ] + common + [
                "--fixture", C05_FIX, "--c02-items", C05_IT,
                "--c02-split", "all", "--obs-interval-sec", "1", "--no-telemetry",
                "--duration-sec", "12",
            ]
            rC = subprocess.run(cmdC, env=env, capture_output=True, text=True, timeout=60)
            if rC.returncode == 0:
                nsys_summary["available"] = True
                # Extract top lines of cuda_api_sum, cuda_gpu_kern_sum, cuda_gpu_mem_time_sum
                lines = (rC.stdout + "\n" + rC.stderr).splitlines()
                tail_excerpt = [ln for ln in lines if ("cudaEvent" in ln or "cudaMemcpy" in ln or "cudaLaunch" in ln
                                                        or "v4_batch_kernel" in ln or "Device-to-Host" in ln or "Host-to-Device" in ln)][:25]
                nsys_summary["key_lines"] = tail_excerpt
                print(f"  [Phase C nsys 12s] captured {len(tail_excerpt)} CUDA API/kernel/memcpy lines")
            else:
                nsys_summary["error"] = rC.stderr[:300]
        except Exception as e:
            nsys_summary["error"] = str(e)

        out = {
            "wave": "15C",
            "experiment": "real_b1_living_engine_gpu_efficiency_and_useful_activity",
            "gpu_resource": res_name,
            "phaseA_active_30s": mA,
            "phaseB_quiet_30s": mB,
            "phaseC_nsys_12s": nsys_summary,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved {OUT_JSON}")
    finally:
        subprocess.run(["/home/olostan/.local/bin/rlease", "release", lease_id],
                       capture_output=True, text=True)


if __name__ == "__main__":
    main()
