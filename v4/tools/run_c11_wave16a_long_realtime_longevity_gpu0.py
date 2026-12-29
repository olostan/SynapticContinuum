#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 16A:
30-Minute Post-Fix Real-Time Multi-World Longevity & I119 Microscope Verification (gpu0).

Schedule (30 minutes continuous individual lineage across V4SF v17 + VC11 v2 checkpoints):
  Era 1 ( 3 min): StoryWorld active development (obs every 10s, microscope every 30s)
  Era 2 ( 7 min): Riverbend multi-world shift   (obs every 10s, microscope every 30s)
  Era 3 (20 min): Pure-silence endogenous life  (obs every 9999s, microscope every 30s)

Verifies:
  - Zero SCHEDULER_SPIN_PLATEAU and zero QMC_DEGENERATION_COLLAPSE across 30 minutes
  - Productive development in active/consolidation windows followed by genuine earned quiet
  - Healthy 3-regime QMC distribution and high productive-sweep ratio
  - 100% finite state and lossless V4SF v17 + VC11 v2 checkpoint continuity
"""

import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as diag

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LED = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RIV_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_IT  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave16a_longevity_30m_gpu0")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave16a_long_realtime_longevity_30m_gpu0.json")


def parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {}


def summarize_era(name, j, dur_target_s, tel_path):
    met = int(j.get("c11_metabolic_sweeps", 0))
    prod = int(j.get("c11_productive_sweeps", 0))
    diag_res = diag.classify_trace(tel_path) if tel_path.exists() else {}
    sel = j.get("selected_policy_cos_error")
    return {
        "era": name,
        "duration_target_s": float(dur_target_s),
        "lifetime_ms": int(j.get("lifetime_ms", 0)),
        "obs_ingested": int(j.get("observed_ingested", 0)),
        "cmod_obs_writes": int(j.get("cmod_obs_writes", 0)),
        "c09_bilin_ops": int(j.get("c09_bilin_ops", 0)),
        "c11_refl_bifurcations": int(j.get("c11_refl_bifurcations", 0)),
        "c11_depth2_bifurcations": int(j.get("c11_depth2_bifurcations", 0)),
        "c11_novel_consolidations": int(j.get("c11_novel_consolidations", 0)),
        "c11_readmission_turnover": int(j.get("c11_readmission_turnover", 0)),
        "c11_metabolic_sweeps": met,
        "c11_productive_sweeps": prod,
        "productive_sweep_ratio": round(prod / max(1, met), 4),
        "c11_earned_quiet_ticks": int(j.get("c11_earned_quiet_ticks", 0)),
        "c08_rest_ticks": int(j.get("c08_rest_ticks", 0)),
        "c08_rehearsals": int(j.get("c08_rehearsals", 0)),
        "qmc_hist": [
            int(j.get("c11_qmc_reg_0", 0)),
            int(j.get("c11_qmc_reg_1", 0)),
            int(j.get("c11_qmc_reg_2", 0)),
        ],
        "selected_policy_cos_error": round(float(sel), 6) if sel is not None else None,
        "vram_allocated_bytes": int(j.get("vram_allocated_bytes", 0)),
        "all_finite": bool(j.get("finite_ok", False)),
        "i119_microscope": {
            "n_windows": diag_res.get("n_windows", 0),
            "label_counts": diag_res.get("label_counts", {}),
            "first_spin_sec": diag_res.get("first_spin_sec"),
            "first_qmc_collapse_sec": diag_res.get("first_qmc_collapse_sec"),
        },
    }


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    res_name = f"gpu{gpu_idx}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    dirs = {k: WORK_DIR / k for k in ["era1_story_3m", "era2_river_7m", "era3_silence_20m", "ckpt_e1", "ckpt_e2", "ckpt_e3"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    lease_proc = subprocess.run(
        ["/home/olostan/.local/bin/rlease", "acquire", res_name, "--ttl", "40m"],
        capture_output=True, text=True
    )
    if lease_proc.returncode != 0:
        print(f"Failed to acquire {res_name}: {lease_proc.stderr}", file=sys.stderr)
        sys.exit(1)
    lease_id = lease_proc.stdout.strip().splitlines()[0].strip()
    print(f"=== Campaign 11 Wave 16A: 30-Min Post-Fix Real-Time Longevity ({res_name}, lease={lease_id}) ===", flush=True)

    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    common = [
        BIN, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--enable-silence-consolidation", "--seed", "111601",
    ]

    eras_spec = [
        ("era1_story_3m", 180, [
            "--fixture", C05_FIX, "--c02-items", C05_IT,
            "--c02-split", "all", "--obs-interval-sec", "10", "--microscope-interval-sec", "30",
            "--individual-dir", str(dirs["era1_story_3m"]), "--ckpt-out", str(dirs["ckpt_e1"]), "--ckpt-burst-mb", "256",
        ]),
        ("era2_river_7m", 420, [
            "--fixture", RIV_FIX, "--c02-items", RIV_IT,
            "--c02-split", "all", "--world-reset-cursor", "--ckpt-in", str(dirs["ckpt_e1"]),
            "--obs-interval-sec", "10", "--microscope-interval-sec", "30",
            "--individual-dir", str(dirs["era2_river_7m"]), "--ckpt-out", str(dirs["ckpt_e2"]), "--ckpt-burst-mb", "256",
        ]),
        ("era3_silence_20m", 1200, [
            "--fixture", RIV_FIX, "--c02-items", RIV_IT,
            "--c02-split", "all", "--ckpt-in", str(dirs["ckpt_e2"]),
            "--obs-interval-sec", "9999", "--microscope-interval-sec", "30",
            "--individual-dir", str(dirs["era3_silence_20m"]), "--ckpt-out", str(dirs["ckpt_e3"]), "--ckpt-burst-mb", "256",
        ]),
    ]

    results = []
    try:
        for name, dur, extra in eras_spec:
            t0 = time.monotonic()
            r = subprocess.run(common + extra + ["--duration-sec", str(dur)],
                               env=env, capture_output=True, text=True)
            wall_s = time.monotonic() - t0
            if r.returncode != 0:
                raise RuntimeError(f"{name} failed (rc={r.returncode}): {r.stderr[-400:]}")
            j = json.loads((dirs[name] / "v4_telemetry_latest.json").read_text())
            s = summarize_era(name, j, dur, dirs[name] / "telemetry.jsonl")
            results.append(s)
            print(f"  [{name}] obs={s['obs_ingested']} bops={s['c09_bilin_ops']} refl={s['c11_refl_bifurcations']} "
                  f"metSw={s['c11_metabolic_sweeps']} prodSw={s['c11_productive_sweeps']} ({s['productive_sweep_ratio']:.1%}) "
                  f"quietTk={s['c11_earned_quiet_ticks']} qmc={tuple(s['qmc_hist'])} fin={s['all_finite']}", flush=True)
            print(f"    I119={s['i119_microscope']['label_counts']} spin={s['i119_microscope']['first_spin_sec']} "
                  f"qmc_col={s['i119_microscope']['first_qmc_collapse_sec']}", flush=True)

        out = {
            "wave": "16A",
            "experiment": "post_fix_30min_realtime_longevity_and_i119_microscope",
            "gpu_resource": res_name,
            "eras": results,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run(["/home/olostan/.local/bin/rlease", "release", lease_id],
                       capture_output=True, text=True)


if __name__ == "__main__":
    main()
