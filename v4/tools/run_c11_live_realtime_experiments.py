#!/usr/bin/env python3
"""Campaign 11 Wave 3A & 3B Live Real-Time CUDA Experiments (ZERO --sim-clock!)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"

RB_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"

KEYS = [
    "tick", "lifetime_ms", "observed_ingested", "selected_policy_cos_error",
    "c08_durable_slots", "c08_chained_discoveries", "c08_cross_region_wakes",
    "c08_region_law_tv", "c08_mod_sat", "c08_regions_resting",
    "c09_bilin_ops", "c09_meta_phi_ops", "c09_bilin_pred_hits", "c09_durable_read_hits",
    "c10_geom_inquiries", "c05_live_inquiries", "c05_inquiry_target_hits",
    "c11_refl_bifurcations", "c11_refl_inadequacy", "c11_refl_pred_hits",
    "c11_refl_inquiries", "c11_novel_consolidations", "c11_readmission_turnover",
    "c11_metabolic_sweeps", "c11_earned_quiet_ticks", "c11_migrated_from_v16",
    "finite_ok", "nonfinite_rejects"
]


def parse_last_json(stdout: str) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {}


def run_one(args_list, env):
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args_list, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"continuum_v4_run failed (rc={p.returncode}): {p.stderr[-400:]}")
    d = parse_last_json(p.stdout)
    out = {k: d.get(k) for k in KEYS}
    out["wall_sec"] = round(dt, 3)
    return out


def run_wave3a(gpu_idx: int):
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    # 1. Verify --sim-clock is strictly retired (exit code 2)
    p_dep = subprocess.run([BIN, "--sim-clock"], env=env, capture_output=True, text=True)
    sim_clock_retired_ok = (p_dep.returncode == 2 and "retired" in p_dep.stderr.lower())
    print(f"[Wave 3A] --sim-clock retired check: rc={p_dep.returncode} ok={sim_clock_retired_ok}", flush=True)

    seeds = [11101, 11102, 11103]
    arms = [
        ("LOW_10HZ_CAP", 10),
        ("HIGH_UNTHROTTLED", 0),
    ]
    results = {"experiment": "c11_wave3a_live_realtime_metabolism_gpu0",
               "gpu_index": gpu_idx,
               "sim_clock_retired_ok": sim_clock_retired_ok,
               "duration_sec_per_run": 90,
               "runs": []}

    for seed in seeds:
        for arm_name, max_hz in arms:
            cmd = [
                "--backend", "cuda", "--device", "0",
                "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all",
                "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
                "--c07-recon-law", "explanatory",
                "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
                "--c11-max-metabolic-hz", str(max_hz),
                "--enable-silence-consolidation",
                "--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER,
                "--seed", str(seed), "--duration-sec", "90", "--no-telemetry"
            ]
            r = run_one(cmd, env)
            r["seed"] = seed
            r["arm"] = arm_name
            r["max_metabolic_hz"] = max_hz
            results["runs"].append(r)
            print(f"  [W3A seed={seed} {arm_name:16s}] wall={r['wall_sec']:.1f}s obs={r['observed_ingested']} "
                  f"metSw={r['c11_metabolic_sweeps']} quietTk={r['c11_earned_quiet_ticks']} "
                  f"slots={r['c08_durable_slots']} novel={r['c11_novel_consolidations']} "
                  f"turn={r['c11_readmission_turnover']} xwk={r['c08_cross_region_wakes']} "
                  f"lawTV={r['c08_region_law_tv']:.4f} sel={r['selected_policy_cos_error']:.5f} fin={r['finite_ok']}",
                  flush=True)

    # Aggregate summary
    agg = {}
    for arm_name, _ in arms:
        sub = [x for x in results["runs"] if x["arm"] == arm_name]
        agg[arm_name] = {
            "mean_wall_sec": sum(x["wall_sec"] for x in sub) / len(sub),
            "mean_obs": sum(x["observed_ingested"] for x in sub) / len(sub),
            "mean_metabolic_sweeps": sum(x["c11_metabolic_sweeps"] for x in sub) / len(sub),
            "mean_earned_quiet_ticks": sum(x["c11_earned_quiet_ticks"] for x in sub) / len(sub),
            "mean_slots": sum(x["c08_durable_slots"] for x in sub) / len(sub),
            "mean_novel_consolidations": sum(x["c11_novel_consolidations"] for x in sub) / len(sub),
            "mean_readmission_turnover": sum(x["c11_readmission_turnover"] for x in sub) / len(sub),
            "mean_xwk": sum(x["c08_cross_region_wakes"] for x in sub) / len(sub),
            "mean_law_tv": sum(x["c08_region_law_tv"] for x in sub) / len(sub),
            "mean_sel_err": sum(x["selected_policy_cos_error"] for x in sub) / len(sub),
            "all_finite": all(bool(x["finite_ok"]) for x in sub),
        }
    results["summary"] = agg
    out_path = Path("docs/campaign11_evidence/wave3a_live_realtime_metabolism_gpu0.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[Wave 3A] Saved {out_path}", flush=True)


def run_wave3b(gpu_idx: int, era2_sec: int = 900):
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    base = Path("/mnt/work/v4_scratch/campaign11/wave3b_20m_realtime")
    base.mkdir(parents=True, exist_ok=True)
    e1_dir = base / "era1_c05"
    e2_dir = base / "era2_riverbend_long"
    e3_dir = base / "era3_return_c05"
    ckpt1 = base / "ckpt_e1"
    ckpt2 = base / "ckpt_e2"
    for p in [e1_dir, e2_dir, e3_dir, ckpt1, ckpt2]:
        p.mkdir(parents=True, exist_ok=True)

    print(f"[Wave 3B] Starting 3-Era Real-Time Life on gpu{gpu_idx} (Era1=120s, Era2={era2_sec}s, Era3=120s)...", flush=True)

    # Era 1: StoryWorld C05 (120 real seconds)
    r1 = run_one([
        "--backend", "cuda", "--device", "0",
        "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER,
        "--individual-dir", str(e1_dir), "--ckpt-out", str(ckpt1),
        "--obs-interval-sec", "5", "--microscope-interval-sec", "5",
        "--seed", "11201", "--duration-sec", "120"
    ], env)
    print(f"  [W3B Era1 StoryWorld C05] wall={r1['wall_sec']}s obs={r1['observed_ingested']} "
          f"metSw={r1['c11_metabolic_sweeps']} slots={r1['c08_durable_slots']} "
          f"novel={r1['c11_novel_consolidations']} turn={r1['c11_readmission_turnover']} "
          f"xwk={r1['c08_cross_region_wakes']} sel={r1['selected_policy_cos_error']:.5f} fin={r1['finite_ok']}",
          flush=True)

    # Era 2: Riverbend C05 Long + Extended Real-Time Zero-Input Silence (era2_sec real seconds!)
    r2 = run_one([
        "--backend", "cuda", "--device", "0",
        "--fixture", RB_FIX, "--c02-items", RB_ITEMS, "--c02-split", "all", "--world-reset-cursor",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LEDGER,
        "--individual-dir", str(e2_dir), "--ckpt-in", str(ckpt1), "--ckpt-out", str(ckpt2),
        "--obs-interval-sec", "10", "--microscope-interval-sec", "10",
        "--seed", "11201", "--duration-sec", str(era2_sec)
    ], env)
    print(f"  [W3B Era2 Riverbend+Sil ] wall={r2['wall_sec']}s obs={r2['observed_ingested']} "
          f"metSw={r2['c11_metabolic_sweeps']} quietTk={r2['c11_earned_quiet_ticks']} "
          f"slots={r2['c08_durable_slots']} novel={r2['c11_novel_consolidations']} "
          f"turn={r2['c11_readmission_turnover']} xwk={r2['c08_cross_region_wakes']} "
          f"lawTV={r2['c08_region_law_tv']:.4f} sel={r2['selected_policy_cos_error']:.5f} fin={r2['finite_ok']}",
          flush=True)

    # Era 3: Return to StoryWorld C05 (120 real seconds)
    r3 = run_one([
        "--backend", "cuda", "--device", "0",
        "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all", "--world-reset-cursor",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER,
        "--individual-dir", str(e3_dir), "--ckpt-in", str(ckpt2),
        "--obs-interval-sec", "5", "--microscope-interval-sec", "5",
        "--seed", "11201", "--duration-sec", "120"
    ], env)
    sel3_s = f"{r3['selected_policy_cos_error']:.5f}" if r3.get("selected_policy_cos_error") is not None else "None"
    print(f"  [W3B Era3 Return C05    ] wall={r3['wall_sec']}s obs={r3['observed_ingested']} "
          f"metSw={r3['c11_metabolic_sweeps']} slots={r3['c08_durable_slots']} "
          f"novel={r3['c11_novel_consolidations']} turn={r3['c11_readmission_turnover']} "
          f"xwk={r3['c08_cross_region_wakes']} sel={sel3_s} fin={r3['finite_ok']}",
          flush=True)

    # Compact trajectory sampling from Era 2 telemetry.jsonl
    traj = []
    tj_path = e2_dir / "telemetry.jsonl"
    if tj_path.exists():
        lines = tj_path.read_text().strip().splitlines()
        step = max(1, len(lines) // 20)
        for ln in lines[::step]:
            try:
                d = json.loads(ln)
                traj.append({k: d.get(k) for k in [
                    "lifetime_ms", "observed_ingested", "c11_metabolic_sweeps",
                    "c11_earned_quiet_ticks", "c08_durable_slots",
                    "c11_novel_consolidations", "c11_readmission_turnover",
                    "c08_cross_region_wakes", "c08_region_law_tv", "c08_mod_sat",
                    "c08_regions_resting", "selected_policy_cos_error"
                ]})
            except Exception:
                pass

    mic_count = 0
    for ddir in [e1_dir, e2_dir, e3_dir]:
        mp = ddir / "microscope_samples.jsonl"
        if mp.exists():
            mic_count += sum(1 for _ in mp.open())

    out = {
        "experiment": "c11_wave3b_20min_realtime_life_gpu1",
        "gpu_index": gpu_idx,
        "total_real_wall_sec": round(r1["wall_sec"] + r2["wall_sec"] + r3["wall_sec"], 2),
        "microscope_captures": mic_count,
        "era1_c05": r1,
        "era2_riverbend_and_silence": r2,
        "era3_return_c05": r3,
        "era2_trajectory_samples": traj,
    }
    out_path = Path("docs/campaign11_evidence/wave3b_20min_realtime_life_gpu1.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Wave 3B] Saved {out_path} (total wall={out['total_real_wall_sec']}s, mic={mic_count})", flush=True)


def run_wave5b(gpu_idx: int):
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    runs = []
    for seed in [11101, 11102, 11103]:
        r = run_one([
            "--backend", "cuda", "--device", "0",
            "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory",
            "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
            "--c11-max-metabolic-hz", "0",
            "--enable-silence-consolidation",
            "--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LEDGER,
            "--seed", str(seed), "--duration-sec", "90", "--no-telemetry"
        ], env)
        r["seed"] = seed
        runs.append(r)
        print(f"  [W5B SENSORY_GATED seed={seed}] wall={r['wall_sec']:.1f}s obs={r['observed_ingested']} "
              f"metSw={r['c11_metabolic_sweeps']} quietTk={r['c11_earned_quiet_ticks']} "
              f"slots={r['c08_durable_slots']} novel={r['c11_novel_consolidations']} "
              f"turn={r['c11_readmission_turnover']} xwk={r['c08_cross_region_wakes']} "
              f"lawTV={r['c08_region_law_tv']:.4f} sel={r['selected_policy_cos_error']:.5f} fin={r['finite_ok']}",
              flush=True)
    out = {
        "experiment": "c11_wave5b_sensory_gated_metabolism_gpu0",
        "runs": runs,
        "mean_metabolic_sweeps": sum(x["c11_metabolic_sweeps"] for x in runs) / len(runs),
        "mean_novel": sum(x["c11_novel_consolidations"] for x in runs) / len(runs),
        "mean_turnover": sum(x["c11_readmission_turnover"] for x in runs) / len(runs),
        "mean_xwk": sum(x["c08_cross_region_wakes"] for x in runs) / len(runs),
        "mean_law_tv": sum(x["c08_region_law_tv"] for x in runs) / len(runs),
        "mean_sel_err": sum(x["selected_policy_cos_error"] for x in runs) / len(runs),
        "all_finite": all(bool(x["finite_ok"]) for x in runs),
    }
    out_path = Path("docs/campaign11_evidence/wave5b_sensory_gated_metabolism_gpu0.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Wave 5B] mean_sel={out['mean_sel_err']:.5f} mean_metSw={out['mean_metabolic_sweeps']:.0f} "
          f"mean_novel={out['mean_novel']:.1f} mean_turn={out['mean_turnover']:.1f} "
          f"mean_xwk={out['mean_xwk']:.1f} mean_lawTV={out['mean_law_tv']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["3a", "3b", "5b"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--era2-sec", type=int, default=900)
    args = ap.parse_args()
    if args.wave == "3a":
        run_wave3a(args.gpu)
    elif args.wave == "5b":
        run_wave5b(args.gpu)
    else:
        run_wave3b(args.gpu, args.era2_sec)
