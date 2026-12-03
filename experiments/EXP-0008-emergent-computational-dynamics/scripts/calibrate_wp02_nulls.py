#!/usr/bin/env python3
"""
Calibrate dynamic-null detector thresholds on DISJOINT real shuffled_M1 trajectories
(seeds {211, 223, 227} — strictly separate from WP-FOLLOWUP-02 test seeds {307, 311, 313, 317}).
"""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CALIB_SEEDS = [211, 223, 227]


def run_one(worker_bin, tmp_dir, sub, var, N, D, seed, wall_sec):
    tid = f"cal_{sub}_N{N}_s{seed}"
    cmd = [
        worker_bin,
        "--substrate", sub,
        "--variant", var,
        "--input-mode", "shuffled_M1",
        "--task-id", tid,
        "--artifact-dir", str(tmp_dir),
        "--n", str(N),
        "--d", str(D),
        "--seed", str(seed),
        "--cond-id", "900",
        "--e-target", "50000000000",
        "--t-horizon", "5000000.0",
        "--max-wall-sec", str(wall_sec),
        "--cusum-thresh", "1e9",
        "--kl-thresh", "1e9",
        "--no-milestones",
    ]
    subprocess.run(cmd, check=False)
    sp = Path(tmp_dir) / tid / "summary.json"
    return json.loads(sp.read_text()) if sp.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-bin", default="./build/exp0008_worker")
    ap.add_argument("--wall-sec", type=float, default=12.0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    cells = [
        ("seprs", "norm_s_transport", 10000, 16),
        ("hpf", "V2_slow_decay", 1000, 16),
        ("hpf", "V2_slow_decay", 10000, 16),
        ("c3", "r3_ecological", 64, 64),
    ]

    out = {
        "method": "disjoint_real_shuffled_M1_calibration_1.25x_max",
        "calibration_seeds": CALIB_SEEDS,
        "wall_sec_per_seed": args.wall_sec,
    }
    with tempfile.TemporaryDirectory(prefix="exp0008_wp02_cal_") as td:
        jobs = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            for sub, var, N, D in cells:
                for sd in CALIB_SEEDS:
                    jobs.append((sub, N, sd, ex.submit(run_one, args.worker_bin, td, sub, var, N, D, sd, args.wall_sec)))
            by_key = {}
            for sub, N, sd, fut in jobs:
                rec = fut.result()
                by_key.setdefault(f"{sub}_N{N}", []).append(rec)

        for key, recs in by_key.items():
            sub = key.split("_")[0]
            max_c = max((float(r.get("max_cusum_seen", 0.0)) for r in recs), default=10.0)
            max_k = max((float(r.get("max_kl_seen", 0.0)) for r in recs), default=0.1)
            entry = {
                "cusum_thresh": round(max(12.0, max_c * 1.25), 4),
                "kl_thresh": round(max(0.05, max_k * 1.25), 6),
                "observed_max_cusum": round(max_c, 4),
                "observed_max_kl": round(max_k, 6),
                "n_seeds": len(recs),
                "mean_n_executed": round(sum(int(r.get("n_executed", 0)) for r in recs) / max(1, len(recs)), 1),
                "mean_t_sim": round(sum(float(r.get("t_sim", 0.0)) for r in recs) / max(1, len(recs)), 2),
            }
            out[key] = entry
            if sub not in out:
                out[sub] = entry

    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
