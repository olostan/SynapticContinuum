#!/usr/bin/env python3
"""
EXP-0012 SO-09: Lightweight Sep-CMA-ES Evolution Driver
Evolves shared parameter vector theta for HopfieldFastWeightContinuum (hfc)
or DeltaModField (dmf) on discovery common_world_v1.json (e.g. 19501..19504).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

HFC_SPEC = [
    ("alpha_s", 0.50, 0.99, 0.90),
    ("alpha_c", 0.20, 0.95, 0.65),
    ("alpha_c_decay", 0.002, 0.15, 0.02),
    ("alpha_ctx_bind", 0.50, 5.00, 2.50),
    ("eta_fast", 0.10, 1.20, 0.55),
    ("decay_fast", 0.001, 0.12, 0.015),
    ("eta_slow", 0.005, 0.25, 0.05),
    ("decay_slow", 0.0001, 0.01, 0.0005),
    ("eta_replay", 0.01, 0.35, 0.08),
    ("gamma_hop", 0.10, 1.50, 0.75),
    ("beta_hop", 2.0, 22.0, 10.0),
    ("eta_hop", 0.10, 0.95, 0.70),
    ("alpha_settle", 0.25, 0.95, 0.75),
    ("hab_rate", 0.02, 0.35, 0.12),
]

DMF_SPEC = [
    ("alpha_a", 0.15, 0.90, 0.55),
    ("alpha_z", 0.05, 0.50, 0.22),
    ("alpha_ctx", 0.005, 0.15, 0.025),
    ("alpha_ctx_sens", 0.02, 0.35, 0.08),
    ("beta_ctx", 0.50, 5.00, 2.00),
    ("alpha_c", 0.05, 0.60, 0.22),
    ("gamma_rec", 0.50, 3.00, 1.60),
    ("gamma_proto", 0.01, 1.50, 0.15),
    ("eta_fast", 0.02, 0.60, 0.16),
    ("decay_fast", 0.00005, 0.05, 0.0002),
    ("eta_slow", 0.01, 0.30, 0.08),
    ("eta_replay", 0.05, 0.80, 0.35),
    ("settle_alpha", 0.30, 0.98, 0.85),
    ("w_rec_gain", 0.50, 2.50, 1.15),
]


def vec_to_dict(x: List[float], spec: List[Tuple[str, float, float, float]]) -> Dict[str, float]:
    out = {}
    for i, (name, lo, hi, _) in enumerate(spec):
        xi = max(-8.0, min(8.0, x[i]))
        u = 1.0 / (1.0 + math.exp(-xi))
        out[name] = float(lo + (hi - lo) * u)
    return out


def dict_to_vec(spec: List[Tuple[str, float, float, float]]) -> List[float]:
    x = [0.0] * len(spec)
    for i, (_, lo, hi, init_v) in enumerate(spec):
        u = max(1e-4, min(1.0 - 1e-4, (init_v - lo) / max(1e-9, hi - lo)))
        x[i] = math.log(u / (1.0 - u))
    return x


def eval_candidate(
    bin_path: str,
    world_json: str,
    roots_arg: str,
    theta_dict: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(theta_dict, tf)
        tf_path = tf.name
    try:
        cmd = [bin_path, "--world-json", world_json, "--theta-json", tf_path, "--ablation", "intact"]
        if roots_arg:
            cmd.extend(["--roots", roots_arg])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return -10.0, {}
        data = json.loads(proc.stdout)
        m = data["mean"]
        is_fin = data.get("is_finite_all", m.get("is_finite_all", False))
        idle_sw = data.get("idle_sw_calls", m.get("idle_sw_calls", 1))
        if not is_fin or idle_sw != 0:
            return -10.0, {}
        # Hard viability floors
        if m.get("paired_pref_reversal", 0.0) < 0.75 or m.get("w2_paired_pref_reversal", 0.0) < 0.75:
            return -5.0 + m.get("paired_pref_reversal", 0.0) + m.get("w2_paired_pref_reversal", 0.0), m
        if m.get("sandbox_fa_quiet", m.get("sandbox_quiet_fa", 1.0)) > 0.0:
            return -4.0 - m.get("sandbox_fa_quiet", m.get("sandbox_quiet_fa", 1.0)), m

        score = (
            1.2 * m.get("2hop_1step", 0.0)
            + 1.0 * m.get("2hop_settled", 0.0)
            + 1.0 * m.get("disc_ctx_min", 0.0)
            + 0.6 * (m.get("untouched_1hop_post", 0.0) + m.get("untouched_a2c2_post", 0.0))
            + 0.3 * (m.get("pre_shift_b1c1_disc", 0.0) + m.get("post_shift_b1_rev_disc", 0.0))
            + 0.3 * (m.get("sandbox_tp_hazard", 0.0) - m.get("sandbox_fa_benign", 0.0))
        )
        return float(score), m
    except Exception:
        return -10.0, {}
    finally:
        if os.path.exists(tf_path):
            os.remove(tf_path)


def run_sep_cma_es(args: argparse.Namespace) -> None:
    spec = HFC_SPEC if args.substrate == "hfc" else DMF_SPEC
    bin_path = args.bin_path or (
        "experiments/EXP-0012-regenerative-computational-media/build/so09_hopfield_fastweight"
        if args.substrate == "hfc"
        else "experiments/EXP-0012-regenerative-computational-media/build/so09_delta_mod_field"
    )

    rng = random.Random(args.seed)
    dim = len(spec)
    mean = dict_to_vec(spec)
    sigma = [args.sigma] * dim
    lam = args.pop_size
    mu = max(1, lam // 2)
    raw_w = [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)]
    w_sum = sum(raw_w)
    weights = [w / w_sum for w in raw_w]

    best_score = -1e9
    best_theta = vec_to_dict(mean, spec)
    best_metrics: Dict[str, float] = {}

    # Evaluate initial default
    roots_arg = args.roots if args.substrate == "hfc" else ""
    init_score, init_m = eval_candidate(bin_path, args.world_json, roots_arg, best_theta)
    if init_score > best_score:
        best_score, best_metrics = init_score, init_m
    print(f"gen=0 init_score={init_score:.4f} 2hop_1step={init_m.get('2hop_1step', 0):.4f} ctx_min={init_m.get('disc_ctx_min', 0):.4f}", flush=True)

    t0 = time.time()
    trace = []
    for g in range(1, args.gens + 1):
        xs = [[mean[d] + sigma[d] * rng.gauss(0.0, 1.0) for d in range(dim)] for _ in range(lam)]
        thetas = [vec_to_dict(xs[k], spec) for k in range(lam)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as ex:
            results = list(ex.map(lambda th: eval_candidate(bin_path, args.world_json, roots_arg, th), thetas))

        scores = [r[0] for r in results]
        order = sorted(range(lam), key=lambda k: -scores[k])
        elite_xs = [xs[k] for k in order[:mu]]
        new_mean = [sum(weights[i] * elite_xs[i][d] for i in range(mu)) for d in range(dim)]
        var_est = [sum(weights[i] * (elite_xs[i][d] - mean[d]) ** 2 for i in range(mu)) for d in range(dim)]
        sigma = [max(0.05, min(1.5, 0.75 * sigma[d] + 0.25 * math.sqrt(var_est[d] + 1e-6))) for d in range(dim)]
        mean = new_mean

        top_idx = order[0]
        if scores[top_idx] > best_score:
            best_score = float(scores[top_idx])
            best_theta = thetas[top_idx]
            best_metrics = results[top_idx][1]

        trace.append({
            "gen": g,
            "best_score": round(best_score, 6),
            "gen_top": round(scores[top_idx], 6),
            "2hop_1step": round(best_metrics.get("2hop_1step", 0.0), 6),
            "2hop_settled": round(best_metrics.get("2hop_settled", 0.0), 6),
            "disc_ctx_min": round(best_metrics.get("disc_ctx_min", 0.0), 6),
            "elapsed_s": round(time.time() - t0, 2),
        })
        print(
            f"gen={g} best={best_score:.4f} gen_top={scores[top_idx]:.4f} "
            f"2hop_1step={best_metrics.get('2hop_1step', 0):.4f} "
            f"2hop_set={best_metrics.get('2hop_settled', 0):.4f} "
            f"ctx_min={best_metrics.get('disc_ctx_min', 0):.4f} "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    if args.out_theta:
        out_p = Path(args.out_theta)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(best_theta, f, indent=2)
        print(f"Saved best theta to {out_p} (score={best_score:.4f})")

    if args.trace_out:
        tr_p = Path(args.trace_out)
        tr_p.parent.mkdir(parents=True, exist_ok=True)
        w_sha = hashlib.sha256(open(args.world_json, "rb").read()).hexdigest() if os.path.exists(args.world_json) else ""
        tr_doc = {
            "substrate": args.substrate,
            "seed": args.seed,
            "pop_size": args.pop_size,
            "gens": args.gens,
            "sigma_init": args.sigma,
            "roots": args.roots,
            "world_json_sha256": w_sha,
            "python_version": platform.python_version(),
            "argv": sys.argv,
            "bounds": [{"name": n, "lo": lo, "hi": hi, "init": iv} for n, lo, hi, iv in spec],
            "objective_weights": {"2hop_1step": 1.2, "2hop_settled": 1.0, "disc_ctx_min": 1.0, "untouched": 0.6, "b1_disc": 0.3, "sandbox": 0.3},
            "best_score": round(best_score, 6),
            "best_theta": best_theta,
            "best_metrics": best_metrics,
            "trace": trace,
        }
        with open(tr_p, "w") as f:
            json.dump(tr_doc, f, indent=2)
        print(f"Saved discovery trace to {tr_p}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", choices=["hfc", "dmf"], default="hfc")
    p.add_argument("--bin-path", default="")
    p.add_argument("--world-json", required=True)
    p.add_argument("--roots", default="19501,19502,19503,19504")
    p.add_argument("--pop-size", type=int, default=8)
    p.add_argument("--gens", type=int, default=6)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=19501)
    p.add_argument("--out-theta", default="")
    p.add_argument("--trace-out", default="")
    args = p.parse_args()
    run_sep_cma_es(args)


if __name__ == "__main__":
    main()
