#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 4 Evolutionary & Persistent-Lineage Driver (src/so08_e4_evo_driver.py)

Pure-numpy Constrained CMA-ES + Persistent Online SPSA-PBT with Optimizer-Withdrawal
to unseen World 2, supporting BOTH:
  - build/so08_e4_fluid_field (SO08_FluidField, 28 shared developmental parameters)
  - build/so08_e4_hetero_recurrent (SO08_HeteroRecurrent, compatible --theta-json)
"""

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

FLUID_PARAM_SPECS: List[Tuple[str, float, float, float]] = [
    ("alpha_a",          0.05,  0.60, 0.25),
    ("alpha_z",          0.01,  0.25, 0.06),
    ("alpha_m",          0.02,  0.50, 0.18),
    ("alpha_mg",         0.005, 0.15, 0.03),
    ("m_glob_couple",    0.00,  0.50, 0.12),
    ("eta_u",            0.005, 0.25, 0.06),
    ("gamma_u_mod",      0.00,  1.50, 0.45),
    ("lambda_u_cap",     0.00,  1.00, 0.30),
    ("alpha_c",          0.005, 0.30, 0.08),
    ("sigma_c",          0.20,  2.00, 0.85),
    ("gamma_rec",        0.10,  2.50, 1.00),
    ("gamma_proto",      0.00,  2.50, 0.90),
    ("eta_rec",          0.001, 0.15, 0.035),
    ("w_rec_gain",       0.20,  2.50, 1.10),
    ("mod_route_gain",   0.00,  3.00, 1.35),
    ("proto_route_gain", 0.00,  2.00, 0.55),
    ("fb_act",          -2.00,  2.00, 0.65),
    ("fb_pe",           -2.00,  2.00, 1.10),
    ("fb_lp",           -2.00,  2.00, 0.55),
    ("fb_nov",          -2.00,  2.00, 0.85),
    ("eta_w",            0.005, 0.30, 0.08),
    ("rule_oja_bias",   -2.00,  2.00, 0.40),
    ("rule_bcm_bias",   -2.00,  2.00, 0.10),
    ("rule_pe_bias",    -2.00,  2.00, 0.30),
    ("rule_homeo_bias", -2.00,  2.00, -0.30),
    ("rule_mod_scale",   0.00,  3.00, 1.25),
    ("homeo_rate",       0.001, 0.15, 0.03),
    ("speak_thresh",     0.05,  0.90, 0.42),
]

PARAM_KEYS = [p[0] for p in FLUID_PARAM_SPECS]
LO = np.array([p[1] for p in FLUID_PARAM_SPECS], dtype=np.float64)
HI = np.array([p[2] for p in FLUID_PARAM_SPECS], dtype=np.float64)
DEFAULT_THETA = np.array([p[3] for p in FLUID_PARAM_SPECS], dtype=np.float64)


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        sha = out.decode("utf-8").strip()
    except Exception as exc:
        raise RuntimeError(f"PROVENANCE_GAP: missing commit_sha ({exc})") from exc
    if not sha or sha == "unknown":
        raise RuntimeError("PROVENANCE_GAP: missing commit_sha")
    return sha


def vec_to_dict(x: np.ndarray) -> Dict[str, float]:
    xc = np.clip(x, LO, HI)
    return {k: float(xc[i]) for i, k in enumerate(PARAM_KEYS)}


def unit_to_theta(u: np.ndarray) -> np.ndarray:
    return LO + np.clip(u, 0.0, 1.0) * (HI - LO)


def theta_to_unit(x: np.ndarray) -> np.ndarray:
    return np.clip((x - LO) / np.maximum(1e-12, HI - LO), 0.0, 1.0)


def run_binary(
    bin_path: str,
    mode: str,
    theta_vec: Optional[np.ndarray],
    roots: List[int],
    world: str,
    n_pa: int,
    commit_sha: str,
    ablation: str = "INTACT",
    clip_bin: str = "",
) -> Dict:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "out.json")
        cmd = [
            bin_path,
            "--mode", mode,
            "--world", world,
            "--n-pa", str(n_pa),
            "--roots", ",".join(str(r) for r in roots),
            "--out", out_path,
            "--commit-sha", commit_sha,
        ]
        if mode == "eval_suite":
            cmd.extend(["--ablation", ablation])
        if theta_vec is not None:
            th_path = os.path.join(td, "theta.json")
            with open(th_path, "w") as f:
                json.dump(vec_to_dict(theta_vec), f)
            cmd.extend(["--theta-json", th_path])
        if clip_bin:
            cmd.extend(["--clip-bin", clip_bin])

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(out_path):
            return {"error": proc.stderr.strip(), "finite": 0, "idle_sw": 999999}
        with open(out_path, "r") as f:
            return json.load(f)


def score_intact(res: Dict) -> Tuple[float, Dict]:
    arms = res.get("arms", {})
    m = arms.get("INTACT", {})
    if not m or m.get("finite", 0) != 1 or m.get("idle_sw", 1) != 0:
        return -1e6, m
    # Constrained fitness over zero-oracle discrimination margins + quiet/hazard balance
    disc_2hop = float(m.get("disc_2hop", -1.0))
    disc_ctx_min = float(m.get("disc_ctx_min", -1.0))
    pre_shift = float(m.get("pre_shift_b1c1_disc", -1.0))
    disc_rev = float(m.get("disc_rev", -1.0))
    disc_ret = float(m.get("disc_ret", -1.0))
    quiet_abst = float(m.get("quiet_abst", 0.0))
    hazard_emit = float(m.get("hazard_emit", 0.0))
    swap_flip = float(m.get("shared_m_swap_flip", 0.0))

    # Block dead/frozen-output reward hack (where all discrimination margins == 0)
    signal_mag = abs(disc_2hop) + abs(disc_ctx_min) + abs(pre_shift) + abs(disc_rev) + abs(disc_ret)
    if signal_mag < 1e-3:
        return -5.0, m

    # Only award full quiet/hazard bonus when genuine associative learning is present
    assoc_gate = 1.0 if (pre_shift > 0.02 or disc_rev > 0.05 or disc_2hop > 0.02) else 0.1
    fit = (
        1.8 * disc_2hop
        + 1.8 * disc_ctx_min
        + 1.0 * pre_shift
        + 1.2 * disc_rev
        + 1.8 * disc_ret
        - 1.5 * max(0.0, -disc_ret)
        + 0.6 * assoc_gate * (quiet_abst + hazard_emit)
        + 0.30 * min(swap_flip, 0.25)
    )
    return float(fit), m


def run_cmaes(
    bin_path: str,
    roots: List[int],
    world: str,
    n_pa: int,
    commit_sha: str,
    gens: int,
    pop_size: int,
    workers: int,
    seed: int,
    lineage_path: Optional[str],
    clip_bin: str = "",
) -> Tuple[np.ndarray, float, Dict]:
    rng = np.random.default_rng(seed)
    dim = len(PARAM_KEYS)
    mean = theta_to_unit(DEFAULT_THETA)
    sigma = 0.22
    mu = max(2, pop_size // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mu_eff = 1.0 / np.sum(weights ** 2)
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    cs = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    C = np.eye(dim)
    pc = np.zeros(dim)
    ps = np.zeros(dim)

    best_theta = DEFAULT_THETA.copy()
    best_fit = -1e9
    best_metrics: Dict = {}

    for g in range(gens):
        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-8)
        B_sqrt = eigvecs @ np.diag(np.sqrt(eigvals))
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

        z_pop = rng.normal(size=(pop_size, dim))
        u_pop = np.clip(mean + sigma * (z_pop @ B_sqrt.T), 0.0, 1.0)
        theta_pop = [unit_to_theta(u_pop[i]) for i in range(pop_size)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(
                lambda th: run_binary(bin_path, "eval_suite", th, roots, world, n_pa, commit_sha, "INTACT", clip_bin),
                theta_pop,
            ))

        scored = [score_intact(r) for r in results]
        fits = np.array([s[0] for s in scored], dtype=np.float64)
        order = np.argsort(-fits)

        if fits[order[0]] > best_fit:
            best_fit = float(fits[order[0]])
            best_theta = theta_pop[order[0]].copy()
            best_metrics = scored[order[0]][1]

        if lineage_path:
            with open(lineage_path, "a") as lf:
                lf.write(json.dumps({
                    "algo": "cmaes", "gen": g, "best_fit": best_fit,
                    "gen_best_fit": float(fits[order[0]]), "metrics": scored[order[0]][1],
                }) + "\n")

        # CMA-ES update
        y_w = np.sum(weights[:, None] * (u_pop[order[:mu]] - mean) / sigma, axis=0)
        mean = np.clip(mean + sigma * y_w, 0.0, 1.0)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (inv_sqrt @ y_w)
        hsig = 1.0 if (np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** (2 * (g + 1))) / chi_n) < (1.4 + 2.0 / (dim + 1.0)) else 0.0
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w

        y_sel = (u_pop[order[:mu]] - mean) / sigma
        C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
        for k in range(mu):
            C += cmu * weights[k] * np.outer(y_sel[k], y_sel[k])
        C = 0.5 * (C + C.T)
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)), 0.02, 0.45))

    return best_theta, best_fit, best_metrics


def run_spsa_pbt(
    bin_path: str,
    roots: List[int],
    world: str,
    n_pa: int,
    commit_sha: str,
    steps: int,
    seed: int,
    lineage_path: Optional[str],
    clip_bin: str = "",
) -> Tuple[np.ndarray, float, Dict]:
    rng = np.random.default_rng(seed)
    dim = len(PARAM_KEYS)
    u = theta_to_unit(DEFAULT_THETA)
    best_u = u.copy()
    best_fit, best_metrics = score_intact(
        run_binary(bin_path, "eval_suite", unit_to_theta(u), roots, world, n_pa, commit_sha, "INTACT", clip_bin)
    )

    for k in range(steps):
        ck = 0.08 / ((k + 1) ** 0.16)
        ak = 0.12 / ((k + 1) ** 0.5)
        delta = rng.choice([-1.0, 1.0], size=dim)
        u_plus = np.clip(u + ck * delta, 0.0, 1.0)
        u_minus = np.clip(u - ck * delta, 0.0, 1.0)

        f_p, m_p = score_intact(run_binary(bin_path, "eval_suite", unit_to_theta(u_plus), roots, world, n_pa, commit_sha, "INTACT", clip_bin))
        f_m, m_m = score_intact(run_binary(bin_path, "eval_suite", unit_to_theta(u_minus), roots, world, n_pa, commit_sha, "INTACT", clip_bin))

        if f_p > best_fit:
            best_fit, best_u, best_metrics = f_p, u_plus.copy(), m_p
        if f_m > best_fit:
            best_fit, best_u, best_metrics = f_m, u_minus.copy(), m_m

        grad = ((f_p - f_m) / (2.0 * ck)) * delta
        u = np.clip(u + ak * np.clip(grad, -2.0, 2.0), 0.0, 1.0)
        if lineage_path:
            with open(lineage_path, "a") as lf:
                lf.write(json.dumps({"algo": "spsa_pbt", "step": k, "best_fit": best_fit, "f_p": f_p, "f_m": f_m}) + "\n")

    return unit_to_theta(best_u), best_fit, best_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="experiments/EXP-0012-regenerative-computational-media/build/so08_e4_fluid_field")
    ap.add_argument("--mode", choices=["cmaes", "spsa_pbt"], default="cmaes")
    ap.add_argument("--world", choices=["clip", "synth"], default="clip")
    ap.add_argument("--clip-bin", default="")
    ap.add_argument("--n-pa", type=int, default=512)
    ap.add_argument("--roots", default="18201,18202")
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--theta-out", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lineage-out", default="")
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    commit_sha = args.commit_sha or get_commit_sha()
    if not commit_sha or commit_sha == "unknown":
        raise RuntimeError("PROVENANCE_GAP: missing commit_sha")
    roots = [int(x) for x in args.roots.split(",") if x.strip()]
    t0 = time.time()

    if args.mode == "cmaes":
        best_th, best_fit, best_m = run_cmaes(
            args.bin, roots, args.world, args.n_pa, commit_sha,
            args.gens, args.pop, args.workers, args.seed, args.lineage_out or None, args.clip_bin
        )
    else:
        best_th, best_fit, best_m = run_spsa_pbt(
            args.bin, roots, args.world, args.n_pa, commit_sha,
            args.steps, args.seed, args.lineage_out or None, args.clip_bin
        )

    Path(args.theta_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.theta_out, "w") as f:
        json.dump(vec_to_dict(best_th), f, indent=2)

    # Optimizer-Withdrawal test: evolved theta vs fixed-rule default sibling on unseen World 2
    withdrawal_evolved = run_binary(args.bin, "eval_withdrawal", best_th, roots, args.world, args.n_pa, commit_sha, "INTACT", args.clip_bin)
    withdrawal_default = run_binary(args.bin, "eval_withdrawal", DEFAULT_THETA, roots, args.world, args.n_pa, commit_sha, "INTACT", args.clip_bin)

    summary = {
        "commit_sha": commit_sha,
        "bin": args.bin,
        "mode": args.mode,
        "world": args.world,
        "n_pa": args.n_pa,
        "roots": roots,
        "elapsed_sec": round(time.time() - t0, 3),
        "best_fit": best_fit,
        "best_world1_intact": best_m,
        "withdrawal_evolved": withdrawal_evolved,
        "withdrawal_default_sibling": withdrawal_default,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
