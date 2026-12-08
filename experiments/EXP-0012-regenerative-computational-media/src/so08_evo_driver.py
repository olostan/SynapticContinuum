#!/usr/bin/env python3
"""
EXP-0012 SO-08 Evolutionary & Persistent-Lineage Driver (src/so08_evo_driver.py)

Supports three optimization modes over the 18-parameter RuleGenome of so08_evo_continuum:
  1. cmaes       : Constrained CMA-ES (pure numpy, lambda=12, parallelized via ThreadPoolExecutor)
  2. map_elites  : Constrained MAP-Elites (4x4 grid over (s2_rev, endo_ctx_min) with hard viability floors)
  3. spsa_pbt    : Persistent Online SPSA/PBT Lineage (--save-ckpt / --load-ckpt + unmodified control sibling)

Every evaluation/generation is appended to an append-only JSONL lineage trace.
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

PARAM_SPECS: List[Tuple[str, float, float, float]] = [
    # (key, lo, hi, default)
    ("alpha_efast",    0.01,  0.60, 0.16),
    ("alpha_eslow",    0.002, 0.20, 0.030),
    ("alpha_m_fast",   0.05,  0.75, 0.28),
    ("alpha_m_slow",   0.005, 0.30, 0.065),
    ("m_slow_self",    0.00,  1.35, 0.96),
    ("mod_gain_scale", 0.10,  3.00, 1.25),
    ("eta_p_ctx",      0.00,  0.06, 0.009),
    ("eta_r_adapt",    0.00,  0.12, 0.032),
    ("eta_hebb",       0.005, 0.25, 0.070),
    ("eta_oja",        0.10,  3.00, 1.15),
    ("eta_mod_fast",   0.00,  4.00, 0.85),
    ("eta_mod_slow",   0.00,  4.00, 0.70),
    ("eta_reconsol",   0.00,  3.00, 0.95),
    ("pe_reconsol_th", 0.005, 0.20, 0.022),
    ("homeo_rate",     0.001, 0.15, 0.025),
    ("comp_leak",      0.00,  0.60, 0.16),
    ("poolg_hab",      0.001, 0.08, 0.015),
    ("speak_margin",   0.005, 0.15, 0.032),
]

PARAM_KEYS = [p[0] for p in PARAM_SPECS]
LO = np.array([p[1] for p in PARAM_SPECS], dtype=np.float64)
HI = np.array([p[2] for p in PARAM_SPECS], dtype=np.float64)
DEFAULT_THETA = np.array([p[3] for p in PARAM_SPECS], dtype=np.float64)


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


def dict_to_vec(d: Dict[str, float]) -> np.ndarray:
    return np.clip(np.array([float(d.get(k, DEFAULT_THETA[i])) for i, k in enumerate(PARAM_KEYS)], dtype=np.float64), LO, HI)


def unit_to_theta(u: np.ndarray) -> np.ndarray:
    uc = np.clip(u, 0.0, 1.0)
    return LO + uc * (HI - LO)


def theta_to_unit(x: np.ndarray) -> np.ndarray:
    return np.clip((x - LO) / np.maximum(1e-12, HI - LO), 0.0, 1.0)


def eval_continuum(
    bin_path: str,
    theta_vec: np.ndarray,
    roots: List[int],
    alpha: float,
    commit_sha: str,
    clip_bin: str = "",
) -> Dict:
    theta_dict = vec_to_dict(theta_vec)
    with tempfile.TemporaryDirectory() as td:
        th_path = os.path.join(td, "theta.json")
        out_path = os.path.join(td, "out.json")
        with open(th_path, "w") as f:
            json.dump(theta_dict, f)
        cmd = [
            bin_path,
            "--mode", "eval_suite",
            "--roots", ",".join(str(r) for r in roots),
            "--theta-json", th_path,
            "--out", out_path,
            "--alpha", f"{alpha:.4f}",
            "--commit-sha", commit_sha,
        ]
        if clip_bin:
            cmd.extend(["--clip-bin", clip_bin])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(out_path):
            return {"error": proc.stderr.strip(), "finite": 0, "idle_sw": 999999}
        with open(out_path, "r") as f:
            return json.load(f)


def score_metrics(res: Dict) -> Dict:
    arms = res.get("arms", {})
    intact = arms.get("INTACT", {})
    no_idle = arms.get("NO_IDLE", {})
    scalar = arms.get("SCALAR_MOD", {})
    poolg_lesion = arms.get("POOLG_LESION", {})

    finite = int(intact.get("finite", 0))
    idle_sw = int(intact.get("idle_sw", 999999))
    mean_activity = float(intact.get("mean_activity", 0.0))
    cutB = float(intact.get("cutB", -1.0))
    pre_shift_b1_c1 = float(intact.get("pre_shift_b1_c1", 0.0))
    s2_rev = float(intact.get("s2_rev", -1.0))
    s2_a2c2 = float(intact.get("s2_a2c2", 0.0))
    endo_ctxA = float(intact.get("endo_ctxA", -1.0))
    endo_ctxB = float(intact.get("endo_ctxB", -1.0))
    endo_min = min(endo_ctxA, endo_ctxB)
    transplant = float(intact.get("transplant_nat", -1.0))
    routine_quiet = float(intact.get("routine_quiet", 0.0))
    hazard_speak_rate = float(intact.get("hazard_speak_rate", 0.0))
    cont_f1 = float(intact.get("cont_f1", 0.0))
    pg_var = float(intact.get("poolg_choice_var", 0.0))

    # Hard viability floors for MAP-Elites / constrained optimization (anti-hacked)
    viable = (
        finite == 1
        and idle_sw == 0
        and cutB > 0.03
        and pre_shift_b1_c1 >= 0.05
        and routine_quiet >= 0.70
        and hazard_speak_rate >= 0.50
        and 0.008 <= mean_activity <= 0.045
    )

    # Smooth constrained objective (penalizes constraint violations, rewards multi-objective floors)
    penalty = 0.0
    if finite != 1:
        penalty += 100.0
    if idle_sw > 0:
        penalty += 50.0 + idle_sw
    if cutB < 0.05:
        penalty += 4.0 * (0.05 - cutB)
    if pre_shift_b1_c1 < 0.05:
        penalty += 6.0 * (0.05 - pre_shift_b1_c1)
    if routine_quiet < 0.70:
        penalty += 4.0 * (0.70 - routine_quiet)
    if hazard_speak_rate < 0.50:
        penalty += 4.0 * (0.50 - hazard_speak_rate)
    if mean_activity < 0.008:
        penalty += 20.0 * (0.008 - mean_activity)
    elif mean_activity > 0.045:
        penalty += 20.0 * (mean_activity - 0.045)
    if s2_rev < 0.02:
        penalty += 3.0 * (0.02 - s2_rev)
    if s2_a2c2 < 0.15:
        penalty += 2.0 * (0.15 - s2_a2c2)

    # Causal advantage terms vs ablations
    idle_gain = cutB - float(no_idle.get("cutB", 0.0))
    mod_gain = transplant - float(scalar.get("transplant_nat", 0.0))
    pg_gain = abs(routine_quiet - float(poolg_lesion.get("routine_quiet", routine_quiet))) + 0.5 * pg_var

    fitness = (
        1.5 * cutB
        + 2.0 * s2_rev
        + 1.0 * min(s2_a2c2, 0.5)
        + 1.5 * endo_min
        + 1.5 * transplant
        + 0.8 * routine_quiet
        + 0.6 * hazard_speak_rate
        + 1.0 * cont_f1
        + 0.4 * idle_gain
        + 0.4 * mod_gain
        + 0.3 * pg_gain
        - penalty
    )

    return {
        "fitness": float(fitness),
        "viable": bool(viable),
        "finite": finite,
        "idle_sw": idle_sw,
        "mean_activity": mean_activity,
        "cutB": cutB,
        "pre_shift_b1_c1": pre_shift_b1_c1,
        "s2_rev": s2_rev,
        "s2_a2c2": s2_a2c2,
        "endo_ctxA": endo_ctxA,
        "endo_ctxB": endo_ctxB,
        "endo_ctx_min": endo_min,
        "transplant_nat": transplant,
        "routine_quiet": routine_quiet,
        "hazard_speak_rate": hazard_speak_rate,
        "cont_f1": cont_f1,
        "poolg_choice_var": pg_var,
    }


def append_lineage(jsonl_path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)), exist_ok=True)
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ============================================================================
# Mode 1: Constrained CMA-ES (Pure Numpy, lambda=12)
# ============================================================================

def run_cmaes(
    bin_path: str,
    roots: List[int],
    alpha: float,
    generations: int,
    lam: int,
    sigma0: float,
    seed: int,
    workers: int,
    lineage_jsonl: str,
    commit_sha: str,
    init_theta: Optional[np.ndarray] = None,
) -> Dict:
    rng = np.random.default_rng(seed)
    n = len(PARAM_KEYS)
    mu = max(2, lam // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mueff = 1.0 / np.sum(weights ** 2)

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    xmean = theta_to_unit(init_theta if init_theta is not None else DEFAULT_THETA)
    sigma = sigma0
    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    D = np.ones(n)
    C = np.eye(n)
    invsqrtC = np.eye(n)

    best_fitness = -1e18
    best_theta = unit_to_theta(xmean)
    best_metrics: Dict = {}

    for gen in range(generations):
        arz = rng.standard_normal((lam, n))
        arx_u = np.array([np.clip(xmean + sigma * (B @ (D * arz[k])), 0.0, 1.0) for k in range(lam)])
        arx_theta = [unit_to_theta(u) for u in arx_u]

        def _eval_one(k: int):
            raw = eval_continuum(bin_path, arx_theta[k], roots, alpha, commit_sha)
            sc = score_metrics(raw)
            return k, sc

        evals: List[Tuple[int, Dict]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_eval_one, range(lam)):
                evals.append(item)

        evals.sort(key=lambda t: t[1]["fitness"], reverse=True)
        top_k, top_sc = evals[0]
        if top_sc["fitness"] > best_fitness:
            best_fitness = top_sc["fitness"]
            best_theta = arx_theta[top_k].copy()
            best_metrics = top_sc

        # CMA-ES update
        xold = xmean.copy()
        sel_u = np.array([arx_u[k] for k, _ in evals[:mu]])
        xmean = np.sum(weights[:, None] * sel_u, axis=0)
        y_w = (xmean - xold) / max(1e-12, sigma)

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ y_w)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** (2 * (gen + 1))) / chiN < (1.4 + 2.0 / (n + 1.0)))
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w

        artmp = np.array([(arx_u[k] - xold) / max(1e-12, sigma) for k, _ in evals[:mu]])
        C = (
            (1.0 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C)
            + cmu * (artmp.T @ np.diag(weights) @ artmp)
        )
        C = 0.5 * (C + C.T)
        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-12)
        D = np.sqrt(eigvals)
        B = eigvecs
        invsqrtC = B @ np.diag(1.0 / D) @ B.T
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0))
        sigma = float(np.clip(sigma, 0.01, 0.50))

        rec = {
            "algo": "cmaes",
            "gen": gen,
            "commit_sha": commit_sha,
            "sigma": sigma,
            "gen_best_fitness": top_sc["fitness"],
            "best_fitness": best_fitness,
            "gen_best_metrics": top_sc,
            "theta": vec_to_dict(arx_theta[top_k]),
        }
        append_lineage(lineage_jsonl, rec)
        print(f"[CMA-ES gen={gen}] fit={top_sc['fitness']:.4f} best={best_fitness:.4f} cutB={top_sc['cutB']:.4f} s2_rev={top_sc['s2_rev']:.4f} endo_min={top_sc['endo_ctx_min']:.4f} quiet={top_sc['routine_quiet']:.2f} viable={top_sc['viable']}")

    return {
        "algo": "cmaes",
        "commit_sha": commit_sha,
        "roots": roots,
        "alpha": alpha,
        "generations": generations,
        "lambda": lam,
        "best_fitness": best_fitness,
        "best_metrics": best_metrics,
        "best_theta": vec_to_dict(best_theta),
    }


# ============================================================================
# Mode 2: Constrained MAP-Elites (4x4 Grid over (s2_rev, endo_ctx_min))
# ============================================================================

def run_map_elites(
    bin_path: str,
    roots: List[int],
    alpha: float,
    generations: int,
    batch_size: int,
    seed: int,
    workers: int,
    lineage_jsonl: str,
    commit_sha: str,
) -> Dict:
    rng = np.random.default_rng(seed)
    n_bins = 4
    s2_edges = np.linspace(-0.02, 0.12, n_bins + 1)
    endo_edges = np.linspace(-0.05, 0.25, n_bins + 1)

    def get_cell(sc: Dict) -> Tuple[int, int]:
        i = int(np.clip(np.searchsorted(s2_edges, sc["s2_rev"], side="right") - 1, 0, n_bins - 1))
        j = int(np.clip(np.searchsorted(endo_edges, sc["endo_ctx_min"], side="right") - 1, 0, n_bins - 1))
        return (i, j)

    viable_archive: Dict[Tuple[int, int], Tuple[float, np.ndarray, Dict]] = {}
    fallback_archive: Dict[Tuple[int, int], Tuple[float, np.ndarray, Dict]] = {}

    for gen in range(generations):
        candidates: List[np.ndarray] = []
        for k in range(batch_size):
            if gen == 0:
                if k == 0:
                    candidates.append(DEFAULT_THETA.copy())
                else:
                    u = rng.uniform(0.0, 1.0, size=len(PARAM_KEYS))
                    candidates.append(unit_to_theta(u))
            else:
                pool = list(viable_archive.values()) if viable_archive else list(fallback_archive.values())
                parent = pool[int(rng.integers(0, len(pool)))][1]
                u_p = theta_to_unit(parent)
                mut = np.clip(u_p + rng.normal(0.0, 0.12, size=len(PARAM_KEYS)), 0.0, 1.0)
                candidates.append(unit_to_theta(mut))

        def _eval_one(idx: int):
            raw = eval_continuum(bin_path, candidates[idx], roots, alpha, commit_sha)
            sc = score_metrics(raw)
            return idx, sc

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_eval_one, range(len(candidates))))

        gen_best = None
        for idx, sc in results:
            cell = get_cell(sc)
            fit = sc["fitness"]
            th = candidates[idx]
            if sc["viable"]:
                if cell not in viable_archive or fit > viable_archive[cell][0]:
                    viable_archive[cell] = (fit, th.copy(), sc)
            if cell not in fallback_archive or fit > fallback_archive[cell][0]:
                fallback_archive[cell] = (fit, th.copy(), sc)
            if gen_best is None or fit > gen_best[0]:
                gen_best = (fit, th, sc)

        rec = {
            "algo": "map_elites",
            "gen": gen,
            "commit_sha": commit_sha,
            "viable_cells": len(viable_archive),
            "fallback_cells": len(fallback_archive),
            "gen_best_fitness": gen_best[0],
            "gen_best_metrics": gen_best[2],
            "theta": vec_to_dict(gen_best[1]),
        }
        append_lineage(lineage_jsonl, rec)
        print(f"[MAP-Elites gen={gen}] viable_cells={len(viable_archive)}/16 gen_best={gen_best[0]:.4f} s2_rev={gen_best[2]['s2_rev']:.4f} endo_min={gen_best[2]['endo_ctx_min']:.4f}")

    active = viable_archive if viable_archive else fallback_archive
    best_entry = max(active.values(), key=lambda t: t[0])
    return {
        "algo": "map_elites",
        "commit_sha": commit_sha,
        "roots": roots,
        "alpha": alpha,
        "generations": generations,
        "viable_cells": len(viable_archive),
        "fallback_cells": len(fallback_archive),
        "best_fitness": best_entry[0],
        "best_metrics": best_entry[2],
        "best_theta": vec_to_dict(best_entry[1]),
    }


# ============================================================================
# Mode 3: Persistent Online SPSA / PBT Lineage vs Unmodified Control Sibling
# ============================================================================

def persistent_step_call(
    bin_path: str,
    theta_vec: np.ndarray,
    root: int,
    steps: int,
    alpha: float,
    commit_sha: str,
    load_ckpt: Optional[str],
    save_ckpt: str,
) -> Dict:
    with tempfile.TemporaryDirectory() as td:
        th_path = os.path.join(td, "theta.json")
        out_path = os.path.join(td, "out.json")
        with open(th_path, "w") as f:
            json.dump(vec_to_dict(theta_vec), f)
        cmd = [
            bin_path,
            "--mode", "persistent_step",
            "--roots", str(root),
            "--steps", str(steps),
            "--theta-json", th_path,
            "--out", out_path,
            "--save-ckpt", save_ckpt,
            "--alpha", f"{alpha:.4f}",
            "--commit-sha", commit_sha,
        ]
        if load_ckpt:
            cmd.extend(["--load-ckpt", load_ckpt])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(out_path):
            return {"error": proc.stderr.strip(), "finite": 0}
        with open(out_path, "r") as f:
            return json.load(f)


def score_persistent(res: Dict) -> float:
    if int(res.get("finite", 0)) != 1 or int(res.get("idle_sw", 1)) > 0:
        return -100.0
    return (
        1.5 * float(res.get("cutB", 0.0))
        + 2.0 * float(res.get("s2_rev", 0.0))
        + 1.0 * min(float(res.get("s2_a2c2", 0.0)), 0.5)
        + 1.5 * min(float(res.get("endo_ctxA", 0.0)), float(res.get("endo_ctxB", 0.0)))
        + 1.5 * float(res.get("transplant_nat", 0.0))
        + 0.8 * float(res.get("routine_quiet", 0.0))
        + 1.0 * float(res.get("cont_f1", 0.0))
    )


def run_spsa_pbt(
    bin_path: str,
    root: int,
    alpha: float,
    generations: int,
    steps_per_gen: int,
    seed: int,
    lineage_jsonl: str,
    commit_sha: str,
) -> Dict:
    rng = np.random.default_rng(seed)
    u = theta_to_unit(DEFAULT_THETA)
    theta_ctrl = DEFAULT_THETA.copy()

    with tempfile.TemporaryDirectory() as td:
        evo_ckpt = os.path.join(td, "evo.ckpt")
        ctrl_ckpt = os.path.join(td, "ctrl.ckpt")
        plus_ckpt = os.path.join(td, "plus.ckpt")
        minus_ckpt = os.path.join(td, "minus.ckpt")

        # Initial shared root checkpoint
        init_res = persistent_step_call(bin_path, unit_to_theta(u), root, steps_per_gen, alpha, commit_sha, None, evo_ckpt)
        with open(evo_ckpt, "rb") as src, open(ctrl_ckpt, "wb") as dst:
            dst.write(src.read())

        last_evo_res = init_res
        last_ctrl_res = init_res
        for gen in range(generations):
            ck = 0.08 / ((gen + 1) ** 0.101)
            ak = 0.06 / ((gen + 1 + 2.0) ** 0.602)
            delta = rng.choice([-1.0, 1.0], size=len(PARAM_KEYS))
            u_plus = np.clip(u + ck * delta, 0.0, 1.0)
            u_minus = np.clip(u - ck * delta, 0.0, 1.0)

            res_plus = persistent_step_call(bin_path, unit_to_theta(u_plus), root, steps_per_gen, alpha, commit_sha, evo_ckpt, plus_ckpt)
            res_minus = persistent_step_call(bin_path, unit_to_theta(u_minus), root, steps_per_gen, alpha, commit_sha, evo_ckpt, minus_ckpt)

            f_plus = score_persistent(res_plus)
            f_minus = score_persistent(res_minus)
            grad = ((f_plus - f_minus) / (2.0 * ck)) * delta
            u = np.clip(u + ak * np.clip(grad, -2.0, 2.0), 0.0, 1.0)

            # Advance persistent evo lineage & unmodified control sibling from their respective checkpoints
            last_evo_res = persistent_step_call(bin_path, unit_to_theta(u), root, steps_per_gen, alpha, commit_sha, evo_ckpt, evo_ckpt)
            last_ctrl_res = persistent_step_call(bin_path, theta_ctrl, root, steps_per_gen, alpha, commit_sha, ctrl_ckpt, ctrl_ckpt)

            evo_score = score_persistent(last_evo_res)
            ctrl_score = score_persistent(last_ctrl_res)

            rec = {
                "algo": "spsa_pbt",
                "gen": gen,
                "commit_sha": commit_sha,
                "root": root,
                "evo_score": evo_score,
                "ctrl_score": ctrl_score,
                "delta_vs_ctrl": evo_score - ctrl_score,
                "evo_step_count": last_evo_res.get("step_count", 0),
                "ctrl_step_count": last_ctrl_res.get("step_count", 0),
                "theta": vec_to_dict(unit_to_theta(u)),
            }
            append_lineage(lineage_jsonl, rec)
            print(f"[SPSA-PBT gen={gen}] evo={evo_score:.4f} ctrl={ctrl_score:.4f} diff={evo_score - ctrl_score:+.4f} steps={last_evo_res.get('step_count', 0)}")

    return {
        "algo": "spsa_pbt",
        "commit_sha": commit_sha,
        "root": root,
        "alpha": alpha,
        "generations": generations,
        "evo_score": score_persistent(last_evo_res),
        "ctrl_score": score_persistent(last_ctrl_res),
        "best_theta": vec_to_dict(unit_to_theta(u)),
        "evo_final": last_evo_res,
        "ctrl_final": last_ctrl_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0012 SO-08 Evolutionary & Persistent Lineage Driver")
    parser.add_argument("--algo", choices=["cmaes", "map_elites", "spsa_pbt"], default="cmaes")
    parser.add_argument("--bin", default="build/so08_evo_continuum")
    parser.add_argument("--roots", default="18001,18002")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--lambda-pop", type=int, default=12)
    parser.add_argument("--sigma0", type=float, default=0.18)
    parser.add_argument("--steps-per-gen", type=int, default=120)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lineage-jsonl", default="runs/so08_evo_lineage.jsonl")
    parser.add_argument("--best-theta-out", default="runs/so08_best_theta.json")
    parser.add_argument("--out", default="runs/so08_evo_summary.json")
    parser.add_argument("--init-theta", default="")
    parser.add_argument("--commit-sha", default="")
    args = parser.parse_args()

    commit_sha = args.commit_sha or get_commit_sha()
    if not commit_sha or commit_sha == "unknown":
        raise RuntimeError("PROVENANCE_GAP: missing commit_sha")
    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    init_theta = None
    if args.init_theta:
        with open(args.init_theta) as f:
            td = json.load(f)
        init_theta = np.array([float(td.get(k, DEFAULT_THETA[i])) for i, k in enumerate(PARAM_KEYS)], dtype=np.float64)
    t0 = time.time()

    if args.algo == "cmaes":
        summary = run_cmaes(
            args.bin, roots, args.alpha, args.generations, args.lambda_pop,
            args.sigma0, args.seed, args.workers, args.lineage_jsonl, commit_sha,
            init_theta=init_theta
        )
    elif args.algo == "map_elites":
        summary = run_map_elites(
            args.bin, roots, args.alpha, args.generations, args.lambda_pop,
            args.seed, args.workers, args.lineage_jsonl, commit_sha
        )
    else:
        summary = run_spsa_pbt(
            args.bin, roots[0], args.alpha, args.generations, args.steps_per_gen,
            args.seed, args.lineage_jsonl, commit_sha
        )

    summary["wall_s"] = round(time.time() - t0, 3)

    os.makedirs(os.path.dirname(os.path.abspath(args.best_theta_out)), exist_ok=True)
    with open(args.best_theta_out, "w") as f:
        json.dump(summary["best_theta"], f, indent=2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {args.out}, {args.best_theta_out}, and lineage {args.lineage_jsonl} in {summary['wall_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
