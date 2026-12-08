#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 4 Parameter-Group Causal Ablation (src/so08_e4_param_ablation.py)

Tests causal necessity of evolved developmental parameter groups (PI #7503060884 §2)
by reverting one parameter group at a time from an evolved theta back to default values
on paired roots, comparing against INTACT_EVOLVED and ALL_DEFAULT.
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
from typing import Dict, List

PARAM_DEFAULTS: Dict[str, float] = {
    "alpha_a": 0.25, "alpha_z": 0.06, "alpha_m": 0.18, "alpha_mg": 0.03,
    "m_glob_couple": 0.12, "eta_u": 0.06, "gamma_u_mod": 0.45, "lambda_u_cap": 0.30,
    "alpha_c": 0.08, "sigma_c": 0.85, "gamma_rec": 1.00, "gamma_proto": 0.90,
    "eta_rec": 0.035, "w_rec_gain": 1.10, "mod_route_gain": 1.35, "proto_route_gain": 0.55,
    "fb_act": 0.65, "fb_pe": 1.10, "fb_lp": 0.55, "fb_nov": 0.85,
    "eta_w": 0.08, "rule_oja_bias": 0.40, "rule_bcm_bias": 0.10, "rule_pe_bias": 0.30,
    "rule_homeo_bias": -0.30, "rule_mod_scale": 1.25, "homeo_rate": 0.03, "speak_thresh": 0.42,
}

PARAM_GROUPS: Dict[str, List[str]] = {
    "REVERT_REGIONAL_MOD": ["alpha_m", "alpha_mg", "m_glob_couple", "mod_route_gain", "fb_act", "fb_pe", "fb_lp", "fb_nov"],
    "REVERT_FLUID_REGIONS": ["eta_u", "gamma_u_mod", "lambda_u_cap"],
    "REVERT_RADIAL_PROTOS": ["alpha_c", "sigma_c", "gamma_proto", "proto_route_gain"],
    "REVERT_RECEPTIVE_REC": ["gamma_rec", "eta_rec", "w_rec_gain"],
    "REVERT_PLASTICITY_RULES": ["eta_w", "rule_oja_bias", "rule_bcm_bias", "rule_pe_bias", "rule_homeo_bias", "rule_mod_scale", "homeo_rate"],
    "REVERT_TIMESCALES_GATE": ["alpha_a", "alpha_z", "speak_thresh"],
}


def run_eval(bin_path: str, theta: Dict[str, float], world: str, clip_bin: str, roots: str, n_pa: int, commit_sha: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(theta, tf)
        tpath = tf.name
    try:
        cmd = [
            bin_path,
            "--mode", "eval_suite",
            "--ablation", "INTACT",
            "--world", world,
            "--clip-bin", clip_bin,
            "--n-pa", str(n_pa),
            "--roots", roots,
            "--theta-json", tpath,
            "--commit-sha", commit_sha,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        return out["arms"]["INTACT"]
    finally:
        if os.path.exists(tpath):
            os.remove(tpath)


def composite(m: dict) -> float:
    return (
        1.5 * float(m.get("disc_2hop", 0.0))
        + 1.5 * float(m.get("disc_ctx_min", 0.0))
        + 1.0 * float(m.get("pre_shift_b1c1_disc", 0.0))
        + 1.2 * float(m.get("disc_rev", 0.0))
        + 1.0 * float(m.get("disc_ret", 0.0))
        + 0.4 * float(m.get("quiet_abst", 0.0))
        + 0.4 * float(m.get("hazard_emit", 0.0))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--theta-json", required=True)
    ap.add_argument("--world", default="clip", choices=["clip", "synth"])
    ap.add_argument("--clip-bin", required=True)
    ap.add_argument("--roots", required=True)
    ap.add_argument("--n-pa", type=int, default=512)
    ap.add_argument("--commit-sha", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    with open(args.theta_json, "r") as f:
        evolved = json.load(f)

    variants: Dict[str, Dict[str, float]] = {
        "INTACT_EVOLVED": dict(evolved),
        "ALL_DEFAULT": dict(PARAM_DEFAULTS),
    }
    for gname, keys in PARAM_GROUPS.items():
        v = dict(evolved)
        for k in keys:
            if k in PARAM_DEFAULTS:
                v[k] = PARAM_DEFAULTS[k]
        variants[gname] = v

    results = {}
    intact_comp = None
    for name, th in variants.items():
        m = run_eval(args.bin, th, args.world, args.clip_bin, args.roots, args.n_pa, args.commit_sha)
        c = composite(m)
        if name == "INTACT_EVOLVED":
            intact_comp = c
        results[name] = {
            "metrics": m,
            "composite": c,
            "delta_vs_evolved": None if intact_comp is None else float(c - intact_comp),
        }

    for name in results:
        results[name]["delta_vs_evolved"] = float(results[name]["composite"] - results["INTACT_EVOLVED"]["composite"])

    payload = {
        "kind": "SO08_E4_PARAM_GROUP_ABLATION",
        "commit_sha": args.commit_sha,
        "bin": os.path.basename(args.bin),
        "theta_json": args.theta_json,
        "world": args.world,
        "n_pa": args.n_pa,
        "roots": [int(x) for x in args.roots.split(",")],
        "elapsed_sec": round(time.time() - t0, 3),
        "variants": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps({k: {"composite": round(v["composite"], 4), "delta": round(v["delta_vs_evolved"], 4)} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
