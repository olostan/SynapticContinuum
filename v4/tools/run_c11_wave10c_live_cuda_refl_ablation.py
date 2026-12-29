#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 10C:
Tier 4 Full Live CUDA ContinuumEngine Bundled Comparison (C11_REFL_ON vs C11_REFL_OFF)
on Real Qwen3-Embedding-0.6B Conjunctive Prose (n=3 matched seeds, gpu1)!

Note: Toggling --c11-reflective toggles BOTH I104 reflective bifurcation AND I105+I115
sensory-gated unthrottled silence metabolism + physical-time SHY, so this is a bundled
C11 (I104+I105+I115) vs C10 comparison (not an isolated I104-only ablation; for pure
surgical I104 ablation see Wave 4C & Wave 4E).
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
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave10c_live_cuda_refl_ablation_gpu1.json")


def parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {}


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    dur = int(sys.argv[2]) if len(sys.argv) > 2 else 65
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    seeds = [11601, 11602, 11603]
    arms = [
        ("C11_REFL_ON",  ["--c11-reflective"]),
        ("C11_REFL_OFF", []),
    ]
    rows = []
    print(f"=== Campaign 11 Wave 10C: Live CUDA Causal Ablation on Real Conjunctive Prose (gpu{gpu_idx}, n=3) ===", flush=True)
    for seed in seeds:
        for name, extra in arms:
            cmd = [
                BIN,
                "--backend", "cuda", "--device", "0",
                "--fixture", CONJ_FIX, "--c02-items", CONJ_ITEMS, "--c02-split", "all",
                "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
                "--c07-recon-law", "explanatory",
                "--c08-self-dev", "--c09-func-geom",
                "--enable-silence-consolidation",
                "--seed", str(seed), "--duration-sec", str(dur), "--no-telemetry",
            ] + extra
            t0 = time.monotonic()
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            dt = time.monotonic() - t0
            if p.returncode != 0:
                raise RuntimeError(f"{name} seed={seed} failed: {p.stderr[-400:]}")
            d = parse_last_json(p.stdout)
            rec = {
                "seed": seed,
                "arm": name,
                "wall_sec": round(dt, 2),
                "finite_ok": d.get("finite_ok", True),
                "cmod_obs_writes": d.get("cmod_obs_writes"),
                "c09_bilin_ops": d.get("c09_bilin_ops"),
                "c09_meta_phi_ops": d.get("c09_meta_phi_ops"),
                "c11_refl_bifurcations": d.get("c11_refl_bifurcations"),
                "c11_refl_pred_hits": d.get("c11_refl_pred_hits"),
                "c11_metabolic_sweeps": d.get("c11_metabolic_sweeps"),
                "selected_policy_cos_error": d.get("selected_policy_cos_error"),
                "mean_cos_error": d.get("mean_cos_error"),
            }
            rows.append(rec)
            print(f"  [seed={seed} {name:12s}] bops={rec['c09_bilin_ops']} mphi={rec['c09_meta_phi_ops']} "
                  f"refl={rec['c11_refl_bifurcations']} rfHits={rec['c11_refl_pred_hits']} "
                  f"sel={rec['selected_policy_cos_error']:.5f} meanE={rec['mean_cos_error']:.5f} fin={rec['finite_ok']}", flush=True)

    summary = {}
    for name, _ in arms:
        sub = [r for r in rows if r["arm"] == name]
        summary[name] = {
            "mean_sel_err": sum(r["selected_policy_cos_error"] for r in sub) / len(sub),
            "mean_cos_err": sum(r["mean_cos_error"] for r in sub) / len(sub),
            "mean_refl_bif": sum(r["c11_refl_bifurcations"] for r in sub) / len(sub),
            "mean_rf_hits": sum(r["c11_refl_pred_hits"] for r in sub) / len(sub),
        }
    print(f"  SUMMARY: ON sel={summary['C11_REFL_ON']['mean_sel_err']:.5f} (rfHits={summary['C11_REFL_ON']['mean_rf_hits']:.0f}) "
          f"vs OFF sel={summary['C11_REFL_OFF']['mean_sel_err']:.5f}", flush=True)

    OUT_JSON.write_text(json.dumps({
        "experiment": "c11_wave10c_live_cuda_refl_ablation_gpu1",
        "gpu_index": gpu_idx,
        "n_seeds": len(seeds),
        "duration_sec": dur,
        "summary": summary,
        "runs": rows,
    }, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
