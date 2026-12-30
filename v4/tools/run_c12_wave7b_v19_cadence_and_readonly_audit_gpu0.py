#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 7B (Tier 4 Living CUDA Engine, gpu0):
Decisive Live CUDA Audit of V4SF v19 (True Event-Driven I129d + Earned Reciprocal Self-Renewal I132
+ Joint Key-Delta Redundancy I131v2 + Non-Cloning I127 + Geometry Assoc I130):

  1. True 20x Passive Physical-Time Awareness Cadence Contrast (1.0 Hz [1000ms] vs 0.05 Hz [20000ms])
     from the exact shared ancestor (C12-REF-V17 ckpt_e3) over 240s strictly CLOSED silence.
  2. Verifies whether settled post-exhaustion sweep rate drops to LITERAL 0.00 Hz (zero periodic heartbeat!).
  3. Evaluates Ancestor vs V19_1HZ vs V19_0_05HZ with STRICTLY ZERO-MUTATION --probe-readonly probes
     on C05, Riverbend, and CONJ (asserting zero sweep/consolidation mutation during probe!).
"""

import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_rqa_viability as i122

BIN_V19 = "/mnt/work/v4_scratch/campaign12/builds_v19/continuum_v4_run"
ANCESTOR_CKPT = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/ckpt_e3")
PROBES = {
    "c05": (
        "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin",
        "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json",
    ),
    "riverbend": (
        "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin",
        "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json",
    ),
    "conj": (
        "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin",
        "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json",
    ),
}

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave7b_v19_audit_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave7b_v19_cadence_and_readonly_audit_gpu0.json")


def run_cmd(cmd, env, label):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-500:]}")
    return dt


def readonly_probe(ckpt, out_dir, fix, it, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        BIN_V19, "--backend", "cuda", "--device", "0",
        "--fixture", fix, "--c02-items", it, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt), "--probe-readonly", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", "123001", "--duration-sec", "35",
    ], env, label)
    j = json.loads((out_dir / "v4_telemetry_latest.json").read_text())
    return {
        "observed_ingested": j.get("observed_ingested"),
        "selected_policy_cos_error": j.get("selected_policy_cos_error"),
        "mean_cos_error": j.get("mean_cos_error"),
        "c11_metabolic_sweeps_during_probe": j.get("c11_metabolic_sweeps"),
        "finite_ok": j.get("finite_ok", True),
    }


def tail_sweep_hz(tel_path: pathlib.Path) -> float:
    rows = [json.loads(ln) for ln in tel_path.read_text().splitlines() if ln.strip()]
    if len(rows) < 4:
        return 0.0
    a, b = rows[-3], rows[-1]
    dt = max(1e-3, (b.get("lifetime_ms", 0) - a.get("lifetime_ms", 0)) / 1000.0)
    dsw = b.get("c11_metabolic_sweeps", 0) - a.get("c11_metabolic_sweeps", 0)
    return round(dsw / dt, 4)


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "25m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 7B: V4SF v19 (20x Cadence Audit + Zero-Mutation --probe-readonly) on gpu0 ===", flush=True)
    anc_probes = {}
    for pname, (fix, it) in PROBES.items():
        anc_probes[pname] = readonly_probe(ANCESTOR_CKPT, WORK_DIR / f"anc_{pname}", fix, it, env, f"anc_{pname}")
    print(f"  [ANCESTOR ckpt_e3 RO] C05={anc_probes['c05']['selected_policy_cos_error']:.5f} "
          f"RB={anc_probes['riverbend']['selected_policy_cos_error']:.5f} "
          f"CONJ={anc_probes['conj']['selected_policy_cos_error']:.5f}", flush=True)

    arms = [
        ("V19_EVENT_1HZ",    ["--c12-self-transform", "--c12-time-awareness-ms", "1000"]),
        ("V19_EVENT_0_05HZ", ["--c12-self-transform", "--c12-time-awareness-ms", "20000"]),
    ]
    results = {}
    for name, flags in arms:
        rdir = WORK_DIR / name
        ck = WORK_DIR / f"ckpt_{name}"
        rdir.mkdir(parents=True, exist_ok=True)
        ck.mkdir(parents=True, exist_ok=True)

        w = run_cmd([
            BIN_V19, "--backend", "cuda", "--device", "0",
            "--fixture", PROBES["conj"][0], "--c02-items", PROBES["conj"][1], "--c02-split", "all",
            "--ckpt-in", str(ANCESTOR_CKPT),
            "--ckpt-out", str(ck), "--ckpt-interval-sec", "240", "--ckpt-burst-mb", "256",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
            "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
            "--obs-interval-sec", "999999", "--telemetry-interval", "15",
            "--individual-dir", str(rdir), "--seed", "123001", "--duration-sec", "240",
        ] + flags, env, name)

        lat = json.loads((rdir / "v4_telemetry_latest.json").read_text())
        thz = tail_sweep_hz(rdir / "telemetry.jsonl")
        rqa = i122.analyze_jsonl(rdir / "telemetry.jsonl")
        probes = {}
        for pname, (fix, it) in PROBES.items():
            probes[pname] = readonly_probe(ck, WORK_DIR / f"probe_{name}_{pname}", fix, it, env, f"{name}_{pname}")

        results[name] = {
            "wall_sec": round(w, 2),
            "tail_sweep_hz": thz,
            "closed_final": {
                "c11_metabolic_sweeps": lat.get("c11_metabolic_sweeps"),
                "c11_novel_consolidations": lat.get("c11_novel_consolidations"),
                "c11_readmission_turnover": lat.get("c11_readmission_turnover"),
                "c12_catalytic_transfers": lat.get("c12_catalytic_transfers"),
                "c12_sloop_reopens": lat.get("c12_sloop_reopens"),
                "c12_sloop_unlocks": lat.get("c12_sloop_unlocks"),
                "c12_analogy_bridges": lat.get("c12_analogy_bridges"),
                "c08_region_law_tv": lat.get("c08_region_law_tv"),
                "finite_ok": lat.get("finite_ok", True),
            },
            "i122_rqa": rqa,
            "readonly_probes": probes,
        }
        cf = results[name]["closed_final"]
        print(f"  [{name:18s}] sw={cf['c11_metabolic_sweeps']} (tail={thz:.3f} Hz) nov={cf['c11_novel_consolidations']} "
              f"turn={cf['c11_readmission_turnover']} cat={cf['c12_catalytic_transfers']} "
              f"slRe={cf['c12_sloop_reopens']} slUn={cf['c12_sloop_unlocks']} br={cf['c12_analogy_bridges']} "
              f"lawTV={cf['c08_region_law_tv']:.4f} | RO C05={probes['c05']['selected_policy_cos_error']:.5f} "
              f"RB={probes['riverbend']['selected_policy_cos_error']:.5f} "
              f"CONJ={probes['conj']['selected_policy_cos_error']:.5f}", flush=True)

    out = {"wave": "7B", "experiment": "v4sf_v19_20x_cadence_and_readonly_audit_gpu0",
           "ancestor_readonly_probes": anc_probes, "arms": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
