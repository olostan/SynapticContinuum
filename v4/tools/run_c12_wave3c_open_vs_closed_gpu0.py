#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 3C (Tier 4 Living CUDA Engine, gpu0):
Autonomous Open-World Condition vs Strictly Closed Endogenous Condition (Issue #128).

Compares two matched individuals from birth on StoryWorld C05 (180s active + 180s silence):
  1. OPEN_AUTONOMOUS_V18   : bounded nonlinguistic LookChannel (--c05-inquiry-mode native --c10-learned-epist-disp --c12-self-transform)
                             individual independently decides when to inquire (ASK_NOW / WAIT_INTERNAL / ABSTAIN_QUIET).
  2. CLOSED_ENDOGENOUS_V18 : strictly closed (--no-organs --c05-inquiry-mode off --c12-self-transform), zero external replies.

Both evaluated on identical frozen read-only StoryWorld C05 + Riverbend probes afterwards.
"""

import json
import os
import pathlib
import subprocess
import sys

BIN_V18 = "/mnt/work/v4_scratch/campaign12/builds_v18_final/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LED = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RIV_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_IT  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave3c_open_vs_closed_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave3c_open_vs_closed_gpu0.json")


def run_arm(name: str, extra_flags: list, env: dict):
    d_act = WORK_DIR / f"{name}_active"
    d_sil = WORK_DIR / f"{name}_silence"
    d_ck1 = WORK_DIR / f"ckpt_{name}_1"
    d_ck2 = WORK_DIR / f"ckpt_{name}_2"
    d_prb = WORK_DIR / f"{name}_frozen_probe"
    for d in [d_act, d_sil, d_ck1, d_ck2, d_prb]:
        d.mkdir(parents=True, exist_ok=True)

    base = [
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform",
        "--enable-silence-consolidation", "--seed", "123201",
    ]
    # Phase 1: 180s active intake
    p1 = subprocess.run(base + extra_flags + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--obs-interval-sec", "3", "--telemetry-interval", "15",
        "--individual-dir", str(d_act), "--ckpt-out", str(d_ck1), "--ckpt-interval-sec", "90", "--ckpt-burst-mb", "256",
        "--duration-sec", "180",
    ], env=env, capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"{name} phase1 failed: {p1.stderr[-400:]}")
    j1 = json.loads((d_act / "v4_telemetry_latest.json").read_text())

    # Phase 2: 180s zero-observation continuation
    p2 = subprocess.run(base + extra_flags + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--ckpt-in", str(d_ck1), "--ckpt-out", str(d_ck2), "--ckpt-interval-sec", "90", "--ckpt-burst-mb", "256",
        "--obs-interval-sec", "99999", "--telemetry-interval", "15",
        "--individual-dir", str(d_sil), "--duration-sec", "180",
    ], env=env, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"{name} phase2 failed: {p2.stderr[-400:]}")
    j2 = json.loads((d_sil / "v4_telemetry_latest.json").read_text())

    # Phase 3: Identical frozen read-only probe on Riverbend (unseen transfer)
    p3 = subprocess.run(base + [
        "--fixture", RIV_FIX, "--c02-items", RIV_IT, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(d_ck2), "--freeze-learning", "--no-organs",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(d_prb), "--duration-sec", "35",
    ], env=env, capture_output=True, text=True)
    if p3.returncode != 0:
        raise RuntimeError(f"{name} probe failed: {p3.stderr[-400:]}")
    j3 = json.loads((d_prb / "v4_telemetry_latest.json").read_text())

    return {
        "phase1_active_180s": {
            "observed_ingested": j1.get("observed_ingested"),
            "inquiry_proposals": j1.get("inquiry_proposals"),
            "native_info_discoveries": j1.get("native_info_discoveries"),
            "native_empty_rejects": j1.get("native_empty_rejects"),
            "c10_epist_waits": j1.get("c10_epist_waits"),
            "c10_epist_abstains": j1.get("c10_epist_abstains"),
            "c12_catalytic_transfers": j1.get("c12_catalytic_transfers"),
            "c12_sloop_reopens": j1.get("c12_sloop_reopens"),
            "selected_policy_cos_error": j1.get("selected_policy_cos_error"),
            "finite_ok": j1.get("finite_ok", True),
        },
        "phase2_silence_180s": {
            "in_silence": j2.get("in_silence"),
            "observed_ingested": j2.get("observed_ingested"),
            "c11_novel_consolidations": j2.get("c11_novel_consolidations"),
            "c11_readmission_turnover": j2.get("c11_readmission_turnover"),
            "c12_catalytic_transfers": j2.get("c12_catalytic_transfers"),
            "c12_sloop_reopens": j2.get("c12_sloop_reopens"),
            "c08_region_law_tv": j2.get("c08_region_law_tv"),
            "finite_ok": j2.get("finite_ok", True),
        },
        "phase3_frozen_riverbend_probe": {
            "observed_ingested": j3.get("observed_ingested"),
            "selected_policy_cos_error": j3.get("selected_policy_cos_error"),
            "mean_cos_error": j3.get("mean_cos_error"),
            "finite_ok": j3.get("finite_ok", True),
        },
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "20m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 3C: Autonomous Open-World vs Closed Endogenous V18 (gpu0) ===", flush=True)
    res_open = run_arm("OPEN_AUTONOMOUS_V18", ["--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LED], env)
    res_closed = run_arm("CLOSED_ENDOGENOUS_V18", ["--no-organs", "--c05-inquiry-mode", "off"], env)

    for nm, r in [("OPEN_AUTONOMOUS_V18", res_open), ("CLOSED_ENDOGENOUS_V18", res_closed)]:
        p1, p2, p3 = r["phase1_active_180s"], r["phase2_silence_180s"], r["phase3_frozen_riverbend_probe"]
        print(f"  [{nm:22s}] P1 inq={p1['inquiry_proposals']} disc={p1['native_info_discoveries']} "
              f"waits={p1['c10_epist_waits']} abst={p1['c10_epist_abstains']} cat={p1['c12_catalytic_transfers']} "
              f"| P2 sil={p2['in_silence']} obs={p2['observed_ingested']} nov={p2['c11_novel_consolidations']} "
              f"cat={p2['c12_catalytic_transfers']} slRe={p2['c12_sloop_reopens']} "
              f"| P3 FrozenRiv sel={p3['selected_policy_cos_error']:.5f}", flush=True)

    out = {"wave": "3C", "experiment": "autonomous_open_vs_closed_v18_gpu0",
           "OPEN_AUTONOMOUS_V18": res_open, "CLOSED_ENDOGENOUS_V18": res_closed}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
