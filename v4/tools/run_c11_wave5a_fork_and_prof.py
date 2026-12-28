#!/usr/bin/env python3
"""Campaign 11 Wave 5A (gpu0): Live CUDA Matched-Ancestor Real-Time Fork + Nsight Profile Comparison."""
import json
import os
import subprocess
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
    "c08_region_law_tv", "c08_mod_sat", "c09_bilin_ops", "c09_meta_phi_ops",
    "c09_bilin_pred_hits", "c09_durable_read_hits", "c05_live_inquiries",
    "c05_inquiry_target_hits", "c10_geom_inquiries",
    "c11_refl_bifurcations", "c11_novel_consolidations", "c11_readmission_turnover",
    "c11_metabolic_sweeps", "c11_earned_quiet_ticks", "finite_ok"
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


def run_one(args, env):
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"failed rc={p.returncode}: {p.stderr[-400:]}")
    d = parse_last_json(p.stdout)
    out = {k: d.get(k) for k in KEYS}
    out["wall_sec"] = round(dt, 3)
    return out


def main():
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    base = Path("/mnt/work/v4_scratch/campaign11/wave5a_fork_gpu0")
    base.mkdir(parents=True, exist_ok=True)
    anc_dir = base / "ancestor"
    anc_ckpt = base / "anc_ckpt"
    anc_dir.mkdir(exist_ok=True)
    anc_ckpt.mkdir(exist_ok=True)

    print("[Wave 5A] Stage 1: Shared Real-Time Ancestor on StoryWorld C05 (60s wall)...", flush=True)
    anc = run_one([
        "--backend", "cuda", "--device", "0",
        "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--individual-dir", str(anc_dir), "--ckpt-out", str(anc_ckpt),
        "--seed", "11501", "--duration-sec", "60", "--no-telemetry"
    ], env)
    print(f"  [ANC] wall={anc['wall_sec']}s obs={anc['observed_ingested']} metSw={anc['c11_metabolic_sweeps']} "
          f"slots={anc['c08_durable_slots']} novel={anc['c11_novel_consolidations']} sel={anc['selected_policy_cos_error']:.5f}",
          flush=True)

    arms = [
        ("LIVE_C11_REFLECTIVE", ["--c11-reflective", "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LEDGER]),
        ("LIVE_C10_10HZ_BASE",  ["--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LEDGER]),
        ("LIVE_OP_SHAM",        ["--c11-reflective", "--c09-op-sham", "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LEDGER]),
    ]
    fork_results = {}
    for name, extra in arms:
        fdir = base / name
        fdir.mkdir(exist_ok=True)
        r = run_one([
            "--backend", "cuda", "--device", "0",
            "--fixture", RB_FIX, "--c02-items", RB_ITEMS, "--c02-split", "all", "--world-reset-cursor",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory",
            "--c08-self-dev", "--c09-func-geom",
            "--enable-silence-consolidation",
            "--individual-dir", str(fdir), "--ckpt-in", str(anc_ckpt),
            "--seed", "11501", "--duration-sec", "90", "--no-telemetry"
        ] + extra, env)
        fork_results[name] = r
        print(f"  [{name:20s}] wall={r['wall_sec']}s obs={r['observed_ingested']} metSw={r['c11_metabolic_sweeps']} "
              f"slots={r['c08_durable_slots']} novel={r['c11_novel_consolidations']} turn={r['c11_readmission_turnover']} "
              f"xwk={r['c08_cross_region_wakes']} lawTV={r['c08_region_law_tv']:.4f} "
              f"inq={r['c05_live_inquiries']}({r['c05_inquiry_target_hits']}) sel={r['selected_policy_cos_error']:.5f} fin={r['finite_ok']}",
              flush=True)

    # Also verify live fail-closed rejection of pre-closeout C10 v15 checkpoint (if present on disk!)
    c10_v15_ckpt = Path("/mnt/work/v4_scratch/campaign10/wave27_gpu0_168h/B1_Alderbrook_ckpt")
    v15_rejected_ok = None
    if c10_v15_ckpt.exists():
        p = subprocess.run([
            BIN, "--backend", "cuda", "--device", "0",
            "--fixture", C05_FIX, "--c02-items", C05_ITEMS, "--c02-split", "all",
            "--pred-law", "P1", "--c04-sig-mode", "meta_auto", "--c08-self-dev",
            "--c09-func-geom", "--c11-reflective", "--c11-allow-v16-migration",
            "--ckpt-in", str(c10_v15_ckpt), "--duration-sec", "2", "--no-telemetry"
        ], env=env, capture_output=True, text=True)
        v15_rejected_ok = (p.returncode != 0)
        print(f"  [HISTORICAL C10 v15 CKPT FAIL-CLOSED CHECK] rc={p.returncode} rejected_ok={v15_rejected_ok}", flush=True)

    out = {
        "experiment": "c11_wave5a_live_cuda_fork_gpu0",
        "ancestor_c05_60s": anc,
        "forks_riverbend_90s": fork_results,
        "historical_c10_v15_fail_closed_ok": v15_rejected_ok,
    }
    out_path = Path("docs/campaign11_evidence/wave5a_live_cuda_fork_gpu0.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Wave 5A] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
