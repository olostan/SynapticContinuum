#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 4A: Accelerated Live Full-Engine Verification
Uses resource-leased (rlease) to acquire gpu0 (RTX 3080 Ti) cleanly, and runs:
  1. Exp 4A-1 (n=3 seeds): Pure-Read Ancestor (c08) -> 120s Silence -> 100% Unseen storyworld_c05 (--pred-law P1 --sim-clock)
     Tests I90 Precision-Weighted Functional Routing & --sim-clock speedup in live ContinuumEngine!
  2. Exp 4A-2 (n=3 seeds): Live Full-Engine Nonlinguistic Inquiry on riverbend_c05_long (native/off/random/reactive, --sim-clock)
  3. Exp 4A-3 (1 sim-hour = 3,600s @ 10 Hz): Accelerated Long-Horizon Living Individual with Live Inquiry!
"""

import json
import os
import shutil
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave4a"
OUT_JSON = "docs/campaign10_evidence/wave4a_live_engine_simclock.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"

def acquire_gpu(res="gpu0", ttl="20m", wait="12m", owner="c10_wave4a"):
    print(f"[rlease] acquiring {res} (ttl={ttl}, wait={wait})...", flush=True)
    p = subprocess.run([RLEASE, "acquire", res, "--ttl", ttl, "--wait", wait, "--owner", owner, "--pid", str(os.getpid())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire {res} failed ({p.returncode}): {p.stderr.strip()}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired {res}, token={tok}", flush=True)
    return tok

def release_gpu(res, tok):
    if not tok:
        return
    subprocess.run([RLEASE, "release", res, "--token", tok], capture_output=True, text=True)
    print(f"[rlease] released {res}", flush=True)

def run_engine(args, tag, cuda_dev="0"):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = cuda_dev
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        print(f"[ERR] {tag} exited {p.returncode}:\n{p.stderr[-800:]}", flush=True)
        raise RuntimeError(f"{tag} failed")
    # Last JSON line on stdout is final telemetry
    last_json = None
    for line in reversed(p.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            last_json = json.loads(line)
            break
    if last_json is None:
        raise RuntimeError(f"{tag}: no telemetry JSON on stdout")
    last_json["_wall_sec"] = round(dt, 3)
    return last_json

def compact(m):
    return {
        "wall_sec": m.get("_wall_sec", 0.0),
        "sim_ms": m.get("sim_ms", 0),
        "obs": m.get("observed_ingested", 0),
        "prosp": m.get("prospective_clean", 0),
        "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 5),
        "p1_err": round(m.get("p1_cos_error") or 0.0, 5),
        "p0_err": round(m.get("p0_cos_error") or 0.0, 5),
        "bops": m.get("c09_bilin_ops", 0),
        "mphi": m.get("c09_meta_phi_ops", 0),
        "durHits": m.get("c09_durable_read_hits", 0),
        "bilHits": m.get("c09_bilin_pred_hits", 0),
        "slots": m.get("c08_durable_slots", 0),
        "xwk": m.get("c08_cross_region_wakes", 0),
        "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
        "inq_live": m.get("c05_live_inquiries", 0),
        "inq_hits": m.get("c05_inquiry_target_hits", 0),
        "inq_disc": m.get("c05_native_info_discoveries", 0),
        "inq_emp": m.get("c05_native_empty_rejects", 0),
        "ep_comm": m.get("c05_coexisting_stream_commits", 0),
        "xrdv": m.get("c05_cross_stream_rdv_hits", 0),
        "xsig": m.get("c05_cross_stream_sig_hits", 0),
        "leaks": m.get("leaked_rejected", 0),
        "nonfinite": m.get("nonfinite_rejects", 0),
    }

def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    tok = acquire_gpu("gpu0", ttl="20m", wait="12m", owner="c10_wave4a")
    results = {"experiment": "c10_wave4a_live_engine_simclock", "gpu": "gpu0_rtx3080ti", "lease_token_prefix": tok[:8]}
    try:
        # --- EXP 4A-1: n=3 seeds Pure-Read -> 120s Silence -> 100% Unseen storyworld_c05 (--pred-law P1 --sim-clock) ---
        print("\n=== EXP 4A-1: n=3 Pure-Read -> 120s Silence -> Unseen storyworld_c05 (P1 + I90 + --sim-clock) ===", flush=True)
        e1_rows = []
        for seed in [10901, 10902, 10903]:
            sdir = os.path.join(SCRATCH, f"e1_s{seed}")
            if os.path.exists(sdir):
                shutil.rmtree(sdir)
            os.makedirs(sdir)
            base_c08 = [
                "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                "--no-telemetry", "--seed", str(seed),
                "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
            ]
            # Stage 1: Pure Read (inhibit silence)
            ck_ref = os.path.join(sdir, "ref_pure_read")
            m_ref = run_engine(base_c08 + ["--c04-sig-inhibit-silence", "--duration-sec", "60", "--ckpt-out", ck_ref],
                               f"REF_s{seed}")
            # Stage 2: 120s pure zero-input silence (3 siblings)
            sil_common = [
                "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                "--no-telemetry", "--seed", str(seed),
                "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--duration-sec", "120",
            ]
            ck_v15  = os.path.join(sdir, "sib_v15")
            ck_sham = os.path.join(sdir, "sib_sham")
            ck_c08  = os.path.join(sdir, "sib_c08")
            m_sv15  = run_engine(sil_common + ["--c09-func-geom", "--fork-from", ck_ref, "--ckpt-out", ck_v15], f"SV15_s{seed}")
            m_ssham = run_engine(sil_common + ["--c09-func-geom", "--c09-op-sham", "--fork-from", ck_ref, "--ckpt-out", ck_sham], f"SSHAM_s{seed}")
            m_sc08  = run_engine(sil_common + ["--fork-from", ck_ref, "--ckpt-out", ck_c08], f"SC08_s{seed}")

            # Stage 3: 100% Unseen storyworld_c05 (full corpus, 45s sim)
            xfer_common = [
                "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                "--no-telemetry", "--seed", str(seed),
                "--fixture", C05_MV, "--c02-items", C05_ITEMS, "--c02-split", "all",
                "--world-reset-cursor", "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--duration-sec", "45",
            ]
            mx_v15   = run_engine(xfer_common + ["--c09-func-geom", "--fork-from", ck_v15,  "--ckpt-out", os.path.join(sdir, "x_v15")],   f"XV15_s{seed}")
            mx_sham  = run_engine(xfer_common + ["--c09-func-geom", "--fork-from", ck_sham, "--ckpt-out", os.path.join(sdir, "x_sham")],  f"XSHAM_s{seed}")
            mx_nosil = run_engine(xfer_common + ["--c09-func-geom", "--fork-from", ck_ref,  "--ckpt-out", os.path.join(sdir, "x_nosil")], f"XNOSIL_s{seed}")
            mx_c08   = run_engine(xfer_common + ["--fork-from", ck_c08,                     "--ckpt-out", os.path.join(sdir, "x_c08")],   f"XC08_s{seed}")

            row = {
                "seed": seed,
                "ref": compact(m_ref),
                "sib_v15": compact(m_sv15), "sib_sham": compact(m_ssham), "sib_c08": compact(m_sc08),
                "xfer_v15": compact(mx_v15), "xfer_sham2v15": compact(mx_sham),
                "xfer_nosil": compact(mx_nosil), "xfer_c08": compact(mx_c08),
            }
            e1_rows.append(row)
            print(f"  seed={seed} | V15 sel={row['xfer_v15']['sel_err']:.4f} (dur={row['xfer_v15']['durHits']} xwk={row['xfer_v15']['xwk']} slots={row['xfer_v15']['slots']} wall={row['xfer_v15']['wall_sec']}s)"
                  f" | SHAM sel={row['xfer_sham2v15']['sel_err']:.4f} (dur={row['xfer_sham2v15']['durHits']} xwk={row['xfer_sham2v15']['xwk']})"
                  f" | NOSIL sel={row['xfer_nosil']['sel_err']:.4f} | C08 sel={row['xfer_c08']['sel_err']:.4f}", flush=True)
        results["exp4a1_p1_transfer"] = e1_rows

        # --- EXP 4A-2: Live Full-Engine Inquiry on riverbend_c05_long (n=3 seeds, 180s sim, --sim-clock) ---
        print("\n=== EXP 4A-2: Live Full-Engine Nonlinguistic Inquiry on riverbend_c05_long (n=3, 180s sim) ===", flush=True)
        e2_rows = []
        for seed in [10911, 10912, 10913]:
            arm_res = {"seed": seed}
            for mode in ["native", "off", "random", "reactive"]:
                args = [
                    "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                    "--no-telemetry", "--seed", str(seed),
                    "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
                    "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
                    "--c05-inquiry-mode", mode, "--c05-look-ledger", RB_LEDGER,
                    "--duration-sec", "180",
                ]
                m = run_engine(args, f"RB_{mode}_s{seed}")
                arm_res[mode] = compact(m)
            e2_rows.append(arm_res)
            print(f"  seed={seed} | NAT: sel={arm_res['native']['sel_err']:.4f} inq={arm_res['native']['inq_live']} hit={arm_res['native']['inq_hits']} ep={arm_res['native']['ep_comm']} xrdv={arm_res['native']['xrdv']} wall={arm_res['native']['wall_sec']}s"
                  f" | OFF: sel={arm_res['off']['sel_err']:.4f}"
                  f" | RAND: sel={arm_res['random']['sel_err']:.4f} inq={arm_res['random']['inq_live']} hit={arm_res['random']['inq_hits']}"
                  f" | REACT: sel={arm_res['reactive']['sel_err']:.4f} inq={arm_res['reactive']['inq_live']} hit={arm_res['reactive']['inq_hits']}", flush=True)
        results["exp4a2_riverbend_inquiry"] = e2_rows

        # --- EXP 4A-3: Accelerated 1-Hour (3,600s sim = 36,000 ticks @ 10 Hz) Live Full-Engine Life! ---
        print("\n=== EXP 4A-3: Accelerated 1-Hour (3,600s sim) Live Full-Engine Life with Inquiry (--sim-clock) ===", flush=True)
        e3 = {}
        for mode in ["native", "off"]:
            args = [
                "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                "--no-telemetry", "--seed", "10999",
                "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
                "--c05-inquiry-mode", mode, "--c05-look-ledger", RB_LEDGER,
                "--duration-sec", "3600",
            ]
            m = run_engine(args, f"1H_{mode}")
            c = compact(m)
            c["realtime_speedup_x"] = round(3600.0 / max(0.001, c["wall_sec"]), 1)
            e3[mode] = c
            print(f"  1H_{mode}: wall={c['wall_sec']}s ({c['realtime_speedup_x']}x RT!) sim_ms={c['sim_ms']} sel={c['sel_err']:.4f} inq={c['inq_live']} hit={c['inq_hits']} ep={c['ep_comm']} slots={c['slots']} xwk={c['xwk']} leaks={c['leaks']} nf={c['nonfinite']}", flush=True)
        results["exp4a3_1hour_full_engine"] = e3

        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved Wave 4A evidence to {OUT_JSON}", flush=True)
    finally:
        release_gpu("gpu0", tok)

if __name__ == "__main__":
    main()
