#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 26B: ~10-Minute Wall-Clock Integrated Inquiry + I103 Multi-Era Life (gpu1 RTX 5060 Ti)
Tests whether combining live native LookChannel inquiry + I103 homeostatic synaptic downscaling across
interleaved silence/reading/inquiry eras stays completely free of saturation, fading, or interference:
  Phase 1: 4 Books (417 obs)
  Phase 2: 5h sim (~5m wall) pure zero-stimulus I103 thinking
  Phase 3: Active Riverbend with LIVE native LookChannel inquiry (300s sim)
  Phase 4: Another 5h sim (~5m wall) pure zero-stimulus I103 thinking
  Phase 5: Return to Book 1 (Alderbrook) retention check!
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave26b_gpu1_10m"
OUT_JSON = "docs/campaign10_evidence/wave26b_long_wall_inq_i103_gpu1.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LED    = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"


def run_step(args, tag):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr[-600:]}")
    m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    m["_wall_sec"] = round(dt, 3)
    return m


def parse_dir(idir):
    snaps = []
    tpath = os.path.join(idir, "telemetry.jsonl")
    if os.path.exists(tpath):
        with open(tpath) as tf:
            for line in tf:
                if line.strip().startswith("{"):
                    o = json.loads(line)
                    snaps.append({
                        "sim_h": round((o.get("sim_ms") or 0) / 3600000.0, 2),
                        "slots": o.get("c08_durable_slots", 0),
                        "chain": o.get("c08_chained_discoveries", 0),
                        "xwk": o.get("c08_cross_region_wakes", 0),
                        "rest": o.get("c08_regions_resting", 0),
                        "lawTV": round(o.get("c08_region_law_tv") or 0.0, 4),
                        "sat": round(o.get("c08_mod_sat") or 0.0, 3),
                    })
    mic_cnt = 0
    for fn in sorted(os.listdir(idir)):
        if "microscope" in fn.lower() and ".jsonl" in fn.lower():
            with open(os.path.join(idir, fn)) as mf:
                mic_cnt += sum(1 for l in mf if l.strip().startswith("{"))
    if len(snaps) > 10:
        idxs = [int(round(i * (len(snaps) - 1) / 9.0)) for i in range(10)]
        curve = [snaps[i] for i in idxs]
    else:
        curve = snaps
    return len(snaps), mic_cnt, curve


def main():
    if os.path.exists(SCRATCH):
        shutil.rmtree(SCRATCH)
    os.makedirs(SCRATCH)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    p = subprocess.run(
        [RLEASE, "acquire", "gpu1", "--ttl", "20m", "--wait", "10m", "--owner", "c10_wave26b_gpu1", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire gpu1 failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu1 (RTX 5060 Ti), token={tok}", flush=True)
    try:
        base = [
            "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
            "--seed", "26201",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
        ]
        books = [
            ("B1_Alderbrook",  C08_MV, C08_ITEMS, "all",         120, False),
            ("B2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   120, True),
            ("B3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", 120, True),
            ("B4_Riverbend",   RB_MV,  RB_ITEMS,  "all",         120, True),
        ]
        prev_ck = None
        b1_init_err = 0.0
        print("\n=== Wave 26B (gpu1 RTX 5060 Ti): 4 Books -> 5h Silence -> Live Inquiry -> 5h Silence -> Return ===", flush=True)
        for name, mv, items, split, dur, rst in books:
            ck = os.path.join(SCRATCH, f"{name}_ckpt")
            args = list(base) + ["--no-telemetry", "--fixture", mv, "--c02-items", items, "--c02-split", split,
                                 "--duration-sec", str(dur), "--ckpt-out", ck]
            if prev_ck:
                args += ["--fork-from", prev_ck]
            if rst:
                args += ["--world-reset-cursor"]
            m = run_step(args, name)
            if name == "B1_Alderbrook":
                b1_init_err = round(m.get("selected_policy_cos_error") or 0.0, 5)
            prev_ck = ck

        # Phase 2: 5h sim (~5m wall) pure zero-stimulus I103 thinking
        ck_s1 = os.path.join(SCRATCH, "SIL1_ckpt")
        id_s1 = os.path.join(SCRATCH, "SIL1_ind")
        os.makedirs(id_s1)
        m_s1 = run_step(list(base) + [
            "--fork-from", prev_ck, "--ckpt-out", ck_s1,
            "--individual-dir", id_s1, "--obs-interval-sec", "5.0",
            "--microscope-interval-sec", "30", "--microscope-max-mb", "16",
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
            "--duration-sec", "18000",
        ], "SIL1_5H")
        ns1, mic1, c1 = parse_dir(id_s1)
        print(f"  [SIL1_5H   ] wall={m_s1['_wall_sec']:.1f}s chain={m_s1.get('c08_chained_discoveries',0)} "
              f"xwk={m_s1.get('c08_cross_region_wakes',0)} lawTV={m_s1.get('c08_region_law_tv',0):.4f} "
              f"sat={m_s1.get('c08_mod_sat',0):.2f} mic={mic1}", flush=True)

        # Phase 3: Active Riverbend with LIVE native LookChannel inquiry!
        ck_inq = os.path.join(SCRATCH, "INQ_ckpt")
        m_inq = run_step(list(base) + [
            "--no-telemetry", "--fork-from", ck_s1, "--world-reset-cursor", "--ckpt-out", ck_inq,
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
            "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LED,
            "--duration-sec", "300",
        ], "LIVE_INQ")
        print(f"  [LIVE_INQ  ] wall={m_inq['_wall_sec']:.1f}s sel={m_inq.get('selected_policy_cos_error',0):.4f} "
              f"inq={m_inq.get('c05_live_inquiries',0)}({m_inq.get('c05_inquiry_target_hits',0)}) "
              f"ep={m_inq.get('c05_coexisting_stream_commits',0)} chain={m_inq.get('c08_chained_discoveries',0)}", flush=True)

        # Phase 4: Second 5h sim (~5m wall) pure zero-stimulus I103 thinking post-inquiry!
        ck_s2 = os.path.join(SCRATCH, "SIL2_ckpt")
        id_s2 = os.path.join(SCRATCH, "SIL2_ind")
        os.makedirs(id_s2)
        m_s2 = run_step(list(base) + [
            "--fork-from", ck_inq, "--ckpt-out", ck_s2,
            "--individual-dir", id_s2, "--obs-interval-sec", "5.0",
            "--microscope-interval-sec", "30", "--microscope-max-mb", "16",
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
            "--duration-sec", "18000",
        ], "SIL2_5H")
        ns2, mic2, c2 = parse_dir(id_s2)
        print(f"  [SIL2_5H   ] wall={m_s2['_wall_sec']:.1f}s chain={m_s2.get('c08_chained_discoveries',0)} "
              f"xwk={m_s2.get('c08_cross_region_wakes',0)} lawTV={m_s2.get('c08_region_law_tv',0):.4f} "
              f"sat={m_s2.get('c08_mod_sat',0):.2f} mic={mic2}", flush=True)

        # Phase 5: Return to Book 1 retention check
        ck_ret = os.path.join(SCRATCH, "RET_B1_ckpt")
        m_ret = run_step(list(base) + [
            "--no-telemetry", "--fork-from", ck_s2, "--world-reset-cursor", "--ckpt-out", ck_ret,
            "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
            "--duration-sec", "120",
        ], "RET_B1")
        b1_ret = round(m_ret.get("selected_policy_cos_error") or 0.0, 5)
        tot_wall = round(m_s1["_wall_sec"] + m_inq["_wall_sec"] + m_s2["_wall_sec"], 2)
        print(f"  [RET_B1    ] tot_wall={tot_wall:.1f}s ({tot_wall/60:.1f}m) sel={b1_ret:.4f} (vs init {b1_init_err:.4f}) "
              f"leaks={m_ret.get('leaked_rejected',0)} nf={m_ret.get('nonfinite_rejects',0)}", flush=True)

        res = {
            "experiment": "c10_wave26b_long_wall_inq_i103_gpu1",
            "gpu": "gpu1_rtx5060ti",
            "total_wall_sec": tot_wall,
            "b1_init_err": b1_init_err,
            "b1_return_err": b1_ret,
            "sil1_5h": {"wall_sec": m_s1["_wall_sec"], "chain": m_s1.get("c08_chained_discoveries", 0),
                        "xwk": m_s1.get("c08_cross_region_wakes", 0), "lawTV": round(m_s1.get("c08_region_law_tv") or 0.0, 5),
                        "sat": round(m_s1.get("c08_mod_sat") or 0.0, 4), "mic": mic1, "snaps": ns1, "curve": c1,
                        "leaks": m_s1.get("leaked_rejected", 0), "nf": m_s1.get("nonfinite_rejects", 0)},
            "live_inq": {"wall_sec": m_inq["_wall_sec"], "sel_err": round(m_inq.get("selected_policy_cos_error") or 0.0, 5),
                         "inq_live": m_inq.get("c05_live_inquiries", 0), "inq_hits": m_inq.get("c05_inquiry_target_hits", 0),
                         "ep_comm": m_inq.get("c05_coexisting_stream_commits", 0)},
            "sil2_5h": {"wall_sec": m_s2["_wall_sec"], "chain": m_s2.get("c08_chained_discoveries", 0),
                        "xwk": m_s2.get("c08_cross_region_wakes", 0), "lawTV": round(m_s2.get("c08_region_law_tv") or 0.0, 5),
                        "sat": round(m_s2.get("c08_mod_sat") or 0.0, 4), "mic": mic2, "snaps": ns2, "curve": c2,
                        "leaks": m_s2.get("leaked_rejected", 0), "nf": m_s2.get("nonfinite_rejects", 0)},
        }
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu1", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu1", flush=True)


if __name__ == "__main__":
    main()
