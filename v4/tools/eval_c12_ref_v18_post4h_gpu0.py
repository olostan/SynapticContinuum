#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Post-4h Forensic & Functional Evaluation of C12-REF-V18 (gpu0):
  1. Parses C12-REF-V18's full 4-hour closed-silence telemetry.jsonl and logs every spontaneous
     endogenous transition (novelty, turnover, chained discovery, LawTV, cross-region wake).
  2. Evaluates C12-REF-V18/ckpt_e3 (pre-silence) vs C12-REF-V18/ckpt_closed (post-4h closed silence)
     on identical frozen read-only probes (--freeze-learning --no-organs) for C05, Riverbend, and CONJ.
  3. Runs a 3-minute live wake probe on Riverbend from ckpt_closed to verify post-4h developmental readiness.
"""

import json
import os
import pathlib
import subprocess
import time

BIN_V18 = "/mnt/work/v4_scratch/campaign12/builds_v18_i126/continuum_v4_run"
REF_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v18_gpu1")
OUT_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v18_post4h_eval")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/ref_v18_post4h_functional_eval_gpu0.json")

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


def run_cmd(cmd, env, label):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-500:]}")
    return dt


def frozen_probe(ckpt, out_dir, fix, it, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--fixture", fix, "--c02-items", it, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt), "--freeze-learning", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", "120001", "--duration-sec", "35",
    ], env, label)
    j = json.loads((out_dir / "v4_telemetry_latest.json").read_text())
    return {
        "observed_ingested": j.get("observed_ingested"),
        "selected_policy_cos_error": j.get("selected_policy_cos_error"),
        "mean_cos_error": j.get("mean_cos_error"),
        "finite_ok": j.get("finite_ok", True),
    }


def extract_events(tel_path: pathlib.Path):
    events = []
    prev = None
    for line in tel_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if prev is not None:
            d_nov = r.get("c11_novel_consolidations", 0) - prev.get("c11_novel_consolidations", 0)
            d_turn = r.get("c11_readmission_turnover", 0) - prev.get("c11_readmission_turnover", 0)
            d_chain = r.get("c08_chained_discoveries", 0) - prev.get("c08_chained_discoveries", 0)
            d_law = abs(float(r.get("c08_region_law_tv", 0.0)) - float(prev.get("c08_region_law_tv", 0.0)))
            if d_nov != 0 or d_turn != 0 or d_chain != 0 or d_law > 5e-5:
                events.append({
                    "lifetime_sec": round(r.get("lifetime_ms", 0) / 1000.0, 1),
                    "sweeps": r.get("c11_metabolic_sweeps"),
                    "d_nov": d_nov,
                    "nov": r.get("c11_novel_consolidations"),
                    "d_turn": d_turn,
                    "turn": r.get("c11_readmission_turnover"),
                    "d_chain": d_chain,
                    "lawTV": round(float(r.get("c08_region_law_tv", 0.0)), 6),
                })
        prev = r
    return events


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "20m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    tel_path = REF_DIR / "era4_closed_endogenous" / "telemetry.jsonl"
    events = extract_events(tel_path)
    late_events = [e for e in events if e["lifetime_sec"] >= 3600.0]

    ckpt_pre = REF_DIR / "ckpt_e3"
    ckpt_post = REF_DIR / "ckpt_closed"

    print(f"=== C12-REF-V18 Post-4h Forensic & Functional Eval (total_events={len(events)}, late>=1h={len(late_events)}) ===", flush=True)
    pre_res, post_res = {}, {}
    for pname, (fix, it) in PROBES.items():
        pre_res[pname] = frozen_probe(ckpt_pre, OUT_DIR / f"pre_{pname}", fix, it, env, f"pre_{pname}")
        post_res[pname] = frozen_probe(ckpt_post, OUT_DIR / f"post_{pname}", fix, it, env, f"post_{pname}")
        print(f"  [FROZEN {pname:9s}] pre={pre_res[pname]['selected_policy_cos_error']:.5f} -> "
              f"post4h={post_res[pname]['selected_policy_cos_error']:.5f} "
              f"(delta={post_res[pname]['selected_policy_cos_error'] - pre_res[pname]['selected_policy_cos_error']:+.5f})",
              flush=True)

    # 3-minute live wake probe on Riverbend from ckpt_closed
    wake_dir = OUT_DIR / "post4h_wake_riverbend"
    wake_dir.mkdir(parents=True, exist_ok=True)
    fix_rb, it_rb = PROBES["riverbend"]
    run_cmd([
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--fixture", fix_rb, "--c02-items", it_rb, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt_post), "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform", "--enable-silence-consolidation",
        "--obs-interval-sec", "0.5", "--telemetry-interval", "15",
        "--individual-dir", str(wake_dir), "--seed", "120001", "--duration-sec", "180",
    ], env, "post4h_wake_riverbend")
    wlat = json.loads((wake_dir / "v4_telemetry_latest.json").read_text())
    wake_res = {
        "observed_ingested": wlat.get("observed_ingested"),
        "c11_novel_consolidations": wlat.get("c11_novel_consolidations"),
        "c11_readmission_turnover": wlat.get("c11_readmission_turnover"),
        "selected_policy_cos_error": wlat.get("selected_policy_cos_error"),
        "finite_ok": wlat.get("finite_ok", True),
    }
    print(f"  [WAKE 3m Riverbend] obs={wake_res['observed_ingested']} nov={wake_res['c11_novel_consolidations']} "
          f"turn={wake_res['c11_readmission_turnover']} sel={wake_res['selected_policy_cos_error']:.5f} fin={wake_res['finite_ok']}",
          flush=True)

    out = {
        "experiment": "c12_ref_v18_post4h_forensic_and_functional_eval",
        "total_events": len(events),
        "late_events_after_1h": late_events,
        "frozen_pre_silence": pre_res,
        "frozen_post_4h_silence": post_res,
        "live_wake_3m_riverbend": wake_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
