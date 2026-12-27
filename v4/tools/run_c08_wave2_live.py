#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 08 Wave 2 Live Integrated Runner.
Runs:
  Mode "multistory": 3-seed matched causal comparison on clean 165-item multi-story corpus
                     (82.5s reading + 97.5s genuine end-of-corpus zero-input silence)
  Mode "forks":      Matched-prefix counterfactual fork test:
                     Reference individual on StoryWorld C06 -> checkpoint -> 4 counterfactual forks
                     testing whether post-corpus self-development causally alters unseen Riverbend!
"""
import json
import os
import subprocess
import sys
import time


def run_cmd(cmd, env=None):
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"[ERR] rc={r.returncode} dt={dt:.1f}s cmd={' '.join(cmd)}")
        print(r.stderr[-1000:])
        return None, dt
    # Last non-empty line of stdout is final telemetry JSON
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        print(f"[ERR] no JSON in stdout for {' '.join(cmd)}")
        return None, dt
    return json.loads(lines[-1]), dt


def parse_timeline_post_corpus(ind_dir, cutoff_ms=85000):
    p = os.path.join(ind_dir, "telemetry.jsonl")
    if not os.path.exists(p):
        return {}
    early, late = None, None
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            ms = d.get("lifetime_ms", 0)
            if ms >= cutoff_ms and early is None:
                early = d
            late = d
    if not early or not late:
        return {}
    return {
        "t_early_ms": early.get("lifetime_ms", 0),
        "t_late_ms": late.get("lifetime_ms", 0),
        "d_ops": late.get("c08_ops_extracted", 0) - early.get("c08_ops_extracted", 0),
        "d_rem": late.get("c08_remote_awakenings", 0) - early.get("c08_remote_awakenings", 0),
        "d_hyp": late.get("c08_op_hyp_proposals", 0) - early.get("c08_op_hyp_proposals", 0),
        "d_win": late.get("c08_op_hyp_wins", 0) - early.get("c08_op_hyp_wins", 0),
        "d_qsk": late.get("c08_op_quiet_skips", 0) - early.get("c08_op_quiet_skips", 0),
        "d_silC": late.get("endo_silence_cascades", 0) - early.get("endo_silence_cascades", 0),
        "d_swp": late.get("c07_recon_sweeps", 0) - early.get("c07_recon_sweeps", 0),
        "d_set": late.get("c07_settled", 0) - early.get("c07_settled", 0),
        "d_flp": late.get("c07_stance_flips", 0) - early.get("c07_stance_flips", 0),
        "in_silence_late": late.get("in_silence", False),
    }


def run_multistory(gpu_id, bin_path, out_root):
    os.makedirs(out_root, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    corpus_bin = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
    corpus_js  = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"

    arms = [
        ("C08_SELF_DEV", ["--c07-recon-law", "explanatory", "--c08-self-dev"]),
        ("C08_OP_SHAM",  ["--c07-recon-law", "explanatory", "--c08-op-sham"]),
        ("C07_ADJ_REL",  ["--c07-recon-law", "explanatory", "--c07-adj-rel"]),
        ("C06_NO_RECON", ["--c07-recon-law", "off"]),
    ]
    seeds = [8801, 8802, 8803]
    results = []

    print(f"=== C08 Wave 2A: 3-Seed Clean Multi-Story + Genuine Silence (GPU {gpu_id}) ===", flush=True)
    for arm_name, extra_flags in arms:
        arm_runs = []
        for sd in seeds:
            ind_dir = os.path.join(out_root, f"{arm_name}_s{sd}")
            os.makedirs(ind_dir, exist_ok=True)
            cmd = [
                bin_path,
                "--backend", "cuda", "--device", "0",
                "--fixture", corpus_bin,
                "--c02-items", corpus_js,
                "--world-step-ms", "250",     # 165 items finish at 41.25s -> followed by 33.75s genuine zero-input silence!
                "--duration-sec", "75",
                "--obs-interval-sec", "5",
                "--c04-sig-mode", "meta_auto",
                "--c06-disp-law", "multiscale",
                "--c06-native-expr",
                "--seed", str(sd),
                "--individual-dir", ind_dir,
            ] + extra_flags
            fm, dt = run_cmd(cmd, env=env)
            if fm is None:
                continue
            post = parse_timeline_post_corpus(ind_dir, cutoff_ms=43000)
            row = {
                "arm": arm_name, "seed": sd, "wall_s": round(dt, 2),
                "obs": fm.get("observed_ingested", 0),
                "prosp": fm.get("prospective_clean", 0),
                "sel_err": round(fm.get("selected_policy_cos_error", 0.0), 4),
                "p2_err": round(fm.get("p2_cos_error", 0.0), 4),
                "ops": fm.get("c08_ops_extracted", 0),
                "rem": fm.get("c08_remote_awakenings", 0),
                "hyp": fm.get("c08_op_hyp_proposals", 0),
                "win": fm.get("c08_op_hyp_wins", 0),
                "qsk": fm.get("c08_op_quiet_skips", 0),
                "pred": fm.get("c08_op_pred_hits", 0),
                "births": fm.get("c07_births", 0),
                "wakes": fm.get("c07_wakes", 0),
                "swp": fm.get("c07_recon_sweeps", 0),
                "set": fm.get("c07_settled", 0),
                "dis": fm.get("c07_disengaged", 0),
                "flp": fm.get("c07_stance_flips", 0),
                "silC": fm.get("c06_endo_silence_cascades", 0),
                "expr": fm.get("c06_native_expr_events", 0),
                "leaks": fm.get("leaked_rejected", 0),
                "nans": fm.get("nonfinite_rejects", 0),
                "post_corpus": post,
            }
            arm_runs.append(row)
            print(f"  {arm_name:12s} s={sd} | sel={row['sel_err']:.4f} p2={row['p2_err']:.4f} | "
                  f"ops={row['ops']} rem={row['rem']} hyp={row['hyp']} win={row['win']} qsk={row['qsk']} | "
                  f"swp={row['swp']} set={row['set']} flp={row['flp']} silC={row['silC']} | "
                  f"post_sil={post.get('in_silence_late')} d_rem={post.get('d_rem',0)} d_qsk={post.get('d_qsk',0)}",
                  flush=True)
        if arm_runs:
            n = len(arm_runs)
            agg = {
                "arm": arm_name, "n": n,
                "mean_sel": round(sum(r["sel_err"] for r in arm_runs) / n, 4),
                "mean_p2":  round(sum(r["p2_err"] for r in arm_runs) / n, 4),
                "mean_ops": round(sum(r["ops"] for r in arm_runs) / n, 2),
                "mean_rem": round(sum(r["rem"] for r in arm_runs) / n, 2),
                "mean_hyp": round(sum(r["hyp"] for r in arm_runs) / n, 2),
                "mean_win": round(sum(r["win"] for r in arm_runs) / n, 2),
                "mean_qsk": round(sum(r["qsk"] for r in arm_runs) / n, 2),
                "mean_set": round(sum(r["set"] for r in arm_runs) / n, 2),
                "mean_flp": round(sum(r["flp"] for r in arm_runs) / n, 2),
                "mean_silC": round(sum(r["silC"] for r in arm_runs) / n, 2),
                "total_leaks": sum(r["leaks"] for r in arm_runs),
                "total_nans": sum(r["nans"] for r in arm_runs),
                "runs": arm_runs,
            }
            results.append(agg)

    out_path = "docs/campaign08_evidence/wave2a_multistory_3seed.json"
    with open(out_path, "w") as f:
        json.dump({"experiment": "c08_wave2a_multistory_3seed", "gpu": gpu_id, "arms": results}, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)


def run_forks(gpu_id, bin_path, out_root):
    os.makedirs(out_root, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    sw_bin = "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin"
    sw_js  = "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_items.json"
    rb_bin = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
    rb_js  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"

    print(f"=== C08 Wave 2B: Reference Individual + Counterfactual Forks (GPU {gpu_id}) ===", flush=True)
    # Stage 1: Raise protected Reference Individual on StoryWorld C06 (checkpoint right at end of reading!)
    ref_dir = os.path.join(out_root, "REF_L0_SWC06")
    ref_ckpt = os.path.join(ref_dir, "ckpt")
    os.makedirs(ref_dir, exist_ok=True)
    ref_cmd = [
        bin_path, "--backend", "cuda", "--device", "0",
        "--fixture", sw_bin, "--c02-items", sw_js,
        "--world-step-ms", "250", "--duration-sec", "36", "--obs-interval-sec", "5",
        "--ckpt-interval-sec", "15", "--ckpt-out", ref_ckpt,
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c06-native-expr", "--c07-recon-law", "explanatory", "--c08-calibrated-recon",
        "--seed", "8901", "--individual-dir", ref_dir,
    ]
    ref_fm, ref_dt = run_cmd(ref_cmd, env=env)
    if ref_fm is None:
        print("[ERR] REF_L0_SWC06 failed; aborting forks.", flush=True)
        return
    print(f"  REF_L0_SWC06 done ({ref_dt:.1f}s): obs={ref_fm.get('observed_ingested')} "
          f"ops={ref_fm.get('c08_ops_extracted')} rem={ref_fm.get('c08_remote_awakenings')} "
          f"qsk={ref_fm.get('c08_op_quiet_skips')} sel={ref_fm.get('selected_policy_cos_error',0):.4f} "
          f"p2={ref_fm.get('p2_cos_error',0):.4f}", flush=True)

    # Stage 2: 4 counterfactual forks from REF_L0_SWC06 exposed to UNSEEN Riverbend Almanac!
    forks = [
        ("F_C08_SELF_DEV",  ["--c07-recon-law", "explanatory", "--c08-self-dev"]),
        ("F_C08_OP_SHAM",   ["--c07-recon-law", "explanatory", "--c08-op-sham"]),
        ("F_C08_NO_SIL",    ["--c07-recon-law", "nosilence",   "--c08-self-dev", "--inhibit-endogenous-prop"]),
        ("F_C07_ADJ_REL",   ["--c07-recon-law", "explanatory", "--c07-adj-rel"]),
    ]
    fork_rows = []
    for fname, fflags in forks:
        fdir = os.path.join(out_root, fname)
        fckpt = os.path.join(fdir, "ckpt")
        os.makedirs(fdir, exist_ok=True)
        fcmd = [
            bin_path, "--backend", "cuda", "--device", "0",
            "--fork-from", ref_ckpt, "--ckpt-out", fckpt,
            "--fixture", rb_bin, "--c02-items", rb_js,
            "--world-step-ms", "300", "--duration-sec", "75", "--obs-interval-sec", "5",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c06-native-expr",
            "--seed", "8901", "--individual-dir", fdir,
        ] + fflags
        fm, dt = run_cmd(fcmd, env=env)
        if fm is None:
            continue
        row = {
            "fork": fname, "wall_s": round(dt, 2),
            "restored": fm.get("restore_transition_applied", False),
            "obs": fm.get("observed_ingested", 0),
            "prosp": fm.get("prospective_clean", 0),
            "sel_err": round(fm.get("selected_policy_cos_error", 0.0), 4),
            "p2_err": round(fm.get("p2_cos_error", 0.0), 4),
            "ops": fm.get("c08_ops_extracted", 0),
            "rem": fm.get("c08_remote_awakenings", 0),
            "hyp": fm.get("c08_op_hyp_proposals", 0),
            "win": fm.get("c08_op_hyp_wins", 0),
            "qsk": fm.get("c08_op_quiet_skips", 0),
            "pred": fm.get("c08_op_pred_hits", 0),
            "in_sil": fm.get("in_silence", False),
            "swp": fm.get("c07_recon_sweeps", 0),
            "set": fm.get("c07_settled", 0),
            "flp": fm.get("c07_stance_flips", 0),
            "silC": fm.get("c06_endo_silence_cascades", 0),
            "leaks": fm.get("leaked_rejected", 0),
            "nans": fm.get("nonfinite_rejects", 0),
        }
        fork_rows.append(row)
        print(f"  {fname:15s} | sel={row['sel_err']:.4f} p2={row['p2_err']:.4f} in_sil={row['in_sil']} | "
              f"ops={row['ops']} rem={row['rem']} hyp={row['hyp']} win={row['win']} pred={row['pred']} qsk={row['qsk']} | "
              f"set={row['set']} flp={row['flp']} silC={row['silC']}", flush=True)

    out_path = "docs/campaign08_evidence/wave3_counterfactual_forks.json"
    with open(out_path, "w") as f:
        json.dump({"experiment": "c08_wave2b_counterfactual_forks", "gpu": gpu_id,
                   "ref_summary": ref_fm, "forks": fork_rows}, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    gpu = int(sys.argv[2])
    bin_path = sys.argv[3]
    out_root = sys.argv[4]
    if mode == "multistory":
        run_multistory(gpu, bin_path, out_root)
    elif mode == "forks":
        run_forks(gpu, bin_path, out_root)
