#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 09 Wave 3 Live Vivarium Experimental Harness.
Modes:
  1. multistory_3seed:
     3-seed matched causal comparison (C09_FUNC_GEOM vs C09_OP_SHAM vs C08_V11_BASE)
     on clean 165-item multi-story corpus (41.25s reading + 48.75s genuine zero-input silence).
  2. counterfactual_twins:
     Shared ancestor (REF_ANCESTOR, pre-silence) -> 3 matched-prefix siblings through
     180s (3 min) genuine zero-input silence -> full-corpus 100% unseen storyworld_c05
     counterfactual transfer (--world-reset-cursor) including pure-history SHAM2C09,
     NO_SILENCE, C08_V11, and COLD_FRESH controls!
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time


CORPUS_C08_BIN = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
CORPUS_C08_JS  = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
CORPUS_C05_BIN = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
CORPUS_C05_JS  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"


def run_v4(cmd, env=None):
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"[ERR] rc={r.returncode} dt={dt:.1f}s cmd={' '.join(cmd)}", flush=True)
        print(r.stderr[-1200:], flush=True)
        return None, dt
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        print(f"[ERR] no JSON output for {' '.join(cmd)}", flush=True)
        return None, dt
    return json.loads(lines[-1]), dt


def extract_row(name, fm, dt, extra=None):
    row = {
        "name": name,
        "wall_s": round(dt, 2),
        "finite_ok": fm.get("finite_ok", False),
        "in_silence": fm.get("in_silence", False),
        "obs": fm.get("observed_ingested", 0),
        "sil_obs": fm.get("silence_obs_ingested", 0),
        "prosp": fm.get("prospective_clean", 0),
        "leaks": fm.get("leaked_rejected", 0),
        "sel_err": round(fm.get("selected_policy_cos_error") or 0.0, 5),
        "p2_err": round(fm.get("p2_cos_error") or 0.0, 5),
        "asm": fm.get("c06_active_assemblies", 0),
        "silC": fm.get("c06_endo_silence_cascades", 0),
        "flp": fm.get("c07_stance_flips", 0),
        "set": fm.get("c07_settled", 0),
        "ops": fm.get("c08_ops_extracted", 0),
        "rem": fm.get("c08_remote_awakenings", 0),
        "hyp": fm.get("c08_op_hyp_proposals", 0),
        "win": fm.get("c08_op_hyp_wins", 0),
        "nov": fm.get("c08_novel_discoveries", 0),
        "reh": fm.get("c08_rehearsals", 0),
        "slots": fm.get("c08_durable_slots", 0),
        "chn": fm.get("c08_chained_discoveries", 0),
        "xwk": fm.get("c08_cross_region_wakes", 0),
        "lawTV": round(fm.get("c08_region_law_tv") or 0.0, 4),
        "bops": fm.get("c09_bilin_ops", 0),
        "phiD": fm.get("c09_phi_dim", 0),
        "comm": fm.get("c09_comm_links", 0),
        "phiRec": fm.get("c09_phi_recruits", 0),
        "bilHits": fm.get("c09_bilin_pred_hits", 0),
        "durHits": fm.get("c09_durable_read_hits", 0),
        "mrg": fm.get("c09_region_merges", 0),
        "maxJ": round(fm.get("c09_max_comm_j") or 0.0, 4),
    }
    if extra:
        row.update(extra)
    return row


def run_multistory_3seed(gpu_id, bin_path, out_root, json_out):
    os.makedirs(out_root, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    arms = [
        ("C09_FUNC_GEOM", ["--c09-func-geom"]),
        ("C09_OP_SHAM",   ["--c09-op-sham"]),
        ("C08_V11_BASE",  ["--c08-self-dev"]),
    ]
    seeds = [9911, 9912, 9913]
    rows = []
    print(f"=== C09 Wave 3A: 3-Seed Live Multi-Story + Silence (GPU {gpu_id}) ===", flush=True)
    for arm_name, flags in arms:
        for sd in seeds:
            ind_dir = os.path.join(out_root, f"{arm_name}_s{sd}")
            if os.path.exists(ind_dir):
                shutil.rmtree(ind_dir)
            os.makedirs(ind_dir, exist_ok=True)
            cmd = [
                bin_path,
                "--backend", "cuda", "--device", "0",
                "--pred-law", "P2b",
                "--fixture", CORPUS_C08_BIN,
                "--c02-items", CORPUS_C08_JS,
                "--world-step-ms", "250",
                "--duration-sec", "90",
                "--obs-interval-sec", "10",
                "--c04-sig-mode", "meta_auto",
                "--c06-disp-law", "multiscale_full",
                "--c07-recon-law", "explanatory",
                "--seed", str(sd),
                "--individual-dir", ind_dir,
            ] + flags
            fm, dt = run_v4(cmd, env=env)
            if fm is None:
                continue
            r = extract_row(arm_name, fm, dt, {"seed": sd})
            rows.append(r)
            print(
                f"  [{arm_name} s={sd}] sel={r['sel_err']:.4f} p2={r['p2_err']:.4f} "
                f"bops={r['bops']} phiD={r['phiD']} comm={r['comm']} bilHits={r['bilHits']} "
                f"durHits={r['durHits']} xwk={r['xwk']} slots={r['slots']} win={r['win']}/{r['hyp']} "
                f"lawTV={r['lawTV']:.3f} silC={r['silC']} leaks={r['leaks']}",
                flush=True,
            )

    summary = {}
    for arm_name, _ in arms:
        ar = [r for r in rows if r["name"] == arm_name]
        if not ar:
            continue
        summary[arm_name] = {
            "n": len(ar),
            "mean_sel_err": round(statistics.mean(r["sel_err"] for r in ar), 5),
            "mean_p2_err": round(statistics.mean(r["p2_err"] for r in ar), 5),
            "mean_bops": round(statistics.mean(r["bops"] for r in ar), 2),
            "mean_phiD": round(statistics.mean(r["phiD"] for r in ar), 2),
            "mean_comm": round(statistics.mean(r["comm"] for r in ar), 2),
            "mean_bilHits": round(statistics.mean(r["bilHits"] for r in ar), 1),
            "mean_durHits": round(statistics.mean(r["durHits"] for r in ar), 1),
            "mean_xwk": round(statistics.mean(r["xwk"] for r in ar), 2),
            "mean_slots": round(statistics.mean(r["slots"] for r in ar), 2),
            "mean_chn": round(statistics.mean(r["chn"] for r in ar), 2),
            "mean_win": round(statistics.mean(r["win"] for r in ar), 2),
            "mean_hyp": round(statistics.mean(r["hyp"] for r in ar), 2),
            "mean_lawTV": round(statistics.mean(r["lawTV"] for r in ar), 4),
            "mean_silC": round(statistics.mean(r["silC"] for r in ar), 1),
            "total_leaks": sum(r["leaks"] for r in ar),
        }
    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, "w") as f:
        json.dump({"gpu_id": gpu_id, "seeds": seeds, "summary": summary, "runs": rows}, f, indent=2)
    print(f"Saved {json_out}", flush=True)


def run_counterfactual_twins(gpu_id, bin_path, out_root, json_out):
    os.makedirs(out_root, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    seed = 9901

    def clean_dir(d):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    print(f"=== C09 Wave 3B: Matched-Prefix Vivarium Twins -> 3m Silence -> Unseen C05 (GPU {gpu_id}) ===", flush=True)

    # Stage 1: Shared Ancestor (reads all 165 items, checkpoints BEFORE silence!)
    anc_dir = os.path.join(out_root, "REF_ANCESTOR")
    clean_dir(anc_dir)
    anc_ckpt = os.path.join(anc_dir, "checkpoints")
    cmd_anc = [
        bin_path,
        "--backend", "cuda", "--device", "0",
        "--pred-law", "P2b",
        "--fixture", CORPUS_C08_BIN,
        "--c02-items", CORPUS_C08_JS,
        "--world-step-ms", "250",
        "--duration-sec", "41",
        "--ckpt-interval-sec", "15",
        "--ckpt-out", anc_ckpt,
        "--obs-interval-sec", "10",
        "--c04-sig-mode", "meta_auto",
        "--c06-disp-law", "multiscale_full",
        "--c07-recon-law", "explanatory",
        "--c09-func-geom",
        "--seed", str(seed),
        "--individual-dir", anc_dir,
    ]
    fm_anc, dt_anc = run_v4(cmd_anc, env=env)
    if fm_anc is None:
        return
    anc_row = extract_row("REF_ANCESTOR", fm_anc, dt_anc)
    print(f"  [Stage 1 REF_ANCESTOR] obs={anc_row['obs']} asm={anc_row['asm']} sel={anc_row['sel_err']:.4f} bops={anc_row['bops']} slots={anc_row['slots']}", flush=True)

    # Stage 2: 3 Matched-Prefix Siblings through 180s (3 min) genuine zero-input silence!
    sib_specs = [
        ("SIB_C09_FUNC_GEOM", ["--c09-func-geom"]),
        ("SIB_C09_OP_SHAM",   ["--c09-op-sham"]),
        ("SIB_C08_V11_BASE",  ["--c08-self-dev"]),
    ]
    sib_rows = {}
    for sname, sflags in sib_specs:
        sdir = os.path.join(out_root, sname)
        clean_dir(sdir)
        cmd_s = [
            bin_path,
            "--backend", "cuda", "--device", "0",
            "--pred-law", "P2b",
            "--fixture", CORPUS_C08_BIN,
            "--c02-items", CORPUS_C08_JS,
            "--world-step-ms", "250",
            "--duration-sec", "180",
            "--ckpt-interval-sec", "60",
            "--ckpt-out", os.path.join(sdir, "checkpoints"),
            "--obs-interval-sec", "20",
            "--c04-sig-mode", "meta_auto",
            "--c06-disp-law", "multiscale_full",
            "--c07-recon-law", "explanatory",
            "--seed", str(seed),
            "--fork-from", anc_ckpt,
            "--individual-dir", sdir,
        ] + sflags
        fm_s, dt_s = run_v4(cmd_s, env=env)
        if fm_s is None:
            continue
        r = extract_row(sname, fm_s, dt_s)
        sib_rows[sname] = r
        print(
            f"  [Stage 2 {sname}] sil_obs={r['sil_obs']} bops={r['bops']} phiD={r['phiD']} comm={r['comm']} "
            f"slots={r['slots']} chn={r['chn']} xwk={r['xwk']} lawTV={r['lawTV']:.3f} mrg={r['mrg']} "
            f"win={r['win']}/{r['hyp']} silC={r['silC']}",
            flush=True,
        )

    # Stage 3: Full-Corpus 100% Unseen storyworld_c05 Transfer (--world-reset-cursor!)
    xfer_specs = [
        ("XFER_C09_AFTER_SIL", os.path.join(out_root, "SIB_C09_FUNC_GEOM", "checkpoints"), ["--c09-func-geom"]),
        ("XFER_SHAM2C09",      os.path.join(out_root, "SIB_C09_OP_SHAM",   "checkpoints"), ["--c09-func-geom"]),
        ("XFER_NOSIL_C09",     anc_ckpt,                                                   ["--c09-func-geom"]),
        ("XFER_C08_V11",       os.path.join(out_root, "SIB_C08_V11_BASE",  "checkpoints"), ["--c08-self-dev"]),
        ("XFER_COLD_FRESH",    None,                                                       ["--c09-func-geom"]),
    ]
    xfer_rows = []
    for xname, fork_ckpt, xflags in xfer_specs:
        xdir = os.path.join(out_root, xname)
        clean_dir(xdir)
        cmd_x = [
            bin_path,
            "--backend", "cuda", "--device", "0",
            "--pred-law", "P2b",
            "--fixture", CORPUS_C05_BIN,
            "--c02-items", CORPUS_C05_JS,
            "--c02-split", "train_dev",
            "--world-step-ms", "250",
            "--duration-sec", "60",
            "--obs-interval-sec", "10",
            "--c04-sig-mode", "meta_auto",
            "--c06-disp-law", "multiscale_full",
            "--c07-recon-law", "explanatory",
            "--seed", str(seed),
            "--individual-dir", xdir,
        ] + xflags
        if fork_ckpt is not None:
            cmd_x += ["--fork-from", fork_ckpt, "--ckpt-out", os.path.join(xdir, "checkpoints"), "--world-reset-cursor"]
        fm_x, dt_x = run_v4(cmd_x, env=env)
        if fm_x is None:
            continue
        # Compute delta from parent if forked
        r = extract_row(xname, fm_x, dt_x)
        xfer_rows.append(r)
        print(
            f"  [Stage 3 {xname}] obs={r['obs']} prosp={r['prosp']} sel={r['sel_err']:.4f} p2={r['p2_err']:.4f} "
            f"bilHits={r['bilHits']} durHits={r['durHits']} phiRec={r['phiRec']} bops={r['bops']} "
            f"comm={r['comm']} xwk={r['xwk']} slots={r['slots']} silC={r['silC']} leaks={r['leaks']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, "w") as f:
        json.dump(
            {
                "gpu_id": gpu_id,
                "seed": seed,
                "ancestor": anc_row,
                "silence_siblings": sib_rows,
                "unseen_c05_transfer": xfer_rows,
            },
            f,
            indent=2,
        )
    print(f"Saved {json_out}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    gpu_id = int(sys.argv[2])
    bin_path = sys.argv[3]
    out_root = sys.argv[4]
    json_out = sys.argv[5]
    if mode == "multistory_3seed":
        run_multistory_3seed(gpu_id, bin_path, out_root, json_out)
    elif mode == "counterfactual_twins":
        run_counterfactual_twins(gpu_id, bin_path, out_root, json_out)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(2)
