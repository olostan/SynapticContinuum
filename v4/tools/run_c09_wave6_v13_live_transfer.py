#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 09 Wave 6: Live V4SF v13 (I76–I80) Causal Unseen-World Transfer
& Multi-Era Covariant Transport Suite.

Modes:
  1. unseen_c05_seeds <gpu_id> <bin> <out_root> <json_out> <seed1> [seed2 ...]
     For each seed:
       Stage 1: REF_PURE_READ (--c04-sig-inhibit-silence -> exact bops=0, slots=0)
       Stage 2: 90s genuine zero-input silence (SIB_V13 vs SIB_SHAM vs SIB_C08)
       Stage 3: Full-corpus 100% unseen storyworld_c05 under --pred-law P1
                (XFER_V13 vs pure-history XFER_SHAM2V13 vs XFER_NOSIL vs XFER_C08 vs XFER_COLD)
  2. multiera_transport <gpu_id> <bin> <out_root> <json_out> <seed>
     Single continuing living individual across:
       Era 1 (c08_clean_multistory + 90s silence -> Stage-1 bilin_ops + Stage-2 Meta-Phi)
       -> Era 2 (100% unseen storyworld_c05 + 90s silence -> triggers live I80 Covariant Parallel Transport!)
       -> Era 3 (return to c08_clean_multistory -> verifies retained/transported organization!)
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
        return None, dt
    return json.loads(lines[-1]), dt


def row_of(name, fm, dt, extra=None):
    r = {
        "name": name,
        "wall_s": round(dt, 2),
        "finite_ok": fm.get("finite_ok", False),
        "obs": fm.get("observed_ingested", 0),
        "sil_obs": fm.get("silence_obs_ingested", 0),
        "prosp": fm.get("prospective_clean", 0),
        "leaks": fm.get("leaked_rejected", 0),
        "sel_err": round(fm.get("selected_policy_cos_error") or 0.0, 5),
        "p1_err": round(fm.get("p1_cos_error") or 0.0, 5),
        "p0_err": round(fm.get("p0_cos_error") or 0.0, 5),
        "bops": fm.get("c09_bilin_ops", 0),
        "phiD": fm.get("c09_phi_dim", 0),
        "mphi": fm.get("c09_meta_phi_ops", 0),
        "xport": fm.get("c09_covariant_transports", 0),
        "tloss": round(fm.get("c09_mean_transport_loss") or 0.0, 4),
        "mpHits": fm.get("c09_meta_phi_pred_hits", 0),
        "comm": fm.get("c09_comm_links", 0),
        "phiRec": fm.get("c09_phi_recruits", 0),
        "bilHits": fm.get("c09_bilin_pred_hits", 0),
        "durHits": fm.get("c09_durable_read_hits", 0),
        "slots": fm.get("c08_durable_slots", 0),
        "chn": fm.get("c08_chained_discoveries", 0),
        "xwk": fm.get("c08_cross_region_wakes", 0),
        "lawTV": round(fm.get("c08_region_law_tv") or 0.0, 4),
        "win": fm.get("c08_op_hyp_wins", 0),
        "hyp": fm.get("c08_op_hyp_proposals", 0),
    }
    if extra:
        r.update(extra)
    return r


def clean(d):
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)


def run_unseen_c05_seeds(gpu_id, bin_path, out_root, json_out, seeds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    os.makedirs(out_root, exist_ok=True)
    all_seed_res = []
    print(f"=== C09 Wave 6A: V4SF v13 Pure-Read -> 90s Silence -> P1 Unseen C05 (GPU {gpu_id}, seeds={seeds}) ===", flush=True)

    for seed in seeds:
        sroot = os.path.join(out_root, f"s{seed}")
        clean(sroot)
        anc_dir = os.path.join(sroot, "REF_PURE_READ")
        anc_ckpt = os.path.join(anc_dir, "checkpoints")
        clean(anc_dir)
        fm_anc, dt_anc = run_v4([
            bin_path, "--backend", "cuda", "--device", "0",
            "--pred-law", "P1",
            "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS,
            "--world-step-ms", "250", "--duration-sec", "43",
            "--ckpt-interval-sec", "15", "--ckpt-out", anc_ckpt,
            "--obs-interval-sec", "15",
            "--c04-sig-mode", "meta_auto", "--c04-sig-inhibit-silence",
            "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
            "--c09-func-geom", "--seed", str(seed), "--individual-dir", anc_dir,
        ], env=env)
        if fm_anc is None:
            continue
        r_anc = row_of("REF_PURE_READ", fm_anc, dt_anc, {"seed": seed})
        print(f"  [s={seed} Stage 1 REF_PURE_READ] obs={r_anc['obs']} bops={r_anc['bops']} mphi={r_anc['mphi']} slots={r_anc['slots']} sel={r_anc['sel_err']:.4f}", flush=True)

        sibs = {}
        for sname, sflags in [
            ("SIB_V13",  ["--c09-func-geom"]),
            ("SIB_SHAM", ["--c09-op-sham"]),
            ("SIB_C08",  ["--c08-self-dev"]),
        ]:
            sdir = os.path.join(sroot, sname)
            clean(sdir)
            fm_s, dt_s = run_v4([
                bin_path, "--backend", "cuda", "--device", "0",
                "--pred-law", "P1",
                "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS,
                "--world-step-ms", "250", "--duration-sec", "90",
                "--ckpt-interval-sec", "30", "--ckpt-out", os.path.join(sdir, "checkpoints"),
                "--obs-interval-sec", "30",
                "--c04-sig-mode", "meta_auto",
                "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
                "--seed", str(seed), "--fork-from", anc_ckpt, "--individual-dir", sdir,
            ] + sflags, env=env)
            if fm_s is None:
                continue
            r = row_of(sname, fm_s, dt_s, {"seed": seed})
            sibs[sname] = r
            print(f"  [s={seed} Stage 2 {sname}] sil_obs={r['sil_obs']} bops={r['bops']} mphi={r['mphi']} slots={r['slots']} xwk={r['xwk']} lawTV={r['lawTV']:.3f}", flush=True)

        xfers = {}
        for xname, fckpt, xflags in [
            ("XFER_V13",      os.path.join(sroot, "SIB_V13", "checkpoints"),  ["--c09-func-geom"]),
            ("XFER_SHAM2V13", os.path.join(sroot, "SIB_SHAM", "checkpoints"), ["--c09-func-geom"]),
            ("XFER_NOSIL",    anc_ckpt,                                       ["--c09-func-geom"]),
            ("XFER_C08",      os.path.join(sroot, "SIB_C08", "checkpoints"),  ["--c08-self-dev"]),
            ("XFER_COLD",     None,                                           ["--c09-func-geom"]),
        ]:
            xdir = os.path.join(sroot, xname)
            clean(xdir)
            cmd = [
                bin_path, "--backend", "cuda", "--device", "0",
                "--pred-law", "P1",
                "--fixture", CORPUS_C05_BIN, "--c02-items", CORPUS_C05_JS,
                "--c02-split", "train_dev",
                "--world-step-ms", "250", "--duration-sec", "45",
                "--obs-interval-sec", "15",
                "--c04-sig-mode", "meta_auto",
                "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
                "--seed", str(seed), "--individual-dir", xdir,
            ] + xflags
            if fckpt is not None:
                cmd += ["--fork-from", fckpt, "--ckpt-out", os.path.join(xdir, "checkpoints"), "--world-reset-cursor"]
            fm_x, dt_x = run_v4(cmd, env=env)
            if fm_x is None:
                continue
            r = row_of(xname, fm_x, dt_x, {"seed": seed})
            xfers[xname] = r
            print(
                f"  [s={seed} Stage 3 {xname}] sel={r['sel_err']:.4f} p0={r['p0_err']:.4f} "
                f"(gain={r['sel_err']-r['p0_err']:+.4f}) bops={r['bops']} mphi={r['mphi']} "
                f"xport={r['xport']} mpHits={r['mpHits']} durHits={r['durHits']} xwk={r['xwk']} slots={r['slots']} leaks={r['leaks']}",
                flush=True,
            )
        all_seed_res.append({"seed": seed, "ancestor": r_anc, "silence_siblings": sibs, "unseen_c05_p1": xfers})

    # Aggregate summary
    summary = {}
    for arm in ["XFER_V13", "XFER_SHAM2V13", "XFER_NOSIL", "XFER_C08", "XFER_COLD"]:
        vals = [sr["unseen_c05_p1"][arm] for sr in all_seed_res if arm in sr["unseen_c05_p1"]]
        if not vals:
            continue
        summary[arm] = {
            "n": len(vals),
            "mean_sel_err": round(statistics.mean(v["sel_err"] for v in vals), 5),
            "mean_p0_err": round(statistics.mean(v["p0_err"] for v in vals), 5),
            "mean_gain_vs_p0": round(statistics.mean(v["sel_err"] - v["p0_err"] for v in vals), 5),
            "mean_mphi": round(statistics.mean(v["mphi"] for v in vals), 2),
            "mean_xport": round(statistics.mean(v["xport"] for v in vals), 2),
            "mean_mpHits": round(statistics.mean(v["mpHits"] for v in vals), 1),
            "mean_durHits": round(statistics.mean(v["durHits"] for v in vals), 1),
            "mean_xwk": round(statistics.mean(v["xwk"] for v in vals), 2),
            "mean_slots": round(statistics.mean(v["slots"] for v in vals), 2),
            "total_leaks": sum(v["leaks"] for v in vals),
        }
    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, "w") as f:
        json.dump({"gpu_id": gpu_id, "seeds": seeds, "summary": summary, "per_seed": all_seed_res}, f, indent=2)
    print(f"Saved {json_out}", flush=True)


def run_multiera_transport(gpu_id, bin_path, out_root, json_out, seed):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    clean(out_root)
    print(f"=== C09 Wave 6B: Live Multi-Era Covariant Transport (Era1 c08 -> Era2 c05 -> Era3 c08, GPU {gpu_id}, seed={seed}) ===", flush=True)

    eras = []
    # Era 1: c08_clean_multistory + 90s silence
    e1_dir = os.path.join(out_root, "ERA1_C08")
    e1_ckpt = os.path.join(e1_dir, "checkpoints")
    clean(e1_dir)
    fm1, dt1 = run_v4([
        bin_path, "--backend", "cuda", "--device", "0", "--pred-law", "P1",
        "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS,
        "--world-step-ms", "250", "--duration-sec", "130",
        "--ckpt-interval-sec", "15", "--ckpt-out", e1_ckpt,
        "--obs-interval-sec", "20",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale_full",
        "--c07-recon-law", "explanatory", "--c09-func-geom",
        "--seed", str(seed), "--individual-dir", e1_dir,
    ], env=env)
    if fm1 is None:
        return
    r1 = row_of("ERA1_C08", fm1, dt1, {"seed": seed})
    eras.append(r1)
    print(f"  [ERA 1 c08] sel={r1['sel_err']:.4f} bops={r1['bops']} mphi={r1['mphi']} xport={r1['xport']} tloss={r1['tloss']:.4f} mpHits={r1['mpHits']} slots={r1['slots']} xwk={r1['xwk']}", flush=True)

    # Era 2: 100% unseen storyworld_c05 + 60s silence (triggers live I80 Covariant Parallel Transport!)
    e2_dir = os.path.join(out_root, "ERA2_C05")
    e2_ckpt = os.path.join(e2_dir, "checkpoints")
    clean(e2_dir)
    fm2, dt2 = run_v4([
        bin_path, "--backend", "cuda", "--device", "0", "--pred-law", "P1",
        "--fixture", CORPUS_C05_BIN, "--c02-items", CORPUS_C05_JS, "--c02-split", "train_dev",
        "--world-step-ms", "250", "--duration-sec", "90",
        "--ckpt-interval-sec", "15", "--ckpt-out", e2_ckpt,
        "--obs-interval-sec", "20",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale_full",
        "--c07-recon-law", "explanatory", "--c09-func-geom",
        "--seed", str(seed), "--fork-from", e1_ckpt, "--world-reset-cursor", "--individual-dir", e2_dir,
    ], env=env)
    if fm2 is None:
        return
    r2 = row_of("ERA2_C05", fm2, dt2, {"seed": seed})
    eras.append(r2)
    print(f"  [ERA 2 c05] sel={r2['sel_err']:.4f} p0={r2['p0_err']:.4f} bops={r2['bops']} mphi={r2['mphi']} xport={r2['xport']} tloss={r2['tloss']:.4f} mpHits={r2['mpHits']} slots={r2['slots']} xwk={r2['xwk']}", flush=True)

    # Era 3: Return to c08_clean_multistory (tests continuity across Era 2 reorganization!)
    e3_dir = os.path.join(out_root, "ERA3_C08_RETURN")
    clean(e3_dir)
    fm3, dt3 = run_v4([
        bin_path, "--backend", "cuda", "--device", "0", "--pred-law", "P1",
        "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS, "--c02-split", "all",
        "--world-step-ms", "250", "--duration-sec", "60",
        "--ckpt-interval-sec", "30", "--ckpt-out", os.path.join(e3_dir, "checkpoints"),
        "--obs-interval-sec", "20",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale_full",
        "--c07-recon-law", "explanatory", "--c09-func-geom",
        "--seed", str(seed), "--fork-from", e2_ckpt, "--world-reset-cursor", "--individual-dir", e3_dir,
    ], env=env)
    if fm3 is None:
        return
    r3 = row_of("ERA3_C08_RETURN", fm3, dt3, {"seed": seed})
    eras.append(r3)
    print(f"  [ERA 3 c08] sel={r3['sel_err']:.4f} p0={r3['p0_err']:.4f} bops={r3['bops']} mphi={r3['mphi']} xport={r3['xport']} tloss={r3['tloss']:.4f} mpHits={r3['mpHits']} slots={r3['slots']} xwk={r3['xwk']}", flush=True)

    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, "w") as f:
        json.dump({"gpu_id": gpu_id, "seed": seed, "eras": eras}, f, indent=2)
    print(f"Saved {json_out}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    gpu_id = int(sys.argv[2])
    bin_path = sys.argv[3]
    out_root = sys.argv[4]
    json_out = sys.argv[5]
    if mode == "unseen_c05_seeds":
        seeds = [int(s) for s in sys.argv[6:]]
        run_unseen_c05_seeds(gpu_id, bin_path, out_root, json_out, seeds)
    elif mode == "multiera_transport":
        seed = int(sys.argv[6])
        run_multiera_transport(gpu_id, bin_path, out_root, json_out, seed)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(2)
