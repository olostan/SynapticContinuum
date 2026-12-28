#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 09 Wave 4A: Clean Causal Isolation under --pred-law P1
Addresses two forensic catches from Wave 3B:
  1. REF_PURE_READ runs with --c04-sig-inhibit-silence so bops=0, slots=0 at pre-silence checkpoint.
  2. Stage 3 evaluates --pred-law P1 (where SignificanceField directly drives foreground p1_candidates
     and selected_policy_cos_error, unlike P2b which uses an isolated LearnerRidge SampleStore).
  3. Includes surgical BILIN_OPS_ONLY transplant (XFER_BILIN_TX_P1) from SIB_C09 into REF_PURE_READ!
"""
import json
import os
import shutil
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


def row_of(name, fm, dt):
    return {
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
        "silC": fm.get("c06_endo_silence_cascades", 0),
    }


def main():
    gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    bin_path = sys.argv[2] if len(sys.argv) > 2 else "/mnt/work/v4_scratch/builds/continuum_v4_run_sm120"
    out_root = sys.argv[3] if len(sys.argv) > 3 else "/mnt/work/v4_scratch/campaign09/wave4a_causal_p1"
    json_out = sys.argv[4] if len(sys.argv) > 4 else "docs/campaign09_evidence/wave4a_causal_p1_transfer.json"
    seed = 9902

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    def clean(d):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    os.makedirs(out_root, exist_ok=True)
    print(f"=== C09 Wave 4A: Pure-Read Ancestor -> 120s Silence -> P1 Unseen C05 + Surgical Transplant (GPU {gpu_id}) ===", flush=True)

    # Stage 1: Pure reading with silence inhibited (bops=0, slots=0 at checkpoint!)
    anc_dir = os.path.join(out_root, "REF_PURE_READ")
    clean(anc_dir)
    anc_ckpt = os.path.join(anc_dir, "checkpoints")
    fm_anc, dt_anc = run_v4([
        bin_path, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1",
        "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS,
        "--world-step-ms", "250", "--duration-sec", "43",
        "--ckpt-interval-sec", "15", "--ckpt-out", anc_ckpt,
        "--obs-interval-sec", "10",
        "--c04-sig-mode", "meta_auto", "--c04-sig-inhibit-silence",
        "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
        "--c09-func-geom", "--seed", str(seed), "--individual-dir", anc_dir,
    ], env=env)
    if fm_anc is None:
        return
    r_anc = row_of("REF_PURE_READ", fm_anc, dt_anc)
    print(f"  [Stage 1 REF_PURE_READ] obs={r_anc['obs']} bops={r_anc['bops']} slots={r_anc['slots']} sel={r_anc['sel_err']:.4f}", flush=True)

    # Stage 2: 120s pure zero-input silence (3 matched-prefix siblings)
    sibs = {}
    for sname, sflags in [
        ("SIB_C09",  ["--c09-func-geom"]),
        ("SIB_SHAM", ["--c09-op-sham"]),
        ("SIB_C08",  ["--c08-self-dev"]),
    ]:
        sdir = os.path.join(out_root, sname)
        clean(sdir)
        fm_s, dt_s = run_v4([
            bin_path, "--backend", "cuda", "--device", "0",
            "--pred-law", "P1",
            "--fixture", CORPUS_C08_BIN, "--c02-items", CORPUS_C08_JS,
            "--world-step-ms", "250", "--duration-sec", "120",
            "--ckpt-interval-sec", "40", "--ckpt-out", os.path.join(sdir, "checkpoints"),
            "--obs-interval-sec", "20",
            "--c04-sig-mode", "meta_auto",
            "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
            "--seed", str(seed), "--fork-from", anc_ckpt, "--individual-dir", sdir,
        ] + sflags, env=env)
        if fm_s is None:
            continue
        r = row_of(sname, fm_s, dt_s)
        sibs[sname] = r
        print(f"  [Stage 2 {sname}] sil_obs={r['sil_obs']} bops={r['bops']} phiD={r['phiD']} comm={r['comm']} slots={r['slots']} chn={r['chn']} xwk={r['xwk']} lawTV={r['lawTV']:.3f} win={r['win']}/{r['hyp']}", flush=True)

    # Stage 3: Full-corpus 100% unseen storyworld_c05 under --pred-law P1!
    sib_c09_ckpt = os.path.join(out_root, "SIB_C09", "checkpoints")
    sib_sham_ckpt = os.path.join(out_root, "SIB_SHAM", "checkpoints")
    sib_c08_ckpt = os.path.join(out_root, "SIB_C08", "checkpoints")

    xfer_specs = [
        ("XFER_C09_P1",       sib_c09_ckpt,  ["--c09-func-geom"]),
        ("XFER_SHAM2C09_P1",  sib_sham_ckpt, ["--c09-func-geom"]),
        ("XFER_NOSIL_P1",     anc_ckpt,      ["--c09-func-geom"]),
        ("XFER_BILIN_TX_P1",  anc_ckpt,      ["--c09-func-geom", "--transplant-sig-from", sib_c09_ckpt, "--transplant-sig-part", "bilin_ops"]),
        ("XFER_C08_P1",       sib_c08_ckpt,  ["--c08-self-dev"]),
        ("XFER_COLD_P1",      None,          ["--c09-func-geom"]),
    ]
    xfers = []
    for xname, fckpt, xflags in xfer_specs:
        xdir = os.path.join(out_root, xname)
        clean(xdir)
        cmd = [
            bin_path, "--backend", "cuda", "--device", "0",
            "--pred-law", "P1",
            "--fixture", CORPUS_C05_BIN, "--c02-items", CORPUS_C05_JS,
            "--c02-split", "train_dev",
            "--world-step-ms", "250", "--duration-sec", "50",
            "--obs-interval-sec", "10",
            "--c04-sig-mode", "meta_auto",
            "--c06-disp-law", "multiscale_full", "--c07-recon-law", "explanatory",
            "--seed", str(seed), "--individual-dir", xdir,
        ] + xflags
        if fckpt is not None:
            cmd += ["--fork-from", fckpt, "--ckpt-out", os.path.join(xdir, "checkpoints"), "--world-reset-cursor"]
        fm_x, dt_x = run_v4(cmd, env=env)
        if fm_x is None:
            continue
        r = row_of(xname, fm_x, dt_x)
        xfers.append(r)
        print(
            f"  [Stage 3 {xname}] obs={r['obs']} prosp={r['prosp']} sel={r['sel_err']:.4f} p1={r['p1_err']:.4f} p0={r['p0_err']:.4f} "
            f"bilHits={r['bilHits']} durHits={r['durHits']} phiRec={r['phiRec']} comm={r['comm']} xwk={r['xwk']} slots={r['slots']} leaks={r['leaks']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(json_out), exist_ok=True)
    with open(json_out, "w") as f:
        json.dump({"gpu_id": gpu_id, "seed": seed, "ancestor": r_anc, "silence_siblings": sibs, "unseen_c05_p1": xfers}, f, indent=2)
    print(f"Saved {json_out}", flush=True)


if __name__ == "__main__":
    main()
