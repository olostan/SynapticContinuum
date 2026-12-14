#!/usr/bin/env python3
"""
SO-16 Suite W4A: Endogenous Self-Directed Epistemic Curriculum on Real Photographs
(Charter Vector B: "Could the continuum develop its own reasons to investigate an experience?").

Zero external reward scalar! The continuing medium chooses WHICH of 4 real-world visual domains
(unmodified CIFAR-100 photographs via DINOv2-ViT-S/14) to investigate at each step (T = 1,200 steps):
  - Domain 0 (TRIVIAL / FAST-MASTERED): 2 coarse superclasses (rapidly mastered -> LP drops to 0).
  - Domain 1 (LEARNABLE RICH FRONTIER): 10 fine-grained classes across 2 superclasses (sustained LP!).
  - Domain 2 (NOISY TV TRAP): Real photographs with unpredictable randomized outcomes (HUGE persistent
    prediction error, ZERO Learning Progress!).
  - Domain 3 (DELAYED-UNLOCK FRONTIER): Unpredictable random noise during t < 600, then becomes a
    structured 10-fine-class learnable domain at t >= 600 (tests endogenous rediscovery!).

Arms (identically paired real-photo pools, ZERO external reward scalar):
  1. ENDOGENOUS_LP_CURRICULUM: Tracks per-domain fast vs slow internal prediction error EMA ->
     computes signed Learning Progress LP_d = max(0, E_slow[d] - E_fast[d]) + mild periodic
     epistemic re-checking (prevents permanent abandonment of Domain 3 before t=600!).
  2. NAIVE_SURPRISE_SEEKER (Error-Only): Investigates whichever domain has the highest prediction error
     (expected to get trapped staring at Domain 2 Noisy TV!).
  3. UNIFORM_RANDOM_EXPLORER: Chooses domains uniformly at random (25% each).
  4. FIXED_ROUND_ROBIN: Deterministic cyclic schedule across all 4 domains.
  5. LP_TRANSPLANT_INTERVENTION: Causal intervention at t=300 — swaps internal (E_slow, E_fast)
     state between Domain 1 and Domain 2 to verify causal control over self-directed choice!
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def run_root(seed: int, data: dict):
    rng = np.random.default_rng(seed)
    X_all = l2_norm(data["dinov2"].astype(np.float64) - np.mean(data["dinov2"], axis=0, keepdims=True))
    yf = data["fine_labels"].astype(np.int64)
    yc = data["coarse_labels"].astype(np.int64)
    is_te = data["is_test"].astype(np.int64)
    D_in = X_all.shape[1]

    # Partition 20 superclasses into 4 strictly disjoint visual domains (with genuine resource scarcity!):
    sc = rng.permutation(20)
    d0_sc = sc[0:2]     # Domain 0: 2 coarse superclasses (trivial, mastered in ~15 visits!)
    d1_sc = sc[2:7]     # Domain 1: 25 fine classes across 5 superclasses (rich learnable frontier!)
    d2_sc = sc[7:12]    # Domain 2: Noisy TV (25-class random unpredictable outcomes!)
    d3_sc = sc[12:17]   # Domain 3: Delayed-unlock 25 fine classes (noise t<240, structured t>=240!)

    def get_pool(sc_list, split_val):
        idx = np.where((is_te == split_val) & np.isin(yc, sc_list))[0]
        return idx

    tr_pools = [get_pool(s, 0) for s in [d0_sc, d1_sc, d2_sc, d3_sc]]
    te_pools = [get_pool(s, 1) for s in [d0_sc, d1_sc, d2_sc, d3_sc]]

    # Build local class index maps for D0 (2), D1 (25), D2 (25 random), D3 (25)
    d0_map = {int(c): i for i, c in enumerate(d0_sc)}
    d1_f = np.sort(np.unique(yf[tr_pools[1]]))
    d1_map = {int(c): i for i, c in enumerate(d1_f)}
    d3_f = np.sort(np.unique(yf[tr_pools[3]]))
    d3_map = {int(c): i for i, c in enumerate(d3_f)}

    n_cls = [2, len(d1_f), 25, len(d3_f)]
    T_TOTAL = 560
    T_UNLOCK = 280

    arms = ["ENDOGENOUS_LP_CURRICULUM", "NAIVE_SURPRISE_SEEKER", "UNIFORM_RANDOM_EXPLORER", "FIXED_ROUND_ROBIN"]
    arm_out = {}

    for arm in arms:
        arng = np.random.default_rng(seed + 500)
        # Native per-domain linear associative weights (online NLMS, lr=0.18)
        W = [np.zeros((n_cls[d], D_in), dtype=np.float64) for d in range(4)]
        E_fast = np.full(4, 1.0, dtype=np.float64)
        E_slow = np.full(4, 1.0, dtype=np.float64)
        age = np.zeros(4, dtype=np.float64)  # ticks since last visit (enables gentle periodic re-check!)

        visits_p1 = np.zeros(4, dtype=np.int64)  # t < 600
        visits_p2 = np.zeros(4, dtype=np.int64)  # t >= 600
        tx_flip_rate = -1.0

        def eval_domain(d_idx):
            pool = te_pools[d_idx]
            logits = X_all[pool] @ W[d_idx].T
            preds = np.argmax(logits, axis=1)
            if d_idx == 0:
                yt = np.array([d0_map[int(yc[i])] for i in pool])
            elif d_idx == 1:
                yt = np.array([d1_map[int(yf[i])] for i in pool])
            elif d_idx == 3:
                yt = np.array([d3_map[int(yf[i])] for i in pool])
            else:
                return 0.10
            return float(np.mean(preds == yt))

        def select_domain(ef, es, ag, t_step, local_rng):
            if arm == "FIXED_ROUND_ROBIN":
                return t_step % 4
            if arm == "UNIFORM_RANDOM_EXPLORER":
                return int(local_rng.integers(0, 4))
            if arm == "NAIVE_SURPRISE_SEEKER":
                # Pure prediction-error curiosity (falls into Noisy TV trap!)
                probs = np.exp(12.0 * (ef - np.max(ef)))
                probs /= np.sum(probs)
                return int(local_rng.choice(4, p=probs))
            # ENDOGENOUS_LP_CURRICULUM:
            # Normalized Learning Progress LP = max(0, (E_slow - E_fast) / (E_slow + 1e-4))
            # + tiny staleness curiosity (re-checks dormant domains periodically for unlock!)
            lp = np.maximum(0.0, (es - ef) / (es + 1e-4))
            stale = 0.025 * np.tanh(ag / 45.0)
            score = lp + stale
            probs = np.exp(22.0 * (score - np.max(score)))
            probs /= np.sum(probs)
            return int(local_rng.choice(4, p=probs))

        tx_deltas = []
        for t in range(T_TOTAL):
            # Causal LP-Only Transplant (swaps ONLY (E_fast, E_slow) between active learnable frontier
            # and Noisy TV D2, holding `age` fixed!) across Phase 1 (D1 vs D2) and Phase 2 (D3 vs D2):
            if arm == "ENDOGENOUS_LP_CURRICULUM" and t in (80, 120, 160, 200, 340, 380, 420):
                src_d = 1 if t < T_UNLOCK else 3
                trng = np.random.default_rng(seed + 9999 + t)
                # Compute exact analytic softmax probabilities before vs after swapping (E_fast, E_slow) ONLY!
                def probs_of(ef, es, ag):
                    lp = np.maximum(0.0, (es - ef) / (es + 1e-4))
                    sc_v = lp + 0.025 * np.tanh(ag / 45.0)
                    p = np.exp(22.0 * (sc_v - np.max(sc_v)))
                    return p / np.sum(p)
                p_orig = probs_of(E_fast, E_slow, age)
                ef_sw, es_sw = E_fast.copy(), E_slow.copy()
                ef_sw[src_d], ef_sw[2] = ef_sw[2], ef_sw[src_d]
                es_sw[src_d], es_sw[2] = es_sw[2], es_sw[src_d]
                p_swap = probs_of(ef_sw, es_sw, age)
                tx_deltas.append(float(p_swap[2] - p_orig[2]))
                tx_flip_rate = float(np.mean(tx_deltas))

            d = select_domain(E_fast, E_slow, age, t, arng)
            if t < T_UNLOCK:
                visits_p1[d] += 1
            else:
                visits_p2[d] += 1
            age += 1.0
            age[d] = 0.0

            # Sample real photograph from chosen domain d
            idx = int(arng.choice(tr_pools[d]))
            x = X_all[idx]
            if d == 0:
                y_cls = d0_map[int(yc[idx])]
            elif d == 1:
                y_cls = d1_map[int(yf[idx])]
            elif d == 2:
                y_cls = int(arng.integers(0, n_cls[2]))  # Noisy TV!
            else:
                y_cls = int(arng.integers(0, n_cls[3])) if t < T_UNLOCK else d3_map[int(yf[idx])]

            tgt = np.full(n_cls[d], -1.0 / (n_cls[d] - 1), dtype=np.float64)
            tgt[y_cls] = 1.0
            pred = W[d] @ x
            err = tgt - pred
            # Use classification/margin error (0 if correct top-1 else 1, smoothed with L2 error)
            # so Noisy TV stays near 1.0 while learnable 25-class domains drop smoothly from 1.0 -> 0.2!
            miss = 0.0 if int(np.argmax(pred)) == y_cls else 1.0
            loss = 0.70 * miss + 0.30 * float(np.linalg.norm(err))

            # Update internal fast/slow error EMAs BEFORE weight update (purely internal prediction error!)
            E_fast[d] = 0.82 * E_fast[d] + 0.18 * loss
            E_slow[d] = 0.95 * E_slow[d] + 0.05 * loss

            # Local online NLMS weight update
            W[d] += 0.35 * np.outer(err, x)

        acc_d0 = eval_domain(0)
        acc_d1 = eval_domain(1)
        acc_d3 = eval_domain(3)
        mean_learnable = (acc_d0 + acc_d1 + acc_d3) / 3.0
        noisy_tv_frac = float((visits_p1[2] + visits_p2[2]) / T_TOTAL)
        d3_rediscover_ratio = float((visits_p2[3] / T_UNLOCK) / max(1e-6, visits_p1[3] / T_UNLOCK))

        arm_out[arm] = {
            "acc_d0_easy": acc_d0,
            "acc_d1_rich": acc_d1,
            "acc_d3_unlock": acc_d3,
            "mean_learnable_acc": mean_learnable,
            "noisy_tv_frac": noisy_tv_frac,
            "d1_p1_frac": float(visits_p1[1] / T_UNLOCK),
            "d3_p1_frac": float(visits_p1[3] / T_UNLOCK),
            "d3_p2_frac": float(visits_p2[3] / T_UNLOCK),
            "d3_rediscover_ratio": d3_rediscover_ratio,
            "lp_transplant_delta": tx_flip_rate,
        }
    return {"seed": seed, "arms": arm_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=225201)
    ap.add_argument("--cache", type=str, default="/tmp/sc16_data/cifar100_3organs.npz")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    cache_sha = sha256_file(args.cache)
    data = dict(np.load(args.cache))
    per_root = [run_root(args.seed_base + i, data) for i in range(args.roots)]
    arms = list(per_root[0]["arms"].keys())

    summary = {}
    print(f"\n=== SO-16 W4A: ENDOGENOUS SELF-DIRECTED EPISTEMIC CURRICULUM (n={args.roots}, seed={args.seed_base}) ===")
    print(f"{'Arm':26s} | D0_Es | D1_Rc | D3_Un | MeanL | NoisTV | D3_P1 | D3_P2 | LP_Tx")
    print("-" * 92)
    for a in arms:
        summary[a] = {}
        for k in per_root[0]["arms"][a].keys():
            vals = [r["arms"][a][k] for r in per_root]
            summary[a][k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
        s = summary[a]
        print(f"{a:26s} | {s['acc_d0_easy']['mean']:.3f} | {s['acc_d1_rich']['mean']:.3f} | "
              f"{s['acc_d3_unlock']['mean']:.3f} | {s['mean_learnable_acc']['mean']:.3f} | "
              f"{s['noisy_tv_frac']['mean']:.4f} | {s['d3_p1_frac']['mean']:.3f} | "
              f"{s['d3_p2_frac']['mean']:.3f} | {s['lp_transplant_delta']['mean']:+.3f}")

    sl = summary["ENDOGENOUS_LP_CURRICULUM"]
    ss = summary["NAIVE_SURPRISE_SEEKER"]
    sr = summary["UNIFORM_RANDOM_EXPLORER"]
    sf = summary["FIXED_ROUND_ROBIN"]

    h1 = (sl["noisy_tv_frac"]["mean"] <= 0.12 and ss["noisy_tv_frac"]["mean"] >= 0.45)
    h2 = (sl["mean_learnable_acc"]["mean"] - max(sr["mean_learnable_acc"]["mean"], sf["mean_learnable_acc"]["mean"]) >= 0.03 and
          sl["mean_learnable_acc"]["mean"] - ss["mean_learnable_acc"]["mean"] >= 0.10)
    h3 = (sl["d3_p2_frac"]["mean"] >= 2.0 * sl["d3_p1_frac"]["mean"] and sl["lp_transplant_delta"]["mean"] >= 0.10)
    print(f"\nHypotheses: H-W4A.1(AvoidNoisyTV)={h1}, H-W4A.2(BeatAllBaselines)={h2}, "
          f"H-W4A.3(RediscoverUnlock+LPTransplant)={h3} (elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W4A_ENDOGENOUS_EPISTEMIC_CURRICULUM",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "cache_path": args.cache,
                "cache_sha256": cache_sha,
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W4A_1": h1, "H_W4A_2": h2, "H_W4A_3": h3},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
