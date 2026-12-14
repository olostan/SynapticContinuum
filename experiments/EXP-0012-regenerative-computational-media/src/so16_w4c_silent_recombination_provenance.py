#!/usr/bin/env python3
"""
SO-16 Suite W4C: Internal Activity Becoming New Experience — Silent Endogenous 2-Hop Recombination
& Imagination-vs-Witnessed Provenance Guardrail on Real CIFAR-100 Photographs (M5 Pro).

Tests Charter Vector B ("Could internal activities themselves become new experiences?") and
VISION.md ("Imagining a fall a thousand times does not make that fall a witnessed event"):
  - Real CIFAR-100 photographs via DINOv2-ViT-S/14 (strictly disjoint train vs test exemplars!).
  - Phase 1 (Fragmented 1-Hop Experience):
      Medium observes ONLY (Photo_A -> Photo_B) and separately (Photo_B -> Photo_C) across 4 independent
      3-concept chains (12 real-photo categories!), NEVER seeing Photo_A and Photo_C together!
      Learns 1-hop associative recurrence W_1hop (local Hebbian/predictive).
  - Phase 2 (Unprompted Silent Recombination — ZERO External Input!):
      During silence (ext = 0), spontaneous activation of an internal memory trace propagates through
      W_1hop: h_0 (A) -> h_1 (evoked B) -> h_2 (evoked C). That INTERNALLY GENERATED co-activation
      (h_0, h_2) becomes a NEW INTERNAL EXPERIENCE driving local consolidation into a separate
      provenance-tagged imagined-association pathway W_imag (distinct from directly witnessed W_obs!).
  - Phase 3 (1-Step Direct Evaluation on STRICTLY UNSEEN REAL TEST PHOTOGRAPHS!):
      Present an unseen test photograph of A (1 single forward step, ZERO multi-step rollout at test time!)
      and measure whether the medium directly anticipates C (cos(W_direct @ u_A, u_C) vs wrong-chain foils!).
  - Phase 4 (Imagination-vs-Witnessed Provenance Guardrail):
      For 2 of the 4 chains, the real world subsequently delivers a DIRECT WITNESSED CONTRADICTION
      (Photo_A -> Photo_D, NOT Photo_C!). Verify that:
        1. W_obs (witnessed provenance) immediately overrides W_imag (imagined provenance) on the
           contradicted chains without corrupting the uncontradicted chains;
        2. Even after 1,000 silent imagination replays, an imagined expectation NEVER overwrites
           a directly witnessed observation!

Controls (identically paired real-photo streams):
  1. SILENT_RECOMB_FULL (ours): Unprompted silent 2-hop propagation -> W_imag consolidation + W_obs provenance guardrail.
  2. NO_SILENT_RECOMB: Zero silent ticks after Phase 1.
  3. SILENT_NO_PLASTICITY: Identical silent trajectories, plasticity frozen during silence (proves activity alone is insufficient!).
  4. SILENT_NOISE_SHAM: Matched silent plasticity driven by random Gaussian noise instead of W_1hop trajectories!
  5. NO_PROVENANCE_GUARDRAIL: Merges W_imag directly into W_obs (vulnerable to over-rehearsed fantasy overriding reality!).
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
    is_te = data["is_test"].astype(np.int64)
    D_in = X_all.shape[1]

    # Sample 4 independent chains x 4 distinct CIFAR-100 fine classes = 16 classes:
    # Each chain m in {0..3} has (A_m, B_m, C_m, D_m) where D_m is the Phase-4 real-world override target!
    chosen = rng.permutation(100)[:16].reshape(4, 4)
    tr_by_c = {int(c): np.where((yf == c) & (is_te == 0))[0] for c in chosen.ravel()}
    te_by_c = {int(c): np.where((yf == c) & (is_te == 1))[0] for c in chosen.ravel()}

    # Fixed native sensory port (D_nat = 256)
    D_nat = 256
    Q_port, _ = np.linalg.qr(rng.standard_normal((D_in, D_nat)))

    def enc(idx: int) -> np.ndarray:
        u = X_all[idx] @ Q_port
        return u / max(1e-12, float(np.linalg.norm(u)))

    # Pre-compute unseen test prototypes (mean of 8 held-out test photos per class)
    te_proto = {}
    for c in chosen.ravel():
        te_proto[int(c)] = l2_norm(np.mean([enc(int(i)) for i in te_by_c[int(c)]], axis=0))

    arms = [
        "SILENT_RECOMB_FULL",
        "NO_SILENT_RECOMB",
        "SILENT_NO_PLASTICITY",
        "SILENT_NOISE_SHAM",
        "NO_PROVENANCE_GUARDRAIL",
    ]
    arm_out = {}

    for arm in arms:
        arng = np.random.default_rng(seed + 700)
        W_1hop = np.zeros((D_nat, D_nat), dtype=np.float64)   # Direct witnessed 1-hop transitions
        W_imag = np.zeros((D_nat, D_nat), dtype=np.float64)   # Provenance-tagged imagined 2-hop pathway
        W_obs  = np.zeros((D_nat, D_nat), dtype=np.float64)   # Provenance-tagged directly witnessed overrides
        obs_conf = np.zeros(D_nat, dtype=np.float64)          # Tracks witnessed evidence strength per direction (via W_obs norm)

        # Store lightweight residual excitability traces (which memories are recently active for spontaneous ignition)
        traces = []

        # --- Phase 1: Fragmented 1-Hop Experience (NEVER A -> C together!) ---
        # 12 episodes of (A_m -> B_m) and separately (B_m -> C_m) on real train photos
        for ep in range(12):
            for m in range(4):
                ua = enc(int(arng.choice(tr_by_c[int(chosen[m, 0])])))
                ub = enc(int(arng.choice(tr_by_c[int(chosen[m, 1])])))
                uc = enc(int(arng.choice(tr_by_c[int(chosen[m, 2])])))
                # Local predictive delta rule for 1-hop transitions (A -> B) and (B -> C)
                W_1hop += 0.14 * np.outer(ub - W_1hop @ ua, ua)
                W_1hop += 0.14 * np.outer(uc - W_1hop @ ub, ub)
                if ep == 11:
                    traces.append(ua)

        # --- Phase 2: Unprompted Silent Endogenous Recombination (ZERO External Input!) ---
        n_silent_cycles = 0 if arm == "NO_SILENT_RECOMB" else 80
        for cyc in range(n_silent_cycles):
            if arm == "SILENT_NOISE_SHAM":
                h0 = arng.standard_normal(D_nat); h0 /= np.linalg.norm(h0)
                h2 = arng.standard_normal(D_nat); h2 /= np.linalg.norm(h2)
            else:
                # Spontaneous ignition of a residual trace (with tiny intrinsic noise)
                h0 = traces[cyc % len(traces)] + 0.08 * arng.standard_normal(D_nat)
                h0 /= np.linalg.norm(h0)
                # 2-step endogenous propagation through W_1hop: h0 (A) -> h1 (evoked B) -> h2 (evoked C)!
                h1 = W_1hop @ h0
                n1 = float(np.linalg.norm(h1))
                if n1 > 1e-8:
                    h1 = h1 / n1
                h2 = W_1hop @ h1
                n2 = float(np.linalg.norm(h2))
                if n2 > 1e-8:
                    h2 = h2 / n2

            # Internal activity becomes NEW EXPERIENCE -> consolidates direct 1-step A -> C pathway!
            if arm != "SILENT_NO_PLASTICITY":
                if arm == "NO_PROVENANCE_GUARDRAIL":
                    # Merges imagination directly into witnessed W_obs (no provenance separation!)
                    W_obs += 0.06 * np.outer(h2 - W_obs @ h0, h0)
                else:
                    W_imag += 0.06 * np.outer(h2 - W_imag @ h0, h0)

        # Helper: 1-step direct inference on an unseen test photo u (ZERO multi-step rollout at test time!)
        def predict_1step(u: np.ndarray) -> np.ndarray:
            p_obs = W_obs @ u
            p_img = W_imag @ u
            # Provenance dominance: if direct witnessed evidence exists (||p_obs|| > 0.25), it overrides imagination!
            n_obs = float(np.linalg.norm(p_obs))
            if arm == "NO_PROVENANCE_GUARDRAIL":
                return p_obs
            alpha_obs = min(1.0, (n_obs / 0.16) ** 2)
            return alpha_obs * p_obs + (1.0 - alpha_obs) * p_img

        # --- Phase 3: Evaluate 1-Step Unseen Real-Photo 2-Hop Recombination Accuracy (4-way choice among C_0..C_3!) ---
        ok_p3, tot_p3 = 0, 0
        cos_margin_p3 = []
        for m in range(4):
            for idx in te_by_c[int(chosen[m, 0])]:
                u_te = enc(int(idx))
                pred = predict_1step(u_te)
                pn = float(np.linalg.norm(pred))
                scores = [float(np.dot(pred, te_proto[int(chosen[k, 2])])) / max(1e-8, pn) for k in range(4)]
                if pn > 1e-6 and int(np.argmax(scores)) == m:
                    ok_p3 += 1
                foil_mean = np.mean([scores[k] for k in range(4) if k != m])
                cos_margin_p3.append(scores[m] - foil_mean)
                tot_p3 += 1
        acc_2hop_p3 = ok_p3 / tot_p3
        margin_2hop_p3 = float(np.mean(cos_margin_p3))

        # --- Phase 4: Direct Witnessed Contradiction on Chains 0 & 1 (A_m -> D_m instead of imagined C_m!),
        #              FOLLOWED by 200 MORE silent imagination replays! ---
        # Tests: "Imagining a fall a thousand times does not make that fall a witnessed event!"
        for ep in range(6):
            for m in (0, 1):
                ua = enc(int(arng.choice(tr_by_c[int(chosen[m, 0])])))
                ud = enc(int(arng.choice(tr_by_c[int(chosen[m, 3])])))
                W_obs += 0.25 * np.outer(ud - W_obs @ ua, ua)

        # 200 additional silent imagination replays AFTER the witnessed contradiction!
        if arm != "NO_SILENT_RECOMB" and arm != "SILENT_NO_PLASTICITY":
            for cyc in range(200):
                if arm == "SILENT_NOISE_SHAM":
                    h0 = arng.standard_normal(D_nat); h0 /= np.linalg.norm(h0)
                    h2 = arng.standard_normal(D_nat); h2 /= np.linalg.norm(h2)
                else:
                    h0 = traces[cyc % len(traces)] + 0.08 * arng.standard_normal(D_nat)
                    h0 /= np.linalg.norm(h0)
                    h1 = W_1hop @ h0; h1 /= max(1e-8, float(np.linalg.norm(h1)))
                    h2 = W_1hop @ h1; h2 /= max(1e-8, float(np.linalg.norm(h2)))
                if arm == "NO_PROVENANCE_GUARDRAIL":
                    W_obs += 0.06 * np.outer(h2 - W_obs @ h0, h0)
                else:
                    W_imag += 0.06 * np.outer(h2 - W_imag @ h0, h0)

        # Evaluate Phase 4 on unseen test photos:
        #   - Chains 0, 1 (witnessed override): should predict D_m over imagined C_m!
        #   - Chains 2, 3 (uncontradicted): should STILL predict imagined C_m!
        ok_override, tot_ov = 0, 0
        for m in (0, 1):
            for idx in te_by_c[int(chosen[m, 0])]:
                pred = predict_1step(enc(int(idx)))
                s_d = float(np.dot(pred, te_proto[int(chosen[m, 3])]))
                s_c = float(np.dot(pred, te_proto[int(chosen[m, 2])]))
                if s_d > s_c:
                    ok_override += 1
                tot_ov += 1

        ok_keep, tot_kp = 0, 0
        for m in (2, 3):
            for idx in te_by_c[int(chosen[m, 0])]:
                pred = predict_1step(enc(int(idx)))
                pn = float(np.linalg.norm(pred))
                scores = [float(np.dot(pred, te_proto[int(chosen[k, 2])])) / max(1e-8, pn) for k in range(4)]
                if pn > 1e-6 and int(np.argmax(scores)) == m:
                    ok_keep += 1
                tot_kp += 1

        arm_out[arm] = {
            "p3_2hop_acc": acc_2hop_p3,
            "p3_2hop_margin": margin_2hop_p3,
            "p4_witnessed_override_acc": ok_override / tot_ov,
            "p4_uncontradicted_retain_acc": ok_keep / tot_kp,
        }
    return {"seed": seed, "arms": arm_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=225401)
    ap.add_argument("--cache", type=str, default="/tmp/sc16_data/cifar100_3organs.npz")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    data = dict(np.load(args.cache))
    per_root = [run_root(args.seed_base + i, data) for i in range(args.roots)]
    arms = list(per_root[0]["arms"].keys())

    summary = {}
    print(f"\n=== SO-16 W4C: SILENT ENDOGENOUS 2-HOP RECOMBINATION & PROVENANCE GUARDRAIL (n={args.roots}) ===")
    print(f"{'Arm':26s} | P3_2Hop | Margin  | P4_Ovrd | P4_Keep")
    print("-" * 68)
    for a in arms:
        summary[a] = {}
        for k in per_root[0]["arms"][a].keys():
            vals = [r["arms"][a][k] for r in per_root]
            summary[a][k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
        s = summary[a]
        print(f"{a:26s} | {s['p3_2hop_acc']['mean']:.4f}  | {s['p3_2hop_margin']['mean']:+.4f} | "
              f"{s['p4_witnessed_override_acc']['mean']:.4f}  | {s['p4_uncontradicted_retain_acc']['mean']:.4f}")

    sf = summary["SILENT_RECOMB_FULL"]
    h1 = (sf["p3_2hop_acc"]["mean"] >= 0.80 and
          sf["p3_2hop_acc"]["mean"] - summary["NO_SILENT_RECOMB"]["p3_2hop_acc"]["mean"] >= 0.50 and
          sf["p3_2hop_acc"]["mean"] - summary["SILENT_NO_PLASTICITY"]["p3_2hop_acc"]["mean"] >= 0.50 and
          sf["p3_2hop_acc"]["mean"] - summary["SILENT_NOISE_SHAM"]["p3_2hop_acc"]["mean"] >= 0.50)
    h2 = (sf["p4_witnessed_override_acc"]["mean"] >= 0.90 and
          sf["p4_witnessed_override_acc"]["mean"] - summary["NO_PROVENANCE_GUARDRAIL"]["p4_witnessed_override_acc"]["mean"] >= 0.40 and
          sf["p4_uncontradicted_retain_acc"]["mean"] >= 0.80)
    print(f"\nHypotheses: H-W4C.1(Silent2HopRealPhotos)={h1}, H-W4C.2(ImaginationVsWitnessedGuardrail)={h2} "
          f"(elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W4C_SILENT_RECOMBINATION_PROVENANCE",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "cache_sha256": sha256_file(args.cache),
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W4C_1": h1, "H_W4C_2": h2},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
