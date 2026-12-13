# EXP-0012 SO-14 Track A Wave 6 — Prospective Experimental Specification
## Zero-Clock Cross-Context Inferential Reconsideration (`I29` / `I34` / `I36`)

- **Date:** 2026-12-13
- **Parent Campaign:** EXP-0012 SO-14 (Issue #75 + Open Exploration Extension)
- **Frozen Source:** `experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w6_inferential_reconsideration.cpp`
- **Sealed Evaluation Host & Seeds:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`, 8 threads), `n = 16` disjoint sealed roots `121701..121716` (disjoint from discovery `221701..221708` and all prior SO-14 sealed bands `1201xx..1215xx`).
- **Sealed Output Artifact:** `experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w6_inferential_reconsideration_lenobox.json`

---

## 1. Scientific Problem Being Solved

Track A Wave 5 (`982a68f`) established stimulus-free silent reactivation (`H-A5.1`–`H-A5.3`), but our independent adversarial audit identified two limitations:
1. W5 relied on a nonzero background wall-clock drift (`d_tau = 0.14f`) during silence, and `W5_FIXED_AGE` shared the silent-ignition circuit.
2. Per-context volatility `v_vol[d]` can only learn that context `d` is volatile after directly experiencing shifts in `d` itself — it cannot infer that an **untouched historical hazard `A`** may have changed when a **correlated context `B`** unexpectedly flips.

Track A Wave 6 tests whether **purely local, zero-clock cross-context co-surprise plasticity (`W_ctx[d, j]`, `d_tau == 0` in silence)** enables **inferential reconsideration**: observing a surprise in `B` propagates through learned `W_ctx(A <- B)` to selectively reconsider untouched `A` in silence while leaving uncorrelated untouched hazard `C` quiet and preserving strict zero-clock physical pause invariance.

---

## 2. Experimental Arms (5 Arms, Identical `CorrelatedRegimeWorld`, Randomly Permuted Roles)

1. **`ASSOC_INFER_RECON`**: Zero wall-clock drift (`d_tau == 0`), local cross-context co-surprise coupling `W_ctx[d, j]`, surprise propagation `B -> A` igniting `A`'s recurrent attractor in silence.
2. **`LOCAL_VOL_ONLY`**: Per-context volatility baseline (`W_ctx = 0`; W2/W5 family).
3. **`FIXED_AGE`**: Wall-clock expiration baseline.
4. **`ORDINARY_FORGET`**: Exponential weight-decay baseline.
5. **`SHUFFLED_WCTX_CTRL`**: Identical learned `W_ctx` Frobenius norm/magnitudes with target rows randomly permuted at Era 2B — tests whether the *learned relational topology* of `W_ctx` (not generic arousal) drives targeted `A` recovery.

---

## 3. Pre-Registered Hypotheses & Falsification Criteria

- **`H-A6.1` (Strict Zero-Clock Physical Pause Invariance & Learned Relational Topology):**
  - `16/16` finite across all 5 arms; exact-L2 transplant error `max_l2_err < 1e-5`.
  - `ASSOC_INFER_RECON` achieves `PauseU < 0.005`, `pInA == 0.0`, `pInC == 0.0` (vs `FIXED_AGE` `PauseU >= 0.05`, `pInA + pInC >= 0.5`).
  - `ASSOC_INFER_RECON` learns the correlated `(A, B)` topology without host labels: `wAB% >= 0.80`.
- **`H-A6.2` (Targeted Inferential Recovery of Untouched `A` Beating `LOCAL_VOL_ONLY` & `SHUFFLED_WCTX_CTRL`, While Preserving Uncorrelated `C`):**
  - `ASSOC_INFER_RECON` achieves `Rec% >= 0.45` and `EngA >= 8.0`, beating BOTH `LOCAL_VOL_ONLY` (by `>= +0.25` in `Rec%`) and `SHUFFLED_WCTX_CTRL` (by `>= +0.35` in `Rec%`).
  - `ASSOC_INFER_RECON` keeps false inspections on uncorrelated `C` (`FalsC`) at `< 0.25×` of `FIXED_AGE`'s `FalsC`, and preserves Era 1 hazard memory `RetC >= 0.25` (vs `ORDINARY_FORGET` `RetC <= 0.10`).
- **`H-A6.3` (Exact-L2 Causal `W_ctx` Transplant Double Dissociation in Pure Silence, Zero Baseline Leakage):**
  - Transplanting Frobenius-matched `W_ctx` (`B -> A` vs `B -> C`, `max_l2_err < 1e-5`) followed by an identical `B`-shift surprise and 300 ticks of pure silence (`ext_sens == 0`) produces a clean double dissociation in `ASSOC_INFER_RECON`:
    - Proactive silent `INSPECT`: `iAT >= 0.60`, `iAS <= 0.10` (`iAT - iAS >= +0.50`), and symmetric `iCS >= 0.35`, `iCT <= 0.10`.
    - Peak silent reactivation cosine: `cAT >= 0.60` vs `cCT <= 0.10`, and `cCS >= 0.60` vs `cAS <= 0.10`.
    - ALL 4 baselines (`LOCAL_VOL_ONLY`, `FIXED_AGE`, `ORDINARY_FORGET`, `SHUFFLED_WCTX_CTRL`) show `iAT <= 0.05` and `iCS <= 0.05` (zero baseline ignition leakage).

---

## 4. Reproducible Command

```bash
g++ -O3 -std=c++20 -pthread \
  experiments/EXP-0012-regenerative-computational-media/src/so14_track_a_w6_inferential_reconsideration.cpp \
  -o /tmp/so14_track_a_w6_inferential_reconsideration

/tmp/so14_track_a_w6_inferential_reconsideration \
  --seed-start 121701 --n-seeds 16 --threads 8 --host lenobox --mode sealed \
  --out experiments/EXP-0012-regenerative-computational-media/runs/so14_sealed/track_a_w6_inferential_reconsideration_lenobox.json
```
