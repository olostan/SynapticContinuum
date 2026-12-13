# SO-15 Prospective Specification — Track 4: Event-Flux Zero-Clock Signed Surprise Covariance, 10×–100× Pause Invariance & Shared-Prefix Natural `W_ctx` Transplant

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_track4_zero_clock_latent_cause.cpp`
- **Target Host & Seed Band:** Apple M5 Pro (`clang++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`122501..122516`, disjoint from discovery `222501..222516`).
- **Output Artifact:** `runs/so15_sealed/track4_zero_clock_latent_cause_m5pro.json` (with full `per_root` records).

## 1. Scientific Questions & Prospective Hypotheses

1. **`H-4.1` (Strict 100× Silent Pause Invariance via Event-Flux Eligibility):**
   - `EVENT_FLUX_SIGNED_COV` achieves `P50 == 0.0000` and `P5000 == 0.0000` (`|P5000 - P50| < 1e-6`), whereas `FIXED_AGE_CLOCK` drifts across the 100× silent pause (`P5000 >= 0.50`).
2. **`H-4.2` (Online Unsupervised `W_ctx` Discovery & Directional `A→B→A` Reinstatement vs Novel `A→B→D`):**
   - Under randomized shift schedules, `EVENT_FLUX_SIGNED_COV` achieves online `wAB% >= 0.85` (solving SO-14 W6's `0.6169` failure), `rABA >= 0.80`, `rABD <= 0.10`, and `FlsC <= 0.10` — strictly beating `UNSIGNED_VOL_ALARM` (`rABA <= 0.35`, `FlsC >= 0.50`), `LOCAL_VOL_ONLY`, `FIXED_AGE_CLOCK`, and `SHUFFLED_WCTX_CTRL`, while matching normative `BAYESIAN_LATENT_CAUSE_HMM` within `0.10`.
3. **`H-4.3` (Shared-Prefix Twin NATURAL `W_ctx` Exact-L2 Double-Dissociation Transplant):**
   - Transplanting the **naturally acquired** `W_ctx` (zero evaluator templates!) across shared-prefix twins (`A<->B` vs `C<->B`) with active-subspace orthogonal-rotation equal-L2 sham (`max_l2_err < 1e-12`) achieves `txAT >= 0.85, txAS <= 0.05, txCT >= 0.85, txCS <= 0.05`.
