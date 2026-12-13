# SO-15 Prospective Specification — Wave 2D-1: Strictly Equal-Step `I42 + I44` vs Exact Bayesian Online Changepoint Detection (`BOCPD`) Under Abrupt, Drifting & Intermittent Adversaries

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave2d_slotfree_i42_vs_bocpd.cpp`
- **Target Host & Seed Band:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`122901..122916`, disjoint from discovery `222901..222916`).
- **Output Artifact:** `runs/so15_sealed/wave2d1_i42_i44_vs_bocpd_lenobox.json`

## 1. Scientific Questions & Prospective Hypotheses
1. **`H-W2D1.1` (Decoupled `I44` Solves Lock-In Under Equal Step Size `0.50`):**
   - `COUPLED_SOFTMAX_LOCKIN` fails catastrophically on `ABRUPT_FLIP` and `SLOW_DRIFT` (`< 0.0`), and `UNIFORM_TRUST` fails `< 0.30`, whereas `I42_I44_DECOUPLED` achieves `>= 0.94` across all three regimes (`ABRUPT_FLIP`, `SLOW_DRIFT`, `INTERMITTENT_LIAR`), beating `NO_ORGAN_WORLD_ONLY` (`< 0.92`) on all three.
2. **`H-W2D1.2` (Parity with Exact Normative `BOCPD`):**
   - `I42_I44_DECOUPLED` matches exact Adams & MacKay (2007) `BOCPD_EXACT` within `0.015` cosine across all three non-stationary adversarial regimes.
