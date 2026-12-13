# EXP-0012 SO-14 — Wave 2 Prospective Specification: Track A (Grounded Epistemic Caution, K=3 vs K=1 Latent-Context Preservation & OOD Timing Generalization)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120401..120416` (`n = 16`: `120401..120408` M5 Pro + `120409..120416` x299).
- **Discovery Seeds Used:** `220401..220404` (`n = 4`, M5 Pro). Wave 1 frozen files (`37c56fe`) remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_a_w2_reinstatement.cpp` (read-only imports of `sc14_temporal_world.hpp` and `sc14_temporal_baselines.hpp`).

## 1. Scientific Questions Addressed by Wave 2
1. **Why did Wave 1 `SC14_M1` trail `BAYES_VOL_BANDIT` on `NetH` and `HazCst`?** Wave 2 tests **grounded epistemic caution**: once native sensory-valence grounding is acquired (`||w_sens_val||_2 > 0.35`, zero host labels), prefer low-cost `INSPECT` over risky `ENGAGE` when uncertainty is elevated (`risk_adj_val = val_now - 0.25 * max(0, u_now - 0.30) < -0.02`).
2. **Is multi-bank latent context (`K=3`) causally necessary for Era-B recovery & Era-A preservation?** Direct ablation `SC14_W2_UNIFIED (K=3)` vs `SC14_W2_NO_CTX_K1 (K=1)` + frozen-weight `Context 0` Era-A preservation probe (`eraA_preserved_gap`) at the end of Era B (before Era A' returns).
3. **What is the exact trade-off between sign-autocorrelation volatility (`UNIFIED`) and drift/variance volatility (`NO_SIGN`)?**
4. **Does the mechanism generalize to unseen 2x faster shift timing (`ood_fast_netH`, `T=6,000`) with ZERO hyperparameter retuning?**

## 2. Paired Arms (`7` arms × `16` roots)
1. `SC14_W2_UNIFIED` (`K=3` latent contexts + grounded epistemic caution + sign-autocorr volatility)
2. `SC14_W2_NO_CTX_K1` (`K=1` single-bank ablation)
3. `SC14_W2_NO_SIGN` (drift/variance volatility ablation)
4. `SC14_W2_NO_CAUT` (Wave 1 uncautious `val_gate` ablation)
5. `ORDINARY_FORGET` (uniform synaptic weight decay)
6. `FIXED_AGE_TIMER` (physical-clock timer with caution)
7. `BAYES_VOL_BANDIT` (normative Piray & Daw / Nassar VOI comparator)

## 3. Preregistered Hypotheses & Falsifiers (`n = 16` Pooled)
- **`H-A2.1` (Grounded Epistemic Caution Causal Gain):** `SC14_W2_UNIFIED` beats `SC14_W2_NO_CAUT` on `net_homeo` (`>= +4.0`), `hazard_cost` (`<= 0.65x` damage), `stat_fa_insp` (`<= 0.5x`), and `stat_fa_eng` (`<= 0.3x`).
- **`H-A2.2` (Latent Context `K=3` vs `K=1` Necessity & Era-A Preservation):** `SC14_W2_UNIFIED` beats `SC14_W2_NO_CTX_K1` on `eraB_v1_eng` (`>= +0.15`) and `eraA2_v2_eng` (`>= +0.15`), and preserves positive `eraA_preserved_gap > 0` at the end of Era B whereas `ORDINARY_FORGET` overwrites/erases Era-A (`eraA_preserved_gap <= 0`).
- **`H-A2.3` (Piray & Daw Noise Rejection Trade-Off):** `SC14_W2_UNIFIED` achieves `insp_V / insp_N >= 1.4x`, outperforming `SC14_W2_NO_SIGN` on noise selectivity, while honestly reporting any speed/homeostasis trade-off between `UNIFIED`, `NO_SIGN`, and `BAYES_VOL_BANDIT`.
- **`H-A2.4` (OOD Fast-Shift Generalization):** `SC14_W2_UNIFIED` and `SC14_W2_NO_SIGN` beat `ORDINARY_FORGET`, `FIXED_AGE_TIMER`, and `SC14_W2_NO_CAUT` on `ood_fast_netH` (`>= +4.0`) with zero retuning, and are compared honestly against `BAYES_VOL_BANDIT`.
