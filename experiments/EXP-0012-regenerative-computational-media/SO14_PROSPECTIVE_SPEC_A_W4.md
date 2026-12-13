# EXP-0012 SO-14 — Wave 4 Prospective Specification: Track A (Local Per-Assembly Grounding, Normalized Local Kalman-LMS, Silent Reconsideration & Late Novel Site D)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120801..120824` (`n = 24` independent roots across 3 private hosts: `120801..120808` M5 Pro + `120809..120816` Lenobox + `120817..120824` x299).
- **Discovery Seeds Used:** `220801..220804` (`n = 4`, M5 Pro). Waves 1–3 frozen files remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_a_w4_autonomous_reinstatement.cpp` (read-only import of `sc14_temporal_world.hpp`).

## 1. Scientific Questions & Upgrades
1. **Local Per-Assembly Sensory Grounding (`SC14_W4_FULL` vs `SC14_W4_GLOB_GRD`):** In a 5-site continuing world (`T = 10,000`) where a brand-new beneficial **Novel Site `D`** debuts late in life (at Era A' return `t2`), does local per-assembly grounding (`local_ground[d]`) beat Wave 2's global scalar norm (`||w_sens_val||_2`) on late-life acquisition (`eraA2_D_eng`, `net_homeo`)?
2. **Normalized Local Kalman-LMS Plasticity:** Does scaling normalized local LMS by local `u_unc[d]` (`kg = (u_unc + 0.04) / (u_unc + r)`) allow the native continuing medium to match or beat normative `BAYES_VOL_BANDIT` on standard-regime `net_homeo` and `hazard_cost`?
3. **Volatility-Gated Silent-Phase Reconsideration (`SC14_W4_FULL` vs `SC14_W4_NO_RECON`):** Does spontaneous reactivation of high-`u_unc`, high-`v_vol` units during quiet silence improve Era-A' recovery (`eraA2_v2_eng`, `a2_v2_lat`)?
4. **Autonomous Non-Oracle Reinstatement (`SC14_W4_FULL (K=3)` vs `SC14_W4_NO_CTX_K1 (K=1)` & Novel Site `D`):** Measure autonomous `a2_v2_lat` vs `a2_D_lat` with ZERO oracle `forced_ctx`.

## 2. Preregistered Hypotheses & Falsifiers (`n = 24` Pooled Across 3 Hosts)
- **`H-A4.1` (3-Host Stability & Local Grounding Advantage):** `24/24` finite across all 7 arms; `SC14_W4_FULL` beats `SC14_W4_GLOB_GRD` on `net_homeo` (`>= +2.5`) and `eraA2_D_eng` (`>= +0.15`).
- **`H-A4.2` (Closing the Gap to Normative `BAYES_VOL_BANDIT`):** `SC14_W4_FULL` achieves positive `net_homeo > +2.0`, beats `ORDINARY_FORGET` (`>= +15.0`) and `FIXED_AGE_TIMER` (`>= +6.0`), beats `BAYES_VOL_BANDIT` on `hazard_cost` (`<= 0.80x` hazard damage), and matches or beats `BAYES_VOL_BANDIT` on `net_homeo` within `1.0` unit (honestly reporting `eraB_v1_eng` and `a2_v2_lat` vs `a2_D_lat`).
- **`H-A4.3` (Silent-Phase Reconsideration & `K=3` vs `K=1` Ablations):** Report exact paired deltas for `SC14_W4_FULL` vs `SC14_W4_NO_RECON` and `SC14_W4_NO_CTX_K1` (`eraA2_v2_eng`, `a2_v2_lat`, `net_homeo`), honestly declaring null if deltas are `< +0.05` or `< 100` ticks.
