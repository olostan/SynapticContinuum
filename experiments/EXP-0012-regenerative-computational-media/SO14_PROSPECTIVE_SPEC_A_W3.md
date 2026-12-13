# EXP-0012 SO-14 — Wave 3 Prospective Specification: Track A (Zero-Saturation Exact-L2 Double-Dissociation Causal Transplant)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120501..120516` (`n = 16`: `120501..120508` M5 Pro + `120509..120516` x299).
- **Motivation:** Independent adversarial audit of Track A Wave 1 (`37c56fe -> aa49ed6`) falsified `H-A5` because bisecting along sparse `pat_s_tx` saturated `u_unc` at `1.0` on `7/16` M1 and `9/16` M2 roots (`tx_l2_err` up to `1.915`). Wave 3 prospectively resolves this confound without altering frozen Wave 1 artifacts.
- **Discovery Seeds Used:** `220501..220504` (`n = 4`, M5 Pro).
- **Frozen Implementation File:** `src/so14_track_a_w3_unconfounded_tx.cpp` (read-only imports of frozen `sc14_temporal_world.hpp` and `sc14_temporal_organism.hpp`).

## 1. Zero-Saturation Equal-L2 Protocol
1. At `fork_tick = shift1_tick[V1] + 15`, probe `pat_v1` and `pat_s` on full-transient-reset clones; remove any shared units from BOTH directions so `pat_v1` and `pat_s` are strictly disjoint/orthogonal inside `u_unc`.
2. Compute exact remaining `[0, 1]` L2 headroom `cap_v1` and `cap_s` on BOTH subspaces, set `target_l2 = min(2.4, 0.85 * min(cap_v1, cap_s))`, and bisect BOTH `TRANSPLANT_V1` and `SHAM_S` to `target_l2`.
3. Measure executed post-shift resampling latency on **BOTH** `V1` (`v1_lat_*`) and `S` (`s_lat_*`) across `1,200` ticks with durable weights `W`, world, and RNG 100% identical across forks.

## 2. Preregistered Hypotheses & Falsifiers (`n = 16` Pooled)
- **`H-A3.1` (Zero Saturation Confound):** `max_l2_err < 1e-4` across **16/16 roots** on ALL arms (`SC14_M1_LATENT_CTX`, `SC14_M2_DUAL_TRACE`, `FIXED_AGE_TIMER`), `16/16` finite.
- **`H-A3.2` (Double-Dissociation Causal Specificity):** On `SC14_M1_LATENT_CTX` and `SC14_M2_DUAL_TRACE`:
  - `TRANSPLANT_V1` accelerates `V1` (`v1_lat_intact - v1_lat_trans >= 100` ticks AND `v1_lat_sham - v1_lat_trans >= 100` ticks) while `SHAM_S` produces `< 20%` of that effect on `V1`.
  - Symmetrically, `SHAM_S` accelerates `S` (`s_lat_intact - s_lat_sham >= 100` ticks AND `s_lat_trans - s_lat_sham >= 100` ticks) while `TRANSPLANT_V1` produces `< 20%` of that effect on `S`.
  - `FIXED_AGE_TIMER` exhibits `< 30` ticks shift on both `V1` and `S` (null control).
