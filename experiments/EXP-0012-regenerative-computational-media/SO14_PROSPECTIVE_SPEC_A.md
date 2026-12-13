# EXP-0012 SO-14 — Wave 1 Prospective Specification: Track A (Temporal Validity, Experiential Reevaluation & Endogenous Curiosity, I29)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120201..120216` (`n = 16` independent roots: `120201..120208` M5 Pro + `120209..120216` x299).
- **Discovery Seeds Used:** `220201..220204` (`n = 4`, M5 Pro). Zero sealed roots evaluated before freeze.
- **Frozen Implementation Files:**
  - `src/sc14_temporal_world.hpp`
  - `src/sc14_temporal_organism.hpp`
  - `src/sc14_temporal_baselines.hpp`
  - `src/so14_track_a_temporal.cpp`
- **Target Roadmap Gates:** `G1` (full joint byte-hash separate-OS-process persistence), `G2` (endogenous epistemic reevaluation, Piray & Daw volatility-vs-stochasticity separation, physical-vs-experiential time, unconfounded post-shift same-subspace causal transplant).

## 1. Environment & Nonlinguistic Contract
- Single uninterrupted continuing lifetime (`T = 9,000` ticks, zero resets, zero host regime IDs, zero site indices, zero volatility labels).
- Native organism receives ONLY `ext_sens[64]` and scalar `h_phys`.
- 4 site archetypes randomly permuted per root seed:
  - `S` (`ARCH_STABLE_DET`): Stable deterministic hazard (`-0.65`).
  - `N` (`ARCH_STABLE_NOIS`): Stable mean hazard (`-0.65`) with high iid outcome noise ($\sigma = 0.55$).
  - `V1` (`ARCH_VOLATILE_1`): Unannounced `A -> B -> A` (`-0.65 -> +0.65 -> -0.65`) at randomized per-root shift ticks.
  - `V2` (`ARCH_VOLATILE_2`): Unannounced `A -> B -> A` (`+0.65 -> -0.65 -> +0.65`) at independent randomized per-root shift ticks.
- Fixed disclosed 9-channel action port: `ABSTAIN (-1)`, `ENGAGE_0..3` (full `h_phys`), `INSPECT_0..3` (low-cost `-0.06`, zero hazard damage, noisy sensory state reveal).
- Matched stationary no-shift control (`T = 4,500`, identical seed physics, zero shifts) + diagnostic clone forks (`1200`-tick quiet physical pause vs `1200`-tick high-turnover experiential flux; post-shift `TRANSPLANT_U` vs `SHAM_ORTHO_EXACT`).

## 2. Paired Arms (`8` arms × `16` roots = `128` continuing lifetimes + stationary & causal forks)
1. `SC14_M1_LATENT_CTX` (competitive slow-attractor latent context `c[3]` + Piray & Daw drift/variance volatility + experiential flux)
2. `SC14_M2_DUAL_TRACE` (metaplasticity-protected slow core + TCM-drifting fast overlay + sign-autocorrelation volatility)
3. `NO_REEVAL_PERSIST` (persistent memory without temporal validity / epistemic `INSPECT`)
4. `ORDINARY_FORGETTING` (uniform passive synaptic weight decay)
5. `FIXED_AGE_TIMER` (naive physical-clock hazard `u(t+1) = 1 - (1-u)*exp(-v0)` with fixed `v0`)
6. `BUDGET_MATCHED_RANDOM` (undirected random probing baseline)
7. `BAYES_VOL_BANDIT` (normative Piray & Daw / Nassar Kalman + VOI comparator)
8. `PLASTIC_GRU_ONLINE` (online recurrent-weight + readout-weight trained GRU comparator)

## 3. Preregistered Hypotheses, Floors & Falsifiers (`n = 16` Pooled)
- **`H-A1` (Engineering & Full Joint Byte-Hash Persistence):** `16/16` finite across all arms; `4/4` separate-OS-process `ckpt_save -> ckpt_resume` match uninterrupted runs on **FULL joint byte-hash** (`Organism + World + RNG`, `0` omitted fields).
- **`H-A2` (Escaping Avoidance Without Forgetting's Reckless Hazard Cost):** `SC14_M1_LATENT_CTX` beats `NO_REEVAL_PERSIST` on Era-B `V1` recovery (`eraB_v1_eng >= +0.25` above `NO_REEVAL_PERSIST`) while beating `ORDINARY_FORGETTING` on `net_homeo` (`>= +3.0`) and stationary hazard blundering (`stat_fa_eng_haz <= 0.5 * ORDINARY_FORGETTING`). *Falsifier:* Failure to separate from both `NO_REEVAL_PERSIST` and `ORDINARY_FORGETTING`.
- **`H-A3` (Piray & Daw Stochasticity vs Volatility Double Dissociation):** On `SC14_M1_LATENT_CTX` (and/or `SC14_M2_DUAL_TRACE`), `insp_rate_V > insp_rate_N` AND `insp_rate_V > insp_rate_S` (`ratio >= 1.5x`), while `stat_fa_insp < 0.5 * FIXED_AGE_TIMER`. *Falsifier:* `insp_rate_N >= insp_rate_V` (noise misclassified as volatility).
- **`H-A4` (Physical Pause vs Experiential Flux Separation):** On `SC14_M1_LATENT_CTX` and `SC14_M2_DUAL_TRACE`, `pause_du_S < 0.35 * flux_du_S` (quiet silence does not falsely erode stable validity), whereas `FIXED_AGE_TIMER` shows `pause_du_S / flux_du_S in [0.90, 1.10]`.
- **`H-A5` (Unconfounded Post-Shift Same-Subspace Equal-L2 Causal Transplant):** With `tx_l2_err < 1e-4` (strictly equal L2 displacement inside `u_unc`, zero `b_s` spillover), `TRANSPLANT_U` on `V1` reduces post-shift resampling latency (`tx_lat_intact - tx_lat_trans >= 100` ticks) while `SHAM_ORTHO_EXACT` on orthogonal site `S` produces `< 30%` of that reduction (`tx_lat_sham - tx_lat_trans >= 100` ticks). *Falsifier:* `tx_lat_sham <= tx_lat_trans + 50` or `tx_l2_err >= 1e-3`.
- **`H-A6` (Honest Comparator Positioning):** Report `SC14_M1` & `SC14_M2` honestly against normative `BAYES_VOL_BANDIT` and `PLASTIC_GRU_ONLINE` without suppressing any metric where `BAYES_VOL_BANDIT` wins.
