# I34 — Stimulus-Free Endogenous Experiential Reconsideration & Self-Initiated Evidence Seeking

- **Date:** 2026-12-13
- **Provenance:** Derived during EXP-0012 SO-14 (PI intermediate feedback distinguishing reactive adaptive estimation from endogenous stimulus-free reconsideration) by PI and Neon.
- **Status / Scope:** Tested in SO-14 Track A Wave 5 (`46f8d69`, `n=24` across M5 Pro, Lenobox, x299). Not a roadmap gate promotion by itself.
- **Related Seeds:** [I29](temporal-validity-and-experiential-reevaluation.md), [I32](grounded-epistemic-caution-and-bootstrap.md), [I12](intrinsic-exploration-and-practical-vision.md).

---

## 1. Scientific Distinction: Adaptive Estimation vs Endogenous Reconsideration

In SO-14 Track A Waves 1–4, `SC14` beat normative `BAYES_VOL_BANDIT` on `NetH` (`+7.19 vs +2.89`), **but** every `INSPECT` action was triggered *reactively* upon the arrival of an exogenous site precursor. Improving online value/uncertainty estimation on externally prompted encounters does not yet establish **endogenous experiential reconsideration**: spontaneously bringing an uncertain past experience back to mind during complete sensory silence (`ext_sens == 0`) and deciding to seek fresh evidence without an external cue.

## 2. Proposed Mechanism

1. **Dual Current vs Metaplastic Historical Valuation (`w_val_curr` vs `w_val_hist`):** Preserves Era-A historical significance (`imp_hist` protection) independently of current applicability (`w_val_curr`).
2. **Stimulus-Free Uncertainty-Gated Ignition in Recurrent Attractor Memory (`w_dd`):** During complete sensory silence (`ext_sens == 0`), units combining high validity uncertainty (`u_unc[d]`, driven by learned volatility `v_vol[d]`) and stored historical significance (`|w_val_hist[d]|`) receive a local excitability bias that seeds recurrent pattern completion (`w_dd`), selectively reactivating the specific uncertain volatile site's assembly in total darkness while leaving confirmed-stable (`S`) and noisy-stable (`N`) assemblies silent.
3. **Proactive Self-Initiated `INSPECT` During Silence:** Once the internally reactivated assembly crosses motor readiness (`R_act`), the organism proactively inspects the physical site without any external cue — while maintaining legitimate quietness (`StQT > 0.90`) on stationary worlds.

## 3. Falsifiers & Controls
1. **Pure-Silence (`300` ticks, `ext_sens == 0`) Zero-Saturation Double-Dissociation Transplant (`max_l2_err < 1e-4`):** Transplanting `u_unc` onto `V1` vs orthogonal `S` in complete darkness must selectively ignite `V1`'s internal assembly (`cos_V1 >> cos_S`) and proactively trigger `INSPECT_V1`, while orthogonal `SHAM_S` selectively ignites `S` (`cos_S >> cos_V1`), and `W5_REACTIVE_ONLY` remains strictly `0.000`.
2. **Legitimate Quietness vs Physical-Clock Polling:** Must achieve `stat_quiet_frac >= 0.90` and suppress stationary false-alarm silent inspections far below `W5_FIXED_AGE`, while selectively favoring volatile `V` over stable `S` and noisy-stable `N` during silent stretches.
3. **Historical Accessibility vs Forgetting:** Must preserve positive Era-A historical valence (`hist_eraA_gap`) at end of life after Era B reversal, whereas `W5_ORDINARY_FORG` erases it.
