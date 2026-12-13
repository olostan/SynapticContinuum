# EXP-0012 SO-14 — Wave 5 Prospective Specification: Track A (Stimulus-Free Endogenous Experiential Reconsideration & Self-Initiated Evidence Seeking in Complete Silence, I29/I34)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `121101..121124` (`n = 24` across 3 hosts: `121101..121108` M5 Pro + `121109..121116` Lenobox + `121117..121124` x299).
- **Discovery Seeds Used:** `221101..221104` (`n = 4`, M5 Pro). Waves 1–4 frozen files remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_a_w5_silent_reconsideration.cpp`

## 1. Scientific Question (Beyond `NetH` Optimization)
Can local validity uncertainty `u_unc[d]` coupled to metaplasticity-protected historical significance (`w_val_hist`) **spontaneously ignite a specific stored associative assembly (`w_dd`) during COMPLETE SENSORY SILENCE (`ext_sens == 0`, zero external cue)** and causally trigger a **self-initiated proactive `INSPECT` action** — while preserving historical Era-A memory (`hist_eraA_gap > 0`) and maintaining legitimate quietness on stationary worlds (`stat_quiet_frac > 0.90`)?

## 2. Paired Arms (`4` arms × `24` roots across 3 hosts)
1. `W5_ENDO_RECON` (stimulus-free endogenous ignition from `u_unc` × `w_val_hist` + recurrent `w_dd` completion + learned volatility `v_vol`)
2. `W5_REACTIVE_ONLY` (zero stimulus-free endogenous ignition ablation)
3. `W5_FIXED_AGE` (physical-clock silent polling comparator)
4. `W5_ORDINARY_FORG` (uniform passive synaptic forgetting comparator)

## 3. Preregistered Hypotheses & Falsifiers (`n = 24` Pooled)
- **`H-A5.1` (Zero-Saturation Pure-Silence Internal Reactivation Double Dissociation):** With `max_l2_err < 1e-4` (`24/24` finite) during `300` ticks of **complete sensory silence (`ext_sens == 0`)**, `W5_ENDO_RECON` achieves:
  - `sil_cosV1_tr >= 0.35` with `sil_cosS_tr < 0.05` (selective internal `V1` ignition in darkness)
  - `sil_cosS_sh >= 0.25` with `sil_cosV1_sh < 0.05` (selective internal `S` ignition under orthogonal sham)
  - `W5_REACTIVE_ONLY` remains strictly `0.000` on all silent reactivation cosines.
- **`H-A5.2` (Stimulus-Free Proactive Action Causality):** During the `300`-tick pure-silence transplant, `W5_ENDO_RECON` achieves `sil_inspV1_tr > sil_inspV1_sh` (`>= +0.25` delta) while `W5_REACTIVE_ONLY` stays `0.00`.
- **`H-A5.3` (Selective Silent Reconsideration, Legitimate Quietness & Historical Preservation):** `W5_ENDO_RECON` achieves `stat_quiet_frac >= 0.90`, `silent_insp_S < 0.25 * W5_FIXED_AGE` (`stat_silent_insp < 0.50 * W5_FIXED_AGE`), and preserves Era-A history (`hist_eraA_gap >= +0.10` vs `W5_ORDINARY_FORG < 0.05`). Honestly report `silent_insp_V` vs `silent_insp_N` (noise immunity in silent-dominant worlds).
