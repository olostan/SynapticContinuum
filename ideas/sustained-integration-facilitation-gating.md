# I31 — Interrupter-Capture & Explaining-Away Plasticity Paradox in Activity-Silent Facilitation

- **Date:** 2026-12-13
- **Provenance:** Forensic analysis of SO-13 Wave 2 (`sc13_w2_organism.hpp`, `SO13_REPORT.md` PI-reconciled) during EXP-0012 SO-14 (Issue #75, Track C1) by Hydrogen Collaborators and Neon.
- **Status / Scope:** Diagnostic hypothesis with positive discovery evidence on `RSp` rescue (`4.4x`) and exact same-subspace sham elimination (`shamErr = 0.00000`) in SO-14 Track C1 (`src/so14_track_c1_loop_forensics.cpp`); sealed confirmation pending.
- **Related Seeds:** [I27](predictive-coding-mushroom-spine-continuum.md), [I28](activity-silent-facilitation-and-causal-branching.md), [I30](phase-multiplexed-complex-continuum.md).

---

## 1. Scientific Diagnosis of SO-13 Wave 2's Broken Causal Loop

In SO-13 Wave 2 (`SO13_REPORT.md` §1.2), making presynaptic facilitation `u_fac` strictly feedforward-gated (`ca_in = max(0, ff - 0.05), tau_fac = 25`) eliminated Wave 1's stuck attractor (`maxWR <= 0.0081 < 0.05`), **but** broke endogenous resumption (`W2A RES = -0.124`, `W2B RES = -0.190`), collapsed choice specificity (`W2B CH = 0.438/0.438`), and left `NO_RECIPROCAL` outperforming `SC13_FULL` on `W1 BvH` (`+0.616 vs +0.138`) and `W2B Post` (`+0.047 vs -0.029`).

Forensic inspection of `sc13_w2_organism.hpp` (`lines 759, 783–803`) identifies **two concrete dynamical failure modes**:

1. **Interrupter-Capture of `u_fac`:** Loading `u_fac` directly from instantaneous feedforward drive `ff` caused brief, high-amplitude exogenous interrupters (7 ticks, high `nu_ne`) to rapidly load `u_fac` onto the *interrupter's own units*. Meanwhile the prior interrupted assembly decayed and remained adapted (`b_d`). When quiet resumed, `rebound` reactivated the *interrupter*, suppressing the original assembly via global inhibition (`2.40 * mean_ad`).
2. **Explaining-Away Plasticity Starvation:** In `sc13_w2_organism.hpp` line 759 (`drive_s = 0.60 * a_s + 0.40 * err_s`), Rao–Ballard top-down prediction subtracted `pred_s` from `a_s`, attenuating feedforward drive `ff` on predictable cues and starving both `u_fac` loading and post-shift reversal plasticity — explaining why `NO_RECIPROCAL` repeatedly beat `SC13_FULL`.

## 2. Proposed Corrective Mechanism & Sham-Geometry Insight

1. **Sustained-Integration & Arousal-Gated Presynaptic Loading (`Fix 1`):** Insert a strictly feedforward-driven low-pass presynaptic integration trace `s_int` (`tau_int = 12`, decaying exponentially to `0` -> zero stuck attractor) and gate `u_fac` loading by `1 / (1 + k_ne * nu_ne)` so brief, high-surprise exogenous interrupters cannot hijack `u_fac`, while sustained endogenous/precursor assemblies load `u_fac` selectively.
2. **Decoupled Feedforward Drive vs Prediction-Error Routing (`Fix 2`):** Drive `R_deep` maintenance from `a_s` while routing `err_s` specifically to neuromodulatory surprise (`nu_ne`) and top-down `W_ds` plasticity.
3. **Geometric Limit of Exact Same-Subspace Sham on Rate-Coded `R_deep`:** Fixing SO-13's `apply_matched_sham` confound (`shamErr = 2.281 -> 0.00000` via bisection strictly inside `R_deep`, zero `b_s` spillover) reveals a structural limit: because circular shift `nd/2` has displacement $\Delta \approx \sqrt{2}\|a_d\|_2$, *any* exact equal-L2 sham inside non-negative `R_deep` must also displace ~95% of `a_d`'s active support, causing state-conditioned plasticity drift in `WO_S` even when `CH_S = 0.00`. This motivates either smaller-angle targeted interventions (e.g., `u_unc` transplant in Track A) or phase-multiplexed representations (`I30`).

## 3. Falsifiers
1. `Fix 1` must preserve `maxWR < 0.05` (no return of Wave 1's stuck attractor) while improving post-interruption specificity `RSp` and `cPost` over `SC13_W2_EXACT_SHAM`.
2. `shamErr` must be `< 1e-4` on both `a_d` and `u_fac` with zero spillover to `b_s`, and weight-isolation probes must reset *all* transient state (`s_int`, `pe_ema`, `prev_pe_ema`, `tag_dd`, `act_elig`, `last_action`, `rng`).
