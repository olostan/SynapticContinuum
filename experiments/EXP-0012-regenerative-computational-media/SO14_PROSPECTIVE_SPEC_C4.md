# EXP-0012 SO-14 — Prospective Specification: Track C4 (Non-Excising Compositional Hub Binding & Multi-Region Communication Through Coherence on Apple M5 Pro Metal GPU, I33/I30)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `121001..121008` (`n = 8` independent roots on Apple M5 Pro Metal GPU).
- **Discovery Seeds Used:** `221001..221004` (`n = 4`, M5 Pro). Frozen C1/C2/C3/C3B-v2 files remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_c4_ctc_compositional_metal.mm`

## Part 1 — Experiment C4A: Non-Excising Compositional Hub Binding from `W = 0` (`N = 1024 & 2048`, Metal GPU)
- **Setup:** 25% 3-way shared hub (`A = Priv_A + Hub`, `B = Priv_B + Hub`, plus unpresented decoy `R_decoy`), learned online from `W = 0` with zero hub labels. All compositional recall probes run after a full `z = 0` reset to verify pure durable learned `W`.
- **Arms:** `DUAL_COMP_COMPLEX_STDP` (2-component complex continuum + local `2×2` phase-gated complex STDP + 2nd-harmonic nematic quadrature repulsion) vs `C3A_HUB_EXCISION` vs `RATE_CODED_REAL_W`.
- **Preregistered Hypotheses & Falsifiers (`n = 8`):**
  - **`H-C4A.1` (Parity & Stability):** CPU↔Metal `max_abs_diff < 1e-5`, `8/8` finite, `R_decoy < 1e-3`.
  - **`H-C4A.2` (Non-Excising Compositional Binding Double Dissociation):** On both `N = 1024` and `N = 2048`, `DUAL_COMP_COMPLEX_STDP` preserves `w_phA >= 0.50` and `w_phB >= 0.50` (no hub excision), completes `Priv_A -> Hub >= 0.80` with `bleed_B <= 0.05` (and symmetrically `Priv_B -> Hub >= 0.80, bleed_A <= 0.05`), and sustains simultaneous coexistence (`cos_A >= 0.95, cos_B >= 0.95, |sin(dθ_AB)| >= 0.75`), while `C3A_HUB_EXCISION` fails `Priv -> Hub` (`< 0.10`) and `RATE_CODED_REAL_W` suffers catastrophic cross-bleed (`bleed >= 0.80, |sin| < 0.10`).

## Part 2 — Experiment C4B: Multi-Region Communication Through Coherence (`N = 1024`, Metal GPU)
- **Setup:** `R_field` (25% hub-overlap dual-component field sustaining `A` and `B` concurrently) projects via fixed real `W_12` into `R_exec` with phase-coherent gating `Re(drive * conj(p_sig))`.
- **Arms:** `CTC_ZERO_REWIRE`, `CTC_LEARNED_PHASE` (random initial phase, autonomously learns both context phases relative to `R_field` LFP via scalar significance feedback + exploratory precession + local PLL, evaluated with feedback OFF), and `RATE_NO_CTC` (phase-blind control).
- **Preregistered Hypotheses & Falsifiers (`n = 8`):**
  - **`H-C4B.1` (Zero-Rewiring Selective Routing):** `CTC_ZERO_REWIRE` achieves `sel_A >= 0.95, leak_B <= 0.05` in Context 1 and switches with zero weight changes to `sel_B >= 0.95, leak_A <= 0.05` in Context 2 while `R_field` preserves both `A` and `B` (`>= 0.95`).
  - **`H-C4B.2` (Experience-Learned Phase Alignment):** With feedback OFF, `CTC_LEARNED_PHASE` achieves `sel_A >= 0.85, leak_B <= 0.15` and `sel_B >= 0.85, leak_A <= 0.15`, decisively beating `RATE_NO_CTC` (`sel_A, sel_B in [0.45, 0.55]`).
