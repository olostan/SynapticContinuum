# EXP-0012 SO-14 — Prospective Specification: Track C3 (Plastic Phase-Multiplexed Complex Continuum on M5 Pro Metal GPU — Breaking the 25% Overlap Wall & Closing the G2 Causal Loop, I30/I28)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120601..120608` (`n = 8` independent roots on Apple M5 Pro Metal GPU).
- **Discovery Seeds Used:** `220601..220604` (`n = 4`, M5 Pro). Frozen C1/C2 files (`1fad4a1`) remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_c3_plastic_phase_metal.mm`

## Part 1 — Experiment C3A: Breaking the 25% 3-Way Hub-Overlap Wall from `W = 0` (Metal GPU)
- **Setup:** Start from `W = 0` (zero hand-built outer-product weights), learn online over `OVERLAP_25PCT` (25% 3-way shared hub across A, B, I) + 500 quiet ticks on M5 Pro Metal GPU (`N = 1024` & `N = 2048`), comparing `COMPLEX_STDP_DECORR`, `REAL_HEBBIAN_COMPLEX_FIELD`, and `RATE_CODED_PLASTIC` with unpresented decoy `R_decoy`.
- **Preregistered Hypotheses & Falsifiers (`n = 8`):**
  - **`H-C3A.1` (Parity & Stability):** `N = 1024` CPU↔Metal `max_abs_diff < 1e-4`; `8/8` finite; `R_decoy < 1e-3` across all regimes.
  - **`H-C3A.2` (Breaking the 25% Overlap Phase-Locking Wall):** On both `N = 1024` and `N = 2048`, `COMPLEX_STDP_DECORR` severs the hub-to-private bridge (`wPH < 0.05` vs `REAL_HEBBIAN > 0.20`), achieving `|sin(dθ_AB)| >= 0.55`, `priv_cA >= 0.90`, and `POST_cA >= 0.50`, whereas `REAL_HEBBIAN_COMPLEX_FIELD` and `RATE_CODED_PLASTIC` collapse (`|sin(dθ_AB)| < 0.15`).

## Part 2 — Experiment C3B: Embodied Plastic Complex Organism Closing the G2 Causal Loop (`N = 256`, `T = 4,000`, ZERO `u_fac`)
- **Setup:** Continuing `MicrocosmWorld` comparing `PHASE_COMPLEX_ORG` vs `RATE_CODED_ORG` (same `N = 256`, same world, exact same-subspace L2 sham `shamErr < 1e-4`, full transient reset on washout probes).
- **Preregistered Hypotheses & Falsifiers (`n = 8`):**
  - **`H-C3B.1` (L1–L2 Without `u_fac`):** `PHASE_COMPLEX_ORG` achieves `maxWR < 0.05` (zero stuck attractor), `RES > 0.02`, and `RSp >= 0.15`, outperforming `RATE_CODED_ORG` (`RES <= 0.01`, `RSp < 0.05`).
  - **`H-C3B.2` (L3–L4 Unconfounded Causal Loop):** With `shamErr < 1e-4`, `PHASE_COMPLEX_ORG` achieves `CH_I > CH_S`, `WO_I >= 2.0 * WO_S`, and compositional holdout `WHO_I >= 2.0 * WHO_S` after full transient reset, outperforming `RATE_CODED_ORG` on `WHO_I / WHO_S`. Honestly report `BvH` and `QT` trade-offs.
