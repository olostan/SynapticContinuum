# SO-15 Prospective Specification — Track 3B: Embodied Complex-Phase CTC Utility Recovery & Full L3→L4 Causal Mediation

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_track3b_embodied_ctc_mediation.cpp`
- **Target Host & Seed Band:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`122451..122466`, disjoint from discovery `222451..222466`).
- **Output Artifact:** `runs/so15_sealed/track3b_embodied_ctc_mediation_lenobox.json` (with full `per_root` records).

## 1. Scientific Questions & Prospective Hypotheses

1. **`H-3B.1` (Embodied Utility Recovery Under Shared Baseline Motor Drive):**
   - Under two simultaneously overlapping conflicting regimes sharing an executive sheet with **identical baseline motor drive** across arms, `CTC_COMPLEX_PHASE` achieves strictly positive behavioral utility `BvH > 0.0` and exceeds `PHASE_BLIND_CTRL` by `>= +0.15` `BvH`.
2. **`H-3B.2` (Exact-L2 L3 Choice & L4 Weight Specificity):**
   - Under exact-L2 norm-matched phase interventions (`max_norm_err < 1e-12`), `CTC_COMPLEX_PHASE` achieves `CH_I >= 0.75`, `CH_S <= 0.05`, and `WO_I / WO_S >= 50×` (with `WO_I >= 0.20`), whereas `PHASE_BLIND_CTRL` shows `CH_I == 0.0` and `WO_I == 0.0` (eliminating SO-14 C7's unmediated direct-STDP bypass!).
3. **`H-3B.3` (Full L3→L4 Causal Mediation Decomposition):**
   - Comparing `CTC_COMPLEX_PHASE` (`WO_I`) against `YOKED_ACTION_PHASE_DESTROYED` and `PHASE_INTACT_ACTION_CLAMPED` establishes that `>= 90%` of downstream L4 weight divergence `WO_I` is causally mediated through L3 action selection (`WO_I(CTC) >= 10× WO_I(ACTION_CLAMPED)`).

## 2. Falsifiers
- Falsified if `BvH(CTC_COMPLEX_PHASE) <= BvH(PHASE_BLIND_CTRL)` or `max_norm_err >= 1e-9`.
- Falsified if `PHASE_INTACT_ACTION_CLAMPED` accounts for `> 10%` of `WO_I(CTC)`.
