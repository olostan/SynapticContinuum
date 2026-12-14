# SO-15 Prospective Specification — Wave 3A: Fair Scalar-Context-Gated Rate Baseline vs Complex-Phase CTC Across Disjoint vs Superposed Sheets (Single-Tick Perturbation & Median `WO_I`)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave3a_fair_ctc_superposition.cpp`
- **Target Host & Seed Band:** Lenobox (`12c`, `g++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`123101..123116`, disjoint from discovery `223101..223116`).
- **Output Artifact:** `runs/so15_sealed/wave3a_fair_ctc_superposition_lenobox.json`

## 1. Prospective Hypotheses
1. **`H-W3A.1` (Honest Parity on Disjoint Populations vs Phase Necessity on Superposed Shared Sheet):**
   - On `DISJOINT_POPULATIONS`, `FAIR_RATE_CONTEXT_GATED` matches `CTC_COMPLEX_PHASE` (`BvH >= 0.85` for both, beating `PHASE_BLIND_NO_CTX < 0.10`).
   - On `SUPERPOSED_SHARED_SHEET` (where Regime A & B share the exact same neurons with flat amplitude profile), `CTC_COMPLEX_PHASE` achieves `BvH >= 0.65`, crushing `FAIR_RATE_CONTEXT_GATED` (`< 0.10`).
2. **`H-W3A.2` (Outlier-Free Single-Tick Internal Perturbation & L3→L4 Mediation):**
   - Under a **single-tick internal state perturbation** (zero external input after `t_int`, `max_norm_err < 1e-12`), `CTC_COMPLEX_PHASE` on `SUPERPOSED_SHARED_SHEET` achieves `CH_I >= 0.85`, `CH_S <= 0.05`, **per-root median `WO_Med >= 0.30`** (within `15%` of mean `WO_I`, eliminating Track 3B's `90×` single-root outlier!), `WO_S <= 0.01`, and `WO_I >= 15× WO_Clp` (`>= 93%` L3 action-mediated).
