# EXP-0012 SO-07 — Prospective Sealed Holdout Specification (`Track 5 Epoch 2: Sanger-Oja P_ctx`, `SO07_SPEC_MOD_OJA.md`)

- **Track:** Track 5 Epoch 2 (`SO07_MULTIDIM_MOD_OJA` — Unsupervised Sanger-Oja Subspace Adaptation for Context Projection `P_ctx`)
- **Status:** Prospective Freeze Candidate (to be committed **before** executing fresh sealed holdout roots `107101..107108`)
- **Untouched Sealed Holdout Roots:** `107101..107108` (`n = 8`), strictly disjoint from discovery (`17001..17004`), Epoch 1 sealed holdout (`107001..107008`), and SO-01..SO-06 roots.
- **Frozen Source & SHA-256:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so07_multidim_mod_oja.cpp`
    - SHA-256: `2943d0697ee1b1043b108873c4b885e498bdf14cbff8289fb1be9c28083dc2b3`
  - Build: `g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -pthread so07_multidim_mod_oja.cpp -o ../exp0012_so07_multidim_mod_oja` on **`lenobox_cpu`**
  - Output: `runs/so07_holdout/so07_mod_oja_holdout.json`

---

## Mandatory Audit & Anti-Leak Invariants

1. **Unsupervised Sanger-Oja Subspace (`P_ctx`):** `P_ctx ∈ R^{6 × 4096}` adapts online via Sanger's Generalized Hebbian Algorithm (`dp = eta_p * y_d * (x_i - sum_{k<=d} y_k * p_k)`) on population activity deviations `x_i = a_i - a_bar_i` during acquisition (`learn_receptors == true`), with zero context labels or phase IDs.
2. **Strict Aggregate Activity Matching on `CONTEXT_TRANSPLANT`:** Transplanted `m_A` and `m_B` are L2-norm-matched (`target_norm = 0.5*(||m_A|| + ||m_B||)`) and instantaneous aggregate activity is matched (`mean_activity_diff <= 0.005`; discovery `so07_mod_oja_disc2` achieved `0.00012`).
3. **Fail-Closed JSON Contract:** Complete `per_seed` arrays (`8/8` roots) for all 6 arms + `CONTEXT_TRANSPLANT`, `finite_audit == true` at every step, `idle_sw == 0`, `mean_activity` per arm, `commit_sha`, `wall_s`, and `trajectory_exemplars`.

---

## Prospective Pass Floors & Honest Falsifiers (`107101..107108`, `n = 8`)

### Part A — Competing Context-Dependent Retrieval & Causal Context Transplant
- **Prospective Pass Floors:**
  1. `DYNAMIC_MULTIDIM_MOD` achieves **both** `ctxA_margin >= +0.05` AND `ctxB_margin >= +0.05`.
  2. `DYNAMIC_MULTIDIM_MOD` beats all 5 controls (`SCALAR_HOMEOSTASIS_ONLY`, `FIXED_HETERO_GAIN`, `FROZEN_CONTEXT`, `SHUFFLED_CONTEXT_M`, `SHUFFLED_RECEPTORS_R`) on `min(ctxA_margin, ctxB_margin)`.
  3. `CONTEXT_TRANSPLANT`: `flip_margin >= +0.15` at strictly matched aggregate activity (`mean_activity_diff <= 0.005`).

### Part B — Selective Stability-Plasticity During Regime Shift (`B1 -> C1_new`, `A2 -> C2` untouched)
- **Prospective Pass Floors & Honest Falsifier:**
  1. **Untouched Domain Protection:** `DYNAMIC_MULTIDIM_MOD s2_a2c2 >= +0.30` AND exceeds `SCALAR_HOMEOSTASIS_ONLY + 0.10`, `FIXED_HETERO_GAIN`, `FROZEN_CONTEXT`, `SHUFFLED_CONTEXT_M`, and `SHUFFLED_RECEPTORS_R`.
  2. **Predeclared Honest Falsifier (`s2_rev_cutb`):** Discovery (`so07_mod_oja_disc2`) showed `s2_rev_cutb = +0.0098` (vs all 5 controls negative). `PASS` on positive reversal requires `s2_rev_cutb > 0.0` AND `> SCALAR_HOMEOSTASIS_ONLY`; otherwise recorded honestly as `PARTIAL`.

### Part C — Dormancy/Saturation Recovery & Legitimate Rest
- **Prospective Pass Floors:**
  1. `sat_recovery >= 0.90`.
  2. `rest_mean_act <= 0.05` with `idle_sw == 0`.
  3. `dorm_recovery > SCALAR_HOMEOSTASIS_ONLY`.
