# EXP-0012 SO-07 — Prospective Sealed Holdout Specification (`Track 5: Selective Multidimensional Modulation`, `SO07_SPEC_MOD_CONTEXT.md`)

- **Track:** Track 5 (Selective Multidimensional Modulation — Functional Context/Appraisal Dynamics)
- **Status:** Prospective Freeze Candidate (to be committed **before** executing any sealed holdout root `107001..107008`)
- **Untouched Sealed Holdout Roots:** `107001..107008` (`n = 8`), strictly disjoint from discovery (`17001..17004`) and SO-01..SO-06 roots.
- **Frozen Source & SHA-256:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so07_multidim_mod.cpp`
    - SHA-256: `586d49e26fa182fae4c691c2b6a5f05b8a9d894a4b596b890aaf9203031cd000`
  - Build: `g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -pthread so07_multidim_mod.cpp -o ../exp0012_so07_multidim_mod` on **`lenobox_cpu`** (or `clang++ -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -pthread` on `m5_heavy`)
  - Output: `runs/so07_holdout/so07_mod_context_holdout.json`

---

## Mandatory Audit & Anti-Leak Invariants

1. **No Context Oracle / No Hardcoded Emotion Labels:** `m(t) ∈ R^6` consists of unnamed continuous dimensions evolving endogenously from sensory novelty, coherence, internal prediction error, learning progress, and unsupervised population activity deviations (`P_ctx * (a - a_bar)`) across heterogeneous timescales `[0.32, 0.22, 0.14, 0.08, 0.04, 0.02]`. Zero ground-truth `Ctx-A`/`Ctx-B` labels or phase IDs are ever passed to `m(t)` or `r_i`.
2. **Matched Aggregate Gain & Activity:** Effective selective gain `g_i = clip(exp(h_i + 1.4*(r_i · m - mean(r · m))), 0.35, 2.2)` is normalized by its population mean to match `mean(exp(h_i))` of `SCALAR_HOMEOSTASIS_ONLY`. `CONTEXT_TRANSPLANT` reports `mean_activity_diff = |mean_act(m_A) - mean_act(m_B)|` explicitly.
3. **Fail-Closed JSON Contract:** Complete `per_seed` arrays (`8/8` roots) for all 6 arms + `CONTEXT_TRANSPLANT`, `finite_audit == true` checked at every simulation step, `idle_sw == 0` during the empty rest window, `mean_activity` per arm, `commit_sha`, `wall_s`, and `trajectory_exemplars`.

---

## Prospective Pass Floors & Honest Falsifiers (`107001..107008`, `n = 8`)

### Part A — Competing Context-Dependent Retrieval & Causal Context Transplant
- **Arms:** `DYNAMIC_MULTIDIM_MOD`, `SCALAR_HOMEOSTASIS_ONLY` (`m=0`), `FIXED_HETERO_GAIN`, `FROZEN_CONTEXT` (freeze `m` after acquisition), `SHUFFLED_CONTEXT_M`, `SHUFFLED_RECEPTORS_R`, and `CONTEXT_TRANSPLANT` (identical `W`, `a_hist`, `h`, `r`; cue `X` only).
- **Prospective Pass Floors:**
  1. `DYNAMIC_MULTIDIM_MOD` achieves **both** `ctxA_margin >= +0.05` AND `ctxB_margin >= +0.05` (positive on both competing contexts).
  2. `DYNAMIC_MULTIDIM_MOD` outperforms `SCALAR_HOMEOSTASIS_ONLY`, `FIXED_HETERO_GAIN`, `FROZEN_CONTEXT`, `SHUFFLED_CONTEXT_M`, and `SHUFFLED_RECEPTORS_R` on `min(ctxA_margin, ctxB_margin)`.
  3. `CONTEXT_TRANSPLANT`: `flip_margin >= +0.04` with matched aggregate activity (`mean_activity_diff <= 0.015`).

### Part B — Selective Stability-Plasticity During Regime Shift (`B1 -> C1_new`, `A2 -> C2` untouched)
- **Prospective Pass Floors & Honest Falsifier:**
  1. **Untouched Domain Protection:** `DYNAMIC_MULTIDIM_MOD s2_a2c2 >= +0.25` AND exceeds `SCALAR_HOMEOSTASIS_ONLY` (`s2_a2c2 > SCALAR + 0.08`) and `FIXED_HETERO_GAIN`.
  2. **Predeclared Honest Falsifier (`s2_rev_cutb`):** Discovery (`so07_mod_disc10`) showed `s2_rev_cutb = -0.0013` (vs `SCALAR -0.0065`). `PASS` on full reversal requires `s2_rev_cutb >= +0.02`; if `< +0.02`, Part B is recorded honestly as **`PARTIAL (protection PASS, reversal NULL)`** without retuning.

### Part C — Dormancy/Saturation Recovery & Legitimate Rest
- **Prospective Pass Floors:**
  1. `sat_recovery >= 0.90` (clean return from `1.0` saturation clamp).
  2. `rest_mean_act <= 0.05` with `idle_sw == 0` (legitimate quiet rest without forced firing or runaway mood).
  3. `dorm_recovery > SCALAR_HOMEOSTASIS_ONLY` (endogenous rebound recovery from forced `0.0` dormancy clamp).
