# EXP-0012 SO-13 — Prospective Frozen Specification: Continuing Laboratory Organism

- **Status:** **PROSPECTIVELY FROZEN PRIOR TO ALL SEALED RUNS**
- **Charter:** [Issue #73](https://github.com/olostan/SynapticContinuum/issues/73)
- **Branch:** `experiment/exp-0012-so13-laboratory-organism`
- **Source Files Frozen:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc13_organism.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/sc13_baselines.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so13_laboratory_organism.cpp`
- **Disjoint Sealed Seed Allocation (Zero Overlap with Discovery `219xxx` or SO-01..SO-12):**
  - **Primary Cross-Host Sealed Suite (`T = 4,000` ticks, `n = 16` independent roots):**
    - `119101..119108` (`n = 8`) on **M5 Pro** (macOS ARM64, Apple `clang++ -O3 -std=c++20`)
    - `119109..119116` (`n = 8`) on **x299** (Ubuntu Linux x86_64, `g++ 15.2.0 -O3 -std=c++20`)
  - **Long-Horizon Uninterrupted Extension (`T = 16,000` ticks, `n = 8` independent roots):**
    - `119201..119208` (`n = 8`) on **x299** (`g++ 15.2.0 -O3 -std=c++20`)
  - **Separate-OS-Process Save/Restore Verification (`t_mid = 2,000 -> T = 4,000`):**
    - `119101..119104` on **M5 Pro** + `119109..119112` on **x299** (`8` independent roots, two OS processes per root compared against uninterrupted single-process run).
  - **Observatory Trace Side-Effect Check (`trace_check`, ON vs OFF):**
    - `119101` on **M5 Pro** + `119109` on **x299**.

---

## 1. Scientific Hypotheses, Quantitative Floors & Falsifiers

All hypotheses are evaluated on the pooled `n = 16` sealed roots (`119101..119116`, reporting per-host breakdowns and full per-root distributions, including attrition/failures).

### H-S13.1 — Bounded Continuing Ecology & Meaningful Silence (G1 / G6 Precursor)
- **Claim:** `SC13_FULL` operates through an uninterrupted `T = 4,000` (and `T = 16,000` extension) mixed exogenous/quiet lifetime without resets, numerical failure, or hyperactivity.
- **Prospective Pass Criteria:** `16/16` (`100%`) `finite_ok = true`, mean `quiet_frac >= 0.85`, mean `abstain_frac >= 0.90` (meaningful silence), and `ben_vs_haz_gap > 0.0` (history-sensitive approach/avoidance above `RANDOM_DRIFT`).
- **Falsifier:** Any non-finite value, runaway hyperactivity (`quiet_frac < 0.70`), or `ben_vs_haz_gap <= RANDOM_DRIFT`.

### H-S13.2 — Activity-Silent Facilitation (`u_fac`) Enables Endogenous Resumption & Closed-Loop Eligibility (Links 1–2)
- **Claim:** After an exogenous interrupter suppresses active firing during a quiet interval (with ZERO host Boolean and ZERO cue re-presentation), `SC13_FULL` exhibits higher post-interruption target assembly resumption (`resumption_gain`) than `NO_FACILITATION` ($u_{\text{fac}} = 0$).
- **Prospective Pass Criteria:** Pooled `n = 16` `SC13_FULL` `resumption_gain - NO_FACILITATION resumption_gain >= +0.030`, with `SC13_FULL` `resumption_spec > 0.020`.
- **Falsifier:** `SC13_FULL` `resumption_gain <= NO_FACILITATION` or `resumption_spec <= 0.0`.

### H-S13.3 — Selective Native Trajectory Intervention Causally Alters Self-Selected Experience (Link 3)
- **Claim:** At the prospectively specified quiet-interval eligibility condition (`t in [1200, 2800]`, `open_mask != 0`, `quiet_streak >= 3`, `||a_d||_2 > 0.25`, no cherry-picking), energy-preserving selective displacement (`TRAJ_INTERVENE`, `fork_ad_norm_diff < 1e-5`) alters executed engagement choice (`choice_div_interv`) and realized experience (`exp_div_interv`) significantly more than norm-matched orthogonal sham (`SHAM_MATCHED`).
- **Prospective Pass Criteria:** `fork_eligible >= 14/16`, mean `choice_div_interv >= 0.50` AND `choice_div_interv - choice_div_sham >= +0.25`, AND `exp_div_interv > 1.5 * exp_div_sham`.
- **Falsifier:** `fork_eligible < 12/16`, or `choice_div_interv <= choice_div_sham + 0.15`, or `NO_FACILITATION` matches `SC13_FULL`.

### H-S13.4 — Self-Selected Experience + Endogenous State Produce Durable Native & Held-Out Compositional Change (Links 4–5)
- **Claim:** After a `120`-tick frozen-plasticity washout (`washout_resid < 0.05` on all branches), `SC13_FULL` exhibits larger durable valence divergence between `INTACT` and `TRAJ_INTERVENE` than `INTACT` vs `SHAM_MATCHED` on BOTH (a) the common later observation (`durable_val_diff_interv`) and (b) the strictly held-out compositional relational probe (`holdout_val_diff_interv`). Furthermore, removing `u_fac` (`NO_FACILITATION`) or offline silent plasticity (`NO_SILENT_PLAST`) degrades durable change.
- **Prospective Pass Criteria:**
  1. `durable_val_diff_interv >= 2.0 * durable_val_diff_sham` AND `durable_val_diff_interv >= 0.012`.
  2. `holdout_val_diff_interv >= 2.0 * holdout_val_diff_sham` AND `holdout_val_diff_interv >= 0.010`.
  3. `SC13_FULL durable_val_diff_interv >= 3.0 * NO_FACILITATION durable_val_diff_interv`.
  4. `SC13_FULL durable_val_diff_interv > NO_SILENT_PLAST durable_val_diff_interv`.
- **Falsifier:** `durable_val_diff_interv < 1.5 * durable_val_diff_sham`, or `holdout_val_diff_interv < 1.5 * holdout_val_diff_sham`, or `washout_resid >= 0.05` (transient residual leak!).

### H-S13.5 — Honest Comparative & Mechanistic Dissection (No Pre-Decided Winner)
- **Evaluated Without Bias:**
  1. **Yoked Cross-Replay Decomposition:** Report exact `exposure_mediated_val` vs `state_conditioned_val` (and held-out equivalents) to separate pure external exposure from state-conditioned consolidation.
  2. **Reciprocal Predictive Coding (`SC13_FULL` vs `NO_RECIPROCAL`):** Compare both raw durable effect and signal-to-sham specificity honestly; if `NO_RECIPROCAL` matches or beats `SC13_FULL` on any metric (e.g. `ben_vs_haz_gap`), report it as a genuine mechanistic refinement rather than suppressing it.
  3. **Strong Stateful Comparators (`GRU_ONLINE`, `LP_EXPLORER`, `RANDOM_DRIFT`):** Report full parity comparison; `GRU_ONLINE` or `LP_EXPLORER` may legitimately win on ecology or choice metrics.

### H-S13.6 — Instrumentation Non-Interference & Separate-OS-Process Persistence
- **Prospective Pass Criteria:**
  1. `trace_check` (Observatory ON vs OFF) yields `exact_zero_diff = true` (bit-identical `state_digest`) on both M5 Pro and x299.
  2. Separate-OS-process `ckpt_save (0..2000)` -> `ckpt_resume (2000..4000)` yields bit-identical `state_digest`, `total_engagements`, `total_hits`, `mu_val`, and `mu_int` against `ckpt_uninterrupted (0..4000)` on `8/8` tested roots across M5 Pro and x299.

---

## 2. Disclosed Fixed Mechanisms & Scope Boundaries

- **Disclosed Action Port:** 4 bounded channels (`R_act[0..3]`) with leaky evidence integration (`0.82/0.18`), threshold `act_thresh = 0.055`, refractory cooldown `14` ticks, efference-copy habituation (`0.93` decay, `+0.35` on emit), and local physical-outcome eligibility plasticity (`W_da`). Identical integrator/refractory/habituation port is given to `GRU_ONLINE`.
- **What This Experiment Does NOT Claim:** No consciousness, subjective feeling, metaphysical free will, open-world general agency, or linguistic communication. All results are scoped to the closed `64`-d `MicrocosmWorld` continuous-time laboratory environment.
