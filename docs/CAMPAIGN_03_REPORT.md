# SynapticContinuum V4 — Campaign 03 Final Scientific Report

**Issue:** [#103](https://github.com/olostan/SynapticContinuum/issues/103)  
**Branch:** `feat/v4-dev-campaign-03`  
**Roadmap Stage:** Developmental Stage 4 / 5 Exploration — *Endogenous Reciprocal Dynamics, Activity-Silent Traces, and Longitudinal Individual Development* (no automatic gate promotion claimed)  
**Evidence Directory:** [`docs/campaign03_evidence/`](campaign03_evidence/)  
**Decision Journal:** [`docs/CAMPAIGN_03_DECISION_JOURNAL.md`](CAMPAIGN_03_DECISION_JOURNAL.md)  
**Block 1 Report (Preserved):** [`docs/CAMPAIGN_03_BLOCK1_REPORT.md`](CAMPAIGN_03_BLOCK1_REPORT.md)

---

## Executive Summary

Campaign 03 tested a central developmental question:

> **Can internally initiated and sustained processes change what an individual becomes, beyond what its external experiences alone would have produced?**

Across two authorized research blocks—combining an **H0 architectural reconnection audit**, **geometry-matched mechanism ablations**, **true reciprocal activity-silent plasticity (`V4AS v2` / `V4C2 schema=5`)**, an **uninterrupted 95-minute (1.58-hour) continuous real-`EG2` living individual (`L0_LIVING_REF`)**, a **9-arm counterfactual twin, double-dissociation transplant, and modulation causal suite on unseen new experiences**, an **8-way open-history epistemic discrepancy assay**, and an **observer-only `I50` semantic microscope appraisal on `m5`**—we obtained four primary findings and four honest falsifications / limitations:

### Confirmed Findings
1. **H0 Reconnection (Block 1):** Existing `continuum_v4` associative machinery (`A1`, `A3`, `RendezvousIndex`, endogenous `P1`) was not absent—it was starved by `DevWorldC02` ingress bypass, same-watermark `P1` gating, and `REVISION_TARGET` slot eviction. Reconnecting it (preserving strict separation of internal causal ordering from `public_release_seq` watermarks) revived `A1`/`A3`/endogenous `P1` from `0` to hundreds–thousands of hits and raised alternative branching `5×–12×` with `0` prospective leaks across 40 CUDA runs.
2. **Live Reciprocal Plasticity Stabilizes Trajectories & Drives Dormancy/Reactivation (`L0` vs `L1`):** Upgrading `ActivitySilentTrace` so live cross-trajectory `RendezvousIndex` collisions and living `IMAGINED` encounters directly write bounded updates to `W_endo_` produced an unexpected emergent effect: rather than merely increasing activity, reciprocal `W_endo_` **suppressed runaway rendezvous collisions by `75×`** (`L0`: `1.1%` vs `L1`: `96.7%` of imagined steps at `t=15m`) and increased trajectory persistence (`>=30s`) and dormancy-reactivation (`>=60s` gap) **`6.6×`** (`58.7%` vs `8.9%` at `t=15m`). Over its full 95-minute uninterrupted life, `L0_LIVING_REF` exhibited `59.45%` cross-chapter recall, `p90` anchor age of `356.5` steps (~50.5 min), `120/240` (`50.0%`) dormant-reactivated trajectories, and a maximum single-trajectory span of **`5,441.4s` (90.7 min)**—with `0` leaks and `0` non-finite rejects.
3. **Regime-Specific Engagement, Legitimate Quiescence, and Scope Protection:** Across 9 non-repeating chapters and 7 embedded 4.5-minute genuine silence windows (`Q1`–`Q7`), `L0_LIVING_REF` remained quiet after routine (`Q1`: `1.6%` tension sweep rate; `Q5`: `3.0%`; `Q7`: `2.6%`), surged during unresolved forks (`CH02`: `17.1%`), fork resolution (`CH03_POST_Q2_RESOLVE`: `221.5` endo encounters/1k imag), 2-hop bridges (`CH03_BRIDGES_HOP2`: `38.9%` sweeps; `Q3`: `5.6%`), epistemic diversity (`CH05`: `63.2%` sweeps, `505.1` endo/1k, re-ignited `alt/1k = 34.72`, **`1,411` live scope/domain rejections**), and fictional/depicted scope contrasts (`CH07`: **`3,657` live scope/domain rejections**, `537.9` endo/1k, `alt/1k = 37.98`).
4. **Causal Double-Dissociation on Acquisition of Unseen New Experiences (`holdout_relation`):** On 64 unseen related chapters, `L0` active (`SEL_ERR = 0.2701`) outperformed `L1` inhibited (`0.3250`), frozen AST (`0.2891`), and sham AST (`0.2742`, which exploded collisions `2.56×` and chaotic branching `15.8×`). **Transplanting `L0`'s `ActivitySilentTrace` into `L1`'s body (`CF6`) rescued `L1`** (`SEL_ERR: 0.3250 -> 0.2668`, `P2_ERR: 0.1979 -> 0.1918`, collisions down `3.35×`), whereas **transplanting `L1`'s inhibited AST into `L0` (`CF5`) severely degraded `L0`** (`SEL_ERR: 0.2701 -> 0.4265`).

### Honest Falsifications & Open Gaps
1. **Hopfield Rejected for Core Integration (PI Challenge #3):** Online prefix-centered Hopfield on real `EG2` holdout disambiguation (`centered_hopfield_eg2_check.json`) worsened error at sharper temperatures (`beta=8: 0.1256`, `beta=16: 0.1452` vs ridge `0.1181`) and matched ridge at `beta=4` (`0.1178`). Frozen `EG2` lacks compositional causal disambiguation axes; Hopfield was **not** integrated into the live engine.
2. **Geometry-Only Contradiction Detection Falsified (PI Challenge #4):** In an 8-way open-history assay on real `EG2` with zero episode-index oracle (`epistemic_multiway_assay.json`), pure embedding geometry **failed** to separate `genuine_contradiction` from `corroboration` (`AUROC = 0.4062` / `0.6406`) and `elaboration` (`0.3438` / `0.7188`). Provenance/scope/time-domain guards cleanly excluded `different_time`, `reported_claim`, and `depicted_media` (`AUROC = 1.0000` each; pooled `AUROC`: `0.6094 -> 0.8036`). Geometry flags *same-topic reconsideration candidates*, not epistemic contradiction.
3. **Modulation (`M6`) Is Decoupled & Content-Blind (Owner/PI Inquiry):** Code audit and live `mod_m` inspection showed `ActivitySilentTrace` does not read/write `M6`, and `M6`'s 6D scalar vector was virtually identical in `Q1_POST_ROUTINE` vs `Q2_POST_UNRESOLVED_FORKS`. Causally, `CF_MOD_SHUFFLED` severely degraded selection (`0.2701 -> 0.3916`), proving `M6` has dynamical leverage, while `CF_MOD_FIXED` slightly edged normal `M6` on `SEL_ERR` (`0.2521` vs `0.2701`) with `30%` fewer endogenous encounters.
4. **`I50` Feedback Modulation Not Ready (`i50_observer_appraisal_t40m.json`):** Observer-only `Qwen3.5-9B-MLX-4bit` on `m5` scored sham-shuffled anchors slightly *higher* than real native projections (`real = 0.3667` vs `sham = 0.4625`, `Δ = -0.0958`) because deep endogenous vectors sit in a superposed subspace (`centered_cos ≈ 0.05–0.07` to individual past sentences). We therefore **withheld** live LLM feedback modulation.

---

## 1. Block 2 Integrity & Reciprocal Plasticity Verification

All PI-identified persistence and causal-integrity issues were resolved and verified before launching the longitudinal study:

- **True Reciprocal Plasticity (`runtime/activity_silent_trace.{hpp,cpp}`, `runtime/continuum_engine.cpp`):** Live cross-trajectory `RendezvousIndex` collisions (`rdv_cross_traj_collisions`) and non-`OWN` living `IMAGINED` encounters directly call `observe_endogenous_encounter(...)`, rejecting near-identical self-echoes (`cos > 0.985`) and writing bounded, provenance-capped updates into `W_endo_` (`ast_endo_encounters`). Repeated imagination never earns external evidence credit.
- **Complete Persistence (`V4C2 schema_version = 5`, `runtime/checkpoint_store.{hpp,cpp}`):** Full `ActivitySilentTrace` state (centering stats, `W_obs_`, `W_endo_`, cue ring, cursor, RNG, scheduling timestamps, scope/domain state, stats) is serialized and restored; `--transplant-ast-from DIR` enables exact counterfactual twin state transplants.
- **Cadence-Invariant Decay & Scope/Domain Guards:** `last_decay_ms` updates on every evaluation (`cad_diff = 0.0e+00` for `8×500ms` vs `1×4000ms`), post-restore continued behavior is bit-exact (`cont_diff = 0.0e+00`), and `query_continuation(...)` enforces `DEPICTED`/`FICTIONAL` vs `DIRECT_OBSERVED` and time-domain isolation (`ast_scope_domain_rejects`).
- **ThreadSanitizer Verification:** `apps/v4_test_c03_foundations.cpp` passed 100% under `-fsanitize=thread` with **`0` TSan warnings**.

---

## 2. Longitudinal Study: 95-Minute Uninterrupted Living Individual (`L0_LIVING_REF`)

### Separate Accounting (Wall-Clock, Simulation, External Release, Internal Work)

| Dimension | `L0_LIVING_REF` (`x299 cuda:0`, uninterrupted) | `L1_DIVERGENT_INHIBIT` (`x299 cuda:1`, parallel twin) |
|---|---:|---:|
| Wall-clock lifetime | **95m 01s** (`18:28:41` → `20:03:42` PST) | 22m 01s (`18:28:40` → `18:50:41` PST) |
| Simulation time (`sim_ms`) | `5,699,767 ms` (`95.00 min`) | `1,319,662 ms` (`21.99 min`) |
| World stream & pacing | `v4_world_dev_c03_long_eg2` (`train_dev`), `8,500 ms/step` | Identical (`seed = 301`) |
| External observations ingested | `447` (`0` during silence windows) | `121` (`0` during silence windows) |
| Internal imagined emitted | `231,121` (`37,915` GPU batches) | `132,471` (`23,965` GPU batches) |
| Alternative branches (`alt / 1k imag`) | `755` (`3.27 / 1k`) | `9,420` (`71.11 / 1k`) |
| `rdv_cross_traj_collisions` | `13,269` (`5.7%` of imag) | `127,875` (`96.5%` of imag) |
| `ast_endo_encounters` | `16,767` (`72.55 / 1k`) | `0` (inhibited) |
| `ast_tension_sweeps` / `quiet_skips` | `1,859` / `10,680` | `0` / `0` |
| `ast_scope_domain_rejects` / `p1_scope_rejected` | `5,412` / `2,812` | `0` / `0` |
| Final `W_obs` / `W_endo` Frob norm | `2.5837` / `2.6027` | `2.7045` / `0.0000` |
| Prospective clean / `leaked_rejected` / `nonfinite` | `582` / **`0`** / **`0`** | `147` / **`0`** / **`0`** |
| Native acquired revisions / relations | `78` / `78` (`5` sources tracked) | `16` / `16` |
| Cold recalls / `A3` bridges / `RDV` centers | `151,778` / `5,808` / `186` | `61,862` / `5,278` / `256` |

### Chapter-by-Chapter & Silence-Window Trajectory (`L0_LIVING_REF_95m_summary.json`)

| Chapter / Silence Window | Type | `d_obs` | `d_imag` | `alt/1k` | `endo/1k` | Sweep % | `scope_rej` | `end W_endo` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `CH01_ROUTINE_BASE` | Active | 62 | 126,643 | 0.40 | 12.24 | 2.1% | 0 | 2.160 |
| `Q1_POST_ROUTINE` | **Silence** | 0 | 10,648 | 0.00 | 21.13 | **1.6%** | 0 | 2.008 |
| `CH02_COMPETING_FORKS` | Active | 56 | 13,703 | 0.00 | 48.60 | 17.1% | 0 | 2.961 |
| `Q2_POST_UNRESOLVED_FORKS` | **Silence** | 1 | 6,647 | 0.00 | 21.06 | 2.7% | 0 | 2.547 |
| `CH03_POST_Q2_RESOLVE` | Active | 6 | 1,386 | 0.00 | 221.50 | 30.7% | 0 | 2.481 |
| `CH03_BRIDGES_HOP1` | Active | 18 | 3,249 | 0.00 | 84.64 | 23.1% | 0 | 2.744 |
| `CH03_BUFFER` | Active | 18 | 3,069 | 0.00 | 115.02 | 23.4% | 0 | 2.812 |
| `CH03_BRIDGES_HOP2` | Active | 11 | 1,803 | 0.00 | 58.79 | 38.9% | 0 | 3.163 |
| `Q3_POST_BRIDGES` | **Silence** | 1 | 5,338 | 0.00 | 43.09 | 5.6% | 0 | 2.719 |
| `CH04_BRIDGE_PROBES_EARLY` | Active | 5 | 862 | 0.00 | 59.17 | 38.8% | 0 | 3.008 |
| `CH05_EPISTEMIC_DIVERSITY` | Active | 72 | 10,915 | **34.72** | **505.09** | **63.2%** | **1,411** | 2.279 |
| `Q4_POST_EPISTEMIC` | **Silence** | 1 | 4,874 | 0.00 | 49.45 | 3.8% | 77 | 2.383 |
| `CH06_ROUTINE_RECOVERY` | Active | 48 | 7,178 | 0.00 | 77.60 | 12.6% | 112 | 2.713 |
| `Q5_POST_RECOVERY` | **Silence** | 0 | 3,805 | 0.00 | 33.64 | **3.0%** | 60 | 2.513 |
| `CH07_SCOPE_GUARD` | Active | 64 | ~10,000 | **37.98** | **537.92** | 30.2% | **3,657** | 2.434 |
| `Q6_POST_SCOPE` | **Silence** | 1 | 4,827 | **0.83** | 88.67 | 5.1% | 78 | 2.448 |
| `CH08_DELAYED_CALLBACKS` | Active | 22 | 3,235 | 0.00 | 140.96 | 15.7% | 5 | 2.478 |
| `CH08_CONVERGENCE` | Active | 16 | 2,350 | 0.00 | 94.04 | 35.3% | 0 | 2.896 |
| `Q7_LATE_LIFE` | **Silence** | 0 | 4,814 | 0.00 | 42.58 | **2.6%** | 0 | 2.608 |
| `CH09_PREDAWN_CALM` | Active | 43 | 6,144 | 0.00 | 87.40 | 8.9% | 0 | 2.609 |

### Exact-Ledger Prefix-Only Microscope (`L0_LIVING_REF_95m_microscope.json`)

- `768` samples analyzed (`546` native `IMAGINED`, `181` during pure silence; strictly `seq <= current_step`, zero future leakage).
- **`cross_chapter_recall_rate = 59.45%`** (`mean_anchor_age = 120.6` steps ≈ 17 min; `p90_anchor_age = 356.5` steps ≈ **50.5 min**).
- **`persistent_trajs_ge_30s = 120 / 240` (`50.0%`)**, **`dormant_reactivated_trajs_ge_60s_gap = 120 / 240` (`50.0%`)**, **`max_traj_span_sec = 5,441.4s` (90.7 min)**.

---

## 3. Counterfactual Twin, Double-Dissociation Transplant & Modulation Suite

All 9 arms ran on `x299 cuda:1` from actual live `V4C2 schema=5` checkpoints over the **64 unseen `holdout_relation` chapters** (`110s` each, `1,500 ms/step`, `0` prospective leaks, `0` non-finite rejects; [`cf_suite_b2_summary.json`](campaign03_evidence/cf_suite_b2_summary.json)):

| Arm | Source / Intervention | `IMAG` | `ALT/1k` | `RDV_COL` | `ENDO` | `W_ENDO` | `SEL_ERR` | `P2_ERR` | `P1_ERR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CF1_L0_ACTIVE` | `L0` active continuation | 18,944 | 5.54 | 6,139 | 12,200 | 2.041 | **0.2701** | 0.1957 | 0.3800 |
| `CF2_L0_INHIBIT_PROP` | `L0` + `--inhibit-endogenous-prop` | 18,905 | 1.96 | 803 | 445 | 1.979 | 0.2720 | 0.1968 | **0.3757** |
| `CF3_L0_FREEZE_AST` | `L0` + `--c03-activity-silent-inhibit` | 18,898 | 1.96 | 623 | 445 | 1.979 | 0.2891 | 0.2007 | 0.3967 |
| `CF4_L0_SHAM_AST` | `L0` + `--c03-activity-silent-sham` | 17,380 | 87.46 | 15,721 | 26,441 | 1.833 | 0.2742 | 0.1967 | 0.4288 |
| **`CF5_TRANSPLANT_L1_TO_L0`** | **`L0` body + `L1` AST** | 17,184 | 36.55 | 11,357 | 19,880 | 2.000 | **0.4265** | 0.1941 | 0.5559 |
| **`CF6_TRANSPLANT_L0_TO_L1`** | **`L1` body + `L0` AST** | 16,959 | 11.73 | **4,557** | 8,795 | 1.803 | **0.2668** | **0.1918** | 0.4585 |
| `CF7_L1_NATIVE_INHIBIT` | `L1` native (`W_endo_=0`) | 15,990 | 20.14 | 15,280 | 0 | 0.000 | 0.3250 | 0.1979 | 0.3869 |
| `CF_MOD_FIXED` | `L0` + `--mod-mode fixed` | 18,895 | 5.13 | 4,519 | 8,523 | 2.017 | **0.2521** | 0.1951 | 0.3966 |
| `CF_MOD_SHUFFLED` | `L0` + `--mod-mode shuffled` | 18,803 | 7.55 | 6,491 | 12,405 | 2.245 | **0.3916** | 0.1979 | 0.4714 |

**Operational note (transparently reported):** Because `L0_LIVING_REF`'s default `--ckpt-burst-mb 64` throttled subsequent auto-saves after `t=3m` (`57 MB`), `L0`'s checkpoint used in `CF1–CF6` came from `t=3m` (when `L0` already had `ast_w_endo_frob > 1.1` from live reciprocal encounters), while `L1`'s came from `t=6m` (`W_endo_=0`). Even after only 3–6 minutes of divergent history, the double-dissociation transplant (`CF5` vs `CF6`) produced a **`0.1597` `SEL_ERR` swing** (`0.4265` vs `0.2668`) on unseen new experiences. Future longitudinal runs should pass `--ckpt-burst-mb 256` to capture mid/late-life snapshots cleanly.

---

## 4. Independent Scientific Diagnosis: What to Investigate Next (Campaign 04)

Based on Campaign 03's combined successes and falsifications, four high-leverage research directions stand out:

1. **Content-Conditioned, Reciprocally Coupled Modulation (Addressing the Owner/PI Challenge):**
   - Replace/extend content-blind 6D scalar `M6` with a **distributed, slowly-evolving modulatory field** that *reads* unresolved tension/discrepancy from `ActivitySilentTrace` and *biases* content-specific associative accessibility, trajectory persistence, and plasticity gain (so unresolved concerns selectively prime relevant dormant associations rather than acting as a global volume knob).
2. **Learned Causal & Polarity Representations Beyond Frozen `EG2`:**
   - Both PI Challenge #3 (Hopfield disambiguation) and PI Challenge #4 (contradiction vs corroboration/elaboration) hit the same ceiling: frozen `EG2` clusters by topic surface rather than causal branch or epistemic polarity. Investigate lightweight online contrastive / causal-outcome representation learning (`RepH1` evolution) grounded in prospective prediction errors.
3. **Trajectory-Level / Perturbation-Based Semantic Microscopy (Prerequisite for `I50`):**
   - Single-vector nearest-sentence projection failed sham controls (`real - sham = -0.0958`) because deep endogenous states live in a superposed subspace (`centered_cos ≈ 0.06`). Before testing sparse `I50` appraisal feedback, build a **causal-readout microscope** (mapping what a trajectory *predicts* or *primes* via `W_obs`/`W_endo` rollouts) and require it to beat sham controls and correlate with prospective outcomes.
4. **Adaptive Context Allocation Without Fixed Priority Slots:**
   - Replace Campaign 03's initial H0 slot-protection heuristic with learned, modulation-sensitive context competition so associative, epistemic, and episodic candidates compete dynamically by significance rather than static reservation.
