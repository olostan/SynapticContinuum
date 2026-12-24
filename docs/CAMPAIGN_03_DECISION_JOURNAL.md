# Campaign 03 — Autonomous Scientific Decision Journal

**Campaign:** V4 Developmental Campaign 03 (Issue `#103`)  
**Branch:** `feat/v4-dev-campaign-03`  
**Role:** Independent Autonomous Scientific Co-Investigator  
**Scope:** Records every major hypothesis revision, architectural pivot, falsification, PI challenge response, and live developmental observation across Block 1 and Block 2.

---

## Decision 1 — H0 Before H1: Challenging Our Own Architectural Diagnosis (Block 1)

- **Initial hypothesis:** `continuum_v4` lacked endogenous branching, associative recall, and endogenous `P1` dynamics, requiring immediate new mechanisms.
- **PI challenge & code audit:** `continuum_engine.cpp` already contained `A3` nomination, `A2` pulses, and `IMAGINED` `RendezvousIndex` visits — they were *starved/disconnected* in `DevWorldC02` ingress, blocked by same-watermark `P1` gating (`context_builder.cpp:1255`), and evicted by `REVISION_TARGET`s in `pick_gen2_slot()`.
- **Decision:** Run an explicit **H0 Reconnection** ablation before introducing any H1 mechanism, keeping internal causal ordering (`origin_seq`) strictly independent of external evidence-release watermarks (`public_release_seq`).
- **Outcome:** Confirmed massive H0 starvation across 40 dual-GPU CUDA runs (`0` leaks): reconnecting ingress + endogenous `P1` + slot protection revived `A1` (`0 -> 1,134–4,794`), `A3` (`0 -> 398–986`), endogenous `P1` (`0 -> 174–633`), and alternative branching (`5×–12×`).

---

## Decision 2 — Rejecting Premature Hopfield Integration (PI Challenge #3)

- **Block 1 evidence:** `P2_EBM_HOPFIELD` beat single-point ridge on `ForkBestK` across synthetic and `REAL_EG2` fixtures, spontaneously finding `2.00–2.12` attractors on synthetic bimodal forks. However, on `REAL_EG2`, it did **not** beat single-point ridge on `ForkTop1` or `Disambig`.
- **Block 2 diagnostic (`centered_hopfield_eg2_check.json`):** Tested whether online prefix-centering rescued Hopfield on `REAL_EG2` holdout disambiguation.
  - Single-point ridge: `0.11807`
  - Raw Hopfield (`beta=12`): `0.11764`
  - Centered Hopfield (`beta=4`): `0.11778`
  - Centered Hopfield (`beta=8, 16`): `0.12555`, `0.14522` (**worse** — sharper attention overfits to nearest training topic surface rather than compositional causal disambiguation!).
- **Decision:** **Do NOT integrate `P2_EBM_HOPFIELD` into the core live engine** on the basis of synthetic best-of-K alone. Preserve non-averaging multi-hypothesis dynamics as an open objective requiring learned causal representation axes beyond frozen `EG2`.

---

## Decision 3 — Upgrading `ActivitySilentTrace` to True Reciprocal Plasticity & Full Persistence (PI Challenge #1 & Integrity)

- **PI critique:** Block 1's `ActivitySilentTrace` only derived `W_endo` from $W_{\text{obs}}^2$ during periodic tension checks; actual living trajectories and rendezvous collisions did not directly write to `W_endo`. Also identified incomplete checkpointing, cadence-dependent habituation decay, and unconditional `scope_compatible=1` bypass.
- **Decision:** Upgraded `ActivitySilentTrace` (`V4AS v2`) and `V4C2` checkpoints (`schema_version = 5`):
  - Wired live cross-trajectory `RendezvousIndex` collisions (`rdv_cross_traj_collisions`) and non-`OWN` living `IMAGINED` encounters directly into `observe_endogenous_encounter(...)` with self-echo rejection (`cos > 0.985`) and bounded provenance-capped updates.
  - Fixed cadence-invariant decay (`last_decay_ms` updated on every check; verified `cad_diff = 0.0e+00` under TSan).
  - Enforced strict scope (`DEPICTED`/`FICTIONAL` vs `DIRECT_OBSERVED`) and time-domain guards on readout (`ast_scope_domain_rejects`).
  - Serialized full behavioral state (ring, cursor, RNG, scheduling, stats) and verified bit-exact continued post-restore behavior (`cont_diff = 0.0e+00` under TSan, `0` warnings).
  - Added `--transplant-ast-from DIR` for counterfactual twin state transplants.

---

## Decision 4 — Honest Falsification of Geometry-Only Contradiction Detection (PI Challenge #4)

- **Experiment (`epistemic_multiway_assay.json`):** Built an 8-way open-history epistemic discrepancy assay on real `EG2` (`CH05_EPISTEMIC_DIVERSITY`: `corroboration`, `elaboration`, `different_referent`, `different_time`, `reported_claim`, `depicted_media`, `genuine_contradiction`, `topic_shift`) with **zero episode-index oracle** (each item retrieves its own nearest prior neighbor from open history).
- **Result:**
  - Open-history retrieval succeeded (`1.00` same-episode match for corroboration/elaboration/reported/contradiction).
  - **Pure `EG2` geometry FAILED** to separate `genuine_contradiction` from `corroboration` (`AUROC = 0.4062` / `0.6406`) and `elaboration` (`0.3438` / `0.7188`).
  - **Provenance/scope/time-domain guards succeeded cleanly** against non-contradictory scope/time distractors (`different_time`, `reported_claim`, `depicted_media` all `AUROC = 1.0000`; pooled `AUROC`: `0.6094 -> 0.8036`).
- **Decision:** Permanently downgrade geometric topic-anchored discrepancy from "contradiction detection" to **"same-topic reconsideration candidate"**. True contradiction vs corroboration requires prospective causal falsification or explicit relational/polarity mechanisms.

---

## Decision 5 — Protecting a 95-Minute Uninterrupted Living Individual (`L0_LIVING_REF`) & Discovering Reciprocal Stabilization Live

- **Design:** Constructed a non-repeating 1,024-item real-`EG2` stream (`v4_world_dev_c03_long_eg2`, `960` continuous `train_dev` + `64` unseen `holdout_relation` acquisition chapters, `7` embedded genuine 4.5-min silence windows `Q1`–`Q7`). Launched `L0_LIVING_REF` (95 min uninterrupted on `x299 cuda:0`) alongside a 22-min matched AST-inhibited twin `L1_DIVERGENT_INHIBIT` on `cuda:1`.
- **Unexpected live discovery (`t = 14.6 min`):**
  - Rather than merely generating more activity, reciprocal `W_endo_` **suppressed runaway rendezvous collisions by `75×`** (`L0`: `1,479` collisions = `1.1%` of imag vs `L1`: `110,609` = `96.7%` of imag) and turned ephemeral colliding trajectories into **long-lived, dormant-and-reactivating internal processes**:
    - `L0`: `27/46` (`58.7%`) trajectories persistent `>= 30s`, `26/46` (`56.5%`) dormant-reactivated (`>= 60s` gap) at `t=15m`; growing to `54/62` (`87.1%`) with `33.3%` cross-chapter recall and `max_traj_span = 2,296s` (`38.3 min`) by `t=40m`.
    - `L1`: only `4/45` (`8.9%`) persistent / dormant-reactivated at `t=15m`.
  - **Regime-sensitive quiescence vs engagement:** `Q1_POST_ROUTINE` silence stayed `98.4%` quiet (`1.6%` tension sweep rate); `CH02_COMPETING_FORKS` surged `10.7×` (`17.1%`); `CH03_POST_Q2_RESOLVE` surged to `221.5` endo encounters/1k imag (`30.7%` sweep rate); `CH03_BRIDGES_HOP2` peaked at `38.9%` (`W_endo` Frob `3.163`); and `Q3_POST_BRIDGES` silence remained `5×` more active (`8.0%`) than `Q1`.

---

## Decision 6 — Counterfactual Double-Dissociation Transplant on Unseen New Experiences (`cf_suite_b2_summary.json`)

- **Question:** Does prior endogenous activity causally change an individual's ability to acquire **new related experiences** (`holdout_relation`)?
- **Result (`7` arms + `2` modulation arms, `0` leaks):**
  - `CF1_L0_ACTIVE` (`SEL_ERR = 0.2701`) beat `CF7_L1_NATIVE_INHIBIT` (`0.3250`), `CF3_L0_FREEZE_AST` (`0.2891`), and `CF4_L0_SHAM_AST` (`0.2742`, which exploded collisions `2.56×` and chaotic branching `15.8×`).
  - **Double-dissociation transplant:**
    - `CF6_TRANSPLANT_L0_TO_L1` (`L1` body + `L0` AST) **rescued `L1`**: `SEL_ERR: 0.3250 -> 0.2668`, `P2_ERR: 0.1979 -> 0.1918` (best of all arms), collisions down `3.35×`.
    - `CF5_TRANSPLANT_L1_TO_L0` (`L0` body + `L1` AST) **broke `L0`**: `SEL_ERR: 0.2701 -> 0.4265`, `P1_ERR: 0.3800 -> 0.5559`, collisions nearly doubled.
- **Conclusion:** Acquired activity-silent reciprocal state (`W_endo_`) is both **necessary and transferable** for improved acquisition of new related experiences.

---

## Decision 7 — Honest Diagnosis of Modulation Decoupling (Owner/PI Inquiry)

- **Observation:** Code audit of `modulation_alloc.cpp` + live `mod_m` telemetry from `L0_LIVING_REF` revealed that `ActivitySilentTrace` is currently decoupled from `M6 ModulationController`, and `M6`'s 6D `mod_m` vector is content-blind (virtually identical in `Q1_POST_ROUTINE` vs `Q2_POST_UNRESOLVED_FORKS`).
- **Causal probe (`CF_MOD_FIXED`, `CF_MOD_SHUFFLED`):**
  - Scrambling `M6` (`CF_MOD_SHUFFLED`) severely degraded policy selection (`0.2701 -> 0.3916`), proving `M6` has real dynamical leverage.
  - Freezing `M6` (`CF_MOD_FIXED`) slightly outperformed normal `M6` on `SEL_ERR` (`0.2521` vs `0.2701`) while reducing endogenous encounters by `30%` (`12,200 -> 8,523`).
- **Decision:** Do not hack scalar `M6` mid-campaign; frame **content-conditioned, reciprocally coupled modulation** (coupling distributed modulatory fields to associative accessibility, persistence, and plasticity) as a primary Campaign 04 research frontier.

---

## Decision 8 — Holding Back `I50` Feedback Modulation After Observer-Only Sham Failure (`i50_observer_appraisal_t40m.json`)

- **Experiment:** Ran observer-only `Qwen3.5-9B-MLX-4bit` on `m5` over 12 real moments from `L0_LIVING_REF` vs 12 sham-shuffled controls (`real = 0.3667` vs `sham = 0.4625`, `0` paired prospective errors).
- **PI Review B5 correction:** The original pilot sampled sham anchors across later moments and carried foreign cosine/age metadata, so `zero_future_leakage: true` was invalid for that pilot. We preserve the pilot as **inconclusive/negative** without claiming superposition as the demonstrated cause, fixed `c03_i50_observer_appraisal.py` + `c03_exact_microscope.py` to sample sham anchors strictly within each sample's own prefix, and keep `I50` feedback withheld.

---

## Decision 9 — Bounded Corrective Closeout After PI Review of `396c3e7`

- **B1 (Context isolation):** Upgraded `ActivitySilentTrace` to `V4AS v3` isolated `ContextBank`s keyed by `(scope_bucket(scope_kind), time_domain_id)` so `DIRECT_OBSERVED`, `REPORTED_CLAIM`, `DEPICTED/FICTIONAL`, `RECORDING_ARCHIVE`, and `OTHER` never share `mu32`, `W_obs`, `W_endo`, or consolidation sweeps. Verified `direct_diff = 0.0e+00` on `direct -> depicted/reported/archive -> direct` under TSan (`0` warnings).
- **B2 (Exact-watermark microscope reanalysis):** Reanalyzed preserved `L0_LIVING_REF` logs using actual `max_public_release_seq`, explicit `role == "IMAGINED"`, and `z_256` alternative vectors (`5` alt vectors present, `mean_alt_branch_centered_div = 0.3439`). Relabeled sparse-sample metrics accurately (`old_chapter_nearest_anchor_rate = 52.75%` with `median cos = 0.1121`, `sampled_traj_reappearance_ge_60s_gap = 120/240` distinct from `13` runtime `dormant_revivals`, `max_sampled_traj_span_sec = 5,441.4s`).
- **B3 (Transplant downgrade & fail-closed guard):** Relabeled `CF1–CF7` honestly as an exploratory **whole-AST transplant sensitivity pilot** (noting `t≈3m` vs `t≈6m` donor mismatch, differing prospective cohorts, and baseline-subtracted post-fork deltas). Hardened `--transplant-ast-from` to fail closed on absent/corrupt payloads or donor release watermark > recipient watermark.
- **B4 (Accurate feedback counter labeling):** Documented `rdv_cross_traj_collisions` accurately as other-trajectory Rendezvous shortlist hits triggering own-transition feedback writes (distinguishing trigger vs content contribution and reporting both `74.8×` count and `91.2×` normalized-rate ratios).
- **B5 (Runtime epistemic quarantine):** Quarantined raw cosine-threshold `RevisionKind::CONTRADICT` emission and trust updates in `runtime/continuum_engine_acq.cpp`; historical `78` revisions in `L0_LIVING_REF` are reclassified as unvalidated geometric reconsideration candidates.
- **Methodology:** Updated `RESEARCH_METHOD.md` with the enduring developmental iteration directive (**run → observe → analyze → rethink → improve → run again**).
- **R1 & R2 (Final PI re-review blockers):** Added `time_domain_id` and `scope_kind` to `TrackObsSnap` and two-endpoint mixed-bank rejection in `observe_transition` / `observe_endogenous_encounter` (`r1_two_end_diff = 0.0e+00` under TSan). Bumped outer checkpoint `schema_version` to `6u` and made `apply_restored_payload` fail closed on normal restore/fork/transplant for missing, corrupt, or historical `V4AS v2` payloads. Explicitly distinguished historical `V4AS v2` longitudinal evidence from corrected `V4AS v3` / `schema=6` runtime behavior.
