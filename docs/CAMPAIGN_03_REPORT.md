# SynapticContinuum V4 — Campaign 03 Final Scientific Report

> **Path relocation notice (2026-12-24):** `experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/` was relocated to repository-root [`v4/`](../v4/). Historical paths in this report are preserved intact.

**Issue:** [#103](https://github.com/olostan/SynapticContinuum/issues/103)  
**Branch:** `feat/v4-dev-campaign-03`  
**Roadmap Stage:** Developmental Stage 4 / 5 Exploration — *Endogenous Reciprocal Dynamics, Activity-Silent Traces, and Longitudinal Individual Development* (exploratory; no automatic gate promotion claimed)  
**Evidence Directory:** [`docs/campaign03_evidence/`](campaign03_evidence/)  
**Decision Journal:** [`docs/CAMPAIGN_03_DECISION_JOURNAL.md`](CAMPAIGN_03_DECISION_JOURNAL.md)  
**Block 1 Report (Preserved):** [`docs/CAMPAIGN_03_BLOCK1_REPORT.md`](CAMPAIGN_03_BLOCK1_REPORT.md)

---

## Executive Summary

Campaign 03 investigated whether internally initiated and sustained processes can causally alter the trajectory and future dynamics of an integrated Continuum beyond external experiences alone. Following PI review of commit `396c3e7`, this closeout report reconciles all metrics, scopes exploratory vs. confirmed claims, preserves the uninterrupted 95-minute reference lifetime and all negative data intact, and documents the bounded integrity fixes applied prior to merge.

### Confirmed / Supported Findings
1. **H0 Reconnection (Block 1):** Existing `continuum_v4` associative machinery (`A1`, `A3`, `RendezvousIndex`, endogenous `P1`) was starved by `DevWorldC02` ingress bypass, same-watermark `P1` gating, and `REVISION_TARGET` slot eviction. Reconnecting it (preserving separation of internal causal ordering from `public_release_seq` watermarks) revived `A1`/`A3`/endogenous `P1` from `0` to hundreds–thousands of hits and raised alternative branching `5×–12×` across 40 CUDA runs (`leaked_rejected == 0` counter).
2. **Reciprocal Feedback Materially Reorganizes Internal Dynamics (`L0` vs `L1`):** Writing bounded own-transition feedback (`head -> output`) into `ActivitySilentTrace::W_endo_` upon other-trajectory Rendezvous shortlist hits and extra-parent occurrences materially reorganized internal activity on the identical stream and seed:
   - At `t ≈ 14.6 min`, `L0_LIVING_REF` (active reciprocal AST) emitted `139,489` imagined occurrences with `1,479` other-trajectory Rendezvous shortlist hits (`10.6 / 1k imag`, `1.1%` of imag), whereas `L1_DIVERGENT_INHIBIT` (`W_endo_ = 0`) emitted `114,434` imagined occurrences with `110,609` other-trajectory shortlist hits (`966.6 / 1k imag`, `96.7%` — a `74.8×` raw count ratio and `91.2×` activity-normalized rate ratio!).
   - *Important qualification (PI Review B4):* The live trigger checks whether another trajectory appears in `RendezvousSnapshot::query_shortlist`, then writes the current trajectory's own `head -> output` transition into `W_endo_`; no encountered posting vector is directly transferred, and `query_shortlist` does not enforce a similarity floor or simultaneous-live requirement. Thus this demonstrates **endogenous feedback reorganization**, not yet content-transferring cross-trajectory recombination.
3. **Regime-Specific Engagement & Legitimate Quiescence Across a 95-Minute Lifetime (`L0_LIVING_REF`):** Across 9 structured chapters (8 mostly non-repeating chapters plus `CH07_SCOPE_GUARD` which repeats 4 scope-contrast pairs × 4 cycles) and 7 embedded 4.5-minute genuine silence windows (`Q1`–`Q7`), `L0_LIVING_REF` stayed quiet after routine (`Q1`: `1.6%` tension sweep rate; `Q5`: `3.0%`; `Q7`: `2.6%`) and surged during novel forks (`CH02`: `17.1%`), fork resolution (`CH03_POST_Q2_RESOLVE`: `221.5` endo/1k), 2-hop bridges (`CH03_BRIDGES_HOP2`: `38.9%`), epistemic diversity (`CH05`: `63.2%`, `505.1` endo/1k, re-ignited `alt/1k = 34.72`), and scope contrasts (`CH07`: `537.9` endo/1k, `alt/1k = 37.98`).
4. **Exact-Watermark Microscope Reanalysis (`L0_LIVING_REF_95m_microscope.json`, PI Review B2):** Reanalyzing `L0_LIVING_REF`'s preserved logs strictly by exported `max_public_release_seq` and `role == "IMAGINED"` (`546` imagined samples) and reading `z_256` for alternatives:
   - **Alternative branch semantic divergence:** `5` alternative vectors present (`0` missing), with **`mean_alt_branch_centered_div = 0.3439`** (real semantic separation between primary and competing branches, previously reported as `0.0` due to a wrong JSON key).
   - **Old-chapter nearest-anchor projection rate:** `52.75%` (`mean_anchor_age_obs = 74.5`, `p90 = 230.0`), with modest top-1 centered cosine (`median = 0.1121`, `p90 = 0.1520`) — explicitly reported as a **nearest-anchor projection diagnostic**, not proven cross-chapter recall.
   - **Trajectory reappearance & span vs. runtime dormancy:** `120 / 240` sampled imagined trajectory IDs reappeared across `>= 60s` sampling gaps (`max_sampled_traj_span_sec = 5,441.4s`), which is a **sparse-sample reappearance/span diagnostic** (distinct from the **`13` explicit runtime `dormant_revivals`** logged by the engine).

### Exploratory Pilots, Honest Falsifications & Bounded Corrective Fixes
1. **Whole-AST Transplant Sensitivity Pilot (Exploratory — PI Review B3):** Our 7-arm `CF1–CF7` suite on `holdout_relation` (64 unseen items = **8 chapters × 8 steps**) showed large directional sensitivity (`CF6` `L1` body + `L0` AST: `SEL_ERR = 0.2668` vs `CF7` `L1` native: `0.3250`; `CF5` `L0` body + `L1` AST: `0.4265` vs `CF1` `L0` active: `0.2701`). However, because transplant swapped the **entire** AST state (`W_obs`, `W_endo`, mean, cues, clock), donor/recipient checkpoints differed in age (`t≈3m` vs `t≈6m`), ongoing update policy differed in `CF6` vs `CF7` (`Δendo = 7,862` vs `0`), and prospective cohort sizes differed (`39` vs `57`; `146` vs `129`), we **explicitly downgrade this from a demonstrated `W_endo`-only double dissociation to an exploratory whole-AST transplant sensitivity pilot**. In closeout, `--transplant-ast-from` was hardened to **fail closed** on absent/corrupt payloads or donor release watermark > recipient watermark.
2. **Contextual Applicability Fixed via Per-Context Banks & Two-Endpoint Guards (`V4AS v3` / `V4C2 schema=6` — PI Review B1, R1, R2):** During the original 95-minute run (`V4AS v2` / `schema=5`), `ActivitySilentTrace` shared `W_obs_`, `W_endo_`, and `mu32_` across scopes/domains and checked only `last_scope_kind_`; thus the `5,412` historical rejections showed a coarse gate firing, not strict isolation of foreign scope writes. In closeout, `ActivitySilentTrace` was upgraded to **`V4AS v3` isolated `ContextBank`s** keyed by `(scope_bucket(scope_kind), time_domain_id)` (separating `DIRECT_OBSERVED`, `REPORTED_CLAIM`, `DEPICTED/FICTIONAL`, `RECORDING_ARCHIVE`, and `OTHER`), with **two-endpoint live ingress and encounter guards** (`TrackObsSnap` now records `time_domain_id` and `scope_kind`, conservatively declining any mixed-bank transition on the same track). Outer checkpoint `schema_version` was bumped to **`6`** and `apply_restored_payload` now **fails closed** on normal restore, fork, and transplant whenever required `activity_silent_state` is missing, corrupt, or incompatible (such as historical `V4AS v2` checkpoints). Verified under ThreadSanitizer (`test_mixed_history_context_isolation`): both mixed-history bank isolation and same-track two-endpoint `direct -> depicted -> direct` / `td=1 -> td=2 -> td=1` sequences produce **`0.0e+00`** diff on the direct bank (`0` TSan warnings).
   - *V4AS v2 vs v3 provenance note:* The preserved 95-minute `L0_LIVING_REF` lifetime and `CF1–CF7` pilot ran on `V4AS v2` (shared-matrix AST). `V4AS v3` changes not only context partitioning, but also per-bank centering (`mu32`), per-bank norm caps, two-endpoint mixed-bank transition declines, and quarantined geometric contradiction emission; historical `v2` longitudinal evidence is therefore distinguished from corrected `v3` behavior (verified via a short integrated smoke test without overwriting or rerunning the 95-minute history). Additionally, the transplant `max_public_rel_seq` check is a necessary watermark guard, not universal proof of a common experiential prefix; causal transplant claims remain limited to verified compatible experiment/clock identities.
3. **Hopfield Rejected for Core Integration (PI Review #3):** Centered Hopfield on real `EG2` holdout disambiguation (`centered_hopfield_eg2_check.json`) worsened error at sharper temperatures (`beta=8: 0.1256`, `beta=16: 0.1452` vs ridge `0.1181`) and matched ridge at `beta=4` (`0.1178`). Not integrated.
4. **Geometry-Only Contradiction Falsified & Runtime Quarantined (PI Review B5):** Our 8-way open-history assay (`epistemic_multiway_assay.json`, zero episode-index oracle, using supplied scope/time provenance) showed pure `EG2` geometry fails to separate `genuine_contradiction` from `corroboration` (`AUROC 0.406/0.641`) and `elaboration` (`0.344/0.719`), whereas provenance/scope/time filtering separates `different_time`, `reported_claim`, and `depicted_media` (`AUROC 1.000`). In closeout, `runtime/continuum_engine_acq.cpp` was **quarantined** so raw adjacent cosine thresholds no longer decrement source trust or emit `RevisionKind::CONTRADICT` (emitting only non-contradiction `ABSENT_UNKNOWN` reconsideration candidates). The `78` historical `native_acq_revisions` in `L0_LIVING_REF` are explicitly reclassified as **unvalidated geometric reconsideration candidates**.
5. **Modulation (`M6`) Decoupled & Content-Blind:** `ActivitySilentTrace` is decoupled from `M6`, and `M6`'s 6D scalar vector was nearly identical across `Q1` and `Q2`. Causally, `CF_MOD_SHUFFLED` degraded selection (`0.2701 -> 0.3916`) while `CF_MOD_FIXED` slightly edged normal `M6` (`0.2521` vs `0.2701`) with `32%` fewer post-fork endogenous encounters (`7,922` vs `11,658`).
6. **`I50` Observer-Only Pilot Preserved as Inconclusive/Negative & Feedback Withheld (PI Review B5):** The `m5` pilot (`i50_observer_appraisal_t40m.json`, `Qwen3.5-9B-MLX-4bit`) scored `real = 0.3667` vs `sham = 0.4625` (`0` paired prospective errors), and its sham sampler drew across later moments (so `zero_future_leakage: true` was invalid for that pilot). We preserve the original pilot as **inconclusive/negative** without asserting superposition as a demonstrated cause, fixed `c03_i50_observer_appraisal.py` + `c03_exact_microscope.py` to sample sham anchors strictly within each sample's own prefix, and keep `I50` feedback modulation **withheld**.

---

## 1. Exact Provenance, Reconciled Accounting & Example Real Trajectory

### Reconciled Accounting (`L0_LIVING_REF` vs `L1_DIVERGENT_INHIBIT`)
- **446 vs 447 reconciliation:** `L0_LIVING_REF`'s final shutdown summary emitted at `5,699,767 ms` (`20:03:42 PST`) logged `447` observed items (`231,121` imag), whereas the last periodic `15s` telemetry row in `telemetry.jsonl` at `5,687,428 ms` (`20:03:29 PST`) logged `446` observed items (`230,897` imag). Both are reconciled here.
- **Counter caveat:** `leaked_rejected == 0` is a runtime prospective-watermark counter, not standalone proof of all causal or contextual provenance properties.

| Dimension | `L0_LIVING_REF` (`x299 cuda:0`, uninterrupted) | `L1_DIVERGENT_INHIBIT` (`x299 cuda:1`, parallel twin) |
|---|---:|---:|
| Wall-clock / `sim_ms` | 95m 01s / `5,699,767 ms` | 22m 01s / `1,319,662 ms` |
| Observed ingested (final / last periodic) | `447` / `446` (`0` during silence) | `121` (`0` during silence) |
| Imagined emitted / `alt_emitted` (`alt/1k`) | `231,121` / `755` (`3.27 / 1k`) | `132,471` / `9,420` (`71.11 / 1k`) |
| Other-traj RDV shortlist hits | `13,269` (`5.7%` of imag) | `127,875` (`96.5%` of imag) |
| `ast_endo_encounters` / `sweeps` / `quiet_skips` | `16,767` / `1,859` / `10,680` | `0` / `0` / `0` |
| Runtime `dormant_revivals` / `cold_recalls` | `13` / `151,778` | `41` / `61,862` |
| Historical geometric reconsid. candidates (`native_acq_revisions`) | `78` (unvalidated candidates) | `16` (unvalidated candidates) |
| `prospective_clean` / `leaked_rejected` / `nonfinite` | `582` / `0` / `0` | `147` / `0` / `0` |

### Real Sampled Trajectory Chain from `L0_LIVING_REF` (`traj_id = 1:309`)
Extracted directly from `microscope_samples.jsonl` aligned by `max_public_release_seq` (illustrating sparse-sample reappearance over `90.7 min`, advancing `branch_local_steps`, parent links, and modest nearest-anchor cosine):

| `sample_id` | `act_id` | `sim_min` | `max_rel_seq` | Latest Chapter | `local_steps` | `parents` | `has_alt` | Nearest Anchor (`obs_seq`, ch, `cent_cos`) |
|---|---|---:|---:|---|---:|---|---|---|
| `1:23` | `1:153853` | 2.43 | 18 | `CH01_ROUTINE_BASE` | 7,418 | `1:153813, 1:136481` | `false` | `obs 7`, `CH01`, `0.0764` |
| `1:86` | `1:272847` | 9.16 | 64 | `CH01_ROUTINE_BASE` | 8,909 | `1:272716, 1:268076` | `false` | `obs 54`, `CH01`, `0.0577` |
| `1:530` | `1:444687` | 65.42 | 302 | `CH07_SCOPE_GUARD` | 10,044 | `1:444611, 1:432802` | `false` | `obs 257`, `CH06`, `0.2878` |
| `1:569` | `1:454471` | 69.60 | 332 | `CH07_SCOPE_GUARD` | 10,301 | `1:454469, 1:387565` | `false` | `obs 100`, `CH02`, `0.1099` |
| `1:577` | `1:456107` | 70.44 | 338 | `CH07_SCOPE_GUARD` | 10,465 | `1:456068, 1:451795` | **`true`** | `obs 338`, `CH07`, `0.2632` |
| `1:755` | `1:510511` | 93.12 | 434 | `CH09_PREDAWN_CALM` | 10,897 | `1:510376, 1:489233` | `false` | `obs 401`, `CH08`, `0.1319` |

### Exploratory Whole-AST Transplant & Modulation Pilot (`cf_suite_b2_summary.json`)
Baseline-subtracted post-fork deltas (`Δendo`, `Δsw`) and exact prospective cohorts (`prosp`) on `holdout_relation` (`64` items = `8` chapters × `8` steps; donor `L0` ckpt from `t≈3m`, donor `L1` ckpt from `t≈6m`):

| Arm | `prosp` | `Δendo` | `Δsw` | `ALT/1k` | `SEL_ERR` | `P2_ERR` | `P1_ERR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CF1_L0_ACTIVE` | 146 | 11,658 | 397 | 5.54 | 0.2701 | 0.1957 | 0.3800 |
| `CF2_L0_INHIBIT_PROP` | 125 | **0** | **0** | 1.96 | 0.2720 | 0.1968 | 0.3757 |
| `CF3_L0_FREEZE_AST` | 124 | **0** | **0** | 1.96 | 0.2891 | 0.2007 | 0.3967 |
| `CF4_L0_SHAM_AST` | 134 | 17,796 | 534 | 87.46 | 0.2742 | 0.1967 | 0.4288 |
| `CF5_TRANSPLANT_L1_TO_L0` *(whole AST)* | 129 | 15,195 | 469 | 36.55 | 0.4265 | 0.1941 | 0.5559 |
| `CF6_TRANSPLANT_L0_TO_L1` *(whole AST)* | 39 | 7,862 | 324 | 11.73 | 0.2668 | 0.1918 | 0.4585 |
| `CF7_L1_NATIVE_INHIBIT` | 57 | **0** | **0** | 20.14 | 0.3250 | 0.1979 | 0.3869 |
| `CF_MOD_FIXED` | 136 | 7,922 | 320 | 5.13 | 0.2521 | 0.1951 | 0.3966 |
| `CF_MOD_SHUFFLED` | 140 | 11,826 | 391 | 7.55 | 0.3916 | 0.1979 | 0.4714 |

### Exact Commands, Corpus/Model Identities & Raw Log Retention
- **Corpus:** `v4_world_dev_c03_long_eg2.bin` (`SHA-256: 2bbdc726fc8e6395a230782720cac81c07c2bdb51d1529224bc35e6b63e03d61`), extracted on `m5` via cached `mlx-community/embeddinggemma-2-8bit` (`1,024` items, `224` silence steps; `CH07_SCOPE_GUARD` repeats 4 scope-contrast pairs × 4 cycles).
- **Observer-only LLM pilot model:** `mlx-community/Qwen3.5-9B-MLX-4bit` on `m5`.
- **Reference command (`L0_LIVING_REF`, `x299 cuda:0`):** `build_b2/continuum_v4_run --individual-dir /mnt/work/v4_scratch/campaign03/runs/L0_LIVING_REF --backend cuda --device 0 --seed 301 --host-id x299 --fixture .../v4_world_dev_c03_long_eg2.bin --c02-items .../v4_world_dev_c03_long_eg2_items.json --c02-split train_dev --world-step-ms 8500 --pred-law P2b --sel-law T1 --context-law C2 --assoc-law A3 --index-mode on --n-tracks 3 --c03-reconnect-ingress --c03-endogenous-p1 --c03-protect-assoc-slots --c03-activity-silent --enable-native-acquisition --duration-sec 5700 --obs-interval-sec 15 --microscope-interval-sec 10 --microscope-max-mb 64 --ckpt-interval-sec 180`.
- **Raw logs & checkpoints retained on `x299`** under `/mnt/work/v4_scratch/campaign03/runs/` (exact file sizes and SHA-256 hashes recorded in [`raw_provenance_hashes.json`](campaign03_evidence/raw_provenance_hashes.json)).

---

## 2. Campaign 04 Frontier (Next-Charter Direction)

1. **Content-Conditioned, Reciprocally Coupled Modulation (Central Frontier):** Evolve `M6` from a content-blind 6D scalar into a distributed global + content-specific modulatory state that couples directly to associative accessibility, trajectory persistence, exploration/inhibition, and plasticity—while itself being transformed by ongoing internal activity.
2. **Matched-Prefix `W_endo`-Only Transplant & True Cross-Trajectory Content Coupling:** Test `W_endo`-only vs. sham/zero transplant on matched-prefix same-root checkpoints with identical ongoing update policy and matched prospective evaluation events, and test true content-transferring cross-trajectory coupling (requiring similarity floor + live co-activity).
3. **Representational & Trajectory-Microscope Gaps Serving Modulation:** Online causal/polarity representation learning beyond frozen `EG2` (`RepH1`) and trajectory-level/perturbation microscopy verified against same-prefix shams and prospective evidence before any `I50` feedback probe.
