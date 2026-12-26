# SynapticContinuum V4 — Campaign 05 Decision Journal ("The Curious Continuum")

**Issue:** [#111](https://github.com/olostan/SynapticContinuum/issues/111)  
**Branch:** `feat/v4-dev-campaign-05`  
**Pinned Starting Main:** `273224b3e9f72f7d04c8542c617f4ae5e8f73488`  
**Launch Time:** 2026-12-25 20:35 PST (initial 4-hour authorized block, checkpoint ~22:15 PST, hard closeout target ~00:35 PST)  
**Fleet:** `x299` (`gpu0` RTX 3080 Ti, `gpu1` RTX 3060, `embed` CPU Qwen3-Embedding-0.6B, `llm` via `resource-leased`), `m5` (Apple M5 Pro Metal/MLX), `lenobox` (12c Ryzen CPU).

---

## D001 — Independent Diagnosis & Launch Strategy (2026-12-25 20:35 PST)

- **Observation (from `v4/` source + C03/C04 §5 reports):**
  1. Two-layer representational bottleneck: frozen single-sentence `EG2` sits in a tight cone (`0.795 ± 0.041`), causing C04 revision-free `Familiarity × PredErr` precision `0.103` (below base rate `0.127`); AND inside `SignificanceField::proj_c()`, `z256` is hard-truncated to `z[0..63]`, discarding 75% of non-Matryoshka contextual representations.
  2. No native distinction between *unresolved epistemic tension*, *resolved closure*, and *irreducible noise*: `ConcernSlot`s decay monotonically by wall-clock habituation (`45s`) rather than persisting until disambiguated or gently satiating.
  3. Under C04 §5 leak-free ordering, unfiltered one-step cosine updates drove `MetaLawRouter` toward conservative `INERT (0.46–0.56) + ROUTINE (0.37)` across cross-story jumps, and routing only blends inference vectors without metaplastic plasticity/habituation modulation.
  4. `GInternalLaw` + `OrganHub` initiative machinery is disconnected from `SignificanceField`, `revival_source_seq` logs parked frontier `head_release_seq` rather than exact reservoir cue genealogy, and `META_AUTO` incurs `~90 us/query` CPU overhead due to uncached per-query cue re-projection.
- **Alternative Explanations Considered:**
  - Perhaps single-sentence `EG2` alone is the entire bottleneck and prefix-conditioned contextual embeddings fix everything without native changes; OR perhaps native dynamics (unresolved tension + non-truncating subspace + continuity-weighted metaplastic routing) are equally necessary. We will test both in a matched sensory contrast (`single_sent` vs `ctx_prefix` + synthetic nonlinguistic control).
- **Decision:**
  1. Author `StoryWorld C05` (*Meadowbrook* `train_dev` + disjoint *Willowcreek* `holdout_c05`) with a sealed scientist-only world ledger and bounded nonlinguistic look-channel targets.
  2. Measure `single_sent` vs `ctx_prefix` geometry *first* (2-minute probe) before committing to sensory encoding.
  3. Build and probe four coupled native upgrades in parallel across the fleet: (A) full-256D orthonormal/online subspace + cached cue keys + exact cue genealogy, (B) native unresolved epistemic tension & competing-hypothesis persistence/closure, (C) continuity-weighted metaplastic `MetaLawRouter` v2, and (D) nonlinguistic bounded native inquiry via `GInternal` + `OrganHub`.
  4. Move rapidly into **living individuals** in Vivarium on chronological stories with genuine silence, live blinded microscopy, surgical forks, and fresh holdout confirmation.
- **Next Opportunity:** Author `StoryWorld C05` and run the sensory geometry probe.

---

## D002 — StoryWorld C05 Sensory Geometry Probe (`single_sent` vs `ctx_prefix` vs `multiview_128_128`, 2026-12-25 20:38 PST)

- **Observation (`v4/tools/extract_v4_world_dev_c05.py`, `Qwen3-Embedding-0.6B-Q8_0` CPU loopback, `171` items: `61` `train_dev` Meadowbrook + `22` `holdout_c05` Willowcreek + `88` silence steps):**
  - `Qwen3-Embedding-0.6B` is dramatically less anisotropic than `EG2` (`0.795 ± 0.041`): raw pairwise cosine is **`0.2691 ± 0.1494`** (`single_sent`), `0.4585 ± 0.1630` (`ctx_prefix`), and **`0.3178 ± 0.1447`** (`multiview_128_128`).
  - **Direct proof of `proj_c` truncation bug:** On `multiview_128_128` (`[128D single | 128D ctx]`), truncating `z[0..63]` dropped pairwise cosine correlation to `0.8774` by completely discarding the `ctx_prefix` view (`dims 128..255`).
  - **Complementary geometry:** In `single_sent`, `open_tension` transitions had *lower* within-chapter centered cosine (`0.0866`) than `mundane` (`0.1466`) and `resolution` (`0.2686`), while `ctx_prefix` boosted `ball_gone_vs_ball_intro` (`0.319 → 0.5163`) and separated unrelated threads (`ball_gone_vs_key_found = -0.1663`).
  - **Honest ceiling:** `toby_bridge_vs_bridge_ok` remained `0.5711` (`single`) / `0.6477` (`ctx`), confirming that even with a better encoder, contradiction cannot be read from raw cosine alone — it requires competing predictive expectations (`W_fwd`/`LatentCause`) and/or epistemic revisions.
- **Decision:** Upgrade `SignificanceField` to `V4SF v3` (`schema=10`) with: (1) full-256D exact-isometry 4-fold Hadamard `proj_c` + cached `DormantCue` keys + exact `revival_cue_seq` genealogy; (2) native unresolved `tension`, selective `resolution`, and silent-revisit satiation; (3) non-averaging competing `LatentCause` `OP 5` + continuity-weighted metaplastic `MetaLawRouter` v2; and (4) `query_native_inquiry()` for bounded nonlinguistic curiosity probes.
- **Next Opportunity:** Implement `V4SF v3`, build the Campaign 05 Curious Continuum Lab, and compare `single_sent` vs `multiview_128_128` across native laws and controls.

---

## D003 — Curious Continuum Lab, Novelty-vs-Tension Separation & First Native Inquiry Twins (2026-12-25 20:50 PST)

- **Observation (`v4_eval_c05_curious_lab` & `v4_eval_c05_inquiry_lab` on `StoryWorld C05`, `V4SF v3`, ASan+UBSan `0` errors):**
  1. **Full-256D 4-fold Hadamard + `multiview_128_128` beats `single_sent` and C04 `trunc64`:** On `multiview_128_128`, `C05_META_V3_FULL` achieved `TrErr=0.3552, HoErr=0.2894` (beating `OFF_NO_MOTION` `0.3812/0.3030`, `C04_HYBRID_TRUNC64` `0.4434/0.3690`, and `C04_META_TRUNC64` `0.3585/0.2914`), with **`0.000000` scope leak** from Ch 5 Picture Book (`FICTIONAL_WORLD`) into `DIRECT_OBSERVED`, `TV=0.305` regime differentiation, and learned metaplastic `eta_scale=1.18`. Even zero-revision `C05_META_V3_REVFREE` achieved `TrErr=0.3551, HoErr=0.2886`.
  2. **Novelty vs. Epistemic Tension diagnosis:** Initially, `surprise > 0.78` on brand-new mundane chapters opened tension (`TenUnr 0.438 < TenMnd 0.451`). Strictly requiring prior expectation (`pre_fam >= 0.35 && pn >= 0.15 && surprise >= 0.50`) or epistemic discrepancy separated pure novelty from unresolved tension (`TenUnr 0.463 > TenMnd 0.415` on `single_sent`, `0.476 > 0.405` in `REVFREE`).
  3. **Same-Observation / Different-History Native Inquiry Twins (`T4`, zero labels/LLM):** Given the *identical* neutral observation (*"In the afternoon Milo walked with his mother..."*), `Twin_RedBall` (red-ball history) selected `oak_tree` (`urgency=0.350`) while `Twin_BlueKite` (blue-kite history) selected `orchard` (`urgency=0.850`), query cosine `0.3809` (`Different target = YES`).
  4. **Honest inquiry limitation & insight:** Indiscriminate `REACTIVE_ALWAYS` probing flooded `W_fwd` with mundane "nothing here" observations, degrading held-out resolution error on Willowcreek (`0.3567` vs `NO_INQUIRY 0.1688` / `NATIVE_CURIOUS 0.2255`), while `NATIVE_CURIOUS` beat `RANDOM_EQ_BUDG` on Willowcreek target hits (`2/6` vs `0/6`). However, `NATIVE_CURIOUS` still over-inquired on mundane pauses after unresolved episodes persisted across chapters, and `META_SHAM` still edged `META_AUTO` on 1-step Willowcreek `HoErr` (`0.2766` vs `0.2894`) because 1-step global cosine rewards conservative shrinkage on brand-new unseen chapters.
- **Decision:** Move immediately into **living continuous individuals in Vivarium** across all 4 fleet resources (`x299 gpu0`: `L0_C05_CURIOUS_MV`, `x299 gpu1`: `L1_C05_REVFREE_MV`, `lenobox`: `L2_C05_SINGLE_SENT`, `m5 Metal`: `L3_C05_META_SHAM_MV`) for 10-minute chronological Meadowbrook lives with genuine silence, exact `revival_cue_seq` microscopy, blinded LLM observer evaluation, and surgical counterfactual forks onto unseen *Willowcreek* (`holdout_c05`).
- **Next Opportunity:** Observe what actually develops inside the 4 living individuals, run blinded microscopy, and fork at interesting endogenous events.

---

## D004 — 4-Host 10-Min Living Meadowbrook Individuals, Exact Revival Genealogy & Blinded `qwen4` Audit (2026-12-25 21:05 PST)

- **Observation (4 distinct 600s chronological Meadowbrook lives across all 4 fleet resources, `0` leaks, `0` non-finites, `0` drops):**
  - `L0_C05_CURIOUS_MV` (`x299 gpu0`, `multiview_128_128`, `meta_auto`): `1,604,910` committed, `20,749` alt branches, `54,292` cross-traj transfers (`97,368` rejected), `36,737` concern-priority reorders, `76` retro sweeps / `5,718` quiet skips (`98.7%` quiet), `sel_err=0.5520`, `p2_err=0.5397`, learned `LATENT = 0.837`.
  - `L1_C05_REVFREE_MV` (`x299 gpu1`, `multiview_128_128`, `--c02-strip-metadata`): `1,646,999` committed, `13` native conflicts, `78` retro sweeps / `5,718` quiet skips, `sel_err=0.5240`, **`p2_err=0.4643`**, learned `LATENT = 0.863`.
  - `L2_C05_SINGLE_SENT` (`lenobox CPU`, `single_sent`, `meta_auto`): `2,225,132` committed, `3,466` alt branches, `sel_err=0.6062`, `p2_err=0.6010`, `2` endo revivals, learned `LATENT = 0.866`.
  - `L3_C05_META_SHAM_MV` (`m5 Metal`, `multiview_128_128`, `meta_sham`): `2,014,776` committed, `5,799` alt branches, `0` endo revivals, `sel_err=0.5235`, `p2_err=0.5362`, flat `LATENT = 0.190`.
- **Exact `revival_cue_seq` Vignette (`L0`):** During genuine silence right after Ch 2 (*The Missing Red Ball*, `seq=14`: *"Lily leaned over the fence and said she saw something bright roll past the gate toward the lane"*), `L0` spontaneously revived (`cmod_endo_retro`, `revival_sim=0.837`, exact `revival_cue_seq=4`) Ch 1's dormant memory of **Pip on the porch** (*"His striped orange cat Pip wore a green collar..."*) and connected it back to **Milo's red ball in the porch basket** (`seq=1`, `cos=0.3808`) — 4 chapters before Ch 6 revealed Pip chased the ball into Barnaby's shed.
- **Honest Negative — Blinded Prefix-Locked `qwen4` Observer (`I50` Boundary):** After fixing thinking-mode empty responses (`enable_thinking=False`), blinded 2-choice real-vs-same-prefix-sham discrimination scored **`9/24` (`37.5%`) on `L0`** and **`8/24` (`33.3%`) on `L3`** (below `50%` chance due to Option-A bias and noisy single-sentence nearest-anchor projection). Per Issue #111 §4.F, **`I50` LLM appraisal feedback remains strictly withheld**.
- **Heterogeneous Execution Upgrade:** Shared `xq` and `W_endo_256 * xq` across `build_cond_vec_locked` and `eval_basis_ops_locked` + router-first sparse operator skip (`w[l] < 0.04`), cutting `C04_META_TRUNC64` query latency from `65.13 → 41.11 µs/q` (`-37%`), verified with ThreadSanitizer (`0` data races).
- **Decision:** Run matched-prefix checkpointed `D0_CURIOUS`/`R0_SHAM` donors → 6-arm matched-policy surgical counterfactual forks onto completely unseen *Willowcreek* (`holdout_c05`) alongside `lenobox` `n=8` (`32` runs) fresh confirmation.
- **Next Opportunity:** Analyze surgical *Willowcreek* counterfactual forks and `n=8` confirmation, then compile Campaign 05 closeout report and reviewable PR.

---

## D005 — Precommitted `n=8` Confirmation, Surgical *Willowcreek* Counterfactuals & Campaign 05 Closeout (2026-12-25 21:11 PST)

- **Observation:**
  1. **`lenobox` Precommitted `n=8` (`seeds 701..708`, `32/32` runs, `0` leaks/non-finites):** `hybrid` (`V4SF v3`) led short-run `sel_err`/`p1_err` (`0.5328 ± 0.0053` / `0.5364 ± 0.0067` vs `off` `0.6085` / `0.6185`), while `meta_auto` led `p2_err` (`0.5188`), endogenous revivals (`0.88` vs `0.00` `off`), alt branches (`593.9`), and specialized to `LATENT = 0.601` (vs `meta_sham` `0.176`).
  2. **6-Arm Matched-Policy Surgical Forks onto Unseen *Willowcreek* (`obs=22`, exact matched `prosp=4`, `0` leaks/non-finites):** `CF1_D0_NATIVE` (`0.4955`) crushed `CF2_D0_NO_SILENCE` (`0.6887`, a **`-0.1932`** causal silence yield!). Unfrozen `CF5_TX_META_ONLY_ADAPT` (`0.6240`, `prio=1,193`) beat matched-policy `CF6_R0_ADAPT_NO_TX` (`0.6436`, `prio=532`), while frozen `CF4` (`0.6322`) did not beat `CF3` (`0.5528`) on the tiny `prosp=4` unseen cohort.
- **Decision:** Close Campaign 05 cleanly well within the 4-hour lease (~36 min elapsed active work, all GPUs and leases released), capture all compact evidence in `docs/campaign05_evidence/`, write `docs/CAMPAIGN_05_REPORT.md`, index `I54` in `ideas/README.md`, verify `git status` and commit on `feat/v4-dev-campaign-05` for owner/PI review (no self-merge, no automatic gate promotion).

---

## D006 — Wave 2 Reopened: Zero-Oracle Informative Recognition Shootout, Native IOR & Live `ContinuumEngine` Integration (2026-12-25 22:45 PST)

- **Scientific Question:** Following owner encouragement to push deeper within the remaining ~2h envelope, we asked: *How can Continuum natively recognize an informative inquiry observation vs. an empty "nothing here" check WITHOUT any external correctness signal, and what happens when zero-oracle foraging is integrated live inside `ContinuumEngine`?*
- **Observation (`v4_eval_c05_infogain_shootout`, `V4SF v4`, `schema=11`, ASan+UBSan `0` errors):**
  1. **Competing-Laws Shootout (`IG1` vs `IG2` vs `IG3` vs `IG0` Oracle):**
     - **`IG1_RELEV_NOVELTY` (`Relev(z_obs, open_concern) × Novelty(z_obs) × (1 + ΔH)`)** was the **only** zero-oracle law positively calibrated (`IG_Hit > IG_Emp`) on BOTH *Meadowbrook* (`0.323` vs `0.170`, **`1.90×`**) AND completely unseen *Willowcreek* (`0.168` vs `0.159`; `Hit/Opp = 3/5 = 60%` vs `RANDOM_EQ 1/4 = 25%`, and `2/3 = 66.7%, F1=0.400` under tighter calibration).
     - Both **`IG2_LEARNING_PROGRESS`** (Oudeyer-Kaplan 1-step error drop: `0.136 < 0.186` Meadowbrook; `0.138 < 0.205` Willowcreek) and **`IG3_PURE_SURPRISE`** (Itti-Baldi raw surprise: `0.310 < 0.394` Meadowbrook; `0.251 < 0.422` Willowcreek) **systematically inverted** on narrative worlds because irrelevant empty locations are *more* surprising to a local forward predictor than a relevant discovery sharing entities with the active concern!
  2. **Native IOR Repulsion + Unresolvable Disengagement:** Rejecting uninformative empty checks (updating `ConcernSlot::ior_accum` instead of polluting `W_fwd`, and disengaging cleanly after 3 empty checks) cut `REACTIVE_ALWAYS` held-out error from `0.3567 → 0.2136` (`-0.143`) and boosted *Willowcreek* target hits from `2/6 (33%) → 3/4..3/5 (60–75%)` vs `25%` random.
  3. **Heterogeneous Efficiency (`LatentCauseSlot::member_key` cache):** Cut `C05_META_V4_FULL` CPU latency nearly in half (`71.75 → 37.15 µs/q`, `2.42×` faster than C04 §5.D's `90.0 µs/q`), matching `trunc64` (`35.25 µs/q`).
- **Decision:** Wire `LookChannel` + zero-oracle `IG1_RELEV_NOVELTY` + native IOR directly into live `ContinuumEngine` (`--c05-inquiry-mode <off|native|random|reactive>`), and launch **4-host living integrated individuals** (15-min continuous lives with live zero-oracle foraging!) plus matched-prefix causal forks and `n=16` statistical confirmation.
- **Next Opportunity:** Observe live zero-oracle foraging inside living `ContinuumEngine` individuals across all 4 fleet resources.

---

## D007 — Live Hardware Profiling of Active Wave 2 Individuals (PI Advisory Ground-Truth, 2026-12-25 22:47 PST)

- **Observation (non-intrusive `nvidia-smi dmon -s pucm -c 8` + live `v4_telemetry_latest.json` on `W2_L0_NATIVE_FORAGE` `gpu0` and `W2_L1_NO_INQUIRY` `gpu1` at `t=105s`, zero interruption):**
  - **GPU utilization:** `gpu0` (RTX 3080 Ti) `sm = 5–8%`, `mem = 0%`, `fb = 306 MB`; `gpu1` (RTX 3060) `sm = 4–5%`, `mem = 0%`, `fb = 159 MB`.
  - **Exact wall-time breakdown (`t=105s`, `~300k` committed, `bs_p50 = bs_p95 = 8`, `rq_p50 = 23`):**
    - `host_prep_ms = 53.1–58.3 s` (**51–56% of wall time**), dominated by `prep_catalog_ms = 32.0–33.0 s` (**31%**, synchronous linear cold catalog scan) and `prep_ctx_ms = 14.6–19.2 s` (**14–18%**, CPU `ContextBuilder` + `SignificanceField`).
    - `publish_index_ms = 17.7–19.7 s` (**17–19%**, serialized linear frontier lookups in `finalize_inflight_batch`).
    - `idle_ms = 20.1–22.6 s` (**19–22%**, slot/frontier waiting).
    - `kernel_ms = 2.71–2.96 s` (**only 2.6–2.8% of wall time!**), launching tiny 8-block kernels (`bs_p50=8`) on an 80-SM GPU despite `ready_queue_depth_p50 = 23`.
- **Decision (Zero Interruption to Living Individuals):** Let all four 15-min Wave 2 living individuals finish cleanly (~22:59 PST). Then run surgical *Willowcreek* forks AND test three targeted, profiling-grounded architectural fixes: (E1) O(1) frontier lookup map in `finalize_inflight_batch`, (E2) bounded $O(1)$ rotating cold-catalog sync budget (`kColdSyncBudget=4096`, preserving `--exact-cold-scan`), and (E3) full-width GPU batching without inflating M6 budget — measuring real `dmon` + throughput + accuracy parity before/after.
- **Next Opportunity:** Harvest `W2_L0..L3` at ~22:59 PST, run surgical *Willowcreek* forks, and execute the E1–E3 efficiency & scaling experiment.

---

### D008 — Wave 2 Harvest, Unseen *Willowcreek* Live-Foraging Diagnosis & E1–E3 Efficiency Verdict (2026-12-25 ~23:10 PST)
- **Stage / Gate:** Campaign 05 Wave 2 + PI Engineering Advisory closeout (exploratory; no automatic gate promotion).
- **Evidence Harvested:**
  1. **Zero-Oracle Shootout (`V4SF v4`, `schema=11`):** `IG1_RELEV_NOVELTY` was the only zero-oracle law positively calibrated on both *Meadowbrook* (`0.323` vs `0.170`) and unseen *Willowcreek* (`0.168` vs `0.159`); `IG2` (learning progress) and `IG3` (pure surprise) both inverted on narrative worlds. Cached `LatentCauseSlot` keys cut `SignificanceField` latency `1.93×` (`71.75 → 37.15 µs/q`).
  2. **4×15-Min Living Individuals (`W2_L0..L3`):** Only `W2_L0_NATIVE_FORAGE` achieved `endo_rev = 4` (vs `0` in `NO_INQUIRY`, `RANDOM`, and `REACTIVE`), while executing `9` selective inquiries (`3` zero-oracle discoveries / `6` empty rejects) vs `1,801` reactive polls (`97.7%` rejected by `IG1`).
  3. **Unseen *Willowcreek* Live-Foraging Forks (`CF_native|off|random|reactive`, `prosp=4`):** `CF_native` achieved `50%` target-hit precision and `100%` zero-oracle calibration (`1/2` hit, `1` disc / `1` emp) vs `CF_random` (`0%` hits), **but** `CF_off` (`sel_err=0.4127`, `endo_rev=1`) beat `CF_native` (`0.7614`) because inline injection of `LookChannel` returns into `ingest_observation()` perturbs the active narrative track's 1-step forward state. **Recorded as a primary architectural discovery:** epistemic inquiry outcomes must land on a decoupled associative/epistemic channel rather than overwriting the main narrative frontier.
  4. **PI Advisory E1–E3 Matched 60s GPU Benchmark (`gpu0`, `seed=901`):** `AFTER_E123` achieved `+28.5%` active throughput (`6,133` vs `4,774` active comm/s), `4.8×` lower end-of-run `prep_ms` (`0.331` vs `1.585 ms/batch`; `236×` vs `--exact-cold-scan`'s `78.19 ms`), `-56%` `prep_catalog_ms`, `-41%` `publish_index_ms`, `-39%` kernel µs/item (`16.8` vs `27.6 µs`), **better** `sel_err` (`0.5405` vs `0.5764`), and `28.97 s` of genuine `no_ready_work` quiet (`0` leaks/non-finites). Also confirmed that raising `split_floor` reduces double-buffer overlap (`61.4% → 28.0%`), motivating asynchronous deep-memory discovery and batched GPU `SignificanceField` operators as the next architectural frontier.
- **Verification:** `make -C v4 check-headers` OK; `v4_test_c04_significance` PASS under ASan+UBSan and TSan (`0` errors/races); `v4_test_c04_engine_revival_asan` verified under ASan+UBSan.
- **Disposition:** Commit Wave 2 + E1–E3 code, compact evidence JSONs, and updated report/journal/I54 cleanly to `feat/v4-dev-campaign-05` and push to PR #112 (no self-merge).

---

### D009 — Wave 3: Coexisting Epistemic Streams, $O(1)$ Dormant Pool & True Async Deep-Memory Discovery (2026-12-26 ~00:15 PST)
- **Stage / Gate:** Campaign 05 Wave 3 (coexisting streams + PI architectural efficiency; exploratory, no automatic gate promotion).
- **Root-Cause & Architectural Resolution:**
  1. Diagnosed Wave 2's inline inquiry interference to `record_inquiry_outcome()` calling `observe_transition()` on the shared narrative `W_fwd` + `MetaLawRouter`. Replaced with non-overwriting epistemic consolidation (`W_endo_256` + `DormantCue`) plus a **coexisting epistemic trajectory** (`track_hint=0`) in `SlabStore` + `RendezvousIndex` + `AssocStore`.
  2. Diagnosed E3's `28.97 s` fake `no_ready_work_ms` to `split_floor=24u` starving double-buffer overlap and mislabeling `inflight_items > 0` as cognitive quiet. Restored `2 × 8` overlap, added honest `inflight_wait_ms`, replaced linear `frontiers_` lookups with $O(1)$ `frontier_idx_by_traj_` + non-destructive `dormant_frontiers_` (`<= 512`), moved batched `query_frontier_priority_batch()` outside `frontiers_mu_`, and replaced E2's synchronous rotating cold scan with a true chronological `cold_all_list_.rbegin()` slice (`512`) + `async_warm_pool_` (`256`) refreshed by an independent `deep_disc_thread_`.
- **Empirical Evidence:**
  - `x299 gpu0` (60s matched): `4,573.9` vs `3,768.4 comm/s` (`+21.4%`), `dmon` SM% `11.2% → 14.3%` (`+27.7%`), overlap `55.4% → 67.4%`, `inflight_wait=0.06s`, `quiet=2.83s`, `parked=512`, `coex=6`, `xrdv=5`. Next exposed bottleneck: `prep_ctx_ms=22.98s` (`38%` wall time).
  - `x299 gpu1` (5-arm unseen *Willowcreek*): `CF_W3_COEXIST` (`sel_err=0.4788`, `4,821.2 comm/s`, `+48.6%` vs `W2`) beat `CF_W2_INLINE` (`0.7470`), `CF_W3_OFF` (`0.6184`), `CF_W3_REACTIVE` (`0.5481`, `xrdv=20`), and `CF_W3_RANDOM` (`0.8557`).
  - Verification: `nvcc check-headers`, ASan+UBSan, TSan, and real-engine `v4_test_c04_engine_revival_asan` (`max_frontiers=64`, `endo_revivals=3`, `leaks=0`, `nf=0`) all **PASS**.
- **Disposition:** Commit Wave 3 cleanly and push to PR #112 (no self-merge).

---

### D010 — Wave 4: PI Review Hardening, Parallel Batched `SignificanceField` (`5,381 items/s`) & Honest 3-Seed *Willowcreek* Diagnosis (2026-12-26 ~00:55 PST)
- **Stage / Gate:** Campaign 05 Wave 4 closeout (all PI code-review items resolved; exploratory multi-seed evaluation, no automatic gate promotion).
- **Engineering Breakthrough:**
  - Resolved all 5 PI code-review items (`dormant_frontiers_` + `"V4EP"` checkpoint restore verified in `W4_RESTORE`; 8-slot diverse multi-query ring + lock-free 512-entry chunked `dot_i8_256_x4` deep discovery; `OccRole::OBSERVED_REPORT` organ evidence + cross-stream `A3` bridges; FIFO ring-backed epistemic provenance).
  - Parallel batched `SignificanceField::query_interpretation_batch()` cut `prep_ctx_sig_ms` `3.29×` (`19.09 s → 5.80 s`), `prep_catalog_ms` dropped `-62%` vs. W2 (`18.01 s → 6.92 s`), rolling throughput jumped **`+79.4%`** (`3,000 → 5,381 items/s`), and honest idle decomposition confirmed `inflight_wait_ms = 0.047 s`, `stall_ms = 0.000 s`, and `23.05 s` of genuine cognitive quiet headroom.
- **Honest 3-Seed Scientific Finding (*Willowcreek*, seeds `951–953`):**
  - Cross-stream reciprocal influence is live (`xrdv=4`, `xsig=2,646`; `3/24` hits vs. `1/27` random), **but** 3-seed mean `sel_err` did not beat `off` (`native 0.6081` vs. `off 0.5488`, `tot_prosp=8`) because premature concern closure on false-positive unseen discoveries halved `endo_rev` (`9 → 4`). Recorded honestly as the next scientific target (soft confidence-graded closure + denser multi-chapter holdout).
- **Verification:** `nvcc check-headers`, ASan+UBSan, TSan, and `v4_test_c04_engine_revival_asan` (`steps=12720`, `max_frontiers=64`, `leaks=0`, `nf=0`) all **PASS**.
- **Disposition:** Commit Wave 4 cleanly and push to PR #112 (no self-merge).

---

### D011 — Wave 5: Differentiated Curiosity-Amplifying Appraisal, Device-Resident GPU `SignificanceField` & 3-Seed *Riverbend Almanac* Breakthrough (2026-12-26 ~03:20 PST)
- **Stage / Gate:** Campaign 05 Wave 5 milestone (device-resident GPU `SignificanceField` + differentiated epistemic appraisal + rich 18-chapter holdout; exploratory/confirmed multi-seed evidence, no automatic gate promotion).
- **Key Breakthroughs:**
  1. **W4 Quiet Resolved:** Per-interval telemetry confirmed `W4_PAR_SIG`'s `23.05 s` quiet was genuine post-story completion (`act=0, del=0, infl=0.05 s`) after *Meadowbrook*'s 61 events ended at `t ≈ 29 s`.
  2. **Device-Resident GPU `SignificanceField` (`cuda_sig_kernels.cuh`, zero per-batch matrix transfers):** Cut `prep_ctx_sig_ms` **`2.07×`** (`9.37 s → 4.53 s`), lifted GPU SM% to **`19.7%` avg (`39%` peak)** on the continuous 18-chapter *Riverbend Almanac*, and matched/beat CPU predictive accuracy (`sel_err 0.4120` vs `0.4389`).
  3. **3-Seed 18-Chapter *Riverbend Almanac* (`tot_prosp = 348`):** Wave 5 `native` (differentiated `g_settle`/`g_deepen`/`g_disengage`, genuine `OBSERVED_REPORT` coexisting stream + `A3` bridges, strict `from_inquiry` `xsig`) beat BOTH `off` and `random` on **`sel_err` (`0.4088` vs `0.4201`/`0.4498`), `p1_err` (`0.5150` vs `0.5544`/`0.5554`, `3/3` seeds!), and `p2_err` (`0.3961` vs `0.4121`/`0.4322`, `3/3` seeds!)**, achieved `60.0%` inquiry target precision, `11×` higher inquiry-only `xsig` (`55` vs `5`), and completely cured Wave 4's `endo_rev` suppression (`11` vs `11`).
- **Verification:** `nvcc check-headers`, ASan+UBSan, TSan, and `v4_test_c04_engine_revival_asan` (`steps=14820`, `max_frontiers=64`, `leaks=0`, `nf=0`) all **PASS**.
- **Disposition:** Commit Wave 5 cleanly and push to PR #112 (no self-merge).

---

### D012 — Wave 6: Unified GPU/CPU Math Contract (`cos=1.000000`), `racecheck` Clean, Acquired `theta_epist` & 25K-Entry Scaling (2026-12-26 ~05:20 PST)
- **Stage / Gate:** Campaign 05 Wave 6 architectural refinement (unified heterogeneous law contract + race-free GPU verification + large-history scaling; no automatic gate promotion).
- **Resolved PI Findings:**
  1. **Exact GPU/CPU Mathematical Parity:** Unified `sig_query_batch_kernel` (`cond[0..9]`, `eps=0.04`, `OP 0..5`, 128-cue conflict scan, `8×16` latent-cause member scan) and verified **`min_cos = 1.000000`**, `max_str_diff = 0.000000`, `max_bias_diff = 0.000000`, `ep_mismatches = 0`.
  2. **Shared-Memory Safety:** Verified **`0 hazards (0 errors, 0 warnings)`** under `compute-sanitizer --tool racecheck`.
  3. **Controlled Snapshot Staleness (`100 ms`):** `326` uploads across `39,032` batches (`0.83%`, `84.88 MiB` total = `1.41 MiB/s`), `prep_ctx_sig_ms = 4.71 s` (`2.0×` vs. 4-core CPU), `4,946.6` wall comm/s, `19.9%` GPU SM%.
  4. **Native Developmental `theta_epist` Learning:** Zero-oracle causal updates from lived subsequent surprise on inquiry-derived concerns (`c05_epist_law_updates = 2`, `endo = 5`, `hits = 7/11 = 63.6%`).
  5. **Large-History Cold Scaling:** `async_O1` stayed flat (`0.445 → 0.517 → 0.531 ms/batch`) from `500` to `25,000` cold summaries (`149.7×` faster than `exact_fp16`'s `79.436 ms/batch`).
- **Disposition:** Commit Wave 6 cleanly and push to PR #112 (no self-merge).
