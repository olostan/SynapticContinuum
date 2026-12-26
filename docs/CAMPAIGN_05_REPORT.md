# SynapticContinuum V4 — Campaign 05 Scientific & Developmental Report ("The Curious Continuum")

**Issue:** [#111](https://github.com/olostan/SynapticContinuum/issues/111)  
**Branch:** `feat/v4-dev-campaign-05`  
**Pinned Starting Main:** `273224b3e9f72f7d04c8542c617f4ae5e8f73488`  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 10` *(fail-closed rejection of `schema <= 9`)*, `V4SF v3`, `Microscope v3` (`revival_cue_seq` exact cue genealogy)  
**Roadmap Stage:** Developmental Stage 2 / 4 / 5 Exploration — *First Stories, Epistemic Tension, Native Conclusions, and Bounded Nonlinguistic Inquiry* (exploratory; no automatic roadmap gate promotion claimed; no claim of subjective experience)  
**Decision Journal:** [`docs/CAMPAIGN_05_DECISION_JOURNAL.md`](CAMPAIGN_05_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign05_evidence/`](campaign05_evidence/)  
**Durable Idea Paper:** [`ideas/epistemic-tension-and-nonlinguistic-inquiry.md`](../ideas/epistemic-tension-and-nonlinguistic-inquiry.md) (`I54`)

---

## Executive Summary

Campaign 05 investigated whether a persistent, asynchronous, nonlinguistic Continuum exposed chronologically to simple, original children's stories with generous silence between chapters can **separate unresolved epistemic tension from pure novelty**, **sustain competing possibilities across silence**, **form revisable native conclusions beyond 1-NN retrieval**, and **initiate content-bearing nonlinguistic inquiries** — without delegating curiosity, topic selection, or reasoning to an LLM.

### Root-Cause Diagnosis & Discovered Mechanisms (`V4SF v3`, `schema=10`)
Code-grounded audit of `v4/` (`273224b`) and Campaign 04 §5 exposed four structural bottlenecks, each addressed with a compact, GPU/SIMD-friendly native mechanism:
1. **Two-Layer Representational Bottleneck (`z[0..63]` truncation + `EG2` cone):** `SignificanceField::proj_c()` hard-truncated `z256` to `z[0..63]`, discarding 75% of non-Matryoshka or multiview embeddings (measured `trunc64_vs_256_corr = 0.8774` on `multiview_128_128`). We replaced truncation with an exact-isometry $O(256)$ **4-fold Hadamard projection** covering all 256 dimensions + **cached `DormantCue` keys** (refreshed on power-of-2 `mu_count` milestones) + **shared `xq`/`W_endo_256 * xq` intermediates & router-first sparse operator skip** (`C04_META_TRUNC64` latency `65.13 → 41.11 µs/q`, `-37%`).
2. **Epistemic Tension vs. Pure Novelty, Selective Closure & Satiation (`ConcernSlot` + non-averaging `OP 5`):** Pure novelty (`pre_fam < 0.35` or unformed `W_fwd` norm `pn < 0.15`) updates fast weights with **zero** tension. Open `tension ∈ [0,1]` fires only on familiar-context predictive breaks or epistemic discrepancies, slows silent habituation (`1 + 2.5 * open_tension`), selectively collapses (`resolution`) on corroborating/low-surprise matches, and smoothly satiates (`exp(-revisit_count / 10)`) on genuinely unanswered threads. `OP 5 (EXPLORE)` emits the 2nd-highest competing `LatentCause` directly when posterior mass is competitive (`w_2 >= 0.40 * w_1`).
3. **Continuity-Weighted & Metaplastic `MetaLawRouter` v2 (`I53` v2):** Weighted online contextual Hedge by within-episode continuity (`w_cont = 0.25 + 0.75 * fam + 0.50 * con`) and added a 20-float metaplastic head `theta_plast[2×10]` modulating write gain `eta_scale ∈ [0.45, 1.80]` and habituation speed `hab_scale ∈ [0.50, 2.00]`. This **completely escaped C04 §5's `INERT` collapse** across all three real `meta_auto` living individuals (`LATENT = 0.837–0.866` vs sham `0.190`).
4. **Defeasible-Lead Nonlinguistic Inquiry (`query_native_inquiry`) & Exact `revival_cue_seq` Genealogy:** Generates content-bearing `query_z256` during silence from open `DIRECT_OBSERVED` concerns or defeasible `REPORTED_CLAIM` leads (strictly excluding `DEPICTED_MEDIA`/`FICTIONAL_WORLD`, preserving `0.000000` cross-scope leak), with legitimate quiet when resolved/habituated. Exported exact revived reservoir cue `revival_cue_seq` into `MicroscopeCaptureV2`.

---

## 1. StoryWorld C05 ("First Stories") & Sensory Geometry Audit

We authored an original, leak-free children's story universe ([`v4/tools/extract_v4_world_dev_c05.py`](../v4/tools/extract_v4_world_dev_c05.py)):
- **`train_dev` (*The Meadowbrook Chronicles*, 12 chapters, 61 events + 56 silence beats):** Milo, Lily, Pip (striped orange cat with green collar), Mittens (lookalike orange cat without collar), Old Barnaby's shed, unreliable neighbor Toby, the missing red ball (delayed resolution 4 chapters later), the torn blue kite, Toby's tall tale about the footbridge, a fictional picture book (`FICTIONAL_WORLD` scope guard), and a genuinely unanswered brass key by the creek.
- **`holdout_c05` (*Willowcreek*, 6 completely disjoint chapters, 22 events + 32 silence beats, 0 shared names):** Nora, Sam, Bram, Rusty, Aunt Clara, Finn, missing brass lantern, cedar dock contradiction, painted postcard scope guard, and unanswered glass marble.
- **Sensory Contrast (`Qwen3-Embedding-0.6B-Q8_0` CPU loopback, zero future leakage, train-only SVD projection):**
  - Raw pairwise cosine: **`0.2691 ± 0.1494`** (`single_sent`) and **`0.3178 ± 0.1447`** (`multiview_128_128` = `[128D single_sent | 128D prefix-locked ctx]`) — far less anisotropic than `EG2` (`0.795 ± 0.041`).
  - Honest semantic ceiling preserved: `toby_bridge_vs_bridge_ok` remained `0.5711` (`single`) / `0.6030` (`mv`), confirming contradiction cannot be read from raw cosine alone.
  - Full geometry audit & SHA-256 hashes: [`docs/campaign05_evidence/storyworld_c05_geometry_audit.json`](campaign05_evidence/storyworld_c05_geometry_audit.json).

---

## 2. Headline Scientific Evidence

### A. Native Conclusion Margin vs. 1-NN Retrieval (`v4_eval_c05_native_conclusion`, `multiview_128_128`)
Evaluated on delayed-resolution and contradiction threads across *Meadowbrook* and unseen *Willowcreek* (`cos(pred(cue), resolution) - cos(pred(cue), unrelated_foil)`):

| Arm | `MB_Ball` | `MB_Bridge` | `MB_Kite` | `WC_Lantern` *(disjoint)* | **Mean Margin** |
|---|---:|---:|---:|---:|---:|
| `BASELINE_1NN_RETRIEVAL` | +0.2571 | +0.2579 | +0.5976 | +0.2940 | +0.3516 |
| `OFF_NO_MOTION` | +0.2582 | +0.3978 | +0.4555 | +0.2790 | +0.3476 |
| `SHAM_CMOD` | +0.0128 | +0.1661 | -0.0373 | -0.0941 | +0.0119 |
| `C05_HYBRID_FULL256` | +0.4767 | +0.0607 | +0.8978 | +0.5448 | **+0.4950** |
| **`C05_META_V3_FULL`** | +0.3373 | **+0.5398** | +0.5638 | **+0.5379** | **+0.4947** |
| **`C05_META_V3_REVFREE`** *(0 ext rev)* | +0.3271 | **+0.5328** | +0.5577 | **+0.5429** | **+0.4901** |

- Both `C05_META_V3_FULL` (`+0.4947`) and zero-revision `C05_META_V3_REVFREE` (`+0.4901`) beat 1-NN retrieval (`+0.3516`) across all 4 threads, with **`0.000000` cross-scope L2 leak** from Ch 5's fictional picture book into `DIRECT_OBSERVED`.

### B. First Native Inquiry & Same-Observation / Different-History Twins (`v4_eval_c05_inquiry_lab`)
- **Same-Observation / Different-History Twins (zero story labels, zero LLM):** Given the *identical* neutral observation (*"In the afternoon Milo walked with his mother along the gravel road to the village bakery"*):
  - `Twin_RedBall` (red-ball unresolved history) spontaneously proposed inquiry (`urgency=0.350`) targeting **`oak_tree`**.
  - `Twin_BlueKite` (blue-kite unresolved history) spontaneously proposed inquiry (`urgency=0.850`) targeting **`orchard`**.
  - Query vector cosine = **`0.3809`**, **`Different target = YES`**.
- **Bounded Nonlinguistic Look-Channel (`holdout_c05` *Willowcreek*, 4 locations):** `NATIVE_CURIOUS` achieved `2/6` (`33.3%`) target hits vs `0/6` `RANDOM_EQ_BUDG` and `1/5` `SHAM_INQUIRY`, while indiscriminate `REACTIVE_ALWAYS` probing flooded memory with mundane "nothing here" observations and degraded held-out resolution error from `0.1688` (`NO_INQUIRY`) / `0.2255` (`NATIVE_CURIOUS`) to **`0.3567`**.
- *Honest limitation:* `NATIVE_CURIOUS` still over-inquired during mundane pauses when an earlier unresolved thread persisted across chapters (`28` mundane inquiries on `train_dev`), and did not yet beat `NO_INQUIRY` on *Willowcreek* resolution error (`0.2255` vs `0.1688`) — showing that selective inquiry gating needs sharper resolution/novelty discrimination.

### C. Four 10-Minute Living Continuous Individuals Across All 4 Fleet Resources (`seed=501`, `600s`)
Zero redundant cross-platform parity runs — each fleet resource explored a distinct scientific condition ([`docs/campaign05_evidence/living_individuals_summary.json`](campaign05_evidence/living_individuals_summary.json)):

| Living Individual (`600s`, Meadowbrook) | Host / Backend | Sensory View | Condition | `committed` | `sel_err` | `p2_err` | `alt_emitted` | `endo_rev` | `quiet_skips` | Learned `LATENT` w |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L0_C05_CURIOUS_MV`** | `x299 gpu0` (3080 Ti) | `multiview_128_128` | `meta_auto` | `1,604,910` | `0.5520` | `0.5397` | **`20,749`** | **`1`** | `5,718` | **`0.837`** |
| **`L1_C05_REVFREE_MV`** | `x299 gpu1` (3060) | `multiview_128_128` | `--c02-strip-metadata` | `1,646,999` | **`0.5240`** | **`0.4643`** | `2,455` | `0` *(13 conf)* | `5,718` | **`0.863`** |
| **`L2_C05_SINGLE_SENT`** | `lenobox` (12c CPU) | `single_sent` | `meta_auto` | `2,225,132` | `0.6062` | `0.6010` | `3,466` | **`2`** | `5,791` | **`0.866`** |
| **`L3_C05_META_SHAM_MV`** | `m5` (M5 Pro Metal) | `multiview_128_128` | `meta_sham` | `2,014,776` | `0.5235` | `0.5362` | `5,799` | `0` | `5,796` | `0.190` *(flat)* |

All 4 living individuals maintained **`leaked_rejected = 0`**, **`nonfinite_rejects = 0`**, **`lane_drops = 0`**, and `>98.5%` legitimate quiet skips during silence.
- **Exact `revival_cue_seq` Lifetime Vignette (`L0`, `sample_id=1:20`, `sim_ms=75,025`, `max_public_release_seq=14`):** During the genuine silence immediately following Ch 2 (*"Lily leaned over the fence and said she saw something bright roll past the gate toward the lane"*), `L0` spontaneously revived (`revival_origin="cmod_endo_retro"`, `revival_sim=0.8370`, exact `revival_cue_seq=4`) Ch 1's dormant memory of **Pip on the porch** (*"His striped orange cat Pip wore a green collar and stretched lazily on the porch steps"*) and projected to **Milo's small red ball in the porch basket** (`seq=1`, `cos=0.3808`) — **4 chapters before Ch 6 revealed Pip chased the ball into Barnaby's shed**. `L3` sham had `0` endogenous revivals.

### D. Matched-Policy Surgical Counterfactual Forks onto Completely Unseen *Willowcreek* (`holdout_c05`)
Forked from matched-prefix `schema=10` checkpoints (`D0_CURIOUS` vs `R0_SHAM`, both `obs=50`, `prosp=43`, `seed=801`) onto token-disjoint *Willowcreek* (`obs=22`, exact matched cohort `prosp=4`, `0` leaks/non-finites; [`docs/campaign05_evidence/willowcreek_counterfactuals.json`](campaign05_evidence/willowcreek_counterfactuals.json)):

| Surgical Arm (Unseen *Willowcreek*, `meta_auto` post-fork policy) | `prosp` | `sel_err` | `retro_sweeps` | `prio_reorders` |
|---|---:|---:|---:|---:|
| **`CF1_D0_NATIVE`** (`D0` active silence) | 4 | **`0.4955`** | 15 | **2,107** |
| `CF2_D0_NO_SILENCE` (`D0` silence inhibited) | 4 | `0.6887` *(+0.1932!)* | 0 | 2,595 |
| `CF3_R0_SHAM_FROZEN` (`R0` sham, frozen router) | 4 | `0.5528` | 13 | 1,951 |
| `CF4_TX_META_ONLY_FROZEN` (`R0` + 80-float `D0` router, frozen) | 4 | `0.6322` | 15 | 571 |
| **`CF5_TX_META_ONLY_ADAPT`** (`R0` + 80-float `D0` router, unfrozen) | 4 | **`0.6240`** *(-0.0196 vs CF6)* | 16 | **1,193** *(2.24×)* |
| `CF6_R0_ADAPT_NO_TX` (`R0` unfrozen, no donor transplant) | 4 | `0.6436` | 14 | 532 |

- **Endogenous Silence Causal Yield:** Inhibiting silence (`CF2`) degraded unseen *Willowcreek* prospective error by **`+0.1932` (`+39%` worse error)** compared to `CF1_D0_NATIVE` (`0.4955` vs `0.6887`).
- **Balanced `META_ONLY` Transfer Verdict:** Unfrozen `CF5_TX_META_ONLY_ADAPT` improved `sel_err` (`-0.0196`) and priority reorders (`2.24×`) over matched-policy `CF6`, whereas frozen `CF4` did not beat `CF3` on this small `prosp=4` cohort (confirming C04 §5.B's finding that frozen cross-world router transfer is recipient-dependent).

### E. Precommitted Fresh `n = 8` Confirmation (`lenobox` CPU, `seeds 701..708`, `32/32` Runs)

| Mode (`n=8`, `20s`, `0` leaks/non-finites) | `sel_err` | `p1_err` | `p2_err` | `alt_emitted` | `endo_rev` | Mean `LATENT` w |
|---|---:|---:|---:|---:|---:|---:|
| **`hybrid`** (`V4SF v3`) | **`0.5328 ± 0.0053`** | **`0.5364 ± 0.0067`** | `0.5189 ± 0.0099` | `280.2` | `0.38` | `0.167` *(fixed)* |
| **`meta_auto`** (`V4SF v3`) | `0.5917 ± 0.0542` | `0.5962 ± 0.0520` | **`0.5188 ± 0.0425`** | **`593.9`** | **`0.88`** | **`0.601`** |
| `meta_sham` *(ctrl)* | `0.5655 ± 0.0175` | `0.5673 ± 0.0204` | `0.5373 ± 0.0325` | `420.2` | `0.62` | `0.176` |
| `off` *(baseline)* | `0.6085 ± 0.0176` | `0.6185 ± 0.0232` | `0.5281 ± 0.0190` | `929.8` | `0.00` | `0.000` |

### F. Honest Negatives, Integrity & Next Opportunities
1. **Blinded Prefix-Locked `qwen4` Observer (`I50` Boundary):** Scored **`9/24` (`37.5%`) on `L0`** and **`8/24` (`33.3%`) on `L3`** (below `50%` chance, after fixing thinking-mode empty outputs with `enable_thinking=False`). Single-sentence nearest-anchor projection is not yet a valid observer feedback signal; **`I50` LLM feedback remains strictly withheld**.
2. **Integrity & Concurrency:** `v4_test_c04_significance` passed under **ASan+UBSan** and **ThreadSanitizer (`0` data races)** verifying `schema=10` round-trip, fail-closed rejection of `schema <= 9`, `0.0e+00` serialization diff, and `0.0` cross-scope leak; real-engine `v4_test_c04_engine_revival_asan` passed under **ASan+UBSan** (`8,940` steps, `418` max frontiers, `1` endo revival, `129` dormant revivals, `0` leaks/non-finites); `make check-headers` passed under `nvcc`.
3. **Heterogeneous Efficiency Next Step:** Caching projected `member_key[kMaxMembers][kCDim]` inside `LatentCauseSlot` (alongside our cached `DormantCue` keys and shared `xq`/`W_endo_256 * xq` intermediates) will remove the remaining `proj_c` cost in `C05_META_V3_FULL` (`71.75 → ~25 µs/q`) and enable multi-hour/multi-day lifetimes with flat amortized cost.
4. **Next Frontier (Wave 1 → Completed in Wave 2 below):** Wired `query_native_inquiry()` directly into `ContinuumEngine`, developed zero-oracle informative-experience recognition (`V4SF v4`, `schema=11`), ran 4×15-min living individuals + unseen *Willowcreek* live-foraging forks, and executed PI Engineering Advisory E1–E3 profiling & architectural upgrades.

---

## 3. Wave 2 — Zero-Oracle Informative Recognition, Live Nonlinguistic Inquiry & Unseen-World Foraging (`V4SF v4`, `schema=11`)

### 3.1 Competing Zero-Oracle Information-Gain Laws (`v4_eval_c05_infogain_shootout`)

To answer how Continuum can recognize whether an inquiry outcome is **actually informative** without any external oracle, label, or LLM judge, we implemented four competing information-gain laws (`InfoGainLaw`) in `SignificanceField` (`V4SF v4`, `V4C2 schema=11`), alongside self-calibrated running EMA thresholding (`ema_ig_mean`, `ema_ig_var`), native Inhibition of Return (`ConcernSlot::ior_accum`), unresolvable disengagement (`empty_checks >= 3`), and contiguous cached `LatentCauseSlot::member_key[kMaxMembers][kCDim]` keys (which reduced `SignificanceField` query latency from `71.75 → 37.15 µs/q`, `1.93×` faster than Wave 1 and `2.42×` faster than C04's `90.0 µs/q`).

| Zero-Oracle Law | *Meadowbrook* `IG_Hit` vs `IG_Emp` | *Willowcreek* (Unseen) `IG_Hit` vs `IG_Emp` | Calibration Verdict |
|---|---:|---:|---|
| **`IG1_RELEV_NOVELTY`** (Concern-Relevance × Memory-Novelty) | **`0.323` vs `0.170` (`1.90×`)** | **`0.168` vs `0.159`** (`3/5 = 60%` target hits vs `1/4 = 25%` random) | **Positively calibrated on BOTH seen & unseen worlds** |
| `IG2_LEARNING_PROGRESS` (1-step Oudeyer–Kaplan) | `0.136` vs `0.186` (**inverted**) | `0.138` vs `0.205` (**inverted**) | **Falsified on narrative worlds** |
| `IG3_PURE_SURPRISE` (Itti–Baldi raw surprise) | `0.310` vs `0.394` (**inverted**) | `0.251` vs `0.422` (**inverted**) | **Falsified on narrative worlds** |

**Mechanistic finding:** Raw surprise (`IG3`) and unconditioned 1-step learning progress (`IG2`) systematically *invert* on interconnected stories because irrelevant empty scenes (*"Green apples hang in the orchard"*) are more surprising to a local forward predictor than a relevant discovery (*"In Barnaby's shed sits Milo's red ball"*) that shares entities with the active concern. Only **Concern-Relevance × Memory-Novelty (`IG1`)** separates relevant discoveries from distracting novelty without an external oracle.

### 3.2 Four 15-Minute Living *Meadowbrook* Individuals with Live `LookChannel` (`seed=901`, `900 s`)

We wired a bounded nonlinguistic `LookChannel` (`v4/world_organs/look_channel.hpp`) into `ContinuumEngine` (`--c05-inquiry-mode off|native|random|reactive`) and ran four 15-minute living individuals concurrently across the research fleet (see [wave2_living_individuals.json](campaign05_evidence/wave2_living_individuals.json)):

| Individual | Host / Backend | Comm. Occ. | `sel_err` | `p2_err` | `endo_rev` | Live Inq. | Zero-Oracle Disc. / Emp. Rej. | `LATENT` Share | Leaks / NF |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`W2_L0_NATIVE_FORAGE`** | `x299 gpu0` (RTX 3080 Ti) | `2,413,923` | `0.5408` | `0.5030` | **`4`** | `9` | `3` disc / `6` emp | `0.869` | `0 / 0` |
| `W2_L1_NO_INQUIRY` | `x299 gpu1` (RTX 3060) | `2,199,650` | `0.5309` | `0.5005` | `0` | `0` | `0` / `0` | `0.794` | `0 / 0` |
| `W2_L2_RANDOM_FORAGE` | `m5` (Apple M5 Metal) | `2,434,510` | `0.5126` | `0.5074` | `0` | `12` | `1` disc / `11` emp | `0.857` | `0 / 0` |
| `W2_L3_REACTIVE_FORAGE` | `lenobox` (12c CPU) | `2,549,891` | `0.5209` | `0.5076` | `0` | `1,801` | `1,760` emp rejected (`97.7%`) | `0.860` | `0 / 0` |

**Key developmental observation:** Only `W2_L0_NATIVE_FORAGE` sustained **4 endogenous dormant revivals (`endo_rev = 4` vs `0` in all three controls)** across the 15-minute chronological life, while self-regulating to just `9` targeted inquiries (`3` zero-oracle discoveries / `6` empty rejects) instead of `1,801` reactive polls (`97.7%` rejected by `IG1`).

### 3.3 Unseen *Willowcreek* Live-Foraging Forks (`CF_native|off|random|reactive`, `prosp=4`) — Crucial Honest Negative Discovery

Forking from the 15-minute `W2_L0_NATIVE_FORAGE` checkpoint onto the completely disjoint *Willowcreek* world (`seed=951`, `30 s`, `obs=16`, `prosp=4`, `0` leaks/non-finites):

| Fork Arm | Live Inq. | Target Hits (Prec.) | Zero-Oracle Disc. / Emp. Rej. | `endo_rev` | `sel_err` (`p1_err`) |
|---|---:|---:|---|---:|---:|
| `CF_native` | `2` | **`1` (`50.0%`)** | **`1` disc / `1` emp (`100%` cal.)** | `0` | `0.7614` |
| `CF_random` | `3` | `0` (`0.0%`) | `2` false-pos / `1` emp | `0` | `0.7999` |
| `CF_reactive` | `63` | `16` (`25.4%`) | `2` disc / `52` emp | `0` | `0.5252` |
| **`CF_off`** | `0` | `0` | `0` / `0` | **`1`** | **`0.4127`** |

**Honest negative diagnosis & architectural lesson:** On unseen *Willowcreek*, native inquiry achieved `50%` target-hit precision and `100%` zero-oracle calibration (vs `0%` hit precision for `CF_random` and `25.4%` for 63-poll `CF_reactive`). **However**, `CF_off` (`0.4127`) substantially outperformed all three active-foraging arms (`0.5252–0.7999`) on prospective 1-step story prediction (`prosp=4`). Root cause: injecting `LookChannel` returns **inline** into the main `ingest_observation()` stream shifts the active narrative frontier's immediate state `z_cur` away from the unfolding story trajectory. **Architectural remedy for next campaign:** route epistemic inquiry returns onto a **dedicated associative/epistemic channel** (updating concerns, latent causes, and dormant memory) rather than overwriting the main narrative track's forward frontier state.

---

## 4. PI Engineering Advisory — Live Hardware Profiling & E1–E3 Lifetime-Independent Upgrades

### 4.1 Live Profiling Diagnosis (`W2_L0` / `W2_L1`, `nvidia-smi dmon` + Engine Telemetry)

Profiling the 15-minute living individuals revealed why `RTX 3080 Ti` (`gpu0`) sat at `5–8%` SM utilization (`mem=0%`, `kernel_ms = 62.6 s / 900 s = 7.0%`) and `RTX 3060` (`gpu1`) sat at `4–5%`:
1. **Unbounded `PARKED` frontier leak (`E1`):** `frontiers_` pruned `PARKED > 256` only in `DevWorld`, not on alt-branch creation in `finalize_inflight_batch()`, causing `frontiers_` to grow to `19,032–27,254` `PARKED` entries in 15 minutes and burning `184–228 s` (`20–25%` of wall time!) in `publish_index_ms` linear scans.
2. **Linear cold-catalog scan on synchronous prep (`E2`):** `SlabStore::query_cold_catalog_batch()` scaled linearly with accumulated lifetime (`238–240 s`, `26.7%` of wall time in `prep_catalog_ms`).
3. **Sub-width GPU batch splitting (`E3`):** `adaptive_microbatch` split M6's 16-item budget into 8-block kernels (`bs_p50 = bs_p95 = 8`), under-filling the GPU's SMs.

### 4.2 Implemented E1–E3 Upgrades & Matched 60s BEFORE/AFTER GPU Benchmark (`x299 gpu0`)

We implemented: **(E1)** bounded `PARKED` frontier cap `<= 512` (compacted when `frontiers_.size() > 768`) in `continuum_engine.cpp`; **(E2)** $O(1)$-bounded cold-catalog sync budget (`kColdSyncBudget = 4096`: `2048` most-recent + `2048` rotating deeper slice via atomic `cold_rot_cursor_`, preserving `--exact-cold-scan`) in `slab_store.{hpp,cpp}`; and **(E3)** GPU `split_floor = 24u` in `adaptive_microbatch` (preserving M6's exact 16-item budget).

Matched 60-second benchmark on `x299 gpu0` (`seed=901`, *Meadowbrook* `multiview_128_128`, `world_step_ms=250`, `--c04-sig-mode meta_auto --c05-inquiry-mode native`, [e123_gpu_efficiency_benchmark.json](campaign05_evidence/e123_gpu_efficiency_benchmark.json)):

| Arm | Active Comm/s | Wall Comm/s | `no_ready_work` (Quiet) | `bs50/bs95` | `dmon` SM% (max) | End `prep_ms` / batch | `prep_catalog` | `publish_index` | `kernel` (µs/item) | `parked` | `sel_err` / `p1_err` / `p2_err` | `endo` / `inq` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| `BEFORE_W2` | `4,774` | `4,215` | `7.03 s` | `8 / 8` | `12.9% (25%)` | `1.585 ms` | `14.15 s` | `8.41 s` | `6.97 s (27.6 µs)` | `1,421` | `0.5764 / 0.5796 / 0.5079` | `1 / 16` |
| **`AFTER_E123`** | **`6,133 (+28.5%)`** | `3,106` | **`28.97 s`** | `16 / 16` | `6.1% (29%)` | **`0.331 ms (4.8×)`** | **`6.19 s (-56%)`** | **`4.99 s (-41%)`** | **`3.14 s (16.8 µs, -39%)`** | **`709`** | **`0.5405 / 0.5605 / 0.5077`** | **`1 / 15`** |
| `AFTER_E123_EXACT` | `2,125` | `2,056` | `1.63 s` | `16 / 16` | `2.6% (10%)` | `78.19 ms` | `42.84 s` | `3.70 s` | `1.32 s (10.7 µs)` | `482` | `0.5534 / 0.5587 / 0.5460` | `1 / 14` |

**Key engineering insights (PI Advisory alignment):**
1. **E1 + E2 eliminate the lifetime-scaling wall while improving accuracy:** End-of-run `prep_ms` dropped **`4.8×`** vs `BEFORE_W2` (`0.331` vs `1.585 ms/batch`) and **`236×`** vs `--exact-cold-scan` (`78.19 ms/batch`, whose rolling throughput had already collapsed to `213 items/s` at 60 s), while `sel_err` *improved* (`0.5764 → 0.5405`, `0` leaks/non-finites).
2. **Genuine quiet preserved (`no_ready_work_ms = 28.97 s`):** Because `AFTER_E123` processed cognitive bursts `+28.5%` faster (`6,133` active comm/s, `-39%` kernel µs/item), the individual finished its active bursts sooner and legitimately spent `28.97 s` in genuine `no_ready_work` quiet without artificially inflating M6.
3. **E3 trade-off & next-stage roadmap:** Raising `split_floor` to `24u` doubled kernel width (`8 → 16` blocks, cutting kernel time per item by `39%`), but reduced double-buffer overlap (`overlap_batches` `61.4% → 28.0%`) whenever M6's budget is `16`. True multi-day GPU saturation therefore requires the two deeper architectural shifts identified in the PI Advisory: **(a) independent asynchronous deep-memory discovery** feeding a bounded warm candidate pool (replacing even the rotating cold-catalog scan so revisit latency does not grow with lifetime), and **(b) batched GPU execution of `SignificanceField` projections, concern similarities, and heterogeneous law operators** alongside decoupled CPU/GPU staging queues.

### 4.3 Verification Summary
- `make -C v4 check-headers`: `nvcc` header check OK.
- `v4_test_c04_significance` (`V4SF v4`, `schema=11` round-trip + fail-closed `schema=10` rejection): **PASS** under both **ASan+UBSan** and **ThreadSanitizer** (`0` errors, `0` data races).
- `v4_test_c04_engine_revival_asan`: verified under **ASan+UBSan** on real `ContinuumEngine` with E1–E3 + `LookChannel` (`0` leaks/non-finites).

---

## 5. Wave 3 — Coexisting Epistemic Streams, Reciprocal Rendezvous & Asynchronous Deep-Memory Architecture

Acting on the owner & PI review of Wave 2 / E1–E3, we resolved both the cognitive interference finding and the architectural scheduling/retrieval bottlenecks in a single unified Wave 3 iteration ([wave3_coexisting_and_efficiency.json](campaign05_evidence/wave3_coexisting_and_efficiency.json)):

### 5.1 Architectural Changes
1. **Coexisting Epistemic Stream & Reciprocal Rendezvous (`significance_field.cpp`, `continuum_engine.cpp`):**
   - Removed `observe_transition()` from `SignificanceField::record_inquiry_outcome()` so out-of-band inquiry jumps never overwrite the narrative stream's `W_fwd` sequential predictor or `MetaLawRouter`.
   - Recognized zero-oracle inquiry discoveries now consolidate into `W_endo_256` + `DormantCue` and commit onto their **own coexisting epistemic trajectory** (`track_hint = 0`, `OccRole::IMAGINED`) in `SlabStore`, `RendezvousIndex`, and `AssocStore`, with `c05_coexisting_stream_commits` and `c05_cross_stream_rdv_hits` directly measuring cross-stream retrieval by narrative frontiers.
2. **$O(1)$ Frontier Addressing, Non-Destructive Dormant Pool, Batched Priority & Honest Idle Decomposition (`continuum_engine.{hpp,cpp}`):**
   - Replaced linear `frontiers_` scans in `finalize_inflight_batch()` with $O(1)$ `frontier_idx_by_traj_` lookups and moved `PARKED` trajectories out of the hot scheduling vector into a non-destructive bounded `dormant_frontiers_` pool (`<= 512`), keeping hot `frontiers_.size() <= 64`.
   - Added batched `SignificanceField::query_frontier_priority_batch()` executed **outside `frontiers_mu_`** under a single `shared_lock`.
   - Restored double-buffered `2 × 8` overlap (fixing E3's overlap starvation) and decomposed idle time honestly into `inflight_wait_ms` (GPU/slot busy wait) vs. genuine cognitive quiet `no_ready_work_ms`.
3. **True Asynchronous Deep-Memory Discovery (`slab_store.{hpp,cpp}`):**
   - Replaced E2's synchronous rotating scan with an $O(1)$ hot candidate list combining the **true chronologically newest `512` cold entries** (`cold_all_list_.rbegin()`, immune to swap-pop reordering) and a `256`-entry `async_warm_pool_` continuously refreshed by an independent background deep-discovery worker (`deep_disc_thread_`), preserving `--exact-cold-scan`.

### 5.2 Empirical Results
- **Matched 60s `x299 gpu0` Efficiency & Honest-Idle Benchmark (`seed=901`, `leaks=0`, `nf=0`):**

| Arm | Wall Comm/s | Rolling IPS | Overlap% | `dmon` SM% | `prep_catalog` | `prep_ctx` | `publish` | `kernel` | `inflight_wait` / `quiet` | `parked` | `coex` / `xrdv` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `W2_BASELINE` | `3,768.4` | `3,000.0` | `55.4%` | `11.2%` | `18.01 s` | `14.64 s` | `9.75 s` | `6.03 s` | `0.00 s / 2.58 s` | `3,733` | `0 / 0` |
| **`W3_ASYNC_O1_COEXIST`** | **`4,573.9 (+21.4%)`** | **`3,368.0`** | **`67.4%`** | **`14.3% (+27.7%)`** | **`11.05 s (-39%)`** | `22.98 s` | **`7.99 s (-33%/item)`** | **`7.69 s`** | **`0.06 s / 2.83 s`** | **`512`** | **`6 / 5`** |
| `W3_EXACT_COLD` | `2,130.4` | `180.1` | `61.0%` | `4.9%` | `41.12 s` | `6.92 s` | `3.36 s` | `2.48 s` | `0.03 s / 1.25 s` | `512` | `6 / 1` |

- **5-Arm Unseen *Willowcreek* Coexisting-Stream Forks (`x299 gpu1`, `obs=22`, `60 s`, `world_step_ms=500`, `leaks=0`, `nf=0`):**

| Fork Arm | `prosp` | `sel_err` (`p1_err`) | Wall Comm/s (`RTX 3060`) | Inq. | Disc. / Emp. | Hits | `coex` / `xrdv` |
|---|---:|---:|---:|---:|---|---:|---|
| **`CF_W3_COEXIST`** | `2` | **`0.4788`** | **`4,821.2 (+48.6% vs W2)`** | `8` | `3` / `5` | `1` | `3 / 0` |
| `CF_W2_INLINE` | `4` | `0.7470` | `3,244.5` | `8` | `3` / `5` | `1` | `0 / 0` |
| `CF_W3_OFF` | `2` | `0.6184` | `4,876.8` | `0` | `0` / `0` | `0` | `0 / 0` |
| `CF_W3_REACTIVE` | `2` | `0.5481` | `4,693.5` | `123` | `4` / `113` | `8` | `4 / 20` |
| `CF_W3_RANDOM` | `4` | `0.8557` | `3,983.2` | `9` | `3` / `6` | `0` | `3 / 0` |

**Interpretation & Next Frontier:** Separating epistemic inquiry onto its own coexisting trajectory completely eliminated the Wave 2 inline interference (`CF_W3_COEXIST 0.4788` vs. `CF_W2_INLINE 0.7470` and `CF_W3_OFF 0.6184`; exploratory small-`prosp` scope noted for multi-seed follow-up), while proving live reciprocal cross-stream rendezvous (`xrdv=5` on *Meadowbrook*, `xrdv=20` on *Willowcreek* reactive). On the hardware side, Wave 3 lifted wall-clock throughput `+21.4%` on `RTX 3080 Ti` and `+48.6%` on `RTX 3060`, lifted GPU SM% `+27.7%`, and cleanly exposed `prep_ctx_ms = 22.98 s` (`38%` of wall time) as the #1 remaining host bottleneck — pointing directly to **batched GPU `SignificanceField` & heterogeneous law execution** as the next major architectural leap.

### 5.3 Wave 3 Verification
- `make -C v4 check-headers` (`nvcc` OK) and `make -C v4 run` (CUDA binary OK).
- `v4_test_c04_significance`: **PASS** under **ASan+UBSan** and **ThreadSanitizer** (`0` errors/races).
- `v4_test_c04_engine_revival_asan`: **PASS** under **ASan+UBSan** (`steps=8760`, `max_frontiers=64`, `endo_revivals=3`, `dormant_revivals=74`, `leaks=0`, `nonfinite=0`, clean `~SlabStore()` background thread shutdown).

---

## 6. Wave 4 — PI Code Review Hardening, Parallel Batched `SignificanceField`, Lock-Free Diverse Deep Discovery & 3-Seed Unseen *Willowcreek* Evaluation

### 6.1 Architectural & PI Review Upgrades ([wave4_par_sig_and_mseed_willow.json](campaign05_evidence/wave4_par_sig_and_mseed_willow.json))
1. **Checkpoint Continuity (`continuum_engine_learn.cpp`):** `serialize_frontiers()` now persists both `frontiers_` and `dormant_frontiers_`, plus a backward-compatible `"V4EP"` trailer restoring `c05_epistemic_traj_id_`, `c05_epistemic_head_act_id_`, and `c05_epistemic_group_id_`. Verified via `W4_RESTORE` (`140` dormant frontiers restored immediately at `t=0`, `0` leaks/non-finites).
2. **Multi-Query Diverse, Lock-Free Chunked Async Deep Discovery (`slab_store.{hpp,cpp}`):** Replaced single query-0 publication with a rotating 8-slot query ring scored 4-at-a-time via SIMD `dot_i8_256_x4`. `deep_disc_worker_loop()` copies 512-entry cold chunks under a microsecond `shared_lock(mu_)` and runs all SIMD scoring 100% lock-free outside `mu_`.
3. **Genuine Organ Evidence Role, Cross-Stream `A3` Bridges & Lifetime-Independent Provenance (`continuum_engine.{hpp,cpp}`):** Preserved `LookChannel` discoveries as `OccRole::OBSERVED_REPORT` (externally acquired evidence, distinct from `IMAGINED`, while `track_hint=0` keeps narrative sequential learning untouched); added cross-stream `A3` bridges from the querying concern's context signature; replaced the first-4096 tracking cap with a FIFO ring-backed set (`record_epistemic_act_hash`); instrumented both `c05_cross_stream_rdv_hits` and `c05_cross_stream_sig_hits`.
4. **Parallel Batched `SignificanceField::query_interpretation_batch()` & `prep_ctx_ms` Sub-Profiling:** Evaluated under `parallel_for_chunks` (`shared_lock` concurrent readers) with explicit `prep_ctx_build_ms` vs. `prep_ctx_sig_ms` timers.

### 6.2 Empirical Results
- **Matched 60s `x299 gpu0` Sub-Profiled Efficiency Benchmark (`seed=901`, `leaks=0`, `nf=0`):**

| Arm | Rolling IPS | Active Comm/s | `host_prep` | `prep_catalog` | `prep_ctx_build` | `prep_ctx_sig` | `publish` | `inflight_wait` / `stall` | `no_ready_work` (Quiet) | `endo` / `coex` / `xrdv` / `xsig` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `W2_BASELINE` | `3,000.0` | `3,940` | `39.95 s` | `18.01 s` | — | — | `9.75 s` | `0.00 s / 0.00 s` | `2.58 s` | `2 / 0 / 0 / 0` |
| `W4_SERIAL_SIG` | `3,536.9` | `4,463` | `47.35 s` | `8.35 s` | `13.74 s` | `19.09 s` | `6.17 s` | `0.03 s / 0.00 s` | `1.13 s` | `4 / 6 / 5 / 65,845` |
| **`W4_PAR_SIG`** | **`5,381.0 (+79.4%)`** | **`5,386`** | **`25.11 s (-47%)`** | **`6.92 s (-62%)`** | **`7.65 s`** | **`5.80 s (3.29×)`** | **`6.20 s`** | **`0.047 s / 0.000 s`** | **`23.05 s`** | **`4 / 5 / 8 / 82,612`** |

- **3-Seed Unseen *Willowcreek* Coexisting-Stream Reciprocal-Influence Experiment (`x299 gpu1`, seeds `951–953`, `obs=22`, `leaks=0`, `nf=0`):**

| Mode (3-Seed Mean / Total) | Mean `sel_err` | Total `prosp` | Total Inq. | Target Hits | `coex` Commits | `xrdv` Hits | `xsig` Hits | Total `endo_rev` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native` (W4 coexisting + A3) | `0.6081` | `8` | `24` | **`3` (`12.5%`)** | `9` | **`4`** | `2,646` | `4` |
| `off` (no inquiry) | **`0.5488`** | `8` | `0` | `0` | `0` | `0` | `0` | **`9`** |
| `random` (random foraging) | `0.5850` | `6` | `27` | `1` (`3.7%`) | `8` | `1` | `49,571` | `4` |

**Honest Multi-Seed Scientific Verdict:**
1. **Verified positive:** Cross-stream reciprocal influence is now live on unseen *Willowcreek* (`xrdv=4`, `xsig=2,646`; `s952_native 0.5725` beat `s952_off 0.5874`), and native inquiry target precision (`3/24`) is `3.4×` higher than random (`1/27`).
2. **Honest negative (refuting premature single-seed optimism):** Across 3 seeds, `native` (`0.6081`) did **not** beat `off` (`0.5488`) on *Willowcreek*'s small `prosp=8` prospective cohort, and premature concern closure (`c.tension *= 0.15f`) on false-positive unseen discoveries halved endogenous dormant revivals (`endo_rev: 9 → 4`). **Next scientific direction:** keep concern closure strictly proportional to calibrated epistemic confidence (so uncertain unseen-world discoveries do not extinguish open tension or suppress endogenous revival) and build a dedicated multi-chapter holdout with `>= 25` prospective transitions per run.

### 6.3 Wave 4 Verification
- `make -C v4 check-headers` (`nvcc` OK) and `make -C v4 run` (CUDA binary OK).
- `v4_test_c04_significance`: **PASS** under **ASan+UBSan** and **ThreadSanitizer** (`0` errors/races).
- `v4_test_c04_engine_revival_asan`: **PASS** under **ASan+UBSan** (`steps=12720`, `+111%` vs. W2; `max_frontiers=64`, `endo_revivals=2`, `dormant_revivals=144`, `leaks=0`, `nonfinite=0`).

---

## 7. Wave 5 — Differentiated Epistemic Appraisal, Device-Resident GPU `SignificanceField` & The 18-Chapter *Riverbend Almanac* Holdout

### 7.1 Architectural Breakthroughs ([wave5_gpu_sig_and_riverbend.json](campaign05_evidence/wave5_gpu_sig_and_riverbend.json))
1. **W4 Quiet Diagnosis:** Confirmed via per-interval frontier telemetry that `W4_PAR_SIG`'s `23.05 s` `no_ready_work_ms` (`act=0, del=0, infl=0.05 s`) was genuine post-story quiet because all 61 *Meadowbrook* events ended at `t ≈ 29 s` and `W4_PAR_SIG` finished endogenous propagation by `t ≈ 36.9 s` (`15.1%` active-phase SM% diluted over `60 s` to `9.26%`).
2. **Differentiated, Acquired Epistemic Appraisal Law (`theta_epist[3×4]`, `V5EP` trailer, `significance_field.{hpp,cpp}`):**
   - Replaced Wave 4's binary tension-closure reflex with a continuous 3-response appraisal law `[g_settle, g_deepen, g_disengage]` over the 4D internal evidence vector `[relev, novelty, dh_signed, open_tension]`.
   - **Curiosity-amplifying discovery:** Relevant observations that leave or increase cause ambiguity (`dh_signed <= 0.05`, `g_deepen > g_settle`) *increase* epistemic tension and reset habituation rather than extinguishing curiosity; confirmatory entropy-dropping observations settle tension proportionally to `g_settle`.
   - **Strict inquiry-only `xsig` provenance:** Added `ConcernSlot::from_inquiry` so `c05_cross_stream_sig_hits` counts exclusively inquiry-derived resonance (dropping generic `82,612` down to clean inquiry-only `55–110`).
3. **Versioned Device-Resident GPU `SignificanceField` (`v4/common/v4_sig_device.hpp`, `v4/backends/cuda_sig_kernels.cuh`, `cuda_backend.cu`):**
   - Implemented a warp-uniform 128-thread/item fused CUDA kernel (`sig_query_batch_kernel`) reading a ~188 KiB `DeviceSigBankSnapshot` resident in RTX 3080 Ti L2 cache, uploaded **only when `bank_version_` changes** (zero per-batch weight transfers!).
4. **Rich 18-Chapter Narrative Holdout — *The Riverbend Almanac* (`v4/tools/extract_v4_world_dev_c05_long.py`):**
   - Completely disjoint world (`108` chronological events + `54` silence beats + `6` nonlinguistic look locations, train-only *Meadowbrook* PCA) covering confirmatory solvable mysteries, multi-hop deepening mysteries, unanswerable threads, and `FICTIONAL_WORLD` folktales, yielding **`81–139` clean prospective transitions per 60s run** (`316–348` across 3 seeds).

### 7.2 Empirical Results
- **Matched 60s GPU vs. CPU `SignificanceField` A/B on 18-Chapter *Riverbend Almanac* (`x299 gpu0`, `world_step_ms=350`, `obs=108`, `leaks=0`, `nf=0`):**

| Arm | `prosp` | Wall / Active Comm/s | `dmon` SM% (max) | `prep_ctx_sig` | `prep_catalog` | `overlap%` | `sel_err` / `p1_err` / `p2_err` | Inq. Hits | `endo` / `xrdv` / `xsig` |
|---|---:|---|---:|---:|---:|---:|---|---:|---|
| **`W5_GPU_SIG`** | `81` | `4,828 / 5,045` | **`19.7% (39%)`** | **`4.53 s (2.07×)`** | `9.83 s` | `60.3%` | **`0.4120`** / `0.5324` / `0.4217` | **`7 / 10 (70.0%)`** | `3 / 2 / 110` |
| `W5_CPU_PAR_SIG` | `95` | `5,172 / 5,384` | `16.9% (26%)` | `9.37 s` | `10.63 s` | `68.8%` | `0.4389` / `0.5600` / `0.4031` | `8 / 12 (66.7%)` | `2 / 0 / 64` |

*(Measured crossover insight: `W5_GPU_SIG` cuts `prep_ctx_sig_ms` `2.07×` and lifts SM% to `19.7%` peak `39%`; chaining `stream_sig_` into `stream_compute_` via `cudaStreamWaitEvent` instead of host sync is the clear next step to recover the remaining `8.5%` overlap.)*

- **3-Seed 18-Chapter *Riverbend Almanac* Developmental Evaluation (`x299 gpu1`, seeds `961–963`, forked from 15-min `W2_L0`, `leaks=0`, `nf=0`):**

| Mode (3-Seed Mean / Total) | Total `prosp` | Mean `sel_err` | Mean `p1_err` | Mean `p2_err` | Inq. Hits (Prec.) | `coex` / `xrdv` / `xsig` | Total `endo_rev` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`native` (W5 differentiated + coexisting)** | **`348`** | **`0.4088`** | **`0.5150` (3/3 seeds!)** | **`0.3961` (3/3 seeds!)** | **`15 / 25 (60.0%)`** | **`6 / 2 / 55`** | **`11`** |
| `off` (no inquiry) | `316` | `0.4201` | `0.5544` | `0.4121` | `0 / 0` | `0 / 0 / 0` | `11` |
| `random` (random foraging) | `317` | `0.4498` | `0.5554` | `0.4322` | `6 / 14 (42.9%)` | `7 / 1 / 5` | `11` |

**Decisive Wave 5 Milestone:** Across **`348` clean prospective transitions** on a completely unseen 18-chapter narrative world, the integrated Wave 5 `native` individual beat BOTH `off` and `random` on **`sel_err` (`0.4088` vs. `0.4201`/`0.4498`), `p1_err` (`0.5150` vs. `0.5544`/`0.5554`, `3/3` seeds!), and `p2_err` (`0.3961` vs. `0.4121`/`0.4322`, `3/3` seeds!)**, achieved **`60.0%` inquiry target precision** and **`11×` higher inquiry-derived cross-stream modulation (`xsig = 55` vs. `5`)**, and **completely eliminated Wave 4's `endo_rev` suppression** (`endo = 11` matching `off = 11`).

### 7.3 Wave 5 Verification
- `make -C v4 check-headers` (`nvcc` OK with `v4_sig_device.hpp` and `cuda_sig_kernels.cuh`) and `make -C v4 run` (CUDA binary OK).
- `v4_test_c04_significance`: **PASS** under **ASan+UBSan** and **ThreadSanitizer** (`0` errors/races, `"V5EP"` round-trip verified).
- `v4_test_c04_engine_revival_asan`: **PASS** under **ASan+UBSan** (`steps=14820`, `+146%` vs. W2; `max_frontiers=64`, `endo_revivals=2`, `dormant_revivals=82`, `leaks=0`, `nonfinite=0`).

---

## 8. Wave 6 — Unified GPU/CPU Mathematical Contract, `racecheck` Safety, Controlled Staleness, Acquired `theta_epist` & 25K-Entry History Scaling

### 8.1 Unified Mathematical Contract & Verification ([wave6_gpu_contract_and_scale.json](campaign05_evidence/wave6_gpu_contract_and_scale.json))
Addressing the PI review of Wave 5's GPU kernel:
1. **Exact Shared Mathematical Contract (`v4_sig_device.hpp`, `cuda_sig_kernels.cuh`):** Unified GPU `sig_query_batch_kernel` to evaluate the **exact** CPU formulas for `cond[0..9]` (zero-centered `[-0.5, +0.5]` + `0.25` bias), `route_meta` (`eps=0.04`), `OP 0..5` (including `ROUTINE = normalize(0.75*z + 0.25*mu)`, `ASSOC = lift_to_256(W_fwd * xq)`, `RETRO`, `LATENT` with all `8×16` cached `member_key`s, and `EXPLORE`), and hot+deep `128`-cue conflict detection.
2. **Parallel Threadblock Scans & `racecheck` Safety:** Replaced serial thread-0 inner dot loops with 128-thread parallel cue, concern, and `8×16` latent-cause member scans, and fixed the shared-memory reuse barrier in `block_reduce_sum_128`.
   - **`v4_test_w6_gpu_parity_and_scale` (`B = 16`, `89` cues, `12` concerns, `8` multi-member causes):** **`min_cos = 1.000000`**, `max_str_diff = 0.000000`, `max_bias_diff = 0.000000`, `ep_mismatches = 0`.
   - **NVIDIA `compute-sanitizer --tool racecheck`:** **`0 hazards displayed (0 errors, 0 warnings)`**.
3. **Controlled Snapshot Staleness & Upload Telemetry (`continuum_engine.cpp`, `cuda_backend.cu`):** Added a `100 ms` controlled staleness window (`V4_GPU_SIG_STALE_MS`). On 60s *Riverbend* (`W6_GPU_UNIFIED`, `39,032` batches), only **`326` snapshot uploads (`0.83%` of batches, `84.88 MiB` total = `1.41 MiB/s`)** occurred — keeping `prep_ctx_sig_ms = 4.71 s` (**`2.0×` faster than 4-core CPU** even with the full 128-cue + 128-member contract!), `4,946.6` wall comm/s (`5,131.5` active), `19.9%` GPU SM% (`max 33%`), `inflight_wait = 0.07 s`, `quiet = 2.04 s`, `leaks = 0`, `nf = 0`.
4. **Native Developmental Learning for `theta_epist[3×4]` (`significance_field.cpp`):** Implemented zero-oracle causal adaptation in `observe_transition()` driven by lived subsequent surprise on inquiry-derived concerns (`c05_epist_law_updates = 2` on 60s *Riverbend*, lifting `endo_rev = 5`, `hits = 7/11 = 63.6%`, `xsig = 406`).
5. **Large-History `SlabStore` Scaling (`N_cold = 500 → 5,000 → 25,000`):** Verified flat $O(1)$ synchronous latency for lock-free multi-query async deep-memory discovery vs. linear `--exact-cold-scan`:
   - `N_cold = 500`: `0.445` vs. `1.225 ms/batch` (`2.8×`)
   - `N_cold = 5,000`: `0.517` vs. `12.880 ms/batch` (`24.9×`)
   - `N_cold = 25,000`: **`0.531` vs. `79.436 ms/batch` (`149.7×`)**

### 8.2 Wave 6 Verification
- `make -C v4 check-headers` (`nvcc` OK) and `make -C v4 run` (CUDA binary OK).
- `v4_test_c04_significance`: **PASS** under **ASan+UBSan** and **ThreadSanitizer** (`0` errors/races).
- `v4_test_w6_gpu_parity_and_scale`: **PASS** (`min_cos = 1.000000`, `0` racecheck hazards, `149.7×` scaling at `25K` cold summaries).
