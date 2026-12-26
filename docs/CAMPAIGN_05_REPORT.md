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
4. **Next Frontier:** Wire `query_native_inquiry()` directly into `ContinuumEngine`'s live `OrganHub` (`WAITING_FOR_ORGAN`) loop during multi-hour chronological story lives with a bounded nonlinguistic observation port, and investigate tighter resolution-aware inquiry gating so mundane pauses remain quiet even while a distant thread stays open.
