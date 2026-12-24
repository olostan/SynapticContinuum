# SynapticContinuum V4 — Campaign 04 Scientific & Developmental Report

> **Path relocation notice (2026-12-24):** `experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/` was relocated to repository-root [`v4/`](../v4/) after Campaign 04 merged. Historical paths in this report are preserved as recorded at closeout.

**Issue:** [#107](https://github.com/olostan/SynapticContinuum/issues/107)  
**Branch:** `feat/v4-dev-campaign-04`  
**Pinned Starting Main:** `6f1a8798d0aa6dec7ada1119723ea2e830e172ff`  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 9` *(Phase 1 was `schema=8`, `V4SF v1`; Phase 2 upgraded to `schema=9`, `V4SF v2`)*, `V4AS v3`, `V4SF v2`  
**Roadmap Stage:** Developmental Stage 2 / 4 Advancement — *Acquired Significance, Retrograde Dormant Reactivation, and Native Situational Reinterpretation* (scoped advancement toward **G2** and **G4**; no automatic gate promotion claimed)  
**Precommitted Protocol:** [`docs/CAMPAIGN_04_PRECOMMIT.md`](CAMPAIGN_04_PRECOMMIT.md)  
**Decision Journal:** [`docs/CAMPAIGN_04_DECISION_JOURNAL.md`](CAMPAIGN_04_DECISION_JOURNAL.md)  
**Durable Idea Paper:** [`ideas/content-conditioned-significance-and-retrograde-revival.md`](../ideas/content-conditioned-significance-and-retrograde-revival.md) (`I52`)

---

## Executive Summary

Campaign 04 investigated how a single integrated Continuum can let accumulated experience and changing internal condition **give content-specific direction to its internal life** — spontaneously reactivating relevant dormant older experiences during silence without an external recall prompt, prioritizing competing possibilities selectively, and revising situation-specific interpretations that causally change later prospective behavior.

### Root-Cause Diagnosis of C03.5 Bottlenecks
Code-grounded audit of `continuum_v4` (`6f1a879`) identified four exact structural barriers:
1. **Content-blind modulation & blind round-robin scheduling:** `M6` was a 6D global scalar; `ContinuumEngine::step()` scheduled frontiers strictly by round-robin (`sched_cursor_`), and `lane_revive_budget_` was unread.
2. **Forward-only, content-blind endogenous associative trace (`AST`):** `ActivitySilentTrace` had only forward $W_{\text{obs}}$ and 2-hop $W_{\text{endo}}$, with no retrograde operator $W_{\text{rev}}$ to propagate newly acquired significance backward to dormant earlier experiences; `observe_endogenous_encounter` wrote only the frontier's own `head -> output` step on unfiltered RDV bucket collisions; and `mu_count >= 16` caused an early-life coordinate-frame snap stranding early memories.
3. **Missing scope inheritance on spawned child frontiers:** Live Vivarium inspection at `t=70s` caught that alt-branch child frontiers (`continuum_engine.cpp:2126`) never inherited `scope_id`/`scope_kind`/`time_domain_id`, leaving parked children with `scope_kind == 0 (UNKNOWN)`.
4. **No native situational interpretive state:** Epistemic revisions and prospective surprises did not update a fast, content-conditioned concern or latent-cause state.

### Discovered Solution Families (`runtime/significance_field.{hpp,cpp}`, `V4SF v1`)
Rather than committing to one rigid equation, we discovered and integrated **three selectable, scope-isolated native laws** (`--c04-sig-mode <cmod|latent|hybrid|sham|off>`) partitioned strictly by `(scope_bucket(scope_kind), time_domain_id)`:
1. **`CMOD_BIAST` (`L1`):** Content-conditioned concern prototypes (`sig ∈ [0,1]` priority strictly separated from `cred ∈ [-1,+1]` epistemic credibility and cadence-invariant `hab ∈ [0,1]` habituation) coupled to **Bi-Directional Gated Delta Fast-Weights** ($W_{\text{fwd}}, W_{\text{rev}}, W_{\text{endo}}$ in centered 64D + online 64D→256D lift $L_{\text{up}}$), with **unnormalized-norm confidence gating** on $W_{\text{rev}}$ (`retro_conf = clamp((||W_rev c|| - 0.20)/0.35, 0, 1)`) and **Mattar & Daw Need × Gain** retrograde dormant revival during silence.
2. **`LATENT_INTERP` (`L2`):** Gershman-inspired competing **situational latent causes** with posterior reweighting, member-linked retrospective revaluation, and `P2g`-style epistemic/concern gating.
3. **`HYBRID_DYN` (`L3`):** Dynamic state-dependent composition of `CMOD_BIAST` + `LATENT_INTERP` with **concern-gated heterogeneous law selection** (`P2b` leads routine unconcerned steps; `SignificanceField` overrides only when `sig_bias` reflects an active concern/revision), **content-conditioned frontier priority scheduling**, and **proximity-gated content-transferring cross-trajectory encounters**.

---

## 1. Headline Evidence

### A. Precommitted Mechanism Lab (`n = 64` Independent Roots, `SYNTH_CONE` + Real `EG2` `v4_world_dev_c04_eg2.bin`)
Evaluated across all 4 Charter dilemmas (`D1` Same-Cue Different-History + Distractor, `D2` Retrograde Dormant Reactivation & Reinterpretation in Silence, `D3` Depicted vs Direct Scope Isolation, `D4` Habituation to Legitimate Quiet & Reversal Recovery):

| Law (`REAL_EG2`, `n=64`) | `D1:Flip` | `D1:DstLk` | `D2:RevSp` | `D2:DnGain` | `D2:vsNoA` | `D3:Leak` | `D3:DepRet` | `D4:Quiet` | `D4:RevRec` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0_M6_FWD_AST` *(C03.5)* | 0.95 | +0.038 | +0.491 | **-0.153** | +0.197 | 0.117 | -0.158 | 0.94 | -0.150 |
| `B1_RECENCY_GLOBAL` | 1.00 | +0.028 | +0.004 | **-0.520** | -0.071 | 0.000 | +0.979 | 0.75 | -0.213 |
| `B2_SHAM_RETRO` | 0.98 | +0.023 | -0.012 | **-0.515** | -0.066 | 0.000 | +0.979 | 1.00 | -0.209 |
| `B3_NO_SILENCE` | 0.94 | +0.007 | 0.000 | **-0.795** | -0.117 | 0.000 | +0.999 | 1.00 | -0.098 |
| **`L1_CMOD_BIAST`** | 0.67 | +0.124 | **+0.827** | **+0.934** | **+0.794** | **0.000** | **+0.999** | 0.75 | +0.788 |
| **`L2_LATENT_INTERP`** | 0.73 | **+0.012** | +0.086 | **+0.852** | **+0.798** | **0.000** | **+0.999** | **1.00** | **+0.964** |
| **`L3_HYBRID_DYN`** | 0.75 | +0.108 | **+0.827** | **+0.958** | **+0.814** | **0.000** | **+1.000** | 0.75 | +0.871 |
| `B4_EXPLICIT_GRAPH` *(symbolic)* | 0.33 | -0.003 | 0.000 | +0.992 | +0.983 | 0.000 | +1.000 | 1.00 | +1.000 |

- **`H-C04.2` & `H-C04.3` CONFIRMED:** `L3_HYBRID_DYN` achieved `D2:DnGain = +0.958` (`+0.918` on `SYNTH_CONE`), approaching symbolic `B4_EXPLICIT_GRAPH` (`+0.992`) while crushing `L0` (`-0.153`), `B2_SHAM_RETRO` (`-0.515`), and `B3_NO_SILENCE` (`-0.795`) — a **`+1.75` cosine causal swing** from endogenous silent retrograde processing alone.

### B. Real-Language `EG2` Narratives — Completely Disjoint `holdout_c04` (`4` Unseen Stories / Dilemma)
Authored `768` unique non-repetitive real-language narrative items (`640` `train_dev` + `128` token-disjoint `holdout_c04`), extracted on `m5` via live `EG2MLXEncoder` (`min_live_cos = 1.0`, `pairwise_cos = 0.795 ± 0.041`):

| Law / Control (`holdout_c04`) | `RR:RevSp` | `RR:ProbeHit` | `RR:ShiftRev` | `SC:Flip` | `SC:SelGap` | `SC:DstLk` | `SD:DirLeak` | `SD:DepRet` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CMOD_BIAST` (`L1`)** | **+0.818** | 1.00 | +0.114 | **1.00** | +0.185 | +0.445 | 0.014 | **+1.000** |
| **`LATENT_INTERP` (`L2`)** | **+0.787** | 1.00 | **+0.323** | **1.00** | +0.190 | **+0.231** | 0.006 | **+0.998** |
| **`HYBRID_DYN` (`L3`)** | **+0.818** | 1.00 | +0.204 | **1.00** | **+0.223** | +0.496 | 0.012 | **+1.000** |
| `NO_SILENCE` *(ctrl)* | **+0.000** | 1.00 | +0.244 | 1.00 | +0.206 | +0.376 | 0.000 | +1.000 |
| `SHAM_CMOD` *(ctrl)* | **-0.018** | 0.00 | +0.000 | **0.00** | +0.000 | +0.000 | 0.250 | +0.000 |

- **Honest law complementarity:** `CMOD_BIAST` / `HYBRID_DYN` led spontaneous retrograde revival (`+0.818`), whereas `LATENT_INTERP` led real-language downstream shift (`+0.323`) and distractor immunity (`+0.231` vs `+0.496`). (Note: `SD:DirLeak = 0.006..0.014` reflects routine silence sweeps inside `DIRECT`; unit test `test_scope_isolation_and_retrograde_revival` verified **`0.0e+00`** cross-bank mutation from `DEPICTED` to `DIRECT`.)

### C. Matched-Prefix Surgical `W_endo`-Only Counterfactual Double Dissociation (`H-C04.4`)
Forked from matched-prefix `schema=8` checkpoints (`L0_HYBRID_FINAL` vs `L3_SHAM_FINAL`, both `obs=520`, `rev=66`, `seed=403`) onto completely unseen `holdout_c04` (`112` active obs, `290` prospective evaluations, `p2_err = 0.1944` identical across arms, `0` leaks, `0` non-finites):

| Counterfactual Arm (`holdout_c04`) | `prosp` | `sel_err` | `p1_err` | `p2_err` | `retro / quiet` | `prio_reorders` |
|---|---:|---:|---:|---:|---:|---:|
| **`CF1_HYBRID_NATIVE`** (L0 fork, active) | 290 | **0.2158** | **0.2653** | 0.1944 | 92 / 104 | **1,470** |
| `CF2_HYBRID_NO_SILENCE` (L0 fork, silence inhibited) | 290 | 0.2257 *(+0.0099)* | 0.2861 *(+0.0208)* | 0.1944 | 0 / 0 | 1,215 |
| `CF3_HYBRID_SHAM_MODE` (L0 fork, sham mode) | 290 | 0.2666 *(+0.0508)* | 0.4118 *(+0.1465)* | 0.1944 | 18 / 178 | 28 |
| `CF4_WENDO_TX_SHAM_TO_L0` (L0 body + surgical SHAM `W_endo`) | 287 | 0.2203 *(+0.0045)* | 0.2698 *(+0.0045)* | 0.1949 | 92 / 103 | 960 *(-35%)* |
| **`CF5_WENDO_TX_L0_TO_SHAM`** (SHAM body + surgical L0 `W_endo`, **same policy as CF6**) | 290 | **0.2278** *(-0.0175 vs CF6)* | **0.2766** *(-0.0164 vs CF6)* | 0.1945 | 93 / 102 | **1,391** *(+39% vs CF6)* |
| `CF6_SHAM_NATIVE_TO_HYBRID` (SHAM body, identical `hybrid` policy) | 290 | 0.2453 | 0.2930 | 0.1944 | 93 / 103 | 998 |

- **Closes C03 PI Review B3 (with Phase-2 PI-3 Attribution Qualification):** Under matched prefix, matched cohort (`290` vs `290`), and matched post-fork policy (`retro=93` vs `93`), the Phase-1 `de1cd2e` transplant flag copied `W_endo` together with `concerns` and `causes` (now explicitly named `ENDO_ALL` in `V4SF v2`). See **Section 4.F** below for the Phase-2 10-arm surgical decomposition separating `WENDO_ONLY`, `CONCERNS_ONLY`, `CAUSES_ONLY`, `META_ONLY`, and `ENDO_ALL`.

### D. Precommitted Fresh `n = 8` Confirmation (`seeds 501..508`, `32/32` Runs, Zero Leaks/Non-Finites)

| Arm (`n=8`, `seeds 501..508`, `46` live revisions) | Host / Backend | `sel_err` | `p1_err` | `p2_err` | `mode_disp` | `prio_reorders` | `dormant_rev` | `window_ips` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HYBRID_DYN` (`L3`)** | `x299 cuda:0` | **0.2059 ± 0.0047** | **0.2810 ± 0.0193** | 0.1868 ± 0.0014 | **0.1325 ± 0.0195** | **2,596 ± 273** | 1.50 ± 2.78 | 3,690 ± 728/s |
| **`LATENT_INTERP` (`L2`)** | `lenobox CPU` | **0.2006 ± 0.0067** | **0.2789 ± 0.0127** | 0.1861 ± 0.0012 | **0.0766 ± 0.0077** | **4,478 ± 799** | **5.75 ± 2.19** | **6,855 ± 341/s** |
| `SHAM_CMOD` *(ctrl)* | `lenobox CPU` | 0.2442 ± 0.0033 | 0.3750 ± 0.0112 | 0.1834 ± 0.0013 | 0.1409 ± 0.0219 | 176 ± 107 | 0.00 ± 0.00 | 6,019 ± 2,196/s |
| `BASELINE_OFF` *(C03.5)* | `x299 cuda:1` | 0.2513 ± 0.0122 | 0.3784 ± 0.0151 | 0.1854 ± 0.0007 | 0.0625 ± 0.0374 | 0 | 0.00 ± 0.00 | 4,531 ± 945/s |

- **Live 180s developmental runs (`seed 401`):** `L0_HYBRID_LIVING` (`x299 cuda:0`: `sel_err=0.2125` vs `L1_BASELINE_OFF 0.2203`, `dormant_revivals=17` vs `3`, `cmod_endo_dormant_revivals=1`, `g_internal_triggers=65` vs `8`, `68.0%` quiet skips) and `L2_LATENT_LIVING` (`lenobox CPU`: `1.045M` committed, `5,326/s`, `dormant_revivals=33`, `cmod_endo_dormant_revivals=6`, `65.7%` quiet skips).
- **Integrity & Concurrency:** `v4_test_c04_significance` passed under **ThreadSanitizer (`-fsanitize=thread`)** with **0 data races**, verifying `0.0e+00` serialization round-trip, `0.0` cross-bank leak, and fail-closed rejection of `schema <= 7`; `make check-headers` passed under `g++ -Wall -Wextra -Werror` and `nvcc`.

---

## 2. Honest Limitations, Partial Results & Fleet Accounting

1. **Short-run vs Long-run `cmod_endo_dormant_revivals` (Partial `H-C04.1`):** In the 20s confirmation runs (`seeds 501..508`), `cmod_endo_dormant_revivals` was `0` (whereas total `dormant_revivals` was `5.75 ± 2.19` in `LATENT_INTERP` and `1.50` in `HYBRID_DYN` vs `0.00` in both `SHAM_CMOD` and `BASELINE_OFF`, and in the 180s runs `cmod_endo_dormant_revivals` reached `1`–`6`). Endogenous revival of parked frontiers requires a sufficiently populated dormant pool past cooldown with same-bank centered similarity `> 0.42`.
2. **Real-Language Distractor Sensitivity & `EG2` Geometry Ceiling:** On real-language `train_dev` `RETRO_REVAL` (`6` stories), `CMOD_BIAST` had negative mean `ShiftRev` (`-0.164`) while `LATENT_INTERP` was positive (`+0.063`, and `+0.323` on unseen `holdout_c04`), reflecting that single-sentence `EG2` embeddings have limited separation between a celebrant's later unrelated action and a prior claim. Richer contextual sensory organs (prefix-conditioned transformer hidden states) remain the natural next step for open-world narrative comprehension.
3. **`I50` LLM Feedback Remains Withheld:** Per Charter §4D, no external LLM appraisal feedback was wired into plasticity; all gains are 100% native.
4. **Fleet Breadth-First Allocation (Zero Redundant Hardware Parity):**
   - `m5` (Apple M5 Pro): Live `EG2MLXEncoder` extraction & verification (`min_live_cos = 1.0`) of the 768-item C04 real-language corpus.
   - `x299 cuda:0` (RTX 3080 Ti): `HYBRID_DYN` living individuals (`L0`), surgical counterfactual forks (`CF1/CF3/CF5`), and `n=8` fresh `HYBRID_DYN` confirmation (`501..508`).
   - `x299 cuda:1` (RTX 3060): `BASELINE_OFF` (`L1`), `SHAM_CMOD` matched-prefix twin (`L3`), counterfactual forks (`CF2/CF4/CF6`), and `n=8` fresh `BASELINE_OFF` confirmation (`501..508`).
   - `lenobox` (12c Ryzen CPU): `LATENT_INTERP` 180s living individual (`L2`) and `n=8` fresh `LATENT_INTERP` + `SHAM_CMOD` confirmation (`501..508`).
5. **Artifact Provenance:** Raw logs and `schema=8` checkpoints retained locally under `/mnt/work/v4_scratch/campaign04/`; fixture `v4_world_dev_c04_eg2.bin` (`SHA-256: 7430742cd188e0a887c278e7ce1dde845ed36ff11567e685bd5cde2b260f2eb1`), `v4_world_dev_c04_eg2_items.json` (`SHA-256: 128ea3f91d44079df6ae04e1b9d395b4750549b2716bd7ae9e306cbb2ab5e9ce`).

---

## 3. Recommended Next Directions Toward Vision

1. **Multi-Day Asynchronous Deep Recall + `SignificanceField`:** Connect `SignificanceField`'s concern prototypes and retrograde projections directly to a low-priority asynchronous cold/warm deep-recall worker (`VISION.md` lifetime-independent cost principle) so multi-hour/multi-day dormant memories outside the 64-cue ring can also be spontaneously revived.
2. **Contextual Sensory Organ Grounding:** Pair `LATENT_INTERP` + `HYBRID_DYN` with prefix-locked contextual organ representations (e.g., `Qwen3-4B` intermediate hidden states) to lift real-language `RETRO_REVAL` `ShiftRev` beyond frozen single-sentence `EG2`.
3. **Native Endogenous Expression Trigger (G5 Exploratory):** Use `SignificanceField`'s concern-surprise + retrograde-revival delta as a native, content-bearing initiation signal for a replaceable expression organ, with legitimate silence when `retro_quiet_skips` dominates.

---

## 4. Reopened Investigation (Phase 2 — `V4SF v2`, `schema=9`, Learned Heterogeneous Laws & PI Integrity Resolution)

Following PI review of `de1cd2e`, Campaign 04 was reopened as an active scientific investigation to (1) resolve all three PI integrity findings, (2) overcome the Phase-1 `NO_SILENCE` paradox, 64-cue ring ceiling, external-revision dependence, and short-lifetime limitations, (3) explore **GPU-feasible, dynamically learned heterogeneous computational laws**, and (4) observe sustained living individuals across all four fleet resources (`x299 cuda:0`, `x299 cuda:1`, `m5 Metal`, `lenobox CPU`).

### A. Resolution of PI Integrity Findings at `de1cd2e`
All three concrete findings are fixed and verified under **ASan + UBSan** and **ThreadSanitizer** (`0` memory errors, `0` leaks, `0` data races; [`v4_test_c04_significance.cpp`](../experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/apps/v4_test_c04_significance.cpp)):
1. **PI-1 (UAF in `SignificanceField::maybe_retrograde_sweep()`):** Snapshotted the active `ConcernSlot` fields by value and updated habituation *before* calling `deposit_concern_locked()`, eliminating reference invalidation across vector growth/replacement. Verified with forced-reallocation stress test under `ASan+UBSan` (`asan_realloc=ok`).
2. **PI-2 (Cross-Trajectory Donor Provenance Fallback):** Added `uint8_t scope_kind` to `TrajStep` (zero struct-size increase), populated both `scope_kind` and `time_domain_id` at every `append_step`, and enforced **strict fail-closed rejection** whenever donor provenance is missing (`scope_kind == 0 || time_domain_id == 0`) rather than substituting recipient context. Confirmed live: `L0_META_AUTO_LONG` filtered `86,726` invalid/distant cross-trajectory encounters vs `16,944` valid transfers; `L1_REVFREE_LONG` (`UNKNOWN` scope) recorded **`0`** cross-trajectory transfers.
3. **PI-3 (`W_endo`-Only Transplant Attribution):** Historical `de1cd2e` `CF4`/`CF5` are formally qualified as **`ENDO_ALL`** (`W_endo` + `concerns` + `causes`). `V4SF v2` separates surgical transplants into `--transplant-sig-part <full|wendo_only|concerns_only|causes_only|endo_all|meta_only>`, dissected on unseen `holdout_c04` in **§4.F** below. `V4C2` bumped to `schema_version = 9` with fail-closed rejection of `schema <= 8`.

### B. Deep Architectural Discovery Lab (`apps/v4_eval_c04_hetero_laws_lab.cpp`)
Four targeted mathematical breakthroughs were discovered and verified before runtime integration:
1. **Native Revision-Free Epistemic Conflict (`Familiarity × PredErr`, zero `is_revision` flags):** Achieved **AUROC `1.000`** (Contradiction vs Routine, vs raw cosine `0.800`) and **AUROC `0.780`** (Contradiction vs Topic Shift, vs raw cosine `0.450`).
2. **Direct-256D Retrograde Residual Memory (`W_endo_256[256×64]`, eliminating blurry `L_up`):** On completely disjoint real-language `holdout_c04`, `Direct256_Silence` achieved **`RevSp = +0.865`, `ShiftRev = +0.272`** — and **`Native_RevFree` (zero external revision flags) also achieved `ShiftRev = +0.272`** — vs **`NO_SILENCE = +0.000`**.
3. **Hot-64 + Budgeted Deep-1024 Associative Reservoir (strictly $O(1)$ `K=64` probes/sweep):** At `gap = 64..512` intervening steps, `HOT_64_RING` collapsed (`RevSp = +0.006..+0.082`) while `DEEP_1024_BUDGETED` sustained **`RevSp = +0.695..+0.771`, `DnGain = +0.672..+0.810`** even at **`gap = 512`** (8× beyond the 64-cue ring).
4. **GPU-Native Learned Heterogeneous Law Selection (`MetaLawRouter`):** A compact `6 × 10 = 60`-float contextual weight matrix $\Theta$ updated online via unbiased contextual Hedge from prospective outcomes starting from $\Theta = 0$ over $L = 6$ **warp-uniform, zero-branch** basis operators (`INERT`, `ROUTINE`, `ASSOC`, `RETRO`, `LATENT`, `EXPLORE`). Achieved **`0.0475–0.0737`** held-out error vs `SHAM_META_ROUTER` (`0.1785–0.2292`), `UNIFORM` (`0.2894`), and every fixed single law (`0.2290–0.4968`), spontaneously learning `QUIET_HAB → 0.86 INERT`, `NOVEL → ASSOC`, `AMBIG → LATENT`.

### C. Phase-1 `NO_SILENCE` Paradox Solved Inside Integrated `SignificanceField` (`V4SF v2`)
Re-evaluating [`v4_eval_c04_narrative_dilemmas.cpp`](../experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/apps/v4_eval_c04_narrative_dilemmas.cpp) on completely disjoint real-language `holdout_c04` (`4` unseen stories/dilemma):

| Law / Control (`V4SF v2`, `holdout_c04`) | `RR:RevSp` | `RR:ProbeHit` | `RR:ShiftRev` | `SC:Flip` | `SC:SelGap` | `SD:DirLeak` | `SD:DepRet` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CMOD_BIAST` (`L1`)** | **+0.837** | **1.00** | **+0.323** | 1.00 | +0.185 | 0.003 | **+1.000** |
| **`HYBRID_DYN` (`L3`)** | **+0.837** | **1.00** | **+0.321** *(was +0.025)* | 1.00 | **+0.223** | 0.002 | **+1.000** |
| **`LATENT_INTERP` (`L2`)** | +0.787 | **1.00** | +0.194 | 1.00 | +0.190 | 0.001 | +0.998 |
| `META_AUTO` *(20-step cold start)* | +0.837 | 1.00 | +0.090 | 1.00 | +0.223 | 0.004 | +0.916 |
| `NATIVE_REVFREE` *(0 ext rev flags)* | +0.108 *(+0.345 train)* | 1.00 | -0.079 | 1.00 | +0.223 | 0.004 | +0.916 |
| `NO_SILENCE` *(ctrl)* | **+0.000** | **0.50** | **+0.091** | 1.00 | +0.206 | 0.000 | +1.000 |
| `SHAM_CMOD` *(ctrl)* | -0.018 | 0.00 | +0.000 | 0.00 | +0.000 | 0.250 | +0.000 |

- **Result:** Replacing blurry `L_up` with Direct-256D `W_endo_256` reversed the Phase-1 `NO_SILENCE` paradox by **`+0.230` (`3.5×`)** (`HYBRID_DYN +0.321` vs `NO_SILENCE +0.091`, `ProbeHit 1.00` vs `0.50`). Cold-start `META_AUTO` requires >20 steps to specialize from $\Theta = 0$ (verified over sustained lifetimes in §4.D–E), and `NATIVE_REVFREE` requires a prior forward expectation on the contradicted cue before `Familiarity × PredErr` fires.

### D. Sustained 7-Min Living Individuals Across Full Fleet (`seed=701`, `420s`, `0` Leaks / `0` Non-Finites)

| Individual | Host / Backend | World Condition | `sel_err` | `p1_err` | `nat_conf` | `deep_res` | `deep_rev` | `endo_rev` | `quiet` | Learned `cmod_meta_law_w` `[IN, RT, AS, RE, LA, EX]` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`L0_META_AUTO_LONG`** | `x299` RTX 3080 Ti (`cuda:0`) | Full `train_dev` (`meta_auto`) | **0.1743** | **0.2925** | 60 | 413 | 5 | 25 | 3,613 | **`[0.231, 0.190, 0.057, 0.057, 0.404, 0.060]`** |
| **`L1_REVFREE_LONG`** | `x299` RTX 3060 (`cuda:1`) | **`--c02-strip-metadata`** (`0` ext rev) | 0.1840 | 0.4025 | **61** | **425** | **13** | **34** | 3,551 | **`[0.469, 0.302, 0.057, 0.057, 0.057, 0.057]`** |
| **`L2_M5_METAL_META_SHAM`** | **`m5` Apple M5 Pro (`metal`)** | Full `train_dev` (`meta_sham`) | 0.1755 | 0.3274 | 60 | 413 | 5 | 12 | 3,505 | `[0.129, 0.128, 0.206, 0.159, 0.248, 0.129]` |

- **Experience-Driven Law Divergence:** Starting from identical $\Theta = 0$, `L0` spontaneously specialized to **`LATENT = 0.404`** (situational-cause reinterpretation), whereas zero-metadata `L1_REVFREE_LONG` (`cmod_revision_updates = 0`) natively discovered **`61` epistemic conflicts**, **`13` deep revivals**, **`34` endogenous dormant revivals**, and adapted to **`INERT = 0.469, ROUTINE = 0.302`** — while `m5` Metal `L2_META_SHAM` remained flat/noisy and suffered `+0.0349` worse `p1_err`.
- **Trajectory-Level Semantic Microscopy ([`c04_trajectory_microscope.py`](../experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/tools/c04_trajectory_microscope.py), strictly prefix-aligned `anchor_seq <= max_public_release_seq`):**
  - Competing alternative semantic divergence (`mean_alt_cent_div`): **`0.4449`** (`L0`) > **`0.3759`** (`L1 revfree`) > **`0.3436`** (`L2 sham`).
  - **All 5 deepest revived trajectories in `L0` (`age = 380–453` obs ago — 7× deeper than the old 64-cue ring!)** were concrete `[RETRO_REVAL]` celebrant/claim episodes, including during the `t=140–160s` silence window (`t=150.3s`, `age=380 obs`: *"Felix paints a celebratory welcome banner for Hannah's grand expansion..."*) and post-world quiet (`t=185–195s`, `age=453 obs`: *"Sam tells neighbors along Oakwood Lane that he finally signed closing papers..."*). Even in zero-metadata `L1_REVFREE_LONG`, Continuum revived a **364-step-old** `[RETRO_REVAL]` celebrant event at `cos = 0.788`.

### E. Fresh `n = 8` Confirmation on `lenobox` (`seeds 601..608`, `60s` × `32` Runs)

| Mode (`n=8`, `lenobox` CPU) | `sel_err` | `p1_err` | `endo_rev` | `deep_rev` | `dormant_rev` | Mean `cmod_meta_law_w` `[IN, RT, AS, RE, LA, EX]` |
|---|---:|---:|---:|---:|---:|---|
| **`meta_auto`** | **0.1859 ± 0.0181** | **0.2956 ± 0.0198** | **2.25 ± 1.28** | 1.75 ± 0.89 | **110.0 ± 26.7** | **`[0.151, 0.146, 0.057, 0.057, 0.530, 0.057]`** |
| `meta_sham` *(ctrl)* | 0.1789 ± 0.0017 | 0.3449 ± 0.0135 | 2.13 ± 0.99 | 2.50 ± 0.93 | 57.1 ± 9.8 | `[0.179, 0.178, 0.146, 0.228, 0.134, 0.135]` |
| `hybrid` *(fixed)* | 0.2275 ± 0.0744 | 0.3126 ± 0.0697 | 1.25 ± 1.04 | 1.50 ± 0.93 | 67.8 ± 38.1 | `[0.167, 0.167, 0.167, 0.167, 0.167, 0.167]` |
| `off` *(baseline)* | 0.2082 ± 0.0038 | 0.3868 ± 0.0149 | 0.00 ± 0.00 | 0.00 ± 0.00 | 32.0 ± 79.4 | `[0, 0, 0, 0, 0, 0]` |

- **Paired contrasts (`n=8`):** `meta_auto` vs `off`: `p1_err` **`-0.0912` (`t = -14.55`, `8/8` wins)**, `sel_err` **`-0.0223` (`t = -3.23`, `7/8` wins)**, `endo_rev` **`+2.25` (`t = +4.97`, `7/8` wins)**. `meta_auto` vs `meta_sham`: `p1_err` **`-0.0493` (`t = -4.61`, `7/8` wins)**. *(Honest nuance: `meta_sham` slightly edged `meta_auto` on `sel_err` `0.1789` vs `0.1859`, `t=+1.11` n.s., because `meta_auto` overrides `P2b` 2.4× more frequently on active concerns, while `meta_auto` still beat `hybrid` in `7/8` seeds and `off` in `7/8` seeds.)*

### F. 10-Arm Surgical Part-Specific Counterfactual Dissection (PI-3 Resolution, Unseen `holdout_c04`)
Forked from sustained 7-min `schema=9` checkpoints (`L0` on `x299 cuda:0`, `L1` on `x299 cuda:1`, `L2_SHAM` on **`m5` Metal** — demonstrating cross-architecture `arm64/Metal → x86_64/CUDA` `schema=9` checkpoint portability!) onto completely unseen, token-disjoint `holdout_c04` (`112` obs, `0` leaks):

| Surgical Arm (`holdout_c04`, `seed=801`) | `sel_err` | `p1_err` | `endo_rev` | `deep_rev` | `w_endo` | `meta_w[LATENT]` |
|---|---:|---:|---:|---:|---:|---:|
| **`CF_NATIVE_META_AUTO`** (`L0` native) | **0.1804** | **0.2208** | 3 | 8 | 3.536 | 0.437 |
| **`CF_NATIVE_REVFREE`** (`L1` zero-metadata native!) | **0.1811** | 0.4546 | **12** | **13** | **6.504** | 0.180 |
| `CF_NO_SILENCE` (`L0`, silence inhibited) | 0.1921 *(+0.0117)* | 0.2378 *(+0.0170)* | 0 | 5 | 1.984 | 0.449 |
| **`CF_TX_META_ONLY`** (`L2_SHAM` + **ONLY 60-float $\Theta$ from `L0`**) | **0.1824** *(-0.0127 vs sham)* | **0.3371** *(-0.0596 vs sham)* | 0 | 7 | **4.342** | **0.441** |
| `CF_TX_FULL` (`L2_SHAM` + full `L0` `SignificanceField`) | 0.1866 | 0.3516 | 2 | 8 | 1.979 | 0.433 |
| `CF_TX_CAUSES_ONLY` (`L2_SHAM` + `L0` causes only) | 0.1941 | 0.3959 | 0 | 8 | 1.665 | 0.219 |
| `CF_NATIVE_SHAM` (`L2_SHAM` unmodified) | 0.1951 | 0.3967 | 0 | 8 | 1.642 | 0.096 |
| `CF_TX_CONCERNS_ONLY` (`L2_SHAM` + `L0` concerns only) | 0.2052 | 0.4089 | 0 | 8 | 1.782 | 0.214 |
| `CF_TX_WENDO_ONLY` (`L2_SHAM` + `L0` `W_endo_256` only) | 0.2080 | 0.3912 | 0 | 8 | 1.581 | 0.223 |
| `CF_TX_ENDO_ALL` (`L2_SHAM` + `W_endo+concerns+causes`) | 0.2304 | 0.4225 | 0 | 8 | 1.837 | 0.222 |

- **Headline Discovery of the Reopened Campaign:** On **completely token-disjoint unseen narratives**, transplanting episode-specific memories (`WENDO_ONLY`, `CONCERNS_ONLY`, `CAUSES_ONLY`, `ENDO_ALL`) *without* the learned law router does not transfer (and can hurt by `+0.010..+0.035`), whereas transplanting **ONLY the 60-float learned `MetaLawRouter` $\Theta$ (`CF_TX_META_ONLY`)** outperformed every other transplant arm — cutting `p1_err` by **`-0.0596`** and `sel_err` by **`-0.0127`** vs `CF_NATIVE_SHAM` while unlocking endogenous consolidation (`w_endo: 1.642 → 4.342`)! What transfers across completely new worlds is the **acquired computational law strategy itself**, while `W_endo_256` + `concerns` + `causes` provide within-world episodic reinterpretation.
- **Full 4-Resource Fleet Utilization (Phase 2):** `x299 cuda:0` (`L0_META_AUTO_LONG`, CF batch 1), `x299 cuda:1` (`L1_REVFREE_LONG`, CF batch 2), `m5` Apple M5 Pro Metal (`L2_M5_METAL_META_SHAM`), `lenobox` 12c CPU (`n=8` fresh confirmation `seeds 601..608`). Zero redundant cross-platform parity runs.

---

## 5. Final Scientific & Engineering Refinement (`5b59cea → HEAD`)

Following the PI's focused review of `5b59cea`, five targeted refinements were executed to harden prospective learning integrity, causal attribution of `META_ONLY`, semantic microscopy, and execution-cost characterization before final merge review:

### A. Prospective Learning Integrity & Watermark Corrections
1. **Strict Pre-Outcome Ordering of `observe_epistemic_event()` (`runtime/continuum_engine.cpp`):** At `5b59cea`, `ingest_world_packets()` called `significance_field_->observe_epistemic_event(cp.z256, ...)` *before* `observe_transition(prev_snap.z_256, cp.z256, ...)`, mutating `concerns`/`causes` with `cp.z256` prior to `MetaLawRouter` scoring its pre-outcome candidates. Moving `observe_epistemic_event()` strictly *after* `observe_transition()` eliminated this retrospective leak.
   - **Measured impact (honest qualification of §4.D–F):** Prior to this fix, the retrospective leak boosted `LATENT` weight to `0.40–0.67` on active regimes. Under strict leak-free pre-outcome scoring (`D_A`, `D_B` below), `MetaLawRouter` shifted active-stream weights toward conservative `INERT (0.46–0.56) + ROUTINE (0.37)` (because raw consecutive transitions in a multi-story stream include cross-story jumps) while retaining sharp regime differentiation into `QUIET_HAB` (`ASSOC 0.32 + RETRO 0.28–0.41`). Both prospective pre-outcome learning and retrospective post-outcome epistemic consolidation are now cleanly separated and preserved.
2. **Cross-Trajectory Watermark Propagation (`runtime/continuum_engine.cpp`):** Fixed `observe_cross_traj_transfer()` call site to propagate `max(om.max_public_release_seq, max(o_to.public_release_seq, o_from.public_release_seq))` (maximum causal watermark of both contributing endpoints). Re-verified under `ASan+UBSan` (`0` errors / `0` leaks).

### B. Matched-Policy, Frozen-Router & Cross-Individual `META_ONLY` Causal Validity Suite
To eliminate the post-fork policy confound in §4.F (`meta_auto` vs `meta_sham`) and separate **acquired $\Theta$ parameters** from **post-fork adaptation**, we added `--c04-freeze-meta-router`, trained two independent matched-prefix `x299 CUDA` donor/recipient pairs (`D_A/R_A` `seed=901`, `D_B/R_B` `seed=902`, `90s` each) under the **fixed leak-free prospective ordering**, and tested 10 matched-policy (`--c04-sig-mode meta_auto`) arms on unseen `holdout_c04` (`112` obs, `0` leaks):

| Validity Arm (`holdout_c04`, identical `meta_auto` post-fork policy) | `sel_err` | `p1_err` | `p2_err` | `meta_u` | `endo_rev` |
|---|---:|---:|---:|---:|---:|
| `A1_R_A_FROZEN_SHAM_THETA` (`R_A`, frozen sham $\Theta$) | 0.2162 | 0.2458 | 0.1813 | 359 *(frozen)* | 0 |
| **`A2_TX_DA_TO_RA_FROZEN`** (`R_A` + `D_A` `meta_only`, **frozen**) | **0.1862** *(-0.0300)* | 0.2583 | 0.1842 | 359 *(frozen)* | **4** |
| **`A3_TX_DB_TO_RA_FROZEN`** (`R_A` + cross `D_B` `meta_only`, **frozen**) | **0.1871** *(-0.0291)* | 0.2583 | 0.1835 | 359 *(frozen)* | **9** |
| `A4_R_A_ADAPT_NO_TX` (`R_A`, unfrozen, no donor $\Theta$) | 0.1846 | 0.2415 | 0.1802 | 448 | 5 |
| **`A5_TX_DA_TO_RA_ADAPT`** (`R_A` + `D_A` `meta_only`, unfrozen) | **0.1838** | 0.2591 | 0.1817 | 448 | **14** |
| `B1_R_B_FROZEN_SHAM_THETA` (`R_B`, frozen sham $\Theta$) | 0.1820 | 0.2318 | 0.1814 | 359 *(frozen)* | 0 |
| `B2_TX_DB_TO_RB_FROZEN` (`R_B` + `D_B` `meta_only`, **frozen**) | 0.1825 *(+0.0005)* | **0.2310** | 0.1818 | 359 *(frozen)* | **3** |
| `B3_TX_DA_TO_RB_FROZEN` (`R_B` + cross `D_A` `meta_only`, **frozen**) | 0.2005 *(+0.0185)* | 0.2630 | 0.1820 | 359 *(frozen)* | **4** |
| `B4_R_B_ADAPT_NO_TX` (`R_B`, unfrozen, no donor $\Theta$) | 0.2014 | 0.2518 | 0.1820 | 448 | 2 |
| **`B5_TX_DB_TO_RB_ADAPT`** (`R_B` + `D_B` `meta_only`, unfrozen) | **0.1943** *(-0.0071)* | **0.2458** *(-0.0060)* | 0.1827 | 448 | **6** |

- **Context-Sensitivity Verification (`apps/v4_eval_c04_meta_audit.cpp`):** Probing saved `schema=9` routers across 5 canonical internal conditions (`QUIET_HAB`, `ROUTINE_FAM`, `ACTIVE_CONCERN`, `HIGH_NOVELTY`, `HIGH_AMBIG`) confirmed genuine condition-dependent routing rather than static global collapse:
  - Fixed-prospective `D_A`: **`mean pairwise TV = 0.3099`**, `D_B`: **`TV = 0.3442`** (`QUIET_HAB → ASSOC 0.32 + RETRO 0.28–0.41` vs active regimes `INERT 0.46–0.56 + ROUTINE 0.37`).
  - Phase-2 `L0`: `TV = 0.3735`, `L1 revfree`: `TV = 0.5365`, vs `L2 sham`: `0.1962`.
- **Balanced Scientific Verdict on `META_ONLY`:** Under leak-free prospective ordering and strict matched-policy controls, transplanting ONLY the 60-float $\Theta$ reliably unlocked endogenous dormant revivals in **6/6** transplant arms (`0 → 3..9` frozen; `5 → 14` & `2 → 6` adapted), improved adapted `sel_err` on **2/2** pairs, and yielded strong frozen & cross-individual `sel_err` gains on Pair A (`-0.0300`, `-0.0291`), while frozen error on Pair B was recipient-dependent (`B2` tied `B1`, `B3` `+0.0185`). Training `MetaLawRouter` on concern/within-story weighted prospective losses rather than unfiltered cross-story jumps is the clear next improvement ([`I53`](../ideas/acquired-law-selection-and-metaplasticity.md)).

### C. Honest Semantic Microscopy & Revision-Free Conflict Audit
1. **Revision-Free Conflict Precision Audit (`v4_eval_c04_meta_audit.cpp`, real `train_dev`, `519` transitions, `0` external revision tags):** `Familiarity × PredErr` fired `68` times: **`TP (true is_revision) = 7`, `FP = 61`** (`28` ordinary routine, `33` other dilemma), **`Precision = 0.103`, `Recall = 0.106`** vs `BaseRate = 0.127`. Thus, the `61` native conflicts in `L1_REVFREE_LONG` are **familiar-but-unexpected transitions**, not verified semantic contradictions. Together with the integrated `holdout_c04` `NATIVE_REVFREE` `ShiftRev = -0.079` limitation (§4.C), this exposes a clear representational ceiling of frozen single-sentence `EG2` embeddings (weak entity-predicate negation separation and absent forward expectations on one-shot claims).
2. **Revival Instrumentation vs Historical-Anchor Projection:** Added `revival_origin` (`"none" | "rdv_dormant" | "cmod_endo_retro"`), `revival_from_deep`, `revival_source_seq` (the **matched parked frontier's `head_release_seq`**, not the selected reservoir cue's event identity; exact reservoir cue genealogy is not exported), and `revival_sim` to `MicroscopeCaptureV2` (`runtime/microscope.{hpp,cpp}`), keyed by full `(ns_epoch, local_seq)` trajectory identity with bounded FIFO retention (`kMaxRevivalProv = 512`) and snapshot-before-`push_back` memory safety verified under `ASan+UBSan` on real `ContinuumEngine` frontier vector growth (`apps/v4_test_c04_engine_revival_asan.cpp`). (Note: in §4.D, the `age = 380–453` obs entries were nearest-prior-anchor projections.)

### D. Honest Qualification & Measurement of Heterogeneous Execution Efficiency
- **Qualification:** In `V4SF v2`, `MetaLawRouter` and the 6 basis operators execute in **CPU-side preparation** (`runtime/significance_field.cpp`), all 6 operators are evaluated before mixing, and individual operators contain conditional guards. Earlier shorthand ("GPU-native / zero-branch") applies only to the mathematical structure of the `6×10` linear router + uniform basis-operator formulation, not the current C++ execution path.
- **Measured CPU Cost (`v4_eval_c04_meta_audit.cpp`, `2,000` queries, `x299` CPU):**
  - `CMOD_BIAST (hot-64)`: **`9.20–9.85 us/query`**
  - `LATENT_INTERP (hot-64)`: **`21.23–22.41 us/query`**
  - `HYBRID_DYN (hot-64)`: **`21.64–23.05 us/query`**
  - `META_AUTO (hot-64)`: **`70.18–74.04 us/query`** (`3.2×` `HYBRID_DYN`)
  - `META_AUTO (hot+deep, 455 cues)`: **`90.01 us/query`** (`3.9×` `HYBRID_DYN`)
- **Bottleneck & Practical Path (No Speculative Rewrite):** Profiling shows >55% (`~50 us/query`) of `META_AUTO`'s CPU cost comes from `detect_native_conflict_locked()` re-projecting up to `128` cues (`256` calls to `proj_c`) on every query, plus duplicate `W_endo_256` GEMV across `build_cond_vec` and `eval_basis_ops`. The clean next engineering path preserving batching, CPU/GPU overlap, and eventual consistency is: (1) cache pre-projected 64D cue keys in `DormantCue` (lazy refresh on `mu_count` doubling), (2) share `xq` and `W_endo_256 * xq` across condition extraction and basis evaluation, and (3) run the `<0.1 us` `6×10` router first to dispatch **sparse top-2** operators (or fuse `W_fwd`/`W_endo_256`/`L_up` into a batched microbatch GEMM on GPU).

### E. Durable Direction Captured
- Acquired computational law selection and metaplastic routing are captured as a dedicated ongoing research direction in **[`ideas/acquired-law-selection-and-metaplasticity.md`](../ideas/acquired-law-selection-and-metaplasticity.md) (`I53`)**, indexed in [`ideas/README.md`](../ideas/README.md). Ready for final PI merge review (no self-merge).
