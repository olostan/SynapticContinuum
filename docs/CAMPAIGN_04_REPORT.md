# SynapticContinuum V4 — Campaign 04 Scientific & Developmental Report

**Issue:** [#107](https://github.com/olostan/SynapticContinuum/issues/107)  
**Branch:** `feat/v4-dev-campaign-04`  
**Pinned Starting Main:** `6f1a8798d0aa6dec7ada1119723ea2e830e172ff`  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 8`, `V4AS v3`, `V4SF v1`  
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

- **Closes C03 PI Review B3:** Under matched prefix, matched cohort (`290` vs `290`), and matched post-fork policy (`retro=93` vs `93`), surgical `--transplant-sig-wendo-only` (leaving `W_fwd`, `W_rev`, `mu256`, `L_up`, `cues`, `ModelBank`, and `SlabStore` untouched) produced a clean bidirectional causal dissociation on unseen real-language narratives.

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
