# EXP-0012 SO-09 — Scientific Report: Grow an Experience-Grounded Inner World (Epochs A–D Reconciled)

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (PR `#63` updated against `main`; **NOT merged** by agent)
- **Charter, Reproducibility Addendum & PI Review:** [`#62`](https://github.com/olostan/SynapticContinuum/issues/62) · [`#62#issuecomment-7507322203`](https://github.com/olostan/SynapticContinuum/issues/62#issuecomment-7507322203) · [`#63#issuecomment-7510303363`](https://github.com/olostan/SynapticContinuum/pull/63#issuecomment-7510303363)
- **Accepted Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` (**0 bytes diff** across all frozen SO-01..SO-08 artifacts)
- **Branch:** `experiment/exp-0012-so09-inner-world`
- **Four Strictly Disjoint, Immutable Prospective Freeze Checkpoints (Zero Retuning):**
  1. **Epoch A (`c21f6cc9`, sealed `109001..109008`, evidence `54abdc20`, `37/37` audited `PASS`):** `HFC`, `DeltaModField`, `MetaPlasticMLP v2`, 4 baselines, `MultimodalHFC` (Vision/Audio/Text), Real-Substrate Education (`Qwen3-0.6B`), and Live Async Expression. *(Preserved untouched with all PI `#7510303363` scope qualifications below.)*
  2. **Epoch B (`2190f5d6`, sealed `109101..109108`, evidence `323ce79b`, `15/15` audited `PASS`):** 5-session `LifelongHFC`, Python `ActiveHFCSubstrate`, scheduled-probe live readout, and `MetaPlasticV3`. *(Preserved untouched; PI `#7510303363` identified B1.2 dormant separation failure, B3 periodic tie, scheduled-probe readout, and Python proxy limits — all directly resolved in Epochs C & D.)*
  3. **Epoch C (`0341f89b`, sealed `109201..109208`, evidence `74362340`, `6/6` audited `PASS`, `0 errors, 0 warnings`):** Unified 4-distractor equal-opportunity priority replay + causal priority transplant + integrated C++ `AutonomousHFC` (`so09_c1_autonomous_hfc.cpp`), 120-relation 12-session real capacity pressure (`DYNAMIC_SMART_64` vs `FIFO_RING_64` vs `DYNAMIC_GROW_256` + isolated dormant recall + matched 12-session baselines + exact-multiset education, `so09_c2_lifelong_v2.cpp`), true every-tick continuous-stream expression (`so09_c3_stream_server.cpp` + `so09_c3_true_event_live.py`, `2,588` real ticks), and fresh isolated public CLIP regeneration (`b1c69e94...` bit-exact).
  4. **Epoch D (`35d00269`, sealed `109301..109308`, evidence `f3837a25`, `3/3` audited `PASS`, `0 errors, 0 warnings`):** Single persistent C++ `AutonomousHFC` life where self-chosen quiet consolidation drives novel future action decisions (`so09_d1_integrated_world.cpp`), genuinely distinct non-Hopfield `PredictiveCodingField` alternative architecture (`so09_d2_predictive_coding.py`), and every-tick `EVENT_QWEN_L22` v2 (`so09_d3_event_live_v2.py`, `2,582` real ticks).
- **Verified Campaign Clock & Budget (ORIGINAL CUTOFF — NO EXTENSION, `$0.00` Cloud Spend):**
  - `T0 = 2026-12-07T21:39:49-08:00` (`2026-12-08T05:39:49Z`) · **Original Heavy Cutoff (`T0 + 480 min`):** `2026-12-08T05:39:49-08:00` (`13:39:49Z`)
  - **Actual Heavy Finish (Epoch D):** `2026-12-08T01:18:31-08:00` (`~219 / 480 min` elapsed; `$0.00` cloud spend)
- **Complete Reproducibility & Provenance Index:**
  - Portable Reproduction Guide: [SO09_REPRODUCE.md](SO09_REPRODUCE.md) (all CLI flags verified against actual parsers; fresh isolated CLIP regeneration `b1c69e94...` bit-exact; clean `git archive 0341f89b` on x86_64 Linux `lenobox_cpu` verified `0` warnings & `0.0` separate-process resume diff)
  - Append-Only Discovery & Decision Log: [SO09_DISCOVERY_LOG.md](SO09_DISCOVERY_LOG.md) · Discovery Traces (`24` files): [configs/so09_discovery/](configs/so09_discovery/)
  - Machine-Readable Dataset Recipes (`18` files + verbatim `Qwen3-0.6B` curriculum): [configs/datasets/](configs/datasets/) · Zero-Drift SHA-256 Manifest: [so09_manifest.yaml](so09_manifest.yaml) · Living Idea Commons: [ideas/README.md](../../ideas/README.md) · Handoff: [SO10_HANDOFF.md](SO10_HANDOFF.md)

---

## 1. Reconciled Candidate-Specific Gate Verdicts (`ROADMAP.md`, PI `#7510303363`-Aligned)

No specialist collage: each gate verdict applies strictly to the named frozen candidate and scope, explicitly preserving all PI qualifications and honest nulls.

| Stage / Gate | Candidate Law / Config | Reconciled SO-09 Verdict | Verified Sealed Evidence (`n=8` Untouched Roots) | Remaining Causal Gaps & Honest Nulls |
|---|---|---|---|---|
| **S1 / G1** | `AutonomousHFC` (`0341f89b`/`35d00269`) & `LifelongV2` (`0341f89b`) | **`PASS`** *(scoped to C++ CPU mixed-lifetime stability & separate-process full-state resume)* | `is_finite_all=true`, runtime `idle_sw_calls=0`, **full-state separate-OS-process disk resume + 20-tick post-resume trajectory `max_abs_diff = 0.0`** verified on both ARM64 macOS (`m5_heavy`) and x86_64 Linux (`lenobox_cpu` clean `git archive 0341f89b`, `0` warnings). | No CUDA port of `HFC`/`LifelongV2`; cross-arch x86_64 vs ARM64 `numpy` world generation is statistical (not bitwise) parity. |
| **S2 / G2** | `AutonomousHFC` (`0341f89b`/`35d00269`) & `PredictiveCodingField` (`35d00269`) | **`PROVISIONAL PASS`** *(strong scoped evidence for priority consolidation -> novel decision; explicit graph still stronger on 2-hop magnitude)* | **Epoch C1 (`109201..109208`, 4-distractor):** `priority_replay` `pre=-0.1329 -> post=+0.3978` (`+0.5307` gain) beats `round_robin (+0.1025)` & `LINEAR_WITH_REPLAY (+0.1673)`; `priority_transplant` (memory fixed!) flips consolidation to Chain 2 (`+0.3743` vs `-0.1599`). **Epoch D1 (`109301..109308`, ONE persistent C++ life, zero scripted warmup):** `a1c1_wslow=+0.0517`, `a2c2_wslow=+0.0901`, **`dec2=0.938 (15/16)`**, **`dec4=0.875`** vs **`YOKED_NO_REST` (`dec2=0.312, dec4=0.000`)**, `tv=0.045` (`3.7x` < `PASSIVE_MATCHED_REST 0.165`), `NEURAL_PRIORITY_TRANSPLANT` degrades to `dec2=0.562, tv=0.218`. **Epoch D2 (`PredictiveCodingField`, zero Hopfield K/V bank):** `post_chain1=+0.3791` (`+0.6818` gain), `post_rev_new=+0.1357`, `false_disc=0.0`, `ctx_min=+0.8902` (vs `no_mult_ctx -0.7934`). | Explicit `GRAPH_WITH_REPLAY` (`+0.9781`, `dec2=1.000`) still dominates by magnitude; `PASSIVE_MATCHED_REST` reached `dec2=0.875` at `T=160` (at 3.7× noisy-TV waste); host supplies discrete cue/action step boundaries. |
| **S3 / G3** | `MultimodalHFC` (`c21f6cc9`) | **`PROVISIONAL / PARTIAL`** *(engineered cached Vision/Audio/Text pairs; raw streaming open)* | **Epoch A (`109001..109008`, 3 independent ports):** `xmodal_2hop_1step=+0.2626` (vs `no_idle=-0.0234`), `late_naming_1step=+0.1439`, `xmodal_ctx_min=+0.4351`, `xmodal_paired_rev=1.000`. | Uses paired cached frozen latents + synthetic nonspeech audio features (not asynchronous raw streaming video/audio); `mm_baselines.json` was pooled. |
| **S4 / G4** | `LifelongV2` (`0341f89b`) + `Qwen3-0.6B` Curriculum | **`OPEN`** *(real substrate, exact-multiset controls & wrong-prior correction verified; W2 vs fresh-init interference open)* | **Epoch C2 (`109201..109208`, `DYNAMIC_SMART_64`, `24` offline `Qwen3-0.6B` episodes vs `160` deterministic scalar feedback events, `teacher_calls_test=0`):** `EDU_TSCL` `pre_wrong=-0.4441 -> post=+0.4498` (`+0.8939` gain), `curric_2hop=+0.3087`, `retained_w1_2hop_after_w2=+0.1697` (beats `EXACT_MULTISET_SHUFFLED_ORDER=+0.0314`, `REHEARSAL=+0.1529`, `ZERO_FEEDBACK_TSCL=+0.1616`). | **Honest Nulls:** `EXACT_MULTISET_BLOCKED_ORDER (+0.1793)` slightly edged `EDU_TSCL (+0.1697)` on W1 retention; `EDU_TSCL` vs `ZERO_FEEDBACK_TSCL` on W2 is near-null (`+0.0972 vs +0.0925`); `FRESH_INIT` still leads `w2_post_rev` (`+0.0163 vs -0.0032`) & `w2_2hop_settled` (`+0.1667 vs +0.0972`) under `M=64` interference. |
| **S5 / G5** | `so09_c3_stream_server` + `EVENT_QWEN_L22` v2 (`35d00269`) | **`PROVISIONAL PASS`** *(true every-tick continuous-stream detection, exact flips & low quiet FA verified; disclosed linear->prefix bridge)* | **Epoch D3 (`109301..109304 -> 109305..109308`, `2,582` real ticks, `2,518` quiet ticks, ZERO target write at query, ZERO oracle phase on `step_tick`, `hardcoded_rest_guard=false`, `refractory_ticks=8`, saved `.pt` ckpt `3311cbf6...`, `mean_ticks_during_gen=11.59`, `bg_tick_errors=[]`):** `EVENT_QWEN_L22` **`event_recall=1.0000` (`32/32`)**, **`event_precision=0.8649`**, **`quiet_fa_per_100_ticks=0.1986`**, **`event_exact_acc=0.6875`**, **`same_cue_b1_exact_c1_to_c1new=1.0000` (`4/4`)**, **`same_cue_x_ctxA_vs_ctxB_exact=0.7500` (`3/4`)** — crushing `RATE_MATCHED_PERIODIC (0.0)`, `DECODER_ONLY (0.0)`, `SHUFFLED_STATE (0.0312)`. | `EVENT_LINEAR_OBSERVER` (`event_exact_acc=0.7500`, `b1=1.00`, `ctx=0.75`) still slightly beats `EVENT_QWEN_L22` (`0.6875`); `EVENT_QWEN_L22` uses a disclosed out-of-fold `linear_prefix_bridge=true`; `quiet_episode_fa_rate=0.1111` (not strictly `0.0`). |
| **S6 / G6** | `LifelongV2` (`0341f89b`) | **`NOT ASSESSED`** *(strong 12-session 120-relation capacity-pressure prerequisite; multi-domain open autonomy open)* | **Epoch C2 (`109201..109208`, `120` CLIP relations / `12` sessions, 4-distractor, separate-OS-process 20-tick resume `0.0` diff):** `DYNAMIC_SMART_64` (`smart_evictions=59.0`, `consolidated_insertions=3.0`) achieved `s3_2hop=+0.2230`, `s4_3hop=+0.0849`, `s6_rev=+0.3220`, `s7_ctx=+0.1159`, **`s12_dormant_separation=+0.4450`** (`+0.3570` vs untrained `-0.0881`, strictly unique targets), crushing `FIFO_RING_64` (`s3=-0.0356`, `s4=-0.0879`, `s12_sep=+0.1004`) and `LIFELONG_LINEAR_REPLAY` (`s12_sep=+0.1683`). | Single domain; `LIFELONG_GRAPH_REPLAY` still achieves higher raw dormant separation (`+0.8153`, though it fails 1-step multi-hop `-0.0933 / -0.1038`); multi-domain autonomous lifecycle open for SO-10. |

---

## 2. Epoch C & Epoch D Sealed Holdout Tables (`109201..109208` & `109301..109308`, `0 Errors / 0 Warnings`)

### 2.1 Track C1 & D1 — Unified 4-Distractor Equal-Opportunity Priority Replay & Quiet-to-Decision Integration

| Track / Arm (`n=8` Untouched Sealed Roots, 4-Distractor Margin) | `pre -> post` / `a1c1_wslow` | `a2c2_wslow` / `post_c2` | `false_disc` | `tv_frac` | **`dec2`** | **`dec4`** |
|---|---:|---:|---:|---:|---:|---:|
| **C1 `AutonomousHFC` `priority_replay` (`109201..109208`)** | `-0.1329 -> +0.3978` | `+0.0340` (RR) | `0.125` | — | — | — |
| C1 `AutonomousHFC` `round_robin` / `no_idle` | `+0.1025` / `-0.1329` | `+0.0340` | — | — | — | — |
| **C1 `AutonomousHFC` `priority_transplant` (memory fixed!)** | **`-0.1599`** | **`+0.3743`** | — | — | — | — |
| C1 `LINEAR_WITH_REPLAY` / `HOPFIELD_ONLY` / `GRAPH_WITH_REPLAY` | `+0.1673` / `+0.4012` / `+0.9781` | RR: `-0.004`/`+0.401`/`+0.493` | — | — | — | — |
| **D1 `ACTIVE_AUTONOMOUS_HFC` (`109301..109308`, ONE C++ life)** | **`+0.0517`** | **`+0.0901`** | — | **`0.045`** | **`0.938`** | **`0.875`** |
| D1 `YOKED_NO_REST` *(exact same obs, passive rest)* | `-0.0795` | `-0.0447` | — | `0.045` | **`0.312`** | **`0.000`** |
| D1 `NEURAL_PRIORITY_TRANSPLANT` *(internal priority swapped)* | `-0.0233` | `-0.0146` | — | `0.218` | `0.562` | `0.562` |
| D1 `PASSIVE_MATCHED_REST` / `LINEAR_WITH_REPLAY` / `GRAPH_WITH_REPLAY` | `+0.049` / `-0.014` / `+0.975` | `+0.098` / `-0.007` / `+0.935` | — | `0.165` / — / — | `0.875` / `0.625` / `1.000` | `0.875` / `0.500` / `1.000` |

### 2.2 Track D2 — Non-Hopfield Alternative `PredictiveCodingField` vs `AutonomousHFC` (`109301..109308`)

| Candidate / Arm (`109301..109308`, Exact 4-Distractor World) | `pre_c1 -> post_c1_wslow` | `post_rev_new_wslow` | `false_disc_old` | **`ctx_min`** |
|---|---:|---:|---:|---:|
| **`PredictiveCodingField` `priority_replay` (ZERO Hopfield K/V bank)** | **`-0.3027 -> +0.3791`** (`+0.6818`) | **`+0.1357`** | **`0.000`** | **`+0.8902`** |
| `PredictiveCodingField` `round_robin` / `no_idle` | `+0.3348` / `-0.3027` | — | `0.000` / `0.250` | `+0.8918` |
| `PredictiveCodingField` `no_mult_ctx` | — | — | — | **`-0.7934`** |
| `AutonomousHFC` `priority_replay` *(exact same world)* | `+0.3707` (`+0.5217`) | `-0.0857` | `0.250` | — |

### 2.3 Track C2 — 120-Relation 12-Session Capacity Pressure (`109201..109208`)

| Regime / Baseline (`109201..109208`, 120 Relations, 4-Distractor) | `s3_2hop_1step` | `s4_3hop_1step` | `s7_ctx_min` | `s12_dormant` | `s12_untrained` | **`s12_sep`** |
|---|---:|---:|---:|---:|---:|---:|
| **`DYNAMIC_SMART_64`** *(`59.0` evict, `3.0` ins)* | **`+0.2230`** | **`+0.0849`** | **`+0.1159`** | **`+0.3570`** | `-0.0881` | **`+0.4450`** |
| `FIFO_RING_64` *(naive ring buffer)* | `-0.0356` | `-0.0879` | — | `+0.0271` | `-0.0733` | `+0.1004` |
| `DYNAMIC_GROW_256` *(`123.25` active slots)* | `+0.2230` | `+0.0849` | — | `+0.3638` | `-0.0908` | `+0.4546` |
| `LIFELONG_GRAPH_REPLAY` / `LIFELONG_LINEAR_REPLAY` | `-0.0933` / `-0.0907` | `-0.1038` / `-0.1237` | — / `-0.2410` | — / `+0.0289` | — | `+0.8153` / `+0.1683` |

### 2.4 Track C3 & D3 — True Every-Tick Continuous-Stream Expression (`~2,585` Real Ticks, Zero Target Write at Query)

| Arm (`109301..109304 -> 109305..109308`, `2,582` Real Ticks) | `recall` | `prec` | `q_fa/100` | **`exact_acc`** | **`b1_exact`** | **`ctx_exact`** |
|---|---:|---:|---:|---:|---:|---:|
| **`EVENT_QWEN_L22` v2** *(`ckpt: 3311cbf6...`, `ticks=11.59`)* | **`1.0000`** | **`0.8649`** | **`0.1986`** | **`0.6875`** | **`1.0000`** | **`0.7500`** |
| `EVENT_LINEAR_OBSERVER` | `1.0000` | `0.8649` | `0.1986` | `0.7500` | `1.0000` | `0.7500` |
| `RATE_MATCHED_PERIODIC` | `0.0000` | `0.0000` | `1.4694` | `0.0000` | `0.0000` | `0.0000` |
| `DECODER_ONLY` / `SHUFFLED_STATE` | — / `0.0938` | — / `0.0526` | — / `2.1446` | `0.0000` / `0.0312` | `0.0000` | `0.0000` |

---

## 3. Preserved Epoch A & B Summary + Reconciled PI `#7510303363` Qualifications

- **Epoch A (`c21f6cc9`, `109001..109008`, `37/37 PASS`, immutable `54abdc20`):** `HFC` `rev=1.000`, `w2=1.000`, `2hop_1step=+0.0805` (vs `no_idle=-0.0017`, `no_proto=-0.1594`), `ctx_min=+0.4489` (vs `no_mult_ctx=-0.4175`); `DeltaModField` `2hop_1step=+0.0241` (`K=12` prototype interference confirmed); `MetaPlasticMLP v2` `rev=1.000` (honest null on local MLP residual); `MultimodalHFC` `xmodal_2hop_1step=+0.2626`, `late_naming=+0.1439`. *PI Qualifications Recorded:* Epoch A `HFC` used round-robin silent replay and 1-distractor margin vs baselines' 4-distractor margin with `step_silent=no-op` (resolved in Epoch C1/D1).
- **Epoch B (`2190f5d6`, `109101..109108`, `15/15 PASS`, immutable `323ce79b`):** `LifelongHFC` `s3_3hop_1step=+0.0967`; `MetaPlasticV3` `ctx_min=+0.3083`, `2hop_1step` null (`+0.0036 vs +0.0039`). *PI Predeclared Failures Recorded:* B1.2 dormant separation `0.1527 < 0.20` (non-isolated `V1`, fixed in Epoch C2 `+0.4450`), B3 periodic alert tie `0.15` & scheduled probe readout (fixed in Epoch C3/D3 every-tick stream `0.6875 vs 0.0000`), `fixed_64_cap` null on `<64` slots (fixed in Epoch C2 `120` relations), `ActiveHFCSubstrate` was a simplified Python proxy (fixed in Epoch C1/D1 integrated C++ `AutonomousHFC`), `LIFELONG_LINEAR/GRAPH` unrun on 5-session Epoch B (run on 12-session Epoch C2).

---

## 4. Reproducibility & Fleet Hygiene Verification (`#7507322203`)

- **Fresh Public CLIP Regeneration (ZERO cache reuse):** `so06_s3_vision_extract.py --seed 6001` into `$HOME/sc-fresh-regen-so09/vision` reproduced `vision_clip_zca.bin` **BIT-EXACT** (`b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`), enabling full end-to-end reproduction from GitHub `main` + declared public HuggingFace revisions (`configs/so09_discovery/c4_fresh_regen_repro.json`).
- **Clean-Archive x86_64 Linux Verification (`lenobox_cpu`):** Verified `git archive 0341f89b` builds (`0` warnings) & separate-OS-process `0.0` diff resume; `SO09_REPRODUCE.md` updated against actual CLI parsers across Epochs A–D.
- **Fleet Hygiene:** `0` bytes diff on all frozen SO-01..SO-08 + Epochs A/B/C/D raw artifacts; `0` files `> 1 MiB` under `runs/`; all 3 node leases `FREE`; `0` orphan processes; `$0.00` cloud spend; PR `#63` updated; **NOT merged**.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
