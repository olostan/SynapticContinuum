# EXP-0012 SO-13 — Final Scientific Report: Continuing Laboratory Organism, Activity-Silent Dynamics & Nonlinguistic Relational Priors

- **Charter:** [Issue #73](https://github.com/olostan/SynapticContinuum/issues/73) · **Branch:** `experiment/exp-0012-so13-laboratory-organism` (single research PR; never self-merged)
- **Base `main` SHA:** `48d009c839a6fb0c0842e3c0d0ad6f651a43eb85` (verified at launch)
- **Strict 2-Commit Prospective Provenance (`0` post-freeze edits to existing frozen source/spec paths across all 4 waves):**
  - **Wave 1 (Core Continuing Organism + `T=16k` + Separate-OS-Process Ckpt):** Freeze `c73442c` $\to$ Sealed Results `afb0ea1`
  - **Wave 2 (Feedforward-Gated $\text{Ca}^{2+}$ `u_fac` + Selected-Transient Reset + Mid-Life Reversal):** Freeze `833a248` $\to$ Sealed Results `7a899ee`
  - **Wave 3 (W3A Exploratory Multi-Model LLM Geometry + W3B Sealed Scalar Shape Transfer):** Freeze `a689320` (W3A already complete at W3B freeze) $\to$ Sealed Results `d54eb26`
  - **Wave 4 (W4A Exploratory Text-Derived RKD Extraction + W4B Sealed Transductive Relational Transfer):** Freeze `60ac927` (W4A already complete at W4B freeze) $\to$ Sealed Results `8e9e27a`
- **Clock, Resources & Audit Scope (`$0.00` Cloud Spend):**
  - `T0 = 2026-12-13T00:49:56-08:00`. Owner extended authorization until `10:00 PST`; heavy work stopped early at `~01:35 PST` (`~45m`) by scientific judgment after completing 4 coherent waves (preserving concrete unresolved branches for SO-14 rather than manufacturing disconnected runs; see `SO13_DECISION_LOG.md`).
  - **Private 2-Node Fleet:** **M5 Pro** (18c, 64 GiB RAM, Apple `clang++`, PyTorch 2.11 MPS, cached `Qwen/Qwen3-0.6B`) + **x299** (i9-10920X 24t, 61 GiB RAM, `g++ 15.2.0`, NVIDIA **RTX 3080 Ti 12GB** running `Qwen/Qwen3-4B` + **RTX 3060 12GB** running `HuggingFaceTB/SmolLM2-1.7B-Instruct` in parallel).
  - **Artifacts:** `18` compact committed JSONs (`17` sealed run/extraction JSONs + `1` observatory trace summary `w2_trace_summary_119401.json`; `< 700 KiB` total, largest `78 KiB`).
  - **AG Sampled Clean-Checkout Audit (`git archive 60ac927`):** Rebuilt Wave 4B on M5 Pro and matched `112/112` sampled W4B numeric fields (`2` roots × `7` arms × `8` metrics) with `max_abs_diff = 0.0000000000` (AG self-audit of W4B subset, not independent reproduction or full-suite CI).
  - **Operational Scope Note:** Terms such as *activity-silent facilitation*, *trajectory geometry*, and *voluntary engagement* are strictly operational labels for bounded dynamical variables in C++20 simulations and frozen LLM hidden states. **No claim of consciousness, subjective feeling, universal law, or complete autonomous causal loop is made.**

---

## 1. Authoritative PI-Reconciled Scientific Synthesis (Established vs Partial vs Confounded vs Falsified)

This report incorporates all corrections from the consolidated PI scientific review ([PR #74 review #7678019157](https://github.com/olostan/SynapticContinuum/pull/74#issuecomment-7678019157)). Frozen sources, prospective specs, and sealed JSONs are preserved untouched.

### 1.1 Wave 1 (`c73442c -> afb0ea1`, `n=16` `T=4k` M5+x299 + `n=8` `T=16k` x299)
- **Established (Engineering & Bounded Ecology):** `SC13Organism` operated continuously through `T=4,000` (`16/16` finite, `QT=0.995`, `AB=0.989`) and `T=16,000` (`8/8` finite, `QT=0.988`) without resets, host Booleans, cue re-presentation, or task labels. Separate-OS-process save/restore (`ckpt_save` $\to$ exit $\to$ `ckpt_resume`) matched uninterrupted runs on selected organism digest and world counters (`8/8` W1 roots), and observatory tracing ON vs OFF matched (`2/2` roots).
- **Partial (`H-S13.2`):** Resumption gain (`+0.00993` vs `NO_FACILITATION -0.06490`) exceeded the `+0.030` floor, **but** resumption specificity (`0.01794`) **missed** the preregistered `> 0.020` floor. Verdict: **PARTIAL**, not PASS.
- **Confounded (`H-S13.3`):** Numeric floors passed (`CH_I/S = 0.750/0.250`, `EXP_D = 6.42/1.49`), **but intervention specificity is confounded**: `apply_matched_sham` caps deep/facilitation displacement at `0.5 * norm` and injects remaining perturbation into sensory adaptation `b_s` with clipping. Consequently, mean deep-state displacement was much larger in `TRAJ_INTERVENE` than `SHAM_MATCHED` (**W1: `0.7553` vs `0.2705`**; W2A: `1.3709` vs `0.5029`; W2B: `1.2400` vs `0.4800`). Preserving state norm is not equal displacement in the causal target subspace.
- **Prospectively Falsified (`H-S13.4`):** Our own washout falsifier (`washout_resid < 0.05`) caught a self-sustaining `u_fac` attractor (`maxWR = 4.289`), falsifying durable-weight attribution in Wave 1.

### 1.2 Wave 2 (`833a248 -> 7a899ee`, `n=16` W2A `T=4k` + `n=16` W2B `T=8k` Mid-Life Reversal)
- **Established (`H-W2.1`, Scoped):** Feedforward-gated presynaptic $\text{Ca}^{2+}$ loading (`ca_in = max(0, ff - 0.05), tau_fac = 25.0`) eliminated the Wave 1 washout residual across all 32 roots (`maxWR = 0.0038` W2A, `0.0071` W2B `< 0.05`), with close agreement between 120-tick washout (`DV`) and **selected-transient reset, frozen-plasticity readout** (`WO`; e.g., W2B pooled `0.008986` vs `0.008907`), plus `4/4` separate-OS-process checkpoint parity. *Scope caveats:* `zero_transient_states()` does not reset `pe_ema`, `prev_pe_ema`, `tag_dd`, `last_action`, `RNG`, or `tick` (so `WO` is not 100% isolated synaptic weights); and because `ff` can include top-down priming from `R_deep`, exponential decay is conditional on zero loading rather than a proof that all attractors are mathematically impossible.
- **Falsified / Negative (`H-W2.2`, `H-W2.4`, Endogenous Resumption & Choice Specificity):**
  - **W2A `H-W2.2` FALSIFIED:** `SC13_FULL` `WO_I = 0.00774` was **below** `SHAM = 0.02508` (`NO_RECIPROCAL = 0.03038`).
  - **No confirmation of corrected endogenous resumption or choice specificity:** Under strictly transient W2 `u_fac`, `SC13_FULL` resumption was negative (`W2A -0.12362` vs `NO_FACILITATION -0.06704`; `W2B -0.18961` vs `-0.07580`), and W2B choice divergence was tied (`0.4375 / 0.4375`, exposure `2.239 / 1.799`).
  - **W2B `WHO` (`0.00964 / 0.00177`, `5.45x`) is scoped and partial:** It is a small unsigned readout difference on the compositional probe (not verified accurate transfer), exceeded in absolute magnitude by `NO_RECIPROCAL` (`0.01108`) and `NO_MUSHROOM` (`0.01174`), and its fork window (`1200–2800 + 70`) occurs **entirely before** the `t = 4,000` reversal (so `WHO` is unrelated to world reversal).
  - **W2B `H-W2.4` FALSIFIED for `SC13_FULL`:** `SC13_FULL` failed positive post-shift gap (`-0.0289`), while `NO_RECIPROCAL` (`+0.0474`) and `NO_SILENT_PLAST` (`+0.0117`) achieved slight positive post-shift gaps, contradicting any claim of a "universal" avoidance trap. Separate seed bands and pre-shift forks cannot isolate reversal's causal contribution.
  - **Yoke & Baseline Limits:** The yoked branch suppresses actions (`suppress_action = true`), removing efference/eligibility updates, so `wo_exposure_val` and `wo_state_val` are **not** an additive causal mediation decomposition. `GRU_ONLINE` W2 `wo_*` fields were uncomputed (`N/A`, not `0.0000` evidence), its recurrent weights were fixed (only valence/action heads trained), and thresholds/habituation differed; `LP_EXPLORER` and `RANDOM_DRIFT` had no causal forks (`N/A`).
  - **Bottom Line on W1–W2:** **No complete closed causal loop** (endogenous resumption $\to$ unconfounded self-selected choice $\to$ durable isolated-weight reorganization) was established.

### 1.3 Wave 3 (`a689320 -> d54eb26`, W3A Exploratory + W3B Sealed `n=16`)
- **W3A (Descriptive / Exploratory Empirical Geometry, Not a Universal Reasoning Law):** Already completed prior to the W3B freeze. Tokenized hand-written coherent, repetitive, interrupted, and random-word texts and ran teacher-forced forward passes (no endogenous generation) across `Qwen3-0.6B` (M5 Pro MPS `fp32`), `Qwen3-4B` (x299 RTX 3080 Ti `bf16`), and `SmolLM2-1.7B-Instruct` (x299 RTX 3060 `bf16`). Measured participation ratio (`PR`) and multi-lag cosine autocorrelation depend on token sequence, length, lexical repetition, model family, and final layer normalization. `L100` is the final hidden state (not vocabulary logits or a discrete linguistic bottleneck), and `L85` is an intermediate language-conditioned representation (not proven prelinguistic).
- **W3B (`H-W3.2` Prospectively Falsified, `n=16`):** Using hardcoded 6D summary targets (`LLM_ORDERED_SHAPE`, `LLM_SHUFFLED_TIME`, `RUMINATION_SHAPE`) with an inverse-quadratic score (`1 / (1 + 0.15 * d^2)` over `(C1-C12)/(|C1|+0.05)`, `(C1-C4)/(|C1|+0.05)`, and `PR/W`) to tune 5 scalar organism knobs failed to beat controls after teacher withdrawal (`LLM_ORDERED_SHAPE` `BvH=+0.2265, WO=0.0031/0.0043` vs `LLM_SHUFFLED_TIME +0.3175, 0.0151/0.0098`, `RUMINATION_SHAPE +0.2616, 0.0154/0.0065`, `NATIVE_SCRATCH +0.1955, 0.0143/0.0141`). This falsification is scoped to the tested 6D scalar critic, not proof that all scalar critics can only act as persistence knobs.

### 1.4 Wave 4 (`60ac927 -> 8e9e27a`, W4A Exploratory + W4B Sealed `n=16`)
- **Accurate Characterization:** Wave 4A/4B is an **offline text-derived transductive relational initialization** in a **separate externally scheduled harness** (NOT the shared W1/W2 continuing life), aiding **outcome-label-held-out** transfer after complete teacher withdrawal (zero runtime language and zero native dependence on model geometry is a genuine positive!).
- **Exact Scope & Limitations:**
  - W4A encoded **all 16** text descriptions and mean-centered across all 16; W4B evoked all 16 native orthogonal cues on clones and wrote mapped pairwise relations (`r_ij > 0.18`) into `w_dd_mat` BEFORE the lifetime, with host-supplied correspondence and externally scheduled `±0.65` synthetic outcome scalars on 8 `exp` cues regardless of chosen action. The other 8 cues are **outcome-label-held-out**, not unseen cues/families or independent semantic discovery.
  - `held_behav_gap` measures max action-drive on frozen suppressed-action probes, NOT executed voluntary behavior.
  - **`H-W4.1` (Numeric Pooled Floors Pass, With Control Scope Caveats):** Pooled `n=16` `RKD_QWEN4B_L85` (`+0.06419`) and `RKD_SMOLLM2_L85` (`+0.07030`) exceeded `RKD_SHUFFLED` (`+0.02305`) and `NATIVE_SCRATCH` (`+0.00955`). However, `RKD_SHUFFLED` permuted `Qwen3-4B` only (no model-specific `SmolLM2` shuffle, no lexical/graph prior baseline), and identical matrix entries + L1 row cap do not guarantee identical realized synaptic weight distributions. `RKD_Q4_NO_SILPLAST` achieved higher Q4 valence/action gap (`+0.07247 / +0.02188`), showing the static prior is sufficient here (no evidence silent plasticity is necessary in W4B).
  - **`H-W4.3` (Mixed Small Depth Effect):** Intermediate `L85` exceeded final hidden state `L100` on valence gap for both pooled models (`+0.06419 vs +0.05452` Q4; `+0.07030 vs +0.06732` Smol), **but** Q4 `L85` action drive (`+0.01622`) was *below* `L100` (`+0.01669`).
  - **`H-W4.2` (Post-Positive Floor Met, Reversal Unverified):** All arms (including `NATIVE_SCRATCH` and `RKD_SHUFFLED`) reached `1.0000` post-positive sign on item `#2` after 6 host-supplied `+0.65` encounters (`override_shift = +0.459..+0.511`). Because item `#2`'s pre-encounter sign was not committed and no condition required an initially negative sign, `16/16` post-positive does **not** establish `16/16` contradicted-prior reversals (pre-existing positive vs genuine reversal is unknown).

---

## 2. Quantitative Sealed Evidence Tables (All Pooled `n = 16` Cross-Host Results)

### 2.1 Wave 1 (`c73442c -> afb0ea1`, Pooled `n=16` M5 Pro + x299, `T=4,000`)
| Arm (`n=16`, `T=4k`) | `Fin` | `QT` | `AB` | `BvH` | `RES` (`RSp`) | `CH_I/S` | `Deep dL2 I/S` | `DV_I/S` | `HO_I/S` | `maxWR` | Reconciled Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `SC13_FULL` | 16/16 | 0.995 | 0.989 | `+0.138` | `+0.010` (`+0.018`) | 0.750/0.250 | 0.755/0.271 | 0.0186/0.0034 | 0.0154/0.0031 | **4.289** | H1/H6 pass; **H2 partial**; **H3 confounded**; **H4 falsified** |
| `NO_RECIPROCAL` | 16/16 | 0.993 | 0.971 | `+0.616` | `-0.007` (`+0.057`) | 0.750/0.562 | — | 0.0227/0.0064 | 0.0230/0.0060 | 4.614 | Strong ecology |
| `NO_FACILITATION` | 16/16 | 0.996 | 0.997 | `+0.147` | `-0.065` (`+0.046`) | 0.125/0.312 | — | 0.0019/0.0007 | 0.0013/0.0002 | 0.000 | Loop drops w/o `u_fac` |
| `NO_SILENT_PLAST` | 16/16 | 0.995 | 0.989 | `+0.233` | `+0.003` (`+0.043`) | 0.562/0.375 | — | 0.0068/0.0023 | 0.0050/0.0022 | 3.700 | Reduced readout diff |
| `GRU_ONLINE` | 16/16 | 0.910 | 0.989 | `+0.060` | `+0.021` (`+0.020`) | 0.000/0.000 | — | 0.0000/0.0000 | 0.0000/0.0000 | 0.000 | Fixed recurrent weights |
| `LP_EXPLORER` | 16/16 | 0.592 | 0.983 | `+0.285` | N/A | N/A | N/A | N/A | N/A | N/A | Strong curiosity baseline |
| `RANDOM_DRIFT` | 16/16 | 0.512 | 0.988 | `-0.070` | N/A | N/A | N/A | N/A | N/A | N/A | Chance baseline |

*Long-horizon `T=16,000` (`n=8`, x299, `119201..119208`): `SC13_FULL` `8/8` finite, `QT=0.988`, `BvH=+0.455`, `RES=+0.041` (`RSp=+0.145`) vs `NO_FACILITATION -0.074`, with the same W1 attractor `maxWR=4.238`.*

### 2.2 Wave 2 (`833a248 -> 7a899ee`, Pooled `n=16` W2A `T=4k` & `n=16` W2B `T=8k` Mid-Life Reversal)
| Arm (`n=16` Pooled) | W2A `maxWR` | W2A `RES` | W2A `WO_I / WO_S` | W2B `maxWR` | W2B `Pre -> Post BvH` | W2B `CH_I/S` | W2B `WO_I / WO_S` | W2B `WHO_I / WHO_S` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SC13_FULL` | 0.0038 | `-0.124` | `0.0077 / 0.0251` (Falsified) | 0.0071 | `+0.304 -> -0.029` (Fail) | `0.438/0.438` | `0.0089 / 0.0056` | `0.0096 / 0.0018` |
| `NO_RECIPROCAL` | 0.0071 | `-0.123` | `0.0304 / 0.0136` | 0.0081 | `+0.302 -> +0.047` | `0.375/0.188` | `0.0128 / 0.0103` | `0.0111 / 0.0052` |
| `NO_FACILITATION` | 0.0000 | `-0.067` | `0.0032 / 0.0041` | 0.0000 | `+0.171 -> -0.064` | `0.062/0.125` | `0.0012 / 0.0018` | `0.0010 / 0.0008` |
| `NO_SILENT_PLAST` | 0.0076 | `-0.150` | `0.0045 / 0.0082` | 0.0080 | `+0.217 -> +0.012` | `0.500/0.625` | `0.0041 / 0.0023` | `0.0014 / 0.0005` |
| `NO_MUSHROOM` | 0.0044 | `-0.101` | `0.0075 / 0.0211` | 0.0071 | `+0.277 -> -0.028` | `0.500/0.375` | `0.0091 / 0.0045` | `0.0117 / 0.0014` |
| `GRU_ONLINE` | 0.0000 | `+0.030` | N/A (uncomputed) | 0.0000 | `+0.079 -> -0.095` | `0.062/0.000` | N/A (uncomputed) | N/A (uncomputed) |
| `LP_EXPLORER` | N/A | N/A | N/A (no fork) | N/A | `+0.194 -> -0.083` | N/A | N/A | N/A |
| `RANDOM_DRIFT` | N/A | N/A | N/A (no fork) | N/A | `-0.002 -> -0.051` | N/A | N/A | N/A |

### 2.3 Wave 3A (Exploratory Descriptive LLM Geometry) & Wave 3B (`d54eb26`, `n=16` Falsification)
| Model (Host / GPU / Dtype) | `COH` `C1-C12` / `PR_norm` | `SHUF` `C1-C12` | `RUM` `C1-C12` / `PR_norm` | Final Hidden `L100` `PR` vs `L90%` `PR` (`COH`) |
|---|---|---|---|---|
| `Qwen3-0.6B` (M5 Pro MPS `fp32`) | `+0.114` / `0.511` | `-0.002` | `-0.148` / `0.100` | `16.7` vs `25.1` |
| `Qwen3-4B` (x299 3080 Ti `bf16`) | `+0.137` / `0.494` | `-0.001` | `-0.110` / `0.141` | `14.4` vs `24.5` |
| `SmolLM2-1.7B` (x299 3060 `bf16`) | `+0.120` / `0.439` | `-0.002` | `-0.132` / `0.108` | `8.0` vs `25.2` |

- **Wave 3B (`n=16`, `H-W3.2` FALSIFIED):** `LLM_ORDERED_SHAPE` (`BvH=+0.2265, WO=0.0031/0.0043`) trailed `LLM_SHUFFLED_TIME` (`+0.3175, 0.0151/0.0098`), `RUMINATION_SHAPE` (`+0.2616, 0.0154/0.0065`), and `NATIVE_SCRATCH` (`+0.1955, 0.0143/0.0141`).

### 2.4 Wave 4B (`60ac927 -> 8e9e27a`, Pooled `n=16` M5 Pro + x299, Separate Harness, Teacher Withdrawn)
| Arm (`n=16` Pooled) | `ExpAcc` | `HeldAcc` | `HeldGap` | `ActDriveGap` | `PostPos` | `OverrideShift` | `maxWR` | Reconciled Scope |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `RKD_SMOLLM2_L85` | 1.000 | 0.6016 | `+0.0703` | `+0.0206` | 1.0000 | `+0.5105` | 0.0419 | Numeric H-W4.1 pass (no Smol-specific shuffle) |
| `RKD_SMOLLM2_L100` | 1.000 | 0.5859 | `+0.0673` | `+0.0167` | 1.0000 | `+0.5066` | 0.0419 | Final hidden state |
| `RKD_QWEN4B_L85` | 1.000 | 0.5781 | `+0.0642` | `+0.0162` | 1.0000 | `+0.4998` | 0.0419 | Numeric H-W4.1 pass; `ActDrive` < L100 |
| `RKD_QWEN4B_L100` | 1.000 | 0.5703 | `+0.0545` | `+0.0167` | 1.0000 | `+0.4843` | 0.0420 | Final hidden state |
| `RKD_Q4_NO_SILPLAST` | 1.000 | 0.5547 | `+0.0725` | `+0.0219` | 1.0000 | `+0.4794` | 0.0406 | Static prior sufficient in tested setting |
| `RKD_SHUFFLED` (Q4) | 1.000 | 0.5312 | `+0.0230` | `+0.0122` | 1.0000 | `+0.4933` | 0.0419 | Q4-only permuted control |
| `NATIVE_SCRATCH` | 1.000 | 0.5156 | `+0.0095` | `+0.0113` | 1.0000 | `+0.4592` | 0.0419 | Blank-slate baseline |

---

## 3. Concise Causal-Claim Ledger (Reconciled)

| Claim / Area | Observed | Inferred (Scoped) | Alternative / Confound | Intervention / Control | Limit / Status |
|---|---|---|---|---|---|
| **Bounded Continuing Ecology & Persistence** | `16/16` W1, `8/8` `T=16k`, `32/32` W2 finite (`QT>0.98`, `AB>0.97`); `12/12` separate-OS-process ckpt & `4/4` `trace_check` matched selected organism digest + counters. | Joint state serializes/restores cleanly across OS processes; observatory has zero measured perturbation on selected digest/counters. | `state_digest()` omits world/world-RNG, `cfg`, `i_s/i_d`, `pred_s/err_s`, `w_in/w_sd`, `tag_dd`, `act_elig`, `pe_ema`. | Separate OS process `ckpt_save`/`ckpt_resume` + `trace_check`. | **ESTABLISHED (scoped engineering milestone)**; full byte-hash of all fields remains future work. |
| **W1/W2 Closed-Loop Causal Chain (L1–L4)** | W1 `RES +0.010` (`RSp 0.0179 < 0.020`), `maxWR=4.289`; W2 `maxWR<=0.0081`, W2A `WO 0.0077 < 0.0251` sham, W2B `CH 0.438/0.438`, `RES -0.190`, `WHO 0.0096/0.0018` (`NO_RECIP 0.0111`, `NO_MUSH 0.0117`). | Feedforward-gated `u_fac` eliminates W1's washout residual; unsigned compositional readout diffs persist after selected-transient reset in W2B. | Sham caps deep displacement (`0.5*norm`) & redirects excess to `b_s` (unequal deep displacement); `zero_transient_states()` leaves `pe_ema`/`tag_dd`/RNG; yoked suppresses actions; W2B fork is pre-shift. | `apply_matched_sham`, `NO_FACILITATION`, `NO_SILENT_PLAST`, `zero_transient_states()`, yoked branch. | **PARTIAL / CONFOUNDED / MIXED** — **no complete closed causal loop established**. |
| **Mid-Life Reversal (W2B)** | `SC13_FULL` `Pre +0.304 -> Post -0.029`; `NO_RECIPROCAL +0.047`; `NO_SILENT_PLAST +0.012`; `GRU -0.095`; `LP -0.083`. | `SC13_FULL` failed positive post-shift reversal; non-universal across ablations. | Separate seed bands & pre-shift fork cannot isolate reversal; avoidance reduces re-sampling. | Mid-life `shift_tick=4000`, `NO_MUSHROOM`, `GRU_ONLINE`, `LP_EXPLORER`. | **FALSIFIED for `SC13_FULL` (`H-W2.4`)**. |
| **W3A/W3B LLM Trajectory Geometry & Scalar Transfer** | Descriptive teacher-forced forward passes across 3 LLMs show distinct `C1-C12` & `PR` regimes; W3B `LLM_ORDERED_SHAPE` failed to beat shuffled/rumination/scratch (`n=16`). | Tested 6D global scalar summary critic did not transfer useful dynamics to unseen `MicrocosmWorld`. | W3A depends on hand-written text, length, lexical repetition & LayerNorm; `L100` is final hidden state, not logits; W3B used hardcoded summaries. | `LLM_SHUFFLED_TIME`, `RUMINATION_SHAPE`, `NATIVE_SCRATCH`. | **W3A DESCRIPTIVE / EXPLORATORY; W3B FALSIFIED (`H-W3.2`)**. |
| **W4A/W4B Transductive Relational Prior** | W4B `Q4 L85 +0.0642` & `Smol L85 +0.0703` beat `Q4_SHUF +0.0230` & `SCRATCH +0.0095` on outcome-held-out cues after teacher withdrawal; `16/16` post-positive on item `#2` (`shift +0.50`). | Offline text-derived transductive pairwise relational initialization aids outcome-label-held-out transfer with zero runtime language. | Transductive all-16 encoding/cloning; host-scheduled `±0.65` outcomes; `Q4`-only shuffle; `ActDrive` mixed (`L85 < L100` on Q4); `NO_SILPLAST` higher (`+0.0725`); item `#2` pre-sign unlogged. | `RKD_SHUFFLED` (Q4), `NATIVE_SCRATCH`, `L85` vs `L100`, `NO_SILPLAST`, contrary encounters. | **SCOPED PARTIAL POSITIVE** (transductive prior, separate harness, reversal unverified). |

---

## 4. Roadmap Gate Assessment (Unchanged — No Premature Promotion)

- **G1 (`PROVISIONAL`, engineering precursor strengthened):** Bounded mixed-lifetime stability (`T=4k..16k`), separate-OS-process save/restore (`12/12` selected digest + counters), and read-only observatory (`4/4` `trace_check`).
- **G2 (`SCOPED / PROVISIONAL`, mixed scoped evidence):** Washout residual cured in W2 (`maxWR < 0.01`), but endogenous resumption, same-subspace sham specificity, W2A durability, and W2B post-shift reversal remain unresolved; no complete causal loop established.
- **G3 (`PROVISIONAL`, unchanged)** · **G4 (`PARTIAL`, outcome-held-out transductive prior precursor only in W4B; zero runtime language)** · **G5 (`OPEN`, unchanged)** · **G6 (`NOT ASSESSED` — continuing single-organism seam established as a precursor, not integrated autonomy).**
