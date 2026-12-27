# SynapticContinuum V4 — Campaign 08 Scientific & Developmental Report ("The Self-Developing Continuum")

**Issue:** [#120](https://github.com/olostan/SynapticContinuum/issues/120)  
**Branch:** `feat/v4-dev-campaign-08`  
**Starting `main`:** `3a37a8e1752bbd589afb67295c6980a4e4860ce6` (merged PR #119)  
**Durable Idea Paper:** [`ideas/first-class-temporal-operators-and-local-subspaces.md`](../ideas/first-class-temporal-operators-and-local-subspaces.md) (`I66–I68`)  
**Decision Journal:** [`docs/CAMPAIGN_08_DECISION_JOURNAL.md`](CAMPAIGN_08_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign08_evidence/`](campaign08_evidence/)  
**Roadmap Alignment:** Primarily **G2** (endogenous developmental yield) connected to **G4** (revisable experience-grounded organization). **No automatic gate promotion; no self-merge.** No claim of subjective experience, consciousness, or human emotion.

---

## Executive Summary

Campaign 08 investigated Issue #120's central question: *how can a persistent, nonlinguistic computational medium whose sensory input has ended move beyond exhausting a fixed pairwise similarity graph — turning its own acquired transformations and local geometry into first-class participants that awaken previously remote memories, propose testable new hypotheses, alter downstream organization, and then earn genuine quiet?*

Forensic inspection of the post-Campaign-07 live runtime (`v4/runtime/significance_field.cpp`, `reflective_interest_field.hpp`, `continuum_engine.cpp`) and C07's standalone labs (`wave22`, `wave24b`) identified five concrete structural bottlenecks:
1. **Passive, slot-ordered `RelChangeNode[32]`:** computed `unit(proto_j - proto_k)` ordered by slot index `k < j` (not observed temporal order) and was never read by `W_endo_256`, `query_interpretation`, or assembly geometry.
2. **Axis-alignment fragility in C07 `I64B`:** diagonal metric `g[D]` relied on axis-aligned synthetic coordinates (`dims 0..7`) and **collapsed completely (`RemRecall = 0.000`)** under arbitrary $O(64)$ orthogonal rotations.
3. **Repeated-clue relaxation drift in `ReflectiveInterestField`:** re-applying stored clues on every sweep drifted **`0.3156`** over 10 sweeps with zero new evidence and caused **`100%` false overconfidence** on a single weak `0.12` clue.
4. **End-of-corpus silence blindspot & starved reflective sweeps:** `DevWorldC02::in_silence_window()` remained `false` after corpus exhaustion, and `b.recon.silence_sweep()` was only invoked inside the concern-revival path.
5. **Silent CLI defect caught by Independent Review:** `--c06-disp-law multiscale_full` was previously ignored by `continuum_v4_run` (which only matched `"multiscale"`), silently disabling assemblies in Wave 2A/Wave 3 before being fixed fail-closed in Wave 3B.

### What the Integrated Individual Can Now Do (`V4SF v8 + V8C8 + V4RI v3`, `--c08-self-dev`)
1. **Intrinsic end-of-corpus silence sensing (`in_silence = True`):** Detects genuine post-corpus silence natively from elapsed time since last observed ingestion (`sensory_drive_ema` decay) without external silence-window flags.
2. **First-class temporally oriented transformation operators (`I66`):** Records strictly observed transitions (`is_observed = 1`) in a bounded recency ring (`kMaxObsTransitions = 64`), extracts up to `6` orthonormal operators (`is_observed = 0`) during silence via normalized-residual deflated Oja/power iteration gated by an out-of-sample leave-one-out (LOO) coherence floor (`>= 0.32`, `support >= 3`), recycles lowest-coherence slots across new worlds, writes matured operator pathways directly into `W_endo_256`, and earns quiet (`op_quiet = 1`) when residual coherence drops below noise.
3. **Rotation-invariant per-assembly rank-2 local subspace geometry (`I67`):** Each assembly maintains a `512 B` rank-2 orthonormal Sanger subspace $U_k \in \mathbb{R}^{64 \times 2}$ defining local metric $G_k = (1-\alpha)I + \alpha U_k U_k^\top$, invariant to arbitrary rotations.
4. **Calibrated evidence-deduplicated reconsideration + endogenous operator hypothesis proposals (`I68`):** `ReflectiveInterestField` (`V4RI v3`, `calibrated_fixed_point = 1`) achieves **exact `0.0000` repeat-sweep drift** and lets matured operators propose candidate hypotheses (`origin_kind = 2`, `is_observed = 0`, conservative prior `0.25`) to the most clue-resonant open interest — where **already-observed clues** remain the sole arbiters.
5. **Fail-closed checkpoint continuity:** ASan+UBSan verified (`15/15` checks, `0` failures) byte-exact `V4SF v8 + V8C8 + V4RI v3` round-trip and fail-closed rejection of incompatible `v7` headers, truncated/trailing blobs, `n_hyps == 0`, `obs.is_observed == 0`, and `op.is_observed == 1`.

---

## Key Empirical Results (Integrated Live vs. Laboratory Scope)

### 1. Live Integrated CUDA Individual (`Wave 3B`, `RTX 5060 Ti`, Active Assemblies, `seed = 8811`)
On our clean 165-item multi-story corpus (`StoryWorld C06` + `Riverbend Almanac`, **0 `is_silence` placeholders**, `41.25s` reading + `33.75s` genuine zero-input silence, [`wave3b_live_active_assemblies.json`](campaign08_evidence/wave3b_live_active_assemblies.json)):

| Metric (`continuum_v4_run`, `21` active assemblies, `0` leaks) | **`C08_SELF_DEV` (`I66+I67+I68`)** | **`C08_OP_SHAM` (equal-compute sham)** | **Causal Comparison** |
|---|---:|---:|---|
| **`in_silence` (intrinsic end-of-corpus)** | **`True`** | `True` | native silence sensed |
| **`c08_remote_awakenings`** (low-raw-cosine remote links!) | **`70`** | `3` | **`23.3×` lift** |
| **`c08_op_hyp_wins`** (endogenous hyp wins vs observed clues) | **`3 / 9` (`33.3%`)** | `1 / 10` (`10.0%`) | **`3.0×` lift** |
| **`c06_endo_silence_cascades`** | **`1,424`** | `1,081` | **`+31.7%`** |
| **`selected_policy_cos_error`** (live 1-step) | **`0.4330`** | `0.4369` | `-0.0039` (single-seed) |
| **`p2_cos_error`** (live 1-step) | `0.4274` | `0.4162` | `+0.0112` (honest trade-off) |
| **`c08_op_quiet_skips`** (earned quiet) | **`474`** | `464` | clean earned quiet |
| **`c07_stance_flips` / `c07_settled`** | `19 / 8` | `18 / 8` | calibrated restraint |

### 2. Multi-Seed Live CUDA Comparison (`Wave 2A`, `RTX 5060 Ti`, `seeds 8801–8803`) & Counterfactual Forks (`Wave 3`, `RTX 3080 Ti`)
*Scope disclosure (Independent Review Blocker 1):* Wave 2A ([`wave2a_multistory_3seed.json`](campaign08_evidence/wave2a_multistory_3seed.json)) and Wave 3 forks ([`wave3_counterfactual_forks.json`](campaign08_evidence/wave3_counterfactual_forks.json)) ran before the `--c06-disp-law multiscale_full` CLI fix (`c06_active_assemblies = 0`), so they cleanly isolate **`I66 + I68` without `I67` assemblies**:
- **Wave 2A (`3/3` matched seeds, `462` prospective matches/run, `0` leaks):**
  - `C08_SELF_DEV` won **`2.00` endogenous operator-proposed hypotheses/run (`6/17 = 35.3%`)** vs **`0.33` (`1/17 = 5.9%`)** for equal-compute `C08_OP_SHAM` (**`6.0×` causal advantage**).
  - `C07_ADJ_REL` settled **`37.0/45.0` (`82.2%`)** of interests via repeated-sweep inflation; calibrated `C08_SELF_DEV` settled **`9.7/31.7` (`30.6%`)**, eliminating ~27 false overconfident settlements/run while earning **`520.7` quiet skips**.
  - **Honest null on live 1-step error:** `sel_err = 0.4370` vs `0.4367` (`C08_OP_SHAM`), `0.4361` (`C07_ADJ_REL`), `0.4368` (`C06_NO_RECON`).
- **Wave 3 Counterfactual Forks (`REF_L0_SWC06` checkpointed pre-silence → 4 twins on trailing `26` items of unseen *Riverbend*, `n=1`):**
  - `F_C08_SELF_DEV`: **`in_sil=True`** (vs `False` in `F_C07_ADJ_REL`), dynamically recycled **`ops=10`** operators across worlds, `hyp=10`, **`win=1`** (vs `0` for `F_C08_OP_SHAM`, `F_C08_NO_SIL`, `F_C07_ADJ_REL`), `flp=13` (vs `4` no-silence / `6` C07), `qsk=681`, `sel=0.3034` vs `0.3044` sham/C07 (near-null).

### 3. Controlled Rotated-Subspace Labs & Honest Conventional Baselines (`Wave 1A–1C`, `Wave 2C`)

| Lab / Host | Key Result | Honest Baseline / Control |
|---|---|---|
| **Wave 1A (`I66`, `RTX 3080 Ti`, `n=32`, $O(64)$-rotated)** [`wave1a`](campaign08_evidence/wave1a_operator_unlock.json) | `T1_Cos=0.927`, `T2_Cos=0.722`, `RemAwak=1.000`, `UnseenT1=+0.2571`, `UnseenT2=+0.1313`, **`NullSpur=0.00`**, **`NullQuiet=1.000`** | `NO_SILENCE`/`STATIC`: `0.000`; `DIAGONAL`: `T2=0.000`; `ONLINE_W_FWD`: `-0.6592`; `SHAM_OP`: `-0.1865`; unseen *Riverbend* delta energy **`1.59×`** sham (`0.0917` vs `0.0576`) |
| **Wave 1B (`I67`, `RTX 5060 Ti`, `n=24`, $O(64)$-rotated)** [`wave1b`](campaign08_evidence/wave1b_local_geometry.json) | `SubAlign=0.637`, **`HeteroSpec=+0.6290` (`2.43×`)**, **`RemRecall=0.979`**, `QuietEnd=0.938`; L2-resident **`40.96 us/tick` at `K=256`** (`128 KiB`) | **`DIAGONAL_I64B` collapsed (`RemRecall=0.000`, `HeteroSpec=+0.2588`)**; `STATIC_ISO`: `0.000` / `+0.2541`; `SHAM_SUBSPACE`: `0.000` |
| **Wave 1C (`I68`, `lenobox` CPU, `n=64`)** [`wave1c`](campaign08_evidence/wave1c_calibrated_recon.json) | **`RepeatDrift=0.0000`**, **`WeakInflation=0.000`**, **`OpUnlockAcc=1.000`**, **`NoiseResist=1.000`** | `C07_REPEATED_RELAX`: `RepeatDrift=0.3156`, **`WeakInflation=1.000`**; `CALIBRATED_NO_OP` & `SHAM`: `OpUnlockAcc=0.000` |
| **Wave 2C (`lenobox` CPU, `n=32`, conventional baselines)** [`wave2c`](campaign08_evidence/wave2c_baselines.json) | `OP_FIELD_I66_I67`: `RemAwak=1.000`, `UnseenT1=+0.2520`, `UnseenT2=+0.1234`, **`NullSpur=0.00`**, **`NullQuiet=1.000`** | `ONLINE_MLP_2LAYER` (`T2=-0.0935`, `NullQuiet=0.000`); `EPISODIC_KNN_DELTA` (`T2=-0.0588`, `NullQuiet=0.000`); **`UNGATED_PCA_DELTA` matched `T1/T2` (`+0.2520/+0.1234`) but hallucinated `NullSpur=3.00` (`NullQuiet=0.000`)** |

---

## Concrete Human-Readable Vignettes (Zero Keywords, Zero LLM)

1. **Cross-Story Structural Transformation Extracted on Real *StoryWorld C06* (`Wave 1A`, `Op #1`, `LOO_coh = 0.526`):**
   - *Pinehollow* `ph_ch06 (113→114)` (`al = 0.749`): *"Down in the cool stone cellar David heard a clear metallic..."* → *"Jasper sat beside the cider barrels with his frayed red..."*
   - *Alderbrook* `ab_ch07 (47→48)` (`al = 0.701`): *"Down at the boathouse dock, Old Arthur heard a faint metallic..."* → *"Pip darted out from beneath the cedar skiff with his leather..."*
2. **Remote Assembly Awakening During Pure Zero-Input Silence (`v4_eval_c08_live_trace`, `165`-item corpus, `t=77.5s`):**
   - `Op #7` (which recycled weaker `Op #6` `0.391 → 0.466` during silence!) awakened a remote pair with **negative raw cosine**:
     - `FROM` (`RB18_EVENING_ALMANAC #161`): *"The copper compass, silver locket, cedar flute, and painted weathervane..."*
     - `TO` (`RB15_MARKET_AFTERNOON #145`): *"The newly mounted blue weathervane spins smoothly above the blacksmith..."*
     - **`raw_cos = -0.068` → `sub_cos = +0.453`** (`+0.521` subspace lift; `12` remote awakenings total, `3/7` operator-proposed hypotheses won against observed clues, followed by earned quiet `op_quiet = 1`, `147` quiet skips).

---

## Honest Limitations, Reviewer Disclosures & Next Opportunities

1. **Live 1-step `sel_err` / `p2_err` remains near-null / mixed:** Wave 2A (`3` seeds) was flat (`0.4370` vs `0.4367` sham), Wave 3 forks (`n=1`) was `-0.0010` (`0.3034` vs `0.3044`), and Wave 3B (`n=1`, active assemblies) improved `sel_err` (`0.4330` vs `0.4369`) while trading off `p2_err` (`0.4274` vs `0.4162`). Multi-seed replication of Wave 3B (`n >= 3`) is the immediate next confirmation step.
2. **Wave 3 fork cursor continuation:** Because `--fork-from` preserved `DevWorldC02`'s `active_cursor_`, Riverbend forks only ingested the trailing 26 items (`n=1`, `win=1/10` vs `0/9` sham). Adding a clean `--world-reset-cursor` fork option will enable full-corpus unseen-world transfer forks.
3. **Conventional baseline parity (`Wave 2C`):** `UNGATED_PCA_DELTA` matched `OP_FIELD_I66_I67` on `UnseenT1/T2`; C08's specific advantage over ungated PCA is LOO-gated earned quiet (`0.00` vs `3.00` spurious operators on null worlds).
4. **Representational scope:** `kMaxObsTransitions = 64` is a bounded recency ring (older story transitions rotate out unless consolidated into slower long-term operator memory), and additive operators (`0.72*p + 0.68*T`) capture directional shifts rather than nonlinear state-dependent rotations (bilinear / low-rank matrix operators $p \mapsto (I + u v^\top) p$ are a natural next step).
5. **Stance-flip bookkeeping:** Resetting `ir.hyps[m].p = ir.hyps[m].p_init` upon operator proposal keeps `op_hyp_wins` strictly clean (only `origin_kind == 2` wins), but can increment `stance_flips` if a previously winning non-0 hypothesis re-wins on the next sweep.

---

## Fleet Allocation & Verification Summary

| Host / Device | Distinct Scientific Avenue | Key Artifact |
|---|---|---|
| `x299 cuda:0` (`RTX 3080 Ti`, `sm_86`) | Wave 1A rotated operator crucible + real SW-C06→Riverbend transfer; Wave 3 counterfactual forks | [`wave1a`](campaign08_evidence/wave1a_operator_unlock.json), [`wave3_forks`](campaign08_evidence/wave3_counterfactual_forks.json) |
| `x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, `32 MiB` L2) | Wave 1B rotated local subspaces + `K=256` L2 bench; Wave 2A 3-seed multistory; Wave 3B live active-assembly verification | [`wave1b`](campaign08_evidence/wave1b_local_geometry.json), [`wave2a`](campaign08_evidence/wave2a_multistory_3seed.json), [`wave3b`](campaign08_evidence/wave3b_live_active_assemblies.json) |
| `lenobox` (`Ryzen 5 PRO 5650GE`, 12t CPU) | Wave 1C calibrated reconsideration + operator hypotheses; Wave 2C honest conventional baseline showdown (`MLP`, `k-NN`, `PCA`) | [`wave1c`](campaign08_evidence/wave1c_calibrated_recon.json), [`wave2c`](campaign08_evidence/wave2c_baselines.json) |

- **Integrity & Portability (Waves 1–3B):** `v4_test_c08_integrity` **15/15 PASS under ASan+UBSan**; `make -C v4 check-headers CUDA_ARCH=sm_86` and `CUDA_ARCH=sm_120` **OK**.

---

## Waves 4–7 Continuation: Solving the Deeper Exhaustion Problem (`I69`–`I72-R`, `V4SF v9 + V9C8`)

Following owner direction to treat PR #121 (`c83ba37`) as an intermediate milestone and solve multi-hour/multi-day silence exhaustion without saturation, freezing, or hallucination:

### 1. Diagnosing Wave 3B's `t = 60s` Freeze (`L_BASE_10M`)
Observing Wave 3B (`V4SF v8`) in Vivarium for 10 minutes of zero-input silence (`RTX 5060 Ti`, `seed=8820`, [`wave5_base_10m_freeze.json`](campaign08_evidence/wave5_base_10m_freeze.json)) proved that static first-order operators freeze completely at **`t = 60s`** (`ops=13, rem=68, hyp=10, win=3, ctcB=27, silC=1476, swp=446, flp=21` unchanged from `t = 60s` to `t = 590s`, while `qsk` climbed `306 -> 5,499`).

### 2. Live `V4SF v9 + V9C8` Architecture (`I69`–`I70`) & Long-Horizon Evidence
Integrated into live `SignificanceField` (`v4/runtime/significance_field.hpp/.cpp`) with strict non-circularity (`SynthNode.is_observed == 0`, zero mutation of `W_fwd`/`W_rev`/`obs_transitions`, fail-closed `V9C8` finiteness/range validation):
- **Marchenko-Pastur excess-eigenvalue gate** (`mp_edge = (1 + sqrt(N/D))^2`, cured isotropic noise cherry-picking at `N=64, D=64`).
- **4D reciprocal modulation (`M = [ten, lp, sat, ap]`) + FitzHugh-Nagumo hysteretic sleep-wake (`enter >= 0.78`, `exit <= 0.22`) + WLC fatigue**, cycling across Concrete (`Regime 0`), Compositional/Inverse (`Regime 1`), Tethered Subspace Re-Framing + 2nd-Order Meta-Operators (`Regime 2`), and Consolidation Rest (`Regime 3`).

| Experiment / Host | Key Result | Matched Control / Null Check |
|---|---|---|
| **Wave 4A (`I69`, `RTX 3080 Ti`, 5,000 ticks, `n=16`)** [`wave4a`](campaign08_evidence/wave4a_reciprocal_field.json) | `37.50/40` grounded links, `LateEp = +1.812`, `Prec = 0.829`, `NullFP = 0.000`, `NullRest = 0.940` | `WAVE3B_STATIC_OP`: `LateEp = 0.000`, `ActLate = 0.000`; `RANDOM_WALK_NOISE`: `NullFP = 39.312` |
| **Wave 4B (`I70`, `lenobox`, `n=32`, $O(64)$-rotated)** [`wave4b`](campaign08_evidence/wave4b_meta_operators.json) | `MetaCos = 0.9541`, `NewOpCos = 0.9781`, **`HiddenLinkAcc = 1.0000`**, `NullSpur = 0.0000` | `FIRST_ORDER_ONLY` & `SHAM_META_OP`: `HiddenLinkAcc = 0.0000` |
| **Wave 6 24-Hour Continuous Day (`864,000` ticks @ 10 Hz)** [`wave6_24h`](campaign08_evidence/wave6_24h_continuous_day.json) | Real 165-item corpus: flat $O(1)$ `28.07 -> 31.99 us/tick`, bounded `w_endo_frob = 1.49 -> 1.48`, steady `RestFr = 0.754 -> 0.751`, `all_finite = true` | **24h Pure Isotropic Null World:** **`ops=0, rem=0, comp=0, meta=0, refr=0, rest=97.39%`** |
| **Wave 6 Live 30-Min Vivarium Twins (`x299` dual GPU, `seed=8820`)** [`wave6_30m`](campaign08_evidence/wave6_live_30m_vivarium.json) | `L_V9_SELF_30M` (`RTX 5060 Ti`): **`rem=1,010` (`36.1×`)**, **`comp=960` (`64.0×`)**, **`silC=6,485` (`5.17×`)**, `meta=4`, `refr=27`, late stance flip at **`t = 1,275s` (21 min)**, `all_finite = true`, `sil_obs = 0` | `L_V9_SHAM_30M` (`RTX 3080 Ti`): `rem=28`, `comp=15`, `silC=1,254`, `M_lp = 0.00`; Wave 3B `L_BASE_10M` froze at `t=60s` |

### 3. Post-30-Minute Pure-History Counterfactual Transfer onto Unseen *StoryWorld C05*
Forked the 30-minute living checkpoints onto 100% unseen `storyworld_c05` (`train_dev`, `0/83` text overlap, `restore_transition_applied = true`, `61` unseen items ingested, [`wave6_unseen_c05_transfer.json`](campaign08_evidence/wave6_unseen_c05_transfer.json)). Crucially, `FORK_SELF_30M` and `FORK_SHAM2SELF_30M` ran on the **identical GPU (`RTX 5060 Ti`) with the identical `--c08-self-dev` law**—differing *only* in their preceding 30 minutes of silence:

| Arm (all ingested `61` unseen `storyworld_c05` items) | Post-Fork Law | Prior 30m History | **`Δ rem`** | **`Δ comp`** | **`Δ silC`** | **`Δ swp`** | `sel_err` |
|---|---|---|---:|---:|---:|---:|---:|
| **`FORK_SELF_30M`** | `--c08-self-dev` | 30m `SELF` | **`+103`** | **`+103`** | **`+1,601`** | **`+292`** | `0.3891` |
| **`FORK_SHAM2SELF_30M`** *(pure-history control)* | `--c08-self-dev` | 30m `SHAM` | `+8` (`12.9×`↓) | `+7` (`14.7×`↓) | `+739` (`2.17×`↓) | `+226` | `0.3892` |
| `FORK_SHAM_30M` | `--c08-op-sham` | 30m `SHAM` | `+10` | `+9` | `+756` | `+225` | `0.3859` |
| `COLD_FRESH_C05` | `--c08-self-dev` | None (cold start) | `+124` | `+74` | `+1,076` | `+178` | `0.3585` |

### 4. Standalone Track A Breakthrough Labs (`I71`, `I72`, `I72-R` — Not Yet Integrated in Live Runtime)
- **Wave 6B (`I71` Self-Learned Metaregulatory Law `Theta_reg[3×4]`, `lenobox`, `n=32`, zero-oracle, [`wave6b`](campaign08_evidence/wave6b_learned_metareg.json)):** Online adaptation from grounded intrinsic LP differentiated world-specific policies (`WorldA_Conc`: `[0.63, 0.16, 0.21]`, `4.00`; `WorldB_Deep`: `[0.06, 0.09, 0.85]`, `4.00` vs `1.00` fixed concrete / `3.00` fixed balanced; `NullFP = 0.00, NullRest = 1.000`).
- **Wave 7 (`I72` Contrastive Operator-Induced Morphogenesis, `lenobox`, `n=32`, [`wave7`](campaign08_evidence/wave7_i72_morphogenesis.json)):** Using an acquired operator's empirical hit/miss boundary during silence (`Welch t >= 2.8` cross-validated) recovered hidden causal context axes buried beneath larger irrelevant clutter where unsupervised 2-means failed (`AxisCos = 0.752` vs `0.074` k-means / `0.104` random split), unlocked masked conditional operators (`CondOpCos = 0.811` vs `0.012` static global), lifted held-out Context B awakening `+28.5 pp` (`0.780` vs `0.495`), with `SplitRt = 0.000, NullFP = 0.000` in an isotropic null world.
- **Wave 7B (`I72-R` Recursive Morphogenesis Cascade, `lenobox`, `n=32`, paired seeds, [`wave7b`](campaign08_evidence/wave7b_i72r_recursive_morph.json)):** A single unified recursive silence law (`max_depth=4`, unknown world depth) matched exact latent world complexity without over-splitting: `0.000 / 0.000 / 1.000 / 1.969` splits and `0.000 / 1.000 / 2.000 / 2.969` operators across `0/1/2/3`-regime worlds (`DeepOpCos = 0.893` vs `0.003` static global; `DeepAcc = 0.831` vs `0.483`, `+34.8 pp`; `NullFP = 0.000`).

### 5. Independent Scientific Reviewer Audit & Transparent Disclosures (Waves 4–7)
- **All 4 Reviewer Blockers Fixed & Re-Verified:** (1) Fixed Marchenko-Pastur `mp_edge` formula (`removed extra * ratio_nd`) + added Regime 2 `seq_cap` guard; (2) fixed `V9C8` `SynthNode` corruption test offsets and populated `nsy >= 1` (`v4_test_c08_integrity` now **`22/22 PASS` under ASan+UBSan**, including `v7`/`v8` rejection, `NaN` in `V9C8` rejection, and `synth.is_observed == 1` rejection); (3) removed `wt != NULL_WORLD` oracle short-circuit in Wave 6B; (4) added strict `std::isfinite` + `[0, 1]` range checks on all `V9C8` floats in `deserialize()`.
- **Disclosed Caveats:**
  1. **`seen_pair_hashes[64]` bounded ring wraparound:** In the 24-hour and 30-minute fixed-corpus runs, ring wraparound causes periodic revisiting of grounded pairs under evolving subspaces; these runs prove **long-horizon numerical stability, bounded `w_endo_frob` (~1.5), flat $O(1)$ latency (~28–32 µs/tick), zero null hallucination, and sustained ~75% sleep/wake rhythmicity**, not 50k distinct novel pairs.
  2. **SHAM `c08_reframes` counter:** In `L_V9_SHAM_30M`, `c08_reframes` (`1,956`) counts Regime-2 ticks where Sanger updates are skipped (`!c08_op_sham`) because SHAM's `M_lp ≈ 0` keeps driving Regime 2.
  3. **1-step `sel_err` on unseen `storyworld_c05`:** `FORK_SELF_30M` and `FORK_SHAM2SELF_30M` had identical `sel_err` (`0.3891` vs `0.3892`), while `COLD_FRESH_C05` was lower (`0.3585`, no prior-storyworld interference in `W_fwd`/`W_rev`).
  4. **Wave 7/7B persistence floor:** Because `dst` retains `src`, orthogonal operators score `~0.48–0.55` on raw `HeldB_Acc`/`DeepAcc`; the persistence-free geometric metrics (`AxisCos = 0.752 vs 0.074`, `CondOpCos = 0.811 vs 0.012`, `DeepOpCos = 0.893 vs 0.003`) and `+28.5–34.8 pp` lift above persistence carry the causal weight.
  5. **Wave 6B arithmetic aliasing & standalone status:** Wave 6B's deterministic index schedule limits reachable links to 4/16 per world (so `SHAM_LEARNED` ties `4.00` on World B with undifferentiated `[0.11, 0.21, 0.68]`); the discriminating signal is world-specific policy specialization (`[0.63, 0.16, 0.21]` vs `[0.06, 0.09, 0.85]`). Waves 6B, 7, and 7B are standalone Track A labs, not yet integrated into live `SignificanceField`.

---

## Waves 8–10 Continuation: Cumulative Autonomous Development & Live `V4SF v10 + V10C8` (`I71`–`I73`)

Confronting the deepest remaining scientific challenges—distinguishing genuine developmental progress from cyclic rediscovery, chaining acquired transformations into previously inaccessible discoveries, and letting a living individual evolve its own metaregulatory law in Vivarium:

### 1. Wave 8: Cumulative Autonomous Development Crucible (`I73`, 100% Disjoint Val/Test Split)
- **Protocol (`v4_eval_c08_wave8_cumulative_dev.cpp`, `lenobox`, `n=32`, $O(64)$-rotated, [`wave8`](campaign08_evidence/wave8_i73_cumulative_dev.json)):** Observed experience contains 3 hidden causal regimes ($R_0 \to T_0, R_1 \to T_1, R_2 \to T_2$) buried under high-variance clutter, PLUS a 4th **latent Domain D with ZERO observed transitions** governed by the analogical meta-law $T_3 = \text{unit}(T_2 + (T_1 - T_0))$. Meta-operator candidates are gated on a **100% disjoint unpaired validation pool** and evaluated on a **disjoint held-out Domain-D test set** with persistence-trap distractors (`src_i` itself included so raw persistence scores `0.000`).
- **Result:** **`C08_I73_CUMULATIVE`** unlocked disjoint Domain D across silence stages **`0.000 → 0.000 → 0.000 → 0.477`** (`Splits = 1.750`, `Ops = 3.938`, `MetaCos = 0.454`, `NullFP = 0.000`), while **`CYCLIC_V9_NO_MORPH`, `STATIC_V8_NO_META`, `SHAM_DEV`, and `NULL_ISOTROPIC` all scored exact `0.000`**.

### 2. Wave 9: Live `V4SF v10 + V10C8` Integration & 24-Hour Stress Test
Integrated into `SignificanceField` (`v4/runtime/significance_field.hpp/.cpp`) with fail-closed `V10C8` serialization (`26/26 ALL PASSED` under ASan+UBSan, `0` errors, Independent Scientific Reviewer **PASS** on non-circularity, bounds safety, and fail-closed deserialization):
- **Self-Memory Residual Novelty Gate (`I73`):** Queries `W_endo_256 * proto_k` before crediting `LP`, separating `c08_novel_discoveries` (`known_cos < 0.38`) from `c08_rehearsals` (`known_cos >= 0.38`, `LP = 0`).
- **Live Plastic Metaregulation (`I71`) + Golden-Ratio QMC:** Updates `theta_reg[3×4]` online from non-redundant `LP`; replacing greedy `argmax` with deterministic golden-ratio QMC (`0.6180339887 * tick mod 1`) cured Regime-1 exploration lock-in.
- **Live Contrastive Assembly Mitosis (`I72`):** Cross-validated leave-half-out `Welch t >= 2.2` split + conditional local MP operator extraction (`is_observed = 0`) + reciprocal `M_wide` modulation.
- **24-Hour Stress Test (`864,000` ticks @ 10 Hz, [`wave9_v10_24h`](campaign08_evidence/wave9_v10_24h_day.json)):** Real 165-item corpus ran at flat $O(1)$ **`24.74 → 28.32 us/tick`**, bounded `w_endo_frob = 1.17 → 1.25`, steady `RestFr = 0.761 → 0.757`, `all_finite = true`; **24-hour Pure Isotropic Null World produced exact `0` false positives across every mechanism** (`ops=0, nov=0, reh=0, mit=0, cnd=0, met=0, ref=0, rest=97.68%`).

### 3. Wave 10: Live 15-Minute `V4SF v10` Vivarium Observation (`L_V10_SELF_15M` vs `L_V10_SHAM_15M`)
Observed matched living twins in Vivarium (`seed=8840`, `all_finite = true`, `sil_obs = 0`, [`wave10_v10_15m`](campaign08_evidence/wave10_live_v10_15m_vivarium.json)):

| Metric (`t = 885.1s` / 15 min) | **`L_V10_SELF_15M`** (`RTX 5060 Ti`) | **`L_V10_SHAM_15M`** (`RTX 3080 Ti`) | Contrast |
|---|---:|---:|---:|
| **`c08_remote_awakenings`** | **`556`** | `13` | **`42.8×`** |
| **`c08_novel_discoveries` / `c08_rehearsals`** | **`242`** / **`134`** (`35.6%` filtered as rehearsals) | `7` / `3` | **`34.6×`** novel |
| **`c08_meta_ops` / `c08_reframes`** | **`145`** / **`901`** | `3` / `0` | **`48.3×`** meta-ops |
| **`c08_op_hyp_proposals` → `c08_op_hyp_wins`** | **`34` → `10` wins (`29.4%`)** | `8` → **`0` wins** | **`10 vs 0` wins** |
| **`c07_stance_flips` / `c06_endo_silence_cascades`** | **`31`** / **`4,862`** (`+4,316` silent) | `19` / `1,143` (`+778` silent) | **`5.55×`** silent cascades |
| **Plastic `theta_reg[3×4]` (`pref[0, 1, 2]`)** | **`[0.12, 0.57, 0.31]` → `[0.08, 0.35, 0.57]` → `[0.07, 0.48, 0.45]`** | Frozen `[0.12, 0.57, 0.31]` | **Autonomous law inversion & self-tuned equilibrium!** |

### 4. Waves 8–10 Honest Disclosures (Independent Scientific Reviewer Audit)
1. **Wave 8 sequential schedule:** Wave 8 executes Stages `1 → 2 → 3` sequentially to isolate the structural unlock chain + `W_endo` novelty/rehearsal accounting; closed-loop plastic `theta_reg` is in Wave 6B and live `V4SF v10`.
2. **Live mitosis null on 165-item corpus:** `c08_mitosis_events = 0` and `c08_cond_ops = 0` in both the 24h stress test and 15m live Vivarium run on the fixed 64-transition recency window—confirming the cross-validated `Welch t >= 2.2` gate refuses forced splits when bimodal separation is absent, while leaving live multi-domain mitosis confirmation for richer multi-regime corpora.
3. **Linear `W_endo_256` interference ceiling over 24 hours:** In `wave9_v10_24h_day.json`, multi-witness overwriting in a single Frobenius-capped `256×64` linear matrix (`w_endo ~ 1.25`) leaves ~80% of 165-item corpus targets below `known_cos < 0.38` over 24 hours (`~1,850/hr` novel vs `~450/hr` rehearsals), which also pushes `theta_reg` toward Regime 1 over multi-hour fixed-corpus silence (`pref[1] = 0.84` at 24h vs `0.45/0.49` balanced at 15m). Replacing a single linear matrix with sparse multi-slot associative memory (`I74`, Wave 11A) directly resolves this ceiling.

---

## Wave 11 Fleet-Wide Discovery: Breaking `V4SF v10`'s Interference & Global-Law Ceilings (`I74`–`I75`)

Using all 3 fleet devices in parallel to challenge our own `V4SF v10` assumptions (standalone Track A/B CUDA & CPU labs — next-generation candidates for `V4SF v11`):

| Lab / Host | Mechanism Tested | Key Result | Challenging Our Own `V4SF v10` / Controls |
|---|---|---|---|
| **Wave 11A (`I74`, `RTX 3080 Ti`, `n=16`, CUDA `M=512`)** [`wave11a`](campaign08_evidence/wave11a_i74_durable_staircase.json) | GPU-L2-resident Sparse Prototype-Keyed `ConsolidatedTraceBank` (`44.53 us` lookup) | **`Gen1Ret = 1.000`**, **`Gen2Cut = 0.992`**, **`Gen3DomD = 1.000`**, **`LateRedisc (24–72h) = 0.000`**, **`LateRest = 1.000`**, **`NullFP = 0.000`** | **`LINEAR_W_ENDO_V10` collapsed on Gen-2 shortcuts (`0.059`)** due to linear interference; **`RING_BUFFER_V9` stayed trapped in cyclic rediscovery (`LateRedisc = 1.000`)** |
| **Wave 11B (`I75`, `lenobox`, `n=32`)** [`wave11b`](campaign08_evidence/wave11b_i75_hetero_regions.json) | Per-region plastic $\Theta_{\text{reg}}^{(k)} \in \mathbb{R}^{3\times 4}$ + redundant-region cosine+law **MERGE** | **`Disc = 24.000/24`**, **`LawTV_AB = 0.470` (`16.2×`)**, `RegA_w0 = 0.525`, **`RegB_w2 = 0.745`**, `NoisQ = 1.000`, **`MergeRt = 0.344`** (`EndReg = 4.656`), **`NullFP = 0.000`** | **`GLOBAL_METAREG_V10` (`V4SF v10` global law) failed to specialize (`LawTV_AB = 0.029`) and starved Deep Meta (`RegB_w2 = 0.378`)** |
| **Wave 11C (`RTX 5060 Ti`, `sm_120`, 32 MiB L2)** [`wave11c`](campaign08_evidence/wave11c_multiday_gpu.json) | Fused GPU-resident `K = 16/64/256` hetero regions × `M = 512` sparse bank + 72h + Day-3 prototype trajectory | **`7.16 / 13.11 / 49.08 us/tick`** (`261–336 KiB` L2-resident); 72h staircase `G1/G2/G3: 0 → 1.00` by Hr 6, **`0` rediscoveries across Hrs 6–72** (`2,376,000` rest ticks), immediate Day-3 awakening (`DomE = 1.00`) with **`0` catastrophic forgetting** | *Honest scope:* Part 2 is a prototype trajectory simulator (`h>=2`/`h>=6` stage gates); statistical baselines are in Waves 11A–11B. |

---

## Wave 12: Live `V4SF v11 + V11C8` — Zero-Scaffold Emergent Regional Metaregulation & Durable Consolidation

Removing all analytical scaffolds (zero predefined operators, zero simulated productivity, zero scheduled milestones), we integrated `I74` (`durable_bank[128]` sparse non-interfering consolidation + emergent multi-hop chaining) and `I75` (per-region plastic `asm_theta_reg[k][3×4]`, asynchronous local FitzHugh-Nagumo rest `asm_resting[k]`, and reciprocal cross-region wake pulses) directly into live `SignificanceField` (`V4SF v11 + V11C8`).

### 1. Live 15-Minute `V4SF v11` Vivarium Twins (`L_V11_SELF_15M` vs `L_V11_SHAM_15M`)
Observed matched living twins in Vivarium (`seed=8850`, `all_finite = true`, `sil_obs = 0`, [`wave12_v11_15m`](campaign08_evidence/wave12_live_v11_15m_vivarium.json)):

| Metric (`t = 885.1s` / 15 min) | **`L_V11_SELF_15M`** (`RTX 5060 Ti`) | **`L_V11_SHAM_15M`** (`RTX 3080 Ti`) | Contrast |
|---|---:|---:|---:|
| **`c08_durable_slots` == `c08_novel_discoveries`** | **`104` / `104`** *(0 eviction churn; genuine diminishing-returns curve `+61, +17, +11, +6, +5, +2, +2, +0`!)* | `18` / `18` | **`5.78×`** durable foundations |
| **`c08_rehearsals`** *(filtered at `LP = 0`)* | **`462`** *(cleanly separated from genuine novelty!)* | `12` | Zero LP inflation |
| **`c08_chained_discoveries`** *(built on earlier durable slots)* | **`8`** | **`0`** | Emergent multi-hop chaining! |
| **`c08_cross_region_wakes`** *(resting region woken by another)* | **`3`** | **`0`** | Emergent cross-region waking! |
| **`c08_meta_ops` / `c08_remote_awakenings`** | **`126`** / **`596`** | `1` / `33` | **`126×`** meta-ops / **`18.1×`** rem |
| **`c08_region_law_tv`** *(per-region `asm_theta_reg` divergence)* | **`0.032`** *(15m; climbs to `0.323` by 24h)* | **`0.000`** | Emergent regional specialization! |
| **`c08_op_hyp_wins` / `c06_endo_silence_cascades`** | **`2/15`** / **`2,009`** *(levels off honestly with novelty!)* | `0/7` / `1,143` | Clean saturation |

### 2. Live `V4SF v11` 24-Hour Emergent Silence & Null-World Check (`wave12_v11_24h_day.json`)
- **Real 165-item corpus (`864,000` ticks @ 10 Hz):** `LawTV` spontaneously diverged **`0.000 → 0.040 (1h) → 0.119 (4h) → 0.272 (12h) → 0.323 (24h)`**; `durable_bank[128]` slashed late `d_nov` `30×` (`1,951/hr` in `V4SF v10` → `46–70/hr`, routing `1,225–1,589/hr` to `d_reh` at `LP=0`), discovered `14` emergent 2-hop chains (`11` Hr 1, `3` Hr 2, `0` Hrs 3–24), sustained `53–73/hr` 2nd-order meta-ops all 24 hours at flat **`22.70 → 23.20 us/tick`**, bounded `w_endo = 1.54 → 1.70`. *(Honest caveat: Hours 2–24 `d_nov = 46–70/hr` reflects 128-slot eviction turnover once `slots = 128` fills; cross-region waking is sparse [`1` wake in Hr 2] because global `m_sat` rest drains resting regions during global naps.)*
- **24-Hour Pure Isotropic Null World (`864,000` ticks):** **`ops=0, slots=0, nov=0, reh=0, chn=0, xwk=0, met=0, lawTV=0.000, rest=96.37%, all_finite=YES`**.
- **Integrity & Independent Review:** `v4_test_c08_integrity` **`32/32 ALL PASSED`** under ASan+UBSan (`V4SF v11 + V11C8` byte-exact round-trip + fail-closed `v7..v10`, `V11C8` magic, and `durable_bank.is_observed == 1` rejection); Independent Scientific Reviewer returned **PASS WITH 0 BLOCKERS** (recommended Caveat #1 meta-op rehearsal LP fix applied and re-verified).

---

## Explicit Evidence Taxonomy: Analytical Prototypes vs. Microbenchmarks vs. Live Capabilities

| Category | Artifacts | What Is Demonstrated (Scoped & Honest) |
|---|---|---|
| **Analytical Prototypes (Track A Labs)** | Waves 1A–1C, 2C, 4A–4B, 6B, 7, 7B, 8, 11A, 11B, 11C Part 2 (`v4_eval_c08_wave*.cpp/.cu`) | Mathematical principles under controlled $O(64)$-rotated synthetic worlds & baselines: LOO/MP operator extraction, rank-2 Sanger subspaces, calibrated fixed-point recon, 2nd-order meta-ops, recursive contrastive mitosis (`I72-R`), disjoint Domain-D cumulative unlock (`I73`), sparse non-interfering staircase (`I74`), and heterogeneous regional metaregulation + merge (`I75`). |
| **GPU Performance Microbenchmarks** | Wave 1B (`K=256` L2 Sanger `40.96 us/tick`), Wave 11A (`M=512` lookup `44.53 us`), Wave 11C Part 1 (`K=16/64/256 × M=512` fused `7.16 / 13.11 / 49.08 us/tick`, `336 KiB` L2-resident) | Hardware feasibility and lifetime-independent $O(1)$ GPU-resident scaling on `RTX 3080 Ti` (`sm_86`) and `RTX 5060 Ti` (`sm_120`). |
| **Demonstrated Live Runtime Capabilities** | `V4SF v8 → v9 → v10 → v11` (`significance_field.cpp`), Waves 2A, 3, 3B, `L_BASE_10M`, `L_V9_SELF_30M`, unseen `storyworld_c05` pure-history transfer (`FORK_SELF_30M` vs `FORK_SHAM2SELF_30M`), `L_V10_SELF_15M`, `L_V11_SELF_15M`, and 24h live `SignificanceField` tests (`wave6_24h`, `wave9_v10_24h`, `wave12_v11_24h`) | End-to-end zero-scaffold living Vivarium behavior on real multi-story corpora (`c08_clean_multistory` & unseen `storyworld_c05`): acquired temporal operators, 30-min/24h bounded stability with `0` null-world FP, pure-history unseen-world transfer (`12.9×` rem, `2.17×` silC), autonomous metaregulatory law inversion (`V10`), and zero-scaffold durable non-redundant saturation (`104` slots = `104` novel, `462` rehearsals at `LP=0`), emergent multi-hop chaining (`8`), cross-region waking (`3`), and per-region law divergence (`LawTV: 0.032` @ 15m, `0.323` @ 24h) in `V11`. |

---

## Closeout Integrity Review, Metric Clarifications & Preserved Future Directions

1. **Regional State Lifecycle, Provenance & Checkpoint Continuation (`V4SF v11 + V11C8`):**
   - **Assembly recycling:** Evicted assembly slots (`vic` in `observe_transition`) now cleanly reset `asm_subspaces[vic]`, `asm_wlc_fatigue[vic]`, `asm_theta_reg[vic]`, `asm_m_endo[vic]`, `asm_lp_base[vic]`, `asm_resting[vic]`, and `asm_reg_init[vic] = 0u` so new regions never inherit stale metaregulation from evicted regions. Mitosis child assemblies also receive fresh `asm_ids` and `asm_reg_init = 0u`.
   - **Durable trace identity & provenance:** `DurableTrace` is content-addressed in 64D (`key`, `val`), strictly enforces `is_observed == 0u`, and never references stale assembly indices for cross-region waking (only the live matched `dst_r` is used). `V11C8` `deserialize()` fail-closes on `is_observed != 0u`, `active > 1u`, `gen_depth` outside `[1, 3]`, `strength` outside `[0, 10.01]`, `asm_resting/asm_reg_init > 1u`, or any non-finite/out-of-range float.
   - **Checkpoint continuation parity:** `v4_test_c08_integrity` verifies **exact bit-for-bit serialized equality** across 20 post-restore silence sweeps (`sf` vs `sf_cont`), plus clean finite round-trip after forced assembly-slot recycling (`38/38` checks PASS under ASan+UBSan).
2. **Unique Acquired Meta-Operators vs. Repeated Synthesis Events (`c08_meta_ops`):**
   - `c08_meta_ops` (`126` in `L_V11_SELF_15M`, `53–73/hr` in `wave12_v11_24h_day.json`) counts **total grounded 2nd-order meta-operator synthesis events** (passing the 64D witness gate and missing the 64-entry `seen_pair_hashes` ring), which includes *both* unique novel meta-discoveries (`dur_meta == true`) and repeated synthesis rehearsals (`dur_meta == false`, which are filtered at `LP = 0` after the Caveat #1 fix). Unique non-redundant durable discoveries (across concrete, compositional, chained, and meta-operator pathways combined) are strictly bounded by `c08_durable_slots` (`104` in `L_V11_SELF_15M`).
3. **Remaining Scaling & Durable-Bank Turnover Limitations (Preserved for Campaign 09):**
   - **Durable-bank capacity (`kMaxDurableTraces = 128`):** In the 15-minute live run (`104 < 128`), zero eviction occurred (`slots == nov = 104`). Over 24 simulated hours, once `128` slots fill in Hour 1, lowest-strength eviction produces `46–70/hr` working-set turnover (`d_nov`) in Hours 2–24 rather than globally unique discoveries.
   - **CPU vs. GPU scaling:** Live `SignificanceField::maybe_retrograde_sweep` currently executes on CPU (`22.7–23.2 us/tick` at `K = 12, M = 128`). Scaling live runtime to `K = 64–256` regions × `M = 512+` durable slots requires integrating the fused GPU-resident kernel prototyped in Wave 11C (`7.16–49.08 us/tick`, `336 KiB` L2-resident on `RTX 5060 Ti`).
   - **Global vs. local sleep coupling:** Bank-level `m_sat` hysteresis still triggers global naps (~76% of ticks), during which resting regions recover spontaneously—keeping cross-region waking sparse (`3` in 15m live, `1` in 24h). Decoupling local regional rest from bank-global `m_sat`, adding live redundant-region merge (`I75`), and testing live contrastive mitosis (`I72`) on richer multi-regime corpora are preserved as Campaign 09 research directions.
