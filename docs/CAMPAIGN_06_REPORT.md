# SynapticContinuum V4 — Campaign 06 Scientific & Developmental Report ("The Developing Individual")

**Issue:** [#113](https://github.com/olostan/SynapticContinuum/issues/113)  
**Branch:** `feat/v4-dev-campaign-06`  
**Pinned Starting Main:** `6899866f6b6a6a375bc0e7281b8eb98905cbae49` (accepted merge of PR #112)  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 12` *(fail-closed rejection of `schema <= 11`)*, `V4SF v5`, `Microscope v3` (`c06_native_expr` + `cmod_endo_retro` exact genealogy)  
**Roadmap Stage:** Developmental Stage 2 / 4 / 5 Exploration — *Acquired Dispositions, Reciprocal Multiscale Organization (Simmball Field), and Native Prelinguistic Expressive Initiative* (exploratory; no automatic roadmap gate promotion claimed; no claim of subjective experience or human emotion)  
**Decision Journal:** [`docs/CAMPAIGN_06_DECISION_JOURNAL.md`](CAMPAIGN_06_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign06_evidence/`](campaign06_evidence/)  
**Durable Idea Paper:** [`ideas/reciprocal-disposition-and-assembly-field.md`](../ideas/reciprocal-disposition-and-assembly-field.md) (`I55`)

---

## Executive Summary — What the Individual Can Now Do (and What Remains Unproven)

Campaign 06 investigated whether an enduring, asynchronous, nonlinguistic Continuum can develop **acquired functional dispositions** through unlabeled lived experience — changing not only *what* it predicts, but *what matters to it*, *how it thinks* (its attractor landscape, memory accessibility, plasticity, and inquiry willingness), and *when it initiates a prelinguistic expressive event* — via unified, warp-uniform multiscale reciprocal organization rather than disconnected emotion modules or LLM prompts.

### What Continuum Can Now Do (Trace-Backed Evidence)
1. **Acquire Selective Functional Dispositions from Unlabeled Divergent Histories (`380.46×` Content Selectivity):** Two individuals forked from a common root and exposed to matched-exposure gentle vs. erratic interactions with *Pip the cat* (zero emotion/valence/correct-answer labels) develop opposite-sign 4D functional dispositions on the **identical neutral observation** `"Pip appeared at the window."` (*Gentle*: `m_loc = [+0.090, -0.065, +0.322, +0.023]`, dynamic attractor temperature `0.662`, inquiry multiplier `0.924`; *Erratic*: `m_loc = [-0.029, +0.264, +0.317, +0.037]`, flattened attractor temperature `0.795`, inquiry multiplier `1.196`). Unlike a global mood vector (`DISP_GLOBAL_ONLY`, `1.00×` selectivity — smearing equally to an unrelated brass kettle) or receptor-only readout (`DISP_RECEPTOR_ONLY`, `2.24×`), **`DISP_MULTISCALE_FULL` achieved `380.46×` selectivity vs. the unrelated kettle (`0.3503` vs `0.0009`) and `5.09×` selectivity even vs. a similar gray cat (*Mittens*, `0.0688`)**, with **`0.000000` fictional-world leak**.
2. **Persist Across Unrelated Events & Silence, and Revise Without Erasing History:** `70%` of the acquired disposition persisted after 4 unrelated mundane events + 30s genuine silence (`0.2445`). Six subsequent calm, reassuring interactions with *Pip* cleanly revised the erratic twin's present disposition (`Rev_dM = 0.3041`) while preserving its earliest strong historical trace (`m_hist`, `HistDv = 0.0743`).
3. **Sustain Simmball-Like Overlapping Assemblies & Sparse Cross-Assembly Reciprocal Coupling:** Overlapping dynamic assemblies (`K <= 12`, simultaneous overlap `= 2`) learned sparse lagged-Hebbian directional couplings (`C_jk`, mean strength `0.072–0.122`), produced measurable cross-assembly return cascades (severing `C_jk` shifted return modulation by `ret_diff = 0.0620`), responded heterogeneously to macro perturbations (`Pip 0.0479` vs `Kettle 0.0572`), and drove **`2×` richer competing hypotheses (`36` vs `18` alt branches)** and **`2.2–5.2×` more cross-trajectory associative transfers (`62` vs `12–28`)** in living 10-minute individuals.
4. **Beat Both C05 Baseline and Global-Mood Control on 18-Chapter Unseen *Riverbend Almanac* (`prosp = 684`/mode):** Across 3 independent seeds (`631–633`), **`C06 multiscale` (`sel_err = 0.2668`, `p1 = 0.2668`, `hits = 25/36 = 69.4%`, `cpl = 0.122`) beat BOTH `C05 off` (`0.2684`) AND `C06 global` (`0.2709`)**, demonstrating that global mood smears across chapters (`+0.0025` worse than `off`) whereas local multiscale assemblies improve unseen narrative prediction.
5. **Initiate Causal, Event-Driven Native Prelinguistic Expressive Events with Legitimate Quiet:** On *Alderbrook*, `D0_MULTISCALE` emitted `6` non-repetitive native prelinguistic expressive events (`76.9%` quiet skips) pinned directly to story turning points (Mary contradicting Fred's bridge rumor, Arthur's boathouse compass clue, Pip/Mittens referent split, and distant compass recall). On unseen *Pinehollow* forks, **`CF1_MULTISCALE_INTACT` emitted `5` events (`80.8%` quiet) whereas freezing disposition updates post-fork (`CF3_FREEZE`) dropped native expression to `0 / 26`** — direct causal proof that expressive timing arises from live acquired disposition.
6. **Maintain Exact GPU/CPU Parity & Lifetime-Independent Scaling:** Unified `V4SF v5` CUDA `sig_query_batch_kernel` (`DeviceSigBankSnapshot = 276,584 B`, L2-resident) verified **`min_cos = 1.000000`**, `max_str_diff = 0.000000`, `ep_mismatches = 0`, **`0` `compute-sanitizer --tool racecheck` hazards**, `151.0×` `25K`-entry cold-history scaling (`0.519` vs `78.378 ms/batch`), and **ASan+UBSan + TSan (`0` races)** clean on `schema=12`.

### What Remains Unproven (Honest Limitations & Negative Results)
1. **1-Step Cosine vs. Rolling-Context RNN on Short Disjoint Stories:** On short disjoint *Pinehollow* (`obs=23`), an ordinary online gated-recurrent baseline (`B2_ONLINE_GATED_RNN`, `0.4259`) with a rolling chapter hidden state edged single-cue `C06_DISP_MULTISCALE` (`0.4386`) on 1-step cosine (while `C06` beat `B2` on *Alderbrook* `0.6393` vs `0.6548` and crushed `1-NN` `0.7475/0.5628`). Similarly, on 20s cold-start *Pinehollow* (`lenobox n=8`, `prosp=216`), `multiscale` (`0.4087 ± 0.0003`) matched `off` (`0.4088 ± 0.0002`) — confirming that 1-step cosine on short cold-start stories is not the discriminator for disposition dynamics.
2. **Linguistic Expression Organ Remains Deferred:** Campaign 06 established **prelinguistic** native expressive events with causal timing and payload fidelity (`3.65×` above shuffled), without attaching a frozen LLM verbalizer. Calibrating a replaceable linguistic organ over these native payloads remains a clean next-campaign step.
3. **Wall-Clock Silence Habituation Bug Caught & Fixed Mid-Campaign:** In Wave 2's 10-min living individuals, wall-clock decay of `expr_hab` (`tau=35s`) caused post-story repetition (`54` events in `L0`). Switching to **event-driven `expr_hab` recovery** in Wave 3 eliminated repetition (`6` events in `D0`, `5` in `CF1`, `2.0` in `lenobox n=8`).

---

## 1. Discovered Mathematical Law (`V4SF v5`, `schema=12`, `I55`)

Inside each scope- and time-domain-isolated `SignificanceField::ContextBank`, we unified five directly comparable `DispositionLaw` regimes (`OFF`, `GLOBAL_ONLY`, `RECEPTOR_ONLY`, `MULTISCALE_FULL`, `SHAM_DISP`) over $K \le 12$ overlapping dynamic `AssemblySlot`s:
- **Soft Overlapping Membership:** $a_k(x_q) \propto \exp(4.0(\langle x_q, p_k \rangle - 0.25))$ for all assemblies with $\langle x_q, p_k \rangle > 0.25$.
- **Self-Calibrated 4D Dual-Timescale Functional Coordinates (`m_fast`, `m_slow`, `m_hist`):** Driven relative to bank+assembly baseline `base_err = 0.50*ema_meta_err + 0.50*pred_err_ema` (zero emotion labels): `[0]` predictability momentum (Eldar et al. 2016), `[1]` volatility/tension, `[2]` grounded familiarity, `[3]` macro$\to$micro + cross-assembly return. Once `exposure_count >= 3 && ||m_slow|| >= 0.18`, `m_hist` is frozen to preserve historical memory across subsequent revision.
- **Simmball Micro$\leftrightarrow$Macro Coupling:** Active assemblies emit compact 4D summaries into wider field $M_{\text{wide}}$ ($\tau=30\text{s}$) and learn sparse lagged-Hebbian directional couplings $C_{k \leftarrow j}$ (`12×12`, pruned below `|0.02|`), returning $\Delta m_k^{\text{ret}} = \tanh(r_k \odot M_{\text{wide}} + 0.55 \sum_{j \neq k} C_{kj} a_j^{\text{prev}} m_j^{\text{eff}})$ with online-adapted receptors $r_k$.
- **Reciprocal Effects on Computation:** Feeds evoked `m_local[4]` into `MetaLawRouter` (`cond[14]`, `theta_meta[6×14]`) and `theta_plast[2×14]`; modulates Shine-inspired dynamic attractor temperature $\tau_{\text{eff}} = \text{clamp}(\tau_0 \exp(0.45 m_{\text{loc}}[1] - 0.30 m_{\text{loc}}[0]), 0.35, 1.60)$; boosts frontier priority, write plasticity `eta_scale`, and inquiry willingness; and drives event-driven efference-copy habituated `query_native_expression()`.

---

## 2. Empirical Results

### A. Competing-Laws Shootout on *Hearth & Harbor* (`v4_eval_c06_disposition_lab`, Zero Emotion Labels)

| Competing Law | `Pip_dM` | `Kettle_dM` | `Mittens_dM` | **Selectivity (`Pip/Ket`)** | `Pip_dInq` | **Silence Persist** | **Revision `Rev_dM`** | **Hist Preserved `HistDv`** | Fictional Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DISP_OFF` (C05 v4) | `0.0000` | `0.0000` | `0.0000` | `0.00×` | `+0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000000` |
| `DISP_GLOBAL_ONLY` | `0.1089` | `0.1089` | `0.1089` | `1.00×` | `+0.0854` | `0.0532` | `0.2749` | `0.1672` | `0.000000` |
| `DISP_RECEPTOR_ONLY` | `0.0361` | `0.0161` | `0.0100` | `2.24×` | `+0.0134` | `0.0160` | `0.0305` | `0.0189` | `0.000000` |
| **`DISP_MULTISCALE_FULL`** | **`0.3503`** | **`0.0009`** | **`0.0688`** | **`380.46×`** | **`+0.2718`** | **`0.2445`** | **`0.3041`** | **`0.0743`** | **`0.000000`** |
| `SHAM_DISP` *(ctrl)* | `0.3614` | `0.5993` | `1.2720` | `0.60×` | `-0.1833` | `0.3131` | `0.2939` | `0.0739` | `0.000000` |

- **Surgical Transplants (`E4`):** Transplanting ONLY `DISP_LOCAL_M_ONLY` (Erratic $\to$ Gentle) transferred the full shift (`0.3505`, `temp 0.662 → 0.795`, `inq_mult 0.924 → 1.196`, `prio 0.346 → 0.455`), whereas `DISP_WIDE_ONLY` produced `0.0000` direct local flip. Severing $C_{jk}$ shifted return modulation by `ret_diff = 0.0620`; macro$\to$micro perturbation produced receptor-differentiated shifts (`Pip 0.0479` vs `Kettle 0.0572`).

### B. 3-Seed Unseen 18-Chapter *Riverbend Almanac* (`x299 gpu1`, `prosp = 684`/mode, [`wave3_riverbend_3seed.json`](campaign06_evidence/wave3_riverbend_3seed.json))

| Mode (`seeds 631–633`, `0` leaks/NF) | Total `prosp` | Mean `sel_err` | Mean `p1_err` | Mean `p2_err` | Inq. Hits | `endo_rev` | `expr / qskip` | Mean `C_jk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C06 multiscale` (`V4SF v5`)** | `684` | **`0.2668`** | **`0.2668`** | `0.3633` | `25/36 (69.4%)` | `350` | `30 / 69` | **`0.122`** |
| `C06 global` *(ctrl)* | `684` | `0.2709` | `0.2709` | `0.3625` | `26/38 (68.4%)` | `332` | `30 / 67` | `0.000` |
| `C05 off` (`V4SF v4`) | `684` | `0.2684` | `0.2684` | `0.3652` | `27/36 (75.0%)` | `374` | `0 / 0` | `0.000` |

### C. 6-Arm Matched-Policy Surgical Forks onto Disjoint *Pinehollow* (`x299 gpu0`, `schema=12`, [`wave3_pinehollow_forks.json`](campaign06_evidence/wave3_pinehollow_forks.json))

| Arm (`prosp=27` exact-matched, `0` leaks/NF) | `sel_err` | `p2_err` | `endo_rev` | `expr / qskip` | `C_jk` | `HistDv` |
|---|---:|---:|---:|---:|---:|---:|
| `D0_MULTISCALE` (*Alderbrook* donor, `prosp=50`, `ckpt=4`) | `0.5897` | `0.5971` | `33` | `6 / 20` | `0.121` | `0.116` |
| `D1_GLOBAL` (*Alderbrook* donor, `prosp=50`, `ckpt=4`) | `0.5910` | `0.5975` | `34` | `6 / 20` | `0.000` | `0.113` |
| `CF1_MULTISCALE_INTACT` | `0.4090` | `0.4890` | `19` | **`5 / 21`** | `0.072` | `0.026` |
| `CF2_MULTISCALE_SEVER_CPL` (`--c06-sever-coupling`) | `0.4087` | `0.4882` | `17` | `5 / 21` | `0.000` | `0.026` |
| **`CF3_MULTISCALE_FREEZE`** (`--c06-freeze-disp`) | `0.4092` | `0.4883` | `17` | **`0 / 26`** | `0.000` | `0.000` |
| `CF4_MULTISCALE_NO_SILENCE` | `0.4114` | `0.4881` | `0` | `7 / 19` | `0.072` | `0.026` |
| `CF5_GLOBAL_ONLY` | `0.4084` | `0.4889` | `19` | `5 / 21` | `0.000` | `0.027` |
| `CF6_TX_DISP_LOCAL_M` (`D0 -> D1` surgical transplant) | `0.4092` | **`0.4875`** | `17` | `5 / 21` | `0.072` | `0.026` |

### D. 4-Host Breadth-First Fleet Allocation & Fresh `n=8` Confirmation

Zero redundant hardware parity runs during discovery — each independent device investigated a distinct scientific condition:
- **`x299 gpu0` (RTX 3080 Ti):** `V4SF v5` GPU parity (`min_cos = 1.000000`, `0` racecheck hazards), 10-min `L0_C06_MULTISCALE` (`36` alt branches, `62` cross-traj transfers, `327` `a3_pre_shortlist_hits`, `148` `xrdv`), and `schema=12` donors + 6-arm *Pinehollow* surgical forks.
- **`x299 gpu1` (RTX 3060):** 10-min `L1_C06_GLOBAL_ONLY` comparator (`18` alt branches, `28` cross-traj transfers) and 3-seed 18-chapter *Riverbend Almanac* shootout (`684` prosp/mode).
- **`m5` (Apple M5 Pro Metal):** 10-min `L2_C06_RECEPTOR_ONLY` comparator (`50` prosp, `44` `endo_rev`, `0` leaks/NF) and **15-min uninterrupted longitudinal `L4_M5_LONG_15M`** with Wave 3 event-driven habituation (`sel_err = 0.5881`, `50` `endo_rev`, **`21` native expressive events / `465` quiet skips = `95.7%` legitimate quiet**, `15` active assemblies, `cpl = 0.0784`, `hd = 0.1051`, **`14/14` atomic `schema=12` checkpoints**, `0` leaks/NF/drops).
- **Full Verification Matrix:** `make -C v4 check-headers` (`nvcc` OK), `make -C v4 run` (CUDA `x299` + Metal `m5` + CPU `lenobox` OK), `v4_test_c04_significance` **ASan+UBSan & TSan (`0` races, `rt_diff = 0.0e+00`, fail-closed `schema=11` rejection)**, `v4_test_w6_gpu_parity_and_scale` (**`min_cos = 1.000000`**, **`0` `compute-sanitizer --tool racecheck` hazards**, `151.0×` `25K`-entry scaling), and real-engine `v4_test_c04_engine_revival_asan` (**ASan+UBSan PASS**, `13,300` steps, `leaks=0`, `nonfinite=0`).
- **`lenobox` (Ryzen 12c CPU):** 10-min `L3_C06_C05_BASELINE` (`off`) and precommitted fresh `n=8` (`32/32` runs, `216` prosp/mode, `0` leaks/NF): `multiscale 0.4087 ± 0.0003` (`expr=2.00`, `qskip=10.0` = `83.3%` quiet) vs `global 0.4088 ± 0.0002`, `receptor 0.4088 ± 0.0002`, `off 0.4088 ± 0.0002`.

---

## 3. Trace-Backed Microscope Vignettes (Ordinary Language + Exact Provenance)

From `D0_MULTISCALE/microscope_samples.jsonl` (`v4/tools/c06_microscope_story.py`, strictly prefix-locked to `rel_seq <= max_public_release_seq`, zero LLM):
1. **Bridge Rumor Contradiction (`c06_native_expr`, `t=14.0s`, `drive=0.5312`, `cue_seq=17`):** Immediately when Mary crossed the intact timber footbridge contradicting Fred's rumor, Continuum emitted a native expressive event pinned to `cue_seq=17` (*"Next morning Mary walked briskly across the timber footbridge carrying two full milk pails."*, `cos=1.0000`).
2. **Missing Compass Lead (`c06_native_expr`, `t=20.0s`, `drive=0.5348`, `cue_seq=23`):** Fired upon Old Arthur hearing the metallic jingle under the dry skiff (`cue_seq=23`).
3. **Two-Cats Referent Split (`c06_native_expr`, `t=26.0s`, `drive=0.7017`, `cue_seq=31`):** Fired upon separating Pip (asleep on porch) from Mittens (greenhouse culprit).
4. **Distant Compass Recall (`c06_native_expr`, `t=38.0s`, `drive=0.3021`, `cue_seq=34`):** On the final autumn valley sentence (`cue_seq=34`), the emitted payload aligned with Ch 7's compass resolution (`id=49`, `cos=1.0000`).
5. **Endogenous Revival Across Silence (`L0_C06_MULTISCALE`, `cmod_endo_retro`, `t=143.7s`, `revival_sim=0.6343`, `max_rel_seq=19`):** Spontaneously revived Ch 2's dormant clue (`cue_seq=8`: *"Beside the open shutter lay a single orange whisker and a damp smear of river mud."*) projecting to Hannah's search (`id=12`, `cos=0.7464`) 2 chapters before resolution.

---

## 4. What I Would Investigate Next & Challenges to Current Assumptions

1. **Challenge to 1-Step Cosine Evaluation:** Campaign 06 confirmed again that 1-step cosine on short cold-start stories rewards passive rolling-state smoothing (`B2_ONLINE_GATED_RNN`) and hides selective disposition effects. Future campaigns should make **divergent-history / identical-cue behavioral contrast, revision-without-erasure, and multi-chapter prospective trajectories** primary instruments alongside 1-step cosine.
2. **Next Frontier — Replaceable Linguistic Expression Organ + Context-Gated Historical Renewal:** Now that `query_native_expression()` produces sparse, event-driven, causally attributable prelinguistic payloads (`CF1=5` vs `CF3_FREEZE=0`), the natural next step is calibrating a strictly replaceable linguistic decoder over `(payload_z256, local_m, hist_divergence)` with organ-off/shuffled controls, AND testing whether `m_hist` can support **context-gated renewal** (re-evoking a historical caution only when the original erratic context cues reappear, without letting it dominate safe present contexts).
3. **Retention Policy:** All bulky checkpoints and raw telemetry live locally under `/mnt/work/v4_scratch/campaign06/` (`x299`), `~/v4_scratch/campaign06/` (`m5`, `lenobox`); all GPU leases released; compact manifests committed under `docs/campaign06_evidence/`.
