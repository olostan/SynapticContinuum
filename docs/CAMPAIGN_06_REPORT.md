# SynapticContinuum V4 — Campaign 06 Scientific & Developmental Report ("The Developing Individual")

**Issue:** [#113](https://github.com/olostan/SynapticContinuum/issues/113)  
**Branch:** `feat/v4-dev-campaign-06`  
**Pinned Starting Main:** `6899866f6b6a6a375bc0e7281b8eb98905cbae49` (accepted merge of PR #112)  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 13` *(fail-closed rejection of `schema <= 12`)*, `V4SF v6`, `V4EP v2`, `Microscope v3` (`c06_native_expr` + `c06_endo_synth_expr` + `cmod_endo_retro` exact genealogy)  
**Roadmap Stage:** Developmental Stage 2 / 4 / 5 Exploration — *Acquired Dispositions, Reciprocal Multiscale Organization (Simmball Field), Endogenous Silence-Driven Cascades, and Native Prelinguistic Expressive Initiative* (exploratory; no automatic roadmap gate promotion claimed; no claim of subjective experience or human emotion)  
**Decision Journal:** [`docs/CAMPAIGN_06_DECISION_JOURNAL.md`](CAMPAIGN_06_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign06_evidence/`](campaign06_evidence/)  
**Durable Idea Paper:** [`ideas/reciprocal-disposition-and-assembly-field.md`](../ideas/reciprocal-disposition-and-assembly-field.md) (`I55`)

---

## Executive Summary — What the Individual Can Now Do (and What Remains Unproven)

Campaign 06 investigated whether an enduring, asynchronous, nonlinguistic Continuum can develop **acquired functional dispositions** through unlabeled lived experience — changing not only *what* it predicts, but *what matters to it*, *how it thinks* (its attractor landscape, memory accessibility, plasticity, and inquiry willingness), *how endogenous silence cascades reorganize internal state*, and *when it initiates a prelinguistic expressive event* — via unified, warp-uniform multiscale reciprocal organization rather than disconnected emotion modules or LLM prompts.

Following the PI review on PR #114 (`B1`–`B4`) and Valentyn's architectural question on **endogenous silence-driven reciprocal development**, Wave 4 upgraded the runtime to `V4SF v6` (`V4C2 schema_version = 13`, `V4EP v2`), closed all four integrity findings, and validated live **zero-input silence cascades** and **true `schema=13` matched-prefix surgical forks**.

### What Continuum Can Now Do (Trace-Backed Evidence)
1. **Acquire Selective Functional Dispositions from Unlabeled Divergent Histories (`55.43×` Content Selectivity Under Real 30s Analytical Decay):** Two individuals forked from a common root and exposed to matched-exposure gentle vs. erratic interactions with *Pip the cat* (zero emotion/valence/correct-answer labels) develop opposite-sign 4D functional dispositions on the **identical neutral observation** `"Pip appeared at the window."` (*Gentle*: `m_loc = [+0.064, -0.023, +0.287, +0.048]`, dynamic attractor temperature `0.680`, inquiry multiplier `0.971`; *Erratic*: `m_loc = [-0.042, +0.262, +0.271, +0.062]`, flattened attractor temperature `0.798`, inquiry multiplier `1.208`). Unlike a global mood vector (`DISP_GLOBAL_ONLY`, `1.00×` selectivity — smearing equally to an unrelated brass kettle) or receptor-only readout (`DISP_RECEPTOR_ONLY`, `3.90×`), **`DISP_MULTISCALE_FULL` achieved `55.43×` selectivity vs. the unrelated kettle (`0.3043` vs `0.0055`) and `5.34×` selectivity even vs. a similar gray cat (*Mittens*, `0.0570`)**, with **`0.000000` fictional-world leak** and **`0.000000` poll-cadence invariance** (`20×` vs `0×` expression polling).
2. **Persist Across Real 30s Analytical Silence Decay and Revise Present Disposition Without Overwriting Per-Assembly History:** With Wave 4's unified read-only analytical `now_ms` decay (`E2`), `57.2%` of the acquired disposition persisted after 4 unrelated mundane events + 30s genuine silence (`0.1742` vs `0.3043`), compared to `18.7%` for `DISP_GLOBAL_ONLY` (`0.0158`) and `16.3%` for `DISP_RECEPTOR_ONLY` (`0.0069`). Six subsequent calm interactions with *Pip* revised the erratic twin's present disposition (`Rev_dM = 0.3180`, `HistDv = 0.0742`). Per-assembly `m_hist` is write-once immutable (`HistDrf = 0.0000` in `GLOBAL_ONLY` / `RECEPTOR_ONLY`; in `MULTISCALE_FULL`, query-level mixture `HistDrf = 0.2775` reflects newly matured/recruited overlapping assemblies entering the soft query mixture without overwriting existing assemblies' `m_hist`).
3. **Emergent Endogenous Reinterpretation Through Coupled Multi-Assembly Silence Relaxation (ZERO External Input):** In `V4SF v6`, revisiting an old memory during silence (`endo_update_assemblies_locked`) runs a **$T=5$-step coupled multi-assembly dynamical field relaxation** over both learned $C_{jk}$ and sparse semantic prototype affinity ($\text{sim}_{kj} > 0.28$) with lateral competition, self-anchored equilibrium settling, durable `m_slow` consolidation (while per-assembly `m_hist` remains **bit-exact immutable**), Hebbian transitive edge discovery, and coalition-attractor payload synthesis (`revival_origin_kind = 4`, `"c06_endo_synth_expr"`, zero hardcoded reinterpretation rules or pair weights).
   - **Controlled Multi-Assembly Reinterpretation Lab (`E9`, 30s silence + 30s genuine quiet + 4 unrelated events, ZERO new Pip input):** `REINT_INTACT` produced a durable `m_slow` shift of **`0.0286`** on Pip vs **`0.0020`** on unrelated Kettle (**`14.3×` content selectivity during silence**), discovered **`+9` brand-new transitive `C_couple` edges (`33 → 42`)** vs `33 (+0)` under `SEVCPL`, increased `W_endo_256` predictive shift by **`+24.3%`** (`0.1335` vs `0.1074`), preserved **bit-exact per-assembly `m_hist` (`checked=5 slots, max_L2_drift = 0.000000`)**, and passed the **non-spurious isolation control (`E9b`)** (erratic Pip without a calm coalition remained erratic: `mom -0.158, vol +0.164, temp 0.752`).
   - **Live Explicit Silence Window (`x299 gpu1`, `20s story → 30s pure silence → 20s continuation`, [`wave5_live_silence_reinterp.json`](campaign06_evidence/wave5_live_silence_reinterp.json)):** `INTACT` generated `132` silence cascades and `7/10` non-copied `c06_endo_synth_expr` payloads (`sel = 0.6268` vs `SEVCPL 0.6297`, `silC = 0`, `syn = 0`). During `in_silence = True`, revisiting Old Arthur's faint metallic jingle under the dry skiff (`cue_seq=23`) synthesized a coalition payload landing nearest to *"Pip darted out from beneath the cedar skiff with his leather bell collar ringing."* (`id=48`, `cos=0.7757`), and revisiting Hannah's rusted tin box (`cue_seq=26`) connected to her recovered silver compass (`id=49`, `cos=0.5435`).
   - **Live 40s Pure-Silence Matched-Prefix Fork (`CF1_MULTISCALE_INTACT`, `observed_ingested = 0`, `restore_transition_applied = true`):** After inheriting `D0_MULTISCALE`'s 45s *Alderbrook* `schema=13` checkpoint and receiving **zero** new observations, `CF1` generated `4` silence cascades and `2` non-copied `c06_endo_synth_expr` events (`89.3%` quiet) — blending Mary's intact footbridge contradiction (`cue_seq=17`) with Hannah's safe green wagon (`id=28`, `cos=0.7479`). All 5 controls (`CF2..CF6`) had `silC = 0` and `endo_synth = 0`.
4. **3-Seed Real `schema=13` Matched-Prefix Surgical Forks Onto Unseen *Pinehollow* (`donor_sha=5c5b9f43f1146acf`, [`wave5_3seed_real_forks.json`](campaign06_evidence/wave5_3seed_real_forks.json)):** Inheriting `D0_MULTISCALE`'s 45s *Alderbrook* checkpoint onto unseen *Pinehollow* (`holdout_relation`, `seeds 5061–5063`, `restore_transition_applied = true`, verified pre/post checkpoint SHA-256 digests), **`INTACT` (`mean_sel = 0.5143`, `silC = [133, 127, 129]`, `syn = [4, 4, 3]`, `asm = [17, 17, 17]`) beat EVERY control on `3/3` seeds**:
   - vs `SEVCPL` (`0.5668`, `silC = 0`, `syn = 0`): **`-0.0525`** mean paired improvement (`3/3` seeds);
   - vs `FREEZE` (`0.5457`, `asm = [13, 13, 13]` frozen inherited): **`-0.0314`** mean paired improvement (`3/3` seeds);
   - vs `OFF` (`0.5522`, `asm = [13, 13, 13]`): **`-0.0379`** mean paired improvement (`3/3` seeds).
   *(Honest note: `mean_p2` was nearly tied across `INTACT 0.4638`, `SEVCPL 0.4619`, `OFF 0.4581`, `FREEZE 0.4718`; the gain is specifically on `selected_policy_cos_error` where live multiscale disposition & coupled silence relaxation steer policy routing.)*
5. **Beat Both C05 Baseline and Global-Mood Control on 18-Chapter Unseen *Riverbend Almanac* (`prosp = 684`/mode):** Across 3 independent seeds (`631–633`), **`C06 multiscale` (`sel_err = 0.2668`) beat `C05 off` (`0.2684`) on 3/3 seeds (paired Δ = `-0.00067, -0.00310, -0.00091`, mean `-0.00156`; `p2_err` also 3/3 seeds better)** and beat `C06 global` (`0.2709`) on 2/3 seeds (mean paired Δ = `-0.00403`). On the Wave 4 same-backend active GPU profile (`x299 gpu1`, *Riverbend*), `multiscale` (`0.2662`, `silC=472`, `syn=5/5`) again beat `sever_cpl` (`0.2667`, `silC=0`, `syn=0/5`) and `off` (`0.2716`, `expr=0`).
6. **Maintain Exact All-4-Law GPU/CPU Parity, Fail-Closed Checkpoints, & Sanitizer Safety:** Unified `V4SF v6` CUDA `sig_query_batch_kernel` (`DeviceSigBankSnapshot = 276,584 B`, L2-resident) verified **`min_cos = 1.000000`**, `max_str_diff = 0.000000`, `max_bias_diff = 0.000000`, `wm_mis = 0`, `ep_mis = 0` across **all 4 GPU-accelerated laws** (`OFF`, `GLOBAL_ONLY`, `RECEPTOR_ONLY`, `MULTISCALE_FULL`, `B=16, valid=16/16`), **`0` `compute-sanitizer --tool racecheck` hazards**, `151.0×` `25K`-entry cold-history scaling, fail-closed `--fork-from` without `--ckpt-out`, fail-closed `schema=12` rejection on `schema=13`, and **ASan+UBSan + TSan (`0` races)** clean.

### What Remains Unproven (Honest Limitations & Negative Results)
1. **1-Step Cosine vs. Rolling-Context RNN on Short Disjoint Stories:** After fixing `v4_eval_c06_baselines_and_expr.cpp` (PI B4: actual `revision_kind_id` and endpoint `(td, scope)`), `C06_DISP_MULTISCALE` improved to `0.4359` on *Pinehollow* (beating `C05_OFF 0.4382`, `GLOBAL 0.4369`, and `1-NN 0.5628`), while an ordinary online gated-recurrent baseline (`B2_ONLINE_GATED_RNN`, `0.4259`) with a rolling chapter hidden state still edged single-cue `C06` on short disjoint *Pinehollow* (whereas `C06` beat `B2` on *Alderbrook* `0.6393` vs `0.6548`). Similarly, on 20s cold-start *Pinehollow* (`lenobox n=8`, `prosp=216`), `multiscale` (`0.4087 ± 0.0003`) matched `off` (`0.4088 ± 0.0002`).
2. **Wave 3 *Pinehollow* Runs Were Cold Starts (PI B1 — Preserved & Relabeled):** In Wave 3, `run_fork()` omitted `--ckpt-out`, causing `continuum_engine.cpp` to skip `--fork-from` silently. Wave 3's [`wave3_pinehollow_forks.json`](campaign06_evidence/wave3_pinehollow_forks.json) is preserved unaltered and explicitly relabeled below as **cold-start *Pinehollow* runs**. Wave 4 made `--fork-from` without `--ckpt-out` fail closed, fixed a pre-existing hardcoded `p.schema_version = 9u` bug in `capture_checkpoint_payload()`, and produced genuine `schema=13` matched-prefix forks (`wave4_real_schema13_forks.json` and `wave4b_real_pinehollow_forks.json`).
3. **Single-Track GPU Batch Width vs. Multi-Frontier Activation:** On slow chronological single-track stories (`n_tracks=1`, `world_step_ms=150`), `batch_size_p50 = 1` (`< 8` GPU dispatch threshold) and each event completes in `<10 ms`, leaving `~92%` of wall time in genuine `no_ready_work` quiet (`gpu_sig_uploads = 0–1`). When endogenous frontiers fan out on forked individuals (`CF1` / `PF1..PF6`), `batch_size_p50` reaches `8` and the CUDA `SignificanceField` kernel runs continuously (`gpu_sig_uploads = 7..265`, `23,005` GPU batches, `9,891` overlapped batches, `67.8K items/s`).
4. **Riverbend Secondary-Metric Trade-Offs:** While `multiscale` won `sel_err` (`3/3` seeds vs `off`) and `p2_err` (`3/3` seeds vs `off`) on *Riverbend*, `off` had slightly higher `endo_rev` (`374` vs `350`) and inquiry hits (`27/36` vs `25/36`), and `global` had slightly lower `p2_err` (`0.3625` vs `0.3633`).
5. **Linguistic Expression Organ Remains Deferred:** Campaign 06 established **prelinguistic** native and silence-synthesized expressive events with causal timing and payload fidelity (`3.65×` above shuffled), without attaching a frozen LLM verbalizer.

---

## 1. Discovered Mathematical Law (`V4SF v6`, `schema=13`, `I55`)

Inside each scope- and time-domain-isolated `SignificanceField::ContextBank`, we unified five directly comparable `DispositionLaw` regimes (`OFF`, `GLOBAL_ONLY`, `RECEPTOR_ONLY`, `MULTISCALE_FULL`, `SHAM_DISP`) over $K \le 12$ overlapping dynamic `AssemblySlot`s:
- **Soft Overlapping Membership:** $a_k(x_q) \propto \exp(4.0(\langle x_q, p_k \rangle - 0.25))$ for all assemblies with $\langle x_q, p_k \rangle > 0.25$.
- **Self-Calibrated 4D Dual-Timescale Functional Coordinates (`m_fast`, `m_slow`, `m_hist`):** Driven relative to bank+assembly baseline `base_err = 0.50*ema_meta_err + 0.50*pred_err_ema` (zero emotion labels): `[0]` predictability momentum (Eldar et al. 2016), `[1]` volatility/tension, `[2]` grounded familiarity, `[3]` macro$\to$micro + cross-assembly return. Once `exposure_count >= 3 && ||m_slow|| >= 0.18`, `m_hist` is latched write-once per assembly (`!a.has_hist`) to preserve historical memory across subsequent revision.
- **Unified Non-Mutating Analytical Decay & Event-Only Habituation (`V4SF v6`):** `query_disposition(..., now_ms)` and `query_native_expression()` evaluate analytical exponential decay (`tau_fast=20s`, `tau_slow=600s`, `tau_wide=30s`) without mutating state (`0.000000` poll-cadence drift); `m_hist` never decays; `expr_hab` recovers strictly on new sensory/endogenous events, never on wall-clock silence; and `last_expr_ms` + epistemic routing state persist across `V4SF v6` + `V4EP v2` checkpoints.
- **Simmball Micro$\leftrightarrow$Macro Coupling:** Active assemblies emit compact 4D summaries into wider field $M_{\text{wide}}$ ($\tau=30\text{s}$) and learn sparse lagged-Hebbian directional couplings $C_{k \leftarrow j}$ (`12×12`, pruned below `|0.02|`), returning $\Delta m_k^{\text{ret}} = \tanh(r_k \odot M_{\text{wide}} + 0.55 \sum_{j \neq k} C_{kj} a_j^{\text{prev}} m_j^{\text{eff}})$ with online-adapted receptors $r_k$.
- **Endogenous Silence-Driven Reciprocal Cascade (`endo_update_assemblies_locked`):** During silence, retrograde revival of a dormant unresolved memory perturbs recruited assemblies, emits into `M_wide` and `C_couple`, evokes receptive partner assemblies $j \neq k$, sends reciprocal return back onto the revived assembly $k$, bridges `W_endo_256`, and synthesizes a non-copied payload `z_endo_synth = normalize(0.55*a_k.z_anchor + 0.45*a_j.z_anchor)` (`anchor_release_seq` tracked separately from recruitment watermark `release_seq`).
- **Reciprocal Effects on Computation:** Feeds evoked `m_local[4]` into `MetaLawRouter` (`cond[14]`, `theta_meta[6×14]`, bias at `cond[9]=0.25f`) and `theta_plast[2×14]`; modulates Shine-inspired dynamic attractor temperature $\tau_{\text{eff}} = \text{clamp}(\tau_0 \exp(0.45 m_{\text{loc}}[1] - 0.30 m_{\text{loc}}[0]), 0.35, 1.60)$; boosts frontier priority, write plasticity `eta_scale`, and inquiry willingness; and drives native & silence-synthesized expressive events.

---

## 2. Empirical Results

### A. Competing-Laws Shootout & Wave 4 Integrity Lab (`v4_eval_c06_disposition_lab`, Real 30s Analytical Decay)

| Competing Law | `Pip_dM` | `Ket_dM` | `Mit_dM` | **Selectivity (`Pip/Ket`)** | `Pip_dInq` | **30s Silence Persist** | **Revision `Rev_dM`** | `HistDv` / `HistDrf`* | Fictional Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DISP_OFF` (C05 v4) | `0.0000` | `0.0000` | `0.0000` | `0.00×` | `+0.0000` | `0.0000` | `0.0000` | `0.0000 / 0.0000` | `0.000000` |
| `DISP_GLOBAL_ONLY` | `0.0843` | `0.0843` | `0.0843` | `1.00×` | `+0.0659` | `0.0158` (`18.7%`) | `0.3485` | `0.1678 / 0.0000` | `0.000000` |
| `DISP_RECEPTOR_ONLY` | `0.0424` | `0.0109` | `0.0047` | `3.90×` | `+0.0199` | `0.0069` (`16.3%`) | `0.0370` | `0.0190 / 0.0000` | `0.000000` |
| **`DISP_MULTISCALE_FULL`** | **`0.3043`** | **`0.0055`** | **`0.0570`** | **`55.43×`** | **`+0.2369`** | **`0.1742` (`57.2%`)** | **`0.3180`** | **`0.0742 / 0.2775`** | **`0.000000`** |
| `SHAM_DISP` *(ctrl)* | `0.3443` | `0.7895` | `1.2342` | `0.44×` | `-0.1590` | `0.2453` | `0.3053` | `0.0737 / 0.2738` | `0.000000` |

*\*`HistDrf` measures query-level `m_hist(z_pip)` shift before vs. after revision: per-assembly `m_hist` is write-once immutable (`0.0000` in `GLOBAL`/`RECEPTOR`), while in `MULTISCALE_FULL` revision matures/recruits an overlapping assembly into the soft query mixture.*

- **Surgical Transplants (`E4`):** `DISP_LOCAL_M_ONLY` (Erratic $\to$ Gentle) transferred the full shift (`0.3047`, `temp 0.680 → 0.798`, `inq_mult 0.971 → 1.208`, `prio 0.346 → 0.459`), whereas `DISP_WIDE_ONLY` gave `0.0000`. Severing $C_{jk}$ shifted return modulation by `ret_diff = 0.0940`; macro$\to$micro perturbation produced receptor-differentiated shifts (`Pip 0.0591` vs `Kettle 0.0714`).
- **Endogenous Silence Cascade (`E7`, 24s ZERO external input):** `SIL_INTACT` produced `23` cascades (`15` new during silence) and `4/4` silence-synthesized expressive payloads (`asm=2<->partner=3`, `anc=12+16`, `drive=0.700`), shifting `m_loc` by `0.0233` vs `SIL_SEVCPL` (`0` new cascades, `endo_synth=0`) and `0.0507` vs `SIL_INHIBITED`.
- **Poll-Cadence & Checkpoint Refractory Continuity (`E8`):** `L2_diff(20×_poll vs 0×_poll) = 0.000000`; post-expression checkpoint restore `immediate_reemit = NO`.

### B. Wave 4A & 4B — REAL `schema=13` Matched-Prefix Surgical Forks (`x299 gpu0`, Donor `D0_MULTISCALE` *Alderbrook* 45s)

Fail-closed check verified: `--fork-from` without `--ckpt-out` exits with `"Engine init failed: fork failed: --fork-from requires non-empty --ckpt-out (refusing silent cold start)"`. All 12 forks below verified `restore_transition_applied = true`, `leaked_rejected = 0`, `nonfinite_rejects = 0`.

**Wave 4B — Real `schema=13` Matched-Prefix Forks Onto Unseen *Pinehollow* (`holdout_relation`, 25s, [`wave4b_real_pinehollow_forks.json`](campaign06_evidence/wave4b_real_pinehollow_forks.json)):**

| Fork (`restore=YES`, Donor `D0_MULTISCALE`) | `prosp` | **`sel_err`** | **`p2_err`** | `asm` | `silC` | `expr` | **`endo_synth`** | `qskip` | `gpu_sig_up` | `HistDv` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PF1_MULTISCALE_INTACT`** | `37` | **`0.4871`** | **`0.4380`** | `17` | **`23`** | `5` | **`4`** | `16` | `7` | `0.126` |
| `PF2_MULTISCALE_SEVCPL` (`--c06-sever-coupling`) | `37` | `0.5449` | `0.4575` | `17` | `0` | `5` | `0` | `16` | `98` | `0.131` |
| `PF3_MULTISCALE_FREEZE` (`--c06-freeze-disp`) | `40` | `0.5860` | `0.4854` | `13` *(frozen)* | `0` | `5` | `0` | `16` | `69` | `0.111` |
| `PF4_GLOBAL_ONLY` | `40` | `0.5388` | `0.4643` | `17` | `0` | `5` | `0` | `16` | `152` | `0.115` |
| `PF5_RECEPTOR_ONLY` | `40` | `0.5331` | `0.4722` | `17` | `0` | `5` | `0` | `16` | `69` | `0.125` |
| `PF6_OFF_CONTROL` | `37` | `0.5575` | `0.4830` | `13` *(frozen)* | `0` | `0` | `0` | `8` | `74` | `0.111` |

**Wave 4A — Real `schema=13` Matched-Prefix 40s Pure-Silence Forks (`observed_ingested = 0`, [`wave4_real_schema13_forks.json`](campaign06_evidence/wave4_real_schema13_forks.json)):**
- `D0_MULTISCALE` (*Alderbrook* 45s donor): `prosp=48`, `sel_err=0.6350`, `asm=15`, `cpl=0.211`, **`silC=129`**, `expr=6` (**`endo_synth=5`**), `qskip=20`.
- **`CF1_MULTISCALE_INTACT` (`observed_ingested = 0`, `restore=YES`, `gpu_sig_uploads = 265`, `23,005` GPU batches, `bs_p50 = 8`):** **`silC = 4`**, `expr = 3` (**`endo_synth = 2`**), `qskip = 25` (`89.3%` quiet), `hd = 0.128`.
- `CF2_SEVCPL`, `CF3_FREEZE`, `CF4_GLOBAL`, `CF5_RECEPTOR`, `CF6_OFF` (`observed_ingested = 0`, `restore=YES`, `asm=13`, `cpl=0.164`): **`silC = 0` and `endo_synth = 0` on ALL FIVE controls** (`CF6_OFF`: `expr = 0`).

### C. 3-Seed Unseen 18-Chapter *Riverbend Almanac* & Same-Backend Active GPU Profile (`x299 gpu1`)

**Wave 3 3-Seed Shootout (`prosp = 684`/mode, [`wave3_riverbend_3seed.json`](campaign06_evidence/wave3_riverbend_3seed.json)):**

| Mode (`seeds 631–633`, `0` leaks/NF) | Total `prosp` | Mean `sel_err` | Paired Δ vs `off` (631 / 632 / 633) | Mean `p2_err` | Inq. Hits | `endo_rev` | `expr / qskip` | Mean `C_jk` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`C06 multiscale` (`V4SF v5`)** | `684` | **`0.2668`** | **`-0.00067 / -0.00310 / -0.00091` (3/3)** | `0.3633` | `25/36` | `350` | `30 / 69` | **`0.122`** |
| `C06 global` *(ctrl)* | `684` | `0.2709` | `+0.00562 / +0.00302 / -0.00122` (1/3) | **`0.3625`** | `26/38` | `332` | `30 / 67` | `0.000` |
| `C05 off` (`V4SF v4`) | `684` | `0.2684` | baseline | `0.3652` | **`27/36`** | **`374`** | `0 / 0` | `0.000` |

**Wave 4 Same-Backend Active GPU Profile (*Riverbend*, `x299 gpu1`, 30s, [`wave4_active_gpu_profile.json`](campaign06_evidence/wave4_active_gpu_profile.json)):**
- `multiscale`: `sel_err = 0.2662`, `silC = 472`, `expr = 5 (endo_synth = 5)`, `cpl = 0.471`, `gpu_up = 0`, `bs_p50/p95 = 1/1`, `no_ready_work_ms = 27,809/30,000`.
- `sever_cpl`: `sel_err = 0.2667`, `silC = 0`, `expr = 5 (endo_synth = 0)`, `cpl = 0.000`, `gpu_up = 1`, `bs_p50/p95 = 1/6`.
- `off`: `sel_err = 0.2716`, `silC = 0`, `expr = 0`, `gpu_up = 0`, `bs_p50/p95 = 1/2`.

### D. Historical Wave 3 Cold-Start *Pinehollow* Runs (Relabeled per PI B1, [`wave3_pinehollow_forks.json`](campaign06_evidence/wave3_pinehollow_forks.json))

Preserved unaltered for provenance; prior to Wave 4's fail-closed fix, `run_fork()` omitted `--ckpt-out`, so `CF1..CF6` below ran as **cold-start *Pinehollow* runs** (`prosp=27`), demonstrating cold-start causal sensitivity (`CF1` `expr=5/21` vs cold-start `CF3_FREEZE` `expr=0/26`, `CF4_NO_SILENCE` `sel_err 0.4090 → 0.4114`). Superseded for inherited-prefix evaluation by Wave 4A & 4B above.

### E. 4-Host Breadth-First Fleet Allocation, `n=8` Confirmation & Verification Matrix

- **`x299 gpu0` (RTX 3080 Ti):** All-4-law `V4SF v6` GPU parity (`min_cos = 1.000000`, `0` racecheck hazards), 10-min `L0_C06_MULTISCALE` (`36` alt branches, `62` cross-traj transfers, `327` `a3_pre_shortlist_hits`, `148` `xrdv`), and Wave 4A/4B real `schema=13` matched-prefix forks.
- **`x299 gpu1` (RTX 3060):** 10-min `L1_C06_GLOBAL_ONLY` comparator, 3-seed *Riverbend Almanac* shootout, and Wave 4 active GPU profile.
- **`m5` (Apple M5 Pro Metal):** 10-min `L2_C06_RECEPTOR_ONLY` comparator and **15-min uninterrupted longitudinal `L4_M5_LONG_15M`** (`sel_err = 0.5881`, `50` `endo_rev`, `21` native expressive events / `465` quiet skips = `95.7%` legitimate quiet, `14/14` atomic checkpoints, `0` leaks/NF).
- **`lenobox` (Ryzen 12c CPU):** 10-min `L3_C06_C05_BASELINE` (`off`) and precommitted fresh `n=8` (`32/32` runs, `216` prosp/mode, `0` leaks/NF): `multiscale 0.4087 ± 0.0003` (`expr=2.00`, `83.3%` quiet) vs `global/receptor/off 0.4088 ± 0.0002`.
- **Full Cross-Fleet Verification Matrix (`V4SF v6`, `schema=13`):**
  - `x299` CUDA: `make -C v4 check-headers` (`nvcc` OK), `make -C v4 run` OK, `v4_test_c04_significance` **ASan+UBSan & TSan (`0` races, fail-closed `schema=12` rejection, bit-exact per-assembly `m_hist` immutability `max_drift = 0.000000`)**, full real-engine `v4_test_c04_engine_revival_asan` (**ASan+UBSan PASS**, `32,560` steps, `leaks=0`, `nonfinite=0`), and `v4_test_w6_gpu_parity_and_scale` (**all 4 GPU laws `min_cos = 1.000000`**, **`0` `compute-sanitizer --tool racecheck` hazards**, `169.6×` `25K`-entry scaling).
  - `m5` Apple M5 Pro Metal ([`wave5_m5_metal_v6.json`](campaign06_evidence/wave5_m5_metal_v6.json)): clean Metal build + 70s silence-window run (`57,033` GPU batches, `44,063` overlapped, `bs_p50 = 8`, `135` silence cascades, `9/10` `endo_synth`, `1` atomic `schema=13` checkpoint, `0` leaks/NF).
  - `lenobox` Ryzen 12c CPU: clean CPU build + `V4SF v6` smoke (`asm=14`, `silC=67`, `expr=2 (syn=1)`, `0` leaks/NF).

---

## 3. Trace-Backed Microscope Vignettes (Ordinary Language + Exact Provenance)

Extracted via `v4/tools/c06_microscope_story.py` (strictly prefix-locked to `rel_seq <= max_public_release_seq`, zero LLM):
1. **Pure-Silence Cross-Assembly Synthesis (`CF1_MULTISCALE_INTACT`, `c06_endo_synth_expr`, `lifetime_ms=45291`, `observed_ingested=0`, `drive=0.6115`):** During 40 seconds of zero-input silence immediately after inheriting *Alderbrook*, Continuum revisited `cue_seq=17` (*"Next morning Mary walked briskly across the timber footbridge carrying two full milk pails."*). Through sparse cross-assembly coupling, the silence cascade synthesized a **non-copied** payload whose nearest prefix-locked anchor was a *different* reassurance memory (`id=28`, `cos=0.7479`: *"Hannah turned off the parlor lamp and saw her own green wagon parked safely in the dry driveway."*). In contrast, 6 seconds later (`lifetime_ms=51291`), an unblended `c06_native_expr` on `cue_seq=17` mapped back to `id=33` (`cos=1.0000`). Under `--c06-sever-coupling` (`CF2`), all `c06_endo_synth_expr` events vanished (`0`).
2. **Bridge Contradiction vs. Transformed Silence Revisit (`D0_MULTISCALE`, `train_dev`):** At `t=10.1s` (`c06_native_expr`, `cue_seq=17`), Continuum emitted the exact bridge-contradiction anchor (`cos=1.0000`). At `t=28.1s` (`c06_endo_synth_expr`, `cue_seq=17`, `drive=0.8199`), revisiting the same event through silence cascades produced a transformed cross-assembly blend (`cos=0.7179`), alongside non-copied blends for the Mittens/Pip referent split (`cue_seq=30`, `cos=0.7859`; `cue_seq=31`, `cos=0.8069`) and Hannah's rusted tin box (`cue_seq=26`, `cos=0.7359`).
3. **Endogenous Revival Across Silence (`L0_C06_MULTISCALE`, `cmod_endo_retro`, `t=143.7s`, `revival_sim=0.6343`, `max_rel_seq=19`):** Spontaneously revived Ch 2's dormant clue (`cue_seq=8`: *"Beside the open shutter lay a single orange whisker and a damp smear of river mud."*) projecting to Hannah's search (`id=12`, `cos=0.7464`) 2 chapters before resolution.

---

## 4. Next Frontier & Retention Policy

1. **Replaceable Linguistic Expression Organ + Context-Gated Historical Renewal:** Calibrate a strictly replaceable linguistic decoder over `(payload_z256, local_m, hist_divergence, is_endo_synthesized)` with organ-off/shuffled controls, and test whether `m_hist` can drive context-gated renewal when original erratic cues reappear without dominating safe present contexts.
2. **Retention Policy:** All bulky checkpoints and raw telemetry live locally under `/mnt/work/v4_scratch/campaign06/` (`x299`), `~/v4_scratch/campaign06/` (`m5`, `lenobox`); all GPU leases released; compact manifests committed under `docs/campaign06_evidence/`.
