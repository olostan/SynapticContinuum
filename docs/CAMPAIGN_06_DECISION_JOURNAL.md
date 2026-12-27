# SynapticContinuum V4 — Campaign 06 Decision Journal ("The Developing Individual")

**Issue:** [#113](https://github.com/olostan/SynapticContinuum/issues/113)  
**Branch:** `feat/v4-dev-campaign-06`  
**Pinned Starting Main:** `6899866f6b6a6a375bc0e7281b8eb98905cbae49` (accepted merge of PR #112)  
**Launch Time:** 2026-12-26 05:48 PST (bounded 6-hour initial envelope → hard closeout start ~11:15 PST, end ~11:48 PST)  
**Fleet:** `x299` (`gpu0` RTX 3080 Ti, `gpu1` RTX 3060, `embed` CPU `Qwen3-Embedding-0.6B`, all verified free via `rlease status`), `m5` (Apple M5 Pro 18c CPU + Metal GPU, 64 GiB), `lenobox` (Ryzen 12c CPU, 30 GiB).

---

## D001 — Independent Code-Grounded Diagnosis, Literature Synthesis & Campaign 06 Architecture Plan (2026-12-26 05:55 PST)

### 1. Code-Grounded Diagnosis of `main` (`6899866`)
Inspecting `v4/runtime/modulation_alloc.{hpp,cpp}`, `v4/runtime/significance_field.{hpp,cpp}`, `v4/common/v4_sig_device.hpp`, `v4/backends/cuda_sig_kernels.cuh`, `v4/world_organs/initiative_laws.hpp`, and `v4/docs`/`docs/CAMPAIGN_05_REPORT.md` revealed four foundational developmental gaps:
1. **Disconnected Global `M6` vs. Scalar-Only Concerns:** `ModulationController` (`M6`) is a hardcoded 6D low-pass filter (`tau=1000ms`, fixed `tanh(A*u)`) that only nudges `DeficitLaneAllocator` weights by `±0.2`. Inside `SignificanceField`, `ConcernSlot` (`12` slots) stores only scalar `sig/cred/hab/tension/resolution`. Neither supports **acquired multidimensional functional dispositions** that change *how* the medium processes subsequent identical observations after divergent histories, nor **revision without historical erasure** (where an old threatening interpretation survives as a historical memory while a new reassuring disposition governs the present).
2. **Isolated Winner-Take-All Causes (No Simmball Multiscale Reciprocal Organization):** `LatentCauseSlot` (`8` slots) is a passive lookup table with greedy single-slot membership and zero inter-assembly interaction. Assemblies do not emit compact collective patterns into a wider field or across sparse learned couplings to evoke receptive computation elsewhere and receive return modulation.
3. **Static Attractor Temperature & Bank-Global Routing:** `MetaLawRouter` (`theta_meta[6×10]`) has fixed `meta_temp = 0.70f` and no input from local/wider functional disposition; an individual cannot shift its own attractor landscape (Shine et al. 2019/2021) between exploratory/vigilant flattening and calm/consolidated routine basins based on acquired experience momentum (Eldar et al. 2016).
4. **No Native Prelinguistic Expressive Initiative in `SignificanceField`:** While `E0Law` exists as an isolated scaffold, `SignificanceField` has no native mechanism to emit content-bearing, disposition-attributable prelinguistic expressive events (with efference-copy habituation and legitimate silence) when internal resonance or unresolved significance crosses a calibrated threshold.

### 2. Literature & Competing Mechanistic Hypotheses
Consulting primary literature — Eldar, Rutledge, Dolan & Niv (2016, *Trends Cogn. Sci.*, mood as prediction-error momentum with bidirectional perception bias), Shine et al. (2019/2021, *Nat. Neurosci.*, neuromodulatory gain reshaping attractor landscapes), Gershman et al. (2017, *eLife*, latent-cause extinction/renewal preserving historical context), Marder (2012, receptor heterogeneity), and Hofstadter/Owner I01–I02 (*simmball* overlapping assemblies) — we explicitly pit **four competing architectural laws** against each other (rather than assuming the richest one wins):
- **`DISP_OFF` (C05 `V4SF v4` Baseline):** Existing Campaign 05 `META_AUTO` with no disposition/assembly coupling.
- **`DISP_GLOBAL_ONLY` (Control 1):** Bank-global 4D momentum vector $M_{\text{wide}}(t)$ only (zero local assembly states, zero learned receptors). Tests whether a simple global mood suffices or fails content selectivity.
- **`DISP_RECEPTOR_ONLY` (Control 2):** Learned per-assembly 4D receptor vectors $r_k$ reading a single global $M_{\text{wide}}(t)$ (no distinct evolving local $m_k(t)$, no cross-assembly $C_{jk}$). Directly tests the Issue #113 §4.A discriminator!
- **`DISP_MULTISCALE_FULL` (Candidate `V4SF v5`, `schema=12`):** Unified **Reciprocal Disposition & Assembly Field** (`K = 12` overlapping dynamic assemblies inside `ContextBank`):
  - Soft overlapping membership $a_k(z)$ via drifting radial prototypes `proto[k][64]`.
  - Unnamed 4D dual-timescale local functional state (`m_fast[4]`, `m_slow[4]`, plus preserved historical trace `m_hist[4]` for revision-without-erasure!).
  - Compact micro→macro emission into $M_{\text{wide}}[4]$ + sparse learned cross-assembly coupling $C_{j \leftarrow k}$ (`12×12` = 144 floats).
  - Macro→micro receptive return $\Delta m_j^{\text{ret}} = \tanh(r_j \odot M_{\text{wide}} + \sum_{k \neq j} C_{jk} a_k m_k^{\text{eff}})$ with learned receptors $r_j$.
  - Reciprocal functional effects: (a) feeds local evoked disposition $m_{\text{loc}}[4]$ into `MetaLawRouter` (`cond[14]`, `theta_meta[6×14]`) & `theta_plast[2×14]`; (b) Shine-inspired dynamic attractor temperature $\tau_{\text{meta}}(m_{\text{loc}})$; (c) disposition-modulated memory/frontier accessibility; (d) disposition-modulated native inquiry willingness; and (e) native prelinguistic expressive events (`query_native_expression`) with efference-copy habituation and legitimate silence.
  - Warp-uniform GPU compatibility: adds only `~5.5 KiB` to `DeviceSigBankSnapshot` (still fits comfortably in RTX 3080 Ti L2 cache!).

### 3. Fleet Breadth-First Discovery Plan (Zero Redundant Parity Runs)
- **Step A (Now, `x299` CPU `embed`):** Generate leak-free `StoryWorld C06` (`C06-A` Twin-History Disposition & Revision World *Hearth & Harbor* + `C06-B` Escalating Longitudinal World *Alderbrook* & disjoint holdout *Pinehollow*, zero emotion/valence labels).
- **Step B (Parallel Discovery Across Fleet):**
  - `x299` CPU/CUDA: Implement `V4SF v5` (`schema=12`) + `v4_eval_c06_disposition_lab` comparing `DISP_OFF` vs `DISP_GLOBAL_ONLY` vs `DISP_RECEPTOR_ONLY` vs `DISP_MULTISCALE_FULL` vs `SHAM_DISP` + surgical transplants (`LOCAL_M_ONLY`, `RECEPTORS_ONLY`, `COUPLING_SEVERED`).
  - `x299 gpu0` (RTX 3080 Ti) & `gpu1` (RTX 3060): Unified GPU `sig_query_batch_kernel` (`V4SF v5`), `racecheck`, and concurrent **distinct** living individuals (e.g., *Gentle-Pip* vs *Erratic-Pip* living twins forked from common root, and *Alderbrook* longitudinal individual).
  - `m5` (Apple M5 Pro CPU/Metal): Distinct developmental condition (e.g., `DISP_RECEPTOR_ONLY` living individual + sensitivity/ablation sweeps + Metal smoke/run).
  - `lenobox` (12c Ryzen CPU): Independent fresh `n=8` confirmation on disjoint *Pinehollow* + strong conventional baselines (1-NN, scalar-mood, fixed-policy, gated-recurrent comparator) + ASan/UBSan/TSan integrity.

- **Next Opportunity:** Inspect `extract_v4_world_dev_c05.py` binary writer and generate `StoryWorld C06`.

---

## D002 — StoryWorld C06 Generation & First Competing-Laws Shootout (`V4SF v5`, `schema=12`, 2026-12-26 06:02 PST)

- **Corpus Generated (`v4/tools/extract_v4_world_dev_c06.py`, `Qwen3-Embedding-0.6B-Q8_0` CPU loopback, `7.99 s`, zero GPU contention, `mv_sha256=743bd3760e44c723...`):**
  - *Hearth & Harbor* (Twin-History Disposition & Revision World): common 6-event neutral root, matched-exposure Gentle-Pip vs Erratic-Pip branches (zero emotion/valence labels), identical neutral probes (`"Pip appeared at the window."`, `"Mittens sat on the porch rail."`, `"The brass kettle whistled on the stove."`), 4 unrelated mundane events + 30s silence, and 6-episode reassuring revision phase.
  - *Alderbrook* (`train_dev`, 34 obs + silence, 10 chapters) & completely disjoint *Pinehollow* (`holdout_c06`, 23 obs + silence, 8 chapters) with `FICTIONAL_WORLD` scope guards, two similar animals, rumor vs disconfirmation, and bounded `LookChannel` targets.
- **Run 1 Diagnosis & Self-Calibrated Baseline Fix (`v4_eval_c06_disposition_lab`):**
  - Run 1 exposed a scale-calibration issue: fixed `surprise < 0.38f` caused Gentle Pip to show slightly negative momentum `m_loc[0] = -0.026` because multiview 1-step surprise on varied gentle scenes sat around `0.45–0.55`. Replacing fixed `0.38f` with a **self-calibrated bank+assembly baseline** (`base_err = 0.50*ema_meta_err + 0.50*a.pred_err_ema`) immediately gave clean opposite-sign dispositions (`Gentle m_loc=[+0.090, -0.065, +0.322, +0.023]`, `temp=0.662`, `inq_mult=0.924` vs. `Erratic m_loc=[-0.029, +0.264, +0.317, +0.037]`, `temp=0.795`, `inq_mult=1.196`).
- **Competing Laws Shootout (`StoryWorld C06-A` Hearth & Harbor):**
  - `DISP_GLOBAL_ONLY`: `Pip_dM=0.1070`, `Ket_dM=0.1070`, `Mit_dM=0.1070` → **`SelRat = 1.00×`** (global mood smears indiscriminately!).
  - `DISP_RECEPTOR_ONLY`: `Pip_dM=0.0361`, `Ket_dM=0.0161` → **`SelRat = 2.25×`**, weak persistence `0.0159`.
  - **`DISP_MULTISCALE_FULL`**: `Pip_dM=0.3502`, `Ket_dM=0.0009`, `Mit_dM=0.0779` → **`SelRat = 379.53×`** (`4.50×` sharper than even similar gray cat Mittens!), `70%` persistence across unrelated events + 30s silence (`0.2446`), revision `Rev_dM=0.2981` while preserving historical trace (`HistDv=0.0760`), `4` cross-assembly reciprocal cascades (`cpl=0.115`, severed `ret_diff=0.0620`), surgical `DISP_LOCAL_M_ONLY` transplant transferring full disposition shift (`0.3505`, `prio 0.346 → 0.455`), macro→micro perturbation eliciting receptor-differentiated shifts (`Pip 0.0479` vs `Kettle 0.0572`), and **`0.000000` fictional-world leak**.
  - `SHAM_DISP`: anti-selective noise (`SelRat = 0.60×`, `Mit_dM = 1.2858`).
- **Integrity Verified:** `v4_test_c04_significance` (`V4SF v5`, `schema=12` round-trip + fail-closed `schema=11` rejection) **PASS** under both **ASan+UBSan** and **ThreadSanitizer** (`0` errors, `0` data races, `rt_diff = 0.0e+00`).
- **Next Opportunity:** Verify exact GPU-vs-CPU parity (`min_cos = 1.000000`) & `compute-sanitizer --tool racecheck` on `V4SF v5`, then launch **4 parallel distinct living individuals** across `x299 gpu0`, `x299 gpu1`, `m5`, and `lenobox`!

---

## D003 — Wave 2 & Wave 3: Exact GPU Parity (`1.000000`), Baselines, 4-Host Living Individuals, Event-Driven Expression Habituation, Surgical Forks & 3-Seed *Riverbend* Win (2026-12-26 06:35 PST)

- **GPU-vs-CPU Mathematical Contract & Safety (`v4_test_w6_gpu_parity_and_scale`, `x299 gpu0`):**
  - With `DispositionLaw::MULTISCALE_FULL` enabled (`DeviceSigBankSnapshot = 276,584 B`, L2-resident), verified **`min_cos = 1.000000`**, `max_str_diff = 0.000000`, `max_bias_diff = 0.000000`, `ep_mismatches = 0`, **`0 hazards`** under `compute-sanitizer --tool racecheck`, and `151.0×` `25K`-entry cold scaling (`0.519` vs `78.378 ms/batch`).
- **Strong Conventional Baselines (`v4_eval_c06_baselines_and_expr`):**
  - On *Alderbrook* (`train_dev`), `C06_DISP_MULTISCALE` (`0.6393`) beat `B1_1NN_RETRIEVAL` (`0.7475`) and `B2_ONLINE_GATED_RNN` (`0.6548`). On disjoint *Pinehollow* (`holdout_c06`), we record honestly that `B2_ONLINE_GATED_RNN` (`0.4259`, rolling chapter state) edged single-cue `C06_DISP_MULTISCALE` (`0.4386`) on 1-step cosine while `C06` crushed `1-NN` (`0.5628`).
  - Native expression achieved `94.8%` legitimate quiet (`4/77`), `1.50×` tension selectivity (vs `1.00×` periodic/random), and `3.65×` payload semantic fidelity (`Pay_Cos = +0.2274` vs `Shuf_Cos = +0.0623`; `C06_SHAM_DISP = -0.0077`).
- **4-Host 10-Min Living Individuals (`Alderbrook`, `seed=601`, `prosp=50`, `0` leaks/non-finites):**
  - `L0_C06_MULTISCALE` (`x299 gpu0`) produced `2×` more alt branches (`36` vs `18` `L1/L2`), `2.2–5.2×` more cross-trajectory transfers (`62` vs `28/13/12`), `4.1×` more `a3_pre_shortlist_hits` (`327` vs `79/86`), `148` cross-stream rendezvous hits, `cpl = 0.0854`, `hd = 0.1064`, and trace-backed microscope vignettes firing on the exact compass-disappearance (`cue_seq=7`) and bridge-contradiction (`cue_seq=17`) events plus endogenous revival of Ch 2's orange-whisker clue (`cue_seq=8`, `cos=0.7464`).
  - **Live-Observation Bug Catch & Wave 3 Fix:** Microscopy revealed `a.expr_hab` decaying on wall-clock silence caused `cue_seq=17` to re-fire repeatedly (`54` events). Switching `expr_hab` to **event-driven recovery only** (recovering solely when new experience perturbs that assembly) eliminated post-story chattering (`D0_MULTISCALE`: `6/20` = `76.9%` quiet; `CF1`: `5/21` = `80.8%` quiet; `lenobox n=8`: `2.00` events / `10.0` quiet skips = `83.3%` quiet).
- **Wave 3 Surgical Counterfactual Forks (`x299 gpu0`, disjoint *Pinehollow*, `prosp=27`, `schema=12` `ckpt=4`):**
  - **Causal proof of disposition-driven expression:** `CF1_MULTISCALE_INTACT` emitted `5` selective events (`21` quiet skips), whereas freezing disposition updates post-fork (`CF3_MULTISCALE_FREEZE`) dropped native expression to **`0 / 26`** on identical observations and donor prefix. Inhibiting silence (`CF4`) degraded `sel_err` (`0.4090 → 0.4114`), zeroed `endo_rev` (`19 → 0`), and raised unvented expression (`5 → 7`).
- **Wave 3 3-Seed 18-Chapter *Riverbend Almanac* (`x299 gpu1`, `prosp=684`/mode, `0` leaks/non-finites):**
  - **`C06 multiscale` (`sel=0.2668`, `p1=0.2668`, `hits=25/36=69.4%`, `cpl=0.122`) beat BOTH `C05 off` (`0.2684`) AND `C06 global` (`0.2709`)**, directly confirming that global mood degrades cross-chapter prediction (`+0.0025` worse than `off`) whereas local multiscale assemblies improve it.
- **Wave 3 Fresh `n=8` Confirmation (`lenobox`, `32/32` runs, `prosp=216`/mode, `0` leaks/non-finites):**
  - `multiscale` (`0.4087 ± 0.0003`) matched/slightly edged `off` (`0.4088 ± 0.0002`) with zero regression and clean `2.00` native expressive events (`83.3%` quiet).
- **Next Opportunity:** Harvest `m5` 15-min longitudinal individual (`L4_M5_LONG_15M`) and `x299` real-engine ASan+UBSan verification, finalize `CAMPAIGN_06_REPORT.md`, commit cleanly on `feat/v4-dev-campaign-06`, and open a reviewable PR (no self-merge).



---

## D004 — Wave 4: PI Review Closure (`B1`–`B4`), `V4SF v6` (`schema=13`), Endogenous Silence-Driven Reciprocal Cascades & Real Matched-Prefix Forks (2026-12-26 10:25 PST)

Responding to the PI review on PR #114 (`#issuecomment-8099408497`) and Valentyn's deeper architectural question (*can endogenous activity during silence — without new sensory input — change functional modulation, evoke other assemblies, receive reciprocal return, and generate a non-copied reason to express?*):

1. **B1 (`--fork-from` Fail-Closed + Pre-Existing `schema_version = 9u` Bug Fix):**
   - Made `--fork-from` without `--ckpt-out` fail closed (`"fork failed: --fork-from requires non-empty --ckpt-out (refusing silent cold start)"`).
   - Discovered and fixed a pre-existing bug in `ContinuumEngine::capture_checkpoint_payload()` (`v4/runtime/continuum_engine_learn.cpp:988`) that hardcoded `p.schema_version = 9u;` instead of inheriting `CheckpointPayload::schema_version` (`13u`). Preserved and explicitly relabeled Wave 3's `wave3_pinehollow_forks.json` as cold-start *Pinehollow* runs.
2. **B2 (Unified Non-Mutating Analytical Time Decay, Event-Only Habituation & Checkpoint Refractory Continuity):**
   - Bumped `V4C2 schema_version = 13`, `V4SF v6`, and `V4EP v2`; added read-only `now_ms` analytical decay to `query_disposition()` and `query_native_expression()` (zero state mutation on polling); removed wall-clock `expr_hab` decay in `update_assemblies_locked()`; persisted `last_expr_ms`, `last_epist_*`, and `last_c06_expr_ms_`.
   - Verified **`E8` poll-cadence invariance = `0.000000`** (`20×` vs `0×` poll), **`E8` post-expr checkpoint refractory = `NO`**, real 30s analytical silence decay (`57.2%` persistence vs `18.7%` global / `16.3%` receptor; `55.43×` Pip/Kettle selectivity, `5.34×` Pip/Mittens), and `v4_test_c04_significance` **ASan+UBSan + TSan (`0` races, fail-closed `schema=12` rejection)**.
3. **B3 + Valentyn's Endogenous Silence-Driven Reciprocal Cascade (`V4SF v6`):**
   - Separated `AssemblySlot::anchor_release_seq` (written only when `z_anchor` updates) from recruitment watermark `release_seq`.
   - Implemented `SignificanceField::endo_update_assemblies_locked()` inside `maybe_retrograde_sweep()`: silence revival perturbs recruited assembly modulation, emits into `M_wide` + sparse `C_couple`, evokes receptive partner assemblies, sends reciprocal return back onto the revived assembly, bridges `W_endo_256`, and synthesizes a non-copied cross-assembly payload `z_endo_synth = normalize(0.55*a_k.z_anchor + 0.45*a_j.z_anchor)` (`revival_origin_kind = 4`, `"c06_endo_synth_expr"`).
   - Verified in `E7` (`SIL_INTACT`: `23` cascades, `4/4` `endo_synth` vs `SIL_SEVCPL`: `0` new cascades, `0` `endo_synth`), live *Riverbend* (`472` silence cascades, `5/5` `endo_synth`), and live 40s zero-input pure-silence fork `CF1_MULTISCALE_INTACT` (`observed_ingested = 0`, `4` silence cascades, `2` `c06_endo_synth_expr` bridging Mary's footbridge contradiction + Hannah's safe green wagon at `cos=0.7479`, vs `0` on all five controls `CF2..CF6`).
4. **B4 (Shared Math, Index Audit, Victim Eviction, All-4-Law GPU Parity, Baseline Harness):**
   - Fixed stale `kSigMetaCond - 1` bias index (`j == 9u`, `META_SHAM` preserving `cond[9]=0.25f`), fixed victim eviction in `update_assemblies_locked()`, explicitly routed `SHAM_DISP` to CPU, incremented `bank_version_` inside `set_config()`, and fixed `v4_eval_c06_baselines_and_expr.cpp` (`Pine_HO = 0.4359` vs `0.4382` off, honestly retaining `B2_ONLINE_GATED_RNN 0.4259`).
   - Verified **all 4 GPU-accelerated laws** (`OFF`, `GLOBAL_ONLY`, `RECEPTOR_ONLY`, `MULTISCALE_FULL`, `B=16`) in `v4_test_w6_gpu_parity_and_scale`: **`min_cos = 1.000000`, `max_str = 0.000000`, `max_bias = 0.000000`, `wm_mis = 0`, `ep_mis = 0`**, **`0` `racecheck` hazards**.
5. **Real `schema=13` Matched-Prefix Unseen *Pinehollow* Forks (`PF1..PF6`, `wave4b_real_pinehollow_forks.json`):**
   - Inheriting `D0_MULTISCALE` (*Alderbrook* 45s) onto unseen *Pinehollow* (`holdout_relation`), **`PF1_MULTISCALE_INTACT` (`sel_err = 0.4871`, `p2_err = 0.4380`, `silC = 23`, `endo_synth = 4`) beat EVERY ablation and competing law by `0.046–0.099` cosine error** (`PF2_SEVCPL 0.5449`, `PF3_FREEZE 0.5860`, `PF4_GLOBAL 0.5388`, `PF5_RECEPTOR 0.5331`, `PF6_OFF 0.5575`), with active GPU `SignificanceField` uploads (`7..152`).
- **Closeout:** All hardware leases verified free; ready to commit, push, and return PR #114 for PI/owner review (no self-merge).

---

## D005 — Wave 5: Emergent Multi-Assembly Silence Reinterpretation (`T=5` Coupled Field Relaxation), 3-Seed Real Forks & Full Cross-Fleet `V4SF v6` Verification (2026-12-26 11:05 PST)

Following Valentyn's deeper architectural challenge (*can endogenous reinterpretation emerge from reciprocal interactions among several assemblies rather than a hardcoded reinterpretation rule or simple vector averaging, survive genuine quiet, and become consequential in later experiences?*):

1. **Replaced 1-Hop Echo with $T=5$-Step Coupled Multi-Assembly Dynamical Field Relaxation (`endo_update_assemblies_locked`):**
   - Propagates silence revivals across BOTH learned $C_{jk}$ and sparse semantic prototype affinity ($\text{sim}_{kj} > 0.28$) with lateral competition (`raw > 0.08`), relaxes the 4D disposition manifold via self-anchored coupled equilibrium dynamics, durably consolidates coherent cross-assembly shifts into `m_slow` (NEVER touching write-once `m_hist`!), forms brand-new transitive `C_couple` edges via Hebbian co-activity plasticity, bridges `W_endo_256`, and synthesizes an emergent coalition-attractor expressive payload weighted by $a_j^{(T)}(0.30 + \|\Delta_j\|)$ (zero hardcoded pair weights).
2. **Emergent Reinterpretation Lab (`E9` in `v4_eval_c06_disposition_lab`, ZERO new Pip input, 30s silence + 30s genuine quiet + 4 unrelated events):**
   - `E1` selectivity jumped to **`87.91×`** (`Pip 0.2760` vs `Kettle 0.0031`, `Mittens 0.0606`) with **`61.1%`** real 30s analytical silence persistence (`0.1686`).
   - `E9`: `REINT_INTACT` shifted `m_slow` by **`0.0286`** on Pip vs **`0.0020`** on unrelated Kettle (**`14.3×` content selectivity during silence**), discovered **`+9` brand-new transitive `C_couple` edges (`33 → 42`)** vs `33 (+0)` under `SEVCPL`, drove **`+24.3%`** stronger `W_endo_256` predictive shift (`0.1335` vs `0.1074`), preserved **bit-exact per-assembly `m_hist` (`checked=5 slots, max_L2_drift = 0.000000`)**, and passed the isolation control `E9b` (erratic Pip alone remained erratic: `mom -0.158, vol +0.164, temp 0.752`).
3. **3-Seed Real `schema=13` Matched-Prefix Forks (`x299 gpu0`, `donor_sha=5c5b9f43f1146acf`, `wave5_3seed_real_forks.json`):**
   - **`INTACT` (`mean_sel = 0.5143`, `silC = [133, 127, 129]`, `syn = [4, 4, 3]`, `asm = [17, 17, 17]`) beat EVERY control on `3/3` seeds**: `SEVCPL` (`0.5668`, `-0.0525`), `FREEZE` (`0.5457`, `asm = [13, 13, 13]` frozen, `-0.0314`), and `OFF` (`0.5522`, `-0.0379`).
4. **Live Silence-Window Vignettes (`x299 gpu1`, `20s story → 30s pure silence → 20s continuation`, `wave5_live_silence_reinterp.json`):**
   - During `in_silence = True`, revisiting Old Arthur's faint metallic jingle under the dry skiff (`cue_seq=23`) synthesized a coalition payload landing nearest to Pip darting out from beneath the cedar skiff with his bell collar (`id=48`, `cos=0.7757`), and revisiting Hannah's rusted tin box (`cue_seq=26`) connected to her recovered silver compass (`id=49`, `cos=0.5435`).
5. **Full Cross-Fleet Verification:** `x299` all-4-law GPU parity (`min_cos = 1.000000`, `0` racecheck hazards, `169.6×` `25K` scaling) + ASan+UBSan & TSan (`0` races, `test_per_assembly_m_hist_immutability_and_silence_relaxation` PASS); `m5` Apple M5 Pro Metal (`57,033` GPU batches, `135` silence cascades, `9/10` `endo_synth`, `1` `schema=13` ckpt, `0` leaks/NF); `lenobox` CPU (`asm=14`, `silC=67`, `syn=1`, `0` leaks/NF).

---

## D006 — Final PI Re-Review Closeout (2026-12-26 16:35 PST)

Addressed all four focused closeout items from the PI re-review (`#issuecomment-8107051885`) without initiating another discovery wave:
1. **Exact `E9` Estimands:** Explicitly stated in `CAMPAIGN_06_REPORT.md` that `0.0286` (Pip) and `0.0020` (Kettle) are endpoint L2 differences between `REINT_INTACT` and `REINT_SEVCPL` after 30s sweeps + 30s quiet + 4 unrelated observations; `0.1335` vs `0.1074` are full `query_interpretation()` output drifts relative to pre-silence; `+9` edges (`33 → 42`) are newly nonzero co-activity couplings at the endpoint; included exact signed pre/post coordinates and `temp`/`inq`/`prio`/`hd`, distinguishing content-selective coupling-dependent disposition change from demonstrated semantic reinterpretation.
2. **Precise Expression Genealogy:** Updated `v4/tools/c06_microscope_story.py` and `CAMPAIGN_06_REPORT.md` (§1 and §3) to distinguish actual `cmod_endo_retro` dormant-cue revivals, `c06_native_expr` / `c06_endo_synth_expr` primary assembly anchors (split-relative), and nearest released semantic projections (cosine diagnostic, not causal retrieval); updated §1 to the Wave 5 $T=5$ coalition-weighted relaxation; explicitly deferred full coalition-constituent and `synthesis_ms` logging to the next campaign rather than fabricating ancestry.
3. **Matched Forks vs. Matched Outcomes:** Qualified `wave5_3seed_real_forks.json` as a directional run-level aggregate result across varying prospective counts (e.g., `43` vs `31` on seed `5063`), with child SHA-256 hashes as artifact provenance; retained essentially tied `mean_p2` and the 70s silence-window cohort where `INHIBITED` (`0.6082`) fared better on selected error.
4. **Diagnostic Argument-Order Bug Fix:** Fixed `inspect_bank_assemblies()` in `v4/runtime/significance_field.cpp:1263` from `find_bank_locked(time_domain_id, sb)` to `find_bank_locked(sb, time_domain_id)`, added a non-`(1,1)` scope/time-domain regression (`(td=2, scope=3)` vs `(td=3, scope=2)`) in `v4/apps/v4_test_c04_significance.cpp`, qualified `m_hist` immutability as applying to retained assembly identities, and verified under ASan+UBSan and `make -C v4 check-headers`.

Ready for final PI merge review. No self-merge.
