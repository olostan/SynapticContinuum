# SynapticContinuum V4 — Campaign 07 Scientific & Developmental Report ("The Reflective Continuum")

**Issue:** [#117](https://github.com/olostan/SynapticContinuum/issues/117)  
**Branch:** `feat/v4-dev-campaign-07`  
**Starting `main`:** `8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa` (merged PR #114)  
**Durable Idea Paper:** [`ideas/sustained-interests-and-predictive-reconsideration.md`](../ideas/sustained-interests-and-predictive-reconsideration.md) (`I56`)  
**Decision Journal:** [`docs/CAMPAIGN_07_DECISION_JOURNAL.md`](CAMPAIGN_07_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign07_evidence/`](campaign07_evidence/)  
**Status:** Ready for PI review — **no self-merge, no automatic gate promotion.** No claim of subjective experience, consciousness, or human emotion.

---

## Executive Summary

Campaign 07 investigated whether Continuum can move beyond C06's diffusive 4D settling and transient `ConcernSlot`s toward **sustained dormant interests and endogenous predictive reconsideration** — acquiring an unresolved question from unlabeled experience, carrying it quietly across unrelated chapters, waking selectively on a later resonant clue, reconsidering competing discrete hypotheses against acquired memory during silence, and changing stance with full causal ancestry.

### What We Discovered & Verified (Proven vs. Unproven)
1. **Confidence-Gated Predictive Reconsideration (`I56`, [`wave1_reflective_lab.json`](campaign07_evidence/wave1_reflective_lab.json)) — *Mechanism Proven (`n=32` seeds/law):***
   - Our first sham control exposed a classic Hebbian trap: unit-normalizing `W_rev * cue_z` amplified weak random noise to unit length, causing `2.94/4` false awakenings and eroding correct beliefs (`D3_Keep = 0.72`).
   - Gating associative `W_fwd`/`W_rev` projections by **unnormalized response magnitude** (`conf = min(1.0, ||W * x||)`), calibrating `wake_sim = 0.38` (`~3σ` in 64D), and gating prior inertia contraction on actual observed evidence (`n_obs > 0`) dropped false awakenings **`15.5×`** (`2.94 → 0.19`) while achieving:
     - **`D1_Flip = 1.00`** (`32/32`, `pR = 0.990`, `100%` cleanly settled) vs `0.00` (`OFF`/`DIFFUSIVE`/`NO_SILENCE`), `0.03` (`SURPRISE_ONLY`/`VECTOR_AVG`), `0.53` (`SHAM`, `pR = 0.539`);
     - **`D2_Acc = 1.00`** (`32/32`, `pR = 0.900`) integrating 2 corroborating clues past a later misleading clue vs `0.00–0.03` baselines and `0.47` (`pR = 0.519`) `SHAM`;
     - **`D3_Keep = 0.94`** (resisting flips on noise), **`D4_Dis = 1.00`** (clean no-answer disengagement in `3.00` sweeps), **`D5_Spu = 0.00`**, and **`D6_Leak = 0.0000`** (`FICTIONAL_WORLD` → `DIRECT_OBSERVED`).
2. **Real Narrative Embeddings (`StoryWorld C06` & `Riverbend Almanac`, [`wave2_storyworld_c06_reflective.json`](campaign07_evidence/wave2_storyworld_c06_reflective.json), [`wave2_riverbend_reflective.json`](campaign07_evidence/wave2_riverbend_reflective.json)) — *Trace-Backed Evidence:***
   - On `StoryWorld C06`, `RECON_EXPLANATORY` settled **`16` interests** (vs `0` diffusive/surprise/vecavg, `4` sham) using **`74` sweeps** (vs `196–203`) with **`0.1683` `BiasHit`** (`7.25×` vs `SHAM 0.0232`, `9.9×` vs `NO_SILENCE 0.0170`).
   - On unseen 18-ch `Riverbend Almanac`, `RECON_EXPLANATORY` settled **`9` interests** (vs `1` sham, `0` baselines), cut sweeps **`2.4×`** (`138` vs `322–343`), and led `BiasHit` (`0.0749`).
   - **`V4RI v1` fail-closed checkpoint round-trip:** `14/14` bit-exact **OK**.
3. **CUDA L2-Resident Kernel & Updated `x299` Hardware Discovery (`sm_86` + `sm_120`) — *Verified:***
   - [`v4/backends/cuda_recon_kernels.cuh`](../v4/backends/cuda_recon_kernels.cuh) achieved **`max_p_diff = 1.192e-07`** GPU↔CPU parity on **both** `sm_86` and `sm_120`, and **`0` hazards** under `compute-sanitizer --tool racecheck`.
   - At `n_banks=64` (`2,048` simultaneous multi-clue reflective interests, `14.16 MiB`):
     - **`x299 cuda:0` (`RTX 3080 Ti`, `sm_86`, 80 SMs, `6.00 MiB` L2, 350W):** `594.69 us/sweep` (**`3.44M` interests/s**, `9.8K`/s/W).
     - **`x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, Blackwell, 36 SMs, `32.00 MiB` L2 [`5.33×`], `20.00 MiB` MaxPersistingL2 [`4.85×`], `15.53 GiB` VRAM, 180W, `ClusterLaunch=1`):** `836.04 us/sweep` (**`2.45M` interests/s**, **`13.6K`/s/W — `1.38×` more reflective throughput/W**; beats 3080 Ti at `n_banks=4`: `66.38 us` vs `69.13 us`).
     - *Honest null:* `cudaStreamAttributeAccessPolicyWindow` persisting L2 was neutral (`±0.1%`) at `≤ 14.16 MiB` because the working set already fits naturally in L2 during tight sweeps.
   - [`RESEARCH_FLEET.md`](../RESEARCH_FLEET.md) updated with verified hardware measurements (driver `620.70.06`, CUDA `13.5.79`).
4. **Live Engine Integration (`"V7RI"` trailer in `SignificanceField`) & Honest Multi-Seed Results:**
   - **Mechanism-level dynamics replicated `3/3` seeds** on unseen 18-ch *Riverbend Almanac* (`RTX 5060 Ti`, [`wave4_rb_3seed_5060ti.json`](campaign07_evidence/wave4_rb_3seed_5060ti.json)): `settled = 20.0` (vs `3.7` sham, `0.0` diffusive/off), `disengaged = 15.3` (vs `50.7` sham, `59.7` diffusive), `sweeps = 149.3` (vs `190.7` sham, `200.0` diffusive), `flips = 7.0` (vs `0.0` diffusive/off).
   - **Honest negative on 1-step live forecast error (`sel_err`):** The Wave 3 single-seed `sel_err` win (`0.3896` vs `0.3942`, [`wave3_gpu1_riverbend.json`](campaign07_evidence/wave3_gpu1_riverbend.json)) **did NOT replicate** across fresh seeds `7201–7203` (`explanatory 0.4202`, `p2 = 0.3738` vs `off 0.4052`, `p2 = 0.3370`, `sham 0.3967`, `p2 = 0.3019`, `diffusive 0.4695`). Similarly, on short disjoint *Pinehollow* matched-prefix forks (`RTX 3080 Ti`, [`wave3_gpu0_forks.json`](campaign07_evidence/wave3_gpu0_forks.json), `restore=YES`, `0` leaks, unequal cohorts `prosp=36..45`), `F_explanatory` (`0.5613`) produced `3` flips (vs `0` diffusive/nosilence/off) and fewer sweeps (`83` vs `99`/`101`) but trailed `F_diffusive` (`0.4746`) and `F_off` (`0.5474`) on `sel_err`.
   - **Portability & Safety:** ASan+UBSan clean (`0` errors/leaks/UB); `make -C v4 check-headers` OK for `sm_86`, `sm_120`, and `m5` (`clang++` arm64, reproduced `n=16` lab identically).

---

## Trace-Backed Ordinary-Language Vignettes (`StoryWorld C06`, Zero Keywords, Zero LLM)

- **Vignette 1 — `INTEREST 12` (6-Chapter-Old Anchor Revival & Stance Flip, `p=[0.62, 0.38] → [0.04, 0.96]`, `H: 0.66 → 0.15`, `SETTLED`):**
  - `ORIGIN` (`ab_ch07`, `seq=48`): *"Down at the boathouse dock, Old Arthur heard a faint metallic jingle under the dry skiff."*
  - `STANCE_BEFORE` (`ab_ch01`, `seq=5`, `p=0.62`): *"Old Arthur carried a bundle of willow reeds down toward the boathouse dock."* (surface setting match).
  - `STANCE_AFTER` (`ab_ch01`, `seq=4`, `p=0.38 → 0.96`): *"Hannah placed her silver pocket compass on the windowsill beside the brass watering can."*
  - `CLUES` (`ab_ch07`): `seq=49` (*"Pip darted out from beneath the cedar skiff with his leather bell collar ringing."*) + `seq=50` (*"Right where Pip had been batting willow twigs lay Hannah's silver pocket compass, scratched but working."*).
  - Ancestry: `origin_seq=48, max_rel=54, stance 5 → 4, clues=[49,50]`.
- **Vignette 2 — `INTEREST 10` (Topical Linking Without Negation Polarity, `p=[0.62, 0.38] → [0.43, 0.57]`):**
  - `ORIGIN` (`ab_ch05`, `seq=34`): *"Next morning Mary walked briskly across the timber footbridge carrying two full milk pails."*
  - Linked back to Fred's Ch.3 rumor (`seq=19`: *"loud-voiced Fred claimed the timber footbridge had collapsed into the millstream"*).
  - *Honest limitation:* Associative `W_fwd`/`W_rev` detects *topical relevance* to the rumor, not *negation/disconfirmation polarity* (`"false"` vs `"true"`).

---

## Fleet Breadth-First Allocation & Reproduction Commands

| Host / Device | Scientific Avenue | Key Artifact |
|---|---|---|
| `x299 cuda:0` (`RTX 3080 Ti`, `sm_86`) | `D0_C07` + 5 real matched-prefix forks (*Alderbrook → Pinehollow*), `racecheck`, wide throughput probe | [`wave3_gpu0_forks.json`](campaign07_evidence/wave3_gpu0_forks.json) |
| `x299 cuda:1` (`RTX 5060 Ti`, `sm_120`, 32 MiB L2) | Unseen 18-ch *Riverbend Almanac* Wave 3 & 3-seed Wave 4 confirmation, low-latency/W probe | [`wave3_gpu1_riverbend.json`](campaign07_evidence/wave3_gpu1_riverbend.json), [`wave4_rb_3seed_5060ti.json`](campaign07_evidence/wave4_rb_3seed_5060ti.json) |
| `m5` (`Apple M5 Pro`, arm64) | Portable `clang++` header check & `n=16` lab reproduction | verified inline |

```bash
# Wave 1 competing-laws lab (CPU)
g++ -std=c++20 -O2 -Wall -Wextra -Iv4 v4/apps/v4_eval_c07_reflective_lab.cpp -o /mnt/work/v4_scratch/builds/v4_eval_c07_reflective_lab
/mnt/work/v4_scratch/builds/v4_eval_c07_reflective_lab --seeds 32

# Wave 2 CUDA multi-arch parity, racecheck & L2 probe (sm_86 + sm_120)
export PATH=/usr/local/cuda-13.5/bin:$PATH
nvcc -std=c++17 -O2 --fmad=false -Iv4 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_120,code=sm_120 \
  v4/apps/v4_bench_c07_recon_cuda.cu -o /mnt/work/v4_scratch/builds/v4_bench_c07_recon_cuda
compute-sanitizer --tool racecheck /mnt/work/v4_scratch/builds/v4_bench_c07_recon_cuda --device 0 --banks 2 --iters 2
```

---

## Independent Diagnosis — Next Missing Fundamental Capabilities

Campaign 07 achieved a genuine, causally controlled **primitive of sustained dormant interest and endogenous predictive reconsideration** (`I56`). Two specific gaps explain why mechanism-level wins did not yet translate into consistent live 1-step `sel_err` gains:
1. **Decoupled Attention Budgeting (Interest Exploration vs. Immediate Prediction):** Adding `query_interest_bias()` unconditionally into `query_frontier_priority()` steals finite frontier bandwidth away from immediate next-step continuations on unrelated chapters (raising `p2_err` from `0.3019` to `0.3738`). Separating **background reflective budget** from **foreground reactive prediction budget** is the cleanest architectural fix.
2. **Signed Evidence Polarity (Disconfirmation vs. Topical Relevance):** Associative `W_fwd`/`W_rev` link *"footbridge solid"* to *"Fred claimed footbridge collapsed"* (`INTEREST 10`) without distinguishing *refutation* from *confirmation*. Integrating signed predictive residual / contradiction direction directly into `InterestClue` polarity — plus testing a strictly non-authoring replaceable linguistic expression organ on `ReconAncestryEvent` — is the highest-leverage next step for Campaign 08.

---

## Waves 5–7 Extension — Signed Polarity, Dual-Budget Breakthrough & 10-Minute Living Individual

Published on **[PR #118](https://github.com/olostan/SynapticContinuum/pull/118)** following owner feedback to investigate both core gaps inside C07 rather than deferring them.

### 1. Signed Evidence Polarity (`wave5_signed_polarity_lab.json` & `wave6_sphere_tangent_contrast.json`, `n=32` seeds)
- **Origin-removed residual + learned `W_contra` (`DUAL_W_SIGNED`):** `P1_DisC = 1.000`, `P2_Conf = 1.000`, **`P3_Neut |Δp| = 0.015`** (wake `1.00`, **`9.3×`** calmer than `SHAM 0.140`), `P4_Indir = 1.00`, **`P5_Mix = 0.997`** (vs `0.758` unsigned, `0.502` sham).
- **Exact sphere-tangent contrastive decomposition (`SPHERE_TANGENT`, $\mathbf{u}_{\text{shared}} = \text{unit}(h_1+h_2) \perp \mathbf{u}_\Delta = \text{unit}(h_1-h_2)$):** `SimCat = 0.999`, `DisC = 1.000`, `Neut |Δp| = 0.037`, `Indir = 1.00`, `Mix = 0.974`, and on **REAL `StoryWorld C06` *Mittens vs Pip* in the rain**: **`0.962`** (vs `0.571` unsigned, `0.649` origin residual).
  - *Key insight:* Direct contrastive `u_delta` excels on high-overlap entity/rumor disambiguation, whereas acquired `W_fwd`/`W_rev` excels on indirect multi-hop clues (`REAL_Compass` dropped to `0.023` when static `u_delta` overpowered `W_fwd`/`W_rev` without precision weighting). Unconditional Landau double-well bistability broke symmetry on neutral mentions (`Neut |Δp| = 0.286`).

### 2. Decoupled Dual-Budget Attention Turnaround (`wave6_rb_dualbudget_5060ti.json`, `RTX 5060 Ti`, same seeds `7201–7203`)
Replacing unconditional `query_interest_bias()` with **`AWAKE`-only, `H(p)`-weighted, `sim > 0.42`, capped `≤ 0.08` gating** + signed residual polarity flipped Wave 4's honest null into a decisive win across every metric:

| Condition (`seeds 7201–7203`, `~235` prosp/run) | `mean_sel` | `mean_p2` | `settled` | `diseng` | `sweeps` | `flips` |
|---|---:|---:|---:|---:|---:|---:|
| Wave 4 `explanatory` *(unconditional bias)* | `0.4202` | `0.3738` | `20.0` | `15.3` | `149.3` | `7.0` |
| **Wave 6 `explanatory` *(signed + dual-budget)*** | **`0.3983` (`-0.0219`)** | **`0.3170` (`-0.0568`)** | **`25.0`** | **`9.0` (`-41%`)** | **`118.7` (`-20%`)** | **`13.0` (`1.86×`)** |
| Wave 6 `off` *(paired C06 baseline)* | `0.4379` | `0.3431` | `0.0` | `0.0` | `0.0` | `0.0` |

Net gain vs `off`: **`-0.0396` on `sel_err`** and **`-0.0261` on `p2_err`**, with tighter seed variance (`[0.3947, 0.3893, 0.4111]` vs `[0.3919, 0.4081, 0.5137]`).

### 3. 10-Minute Continuous Living Individual Observed via Vivarium (`wave7_long_10m_timeline.json`, `RTX 3080 Ti`)
- Inspected live with `v4/tools/vivarium_inspect.py` (`599,999 ms`, `329,318` ticks, `67.8K items/s`, `0` drops, `0` leaks, `0` NaNs):
  - **`15` interests born**, **`31` selective wakes**, **`60` reflective sweeps**, **`5` endogenous stance flips**, **`12` settled**, **`6` disengaged**.
  - `sel_err` improved `0.7307 → 0.5950`; `p2_err` improved `0.6029 → 0.4896`.
  - During the **60s genuine silence window (`t=120.3..180.4s`)**: reciprocal silence cascades continued (`382 → 395`), `2` more silence-synthesized expressive events emerged (`17 → 19`; **`18/19` silence-synthesized, `284` quiet skips = `93.7%` quiet**), and reflective sweeps stayed completely quiet (`60 → 60`; `5,856` total retro quiet skips).
  - *Honest limitation:* `StoryWorld C06`'s 57 items finished at `t=78.2s`; `t=180..600s` verified stable post-story legitimate quiet (`0` drift). Multi-story interleaved streams are needed for multi-hour continuous development.

### 4. Wave 8 — Why `L_LONG_10M` Froze & How Endogenous Renewal Fixes It (`I58`, [`wave8_endogenous_renewal.json`](campaign07_evidence/wave8_endogenous_renewal.json))
- **Forensic diagnosis:** After `t=150s`, the GPU executed **`213,655` more batches** (`71,667 → 285,322`) while *every* cognitive/reflective/expressive loop sat frozen (`astSw=90`, `retSw=79`, `retSk: 1,405→5,846`, `silC=395`, `expr=19`, `exSk: 60→284`, `c7sw=60`). Three structural causes: (1) one-way terminal interest sinks with no cross-memory renewal path; (2) `77/134` `is_silence=1` placeholders creating fake `-0.73` anti-correlations under `-mu` mean-centering; (3) unidirectional habituation ratchets (`cue.hab`, `concern.hab`, `expr_hab`).
- **Non-periodic, non-circular solution (`I58`):** Pairwise cross-memory tension discovery during silence (`rel_ab >= θ_rel && tension_ab = rel_ab*(1 - dir_sim) >= θ_ten`, bounded `O(1)` pairs/tick, pair-visited cursor → automatic earned quiet, strictly `is_observed = false`).
  - **Controlled (`n=32`):** **`ENDO_RECOMB_REAL` `clash_discovered = 1.00`** (`mundane_false_pos = 0.00`, `ticks_to_quiet = 3.0`) vs `0.00` `SHAM` and `0.00` `NO_ENDO_RECOMB`.
  - **Real *Alderbrook* pure silence (`34` non-silence items, `523` pairs, `131` ticks to earned quiet, `29` discoveries):** **#1 discovery (`ten = 1.047, rel = 0.639, pred = -0.295`)** linked `seq=2` (*Pip calm on porch with bell collar*) ↔ `seq=12` (*orange whisker and damp river mud*), pulling witness **`seq=66`** (*Pip already asleep on porch with bell collar*, `sim = 0.62`).

### 5. Wave 9 — Closing the Existing Cross-Trajectory Loop (`wave9_closed_loop_4m.json`)
Reconnecting `SignificanceField::observe_cross_traj_transfer()` (previously discarding `lifetime_ms` after writing `W_endo_256`) back into concern re-sensitization, `ReflectiveInterestField::on_internal_collision()` (`is_observed = 0`), and `endo_update_assemblies_locked()` produced a **`2.18×` amplification** of endogenous cross-trajectory interactions over a 4-minute run (`seed=7901`, `60s` silence window `t=60..120s`):

| Individual (`240s` continuous) | `xtf` (`cross_traj`) | `ewk` | `retSw` | `silC` | `expr` | `births` | `settled` | `flips` | `p2_err` | `sel_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L_CLOSED_LOOP_4M`** (`3080 Ti`, `explanatory`) | **`24,634`** (`2.18×`) | **`1`** | **`71`** | **`378`** | **`17`** | **`15`** | **`12`** | **`5`** | **`0.5777`** | `0.6261` |
| `L_OPEN_LOOP_4M` (`5060 Ti`, `nosilence`) | `11,258` | `0` | `67` | `309` | `13` | `7` | `0` | `0` | `0.6007` | **`0.5926`** |

*Honest post-input boundary:* After `t=40s`, `xtf` stayed flat (`24,634 → 24,634`) because existing GPU frontiers collapse onto fixed-point attractors without new sensory perturbations — pinpointing **non-fixed-point itinerant dynamics** (heterogeneous slow fatigue + competitive winner-switching inside the `RTX 5060 Ti`'s `32 MiB` L2-resident assembly bank) as the decisive next architectural leap for truly autonomous post-input life.

### 6. Wave 10 — Switch-Free Continuous Modulated Regime Dynamics & Itinerancy (`I59`, [`wave10_continuous_regime_itinerancy.json`](campaign07_evidence/wave10_continuous_regime_itinerancy.json))
A **single-warp, branch-free CUDA `sm_120` kernel** (`RTX 5060 Ti`, zero `if(silence)` switch, zero timer, zero random noise) combining Hasselmo-style sensory-drive EMA, slow activity-dependent fatigue, and unresolved tension into a continuous operator mixture `[w_acq, w_retro, w_explore, w_quiet]`:

| Law (`K=32` real *Alderbrook* assemblies) | `Read(w_acq)` | `Post(w_retro+exp)` | `UniqVis` | `Switches` | `CohEdges` | `EndQuiet` | `MundaneEnd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FIXED_WEIGHTS` | `0.641` | `0.272` | `2/32` | `1` | `0.00` | `0.2457` | `0.2251` |
| `NO_FATIGUE` | `0.797` | `0.487` | `4/32` | `3` | `1.00` | `0.0290` | `0.0198` |
| `SHAM_COUPLING` | `0.797` | `0.660` | `8/32` | `17` | `0.24` | `0.1066` | `0.0201` |
| **`CONT_MOD_ITINERANT` (`I59`)** | **`0.797`** | **`0.660`** | **`14/32`** | **`32`** | **`0.59`** | `0.0909` | **`0.0201`** |

- **`7×` more distinct memories visited** than `FIXED_WEIGHTS`, **`3.5×`** more than `NO_FATIGUE`, **`2.46×` higher structural edge coherence** than `SHAM_COUPLING`, and **`11.2×` quieter** on mundane coherent worlds than `FIXED_WEIGHTS`.
- Decoded zero-input itinerary traversed `seq=4` (*silver compass*) → `seq=21` (*mail cart*) → `seq=19` (*Fred's footbridge rumor*) → `seq=2` (*Pip on porch*) → `seq=35` (*footbridge solid and dry*) → `seq=42` (*Mittens in basket*) → `seq=11` (*compass gone from windowsill*).

### 7. Wave 11 — Local Heterogeneous Adaptive Regime Dynamics & Genuine Bridge Growth (`I60`, [`wave11_hetero_adaptive_i60.json`](campaign07_evidence/wave11_hetero_adaptive_i60.json))
Upgrades `I59` with **per-assembly `w_k(t)`**, **zero-initialized endogenous tension (`u_k = 0.0`)**, **self-developed `Theta[4]`**, and **brand-new coupling bridges (`C_init == 0.0`) formed during pure silence**:

| Law (`RTX 5060 Ti`, `sm_120`, `u_k=0.0`) | `RegDiv` | `NewBridges` | `BridgePrec` | `UniqVis` | `MaxU_End` | `Theta_end` |
|---|---:|---:|---:|---:|---:|---|
| `GLOBAL_FIXED_I59` | `0.000` | `0` | `0.00` | `32/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| `HETERO_NO_PLAST` | `0.414` | `0` | `0.00` | `12/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| `HETERO_SHAM_PLAST` | `0.417` | `30` | `0.27` | `12/32` | `1.000` | `[2.60, 2.00, 2.20, 2.20]` |
| **`HETERO_ADAPTIVE` (`I60`)** | **`0.423`** | **`18`** | **`1.00`** | `12/32` | `1.000` | **`[2.60, 2.04, 2.40, 2.20]`** |

- Sample newly formed bridges (`C_init == 0.0`): `seq=5 ↔ seq=12` (*Old Arthur at boathouse dock* ↔ *orange whisker/river mud*, `sim=0.286`); `seq=4 ↔ seq=10` (*silver compass on windowsill* ↔ *Hannah returned to windowsill*, `sim=0.238`).
- *Honest caveats:* `BridgePrec = 1.00` uses the intrinsic `<proto_k, proto_j> > 0.12` gate (`3.7×` above `HETERO_SHAM_PLAST 0.27`); `MaxU_End = 1.000` indicates `u_endo_birth` currently outpaces `u_resolve` and should be balanced homeostatically before full engine admission.

### 8. Wave 12 — Three-Timescale Local Homeostatic Metaregulation (`I61`, [`wave12_homeostatic_metaregulation_i61.json`](campaign07_evidence/wave12_homeostatic_metaregulation_i61.json))
Tested on Wave 11's **exact unfixed** parameters (`0.18 / 0.16 / 0.012`, zero manual retuning, 600 zero-input steps, `RTX 5060 Ti` `sm_120`):

| Law | `PeakU` | `MaxU_End` | `MeanU_End` | `NewBridges` | `MeanRho` | `MeanEps` | `MetaDiv` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UNREGULATED_I60` | `1.000` | `1.000` | `0.353` | `18` | `0.000` | `0.000` | `0.000` |
| `GLOBAL_THERMOSTAT` | `1.000` | `1.000` | `0.346` | `18` | `0.000` | `0.000` | `0.000` |
| `LOCAL_NO_RECIP` | `0.984` | `0.071` | `0.004` | `0` | `0.000` | `0.062` | `0.339` |
| **`LOCAL_METAREG_FULL` (`I61`)** | **`0.983`** | **`0.067`** | **`0.004`** | `0` | **`0.062`** | **`0.042`** | **`0.244`** |

- **`GLOBAL_THERMOSTAT` failed** (`MaxU_End = 1.000`); **`LOCAL_METAREG_FULL` preserved `PeakU = 0.983`**, self-cured `MaxU_End` **`15×` (`1.000 → 0.067`)**, and developed differentiated per-assembly regulatory laws (`MetaDiv = 0.244–0.339`).
- *Honest trade-off:* `NewBridges` dropped `18 → 0` because metaregulatory cooling currently outpaces bridge growth — decoupling their timescales is the next step for preserving both self-regulation and recombinative discovery.

### 9. Waves 13–14 — Breaking the Saturation-vs-Growth Trade-Off (`I62`, [`wave13a_lp_vs_divnorm.json`](campaign07_evidence/wave13a_lp_vs_divnorm.json), [`wave13b_kuramoto_ctc.json`](campaign07_evidence/wave13b_kuramoto_ctc.json))
Wave 12's trade-off came from conflating **opportunity** (`tension`) with **exhaustion** (`stalled learning`) inside one scalar `u_k`, plus lacking conservation or temporal gating. Testing 3 competing principles across both `x299` GPUs:

| Principle | Device | `PeakU` | `MaxU_End` | `MeanU_End` | `NewBridges` | `BridgePrec` | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `UNREGULATED_I60` | `5060 Ti` | `1.000` | `1.000` | `0.353` | `18` | `1.00` | saturates |
| `LP_GATED_I62A` | `5060 Ti` | `0.954` | **`0.093`** | **`0.003`** | `2` | **`1.00`** | stops when stalled (`SHAM`: `22` @ `0.32`) |
| `DIVISIVE_NORM_I62B` | `5060 Ti` | `1.000` | `1.000` | `0.180` | `6` | **`1.00`** | strictly conserved `C_MaxRow=3.20` |
| `PHASE_BLIND` | `3080 Ti` | `1.000` | `1.000` | `0.562` | `48` | `1.00` | runaway |
| **`PHASE_CTC_REAL` (`K=0.55`)** | **`3080 Ti`** | **`0.330`** | **`0.000`** | **`0.000`** | **`4`** | **`1.00`** | **zero thermostat, 1 burst → earned quiet!** |
| `PHASE_SHAM` (`K=0.55`) | `3080 Ti` | `0.406` | `0.000` | `0.000` | `0` | `0.00` | control |

### 10. Waves 15–17 — Live `I63` Cascade-Coupled Kuramoto CTC & `K=256` Multi-Wave Metastability
Integrated `--c07-phase-ctc` directly into `SignificanceField::maybe_retrograde_sweep()` ([`I63`](../ideas/cascade-coupled-phase-ctc.md)):

- **Live 3-min `continuum_v4_run` ([`wave16_live_i63_ctc_3m.json`](campaign07_evidence/wave16_live_i63_ctc_3m.json), `seed=8101`):** `35` bursts, `42` bridges, `retSw: 70→81`, **`silC: 366→595` (`1.63×`)**, `swp: 56→70`, `set: 11→12`, **`sel_err: 0.6048→0.5941`**.
- **3-seed unseen *Riverbend Almanac* ([`wave17_rb_i63_3seed.json`](campaign07_evidence/wave17_rb_i63_3seed.json), `RTX 5060 Ti`, `seeds 8201–8203`):**
  - `ctc`: **`mean_sel = 0.4167`** (`-0.0162` vs `0.4329`), **`mean_p2 = 0.2951`** (`-0.0674` vs `0.3625`!), `ctcB = 27.3`, `ctcE = 33.0`, **`silC = 514.3`** (`+26%` vs `407.7`), `0` leaks / `0` NaNs.
  - *(Honest variance note: `mean_sel` driven strongly by seed `8201`: `0.3919` vs `0.4896`; `no_ctc` slightly edged `8202–8203`.)*
- **`K=256` GPU Multi-Wave Scale ([`wave17b_scale_ctc_k256.json`](campaign07_evidence/wave17b_scale_ctc_k256.json), `RTX 3080 Ti`, `32,640` pairs):**
  - `845 → 389 → 602 → 348 → 56 → 29 → 5 → 0 ...` (`7/20` active windows including rebounding wave 2, `2,274` bridges, `13/20` earned quiet windows) in **`86.24 ms` (`143.7 us/tick`)**.

---

### 11. Waves 18–22 — Escaping Static Pairwise Exhaustion (`I64`: Adjacent-Possible Synthesis, Adaptive Metrics & Synergy)

Diagnosed why `I60–I63` always exhaust: `C_kj` only ever fills missing entries of a **static** pairwise cosine matrix. Also fixed `significance_field.cpp:1981` (coalition relaxation previously always seeded from `b.assemblies[0]` instead of the newly bridged pair `(k, j)`). See [`ideas/adjacent-possible-and-multiscale-modulation.md`](../ideas/adjacent-possible-and-multiscale-modulation.md) (`I64`).

| Experiment | Device | Key Result | Control / Quiet Verification |
|---|---|---|---|
| **Wave 19A (`I64A` Adj-Possible)** [`wave19a`](campaign07_evidence/wave19a_adjacent_possible_v2.json) | `3080 Ti` | **`Recall=0.906`**, **`TransGain=+0.237`** (unseen domain), `PrecAny=0.565` | `I63` & `SHAM`: `0.000` / `+0.000`; mundane: **`0.00` spurious Gen-2**, `10.0/12` quiet tail |
| **Wave 18A Real *StoryWorld C06*** [`wave18a`](campaign07_evidence/wave18a_adjacent_possible_i64a.json) | `3080 Ti` | `[#3]` *Alderbrook* `(4→10)` ↔ *Pinehollow* `(81→86)`: **`delta_cos=0.562` vs `raw_g0=0.166` (`+0.396` lift)** | zero keywords, zero LLM, strictly `is_observed=0` |
| **Wave 20B (`I64B` `SIMMBALLS_V3`)** [`wave20b`](campaign07_evidence/wave20b_simmballs_v3.json) | `5060 Ti` | **`SNR=1.94×`**, **`Margin=+0.155`** (`+0.408` swing vs `I63`), `FalseBr=34.5` (`3.1×` < unreg) | `I63`: `1.00× / -0.253`, `SHAM`: `0.94× / -0.279`; **`QuietEnd=0.851`**, mundane `1.000` quiet |
| **Wave 21A Live 3m *StoryWorld C06*** [`wave21a`](campaign07_evidence/wave21a_live_i64a_3m.json) | `3080 Ti` | **`gen1=33, gen2=3`**, `retSw=70` (vs `66`), `expr=18` (vs `17`), `sel=0.5266` (vs `0.5272`) | exact cohort `57/95`, `0` leaks / `0` NaNs |
| **Wave 21B 3-Seed *Riverbend*** [`wave21b`](campaign07_evidence/wave21b_rb_i64a_3seed.json) | `5060 Ti` | **`gen1=34.0, gen2=2.0` (`3/3`)**, `bridges=46.7` (vs `41.3`), **`silC=716.7` (`+6.8%`)**, `sel=0.2550` | exact cohort `81/159`, `0` leaks / `0` NaNs |
| **Wave 22 (`I64AB` Synergy)** [`wave22`](campaign07_evidence/wave22_i64ab_synergy.json) | `3080 Ti` | **`Gen2Prec=0.458` (`5.5×`)**, **`Gen2Rec=0.035` (`8.75×`)**, **`TransGain=+0.306` (`+55%`)** | `I64A`: `0.083 / +0.197`, `SHAM`: `0.083 / +0.185`, `I63`/`I64B`: `0.000`; **`QuietEnd=0.982`** |

---

### 12. Waves 23–25 — Recursive Signed Transformations, `Delta^(2)` Meta-Surprise & `T1 → T2 → T3` Unlocking (`I65`)

Extending `I64` so acquired transformations become first-class signed experiences (`+T` analogy vs `-T` reversal), generate second-order meta-surprise $\Delta^{(2)} = \text{unit}(\Delta_{\text{obs}} - \mathbf{T})$, and modulate subsequent extraction ([`ideas/recursive-transformations-and-meta-law-selection.md`](../ideas/recursive-transformations-and-meta-law-selection.md)):

| Experiment | Device | Key Result | Control / Quiet Verification |
|---|---|---|---|
| **Wave 23A (`I65A` Signed Rev/Meta)** [`wave23a`](campaign07_evidence/wave23a_signed_recursive_trans.json) | `3080 Ti` | **`RevAcc=1.000`**, **`CondSwitchAcc=0.900`**, **`UnseenRevGain=+0.595`**, **`HallucErr=0.083`** | `RECKLESS`: `0.808` err (`9.7×` worse); `I64A`/`SHAM`: `0.000`; flat-world **`0.00`** spurious |
| **Wave 23A Real *StoryWorld C06*** [`wave23a`](campaign07_evidence/wave23a_signed_recursive_trans.json) | `3080 Ti` | `[REV #5]` *Fred's collapse rumor* ↔ *Mary's intact bridge proof* (**`delta_cos=-0.477`**) | zero keywords, zero LLM, strictly `is_observed=0` |
| **Wave 24B (`I65B_V2_ADAPTIVE`)** [`wave24b`](campaign07_evidence/wave24b_t1_t2_t3_unlock.json) | `5060 Ti` | **`T1=0.950 → T2=0.856 → T3=0.746`**, **`2.38/3` stages**, **`ResidEnd=0.181`** | `PASSIVE`: `T3=0.097` (`7.7×` lower), `1.00/3`; **`QuietEnd=0.901`** (vs `0.000`) |
| **Wave 25 Live Signed `I65A`** [`wave25`](campaign07_evidence/wave25_live_i65a.json) | `3080 Ti` | *Riverbend* (`3/3`): caught **`gen2=0, rev=2`** (previously misread as analogy!) → **`p2=0.3135`** (**`-0.0351`** vs `I64A`!) | *StoryWorld 3m*: `gen1=33`, `gen2=1`, `rev=1`, `0` leaks / `0` NaNs |

---

## Final Closeout Synthesis (Discovery Phase Concluded, `2026-12-26`)

Campaign 07 concluded its authorized discovery phase at `f456941` with **no self-merge and no automatic gate promotion**. PR #118 remains open for joint owner/PI architectural and scientific review.

### 1. Integrated Runtime Capabilities (`continuum_v4_run` / `V4SF` / `V4RI v1`)
These mechanisms are compiled, exercised live on CUDA (`sm_86` + `sm_120`), backward-compatible with `V4SF v6` checkpoints, and verified with `0` scope leaks and `0` nonfinite rejects:
- **Sustained dormant interests & confidence-gated predictive reconsideration (`I56`, `--c07-recon-law explanatory`):** zero-poll dormancy, unnormalized response-magnitude gating (`15.5×` fewer false wakes), discrete competing hypotheses (`M ≤ 4`), signed residual polarity, decoupled dual-budget attention (`H(p)`-weighted, `AWAKE`-only, capped `≤ 0.08`), clean closure/disengagement, and `"V7RI"` / `V4RI v1` checkpoint round-trip (`14/14` bit-exact).
- **Closed cross-trajectory endogenous feedback (`Wave 9`):** `observe_cross_traj_transfer()` wired back into concern re-sensitization, `ReflectiveInterestField::on_internal_collision()` (`is_observed = 0`), and `endo_update_assemblies_locked()` (`2.18×` cross-trajectory amplification over 4m).
- **Cascade-coupled supercritical Kuramoto CTC (`I63`, `--c07-phase-ctc`):** phase-aligned bridge discovery inside `maybe_retrograde_sweep()` with fatigue shifting and `m_hist`/`W_fwd`/`W_rev` immutability; **defect fix** at `significance_field.cpp:1981` now seeds coalition relaxation from the actual newly bridged pair `(k, j)` instead of `b.assemblies[0]`.
- **Signed adjacent-possible relational synthesis & $\Delta^{(2)}$ meta-surprise (`I64A + I65A`, `--c07-adj-rel`):** bounded per-bank `RelChangeNode[32]` (`is_observed = 0` strictly enforced) generating Gen-1 change vectors $\Delta_{kj} = \text{unit}(\text{proto}_j - \text{proto}_k)$, separating **Gen-2 analogy (`+T`, `≥ +0.48`)** from **signed reversal (`-T`, `≤ -0.48`)**, routing reversals through $\Delta^{(2)}$ meta-surprise and stronger concern re-sensitization (`c07_rel_gen1`, `c07_rel_gen2`, `c07_rel_rev`). Live *Riverbend* (`3/3` seeds) caught that 2/2 previously misclassified analogies were reversals, reducing `mean_p2` from `0.3486` (`I64A`) / `0.3432` (`I63`) to **`0.3135`**.

### 2. Laboratory Prototypes (Standalone CUDA/C++ Labs — Not Yet Integrated in Live Runtime)
These mechanisms demonstrated compelling controlled results and are preserved as reproducible prototypes for Campaign 08 integration:
- **`I58` Endogenous Cross-Memory Renewal** (`v4_eval_c07_endogenous_renewal.cpp`): `1.00` clash discovery vs `0.00` sham / no-endo, `0.00` mundane false positives.
- **`I59`–`I61` Continuous / Heterogeneous / Three-Timescale Metaregulation** (`v4_eval_c07_continuous_regime_itinerancy.cu`, `v4_eval_c07_hetero_adaptive_itinerancy.cu`, `v4_eval_c07_metaregulation.cu`): branch-free warp-uniform regime mixtures (`14/32` memories visited, `RegDiv=0.423`, `15×` self-cured saturation `MaxU_End: 1.000 → 0.067`).
- **`I62` LP-Gated Regulation, Divisive Conservation & Supercritical Kuramoto CTC** (`v4_eval_c07_wave13a_lp_divnorm.cu`, `v4_eval_c07_wave13b_kuramoto_ctc.cu`): zero-thermostat `0.000` earned quiet + `4` clean bridges vs `0` sham.
- **`I63` `K=256` Multi-Wave Scale Study** (`v4_eval_c07_wave17_scale_ctc.cu`): `845 → 389 → 602 → 348 → 56 → 29 → 5 → 0` (`143.7 us/tick` on `32,640` pairs).
- **`I64B` `SIMMBALLS_V3` Local Adaptive Salience Metric** (`v4_eval_c07_wave20b_simmballs_v3.cu`): `SubspaceSNR=1.94×`, unseen `ProbeMargin=+0.155` (`+0.408` swing vs `I63`), `3.1×` fewer false bridges than unregulated learning, `QuietEnd=0.851` (mundane `1.000`).
- **`I64AB` Relational + Adaptive Metric Synergy** (`v4_eval_c07_wave22_i64ab_synergy.cu`): `Gen2Prec=0.458` (`5.5×`), `Gen2Rec=0.035` (`8.75×`), `UnseenTransGain=+0.306` (`+55%` vs `I64A` alone), `QuietEnd=0.982`.
- **`I65B_V2_ADAPTIVE` Transformation-Driven Modulation (`T1 → T2 → T3`)** (`v4_eval_c07_wave24b_t1_t2_t3_unlock.cu`): `0.950 → 0.856 → 0.746` (`7.7×` passive), `2.38/3` stages unlocked, `ResidEnd=0.181`, `QuietEnd=0.901`.

### 3. Unresolved Limitations & Open Questions for Next Campaign
1. **Integrated end-to-end coupling:** `I64B` (local adaptive metric $g_k$), `I65B` (residual-driven recursive unlocking `T1 → T2 → T3`), and `I59`–`I61` (continuous heterogeneous metaregulation) have not yet been wired together into `SignificanceField` inside a single living individual.
2. **Checkpoint serialization & schema (updated per PI closeout review B1):** `kV4SFVersion` is bumped to `7u` (explicit fail-closed rejection of incompatible `V4SF v6` layout after `SignificanceStats` grew). Mandatory `V7C7` trailer now persists `last_coll_mod_ms`, per-slot `asm_phase`/`asm_omega`/`asm_fatigue`/`asm_ids`/`asm_slot_init`/`next_asm_id`, and bounded `rel_nodes[]` (enforcing `is_observed == 0` and slot bounds). `ReflectiveInterestField` is bumped to `V4RI v2` persisting `cfg_`, `last_endo_coll_ms_`, `anchor_cursor_`, and `ancestry_` with exact `off == len` consumption (verified by `v4_test_c07_integrity`).
3. **Signed geometric contrast vs. semantic contradiction (PI closeout review B4):** Inside the live phase-CTC loop (`significance_field.cpp`), `diff = unit(proto_j - proto_k)` is derived from `k < j` slot ordering rather than an observed temporal transition direction. Accordingly, live `c07_rel_gen2` / `c07_rel_rev` counters measure **signed geometric contrast / antagonism** between disjoint pairs, not temporally oriented transitions or verified semantic contradiction. Controlled directional lab results (`Wave 19A`, `Wave 23A`) remain separately scoped.
4. **Repeated-clue relaxation semantics (PI closeout review B4):** `ReflectiveInterestField::score_one()` recalculates scores across all stored clues on each sweep and repeatedly applies them to `p` / accumulates `contra` even with zero new evidence. Treat this as a **bounded relaxation / priority law**, not calibrated accumulation of independent Bayesian evidence.
5. **Cross-wave seed bands & corpus scope (PI closeout review B4):** Wave 25 (`seeds 8501–8503`), Wave 21B (`8401–8403`), and Wave 17 (`8201–8203`) used distinct seed bands; do not interpret cross-wave `mean_p2` differences (`0.3486 → 0.3135`) as matched-seed causal effects. `StoryWorld C06` contains `77/134` `is_silence=1` placeholders and exhausts in `<80s`; multi-hour testing requires clean interleaved multi-story corpora. Lab scaling beyond `D=64` remains open.
6. **No claim of subjective experience or consciousness:** All terms (*interest*, *quiet*, *surprise*, *analogy*, *reversal*) refer strictly to measurable computational and causal dynamics.

### 4. Closeout Verification & Hardware Release
- `make -C v4 check-headers CUDA_ARCH=sm_86` and `CUDA_ARCH=sm_120`: **OK**.
- `x299` GPUs completely idle and released (`RTX 3080 Ti`: `4/12288 MiB`, `32°C`; `RTX 5060 Ti`: `4/16311 MiB`, `42°C`; zero running Continuum processes).
- No new mechanisms or experiments added after `f456941`.
