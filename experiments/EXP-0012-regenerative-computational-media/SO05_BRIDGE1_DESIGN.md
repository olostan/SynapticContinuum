# EXP-0012 SO-05 — Bridge 1 Design: Primitive Internal Thinking (Offline Relational Synthesis)

**Stage / Gate Alignment (`ROADMAP.md`):** S2 / **G2a + G2b**  
**Behavior Enabled:** Autonomous silent processing (`sw_ok == 0`) that synthesizes *new, directionally valid* relational associations (`A -> C`, `X -> Z`) from disjointly experienced premises (`A -> B`, `B -> C`), surviving mediator ablation (`CUT_B`) at probe while rejecting non-transitive confounds (`D -> G`, `I -> J`, reverse `C -> A`).  
**Remaining Causal Gap from SO-04:** `SO04_DualComp_P2` showed `mean(w_xz) < mean(w_xw)` on `4/4` `holdout65k` roots (`SO04_REPORT.md` §1.2); `SO04_F12_Quiet` had `shuf_dose_ok = false` (`0/4`) in Suite E; neither tested `CUT_B` mediator ablation at probe or `K > 4` non-transitive controls; `SO04_Fluid_Unified` had no offline relational synthesis benchmark.

---

## 1. Literature Grounding & Mechanistic Hypothesis

1. **Retrieval-Time Recurrence vs. Offline Consolidation (`REMERGE`, Kumaran & McClelland 2012):**  
   REMERGE shows that orthogonalized episodic traces can support associative inference ($A \rightarrow B, B \rightarrow C \Rightarrow A \rightarrow C$) *at retrieval* via recurrent cycling through mediator $B$. **Falsifier:** Ablating mediator $B$ at probe (`CUT_B`) destroys pure REMERGE/2-hop inference, whereas genuine offline consolidation builds a direct $A \rightarrow C$ shortcut that **survives `CUT_B`**.
2. **Non-Transitive Relational Structure (Schapiro et al. 2017; Whittington et al. 2020 TEM):**  
   Real relational worlds are not undirected co-occurrence cliques. A system that merely performs symmetric Hebbian binding or global transitive closure fails on:
   - **Convergent (common-effect) pairs:** $D \rightarrow E$ and $G \rightarrow E$ must **not** license $D \rightarrow G$ or $G \rightarrow D$.
   - **Divergent (common-cause) pairs:** $H \rightarrow I$ and $H \rightarrow J$ must **not** license $I \rightarrow J$ or $J \rightarrow I$.
   - **Reverse pairs:** $A \rightarrow B, B \rightarrow C$ must **not** license $C \rightarrow A$.
3. **Hippocampal Replay + Asymmetric STDP / Predictive Maps (Stachenfeld et al. 2017; Bono et al. 2023; Fang et al. 2023):**  
   During quiet wakefulness / SWR replay, compressed sequential reactivation ($A \rightarrow B \rightarrow C$) places presynaptic eligibility traces of $A$ within the causal potentiation window of postsynaptic $C$, engraving an asymmetric predictive shortcut $A \rightarrow C$ without needing $A$ and $C$ to co-occur online.

---

## 2. Two-Track Experimental Protocol (`N = 16,384` CPU Discovery)

### Track 1: Fixed-Role SO-04 `CUT_B` Diagnostic (`K = 4`, `N = 16,384`)
- **Purpose:** Directly test `SO04_DualComp_P2` and `SO04_F12_Quiet` on their native `K = 4` `So02Graph` (`0 -> 1`, `1 -> 2`, foil `3`) with **mediator ablation `CUT_B`** (silencing `role == 2` during the `0` probe).
- **Question:** Did SO-04's positive `UA` reflect genuine direct `0 -> 2` consolidation or merely online 2-hop `0 -> 1 -> 2` propagation?

### Track 2: Distributed Fluid `K = 12` Relational Synthesis + Non-Transitive Controls (`N = 16,384`)
- **Substrate:** `SO04_Fluid_Unified` (`n_sa=2048, n_pa=4096, n_bga=2048, n_ea=1024, n_pb=4096, n_bgb=2048, n_eb=1024`; total `N = 16,384`, zero module IDs in `Pool_A`, sparse `k_rec_a = 64`). Scalable to `65,536` on Metal.
- **`K = 12` Distributed Ensembles** (all 12 ensembles appear in trained premises — zero degree/exposure confound):
  - **Transitive Chain 1:** `0->1` (`A->B`), `1->2` (`B->C`) $\Rightarrow$ **Valid `0->2`**, **Invalid reverse `2->0`**
  - **Transitive Chain 2:** `3->4` (`X->Y`), `4->5` (`Y->Z`) $\Rightarrow$ **Valid `3->5`**, **Invalid reverse `5->3`**
  - **Convergent Non-Transitive:** `6->8` (`D->E`), `7->8` (`G->E`) $\Rightarrow$ **Invalid `6->7` & `7->6`**
  - **Divergent Non-Transitive:** `9->10` (`H->I`), `9->11` (`H->J`) $\Rightarrow$ **Invalid `10->11` & `11->10`**
- **Timeline (100% Full-Law, `sw_ok == 0` during idle):**
  1. **Disjoint Premise Training:** 3 epochs of the 8 directed pairs (`u -> v`: `u` for 10 steps, 4-step overlap/gap, `v` for 10 steps, separated by 45-step silent ITI so `A` and `C` never co-occur online).
  2. **Silent Idle Consolidation (`T_idle = 600` steps, `sw_ok == 0`):** Zero sensory writes; endogenous `BG_A` drives spontaneous `Pool_A` activity.
  3. **Probe (`FREEZE_PLASTICITY`):** Cue `u` for 15 steps; measure target ensemble `Pool_A` mean `pa_a` (over top-256 `S_A`-projected nodes for `v`, excluding cue-overlapping nodes) and mean direct synaptic weight `w(u -> v)`.

### Mandatory Causal Falsifiers & Baselines
1. **`NO_IDLE` (`T_idle = 0`):** Probe immediately after premise training.
2. **`ELAPSED_PASSIVE` (`T_idle = 600`, `FREEZE_PLASTICITY` + `CUT_BG_A`):** Same elapsed time, plasticity & endogenous replay frozen.
3. **`SHAM_IDLE` (`T_idle = 600`, `CUT_INTER_A`):** Matched `BG_A`-driven activity dose in `Pool_A`, but recurrent `A -> B -> C` causal replay severed.
4. **`CUT_B` (Mediator Ablation at Probe):** Silence `B` (`1`) and `Y` (`4`) ensembles (`pa_silence_mask` on top-256 mediator nodes) during `A`/`X` probe.
   - **Key Criterion:** `Transitive_Margin = mean(act[valid_target] - act[matched_foil])` and `NonTrans_Margin = mean(act[valid_target] - act[nontrans_confound])` must remain **significantly positive under `CUT_B`** and exceed `NO_IDLE`, `ELAPSED_PASSIVE`, and `SHAM_IDLE`.
5. **Conventional Baselines:** `Explicit_2Hop` (learns 1-hop `M_1`, evaluates `M_1^2` — collapses to `0` under `CUT_B`), `Static_Hebbian` (`T_idle = 0`), and `Leaky_Integrator` (exponential trace without asymmetric STDP).

---

## 3. Epoch 1 Empirical Findings (`N = 16,384`, `n = 4` Roots `99701..99704`)

**Artifact:** `runs/so05_disc/bridge1_final.json` (`204.16 s`, `sw_ok == 0` / `idle_sw = 0` on all arms).

### 3.1 Track 1: SO-04 Fixed-Role `CUT_B` Diagnostic (`K = 4`)
- **`SO04_DualComp_P2`:** Fails offline synthesis across `4/4` roots. `INTACT` `ua` drops to `[-0.0021, -0.1222, -0.1111, -0.2510]` under `CUT_B` (mean `-0.1216`, vs `NO_IDLE` `cutB` mean `-0.0348` and `PAS` `cutB` mean `+0.0830`).
- **`SO04_F12_Quiet`:** Mixed/non-causal. Mean `INTACT` `ua` is `+0.1469` (`cutB = +0.0442`), but on `99701` `INTACT` (`+0.3813`, `cutB = +0.2508`) is identical to `NO_IDLE` (`+0.3813`, `cutB = +0.2512`) — i.e., formed during training ITIs rather than silent idle — and `99702` collapses (`-0.1358`, `cutB = -0.4458`).

### 3.2 Track 2: Distributed Fluid `K = 12` Relational Synthesis (`N = 16,384`, `n = 4`)
- **`SO04_Fluid_Unified_Ortho` (unmodified SO-04 Fluid law, orthogonal `S_A` cues):**
  - Cleanly learns 1-hop premise weights (`wAB` mean `0.0243` vs `wF` `0.0138`, `1.76x`), with zero online `A->C` leakage (`NO_IDLE wAC = 0.0133 <= wF`).
  - **Negative Result on Offline Synthesis:** `INTACT_IDLE` (`T_idle = 600`, `pa = 0.0282`) produces `trans_cut_b` mean `-0.0019` (vs `NO_IDLE -0.0041`, `SHAM_IDLE -0.0007`), `nt_margin_cut_b = -0.0076`, and **dilutes** 1-hop `wAB` (`0.0243 -> 0.0204`) while raising `wF` (`0.0138 -> 0.0151`).
- **`SO05_Fluid_Bridge1_v10` (minimal local upgrades: `sens_gain=2.10, eta_fast=0.65, w_budget=2.20, rec_drive=2.20, post_plast_th=0.135`):**
  - Achieves stronger 1-hop `wAB` (`0.0464` vs `wF 0.0274`) without epileptic latching (`ELAPSED_PASSIVE pa = 0.0002`), **but** still yields null `trans_cut_b = -0.0025` (`nt_margin = -0.0071`) and `1hop = 0.0009`.
- **Conventional Baselines (`K = 12`):**
  - `Explicit_2Hop`: `trans_intact = 1.0000`, collapses to `trans_cut_b = 0.0000` under `CUT_B`.
  - `Static_Hebbian`: `trans_intact = 0.0000`, `trans_cut_b = 0.0000`.
  - `Leaky_Integrator`: `trans_cut_b = -0.1304` (negative due to interleaved `H->I/J` & `D/G->E` trace interference).

### 3.3 Root-Cause Diagnosis for Epoch 2
Why did distributed `Pool_A` (`n_pa = 4096`, `k_rec_a = 64`) fail `CUT_B` offline synthesis across all tested local parameterizations (`v1..v10`)?
1. **Fan-in dilution at `K = 12`:** Each disjoint ensemble (`256` nodes = `6.25%` of `Pool_A`) receives only `~4` incoming recurrent edges from any single source ensemble. At `wAB ~ 0.046`, total `rec_drive` is `~0.055`, below `fire_th_a = 0.14` (`1hop <= 0.006`), preventing `A -> B -> C` chain propagation during probe or idle.
2. **Unselective `BG_A` burst drive:** Endogenous `BG_A -> Pool_A` charges `pa_rexc` uniformly across `Pool_A`; during silent idle, `BG_A` bursts co-activate unrelated ensembles (`pa ~ 0.03–0.04`), diluting `wAB` via `w_budget` normalization rather than igniting one assembly `A` and chaining `A -> B -> C`.
3. **Training-vs-idle plasticity threshold dilemma:** Lowering `post_plast_th` (`0.09` in `v8`) lets `BG_A` noise saturate all weights uniformly (`wAB == wF`); raising `post_plast_th` (`0.135–0.14` in `v7/v10`) preserves `wAB >> wF` but blocks sub-threshold `BG_A` bursts from consolidating `A -> C` during idle.

**Recommended Epoch 2 Direction:** Genuine offline relational synthesis in a continuous fluid medium requires (a) **higher recurrent fan-in or larger/denser assembly overlap** (`N = 65,536` on Metal or `k_rec_a` scaled with `K` so `1hop > 0.15`), and (b) **spontaneous single-assembly replay ignition** (e.g., sparse `BG_A` seed + strong intra-assembly `A <-> A` attractor amplification + lateral WTA inhibition so `A` ignites alone and chains `A -> B -> C` above `post_plast_th`).

