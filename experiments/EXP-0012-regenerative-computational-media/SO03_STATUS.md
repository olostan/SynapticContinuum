# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T00:11:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 08m` / `~9h 52m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 1 — Parallel Adaptive Mini-Experiment Screening across 3 Competing Mechanism Families (`Family A`, `Family B`, `Family C`) at `N=16,384`.
- **Active Workers (Hydrogen Medium):**
  - `exp-family-a`: Building & screening `Family A` (STP + 3D boredom/novelty local modulation, ZERO `sens_gate`) on multi-phase `Aged_INTACT`, `H_shuf`/`H_none`, G1, G3, G4.
  - `exp-family-b`: Building & screening `Family B` (dual-timescale `z_slow` + locally normalized Two-Stage Tag & Capture) on 100% `NONE` G4 (no `CUT_BG_TO_A` ITIs), `H_shuf`/`SetP1`/`SetP2`, Cross-Regime, and Org B `U_B` / G2 replay fix.
  - `exp-family-c`: Building & screening `Family C` (unpartitioned fluid `Pool_A -> E_A(R^D) -> Pool_B` with local Oja receptive plasticity, STP, and reciprocal `E_B`, ZERO pre-assigned `A0..A3`/`B0..B3` roles).
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 0 Completed Findings (Verified)
1. **Engine Acceleration (`src/so03_pool.hpp`, `src/so03_perf_bench.cpp`, `src/so03_metal_probe.mm`):**
   - Persistent thread pool (`so03_pool.hpp`) delivers **2.42×** speedup at `N=16k` (`13,887 steps/s`, `0.072 ms/step`) and **1.37×** at `N=65k` (`3,894 steps/s`) with **bit-exact `0.00e+00`** numerical parity vs SO-02 baseline.
   - Runtime Metal 4 GPU shader compilation (`MTLDevice newLibraryWithSource:`, `MTLMathModeSafe`) verified: **`8,909 steps/s`** at `N=65k` (**3.13×** vs baseline CPU) and **`2,271 steps/s`** at `N=262k` (**2.38×** vs baseline CPU), 1-step parity `5.96e-08` (1 ULP float32).
2. **Exact Forensic Root Causes of SO-02 M5 Failures (`diag-auditor`):**
   - **`Aged_INTACT` failure (`A=-0.501`):** Locked ring (`w~0.85`, `e_fast_decay=0.976`) fires every ~71 steps (gap 6–10 steps); `plastic_in ~ 0.33 >> th=0.15` ignites during pre-cue/inter-pulse gaps (`t=0..15`) when `s_pres <= 0.04` (`sens_gate=1`), and 2-step `sens_ff_inh` only drops `u` to `0.29`, rebounding immediately.
   - **`H_shuf` (`-0.91..-1.00`) & `SetP1`/`SetP2` 3-node collapse:** `m5_eta_fast=0.095` gives `dw ~ 0.70` in ONE event + L1 `0.85` -> extreme recency bias overwrites balanced history and drops node 1 in `SetP2_2031` (`H = log2(3) = 1.5845`).
   - **G4 `U_B` (`+0.042`) & G2 Replay (`0.000`):** G2 recorded `t=100..260` after `A0` already ended at `t=65`. G4 `U_B` missed 2-hop responses due to `t=60..160` cutoff (~25–30 step `p_coinc` lag) AND `BG_B` slow context drift (`bg_m_B`) rotating `psi` off hardcoded `(Z+3)%4`.
   - **G4 `CUT_BG_TO_A` ITIs:** Required only because `m5_eta_fast=0.095` caused single-burst overwriting during 550-step ITIs.
   - **`r2b2r_del ~ 0`:** Suprathreshold `0.85` cue saturates `tanh(3.2*(drive-th))` to `1.0` in both intact and cut arms.
3. **Literature Synthesis (`lit-scout`):** Synthesized 6 local mechanisms with equations & failure modes: Tsodyks-Markram STD+STF (Mongillo 2008), Rabinovich WLC/SHC (2008), Hertäg-Sprekeler VIP-SST-PV predictive disinhibition (2020), Litwin-Kumar/Doiron (2014) + Zenke (2015) orchestrated plasticity, Husbands GasNets diffusive vector fields (1998), and Copycat/Careenium temperature-coupled fluid assemblies.

---

## Leading Candidates & Portfolio Status
- **Incumbent References (Immutable on `main` `8244ed96`):** `SO02_M5_SynapticScaling` (G1/G4-OrgA/Rev), `SO02_M1_PlasticRecurrentBG` (G2-replay/G3-specificity), `SO02_M4_TwoStageTagCapture` (rejected unnormalized control), `SO01_G0D1_unified` (dormant baseline).
- **Active Discovery Candidates:** `Family A` (STP + 3D modulation), `Family B` (Dual-timescale + normalized Tag-Capture), `Family C` (Fluid unpartitioned assemblies + Oja `Pool_B`).

---

## Next Decision & Rationale
- Evaluate `16k` mini-experiment screens from `exp-family-a`, `exp-family-b`, and `exp-family-c` side-by-side against `M5` and simple controls. Identify which mechanisms break the persistence-vs-responsiveness and lock-in bottlenecks, whether `Family A` + `Family B` combine cleanly, and whether `Family C` achieves genuine non-hardwired emergent assemblies.

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `59d98d3` (updating now with `so03_pool.hpp` + Phase 0 docs).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, check `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`, and run `git status`.
