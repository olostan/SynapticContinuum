# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T00:43:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 40m` / `~9h 20m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 3 — Testing Core Physical Breakthrough (**Frequency/Repetition-Dependent `e_slow`-Gated STP**) + Fluid Async `BG_A` (`C3`) + Closed-Loop Action Grounding Design (`Track D`).
- **Active Workers (4 parallel Hydrogen Medium):**
  - `exp-family-b` (`SO03_Unified_AB2`): `e_slow`-gated STP + smooth normalized Two-Stage Tag-Capture + 3D modulation (ZERO `sens_gate`) — testing if `19.58x w_xz/w_xw` now expresses as strong `U_A_sub` AND `U_B_sub` while passing 4/4 `Aged_INTACT` phases & Cross-Regime reversal.
  - `exp-family-a` (`SO03_A3`): Simpler single-weight L1 competitor + `e_slow`-gated STP + novelty-gated LTD + component ablations.
  - `exp-family-c` (`SO03_C3`): Unpartitioned fluid `Pool_A -> E_A(R^4) -> Pool_B` with warm asynchronous `BG_A` (fixing 550-step wave latching) + `e_slow`-gated STP for zero-latch turnover and fluid G3/G4.
  - `substrate-theorist` (`Track D Design`): Minimal zero-oracle closed-loop sensorimotor environment design (Org B actuator altering `S_A` observations, with open-loop/sham controls).
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 2 Completed Findings (Verified at `N=16,384`, Seeds `4001, 4002`)
1. **`SO03_AB_Hybrid` (`src/so03_hybrid_ab.hpp`):**
   - Dropping `z_slow` smearing & hard `e_fast` cliff completely fixed G3 inversion (`P1_fwd=+1.000, H=1.99`, `H_none=-0.056, H=1.99`), restored Cross-Regime reversal (`+0.950 -> -0.892` in `v1`), achieved **`19.58× w_xz/w_xw` selectivity in 100% `NONE` 550-step ITI G4** (`7.61×` at 200-step ITI), `G1_6k=39–46.5 (lat=0)`, and `G2 interact=0.515`.
   - **Key Physical Diagnosis:** Raw `a[j]`-depleting STP depleted `x_stp` to `~0.65` *during the 25-step `X` probe itself*, keeping `w_xz ~ 0.35` slightly subthreshold (`plastic_in=0.109 < 0.15`)! **Fix (`e_slow`-gated STP):** Deplete `x_stp` ONLY on repeated firing (`max(0, e_slow[j] - e_stp_th) * max(0, a[j] - th_pre)`), so a rested `X` probe transmits at full strength `~1.0` while repetitive limit cycles deplete strongly!
2. **`SO03_A2` (`src/so03_family_a2.hpp`):**
   - Verified `G2 interact=0.504`, novelty-boosted LTD achieved `T5_S2=-0.875` (`A2_v3`), clean `G1_6k=31 (lat=0, H=3.14)` and `P1/P2` (`+0.65/-0.92`, `+0.58/-1.00`), `H_shuf |D|=0.143–0.269`.
   - Confirmed fast naive STP recovery (`tau_rec=125`) regressed `T1_minA` (`-0.20`), further motivating `e_slow`-gated STP!
3. **`SO03_C2` (`src/so03_family_c2.hpp`, Unpartitioned Fluid Pool):**
   - Verified **100% arbitrary-phase novelty interruption (`IntAcc=1.000`, ZERO `sens_gate`)**, Oja `Pool_B` amplification **4.2–10.7×** over `NoPlast`, overlapping assemblies (`Jaccard=0.25–0.28`), and `tf(S/F)=3.0–4.1×`.
   - Diagnosed T1 burst latching (`4.5` waves in `2500` steps): `BG_A` formed a 550-step slow amplitude wave keeping `u ~ 0.08..0.13` below `r_exc` discharge (`0.14`) and above burst-end (`0.012`). **Fix (`C3`):** Use warm asynchronous `BG_A` + lower `r_exc` discharge (`0.08`) + `e_slow`-gated STP.

---

## Next Decision & Rationale
- Evaluate `AB2` vs `A3` head-to-head to select our flagship adaptive substrate for `65k` discovery, Metal GPU acceleration (`256k` / long-lifetime `50k`-step tests), and skeptical adversarial audit.
- Evaluate `C3` for our Pareto fluid-organization track (zero hardcoded partitions!).
- Use `substrate-theorist`'s Track D design to decide if a compact closed-loop sensorimotor grounding experiment is warranted in Phase 4!

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `9a0c515` (pushing Phase 2 code + Phase 3 launch snapshot now).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
