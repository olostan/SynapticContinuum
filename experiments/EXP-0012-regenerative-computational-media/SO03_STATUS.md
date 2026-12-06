# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T01:16:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~1h 13m` / `~8h 47m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** `olostan/SynapticContinuum#49` (`https://github.com/olostan/SynapticContinuum/pull/49`)

---

## Current Activity & Run State
- **Phase:** Phase 7 — Constructing Unified Reusable SO-03 Experimental Apparatus (`src/so03_apparatus.hpp`), Fail-Closed Unit Tests (`src/so03_tests.cpp`), Fluid Ecology Runner (`src/so03_fluid_runner.cpp`), and Metal 4 GPU Benchmark (`src/so03_metal_verify.mm`) prior to Pre-Freeze Skeptical Audit and Fresh Sealed Holdouts (`99501..99504` at `65k`, `99601..99602` at `256k`, and `50k`-step uninterrupted lifetime).
- **Active Workers (3 parallel Hydrogen Medium):**
  - `exp-family-a`: Build `src/so03_apparatus.hpp` (clean unified Pareto candidates `M5_REF`, `SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, `SO03_P3_TwoPoolVIP` + causal ablation flags + Track D closed-loop engine) & `src/so03_tests.cpp` (8 fail-closed invariant unit tests).
  - `exp-family-c`: Build `src/so03_fluid_runner.cpp` (reproducible discovery + fresh sealed 4-root holdout runner for `SO03_C_Fluid`: `C2_v4_bore_inh` + `Track C-Hybrid` Oja `Pool_B`).
  - `perf-architect`: Build `src/so03_metal_verify.mm` (Metal 4 GPU fused kernel parity & throughput for `SO03_P2_BGAdapt` at `65k` and `262k` + `50k`-step lifetime throughput benchmark).
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swap pressure.

---

## Phase 6 Completed Findings (`N=16,384` & `N=65,536` Discovery)
1. **`N=65,536` Discovery Scaling (`src/so03_screen_65k.cpp`, `seed=4001`):**
   - **`A4_v2_hiTh_65k` (`SO03_P2_BGAdapt`):** Preserves BOTH **`UA_int = +0.305`** (vs `cut=-0.127, pas=-0.001, shuf=-0.003`) AND **`UB_int = +0.299`** (vs `M5_ref_65k UB_int = -0.127`), `xz/w = 6.49×`, `G1_6k = 44 (lat=0)`, `G2 = 0.513`!
   - **`A5_v4_bal_65k` (`SO03_P3`):** Fixes `M5_ref`'s `65k` G3 3-node collapse (`Hn D=0.000`, `Hs D=+0.176`, `P1_fwd=+0.833`, `H=1.99`), `CR Sil2=-0.750`, `G1=41`, `G2=0.513`.
2. **`SO03_A6_VIPDisinh` (`src/so03_a6_vip.hpp`, `N=16k`):**
   - `A6_v3_ltd` eliminates `H_shuf` lock-in (`Hs|D|=0.037, H=1.997`), achieves `T5_S2=-0.986`, and keeps `S_InUB=+0.193`; `A6_v4_A5VIP` hits `T1_minA=+0.005 (87.5%, 4/4=2.50)`.
   - Identified exact physical cause of `A6`'s G4 drop (`+0.554 -> +0.078`): `v_vip` turns on during G4 training cues (`X->Y`) and suppresses `X` during `Y`.
3. **`Track C-Hybrid` (`src/so03_hybrid_oja_b.hpp`, `N=16k`, ZERO `B0..B3` IDs / ZERO `b_base_ang`):**
   - Unpartitioned Oja `Pool_B` driven by `A4_v2_hiTh` Org A achieves **`AccB = 1.000`**, **`2.54×–3.7×` Oja amplification**, **`3,409×` non-relay `tf(S/F)`**, and positive `U_B = +0.0692` vs `CutInter = -0.0749` on seed `4002`!

---

## Frozen Pareto Candidate Portfolio (Preparing for Pre-Freeze Audit -> Sealed Holdout)
1. **`SO03_P1_ModSTP`** (`A3_v2_strong`, ZERO `sens_gate`): Arbitrary-phase responsiveness & specificity peak (`T1_minA=+0.511, 100%, 4/4=4.0`, all 3 local components proven necessary by ablation).
2. **`SO03_P2_BGAdapt`** (`A4_v2_hiTh`, ZERO `sens_gate`): Offline consolidation, downstream Org B `U_B`, & Track D zero-oracle closed-loop foraging peak (`16k: UA=+0.554, UB=+0.378, Track D harvest=0.594 vs SHAM=0.172`; `65k: UA=+0.305, UB=+0.299 vs M5 -0.127`).
3. **`SO03_P3_TwoPoolVIP`** (`A5_v4_bal` / `A6_v3_ltd` family, ZERO `sens_gate`): Unified generalist bridging responsiveness (`T1_minA=+0.071`, `T5_minA=+0.014`), `65k` G3 specificity (`Hn=0.000, Hs=+0.176, P1=+0.833`), and `G4 U_A/U_B`.
4. **`SO03_C_Fluid`** (`C2_v4_bore_inh` + `Track C-Hybrid` Oja `Pool_B`, ZERO `A0..A3`/`B0..B3` IDs, ZERO `kCos4`/`b_base_ang`, ZERO `sens_gate`): Non-hardwired fluid ecology reference.
5. **Immutable Incumbent Reference:** `M5_REF` (`1ceda428`) preserved untouched.

---

## Next Decision & Rationale
- Complete `so03_apparatus.hpp` + `so03_tests.cpp` + `so03_runner.cpp` + `so03_fluid_runner.cpp` + `so03_metal_verify.mm`, run `discovery` + `tests`, conduct adversarial pre-freeze audit with `@diag-auditor`, freeze commit SHA, and execute full fresh sealed holdouts (`65k × 4`, `256k × 2`, `50k × 2`, `ablation65k × 4`, `fluid × 4`).

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `9c556f0` (pushing Phase 6 code + Phase 7 launch snapshot now).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, `SO03_NAV_GRAPH.md`.
