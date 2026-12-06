# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T00:05:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~0h 02m` / `~9h 58m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2)
- **Research Branch:** `experiment/exp-0012-so03-adaptive-computational-ecology`
- **Research PR:** *(creating now)*

---

## Current Activity & Run State
- **Phase:** Phase 0 — Baseline Freeze, Hardware Audit, Diagnostic Decomposition, Literature & Theory Recon, and Reusable Engine Profiling.
- **Active Run ID / Config / Seed:** None (launching 4-worker Hydrogen medium swarm for parallel recon & engine profiling).
- **Host Health & Resources (verified at runtime):**
  - CPU: Apple M5 Pro, `18` physical cores (`6` super + `12` performance)
  - GPU: Apple M5 Pro, `20` GPU cores, Metal 4 (note: `xcrun metal` CLI toolchain not installed; runtime Objective-C++ `MTLDevice newLibraryWithSource:` available and to be verified)
  - Memory: `64 GiB` unified RAM (`~23 GiB` free + `~18 GiB` inactive/reclaimable), `0` swap pressure; provisional aggregate heavy-process budget `<= 40 GiB`
  - Disk: `448 GiB` available on `/System/Volumes/Data`
  - Compiler: Apple Clang `21.0.0` (`arm64-apple-darwin27.2.0`), C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`

---

## Incumbent Pareto Portfolio (Preserved Immutable on `main` `8244ed96`)
| Candidate | Commit / Ref | Validated Strengths | Substantiated Limitations | Status |
|---|---|---|---|---|
| **`SO02_M5_SynapticScaling`** | `1ceda428` / `so02_p2_medium.hpp` | 12k uninterrupted G1 silence (`90–124` ev, `0` latch); strong Org A offline utility (`U_A_sub=+0.540` vs `<=+0.092` controls, `10.6x` `w_xz/w_xw`, 4/4 roots); 4/4 Cross-Regime reverse endpoint (`-1.000`, 3/4 true reversal); G2 non-relay beats `nl1` | All aged intact probes fail (`A=-0.501`); repetitive cycle lock-in (`H_shuf=-0.91..-1.00`, `H_none` drift, `SetP1_0213` weak); G2 replay unexercised; Org B `U_B` & `RESCUE` fail; G4 training ITIs use `CUT_BG_TO_A`; no 256k test | **Incumbent Reference (Immutable)** |
| **`SO02_M1_PlasticRecurrentBG`** | `928f90d3` / `so02_medium.hpp` | Clean `H_shuf ~ +0.08`, strong `SetD`/`SetH_1302` generalization (`65k` 4/4); verified G2 context replay (`0.168`); `256k` tested | G4 offline utility null (`0.000`); Cross-Regime `Sil2=0.000` (no reversal); aged probe required `CUT_BG_TO_A` settle | **Pareto Reference (Immutable)** |
| **`SO02_M4_TwoStageTagCapture`** | `so02_p2_medium.hpp` | Historical negative control: unnormalized `w_fast + w_cons` saturated to `1.465` | Destroyed G3/G4 without local incoming budget | **Rejected Reference (Revisit only with normalization)** |
| **`SO01_G0D1_unified`** | `dee88408` / `so01_medium.hpp` | Warm receptive capacity, clean G0 | Dormant in silence (`G1=0`) | **Baseline Reference (Immutable)** |

---

## Major Observations & Immediate Engineering Finding
1. **Immediate Performance Bottleneck Identified (`common.hpp:180-198`):** `parallel_for` spawns and joins `T-1` OS `std::thread`s on **every single simulation step**. Replacing this with a persistent thread pool (+ optional SoA/Metal GPU backend) is expected to unlock a major speedup (5x–20x) for rapid adaptive mini-experiments, deeper mechanism screening, and larger/longer validations.

---

## Open Hypotheses & Active Research Threads (see `SO03_NAV_GRAPH.md`)
1. **H-A (Persistence vs. Responsiveness & Escape from Limit Cycles):** Can local multidimensional modulation (activity + transition-specific short-term synaptic depression / habituation + local novelty/receptivity state) maintain rich endogenous continuity AND offline transitive consolidation while breaking repetitive limit cycles (`H_shuf`/`H_none` lock-in) and staying interruptible by novel sensory stimuli at arbitrary phase — *without* a hardcoded `sens_gate` or external reset?
2. **H-B (Heterogeneous Temporal Propagation & Normalized Metaplastic Consolidation):** Can multi-timescale propagation (fast/slow pathways or delay accumulators) combined with locally normalized two-stage tagging/capture (revisiting M4 with M5's local homeostatic budget) eliminate the stability–consolidation tradeoff AND achieve 100% full-law G4 training (no `CUT_BG_TO_A` ITIs) + downstream Org B utility (`U_B`)?
3. **H-C (Fluid Computational Organizations & Reciprocal Ecology — Simmball/Careenium Seed):** Can we move beyond fixed, pre-assigned 4-assembly partitions (`A0..A3`, `B0..B3`) to a substrate where overlapping/fluid functional assemblies self-organize, migrate, dissolve, and communicate via sender-expressed / recipient-interpreted multidimensional modulation?

---

## Next Decision & Rationale
- Launch 4 parallel `gemini-4-hydrogen-medium` swarm workers:
  1. `lit-scout`: Targeted literature scan on metastable/winnerless competition, STP/habituation escape from limit cycles, local neuromodulatory fields, and emergent overlapping assemblies.
  2. `perf-architect`: Profile M5 CPU step cost, build persistent thread-pool + benchmark Metal runtime kernel feasibility on M5 Pro GPU.
  3. `diag-auditor`: Exact mechanistic root-cause audit of M5's 4 failures (aged intact probe, `H_shuf`/`SetP1` lock-in, `U_B`/`RESCUE`/G4-ITI, `r2b2r_del`).
  4. `substrate-theorist`: Formulate 3 concrete, mathematically distinct mechanism families (H-A, H-B, H-C) with falsifiers and minimal discriminating mini-experiments.

---

## Last Safe Checkpoint & Resume Procedure
- **Last Safe Commit:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (`main`, clean).
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, inspect `SO03_STATUS.md`, `SO03_LEDGER.md`, and `SO03_NAV_GRAPH.md`.
