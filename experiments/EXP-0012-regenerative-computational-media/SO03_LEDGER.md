# EXP-0012 SO-03 — Scientific Investigation Ledger

Immutable chronological record of hypotheses, experiments, decisions, negative results, and validations for SO-03 (`olostan/SynapticContinuum#48`).

- **Accepted Base Main SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Hard Heavy-Execution Deadline:** `2026-12-06T10:03:10-08:00` (+15m non-compute closeout cap `10:18:10-08:00`)

---

## Entry 001 — `2026-12-06T00:05-08:00` — Campaign Initialization & Baseline Audit
- Verified `main` matches PI release SHA `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`.
- Verified runtime hardware: Apple M5 Pro (`18` cores = `6` super + `12` performance; `20`-core Metal 4 GPU; `64 GiB` unified RAM; `448 GiB` free disk; Apple Clang `21.0.0`).
- Identified immediate runtime bottleneck in `src/common.hpp:180-198`: `parallel_for` creates and joins `T-1` OS threads per simulation step.
- Preserved all SO-01 and SO-02 Phase 1 (`M1`) / Phase 2 (`M5`, `M4`) sources and run artifacts strictly immutable.
- Initiated Phase 0 parallel 4-worker Hydrogen medium swarm (`lit-scout`, `perf-architect`, `diag-auditor`, `substrate-theorist`).

---

## Entry 002 — `2026-12-06T00:11-08:00` — Phase 0 Complete (Engine Speedup + M5 Forensic Diagnosis + Lit/Theory) -> Launching Phase 1 Screens
- **`perf-architect` delivered `src/so03_pool.hpp`, `src/so03_perf_bench.cpp`, `src/so03_metal_probe.mm`:**
  - `so03_pool.hpp`: `2.42x` at `16k` (`13,887 steps/s`), `1.37x` at `65k` (`3,894 steps/s`), bit-exact `0.00e+00` parity.
  - Metal 4 runtime probe (`MTLMathModeSafe`): `8,909 steps/s` at `65k` (`3.13x`), `2,271 steps/s` at `262k` (`2.38x`), 1-step parity `5.96e-08`.
- **`diag-auditor` pinpointed exact root causes** of M5's 4 bottlenecks: (1) `Aged_INTACT` 6–10 step gap + `e_fast=0.80` -> `plastic_in=0.33` ignites before `t=16` cue peak; (2) `m5_eta_fast=0.095` + L1 `0.85` -> 1-event overwrite (`dw~0.70`), recency lock-in on `H_shuf`, 3-node collapse on `SetP2`; (3) G2 replay bug (`t=100..260` after `A0` ended at `t=65`) and G4 `U_B` lag + `BG_B` rotation off hardcoded `(Z+3)%4`; (4) `r2b2r_del` clipped by `tanh` saturation at `amp=0.85`.
- **`lit-scout` & `substrate-theorist` synthesized 3 competing mechanism families** (`Family A`: STP + 3D boredom/novelty modulation; `Family B`: dual-timescale `z_slow` + locally normalized Tag-Capture; `Family C`: fluid unpartitioned `Pool_A -> E_A(R^D) -> Pool_B` with local Oja receptivity).
- **Decision:** Launch 3 parallel Hydrogen medium implementation/screening workers (`exp-family-a`, `exp-family-b`, `exp-family-c`) on isolated files at `N=16k` (`~5-20s` per screen) to discriminate mechanisms rapidly before investing in `65k`/`256k` runs.
