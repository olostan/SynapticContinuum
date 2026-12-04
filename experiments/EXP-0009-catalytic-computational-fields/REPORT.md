# EXP-0009 (C³-F) WP-01 — Pre-Execution Code Review & Preflight Report

**Status:** `READY FOR PRE-EXECUTION CODE REVIEW` (Track A 100% PASS + Staged Preflight Complete; **Track B and K2-distill NOT YET LAUNCHED** per owner authorization amendment; full simulation budgets preserved).  
**Branch:** `experiment/exp-0009-c3f-wp01`  
**Date:** 2026-12-03  
**Host:** Apple M5 Pro (`applegpu_g17s`, 20 GPU cores, 18 CPU cores, 64 GiB unified memory, macOS 27.2.1 / Build 26B131, Apple clang 21.0.0, AC Power).

---

## 1. Implementation & Binding PI Review #3 Closure

All five binding implementation clarifications from [PR #26 comment 7394153549](https://github.com/olostan/SynapticContinuum/pull/26#issuecomment-7394153549) are resolved in source, tests, and [AMENDMENTS.md](AMENDMENTS.md):
- **F1 Tape Chemistry:** Exact upstream `paradigms-of-intelligence/cubff@f212e849027c98fcf4b242eccfb5fed435223e23` (`SplitMix64`, `seed_fn`, `InitPrograms(seed_fn(0))`, Fisher-Yates `do_shuffle`, `MutateAndRunPrograms`, `Evaluate`, `CheckSelfRep`), plus 2D Moore spatial derivative with Philox-permuted disjoint phases, randomized pair orientation, and disjoint migration.
- **F3 Operator Chemistry:** Pair-reduced bounded diffusion (`W_pair[c] = W_i[c] + W_j[c]`, capped at `0.5`, single antisymmetric flux from pre-pair activations), sequential slot evaluation with intermediate `isfinite` before every clamp, immediate `[-4, +4]` clamp on `PROJ_LR` (`alpha=1`) and `MIX`, gate-first write debit (`WRITE_BLOCK4`/`WRITE_SLOT`), deterministic mutation ordering, exact integer `r_rem / 200` dissipation (`int64_t` residual `dR == 0`), fixed-law masking, and QR-orthonormalized FP16 operator bank (`304 B/op`, verified post-quantized spectral norm `<= 0.49952 <= 0.5`).
- **Metal Compute & Overflow-Proof 64-Bit Telemetry:** Pure Objective-C++ runtime MSL (`MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`, `#pragma FP_CONTRACT OFF`), explicit safe shift/mask byte pack/unpack, **per-threadgroup `uint64_t` parallel reductions** (zero 32-bit atomic overflow even at `34.36B` worst-case bracket scans/epoch), double-buffered in-flight telemetry & pair buffers with `dispatch_semaphore_t`, and transactional atomic `CURRENT_MANIFEST` checkpointing.
- **Supervisor & K2-Distill Pilot:** `src/supervisor.py` enforces the exact `54m + 252m + 54m = 360m` simulation quota + `60m` offline analysis reserve (`7.0 h` nominal / `8.0 h` hard cap), lawful checkpoint continuation, exact `22.5m`/`4.5m` intervention snapshots, and FIFO reserve-seed reallocation. `src/k2_pilot.py` implements 16 train-only / 8 disjoint test materials for full-rank 8D frozen PCA, observable barrier parity, deterministic target construction, matched-N accepted-row control, unbounded-spectral-norm diagnostic, simultaneous pre-update delta rule, and verified local HF snapshot caches (`Qwen3-0.6B` & `Qwen3.5-27B-4bit`, zero downloads).

---

## 2. Independent `/swarm` Code Review Summary

Two independent adversarial reviewers (`math-metal-reviewer` and `campaign-k2-reviewer`, running on Gemini 4 Hydrogen (Medium)) audited all implementation files prior to Track A sign-off. All BLOCKER and MAJOR findings were fixed and re-verified:
1. **BLOCKER fixed (`k2_pilot.py`):** `cf_phase_b` and `cf_eval_b` previously inherited default 50/50 `is_mov` assignment from `make_scenarios`; fixed via explicit `forced_movable` parameter and asserted in `--unit-test`.
2. **BLOCKER fixed (`kernels.metal`, `test_track_a.cpp`):** Added `#pragma FP_CONTRACT OFF` to MSL, added `tg_size` parameterization (`{64, 128, 256}` bit-exact invariance), and split F3 A4 precision checks into 1-epoch (`max = 2.384e-07`, 2 ULPs) and 20-epoch (`max = 5.281e-05`, `rms = 7.538e-07`, smaller than `max|FP64 - FP32| = 8.508e-05`).
3. **MAJOR fixed (`c3f_main.mm`, `cpu_ref.cpp`):** Replaced 1D strided checkpoint sampling (`cid = s * 256`, which sampled only column `x = 0`) with 2D stratified grid sampling across the full `256 x 256` torus.
4. **MAJOR fixed (`kernels.metal`):** Made threadgroup reductions safe for arbitrary `tg_size <= 256` (fixed power-of-2 stride with `tid + stride < tg_size` guard).
5. **MAJOR fixed (`supervisor.py`, `k2_pilot.py`, `test_track_a.cpp`):** Fixed reserve-seed reallocation on non-zero returncode for base roots, added 0% parse-success empty guard in `pack_xy`, added Metal fuel-exhaustion test in A2, non-multiple-of-256 `30x30` grid in A4, explicit mutation-ordering & `SAFETY_NONFINITE` NaN injection tests in A5, F3 `st.reg` in checkpoint hash + F3 telemetry parity in A7, and separated F1 execution `effective_edits` from exogenous `mutations`.

---

## 3. Track A Verification Results (`100% PASS`)

Verified with zero compiler warnings (`-std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra`); full machine-readable output in [track_a_report.json](track_a_report.json):
- **`A1_BFF_KNOWN_REP` [PASS]:** Independently sourced `cubff@f212e849` golden vectors (`bff_heads` `370`/`626` steps, `bff_noheads` `508`/`228` steps, `CheckSelfRep = 64`, `InitPrograms(seed_fn(0))`, 10-epoch multi-pair `CPU = Metal` bit-exact) + F3 2-gen daughter from `a = 0` (`815,000` micro/gen, `dR = 0`, CPU & Metal).
- **`A2_FUEL_EXHAUST` [PASS]:** Exact `8192` step halt on CPU & Metal, unmatched `[`/`]`, head wrap `0 <-> 127`, self-write.
- **`A3_POISON_RECOVER` [PASS]:** Unseeded `mu = 0` quiescent, `mu = 1/4096` logs mutations, positive seeded recovery expands.
- **`A4_DISJOINT_WRITE_RACE` [PASS]:** F1 `64x64` & `30x30` CPU = Metal bit-exact across `tg_size ∈ {64, 128, 256}`; F3 `64x64` `tg_size ∈ {64, 128, 256}` bit-exact, `r_micro` & `ops` exact, `1ep_max|Metal-CPU| = 2.384e-07`, `20ep_max|Metal-CPU| = 5.281e-05` (`rms = 7.538e-07`), `20ep_max|FP64-FP32| = 8.508e-05` (`rms = 7.819e-07`).
- **`A5_CONSERVATION_LEDGER` [PASS]:** 500 epochs `64x64` `dR == 0`, `safety_flags == 0`; `A5b` one-sided/mixed/both-sided/16x-saturated diffusion exact contraction; gate-first debit, fixed-law masking, mutation ordering, `SAFETY_NONFINITE` NaN recovery; max post-FP16 bank `sigma = 0.49952 <= 0.5`.
- **`A6_F3_SENSOR_ACTUATOR` [PASS]:** Open-boundary `32x32` relay `+2.0 -> +0.25`, `-2.0 -> -0.25` (latency 2 phases), zero-input `0.0`, severed `0.0` on CPU & Metal.
- **`A7_CHECKPOINT_MONITOR_PARITY` [PASS]:** Transactional `CURRENT_MANIFEST` checkpoint + fresh OS-process restart bit-exact (F1 & F3 + telemetry), crash-between-rename safe, telemetry on/off bit-identical with always-on resource conservation.
- **Python Unit Tests [PASS]:** `supervisor.py --dry-run` (`360.0m` exact, 40 tasks, 0 missing snapshots) and `k2_pilot.py --unit-test` (disjoint 16/8 vocab, rank-8 PCA, 304B FP16 ABI, delta-rule, `cf_phase_a/b` labels, verified local HF snapshots).

---

## 4. Staged Preflight Profiling & Locked Backend Selection

Full machine-readable measurements in [preflight_profile.json](preflight_profile.json); locked manifest in [configs/wp01_expanded_manifest.yaml](configs/wp01_expanded_manifest.yaml).

### Stage 2 Warm Sustained Comparison (`N = 65,536`, 15 s sustained per point)

| Workload | Metal GPU (`ep/s`, `M_enc/s`) | 18-Thread C++20 CPU (`ep/s`, `M_enc/s`) | Selected Backend | Speedup |
|---|---:|---:|---|---:|
| `f1_upstream_random` (`D1`) | `97.10 ep/s` (`3.182 M/s`) | **`268.12 ep/s`** (`8.786 M/s`, `2,055 Mops/s`) | **`cpu`** | **2.76×** |
| `f1_spatial_random` (`D2`) | `101.06 ep/s` (`3.311 M/s`) | **`204.38 ep/s`** (`6.697 M/s`, `998 Mops/s`) | **`cpu`** | **2.02×** |
| `f1_spatial_mixed_div` | `95.87 ep/s` (`3.142 M/s`) | **`203.45 ep/s`** (`6.667 M/s`, `1,103 Mops/s`) | **`cpu`** | **2.12×** |
| `f3_active` (`D4`, `dR=0`) | **`1,423.19 ep/s`** (`46.635 M/s`) | `171.94 ep/s` (`5.634 M/s`) | **`metal`** | **8.28×** |

**Key H7 Preflight Finding:** Branch-divergent BFF bytecode interpretation (F1) runs **2.0–2.8× faster on 18-core Apple M5 Pro CPU** than Metal GPU, whereas fixed-width 16-slot continuous operator chemistry (F3) achieves an **8.28× Metal GPU speedup** (`46.6 M_enc/s`, exact `dR = 0`). Locking `F1 -> cpu` and `F3 -> metal` maximizes developmental exposure (`~724k` epochs per 45 m `D1` root, `~552k` epochs per 45 m `D2` root, `~3.84M` epochs for 45 m `D4` root) with bit-exact F1 parity and exact F3 resource conservation.

---

## 5. Consolidated Revision Addressing PI Review #4 ([PR #28 comment 7394958651](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7394958651))

All five blocker groups were addressed in one consolidated revision and independently verified via `/swarm` (`pi-review-verifier`, Gemini 4 Hydrogen (Medium) — 0 BLOCKER, 0 MAJOR; 2 MINOR fixed and re-verified):
1. **Longitudinal & Causal Diagnostics:**
   - `run_segment` now emits ordered per-root longitudinal snapshots (`timeseries_<task_id>.jsonl`) at predetermined normalized epoch cadences (`--agg-interval-epochs`, `--causal-interval-epochs`) recording cheap aggregates (unique hashes, zero/NOP/opcode fractions, spatial patch diversity, resource min/mean/max/std, effective vs funded/destructive/constructive F3 writes) plus periodic sampled causal diagnostics and probe wall overhead.
   - `f1_check_causal_selfrep` enforces a matched parent-absent control (`>= +24B` margin across 3 fresh-partner generations), rejects `zero_eraser` (`>= 75%` zero) and `neutral_nop` (`< 2` opcodes), and separates `exact_full_copy`, `functional_daughter`, and `heuristic_partial_16b` (verified with explicit eraser/NOP negative controls in `A1`).
   - Added `f3_run_paired_encounter_probe` running the **actual CPU F3 pair law** (`mu=0`, exact debits, `dR=0`) against active-stimulus, zero-stimulus, and fixed-law masked partners alongside the isolated local-transform probe.
2. **Hardened Supervisor & Equal-Epoch Interventions:**
   - `src/supervisor.py` enforces monotonic `hard_cap_s` across every child (simulation AND offline analysis) via process-group `SIGTERM`/`SIGKILL` timeouts, checks F3 conservation `dR == 0` at every chunk (`exit 15`, fail-closed checkpointing), distinguishes `launch_or_io_error` / `invalid_numeric` / `timeout_killed` / `blocked_missing_snapshot` / `administrative_deadline` (never recycling reserve seeds on engine/I/O/numeric failures), records all segments + `run_manifest.json`, and enforces **exact equal-epoch horizons** for all 6 sham vs intervention pairs (`I1`, `I2`, `I3`; `I3` explicitly labeled `persistent_between_encounter_act_clamp`).
3. **Provenance & v2 SHA-256 Checkpoints:**
   - `config_loader.hpp` strictly validates all 19 `shared_abi` constants against compiled constants on every mode.
   - Version 2 checkpoints (`src/sha256.hpp`, `src/cpu_ref.cpp`) compute full-file canonical SHA-256 (header + payload + law/MSL identity), use unique monotonic `generation_id`s (preventing same-epoch overwrites), publish via atomic `.tmp.<pid>` + `fsync` + `rename`, and reject corrupted headers, mismatched seeds, or mismatched `law_config_sha256` (verified in `A7`).
4. **Hardened K2-Distill Pilot:**
   - Decoupled `--models`, verified local snapshot file integrity & SHA-256, safe hidden-state extraction across `Qwen3` (`model.model`) and `Qwen3.5` hybrid (`model.language_model.model`), `enable_thinking=False` chat template + strict integer JSON parser (rejecting bool/float/string), minimum accepted coverage gate (`insufficient_teacher_labels`), strict post-freeze `Test` evaluation, **0 duplicate scenario keys** across all 9 splits, fixed retention confound (`B_mov` unaffected movable + `B_fix` fixed alongside `M_cf` bolted movable), and full persistence of splits, raw teacher outputs, frozen PCA `.npz`, 304-byte FP16 `.bin` operators, and per-seed predictions.

### Bounded End-to-End Validation Results (Preserving Full Track B & K2 Budgets)
- **Expanded Track A (`A1–A7`):** `100% PASS` (including 2,000-epoch `64x64` F3 conservation `dR = 0`, paired F3 encounter probe `dR = 0`, causal eraser/NOP negative controls, and SHA-256 header/seed/law corruption + same-epoch generation tests).
- **Real 40-Task End-to-End Supervisor Campaign (`--e2e-smoke`, `N=1024`, `51.74s`):** All 40 tasks completed cleanly with multi-segment continuation (`D1`/`D2`/`D4` `segs = 2`, `1,042–2,508` longitudinal JSONL points), exact equal-epoch parity across all 6 sham/intervention pairs (`I1`: `1824==1824`, `1712==1712`; `I2`: `1808==1808`, `1696==1696`; `I3`: `4352==4352`, `4464==4464`), and `dR = 0` offline paired F3 encounter probes.
- **Supervisor Fault-Injection Test (`--binary /usr/bin/false`):** `launch_or_io_error = 28`, `blocked_missing_snapshot = 12`, `reserves = 0` (zero silent recycling).
- **Tiny K2 MLX Smoke Test (`--smoke-test --models 0.6b,27b`, 4 prompts + 2 entities, zero downloads):**
  - `Qwen/Qwen3-0.6B`: `backbone_path = model.model`, `hidden_dim = 1024`, `4/4` strict integer JSON parsed (`100%` coverage), `0.50` acc, `1.72s`.
  - `mlx-community/Qwen3.5-27B-4bit`: `backbone_path = model.language_model.model`, `hidden_dim = 5120`, `4/4` strict integer JSON parsed (`100%` coverage), `0.75` acc, `10.89s`.

### Remaining Known Limitations (Disclosed)
- `A4` F3 precision check (20 epochs) and `A5` conservation check (2,000 epochs) are short microscopic fixtures; long-horizon statistical equivalence over millions of epochs remains an empirical Track B question.
- `MetalEngine::run_f3_epochs` uploads/downloads state per chunk call (~16 epochs); already achieves `1,423 ep/s` (`8.28×` CPU), so persistent GPU residency optimization is deferred unless profiling shows need.
- `S2` non-LLM K2 comparator is explicitly deferred (not claimed executed), and `F1Prov`/`CellMetaF3` `parent_id` is a last-partner-write tag rather than full genealogy.

---

## 6. WP-02 Activity-Dependent Computational Fields Extension (`wp02_v1`, Commit `871f389`)

Per the refined research brief ([WP02_ACTIVITY_FIELD.md](WP02_ACTIVITY_FIELD.md), [WP02_EXECUTION_PROMPT.md](WP02_EXECUTION_PROMPT.md)) and narrow WP-01 PI checklist ([PR #28 comment 7395624754](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7395624754)):
- **Narrow WP-01 PI Checklist Closed:** Orientation-matched identical-partner parent-absent control in `f1_check_causal_selfrep` (separating exact copying from `partial_multigen_candidate`), binary+MSL combined SHA-256 + `7.0 h` simulation cap (leaving `1.0 h` analysis reserve inside `8.0 h` hard cap) + clean-git enforcement on official runs, and hardened `k2_pilot.py` readiness gate (requiring counterfactual gain over `C_frozen_k2`, beating `C_perm_align`/`C_rand_spec`, and reporting `vs C_scratch_matched_N` separately, verified via synthetic unit test).
- **WP-02 Implementation & Validation ([WP02_DESIGN.md](WP02_DESIGN.md), [configs/wp02_campaign_manifest.yaml](configs/wp02_campaign_manifest.yaml)):**
  - New modules: `src/touch_world.hpp`, `src/wp02_field.{hpp,cpp}`, `wp02_pair_phase_kernel` & `wp02_cell_step_kernel` in `src/kernels.metal`, `MetalEngine::run_wp02_world_ticks`, `tests/test_wp02.{hpp,cpp}`. All WP-01 F1/F3 (`R0`) laws preserved unchanged.
  - **WP-01 Track A (`A1–A7`):** `100% PASS` (zero regression).
  - **WP-02 Track A (`W0–W4`, [track_a_wp02_report.json](track_a_wp02_report.json)):** `100% PASS` (dormant `theta` preserved with 0 erasure; `clampM`/`severAtoM` verified; `R1`/`R2`/`R3`/`R3_YOKED` CPU=Metal exact `r_micro`, `ops`, `dR=0`, `max|Metal-CPU|=2.873e-05`; engineered cue-relay `hit=1.000, fa=0.000` vs disconnected sensor/actuator `0.0`; world baselines `oracle=6.0 > local_linear=-2.0 > always=-10.0 & never=-82.0`; dynamic stability perturbations `reset_act` & `lesion_corridor`; full-state `TouchWorldState + h/m/pred_prev + F3` SHA-256 fresh OS-process restart 100% bit-exact).
  - **WP-02 Preflight Profile ([preflight_wp02_profile.json](preflight_wp02_profile.json), `128x128`, `dR=0`):**
    - `R2_plast_128x128`: Metal **`9,216.50 ep/s`** (`576.03 world_ticks/s`) vs CPU `921.89 ep/s` (**10.00× speedup**).
    - `R3_struct_128x128`: Metal **`8,906.94 ep/s`** (`556.68 world_ticks/s`) vs CPU `517.83 ep/s` (**17.20× speedup**).
  - **29-Task End-to-End WP-02 Supervisor Smoke (`--e2e-smoke`, `45.27s`):** 29/29 tasks clean (`administrative_deadline`), multi-segment continuation (`segs=2`), longitudinal JSONL snapshots (`1,055–2,512` pts), and exact equal-epoch parity across all 6 perturbation pairs (`I1_RESET_VS_SHAM`, `I2_TARGETED_LESION`, `I3_MOD_SEVER` on `R2` & `R3`).

---

## 7. Next Step

Awaiting Principal Researcher pre-execution code review approval and explicit owner release before launching the proposed WP-02 (`7.0–8.0 h`) or independent `K2-distill` (`2.5–3.5 h`) campaign.
