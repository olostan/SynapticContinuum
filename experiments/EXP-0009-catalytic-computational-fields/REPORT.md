# EXP-0009 (C³-F) WP-01 & WP-02 — Final Scientific & Experimental Report

**Status:** `COMPLETED — READY FOR SCIENTIFIC REVIEW` (Full 26-root WP-02 campaign `21,682.12 s / 6.02 h` + independent non-concurrent K2-distill pilot `663.4 s / 11.1 min` completed cleanly; independent `/swarm` scientific review complete; **PR #28 NOT merged**).  
**Branch:** `experiment/exp-0009-c3f-wp01`  
**Launch Commit:** `52fb73a239546c75886de305d14de5317909e568` (clean tree, `-fobjc-arc` verified)  
**Date:** 2026-12-03 – 2026-12-04  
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

## 6. WP-02 Activity-Dependent Computational Fields Extension (`wp02_v2`, Revised per [PR #28 comment 7397635090](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7397635090))

Per the refined research brief ([WP02_ACTIVITY_FIELD.md](WP02_ACTIVITY_FIELD.md), [WP02_EXECUTION_PROMPT.md](WP02_EXECUTION_PROMPT.md)), narrow WP-01 PI checklist ([PR #28 comment 7395624754](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7395624754)), and Principal Researcher WP-02 review ([PR #28 comment 7397635090](https://github.com/olostan/SynapticContinuum/pull/28#issuecomment-7397635090)):
- **Narrow WP-01 PI Checklist Closed:** Orientation-matched identical-partner parent-absent control in `f1_check_causal_selfrep`, binary+MSL combined SHA-256 + `7.0 h` simulation cap (leaving `1.0 h` analysis reserve inside `8.0 h` hard cap) + clean-git enforcement on official runs, and hardened `k2_pilot.py` readiness gate.
- **WP-02 v2 Focused Revision (All 4 PI Review Sections Addressed & Independently Verified via `/swarm` `wp02-v2-reviewer`):**
  1. **Actual External Sensory Prediction & Delayed Eligibility:** Receptor `a[8..11]` committed before `touch_world_step` and scored vs raw `rec[0..3]` alongside zero-forecast, persistence, and event-conditioned MSE baselines; receptor-local `ext_err_receptor` never broadcast to interior; interior error honestly named `local_consistency_err_micro_sum`; slow traces `h[4..7]` (sensory) & `h[8..11]` (motor) set to `decay = 0.99` (`0.617` preserved across 48 epochs = 3 world ticks); `R2` plasticity made channel-aligned (`err_vec[k & 3]`, zero scalar cancellation).
  2. **Structural Adaptation Timescale & Honest Controls:** Manifest-configured `--r3-mut-prob` (`1/262144` primary slow consolidation `D_R3_STRUCT_SLOW` vs `1/4096` fast comparator `D_R3_STRUCT_FAST`), explicit proposal/effective/no-op and near-receptor/interior counters, approximate band-calibrated `R3_YOKED` (`0.70`/`0.55`), random-field no-input/pulse test in `W0`, and separated `sever_a_to_m` / `sever_m_to_a` ablations.
  3. **Contact-to-Action Window, Windowed Telemetry, & Frozen Eval Probes:** `TW_PHASE_CONTACT_SENSE` (2 ticks) -> `TW_PHASE_CONTACT_SCORE` enabling both `A1` physical contact reflex and `A2` cue relay; arbitrary per-world `harmful_polarity ∈ {+1, -1}`; incidence-matched `TW_YOKED_OUTCOME` (`45/45/10`); windowed longitudinal deltas (using exact `kWorldSafeGain`/`kWorldDamageCost`/`kWorldOppCost` weights), per-component `m_mean[0..3]`, whole-root persisted `(ops_init, theta_init)` drift, cloned frozen-plasticity held-out eval probe (`wp02_run_frozen_eval_probe`), and deterministic positive stability fixture in `W3`.
  4. **Balanced 360m Manifest, Hardened v3 Checkpoints, & NaN Guards:** Updated [configs/wp02_campaign_manifest.yaml](configs/wp02_campaign_manifest.yaml) (`54m` broad/controls including matched `128x128` `B_R0_WORLD` + `252m` protected deep including `D_R3_STRUCT_SLOW`/`D_R3_STRUCT_FAST` + `54m` equal-epoch perturbations including separated `A->M`/`M->A`); hardened v3 WP-02 checkpoint load (exact `body_len` check before allocation + full shape/seed/law/world_mode/world_seed/ablation/`r3_mut`/SHA validation + `W4` negative tests); `isfinite()` guards before `rint()` in CPU & Metal + explicit `NaN` injection test in `W0`; WP-02 `shared_abi` key validation in `config_loader.hpp`.
- **Bounded Validation Results (`wp02_v2`):**
  - **WP-01 Track A (`A1–A7`):** `100% PASS` (zero regression).
  - **WP-02 Track A (`W0–W4`, [track_a_wp02_report.json](track_a_wp02_report.json)):** `100% PASS` (dormant `theta` preserved; 48-ep eligibility `0.617`; channel-aligned `R2`; full CPU=Metal parity across `act`/`theta`/`h`/`m`/`pred`/`ops`/`r`/`counts`, `max_diff=3.496e-05`, `dR=0`; `NaN` guard verified; `W1` `A1` contact reflex `hit=1.000/fa=1.000` & `A2` cue relay `hit=1.000/fa=0.000` vs disconnected `0.0`; `W2` `+/-1` polarity baselines `neg_lin=15.0 > neg_direct=-79.0` & zero-mutation frozen probe; `W3` positive stability fixture `reset_recovery hit=1.000/fa=0.000`, `corridor_lesion mot 0.917 -> 0.690`, `zero_hit=0.000`; `W4` v3 fresh OS-process restart & sham bit-exact + negative rejection of wrong law/shape/seed/world_mode/corrupted payload).
  - **WP-02 v2 Preflight Profile ([preflight_wp02_profile.json](preflight_wp02_profile.json), `128x128`, `dR=0`):**
    - `R2_plast_128x128`: Metal **`9,147.48 ep/s`** (`571.72 world_ticks/s`) vs CPU `710.13 ep/s` (**12.88× speedup**).
    - `R3_struct_128x128`: Metal **`8,798.96 ep/s`** (`549.94 world_ticks/s`) vs CPU `448.96 ep/s` (**19.60× speedup**).
  - **26-Task End-to-End WP-02 Supervisor Smoke (`--e2e-smoke`, `58.15s`):** 26/26 tasks clean (`administrative_deadline`), exact `360.0m` manifest dry-run, multi-segment continuation with non-resetting whole-root drift, frozen eval probes & windowed deltas logged, and exact equal-epoch parity (`192 == 192`) across all 6 perturbation pairs (`I1_RESET_VS_SHAM`, `I2_TARGETED_LESION`, `I3_MOD_ABLATION`).
  - **Independent `/swarm` Verification (`wp02-v2-reviewer`, Gemini 4 Hydrogen (Medium)):** Caught 1 MAJOR (`win_net_score_per_trial` payoff weights & missing `d_fa`) and 1 MINOR (`r3_base_mut_u32` validation on resume); both fixed and re-verified with 100% Track A pass.

---

## 7. Official WP-02 26-Root Campaign Results (`wp01_20261204_022158`, `6.02 h`, `26/26` Clean)

Compact machine-readable artifacts committed in [results/wp02_run_manifest.json](results/wp02_run_manifest.json) and [results/wp02_per_root_summaries.jsonl](results/wp02_per_root_summaries.jsonl); full v3 SHA-256 checkpoints and longitudinal timeseries preserved at `/Users/olostan/c3f_artifacts/exp0009_wp02_official/wp01_20261204_022158/` (prior aborted MRC prefix `wp01_20261204_015644` also preserved untouched per [AMENDMENTS.md](AMENDMENTS.md) §4).

### 7.1 Operational Integrity (100% Pass)
- **Completion:** `26 / 26` roots completed cleanly to `administrative_deadline` in `21,682.12 s` (`360.0 min` simulation + offline analysis), `0` errors, `0` timeouts, `0` missing snapshots.
- **Total Exposure:** **`158,202,112` WP-02 epochs** (`9.89M` world ticks across 24 WP-02 roots at `128x128`) + **`2,149,328` original F3 epochs** (`256x256`) + **`116,416` upstream BFF F1 epochs** (`256x256`).
- **Conservation, Safety & Memory:** Exact **`conservation_dr = 0`** and **`safety_flags = 0`** across every segment of every root; constant **`metal_allocated_bytes = 720,896 B` (`0.69 MiB`)** on every WP-02 root; `observer_overhead_frac = 0.22–0.44%` (well below `<= 10%`); system memory stayed `91–92%` free throughout.

### 7.2 Preserved WP-01 Reference Roots
1. **`D_F1_CUBFF_REF_s101` (`45 m`, `116,416` ep, CPU) — [REPRODUCED] BFF Self-Replication Phase Transition:**
   - Between `ep = 5,008` (`unique_tapes = 65,535`, `zero_byte_frac = 0.0119`) and `ep = 10,000` (`unique_tapes = 5,919`, **91% diversity collapse**, `zero_byte_frac = 0.0000`), self-replicators took over.
   - At the first causal probe (`ep = 25,008`), **`62/64` (`96.9%`)** passed strict causal `exact_full_copy` (`64/64` `upstream_checkselfrep_ge5` and `causal_left_only`). Replicator saturation persisted through `ep = 116,416` (`unique_tapes = 7,944`, **`56/64 = 87.5%`** `exact_full_copy`, `63/64` `upstream_checkselfrep_ge5`, `3.63B` fuel exhaustions).
2. **`D_R0_F3_ORIG_s101` (`27 m`, `2,149,328` ep, Metal `256x256`) — [NEGATIVE] No Replicator Convergence:**
   - `unique_programs = 65,530 / 65,536` (`99.99%` unique at end), `mean_act_l2 = 12.15`, `995.74B` clip events, `5.68B` write commits (`1.11B` effective edits split 50/50: `25.62M` destructive vs `25.72M` constructive), `paired_fixed_law_l2_delta = 0.000171` — symmetric high-rate perturbation without an amplification fixed point.

### 7.3 WP-02 Activity-Dependent Field Arms (Full Horizon & Matched `<= 8.0M` Epochs)

| Arm (`seed`, `pol`) | Epochs | Mean `hit` | Mean `FA` | Mean `hit-FA` | Mean Score/Trial | `extMSE` (`zero` / `persist`) | `actL2` | `opD` / `thD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_R1_FROZEN` (`101, +1`) | `11,058,688` | `0.898` | `0.895` | `+0.0035` | `-0.624` | `0.2811` (`0.116`/`0.049`) | `10.13` | `0.000` / `0.000` |
| `B_R1_FROZEN` (`103, -1`) | `3,680,000` | `0.000` | `0.000` | `+0.0002` | `-1.348` | `0.1900` (`0.162`/`0.095`) | `9.74` | `0.000` / `0.000` |
| `B_R3_YOKED` (`101, +1`) | `9,774,592` | `0.466` | `0.466` | `-0.0004` | `-0.978` | `0.2560` (`0.138`/`0.071`) | `9.87` | `1.000` / `1.765` |
| `B_R0_WORLD` (`101, +1`) | `1,710,336` | `0.286` | `0.303` | `-0.0166` | `-1.174` | `0.3246` (`0.148`/`0.080`) | `12.14` | `1.000` / `1.033` |
| `B_A2_YOKED_WORLD` (`101, +1`) | `3,252,224` | `0.185` | `0.182` | `+0.0038` | `-1.247` | `0.2839` (`0.162`/`0.095`) | `9.70` | `1.000` / `1.757` |
| `D_R2_PLAST` (`101, +1`) | `25,069,568` | `0.995` | `0.994` | `+0.0003` | `-0.553` | `0.1905` (`0.111`/`0.044`) | `10.16` | `0.000` / `1.683` |
| `D_R2_PLAST` (`103, -1`) | `10,025,728` | `0.000` | `0.000` | `-0.0002` | `-1.349` | `0.3556` (`0.162`/`0.095`) | `9.83` | `0.000` / `1.707` |
| `D_R2_PLAST` (`107, -1`) | `10,023,168` | `0.002` | `0.002` | `+0.0001` | `-1.350` | `0.1788` (`0.161`/`0.094`) | `10.32` | `0.000` / `1.699` |
| `D_R3_STRUCT_SLOW` (`101, +1`) | `24,552,448` | `0.229` | `0.229` | `+0.0006` | `-1.169` | `0.2639` (`0.150`/`0.083`) | `9.55` | `1.000` / `1.758` |
| `D_R3_STRUCT_SLOW` (`103, -1`) | `9,672,192` | `0.292` | `0.284` | `+0.0071` | `-1.114` | `0.2463` (`0.147`/`0.080`) | `9.20` | `1.000` / `1.772` |
| `D_R3_STRUCT_SLOW` (`107, -1`) | `9,817,088` | `0.318` | `0.319` | `-0.0012` | `-1.093` | `0.2426` (`0.145`/`0.078`) | `9.81` | `1.000` / `1.781` |
| `D_R3_STRUCT_FAST` (`101, +1`) | `9,799,936` | `0.268` | `0.275` | `-0.0069` | `-1.157` | `0.2478` (`0.148`/`0.081`) | `9.44` | `1.000` / `1.676` |

- **Observed Negative Result (Cue Selectivity & Sensory Prediction):** Across all 12 non-intervention WP-02 arms (`+1` and `-1` polarities, up to `25.07M` epochs), **`|mean(hit - FA)| <= 0.017`** and **`extMSE > zeroMSE > persistMSE`** everywhere. `D_R2_PLAST_s101`'s `99.5%` withdrawal vs `s103`'s `0.0%` withdrawal is **initial frozen topology** (`B_R1_FROZEN_s101 = 89.8%`, `B_R1_FROZEN_s103 = 0.0%`), not learned behavior.
- **Mechanistic Root Cause (Observed):** Across all non-`R0` arms, `quiet_cell_frac = 0.000` (`actL2 ≈ 9.2–10.3`) and `m_mean` saturates immediately near `[-0.23..-0.38, +0.96..+0.98, +0.70..+0.80, +0.93..+0.96]`, eliminating neuromodulatory dynamic range, pushing `R3_SLOW` into spatially uniform drift (`~100.6k/col` near receptor vs `~101.1k/col` interior by `8M` ep; ~`2.4–3.1×` above `B_R3_YOKED`), and locking `R2` `theta_l1_drift` at `~1.70`.

### 7.4 Equal-Epoch Stability & Causal Modulation Interventions (`I1–I3`, Exact Equal `delta_epochs`)
- **`I1_RESET_VS_SHAM` (`reset_act`, `R2` `d=2,502,656`, `R3` `d=2,462,720`):** Zeroing `(a, h)` snaps back to pre-reset `actL2` (`10.16` in `R2`, `9.53` in `R3`) within the first window, confirming the macro attractor resides in `(ops, theta, m)`, not transient `a`.
- **`I2_TARGETED_LESION` (`lesion_corridor`, `R2` `d=2,508,544`, `R3` `d=2,454,272`):** Mild withdrawal drop in `R2` (`0.994 -> 0.921`) and transient dip in `R3` (`0.035/0.000` at first window -> `0.382/0.371`), with no selective function to lose (`gap ≈ 0`).
- **`I3_MOD_ABLATION` (Separated `A -> M` vs `M -> A`):**
  - **`sever_a_to_m` on `R2` (`d=2,501,376`):** **Null** (`hit/fa = 0.972/0.987` vs sham `0.994/0.996`, `actL2 = 10.17 vs 10.16`), directly confirming `a -> m` carries negligible live signal once `m` is saturated.
  - **`sever_m_to_a` on `R3` (`d=2,453,504`):** **Strong, persistent causal effect** — `actL2` jumps **`9.53 -> 10.57`**, post-fork structural effective edits drop **2.65×** (`3,969,075 -> 1,500,104`), and withdrawal drops `0.243 -> 0.104` (`0.000` on offline frozen probe), proving `m -> a` causally regulates activity, edit rate, and motor gain even without cue selectivity.

---

## 8. Official Independent K2-Distill Pilot Results (`k2_20261204_082405`, Non-Concurrent Slot, `11.1 min`)

Committed in [results/k2_pilot_summary.json](results/k2_pilot_summary.json); full raw teacher outputs, frozen PCA `.npz`, and 304-byte FP16 operators preserved at `/Users/olostan/c3f_artifacts/exp0009_k2_official/k2_20261204_082405/`. Both cached local models achieved **`100%` (`256/256`) strict integer JSON parse success** with zero downloads:

| Model (Wall) | Teacher `D_prompt` / `Test` (Push) | `K2_distill` | `C_scratch_S1` | `C_scratch_matched_N` | `Unbounded_diag` | `C_perm_align` | `C_rand_spec` | `C_phys` / `Oracle` | Readiness Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B` (`55.2 s`) | `34.4%` / `45.0%` (`50.0%`) | `41.7%` | `46.7%` (`-5.0%`) | `50.0%` (`-8.3%`) | `49.2%` | `38.3%` | `25.0%` | `70%` / `100%` | **Negative Transfer** |
| `Qwen3.5-27B-4bit` (`608.3 s`) | `66.0%` / `65.0%` (`83.3%`) | `42.5%` | `37.5%` (`+5.0%`, CI `[-10,+18]`) | `50.8%` (`-8.3%`) | `50.8%` | `44.2%` | `47.5%` | `70%` / `100%` | **Negative Transfer** |

- **Key Mechanistic Finding:** Scaling the teacher **45×** (`0.6B -> 27B`, pushing teacher accuracy from `45% -> 65%` and push accuracy to `83.3%`) produced **zero improvement** in behavioral K2 distillation (`41.7% -> 42.5%`, still beaten by `C_scratch_matched_N = 50.8%`, `C_rand_spec = 47.5%`, and `C_perm_align = 44.2%`).
- **Diagnostic Proof (`Unbounded_diag == Bounded`):** `C_scratch_matched_N_unbounded_diag` (`50.83%`, `mse = 0.1111`) equals `C_scratch_matched_N` (`50.83%`, `mse = 0.1111`), proving the **`0.5` spectral norm bound is NOT the bottleneck**; the bottleneck is **single-step rank-4 affine expressibility** for conditional multi-factor physics (`contact && movable && !barrier`). Counterfactual correction retained `100%` pass fraction on both models (`+48.3%` over frozen K2 on `0.6B`; `+5.0%` on `27B`).

---

## 9. Independent `/swarm` Scientific Critique & Recommended Next Experiments

An independent `/swarm` scientific analyst (`wp02-sci-analyst`, Gemini 4 Hydrogen Medium) audited all 26 WP-02 roots and both K2 models from raw disk artifacts and confirmed all findings above. Grounded directly in these observed negative and causal results, four concrete falsifiable next directions are recommended:
1. **Unpin WP-02 Neuromodulators (`m`) + Homeostatic Sparsity:** Add `m` centering/decay and homeostatic activation threshold so `|m| < 0.5` and `quiet_cell_frac > 0.2`; falsified if `|hit - FA|` remains `< 0.05` and `sever_a_to_m` remains null.
2. **Outcome-Gated 3-Factor Credit Assignment in `R2`/`R3`:** Couple `theta` updates and `R3` structural proposals to signed, outcome-gated `m` transients rather than saturated continuous drift; falsified if `win_ext_pred_mse` fails to beat `win_zero_pred_mse` within `3.2M` epochs.
3. **F3 Anti-Clipping & Asymmetric Write-Gate (for `R0`):** Reduce F3 step/gain so `clip_count / attempt < 0.05` and break 50/50 destructive/constructive write symmetry; falsified if `unique_programs` remains `> 0.99 * N` after `2M` epochs.
4. **WP-04b Nonlinear Mechanistic Extraction (vs `C_rand_spec` & `C_scratch_matched_N`):** Replace single-step affine K2 distillation with a minimal 2-layer/bilinear/gated operator extracted mechanistically from `Qwen3.5-27B-4bit` latents; falsified if it fails to beat `C_scratch_matched_N` (`50.8%`) and `C_rand_spec` (`47.5%`).

**Status:** `READY FOR SCIENTIFIC REVIEW` (PR #28 preserved unmerged).
