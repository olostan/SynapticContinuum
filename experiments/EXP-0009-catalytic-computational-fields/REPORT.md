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

**Classification:** Completed experimental record — **[REPRODUCED]** upstream BFF self-replication reference (`D_F1_CUBFF_REF_s101`), **[NEGATIVE]** for F3 replicator convergence (`D_R0_F3_ORIG_s101`), and **[NEGATIVE]** for cue-selective withdrawal and external sensory prediction under the tested WP-02 laws (`R1`, `R2`, `R3_SLOW`, `R3_FAST`, `R3_YOKED`, `R0_WORLD`).

Compact machine-readable artifacts are committed in [results/wp02_run_manifest.json](results/wp02_run_manifest.json) and [results/wp02_per_root_summaries.jsonl](results/wp02_per_root_summaries.jsonl). Full v3 SHA-256 checkpoints and longitudinal timeseries remain preserved externally (with aborted pre-ARC prefix preserved separately):
- Official WP-02 run dir: `/Users/olostan/c3f_artifacts/exp0009_wp02_official/wp01_20261204_022158/`
  - `run_manifest.json` SHA-256: `c4ac101243c3be114bfc0cca87fedaf43336ec453b70c87650c142e8cc6226a9`
  - `per_root_summaries.jsonl` SHA-256: `167f9b8155c418a857083a250ff843c7b018eadd532892a37b4de645e8192e70`
- Preserved aborted MRC prefix (pre-ARC leak, 0 checkpoints committed, untouched): `/Users/olostan/c3f_artifacts/exp0009_wp02_official/wp01_20261204_015644/` (`run_manifest.json` SHA-256: `a61b43e4cb906131cce97ff9eab34bb70710c5d12ff39b81a7e9bda320bb6ceb`).

### 7.1 Operational Integrity & Effective Cadence Reconciliation
- **Completion:** `26 / 26` roots (`42` segments, `360.088636` allocated segment minutes) completed cleanly to `administrative_deadline` in `21,682.12 s` (`6.02 h` including offline analysis), with `0` errors, `0` timeouts, `0` adjacent-segment checkpoint SHA mismatches, and `0` missing snapshots.
- **Total Exposure:** `158,202,112` WP-02 delta epochs (`9.89M` world ticks across 24 WP-02 roots at `128x128`) + `2,149,328` original F3 epochs (`256x256`) + `116,416` upstream BFF F1 epochs (`256x256`).
- **Conservation, Safety & Memory:** Exact `conservation_dr = 0` and `safety_flags = 0` across every segment of every root; constant `metal_allocated_bytes = 720,896 B` (`0.69 MiB`) on every WP-02 root; `observer_overhead_frac = 0.22–0.44%`.
- **Cadence Reconciliation (`5000/25000` in `run_manifest.json` vs `160,000/800,000` in WP-02 Execution):** `wp02_run_manifest.json` records the top-level supervisor defaults (`agg_interval_epochs: 5000`, `causal_interval_epochs: 25000`), which governed `D_F1_CUBFF_REF_s101` (`27` rows, median step `4,992` ep) and `D_R0_F3_ORIG_s101` (`432` rows, median step `4,992` ep). Inside `supervisor.py`, WP-02 tasks explicitly overrode those intervals to `160,000` / `800,000` epochs — confirmed directly from raw disk timeseries (`D_R2_PLAST_s101`: `161` rows, median aggregate step `160,000` ep, `36` frozen-eval rows at median step `800,000` ep; `D_R3_STRUCT_SLOW_s101`: `158` rows, median aggregate step `160,000` ep, `35` frozen-eval rows at median step `800,000` ep).

### 7.2 Preserved WP-01 Reference Roots
1. **`D_F1_CUBFF_REF_s101` (`45 m`, `116,416` ep, CPU) — [REPRODUCED] BFF Self-Replication:**
   - Diversity collapsed `91%` between `ep = 5,008` (`unique_tapes = 65,535`, `zero_byte_frac = 0.0119`) and `ep = 10,000` (`unique_tapes = 5,919`, `zero_byte_frac = 0.0000`). At the first causal probe (`ep = 25,008`), `62/64` (`96.9%`) passed strict causal `exact_full_copy` (`64/64` `upstream_checkselfrep_ge5` and `causal_left_only`); at `ep = 116,416`, `56/64` (`87.5%`) passed `exact_full_copy` (`63/64` `upstream_checkselfrep_ge5`, `unique_tapes = 7,944`, `3.63B` fuel exhaustions).
2. **`D_R0_F3_ORIG_s101` (`27 m`, `2,149,328` ep, Metal `256x256`) — [NEGATIVE] No Replicator Convergence:**
   - `unique_programs = 65,530 / 65,536` (`99.99%` unique), `mean_act_l2 = 12.15`, `995.74B` clip events, `5.68B` write commits, `paired_fixed_law_l2_delta = 0.000171`.
   - **Clarification of F3 Write Counters:** Total `effective_slot_edits = 1,106,357,332` counts *all* slot writes that changed either `ops` or `theta`. The classified subset `destructive_writes = 25,615,650` (`non-NOP -> NOP`) and `constructive_writes = 25,719,882` (`NOP -> non-NOP`) totals `51,335,532` (`4.64%`); the remaining `1,055,021,800` (`95.36%`) were `non-NOP -> non-NOP` opcode/operand/parameter overwrites.

### 7.3 WP-02 Matched-Exposure Comparison Tables (Actual Common Horizons & Trial Denominators)

#### A. Common Horizon `<= 3,200,000` Epochs (`200,000` World Ticks)

| Arm (`seed`, `pol`) | Actual Ep | Trials `(Harm, Hless, Catch)` | Cum `hit` | Cum `FA` | `hit - FA` | Score/Trial | Mean `extMSE` (`zero` / `persist`) | `opD` / `thD` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `B_R1_FROZEN` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.899` | `0.894` | `+0.0049` | `-0.623` | `0.2808` (`0.115`/`0.049`) | `0.000` / `0.000` |
| `B_R1_FROZEN` (`103, -1`) | `3,200,000` | `(4098, 4125, 903)` | `0.000` | `0.000` | `+0.0002` | `-1.344` | `0.1899` (`0.162`/`0.095`) | `0.000` / `0.000` |
| `B_R3_YOKED` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.348` | `0.357` | `-0.0088` | `-1.102` | `0.2566` (`0.144`/`0.077`) | `0.998` / `1.770` |
| `B_A2_YOKED_WORLD` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.190` | `0.193` | `-0.0034` | `-1.231` | `0.2850` (`0.161`/`0.094`) | `1.000` / `1.757` |
| `D_R2_PLAST` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.995` | `0.993` | `+0.0021` | `-0.543` | `0.1913` (`0.110`/`0.044`) | `0.000` / `1.683` |
| `D_R2_PLAST` (`103, -1`) | `3,200,000` | `(4098, 4125, 903)` | `0.000` | `0.000` | `+0.0000` | `-1.344` | `0.3555` (`0.162`/`0.095`) | `0.000` / `1.706` |
| `D_R2_PLAST` (`107, -1`) | `3,200,000` | `(4033, 4101, 950)` | `0.003` | `0.002` | `+0.0005` | `-1.321` | `0.1791` (`0.161`/`0.094`) | `0.000` / `1.698` |
| `D_R3_STRUCT_SLOW` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.172` | `0.172` | `-0.0004` | `-1.243` | `0.2677` (`0.153`/`0.086`) | `1.000` / `1.755` |
| `D_R3_STRUCT_SLOW` (`103, -1`) | `3,200,000` | `(4098, 4125, 903)` | `0.312` | `0.330` | `-0.0183` | `-1.115` | `0.2569` (`0.146`/`0.079`) | `1.000` / `1.774` |
| `D_R3_STRUCT_SLOW` (`107, -1`) | `3,200,000` | `(4033, 4101, 950)` | `0.356` | `0.351` | `+0.0044` | `-1.047` | `0.2336` (`0.143`/`0.076`) | `1.000` / `1.781` |
| `D_R3_STRUCT_FAST` (`101, +1`) | `3,200,000` | `(4166, 4047, 864)` | `0.262` | `0.272` | `-0.0097` | `-1.175` | `0.2484` (`0.148`/`0.081`) | `1.000` / `1.671` |

*(Note: `B_R0_WORLD_s101` reached `1,710,336` ep in `6 m`: `hit = 0.286, FA = 0.303, gap = -0.0166, sc = -1.174, extMSE = 0.3246, actL2 = 12.14`.)*

#### B. Common Horizon `<= 8,000,000` Epochs (`500,000` World Ticks) & Full `25M` Endpoints

| Arm (`seed`, `pol`) | Ep (`8M` / Full) | Trials at `8M` `(Harm, Hless, Catch)` | `hit` / `FA` at `8M` | `hit - FA` (`8M` / Full) | `extMSE` (`zero`/`pers`) at `8M` | `opD` / `thD` |
|---|---:|---|---:|---:|---:|---:|
| `B_R1_FROZEN` (`101, +1`) | `8.00M` / `11.06M` | `(10237, 10262, 2202)` | `0.896` / `0.895` | `+0.0011` / `+0.0035` | `0.2803` (`0.116`/`0.049`) | `0.000` / `0.000` |
| `B_R3_YOKED` (`101, +1`) | `8.00M` / `9.77M` | `(10237, 10262, 2202)` | `0.399` / `0.395` | `+0.0038` / `-0.0004` | `0.2767` (`0.141`/`0.074`) | `1.000` / `1.775` |
| `D_R2_PLAST` (`101, +1`) | `8.00M` / `25.07M` | `(10237, 10262, 2202)` | `0.994` / `0.993` | `+0.0014` / `+0.0003` | `0.1905` (`0.111`/`0.044`) | `0.000` / `1.685` |
| `D_R2_PLAST` (`103, -1`) | `8.00M` / `10.03M` | `(10285, 10194, 2297)` | `0.000` / `0.000` | `-0.0001` / `-0.0002` | `0.3557` (`0.162`/`0.095`) | `0.000` / `1.706` |
| `D_R2_PLAST` (`107, -1`) | `8.00M` / `10.02M` | `(10245, 10169, 2276)` | `0.003` / `0.002` | `+0.0007` / `+0.0001` | `0.1789` (`0.161`/`0.094`) | `0.000` / `1.699` |
| `D_R3_STRUCT_SLOW` (`101, +1`) | `8.00M` / `24.55M` | `(10237, 10262, 2202)` | `0.189` / `0.184` | `+0.0055` / `+0.0006` | `0.2642` (`0.152`/`0.085`) | `1.000` / `1.763` |
| `D_R3_STRUCT_SLOW` (`103, -1`) | `8.00M` / `9.67M` | `(10285, 10194, 2297)` | `0.298` / `0.296` | `+0.0024` / `+0.0071` | `0.2549` (`0.146`/`0.079`) | `1.000` / `1.776` |
| `D_R3_STRUCT_SLOW` (`107, -1`) | `8.00M` / `9.82M` | `(10245, 10169, 2276)` | `0.367` / `0.366` | `+0.0008` / `-0.0012` | `0.2399` (`0.143`/`0.076`) | `1.000` / `1.775` |
| `D_R3_STRUCT_FAST` (`101, +1`) | `8.00M` / `9.80M` | `(10237, 10262, 2202)` | `0.263` / `0.270` | `-0.0071` / `-0.0069` | `0.2489` (`0.148`/`0.081`) | `1.000` / `1.671` |

- **Scientific Interpretation (Scoped Carefully):**
  - Across all 12 non-intervention WP-02 arms (`+1` and `-1` polarities, up to `25.07M` ep), observed cue selectivity remained near zero (`|hit - FA| <= 0.018`) and external sensory prediction did not beat `zero` or `persistence` baselines (`extMSE > zeroMSE > persistMSE`).
  - **Initial topology vs adaptation in `R2`:** Initial frozen topology strongly influences baseline withdrawal (`B_R1_FROZEN_s101 = 0.896` vs `B_R1_FROZEN_s103 = 0.000`), while `R2` parametric adaptation shifted `s101` further (`0.896 -> 0.994`, `extMSE 0.280 -> 0.191`) and altered `s103` `extMSE` (`0.190 -> 0.356`); adaptation effects are therefore present rather than ruled out, but did not produce cue-selective behavior.
  - **Modulation saturation as a plausible contributing mechanism (not proven exclusive root cause):** Across non-`R0` arms, `quiet_cell_frac = 0.000` (`actL2 ≈ 9.2–10.3`) and `m_mean` settled near `[-0.23..-0.38, +0.96..+0.98, +0.70..+0.80, +0.93..+0.96]`, which is a plausible contributor to reduced neuromodulatory dynamic range and uniform `R3_SLOW` edit density (`~100.6k/col` near receptor vs `~101.1k/col` interior by `8M` ep; ~`2.4–3.1×` above `B_R3_YOKED`), though other factors (e.g., lack of outcome-signed credit assignment) are not ruled out.
  - **Frozen probe denominator caveat:** Held-out `120`-tick frozen probes contained only `(1 harmful, 4 harmless, 0 catch)` trials on `s101`, which is too small to establish generalization independently; primary behavioral comparisons above therefore rely on large-sample live windows (`4k–10k` trials per class).

### 7.4 Equal-Epoch Fork-Local Counter Deltas (`I1–I3`, Seed `101`, Single Source Root per Law)

| Pair (`R2` or `R3_SLOW` `s101` fork) | Exact `dEp` | Fork `dTrials` `(H, HL, C)` | Sham `wHit`/`wFA`/`wSc` | Interv `wHit`/`wFA`/`wSc` | Sham vs Interv `actL2` | Fork-Local `dEdits` `(near, int)` |
|---|---:|---|---:|---:|---:|---|
| `I1_RESET` (`R2`: `reset_act`) | `2,502,656` | `(3127, 3287, 687)` | `0.994`/`0.996`/`-0.562` | `0.960`/`0.963`/`-0.590` | `10.16` vs `10.16` | `0` vs `0` |
| `I1_RESET` (`R3`: `reset_act`) | `2,462,720` | `(3074, 3239, 674)` | `0.253`/`0.243`/`-1.112` | `0.343`/`0.349`/`-1.057` | `9.53` vs `9.53` | `3.98M` vs `3.98M` (`246k`/`3.74M`) |
| `I2_LESION` (`R2`: `lesion_corridor`) | `2,508,544` | `(3136, 3293, 688)` | `0.994`/`0.996`/`-0.560` | `0.921`/`0.916`/`-0.605` | `10.16` vs `10.05` | `0` vs `0` |
| `I2_LESION` (`R3`: `lesion_corridor`) | `2,454,272` | `(3064, 3228, 672)` | `0.243`/`0.232`/`-1.131` | `0.382`/`0.371`/`-1.033` | `9.53` vs `9.51` | `3.97M` vs `3.96M` (`246k` vs `240k` near) |
| `I3_MOD` (`R2`: `sever_a_to_m`) | `2,501,376` | `(3126, 3284, 687)` | `0.994`/`0.996`/`-0.555` | `0.972`/`0.987`/`-0.595` | `10.16` vs `10.17` | `0` vs `0` |
| `I3_MOD` (`R3`: `sever_m_to_a`) | `2,453,504` | `(3064, 3226, 672)` | `0.243`/`0.225`/`-1.132` | `0.104`/`0.106`/`-1.282` | `9.53` vs `10.57` | `3.97M` (`246k`/`3.72M`) vs `1.50M` (`93k`/`1.41M`) |

- **Scoped Interpretation of Interventions:**
  - `I1` (`reset_act`): Rapid return of `actL2` to pre-reset magnitude (`10.16`/`9.53`) demonstrates recovery of bulk activity magnitude driven by `(ops, theta, m)`, **not** functional task recovery (since selective function was absent pre-fork).
  - `I3` (`sever_a_to_m` on `R2`, single root): Froze already-saturated `m`, so the null difference (`0.972` vs `0.994`) reflects invariance under frozen saturated `m` and is **not** a test of nonsaturated `A -> M` modulation.
  - `I3` (`sever_m_to_a` on `R3`, single root): Produced a clear dynamical effect (`actL2` `9.53 -> 10.57`, fork-local structural edits reduced `2.65×` from `3.97M -> 1.50M`, withdrawal `0.243 -> 0.104`); note that `sever_m_to_a` bundles gain (`m[0]`), plasticity gate (`m[1]`), leak (`m[2]`), and edit-rate (`m[1], m[3]`) pathways on a single root.

---

## 8. Official Independent K2-Distill Pilot Results (`k2_20261204_082405`, Non-Concurrent Slot, `11.1 min`)

Committed in [results/k2_pilot_summary.json](results/k2_pilot_summary.json); external artifacts preserved at `/Users/olostan/c3f_artifacts/exp0009_k2_official/k2_20261204_082405/` (`k2_pilot_summary.json` SHA-256: `b22eb2389d67f536194f99497edfcd6a4d83f7c827723e343680676108168ad5`; `splits.json` SHA-256: `633a935a4fc1dcb62919eb95c8d5c683761584cd35f4d04f812eb9d8596944e5`). Evaluated on **`20` held-out test scenarios** across **`6` operator fitting seeds** (sharing one deterministic `temp=0` teacher extraction per model, not 6 independent teachers); both models achieved `100%` (`256/256`) parse success:

| Model (Wall) | Teacher `D_prompt` / `Test` (Push) | `K2_distill` | `C_scratch_S1` (`32` lbl) | `C_scratch_matched_N` | `Unbounded_diag` | `C_perm_align` | `C_rand_spec` | `C_phys` / `Oracle` | Readiness Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B` (`55.2 s`) | `34.4%` / `45.0%` (`50.0%`) | `41.7%` | `46.7%` (`-5.0%`, CI `[-8.3,-1.7]`) | `50.0%` (`-8.3%`, CI `[-11.7,-4.2]`) | `49.2%` | `38.3%` | `25.0%` | `70%` / `100%` | **Negative Transfer** |
| `Qwen3.5-27B-4bit` (`608.3 s`) | `66.0%` / `65.0%` (`83.3%`) | `42.5%` | `37.5%` (`+5.0%`, CI `[-10.0,+18.3]`) | `50.8%` (`-8.3%`, CI `[-18.3,0.0]`) | `50.8%` | `44.2%` | `47.5%` | `70%` / `100%` | **Negative Transfer** |

#### Counterfactual Correction & Retention Means Across 6 Fitting Seeds (`20` Test Scenarios)

| Model | Condition | `pre_B_mov` | `pre_B_fix` | `post_M_cf` | `post_B_mov` | `post_B_fix` |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-0.6B` | `correction_K2` vs `frozen_K2` | `0.150` / `0.150` | `0.592` / `0.592` | `0.642` / `0.158` | `0.258` / `0.150` | `0.858` / `0.592` |
| `Qwen3-0.6B` | `scratch_S1` vs `scratch_matched_N` | `0.275` / `0.175` | `0.642` / `0.758` | `0.550` / `0.533` | `0.383` / `0.400` | `0.817` / `0.850` |
| `Qwen3.5-27B-4bit` | `correction_K2` vs `frozen_K2` | `0.325` / `0.325` | `0.775` / `0.775` | `0.608` / `0.558` | `0.325` / `0.325` | `0.858` / `0.775` |
| `Qwen3.5-27B-4bit` | `scratch_S1` vs `scratch_matched_N` | `0.342` / `0.200` | `0.750` / `0.792` | `0.592` / `0.592` | `0.358` / `0.425` | `0.933` / `0.825` |

- **Scoped Interpretation:**
  - **Negative transfer relative to matched-N ground-truth scratch holds** for both models (`-8.3%` on both `0.6B` and `27B`). On `27B`, `K2_distill` vs 32-label `C_scratch_S1` is statistically uncertain (`+5.0%`, 95% CI `[-10.0%, +18.3%]`), and `K2_distill` (`42.5%`) does not exceed `C_rand_spec` (`47.5%`) or `C_perm_align` (`44.2%`).
  - **Counterfactual correction vs frozen K2** (`+48.3%` on `0.6B`, `+5.0%` on `27B`) demonstrates that online delta-rule correction adapts from a frozen baseline without degrading `B_mov`/`B_fix` retention (`100%` pass fraction), **not** an inherited advantage over scratch (`scratch_S1` and `scratch_matched_N` achieve comparable `post_M_cf` `0.533–0.592` and higher `post_B_mov` `0.358–0.425`).
  - **Unbounded diagnostic scope:** `C_scratch_matched_N_unbounded_diag == C_scratch_matched_N` (`50.8% == 50.8%` on `27B`, `49.2%` vs `50.0%` on `0.6B`) tests only whether the `0.5` spectral norm cap constrained the matched-N scratch fit at this optimization/sample budget; it does **not** by itself isolate rank-4 affine expressibility vs representation quality, teacher noise, optimization, or sample size (`N = 20` test scenarios).

---

## 9. Closeout Status

EXP-0009 (WP-01 reference + WP-02 activity-dependent field campaign + independent K2-distill pilot) is **COMPLETE** and closed out as a preserved scientific record (positive reproduction of upstream BFF self-replication; negative results for F3 replicator convergence, WP-02 cue-selective withdrawal / external sensory prediction under the tested laws, and behavioral K2 distillation relative to matched-N scratch). Subsequent experimental charters (EXP-0010) are handled independently by the Principal Researcher on a separate branch.
