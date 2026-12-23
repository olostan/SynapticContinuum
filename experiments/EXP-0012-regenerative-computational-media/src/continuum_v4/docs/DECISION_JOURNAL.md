# SynapticContinuum V4 — Decision Journal

Chronological engineering and architectural decisions backed by measured evidence.

---

## Decision #1 — G0 Cross-Host Profiling, ABI Stability & Pinned Staging (2026-12-19)

### Context & Measured G0 Evidence
All three backends passed G0 physical probes against `v4_world_eg2.bin` (`n=128`, SHA256 `b7a0ddcc...c2be20`), C4 non-Matryoshka `proj32` guard, C5 read-only `PhysHint` stale rejection, and `NaN` rejection, with **0 primary/alt/park mismatches** across all 6 parity cases (`P0_T0`, `P0_T1_tang`, `P1_T0`, `P1_T1`, `P2a_T1`, `P2bH_T1`):

| Host / Backend | Parity `max_abs_diff` | `B=4096` (`P1_T1`) GPU / Kernel | `B=4096` Total (Throughput) | Memory / Lease |
|---|---|---|---|---|
| `x299` `cuda:0` (RTX 3080 Ti, 12 GiB free post-`llama-server` stop) | `1.19e-7 .. 1.79e-7` | `0.573 ms` | `7.747 ms` (528.7k items/s) | 72.2 MiB alloc / 11.33 GiB free / 6.0 GiB lease cap |
| `x299` `cuda:1` (RTX 3060, 12 GiB free) | `1.19e-7 .. 1.79e-7` | `1.401 ms` | `9.913 ms` (413.2k items/s) | 72.2 MiB alloc / 11.47 GiB free / 6.0 GiB lease cap |
| `m5` Apple M5 Pro (Metal MSL 3.2, unified memory) | `1.19e-7 .. 1.79e-7` | `2.722 ms` | `3.862 ms` (**1.06M items/s**) | 72.9 MiB alloc / 51.8 GiB free / 4.0 GiB lease cap |

CUDA kernel details (`nvcc 12.4 -O3 -arch=sm_86 --fmad=false --ptxas-options=-v`):
- **0 atomic instructions in SASS** (`cuobjdump -sass` verified — C5 honored).
- `128` regs/thread, `24 B` stack frame, `28 B` spill stores / `276 B` spill loads, `12,352 B` shared memory, `occupancy_est=0.333`.

### Bottleneck Diagnosis
- On `cuda:0`, total `B=4096` latency (`7.747 ms`) is **13.5× higher** than kernel latency (`0.573 ms`), dominated by pageable H2D/D2H PCIe transfer of `PreparedContextItem` (`11,112 B` inline per item ≈ 45.5 MiB H2D at `B=4096`).
- On `m5`, unified memory (`MTLResourceStorageModeShared`) avoids discrete PCIe copies, achieving `1.06M items/s` end-to-end despite longer raw GPU kernel time.

### Decisions
1. **Keep `PreparedContextItem` ABI stable for G1** so runtime, learner, Metal, CUDA, and verifier work proceeds in parallel without ABI churn.
2. **Add `cudaHostAlloc` pinned staging + split `cuda_backend.cu` → `cuda_kernels.cuh` + `cuda_backend.cu`** to reduce H2D/D2H PCIe overhead and stay within the ~600 LOC/file target.
3. **Defer compact slab-hint ABI redesign** to Wave 3 and revisit only if H2D remains dominant during 2–5 min integrated runs.
4. **Fix `cpu_backend.cpp` `NONFINITE` vs `STALE` classification bug** caught on `lenobox`: `cpu_gather_row_ro` returned `false` on non-finite FP16 values, causing them to be counted as `stale_hint_misses` instead of `nonfinite_rejects`.
5. **Fix `Makefile` `BUILD_DIR` default** to `$(if $(wildcard /mnt/work),/mnt/work/v4_scratch/builds,$(HOME)/v4_scratch/builds)` so builds work out of the box on `x299`, `m5`, and `lenobox` with no override and zero `-lz`. Also auto-include `apps/v4_suite_s23.cpp` via `$(wildcard ...)`.

---

## Decision #2 — G1 Root-Cause Diagnoses & Wave 3 (S2/S3) Fixes (2026-12-19)

### Context & Measured G1 Evidence
All 9/9 adversarial S0+S1 tests passed across `x299` CPU, `x299` `cuda:0`, `m5` Metal, and `lenobox` CPU after fixing 3 swarm-caught bugs (`association_store.cpp` A2 `ordered_fp` leak, `context_builder.cpp` `A1_PRIMED` truncation under distractors, `cuda_kernels.cuh` `P0` `R_scores[0]` quiescence & `DELAYED` status parity). Live runs confirmed:
- `v4_g1_cuda0_90s` (`x299` RTX 3080 Ti): `items_per_sec=70,741`, `silence_obs=0`, `evidence_matched=296`, `leaked_rejected=0`; observer-on vs observer-off 15s delta **~2.4% batch / ~0.7% wall**, zero GPU blocking. Stopped at `55.1s` on `no free slab available` (hot→warm→cold demotion added immediately in `continuum_engine.cpp`).
- `v4_g1_metal_90s` (`m5` Apple M5 Pro): `lifetime_ms=89,997`, `imagined=45,800`, `evidence_matched=277`, `leaked_rejected=0`, `mean_cos_error=1.006`, `rdv_centers=1`, `items_per_sec=7,737`, `38.2 MiB` unified allocated.
- `v4_g1_cpu_60s` (`lenobox` Ryzen): completed `59.999s`, `imagined=36,256`, `evidence_matched=208`, `leaked_rejected=0`, `mean_cos_error=0.824`, `items_per_sec=52,069`.
- Stopped-run `.jsonl.gz` history survived `serve-api` restart (`disk_chunks: 1`, `total_matched: 56`). Cross-host `lenobox → x299`, `m5 → x299`, and `x299 → m5` all passed.

### Root-Cause Diagnoses & Planned Wave 3 Fixes
1. **Observed-anchor prospective commitments + same-group P1 pair gating**: G1 `mean_cos_error` (`0.824..1.006`) sat inside EG2's positive cosine cone (`0.836..0.979`) because P1 pairs were not strictly gated to `prev.group_id == om.group_id` and prospective commitments were mixed with non-observed anchors. Gate P1 pairs by `prev.group_id == om.group_id` and bind prospective commitments cleanly to observed anchors.
2. **Incremental delta `sync_slab_to_backend`**: Re-uploading full slabs every batch throttled `m5` (`7.7k items/s` vs `1.06M items/s` S0 kernel ceiling). Sync only `[prev_synced .. valid_len)` delta rows per slab epoch.
3. **Configurable `birth_cos_dist=0.08` for EG2**: Default `0.15` trapped most of EG2's `0.021..0.164` angular cone into `rdv_centers=1`. Lower configurable default to `0.08` for `v4_world_eg2.bin` profiles.
4. **Publish real alt occurrences & bounded weak branch frontiers + `--host-id` alignment**: Publish actual `alt` rows with `branch_local_steps=0` on child branches, and pass/emit explicit `host_id` so `m5` telemetry aligns with `serve-api --host-id m5` rather than OS hostname `mac.lan`.

---

## Decision #3 — G2/G3 Empirical Review & Wave 4 (S4/S5) Fixes (2026-12-19)

### Context & Measured G2/G3 Evidence
All **15/15** adversarial S0–S3 tests passed across `x299` CPU, `x299` `cuda:0`, `m5` Metal, and `lenobox` CPU. Live 180s runs + fresh-process restores verified:
- `v4_g23_cuda0_180s`: `observed=165`, `imagined=292,264`, `a3_bridges=156`, `d1_entries=4`, `rdv_centers=10`, `slab_demotions=81`, `ckpt_count=3`, `p0_cos_error=0.1537`, `p2_cos_error` regressed `v1=0.1630 -> v3=0.2583`, `evidence_matched=0`. Restore (`v4_g23_cuda0_restore_15s`) preserved continuity (`lifetime_ms 179,993 -> 207,971`, `a3 156 -> 309`, `stale=0`, `nonfinite=0`).
- `v4_g23_metal_180s`: `observed=165`, `imagined=213,544`, `a3_bridges=156`, `d1_entries=4`, `rdv_centers=10`, `slab_demotions=57`, `ckpt_count=3`, `p0_cos_error=0.1455`, `p2_cos_error` regressed `v1=0.1531 -> v3=0.3662`, `host: "m5"` aligned in API. Restore (`v4_g23_metal_restore_15s`) achieved `p2_cos_error=0.1206 < p0_cos_error=0.1469`.
- Metal profiling showed `P2b+H` (`B=16`) became compute-bound inside the 1-simdgroup-per-item `W_z`/`W_c` matvec loop (`5.059 ms GPU / 5.939 ms batch`).

### Wave 4 Decisions & Fixes
1. **C3 basis-version consistency + validation-gated model promotion (`continuum_engine_learn.cpp`)**: Re-project all training samples consistently onto the candidate `rep_h1_` basis in a local fit copy before fitting (never mix `h_vec` versions), stamp `cand.h_version`, and promote only when `val_cos_err < incumbent_val_cos_err_ && val_cos_err <= p0_val_cos_err * 1.05f`. Count rejected shadow candidates in `law_shadow_evals`.
2. **Real-time prefix release queue (`continuum_engine.cpp`)**: Buffer `DevWorld::advance_to()` packets ordered by `source_time_ms` and release strictly when `p.source_time_ms <= lifetime_ms` (zero during silence) in order: `matcher->ingest_observation` → `SlabStore` append → `emit_observed_anchor_commitment`. Fixes `evidence_matched=0` / `prospective_clean=0`.
3. **Metal `P2a`/`P2b+H` kernel optimization (`metal_shader_src.hpp`)**: Vectorize with `float4` loads/FMAs and/or 4 simdgroups/item (128 threads/threadgroup) while preserving exact ABI, 0 atomics, and `<= 1e-4` CPU parity.
4. **Wire S4 (`continuum_engine_s4.cpp`)**: Integrate `OrganHub` (single-winner waits, fork abandonment, disabled during silence), `G_c`, `G_internal`, `E0` (separate `r_expr` `tau=30s`), `F_m` self-modulation predictor, and optional `--microscope-interval-sec` (0 = OFF by default).

---

## Decision #4 — Live 15m Starvation Catch: `DevWorld::apply_action()` Clock Jump (2026-12-19)

### Context & Root Cause
Live inspection at `t=464s` of both `v4_final_cuda0_15m` and `v4_final_metal_15m` caught sensory starvation (`observed_ingested=9`, `commitments=0`, `p2_model_version=0`):
- `DevWorld::apply_action()` (`world_organs/dev_world.cpp:302`) jumped `sim_ms_` forward to `sim_ms + 1000ULL` on every simulated action.
- On fast GPUs, subsequent `DevWorld::advance_to()` calls (`if (sim_ms < sim_ms_) return;`) returned early and starved all world episode emission.

### Decision & Fix
1. **Only `advance_to()` advances `sim_ms_`** (`world_organs/dev_world.cpp`): remove the `sim_ms_` bump from `apply_action()`, and advance monotonically (`if (sim_ms > sim_ms_) sim_ms_ = sim_ms;`) so `while (next_scheduled_sim_ms_ <= sim_ms)` always fires cleanly.
2. **Rate-limit simulated `apply_action()`** (`runtime/continuum_engine_s4.cpp`): fire at most once per `5000 ms` (`last_action_ms_`), never during strict silence.
3. **Abort starved runs & restart cleanly**: stopped starved `v4_final_cuda0_15m` and `v4_final_metal_15m`; re-verify 19/19 across targets and launch fresh unstarved 15-minute CUDA + Metal runs.

---

## Decision #5 — Honest Online `p2_cos_error` Diagnosis: Single-Slot History Feature Gap (2026-12-19)

### Observation
During the unstarved `76c0efb` 15-minute runs (e.g., around `t=400s`), online `p2_cos_error` (~`0.33`) trailed `p0_cos_error` (~`0.14`) on multi-step stochastic episodes, even though `v4_suite` (`s2_1_pred_laws_gpu_model_swap`) verified `P2a`/`P2b` decisively beats `P0` (`p0=0.2191` vs `p2a/p2b=0.000001`) when multi-step/cue features are populated.

### Root Cause & Disposition
- `record_observed_transition_sample()` populates only single-step `slots[0]` rather than full ordered multi-step observed history slots `1..3`, starving the online ridge learner of multi-step context.
- **No proxy inflation**: record this limitation honestly alongside the live metrics and carry full ordered multi-step slot population (`slots[0..3]`) forward as a clear next-stage improvement candidate.

---

## Decision #6 — Final Verification Summary & Known Follow-Ups (2026-12-19)

### Final Suite Status (Commit `76c0efb`)
- **`v4_suite --gate all`**: **19/19 PASS** on all 5 targets (`x299` CPU, `x299` `cuda:0`, `x299` `cuda:1`, `m5` Metal, `lenobox` CPU; identical 6-decimal metrics across backends).
- **10 integrated live/restore/holdout/observer runs**: `0` `stale_hint_misses`, `0` `nonfinite_rejects`, `0` `silence_obs_ingested`, and `0` `organ_timeouts` across every run.
  - Live mid-run commands verified on both `v4_final_cuda0_15m` and `v4_final_metal_15m`: `set_modulation` (`high_explore`) and `set_law` (`P2b → P2a`) both ACKed cleanly without interrupting execution.
  - Held-out `m5` confirmation (`v4_final_metal_holdout_90s`, `seed=50902`): **`p2_cos_error=0.1410 < p0_cos_error=0.1489 < p1_cos_error=0.2479`**.
  - Matched 30s `cuda:0` observer-on vs observer-off (`seed=50903`): `4,251` vs `4,241` ticks (**`0.2%` delta**).
  - Read-only §3B API: **49 cataloged metrics** live and cross-host verified (`x299`, `m5`, `lenobox`), `go test -race ./...` passing on `x299`, `405` on mutations.

### Known Scoped Follow-Ups (Honestly Recorded)
1. **Persist `DevWorld::next_release_seq_` inside checkpoints**: Post-restore `restore_60s` runs preserved `lifetime_ms` (including real wall downtime), `a3_bridges` (`810 → 1712`/`1726`), and `d1_entries=4`, while C5 conservatively rejected `600` (`cuda:0`) / `619` (`m5`) matches against the fresh world's reset `public_release_seq=1`.
2. **Full multi-step online learner history slots (`slots[0..3]`)**: `record_observed_transition_sample()` currently populates only `slots[0]`; populating ordered history slots `1..3` will let online `p2_cos_error` leverage multi-step context like `v4_suite`.
3. **Optional compact CUDA slab-hint batch ABI**: Revisit if H2D transfer of inline `PreparedContextItem` (`11,112 B`) dominates larger `B=4096`+ production batches.
4. **Optional file-size decomposition**: Split `vivarium/v4_{host_probe,telemetry_store,sampler}.go` (703–829 LOC) and `apps/v4_suite.cpp` (~840 LOC) if further modularity is desired.

---

## Decision #7 — Round 2 Conceptual Fidelity Closure (D98, 27-Requirement Checklist & 37 Audit Fixes, 2026-12-19)

### Context
Following the PI's 5-part conceptual fidelity review of PR #91 (`a81a411`) and owner directive **D98** (Issue #88), Round 2 closed every row of the 27-requirement checklist (`N01–N09`, `L01–L04`, `O01–O03`, `M01–M02`, `S01`, `R01–R04`, `V01–V04`) with live `producer -> persistent/readable record -> reader -> causal effect -> integrated verification` rather than disconnected helpers or metadata-only persistence. See [CHECKLIST_27_TRACEABILITY.md](CHECKLIST_27_TRACEABILITY.md).

### Key Architectural & Audit Fixes (`AUD-V4-001`..`037` + Metal Counter Parity)
- **Wave A (`59161fc`)**: Frozen shared contracts & ABI (`V4_ABI_VERSION=1`, zero `libz`; `FrontierDesc` 192 B, `PreparedContextItem` 11,176 B, `BatchOutputItem` 2,208 B), `GeometryRegistry`, `LawRegistry` (`LawFamily::ALLOCATION=13`), async backend interface.
- **Wave B1/B2 (`d47a213`, `43611f0`)**: Double-buffered async CUDA (`stream_upload_` + `stream_compute_`) & Metal (4-simdgroup `float4`, `addCompletedHandler:`), stateful grouped `DevWorld`, `EvidenceLedger`, independent async `OrganHub` + `OrganFeedbackHint`, `ModelBank` atomic packages, zero-developed-state 3-worker `ContinuumEngine`, external read-only EG2 `SemanticMicroscope`, strict 14-command control parser, schema-v2 checkpoint (`"V4CK"` + `"V4S2"`), and full Vivarium V4 CLI + 72-metric API + `/api/v1/microscope`.
- **Principal Audit Closure (`914b0da`, `3e13a30`, `dba0482`, `a96105c`, `7fdab3a`, `53bd0d6`)**:
  - Closed all 36 independent audit findings (`AUD-V4-001..036`): M6 channel mapping, immutable `ProfileId`, linear law ramping, centered `GeometryBridge`, per-timestamp `GroupId` & persisted `scheduled_packets_` / `DEPICTED_VS_LIVE`, `EvidenceMatcher` reliability & contradiction polarity, `256×` variance-balanced ridge scaling (`lam_z=lam/256`) + `t->t+H` temporal pairs, `F=15` one-hot `FmSelfMod`, `SlabStore` `std::shared_mutex` + `"V4S2"` (`HotSnap::gen` `uint64_t`), `SIM_MS` expiry clock + `0.5f` credit (`AUD-V4-033`), removal of `bi==0` cohort bottleneck (`AUD-V4-032`), macOS 512 KiB `std::thread` stack-overflow elimination in `RepH1`/`LearnerRidge` (`AUD-V4-035`), `PARKED` frontiers no longer pinning hot slabs (`7fdab3a`), null `lease_until_utc` parse guard + post-demotion dormant revival (`AUD-V4-036`), and Vivarium `fork_seed/` isolation + `.v4c` counting.
- **Final Verification Fixes (`098b948`, `581210f`)**:
  - `098b948`: matched CUDA `committed_occurrences` counting in `metal_backend.mm:557,561` (removed host-allocated `row != V4_NO_SLOT` guard inside `wait_batch()`).
  - `581210f` (`AUD-V4-037`): `continuum_engine.cpp:292-303` now uses `ensure_write_slab(lifetime_offset_ms_, 1u, ..., err)` on restore so full 16-slab checkpoints cleanly demote an unleased slab instead of failing with `failed to allocate initial output slab`.

### Verified Final Evidence (`581210f`)
- **`v4_suite --gate all` (19 unit + 6 real closed-loop assays)**: **25/25 PASS on ALL 5 targets (125/125 green)** — `x299` CPU, `x299` `cuda:0`, `x299` `cuda:1`, `m5` Metal, `lenobox` CPU.
- **`v4_s0_probe`**: `all_ok: true`, `0` mismatches across all 6 parity cases on both CUDA (`B=32768` linear scaling: `563.0k items/s`, `7.54 GB/s`, `972.2 MiB`, `126` regs/thread, `16 B` local frame/spill, `0` SASS atomics) and Metal (`B=4096`: `692.8k items/s`, `0` MSL atomics).
- **Wave D Vivarium-managed runs** (all `finite_ok=true`, `leaked_rejected=0`, `nonfinite_rejects=0`, `silence_obs_ingested=0`, `organ_timeouts=0`, **`P2 < P0 < P1` prospectively across every run**):
  - `v4_r2_final_cuda0_15m`: `P2=0.1282 < P0=0.1723 < P1=0.2898` (`clean=2,949, p2_v=15, a3=16,384, demote=78/78, organ=28/28, audit_seq=13, ckpt=2`).
  - `v4_r2_final_metal_15m`: `P2=0.1080 < P0=0.1744 < P1=0.3199` (`clean=3,064, p2_v=21, a3=16,384, organ=203/203, ckpt=2`; pre-`098b948` `committed_occurrences=0` counter bug documented honestly).
  - Post-15m 60s restores: `x299` `cuda:0` (`lt=8,648,830, sim=245,904, demote=1/1, P2=0.1665 < P0=0.1817, clean=193, comm=1,529`); `m5` `metal` (`lt=8,411,874, sim=660,191, P2=0.0931 < P0=0.1783, clean=221, comm=2,763`).
  - 90s held-out confirmations: `x299` `cuda:0` (`P2=0.1359 < P0=0.1725, clean=243, comm=41,243`); `m5` `metal` (`P2=0.1295 < P0=0.1689, clean=240, comm=79,142`).
  - `v4_r2_d2_cuda1_120s` (`P2=0.1407 < P0=0.1676`), `v4_r2_d2_cpu_lenobox_120s_v2` (`P2=0.1450 < P0=0.1737, demote=39/39`), `v4_r2_d2_fork_30s` (`lt=334,419, P2=0.1449 < P0=0.1552`), observer overhead **`0.05%`**.

### Honest Limitations & Empirical Boundaries
- Mechanism closure does **not** claim mature emergent cognition, open-world generalization beyond `v4_world_eg2.bin` (`n=128`), or subjective experience.
- `CheckpointStore`'s `5 GB/day` / `64 MiB` burst SSD token bucket limited 15m runs (`59–65 MB` schema-v2 checkpoints) to 2 burst saves (`15:09:58` / `sim_ms~186s` CUDA; `15:16:35` / `sim_ms~600s` Metal).
- `cold_recalls=0`, `g_internal_triggers=0`, and sparse `e0_attempts` (`0–1`, thousands withheld) reflect real thresholds under tested durations and RAM bounds.
- `stale_hint_misses` (`~45–2,622`) reflect benign C5 hint staleness when derived indexes lag slab demotion; zero corruption or nonfinite rejects occurred.

---

## Decision #8 — Bounded Final PI Closure: P0-A, P0-B, and P0-C (PR #91 Comment `7878479763`, 2026-12-20)

### Scope & Changes
Closed only **P0-A**, **P0-B**, and **P0-C** on `feat/continuum-v4-integrated`, keeping the V4 architecture and frozen GPU batch ABI untouched (0 SASS/MSL atomics, 0 global GPU scans, Go 72-metric API catalog unchanged):

- **P0-A (Cold/Warm Summary Materialization & Provenance)**:
  - Added `SummaryEndpointRecord`, `SummaryStagingRowMeta`, and `SlabStore::kNumSummaryStagingSlabs = 2` bounded read-only staging slabs (`slab_id = n_slabs + slot`) with explicit `ResolveStatus::SUMMARY`, `PHYS_HINT_COLD_SUMM`, `GeometryKey::compatible` validation, C5 `SlabReadLease`, and transitive `max_public_release_seq` watermark (never promoted to `ResolveStatus::EXACT`).
  - Updated `ContextBuilder::build_multi_route` to stage cold/warm summaries (`Slot 11` + demoted context references + `P1` `start->end` transitions), sharing the exact materialized `f1_base` across device F1, host `H` projection, prospective `P2` comparison (`finalize_inflight_batch`), and `SampleStore`.
  - Chunked `ensure_write_slab` demotion into bounded 4-step per-trajectory windows with configurable `max_warm_bytes`, `max_cold_bytes`, and `enable_cold_recall`.
- **P0-B (Organ Response Two-Phase Commit, Fault Discrimination & Ordering)**:
  - Implemented two-phase `OrganHub::validate_response_for_commit` → commit `QUERY_RESULT` + `TrajStep` with full historical ancestry (`traj_id`, `primary_parent`, `source_id_hash`, `source_time_ms`, `shared_provenance`) → `commit_resumed_wait` (or bounded retry/`fail_and_release_wait`).
  - Discriminated `RESOLVED_REFUSED` (`status=2`) and `RESOLVED_TIMEOUT` (`status=1`) before geometry/vector unpacking (zero-norm content rejected), and ingested `LATE_AS_OBSERVATION` as standalone `OccRole::RECALLED` occurrences preserving `shared_provenance`.
  - Fixed `ContinuumEngine::step` ordering: finalized `inflight_` batches and refreshed `metrics_.in_silence` **before** S4/world ingress, drained organ responses before new observations, anchored `fd.head_source_time_ms` to real sensory time on `QUERY_RESULT` resume (preventing first-track monopolization), and added a bounded duplicate-pending-track ranking penalty.
- **P0-C (Branch-Local Causal Inquiry & Action vs NOOP Credit)**:
  - Replaced global metrics/fabricated losses with branch-local `G_c` / `G_internal` vs withhold evaluation, same-context native shadow/NOOP baseline, and bounded `PendingGcEval` resolved on future `track_hint` outcomes (censored on occluded/refused/timeout/fork; `paired_counterfactual=false` on NOOP).
  - Kept read-only internal memory organs (`effect_class==0`) eligible in silence while strictly suppressing outward actions, `E0`, and external organs (including on the very first silence tick).
  - Replaced timer-based action firing with native dynamic `M6`/`FmSelfMod`/pre-decision `D1` action vs `NOOP` competition (`PendingActionEval`), strictly separated from optional `scripted_action_control`.
  - Persisted `pending_organ_resps_`, `pending_gc_evals_`, and `pending_action_evals_` in a backward-compatible `"V4PE"` trailer inside `CheckpointPayload::gc_state`, explicitly censoring inherited evaluations on fork.

### Verification Evidence (Closure Commit on `feat/continuum-v4-integrated`)
- **`make check-headers`**: PASS (`g++ -Werror` + `nvcc`).
- **`v4_s0_probe`**: `all_ok: true`, `0` mismatches across all 6 parity cases on both CUDA (`B=4096`: `552.9k items/s`, `126` regs, `16 B` frame, `0` SASS atomics) and Metal (`B=4096`: `767.0k items/s`, `0` MSL atomics).
- **`v4_suite --gate all` (28 tests incl. `assay_p0a..p0c`)**: **28/28 PASS** on `x299` CPU, `x299` `cuda:0`, `x299` `cuda:1`, and `m5` Metal (**112/112 green**).
- **Short 45s integrated runs** (`--pred-law P2b --rep-law H1b --silence-after-sec 20 --silence-dur-sec 5`, no 15m re-runs):
  - `x299` `cuda:0`: `finite_ok=true`, `leaked_rejected=0`, `silence_obs_ingested=0`, **`P2=0.1693 < P0=0.1972 < P1=0.2394`**, `committed=19,542==useful`, `organ=7/7`, `gc_evals=18/96 cens`, `native_actions=1/132 wh`, `scripted=0`, `action_evals=5/37 cens`, `fm_pred_err=0.0020`.
  - `m5` `metal`: `finite_ok=true`, `leaked_rejected=0`, `silence_obs_ingested=0`, **`P2=0.1450 < P0=0.1921 < P1=0.3095`**, `committed=32,022==useful`, `organ=9/9`, `gc_evals=28/36 cens`, `native_actions=1/126 wh`, `scripted=0`, `action_evals=17/44 cens`, `fm_pred_err=0.0081`.
- **Historical SHA attribution**: 15-minute Wave D runs remain attributed to `53bd0d6` (incl. pre-`098b948` Metal counter note), post-15m Metal restore to `098b948`, and prior 25/25 suite & 90s holdouts to `581210f`.

---

## Decision #9 — Bounded Performance Inspection: Underfilled Native Batches, Not GPU Slowness (PR #91 Comment `7880584518`, 2026-12-20)

### Question
Why did earlier `lenobox` CPU 120s runs (~1.8k/s) appear faster than 45s `cuda:0` (~434/s) and `m5` Metal (~712/s) runs? Those were nonmatched durations/histories/counters.

### Matched 15s Baseline (`4e970ed`, `seed=94001`, `v4_world_eg2.bin`, `P2b`/`H1b`, `ckpt=999s`)
| Host / Backend | `mf` / `bt` | Wall (s) | Batches | Realized `avgB` | `imagined+alt` | `act/s` | `prep_ms` | `dev_ms` | `lastB_ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `x299` `cpu` | 64 / 16 | 15.1 | 4,410 | 4.52* | 11,531 | **765.4** | 0.3060 | 0.0282 | 0.1183 |
| `x299` `cuda:0` | 64 / 16 | 15.5 | 4,298 | **2.72** | 11,706 | **755.1** | 0.3159 | 0.0625 | 0.0893 |
| `x299` `cpu` | 256 / 128 | 15.1 | 4,514 | 4.53* | 11,801 | **781.6** | 0.5764 | 0.0466 | 0.1367 |
| `x299` `cuda:0` | 256 / 128 | 15.5 | 4,446 | **2.78** | 12,377 | **796.0** | 1.3952 | 0.0666 | 0.1029 |
| `x299` `cuda:0` | 1024 / 512 | 15.4 | 4,597 | **2.58** | 11,874 | **768.6** | 0.6141 | 0.0665 | 0.1042 |
| `m5` `metal` | 64 / 16 | 15.0 | 3,844 | **2.90** | 11,164 | **741.9** | 0.2057 | 0.2360 | 0.8812 |
| `m5` `metal` | 256 / 128 | 15.1 | 3,191 | **2.27** | 7,255 | **481.5** | 0.0780 | 0.2432 | 0.9945 |

\* On CPU, `useful_candidates` counts submitted/evaluated candidates (incl. non-emitting/parked); on CUDA/Metal it counts emitted `primary+alt`. `imagined+alt / wall` (`act/s`) is the comparable metric across all backends.

### Root Cause
1. **CPU is not faster than CUDA or Metal in matched runs**: on the same `x299` host, `cpu` (`765–782 act/s`), `cuda:0` (`755–796 act/s`), and `m5` `metal` (`742 act/s` at 64/16) are all **workload-cadence bound at ~740–800 act/s**.
2. **Severe underfilling of native batches**: realized average batch size is **`2.27–2.90` items/batch** even when `batch_target` is raised to `128` or `512` (occupying ~3–4% of the RTX 3080 Ti's 80 SMs).
3. **Host preparation dominates kernel time on tiny batches**: `prep_ms` (`0.31–1.40 ms`) is 5×–21× higher than `dev_ms` (`0.06–0.07 ms`) at `avgB ~ 2.7`.

### Applied Low-Risk Optimizations & Retest (`x299`, same seed `94001`, 15s)
1. Cached `cudaMemGetInfo` at 1s cadence in `backends/cuda_backend.cu` (`finalize_slot`) instead of polling every batch.
2. Reused `InFlightBatch` vectors plus `due_idx_scratch_` and `ref_slabs_scratch_` in `runtime/continuum_engine.{hpp,cpp}` instead of reallocating/zeroing per batch.
- **Verification**: `v4_suite --gate p0` = **4/4 PASS** on both `x299` `cpu` and `cuda:0`.
- **Retest**: `cpu` `64/16` `710.4 act/s`, `256/128` `775.9 act/s`; `cuda:0` `64/16` `736.3 act/s`, `256/128` `736.5 act/s` (`prep_ms 1.40 -> 0.74 ms`), `1024/512` **`785.5 act/s`** (`ticks 21,279 -> 24,101`, `prep_ms 0.61 -> 0.49 ms`).
- **Honest verdict**: Low-risk host/driver churn is reduced, while end-to-end `act/s` remains flat at ~736–796 act/s because the true ceiling in this 15s EG2 profile is **underfilled native batch size (`avgB ~ 2.6`)**, not GPU compute. Physics-only S0 throughput remains `553k items/s` (`cuda:0`, `B=4096`) and `767k items/s` (`metal`, `B=4096`).

### Next-Step Candidates (Issue #92 scope, not implemented here)
- Larger multi-entity / multi-episode workloads that naturally sustain hundreds of concurrently active frontiers (`avgB >= 128`).
- Optional compact slab-hint batch ABI if H2D `PreparedContextItem` (`11,176 B`) dominates once natural `avgB` grows large.

---

## Decision #10 — V4 Developmental Campaign 01: Shared Telemetry, Richer EG2 World & Compact H2D/Staging (2026-12-22, PR #97)

### Context & Baseline (`main` `5445731`, merging PR #96 head `69de66f6`)
- `llama-server` (`qwen3` loaded on `127.0.0.1:8080`, PID `2300036`) occupied `~10.4 GiB` on `x299 cuda:0` (`1.49 GiB` free) and `~9.7 GiB` on `cuda:1` (`2.19 GiB` free). All Campaign 01 CUDA runs stayed untouched within strict dynamic VRAM leases (`cuda:0 <= 1.0 GiB`, `cuda:1 <= 1.5 GiB`).
- Baseline 60s `cuda:1` run on legacy 128-item `v4_world_eg2.bin` (`seed=70101`, silence `25..35s`): `obs=106`, `imagined=30,744`, `batches=6,989` (~4.4/batch), `P2=0.1478 < P0=0.1796 < P1=0.2969`, `clean=127`, `cold_recalls=0`, `g_internal=0`, `e0=0/66 wh`, `leaked=0`, `nonfinite=0`.
- 12TB HDD absent on `x299` (`lsblk`: `sda1` 954G `/mnt/data`, `nvme0n1p1` 938G `/mnt/work`, `nvme1n1` 238G `/`); detect-only policy honored.

### Decisions & Implemented Changes (Zero ABI Breakage — `common/v4_batch_abi.hpp` untouched)
1. **Richer 384-item EG2 Campaign 01 World (`world-a`, `62680ff`)**: Generated offline on `m5` via cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` (zero downloads, SHA256 `ac06446a5c196220eb06d88f1c1452d485418a2f415d8245adf2e1da768d8a6a`, verified identical across `x299`, `m5`, `lenobox`; `0..127` parity `min_cos=1.0, mean_cos=1.0`). Added `HIGH_FRICTION=2`, `REVERSE_GRAVITY=3`, disjoint `WorldSplit` pools (`train_dev=112, holdout_combo=68, holdout_episode=36, holdout_regime=32, holdout_xling=8`), and `configure_multi_track()` (`64/256/1024+` tracks). `v4_test_dev_world_c01`: **12/12 PASS**.
2. **Additive `BackendTelemetry` & Compact H2D/Staging (`gpu-d`, `f3049d0`, `3648af5`, `d76e610`)**: Stripped the unused 9,216 B (**82.5%**) inline fallback vectors from `PreparedContextItem` (`11,176 B`) into compact `< 2 KiB` items + lazy `inline_pool[]` across BOTH CUDA and Metal (zero atomics, 100% parity): **5.59× less transfer bytes (`45.78 → 8.19 MB`)**, **2.03–2.04× less VRAM/unified alloc**, **`cuda:0 B=4096`: 5.55× faster H2D / 2.77× total (`1.53M/s`)**, **`cuda:1 B=4096`: 5.52× faster H2D / 2.38× total (`1.00M/s`)**, **`m5 metal B=4096`: 1.20× total (`1.52M/s`)**. Fixed Metal `evaluated_candidates` (`0 → 48,456`) and Metal `d2h_ms` timer (`70,757ms` host poll lag → `0.998ms` pure copy-out memcpy).
3. **Hardened Semantic Organ & Controls (`organ-c`, `d2edf47`)**: Added `set_external_queries_enabled(bool)` silence gate (keeping internal episodic recall active), extended `_req_fingerprint` with scheduling envelope fields (PR #96 note), bounded diagnostics, and `--feedback-mode real|sham|disabled`. Live `qwen3` + `EG2MLXEncoder` verified end-to-end across `x299 ↔ m5` SSH tunnel.
4. **Longitudinal Observatory & Storage (`obs-e`, `30e53b4`)**: Expanded read-only API catalog `80 → 130` metrics, added `storage_tier` (12TB HDD absent), upgraded SSE summaries & Observatory React UI components, added `build_causal_trajectory_view`, and added mutex-guarded `CheckpointStore` failure/write-rate/retention accessors.
5. **Runtime Laws, Bug Fixes & Telemetry Wiring (`laws-b`, `2fefeb4`, `b8342d6`, `12426a2`, `67e3a49`, `bea1b02`, `83c8271`)**:
   - Fixed specialist regime acceptance (compare new regime against local `p0_val_cos_err * 1.15`, not another regime's incumbent) and `ROLLBACK_LAW` family inference/tracking.
   - Hoisted `GeometryProfile` pointer (`>1.1 GiB`/4s wasted memcpy removed), `publish_active_primed`, and empty warm/cold checks (`-20.8% host_prep`/item, `+20.4%` win_ips).
   - Fixed 256-track evidence queue burst overflow (`obs_evidence_q_` 256 → scale-aware cap up to 4096 + burst drain/deferral): `lane_drops: 769 → 0`, `p2_cos_error: 0.3884 → 0.2129`.
   - Bit-exact `LearnerRidge` optimization (`83c8271`): precomputed `X^T W X` / `X^T W Y` once across `kLamGrid[5]` instead of 5×, directly resolving the Wave 3A `445.9s` learner stall (`~4.4s/fit`).

---

## Decision #11 — Wave 3A–3D Root-Cause Diagnosis: CPU Ceiling, `P1` Multi-Track Scaling & Learner Burst Bias (2026-12-22)

### Key Empirical Findings
1. **GPU is `< 1%` of integrated wall time at all tested natural scales (`07efe85`)**: On 15s `x299 cuda:1` probes, `h2d+kern+d2h` was **`123.3ms (0.8%)`** at 64 tracks, **`78.2ms (0.5%)`** at 256 tracks, and **`38.7ms (0.26%)`** at 1024 tracks. End-to-end throughput is **76×–127× CPU-bound** by `host_prep` (`rdv_shortlist` 37.5%, `a1_a3` 22.1%, `h_proj` 16.1%, `a2_d1` 14.9%), `publish_index`, and learner-thread burst contention.
2. **Why `P1` exploded from `0.31` (legacy) to `0.70–0.89` (C01 multi-track)**: Already `0.793` at `t=30s` when `cold_recalls == 0`. `v4_eval_p1` scales candidate displacement `(y_i - z_i)` by `clamp(horizon_ms / cand_dt_ms, 0.25, 4.0)`. On multi-track C01 with staggered delays, cross-track/conflicting-regime neighbors with tiny `cand_dt_ms` amplify wrong displacements up to `4×`.
3. **Why Wave 3A 15m cumulative `P2` trailed `P0` (`0.257–0.269 > 0.200`)**: `59.3%` of all `clean` samples (`5,749/9,700`) landed in the first 30s before the learner caught up; after `t=30s`, `445.9s` of `learn_ms` starved the evidence queue (`53,097 lane_drops`), locking the cumulative mean at the untrained early value. Fixing `LearnerRidge` (`83c8271`) jumped `x299` `clean` from `9,700` (15m) to `13,943` (5m) and achieved **`P2=0.1859 < P0=0.1979 << P1=0.8208`** on `lenobox` `holdout_combo` (5m, `clean=20,400`).
4. **Honest same-host organ 3-way (`x299 cuda:1`, 5m, `seed=71101`)**: Aggregate 5m `P2` was flat (`0.2200` organ_on* / `0.2242` sham / `0.2211` organ_off), while **`g_internal_triggers = 9 / 25 / 0`** proved endogenous non-horizon inquiry occurred only with the organ pathway active. (Note: `organ_on` experienced an unplanned mid-run remote EOF after query #17 and absorbed 47 connection errors without crashing or hanging; healthy organ success rate was `81.2%–89.5%` across `val2m`, Wave 3A, Wave 3C, and Phase 4.)
5. **Live law ramp & rollback proven (`c01_p3c_organ_sham_5m`, `c01_long_cuda1`)**: `install_law` (`C1`, `CONTEXT`) → `ramp_law` (`target_prob=0.5`, requiring `law`+`family`+`profile_seq`) actually altered batches (`73 batches / 4,868 items` in Wave 3C; `28 batches / 1,820 items` in Phase 4a) and halted cleanly on `rollback_law` (`rollback_count=1`, `law_ramp_state="rolled_back"`).
6. **Observer overhead**: Matched 2m `x299 cuda:1` (`seed=71201`) yielded **`+0.13%` submitted** and **`+0.48%` committed** (within noise).

---

## Decision #12 — Phase 4 Longitudinal Lifetime, Checkpointing, Fork & Restore Continuity (2026-12-22, `e1cca05`)

- **Phase 4a (`c01_long_cuda1`, 35m, `RC=0`)**: `obs=300,806`, `comm=145,449`, `cold_recalls=108,178`, `slab_demotions=97`, `dormant_revivals=405`, `a3_bridges=16,384`, `d1_entries=1,228`, `fm_pred_err=0.0090`, `leaked=0`, `nonfinite=0`, `silence_obs=0`, `ext_dispatch_in_silence=0`, disk `5.7 MB` (`~0.24 GB/day`), `cuda:1` finished at `44.66°C`. Controlled 30s `semantic_organ` outage (`t=1050..1080s`) absorbed cleanly and recovered (`148q/137r/10 ref/0 to/137 APPLIED`, `g_internal=38`). Note: `--ckpt-out` is required for automatic `.v4c` writes (`checkpoint` control cleanly returned `checkpoint_failed` when omitted).
- **Phase 4b/4c (10m parent + 150s downtime + 2m fork + 10m restore onto `holdout_regime`, `RC=0`)**:
  - Live Observatory UI (`--observatory`): `UI_HTTP=200`, `SSE_BYTES=473,947` (`health`, `metrics_delta`, `microscope_sample`, `organ_event`, `snapshot`), `POST -> 405`.
  - Real `.v4c` checkpoint rotation: `ckpt_prev.v4c` (`110 MB`) + `ckpt_latest.v4c` (`107 MB`), SSD wear-budget skips logged honestly (`2` parent / `3` restore), **`ckpt_failure_count=0`**.
  - `vivarium fork --parent-id c01_ckpt_parent --child-id c01_ckpt_fork_check --use-latest` (SHA256 `9371b097...`) + `semantic_organ fork-state` (`v4_fork`) + 2m `fork_2m` (`holdout_combo`, `lt=723,867`) verified isolated lineage divergence.
  - Restored `c01_ckpt_parent` after `150s` downtime onto `holdout_regime` (`lt=597,763 → 1,353,879`, `sim_ms=779,502`, `d1=883 → 1,005`, `a3=16,384`, `regimes=8`, **`P2=0.1657 < P0=0.1871 < P1=0.2266`**, `clean=763`, `leaked=0`, `nonfinite=0`).
- **Final scoped regressions on exact HEAD `e1cca05162ffc8164a0d6b1dcb6dc590ac873a34`**: `v4_suite --gate all` **29/29 × 5 = 145/145 PASS** (`x299 cpu`, `cuda:1`, `cuda:0`, `m5 metal`, `lenobox cpu`), `v4_test_dev_world_c01` **12/12 PASS**, `v4_test_semantic_organ` **5/5 PASS**, `go test -race ./...` **PASS**, `py_microscope` **8/8 OK**, `py_organ` **OK (skipped=1)**.

---

## Decision #13 — PR #99 PI Review Closure: Findings #1–#5, Data Races & CUDA P1 Diagnosis (2026-12-22, PR #100 integrated)

### Context
Integrated PR #100 governing docs (`f700352` → `4bf2138`; no narrative/LLM appraisal code implemented in this round) and addressed all 5 PI review findings from PR #99 comment `#7975247765`. Compact reproducible evidence committed under `docs/campaign01_evidence/` (`run_manifests.json`, `summary_metrics.json`, `causal_traces_sample.md`, `gpu_scale_summary.json`; ~77 KB total).

### Fixes & Verified Evidence
1. **Finding #1 (P0 — Continuous learning after `SampleStore` saturation, `6d12c8a`):**
   - **Factual check on Phase 4a (`c01_long_cuda1`):** Confirmed — `learner_fits` plateaued at `125` (`p2_model_version=8`) at **`t=1,469.7s / 2,099.7s`**; **`+94,518` further observations and `+1,391` clean evaluations** arrived during the final 10.5 min with zero refits.
   - **Fix:** Added monotonic `SampleStore::accepted_count_` (never decremented on eviction; persisted in backward-compatible `V4AC` tail), `--sample-store-max N`, `--freeze-learning`, occupancy-bounded `delta = clamp(n/4, 8, 128)`, atomic `last_learn_accepted_` (`2280162`, persisted in `V4PI` trailer), and separate `learner_fits_accepted` / `learner_fits_rejected`.
   - **Verified live (`80cf608` R1):** `r1_parent` (`--sample-store-max 1024`) reached `count=1024, accepted=3,496, evictions=2,472, learner_fits=215 (36 acc / 179 rej)`; `r1_c_adapt` reached `accepted=6,233, evictions=5,209, fits=192 (111 acc / 81 rej)`.
2. **Finding #2 (P0 — Per-track contextual specialist identity, `6d12c8a`):**
   - Replaced global `native_regime_key_` multi-track coupling with bounded per-track `track_regime_key_` / `traj_regime_key_` (cap 4096, `regime_mu_`-guarded, persisted in `V4PI` trailer) + `TrackObsSnap::regime_key` strictly from public `MemberRole::CONTEXT` packets (unknown → `0` base fallback). Moved `model_bank_->route_for_regime(item_rk)` inside the per-frontier loop (`model_slot_idx` per item, zero GPU ABI rewrite), routed `finalize_inflight_batch` via `fb.recipes[bi].regime_key`, and updated `run_learner_fit()` to fit base + round-robin active regimes (`>= 12` samples). Separated `rolling_window_batches=1024` from `batch_size_whole_run_max`.
3. **Finding #3 (P0 — Explicit restore/fork holdout transition, `e2747b8` + `6d12c8a`):**
   - Added `DevWorld::apply_prospective_transition()`, `effective_split()`, `effective_num_tracks()`, and `split_name()`, plus engine `world_split_explicit`/`n_tracks_explicit` tracking. Default restore preserves exact saved split (`restore_transition_applied=false`). Explicit override drains pending old-world packets/actions, maintains monotone `release_seq_`, and expires pre-transition open commitments.
   - **Corrected claim:** Pre-fix Phase 4c (`restore_10m`) silently stayed on `train_dev` despite `--world-split holdout_regime` and is superseded by **R1 (`80cf608`)**:
     - `r1_a_no_ov`: `effective_world_split="train_dev"`, `transition_applied=false`, `drained=0`.
     - `r1_b_froz` (`--world-split holdout_regime --freeze-learning`): `effective_world_split="holdout_regime"`, `transition_applied=true`, `drained=109`, `release_seq=14163`, `learning_frozen=true`, **`P2=0.1847 < P0=0.1865 << P1=0.5846`** (`clean=3,988`, `nonfinite=0`).
     - `r1_c_adapt` (`--world-split holdout_regime`): `effective_world_split="holdout_regime"`, `transition_applied=true`, `learning_frozen=false`, `fits=192 (111/81)`, `P2=0.2205 > P0=0.1847` (`clean=985`, `nonfinite=0` — honest finding: frozen transfer beat early online adaptation under rapid shift at `sample_store_max=1024`).
4. **Finding #4 (P1 — Split fidelity & passive vs agent-selected action separation, `e2747b8`):**
   - Removed random non-zero `action_code` and `EpisodeKind::ACTION_CONDITIONED` from passive multi-track episodes (`nonzero_act=0, act_eff_role=0, act_cond_truths=0`; `apply_action()` is sole source of agent-selected actions).
   - Full all-role + `t1`/`t2` overlap audit in `v4_test_dev_world_c01` (**18/18 PASS `-Werror`**): `ENTITY` strictly disjoint (`ov=0/0/0/0`); compositional primitives (`SUPPORT`, `RELATION`, `CONTEXT` `112..114`, `MOTION`, `OCCLUDED`/`CONFIRM`/`CONTRADICT`, `DEPICTED`/`PHYSICAL`, `TARGET_T1`/`TARGET_T2`) explicitly disclosed as shared where applicable.
5. **Finding #5 (P1 — Rebuilt UI, wire refusal reasons, `specific_evidence_status`, unconfounded R2, concurrency fixes):**
   - **Observatory frontend (`830a765`):** `npm ci`, `tsc --noEmit`, `vitest run` (7/7), `vite build` → fresh `dist/assets/index-CkJvaE1S.js` verified live over HTTP (`batch_size_hist`, `batch_size_whole_run_max`, `law_ramp_batches_influenced`, `material_parents`, `unavailable_at_capture`); Go catalog `130 → 144` metrics (`go test -race`: PASS).
   - **Wire refusal reasons (`afe843b`, `c99c19d`):** Added backward-compatible optional trailing `str_u16(reason)` on non-OK `RESPONSE` frames (empty → `"unavailable"`). Verified live in R2 client `organ_events.jsonl`: `r2_organ_on` `{'insufficient_corpus_relevance': 8}`, `r2_organ_sham` `{'insufficient_corpus_relevance': 10, 'model_unknown': 2, 'sham_control_no_update': 30}` (0 `null`s).
   - **`specific_evidence` linkage (`830a765`, `fe89891`):** Passed `EvidenceView*` to both `try_capture` sites; added `lookup_for_act()`, `link_basis`, `specific_evidence_status`, and `summarize_specific_evidence_gaps()`. Across all 7 R1+R2 runs (`n=114`), `unavailable_at_capture: 114/114` (commitments resolve asynchronously after capture; zero fabricated links).
   - **Clean unconfounded R2 organ 3-way (`80cf608`, NO law ramp, seed `73001`, 2m each):** `P2` flat across arms (`r2_on=0.2077`, `r2_sham=0.2018`, `r2_off=0.2023`; `P0=0.2038–0.2049`), while `g_internal_triggers = 8 / 9 / 0` and silence gate held (`0` external dispatches in `60..80s`). Wave 3B/3C confounds explicitly disclosed.
   - **Concurrency & conditioning fixes caught during live R1:** `model_bank_mu_` + full `model_upload_q_` drain when `!inflight_.active` + `weights_all_finite_bounded()` (`3a4e1b0`), `sample_store_mu_` heap-UAF fix (`4006822`), `normalizer_std` floor `1e-5 → 1e-3` + `|w| <= 100.0f` (`5b7ac70`), atomic `last_learn_accepted_` (`2280162`), CUDA pinned slab-meta upload sync + P1 `block_all_finite_256` (`80cf608`). Note: one transient segfault occurred in `v4_suite cpu` on `02d9210` (10/10 subsequent repeats passed; `ulimit -c 0`); all 7 final `80cf608` R1+R2 runs completed `RC=0` with zero crashes.

### Remaining Honest Empirical Uncertainties
- Small residual `nonfinite_rejects` (`0.001%–0.009%` of items: `r1_parent=1, r1_a=1, r1_b=0, r1_c=0, r2_on=4, r2_sham=8, r2_off=1`) remained on CUDA inside `cuda_kernels.cuh:239` (`eval_p1_candidate_generic`) even after `block_all_finite_256` checks on both `block_gather_readonly` inputs; safely rejected with zero corruption (likely `block_decode_step` antipodal cancellation `||z + d|| < V4_NORM_EPS` or rare `eval_p1` lane arithmetic — follow-up diagnostic test recommended).
- Phase 4a (`35m`) is a **bounded developmental result**, not a full 1–3h longitudinal qualification.
- Phase timers (`host_prep_ms`, `publish_index_ms`, `learn_ms`, GPU timers) overlap across concurrent threads and must not be summed as exclusive wall-clock fractions.
- Multi-track `P1` displacement amplification (`0.53–0.90`) remains an open follow-up candidate law.

### Final Tested SHAs
- `02d9210b88e1320f62acae8257e4529950976899` (CPU/Metal/Go/Python): `v4_suite --gate all` **29/29 × 5 = 145/145 PASS**, `v4_test_c01_pi_fixes` **4/4 PASS**, `v4_test_dev_world_c01` **18/18 PASS**, `v4_test_semantic_organ` **6/6 PASS**, `go test -race` **PASS**, `py_microscope` **9/9 OK**, `py_organ` **10/10 OK (1 skipped)**.
- `80cf608` (CUDA-only follow-up touching only `backends/cuda_{kernels.cuh,backend.cu}`): `v4_suite --gate all` `cuda:1` **29/29**, `cuda:0` **29/29**, plus clean **R1 + R2** (all 7 runs `RC=0`, `leaked_rejected=0`, `silence_obs_ingested=0`).

---

## Decision #14 — Bounded PI Re-Review Closure (`#7979030962`, `a8c939c`)

### Context
Addressed the bounded PR #99 PI re-review on `ce3649c`: (1) P0 generation-consistent model publication, (2) P1 forecast score attribution, (3) zero-ABI `DecodeStatus` distinction, and (4) CPU ASan/UBSan + TSan diagnostic of the previously reported transient CPU segfault. All prior runs and `docs/campaign01_evidence/*` remain preserved untouched.

### Decisions & Implemented Fixes
1. **P0 — Generation-consistent model publication (`47c730c`):**
   - Learner (`run_learner_fit`) no longer mutates `model_bank_` or reads `rep_h1_`; it emits immutable candidate `ModelPackage`s (monotonic atomic `next_model_pkg_id_` / `next_h_version_`) to `model_upload_q_` with `pending_candidates_by_regime_`.
   - Added `ModelBankSnapshot` (exact `(ptr, package_id)` resident verification), non-mutating `preview_slot_for_regime()`, and `install_at_slot()` (evicting any other regime occupying the reused slot).
   - Engine-owned `publish_pending_models_if_idle()` uploads only at `!inflight_.active` (and on restore/`init()`) and publishes **only on `upload_model() == true`** (`model_upload_failures` otherwise).
   - Batch prep captures ONE immutable `ModelBankSnapshot` before the `due_idx` loop and pins per-item `model_pkgs`, `f1_bases`, and `has_f1_base` inside `InFlightBatch`. `finalize_inflight_batch()` never touches live `model_bank_`; `eval_frontier_native_shadow()` uses `snapshot_published_models()`.
2. **P1 — Forecast score attribution (`47c730c`):**
   - Renamed `EvidenceRecord::pad_ev` → `uint8_t is_shadow = 0` (exact byte layout/size preserved) and propagated `entry.commit.is_shadow` in `evidence_matcher.cpp`.
   - `finalize_inflight_batch()` decodes `bo.selected_cand_packed & 0xFFFFu`, never relabels a winning P1 alternative inside a P2 batch as P2, computes `selected_policy_cos_error` from clean `ev.is_shadow == 0` records separately from pure per-law `p0_cos_error`/`p1_cos_error`/`p2_cos_error`, uses pinned `fb.model_pkgs[bi]` + `fb.f1_bases[bi]` for P2 shadow evaluation, and increments `p2_forecast_unavailable` when no valid pinned P2 output exists.
   - Added adversarial Tests 3 (unconditional distinct slots + executed items), 5 (`RecordingBackend` P0 upload failure / eviction / in-flight pin), and 6 (forced P1 alt win in P2B batch + missing P2 model) in `apps/v4_test_c01_pi_fixes.cpp`.
3. **Zero-ABI `DecodeStatus` distinction (`039fcd0`):**
   - Added `DecodeStatus { OK, DEGENERATE_NORM, NONFINITE }` across `common/v4_math_hd.hpp`, `backends/cpu_backend.cpp`, `backends/cuda_kernels.cuh`, and `backends/metal_shader_src.hpp` (bool wrappers preserved). Finite-input antipodal cancellation rejects only that candidate without incrementing `nonfinite_rejects`; NaN/Inf contract unchanged.
4. **TSan root cause of transient CPU segfault & thread-safety fixes (`9c07f3b`):**
   - TSan on `ce3649c` caught the exact root cause: **`heap-use-after-free`** in `EvidenceMatcher::evidence_view()` / `rebuild_view()` (non-atomic `shared_ptr<const EvidenceView>` overwrite vs copy across `learn_worker_loop` and main thread), plus 7 related race families (`EvidenceMatcher::open_`, `DispositionStore`, `SampleStore`, `DeficitLaneAllocator`, `run_learner_fit`, and `learn_worker_loop`/`process_evidence_and_learn_step` calling full `metrics()` across `CheckpointStore`/`CpuBatchBackend`/`LawRegistry`).
   - Fixed with per-store mutexes (`EvidenceMatcher`, `DispositionStore`, `DeficitLaneAllocator`, `SampleStore`), atomic `current_lifetime_ms_`/`current_sim_ms_`/`pred_err_ema_`/`last_matched_err_`, and `learn_fit_mu_`.
   - On `a8c939c`: ASan+UBSan **0 errors** across all diagnostics; TSan **0 UAF** (`v4_test_decode_status` 0 warnings, `continuum_v4_run` restore 10s 0 warnings, `v4_test_c01_pi_fixes` 0 warnings, `v4_suite` 29/29 ×2 down from 360/53 to 2/3 solely at test-only `v4_verify_p0_closure.cpp:249`). Remaining note: periodic async `ckpt_worker_loop` vs `step()` (`--ckpt-interval-sec 5`) on the 10s parent run logged 9 non-UAF snapshot warnings (`continuum_engine_learn.cpp:668,676`, `A3BridgeStore::nominate`, `DevWorld::emit_due_scheduled`, `LawRegistry::snapshot_all`).

### Verification (`a8c939c`)
- **Cross-backend `v4_suite --gate all`:** **145/145 PASS** (`x299 cpu` 29/29, `x299 cuda:1` 29/29 [after 1 transient `assay_p0c` miss in initial run], `x299 cuda:0` 29/29, `m5 metal` 29/29, `lenobox cpu` 29/29).
- **Focused suites:** `v4_test_c01_pi_fixes` **6/6 PASS** (`x299`), `v4_test_decode_status` **PASS** (math + `x299` cpu/`cuda:1`/`cuda:0` + `m5` cpu + `lenobox` cpu), `v4_test_telemetry_parity` **7/7 PASS**, `v4_test_dev_world_c01` **18/18 PASS**, `v4_test_semantic_organ` **6/6 PASS**.
- **Live P2b+H1b CUDA smoke (`pi_rereview_smoke_p2b`, `x299 cuda:1`, `seed=75101`, `sample_store_max=1024`, `--ckpt-burst-mb 512`):**
  - `parent` (45s, `train_dev`): `pub_gen=35, upload_fail=0, sel_p2=4,033, sel_p1_alt=1,748, p2_unavail=28, P0=0.2078, P1=0.7195, P2=0.1530, selected_policy=0.2434, nonfin=1, leaked=0`.
  - `frozen` (30s, `holdout_regime`): `pub_gen=8, upload_fail=0, sel_p2=1,729, sel_p1_alt=1,482, p2_unavail=0, P0=0.1857, P1=0.5994, P2=0.1877, selected_policy=0.1964, nonfin=0, leaked=0`.
  - `adapt` (45s, `holdout_regime`): `pub_gen=59, upload_fail=0, sel_p2=2,792, sel_p1_alt=1,946, p2_unavail=0, P0=0.1902, P1=0.2702, P2=0.2277, selected_policy=0.2223, nonfin=0, leaked=0`.
- **Epistemic wording caveats:** Earlier frozen 1m vs adaptive 2m holdout comparison is **suggestive only** (unmatched durations/denominators); sparse 2m real/sham/off organ comparison demonstrates **no positive organ accuracy benefit**. Pre-`47c730c` `prospective_p2_cos_error` values reflect selected P2-batch winners including P1 alternatives.

---

## Decision #15 — Final Periodic-Checkpoint Thread-Safety Fix (`#7981025330`)

### Context
Final PI review on `5da8e37` accepted all publication, attribution, `DecodeStatus`, and `EvidenceMatcher` UAF fixes, leaving one bounded merge-safety requirement: eliminate data races in production periodic checkpointing (`ckpt_worker_loop` vs `step()`, `last_ckpt_ms_`, and `CheckpointStore` metadata/credits) without removing async disk writing or altering V4 behavior.

### Fix
- **`runtime/checkpoint_store.{hpp,cpp}`:** Guarded metadata/credits (`ckpt_count_`, `bytes_written_`, `last_gen_`, `budget_rejected_`, `last_save_wall_ms_`, `first_save_wall_ms_`, `credits_bytes_`, `last_credit_ms_`) with `meta_mu_` (never held across `serialize()`, directory rotation, or atomic file IO); added `available_write_credits_locked()`.
- **`runtime/continuum_engine.{hpp,cpp,learn.cpp}`:**
  - Owner-thread `capture_checkpoint_payload()` builds an immutable `std::shared_ptr<const CheckpointPayload>` (never called on `ckpt_thread_`; removed dead duplicate `traj_hist_->serialize_state` call).
  - Single-writer `persist_checkpoint_payload()` serializes `ckpt_store_->save()` and `fork_lineage()`'s `fork_from()` under `ckpt_write_mu_` with zero engine locks held across disk IO.
  - `enqueue_checkpoint_async()` skips redundant capture while `!force && (ckpt_in_flight_ || ckpt_pending_payload_)`.
  - `save_checkpoint()` drops any older unstarted `ckpt_pending_payload_` before capturing/persisting and keeps `last_ckpt_ms_` owner-thread-exclusive.

### Verification
- **TSan periodic-checkpoint parent (`14s`, `ckpt_interval_sec=5`, `ckpt_burst_mb=512`, `train_dev`):** `RC=0`, **`ckpt_count=2`** (`ckpt_latest.v4c` 16M + `ckpt_prev.v4c` 7.2M, `23,326,993` B, `skipped=0`, `failures=0`), **`0` TSan warnings**.
- **TSan periodic-checkpoint restore (`10s`, `ckpt_interval_sec=5`, `ckpt_burst_mb=512`, `holdout_regime`):** `restore_transition_applied=true`, **`ckpt_count=2`** (`ckpt_latest.v4c` 19M + `ckpt_prev.v4c` 15M, `35,258,587` B, `skipped=0`, `failures=0`), **`0` checkpoint TSan warnings** (3 unrelated pre-existing `telemetry_json()` reads of `cos_err_count_`/`p1_err_cnt_`/`p2_err_cnt_` outside `stats_mu_` disclosed honestly and left out of scope).
- **Focused `-O2` regressions:** `v4_test_c01_pi_fixes` **6/6 PASS**, `v4_test_telemetry_parity` **7/7 PASS**, `v4_suite --gate all --backend cpu` **29/29 PASS**, `v4_suite --gate all --backend cuda --device 1` **29/29 PASS**.
























