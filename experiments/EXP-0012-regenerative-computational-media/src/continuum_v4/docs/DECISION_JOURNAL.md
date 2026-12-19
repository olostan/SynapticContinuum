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





