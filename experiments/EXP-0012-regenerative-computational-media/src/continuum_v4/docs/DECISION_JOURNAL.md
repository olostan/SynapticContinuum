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

