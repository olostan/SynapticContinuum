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
