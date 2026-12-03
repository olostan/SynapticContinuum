# EXP-0009 (C³-F) — WP-01 Metal-Native GPU & CPU Parity Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN`  
**Target Host (Verified Read-Only 2026-12-03):** Apple M5 Pro (`applegpu_g17s`, 20 GPU cores, 18 CPU cores), 64 GiB unified memory (`max_recommended_working_set_size` = 51.8 GiB, `max_buffer_length` = 38.9 GiB), Metal 4, macOS 27.2.1 (Build 26B131).

---

## 1. Environment Discovery & Toolchain Architecture

### 1.1 Critical Read-Only Discovery

Read-only inspection of the target host revealed:
- **Present:** `/usr/bin/clang++` (Apple clang 21.0.0, `arm64-apple-darwin27.2.0`), `Metal.framework` headers in `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers`, and `.venv` with `mlx.core 0.32.4` on `Device(gpu, 0)`.
- **Absent:** `xcrun --sdk macosx metal` fails (`missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain`). Because WP-01 forbids machine/OS modifications, offline `.metal -> .metallib` compilation **cannot** be assumed.

### 1.2 Chosen Build Architecture: Pure Objective-C++ + Runtime MSL + C++20 CPU Reference

- **Build command (future execution phase, zero external dependencies):**
  ```bash
  clang++ -std=c++20 -O3 -fno-fast-math -ObjC++ \
    -framework Metal -framework Foundation \
    src/c3f_main.mm src/cpu_ref.cpp -o build/c3f_sim
  ```
- **Runtime MSL Compilation:** Load `.metal` kernel source string at startup and compile via `[device newLibraryWithSource:source options:opts error:&err]` using `Metal.framework` (requires zero offline `MetalToolchain` download).
- **Why Objective-C++ + `Metal.framework` over MLX `mx.fast.metal_kernel` for Simulation:**
  - MLX is ideal for the decoupled Python K2 LLM extraction pilot ([WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md)).
  - For high-frequency C³-F simulation, `mx.fast.metal_kernel` routes through MLX's lazy graph evaluator and Python/nanobind overhead, obscures `MTLResourceStorageModePrivate` vs async blit staging, and complicates strict 50–150 ms `MTLCommandBuffer` watchdog chunking.
- **Exact `MTLCompileOptions` (Pinned & Hashed):**
  - `opts.mathMode = MTLMathModeSafe;`
  - `opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;` (no fast-math default!)
  - `opts.languageVersion = MTLLanguageVersion3_2;` (or `4_0` logged at discovery)
  - `opts.preprocessorMacros`: `@{@"TILE_CELLS": @(tile), @"TAPE_BYTES": @64, @"ACT_DIM": @16, @"ENABLE_TELEMETRY": @(telem)}`
  - Record SHA-256 of preprocessed MSL source, `MTLCompileOptions`, compiled binary, and `MTLDevice` properties (`maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, `maxThreadgroupMemoryLength`) in every run manifest.
- **Shared C++20 / MSL Headers:** Put all state structs (`SimParams`, `CellMetaF3`, `RegionMembership`) in `src/c3f_shared_types.h` guarded by `#ifdef __METAL_VERSION__`, with CPU `static_assert` checks on `sizeof`, `alignof`, and `offsetof`.

---

## 2. Physical Memory Layout & Scheduling

All hot simulation buffers live in `MTLResourceStorageModePrivate` (GPU-private). Sparse telemetry ring buffers and checkpoint staging buffers use `MTLResourceStorageModeShared`.

### 2.1 Coalesced SoA Layouts

- **F1 (64-Byte BFF Tapes — 64 B/cell):**
  - `buf_tapes`: `uint32_t[16 * N_CELLS]` laid out SoA-by-word (`tape_words[w * N_CELLS + cell_id]`) so 32 SIMD lanes loading word `w` hit contiguous 128-byte cache lines.
  - `buf_prov` (read-only telemetry, optional): `struct F1Prov { uint64_t lineage_id; uint64_t parent_id; uint32_t birth_epoch; uint32_t edit_count; }` (24 B/cell, never read by VM).
- **F3 (Operator Chemistry — 224 B/cell hot + 32 B cold Base C):**
  - `buf_ops`: `uint32_t[16 * N_CELLS]` (64 B/cell, SoA-by-slot; packed `op_id:3 | src:4 | dst:4 | param_idx:8 | gain_q:8 | gate:5`).
  - `buf_act`: `float[16 * N_CELLS]` (64 B/cell, SoA-by-channel).
  - `buf_params`: `float[16 * N_CELLS]` (64 B/cell, SoA-by-channel).
  - `buf_meta`: `CellMetaF3[N_CELLS]` (32 B/cell, 16-byte aligned).
  - `buf_outbox`: `float[4 * 16 * N_CELLS]` (256 B/cell scratch for deterministic `(N,E,S,W)` additive signal reduction).
  - `buf_region`: `RegionMembership[N_CELLS]` (32 B/cell, static Base C overlap table).
  - `buf_coeff_bank`: `constant` / `device const float*` (2.625–64 KiB read-only bank for `PROJ_LR`).

### 2.2 Race-Free Disjoint Scheduling & Tile Ownership

- **Well-Mixed F1 (`F1-WM`):** 4-round 32-bit Feistel cycle-walking bijection $\pi_e(x)$ over $\{0, \dots, N-1\}$ keyed by `(seed_lo ^ epoch, seed_hi)`. Maps `pair_id` $\in [0, N/2) \mapsto (\pi_e(2\,\text{pair\_id}), \pi_e(2\,\text{pair\_id}+1))$ in $O(1)$ per thread with **zero shuffle buffer** and **100% CPU/GPU bit-identical disjoint pairs**.
- **Spatial 2D Grid (`F1-SP`, `F3-ACT`):** Toroidal $W \times H$ grid ($W, H$ even, primary $256 \times 256 = 65{,}536$).
  - **Von Neumann (4 phases):** Even-X-Right, Odd-X-Right, Even-Y-Down, Odd-Y-Down.
  - **Moore (8 phases):** +4 diagonal checkerboard phases.
  - Phase order is permuted each epoch by Philox `(seed, epoch, 0xFFFF)` to prevent directional anisotropy.
  - Every pair in a phase is **strictly vertex-disjoint**: zero locks, zero write races, zero cross-threadgroup spin barriers.
- **Halos & Logical Region Overlap (Base C):**
  - Interior pairs may stage in `threadgroup` memory (candidate `TILE_CELLS` $\in \{64, 128, 256\}$ = 4/8/16 KiB for F1, benchmarked in preflight); cross-tile boundary pairs run in the same global color-phase kernel between `MTLComputeCommandEncoder` dispatches.
  - Logical regions `q_ir` may span tile boundaries; physical cells retain **one authoritative owner**. Track A fixture `A4_DISJOINT_WRITE_RACE` verifies bit-identical outputs under shifted tile origins and varying `TILE_CELLS`.

---

## 3. Race-Free MSL Kernel Pseudocode

### 3.1 Counter-Based Deterministic RNG (Philox-4x32-10)

Identical in C++20 (using `__uint128_t` for `mulhi`) and MSL (`mulhi`):

```metal
inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
  const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
  const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    uint32_t hi0 = mulhi(M0, ctr.x), lo0 = M0 * ctr.x;
    uint32_t hi1 = mulhi(M1, ctr.z), lo1 = M1 * ctr.z;
    ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += W0; key.y += W1;
  }
  return ctr;
}
```

### 3.2 F1 BFF Pair-Encounter Kernel (1 Thread per Disjoint Pair)

```metal
inline uint32_t feistel_perm(uint32_t x, uint32_t N, uint2 key) {
  uint32_t bits = 32 - clz(N - 1);
  uint32_t half_b = (bits + 1) >> 1;
  uint32_t mask = (1u << half_b) - 1u;
  do {
    uint32_t L = x >> half_b, R = x & mask;
    for (int r = 0; r < 4; ++r) {
      uint32_t F = ((R * 0x9E3779B9u) ^ (key.x + uint(r) * 0x7F4A7C15u) ^ (key.y >> r)) & mask;
      uint32_t nextR = L ^ F; L = R; R = nextR;
    }
    x = (L << half_b) | R;
  } while (x >= N);
  return x;
}

kernel void f1_bff_pair_kernel(
    device uint32_t* tape_words [[buffer(0)]],      // [16 * N_CELLS]
    device atomic_uint* telemetry [[buffer(1)]],    // [8]: ops, edits, erases, copies, fuel_hits, ...
    constant SimParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.N_CELLS / 2) return;
  uint2 fkey = uint2(p.seed_lo ^ p.epoch, p.seed_hi);
  uint c0 = p.is_spatial ? spatial_pair_a(tid, p) : feistel_perm(2 * tid, p.N_CELLS, fkey);
  uint c1 = p.is_spatial ? spatial_pair_b(tid, p) : feistel_perm(2 * tid + 1, p.N_CELLS, fkey);

  uint8_t tape[128];
  for (uint w = 0; w < 16; ++w) {
    uint32_t v0 = tape_words[w * p.N_CELLS + c0];
    uint32_t v1 = tape_words[w * p.N_CELLS + c1];
    *(thread uint32_t*)(tape + w * 4)      = v0;
    *(thread uint32_t*)(tape + 64 + w * 4) = v1;
  }

  // Exact Philox pre-execution mutation (p_mut = 0 or 1/4096)
  if (p.mut_thresh > 0u) {
    mutate_128_philox(tape, uint2(p.seed_lo, p.seed_hi), p.epoch, tid, p.mut_thresh);
  }

  int h0 = p.use_init_heads ? (tape[0] & 127) : 0;
  int h1 = p.use_init_heads ? (tape[1] & 127) : 0;
  int pc = p.use_init_heads ? 2 : 0;
  uint active_ops = 0u, copy_ops = 0u, step = 0u;

  for (; step < p.fuel && pc >= 0 && pc < 128; ++step) {
    h0 &= 127; h1 &= 127;
    uint8_t op = tape[pc];
    // Canonical cubff@f212e849 switch ([]+-.,<>{}) with bracket nesting scan
    pc = step_bff_exact(tape, pc, h0, h1, active_ops, copy_ops);
    if (pc < 0) { step++; break; }
    pc++;
  }

  for (uint w = 0; w < 16; ++w) {
    tape_words[w * p.N_CELLS + c0] = *(thread uint32_t*)(tape + w * 4);
    tape_words[w * p.N_CELLS + c1] = *(thread uint32_t*)(tape + 64 + w * 4);
  }

#if ENABLE_TELEMETRY
  uint s_ops = simd_sum(active_ops);
  uint s_fuel = simd_sum(uint(step >= p.fuel));
  if (simd_is_first()) {
    if (s_ops)  atomic_fetch_add_explicit(&telemetry[0], s_ops,  memory_order_relaxed);
    if (s_fuel) atomic_fetch_add_explicit(&telemetry[4], s_fuel, memory_order_relaxed);
  }
#endif
}
```

### 3.3 F3 Bounded Operator-Chemistry Kernel (Disjoint Phase + Deterministic Reduction)

```metal
kernel void f3_pair_phase_kernel(
    device float* act [[buffer(0)]],             // [16 * N_CELLS]
    device CellMetaF3* meta [[buffer(1)]],       // [N_CELLS]
    device uint32_t* ops [[buffer(2)]],          // [16 * N_CELLS]
    device float* params [[buffer(3)]],          // [16 * N_CELLS]
    device const float* coeff_bank [[buffer(4)]],
    device float* outbox [[buffer(5)]],          // [4 * 16 * N_CELLS]
    device atomic_uint* telemetry [[buffer(6)]],
    constant SimParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  uint c0, c1; uint8_t d01, d10;
  if (!get_disjoint_pair_2d(tid, p.color_phase, p.W, p.H, c0, c1, d01, d10)) return;

  float a0[16], a1[16], a0_snap[16], a1_snap[16];
  for (uint d = 0; d < 16; ++d) {
    a0[d] = a0_snap[d] = act[d * p.N_CELLS + c0];
    a1[d] = a1_snap[d] = act[d * p.N_CELLS + c1];
  }
  float r0 = meta[c0].resource, r1 = meta[c1].resource;
  float emit0[16] = {0}, emit1[16] = {0};
  uint clips = 0u, nans = 0u, writes = 0u;

  // Symmetric snapshot evaluation: c0 reads a1_snap; c1 reads a0_snap.
  // Each WRITE_BLOCK4 deducts 4*c_w from caller's r and copies 4 contiguous slots P_dst[4b..4b+3] = P_src[4b..4b+3].
  eval_f3_cell(c0, c1, a0, a1_snap, r0, ops, params, coeff_bank, emit0, p, clips, nans, writes);
  eval_f3_cell(c1, c0, a1, a0_snap, r1, ops, params, coeff_bank, emit1, p, clips, nans, writes);

  meta[c0].resource = r0;
  meta[c1].resource = r1;
  for (uint d = 0; d < 16; ++d) {
    act[d * p.N_CELLS + c0] = clamp_finite(a0[d], -p.act_bound, p.act_bound, clips, nans);
    act[d * p.N_CELLS + c1] = clamp_finite(a1[d], -p.act_bound, p.act_bound, clips, nans);
    outbox[(d01 * 16 + d) * p.N_CELLS + c1] = emit0[d];
    outbox[(d10 * 16 + d) * p.N_CELLS + c0] = emit1[d];
  }
#if ENABLE_TELEMETRY
  uint sc = simd_sum(clips), sn = simd_sum(nans), sw = simd_sum(writes);
  if (simd_is_first()) {
    if (sc) atomic_fetch_add_explicit(&telemetry[0], sc, memory_order_relaxed);
    if (sn) atomic_fetch_add_explicit(&telemetry[1], sn, memory_order_relaxed);
    if (sw) atomic_fetch_add_explicit(&telemetry[2], sw, memory_order_relaxed);
  }
#endif
}

// Phase 2 kernel: owner i reduces outbox[N, E, S, W] in fixed canonical order + applies
// exact baseline inflow I_0 and dissipation gamma_r*r_i (100% deterministic FP32 sum).
```

---

## 4. CPU Parity, Telemetry, Watchdog Chunking & Atomic Checkpointing

1. **Discrete Bit-Parity (F1):** `CPU-parallel` (identical Feistel/color-phase matching + Philox RNG) vs `Metal-F1` must match **100% bit-for-bit** across all $N$ tapes for $10^3$ epochs in Track A (`A1`, `A2`, `A4`). Separately, `CPU-sequential (cubff)` vs `CPU-parallel` is calibrated in preflight to quantify law divergence.
2. **FP32/FP64 Parity (F3):** 3-way Track A check (`CPU-FP64` vs `CPU-FP32` vs `Metal-FP32` with `MTLMathModeSafe`). Short deterministic fixtures (`10^4` steps) must match within $\le 10^{-5}$ max absolute error on $r_i$ and $a_i$; long chaotic trajectories verified via seed-matched ensemble distributions (Mann-Whitney U / KS test on $r_i$, $\|a_i\|_2$, functional fingerprint rank).
3. **Monitor-On/Off Parity (`A7`):** Telemetry kernels are strictly read-only and never consume simulation RNG. Assert bit-identical final state between `ENABLE_TELEMETRY=0` and `ENABLE_TELEMETRY=1`.
4. **Watchdog-Safe Chunking:** Dispatch `epochs_per_cmdbuf` tuned in preflight to **50–150 ms/commit**, max 2 in-flight command buffers via `dispatch_semaphore_t`, checking `MTLCommandBufferStatusError` after every commit to avoid macOS GPU watchdog kills.
5. **Atomic Checkpointing:** At chunk boundary, blit `StorageModePrivate -> StorageModeShared`, write `state.tmp` + `manifest.tmp` (source/MSL/binary/config/buffer SHA-256, `epoch`, `root_seed`, `MTLCompileOptions`), `fsync()`, atomic `rename()`. Track A `A7` verifies bit-exact restart across separate OS processes.

---

## 5. Reasoned Pre-Profile Memory & Throughput Estimates (UNVERIFIED)

> [!NOTE]
> All throughput numbers below are **reasoned pre-profile engineering estimates**, NOT measured results. Actual Track B quotas will be calibrated from the $\le 10$-minute preflight profiling phase.

| Substrate | State/Cell | `N = 65,536` (`256×256`) | `N = 1,048,576` (`1024×1024`) | Est. M5 Pro GPU Throughput (`N=1M`) | Primary Bottleneck |
|---|---:|---:|---:|---|---|
| **F1 (Inert soup)** | 64 B | 4.0 MiB | 64 MiB | ~250M–1B encounters/s (~0.5–2 ms/epoch) | Global memory bandwidth |
| **F1 (Active replicators)** | 64 B | 4.0 MiB | 64 MiB | ~12M–50M encounters/s (~10–40 ms/epoch) | **SIMD `[`/`]` divergence** (~3–15% lane eff.) |
| **F3 (Bounded 16-op)** | 224 B (+256 B outbox) | 30.0 MiB | 480 MiB | ~200M–500M cell-updates/s (~2–5 ms/epoch) | Memory bandwidth (branchless, high SIMD eff.) |

---

## 6. Independent Challenge to `METAL.md` & Explicit CPU/GPU Crossover Rule

1. **BFF `[`/`]` Divergence Trap:** In a 32-wide Apple GPU SIMD group, a single pair looping to `fuel=8192` stalls 31 lanes that halted at step ~50 (**3.1% SIMD utilization**). Meanwhile, 12–18 M5 Pro CPU cores run independent 128-byte pairs in L1 cache with branch prediction and zero cross-pair stall.
2. **Small-$N$ Starvation:** At `N = 1,024` (512 pairs = 16 SIMD groups < 20 GPU cores), GPU dispatch overhead makes Metal slower than 1 CPU core. Multi-world batching (`B` worlds) fills cores but does not accelerate single-world spatial depth.
3. **Mandatory Preflight Crossover Rule (10-min preflight):**
   - Sweep $N \in \{1024, 16384, 65536, 131072, 1048576\}$ and `TILE_CELLS` $\in \{64, 128, 256\}$ on 3 warm regimes (inert F1, seeded-replicator F1, active F3) vs 12-core C++20 CPU.
   - **Use C++20 CPU** if $N \le 16{,}384$ (single world), OR exact sequential `cubff` law is required, OR `CPU_encounters/s >= 0.8 * GPU_encounters/s`.
   - **Use Metal GPU** if $N \ge 65{,}536$ (or batched $B \cdot N \ge 131{,}072$) **AND** sustained Metal encounters/s $\ge 3\times$ 12-core CPU at matched law/precision.
