# EXP-0009 (C³-F) — WP-01 Metal-Native GPU & CPU Parity Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 2 — Addressing PI Review R1, R2, R3)`  
**Target Host (Verified Read-Only 2026-12-03):** Apple M5 Pro (`applegpu_g17s`, 20 GPU cores, 18 CPU cores), 64 GiB unified memory (`max_recommended_working_set_size` = 51.8 GiB, `max_buffer_length` = 38.9 GiB), Metal 4, macOS 27.2.1 (Build 26B131).

---

## 1. Toolchain & Runtime MSL Architecture

- **Read-Only Discovery:** `clang++ 21.0.0`, `Metal.framework` headers, and `.venv` (`mlx.core 0.32.4`) are present; offline `xcrun metal` is absent (`MetalToolchain` not installed). Zero machine modifications are permitted.
- **Build Architecture:** Pure Objective-C++ (`clang++ -std=c++20 -O3 -fno-fast-math -ObjC++ -framework Metal -framework Foundation`) compiling MSL at runtime via `[device newLibraryWithSource:source options:opts error:&err]` with:
  - `opts.mathMode = MTLMathModeSafe;`
  - `opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;`
  - Explicit `opts.languageVersion` (logged at discovery), plus SHA-256 of preprocessed MSL, `MTLCompileOptions`, binary, and `MTLDevice` limits in every run manifest.
- **Verified Host/Device ABI (`src/c3f_shared_types.h`):** Every shared struct (`alignas(16) SimParams`, `alignas(16) CellMetaF3`, `alignas(16) RegionMembership`, `alignas(16) F1Prov`) is verified by C++20 `static_assert` on `sizeof`, `alignof`, and `offsetof` for every field.
- **FP16 Operator Bank ABI (`coeff_bank`):** Stored on disk as exact `304 B/op` (`U: 64 half`, `V: 64 half`, `b: 16 half`, `meta: 16 B` = `2,432 B` for 8 ops), decoded deterministically (`half -> float`) into `device const float*` at load time (or read via `device const half*` with identical IEEE-754 half-to-float conversion on CPU and Metal).

---

## 2. Physical Memory Layout, Exact Upstream Matching & Traffic Bounds

### 2.1 Memory Footprint (Corrected per R3 — Direct Pair Commit Eliminates Outbox)

- **F1 (`64 B/cell` hot + `24 B/cell` optional provenance):**
  - `buf_tapes`: `uint8_t[64 * N_CELLS]` or `uint32_t[16 * N_CELLS]` SoA-by-word (`4.0 MiB` at `N=65,536`; `8.0 MiB` at `N=131,072`; `64 MiB` at `N=1M`).
  - `buf_shuf_idx`: `uint32_t[N_CELLS]` (`256 KiB` at `65,536`) for **exact upstream `cubff` Fisher-Yates matching** uploaded via `MTLResourceStorageModeShared` ring buffer (double-buffered CPU shuffle overlaps GPU execution!).
  - *Coalescing honesty (R3):* Random Fisher-Yates or Feistel pair indices produce **non-coalesced** scattered global reads/writes even under SoA; SoA helps spatial checkerboard phases, whereas well-mixed F1 is scatter/gather bound.
- **F3 (`256 B/cell` total = `64` act + `64` ops + `64` params + `32` `CellMetaF3` + `32` cold `RegionMembership`):**
  - Because disjoint pair phases use **direct pair commit** (R2), the `256 B/cell` outbox is eliminated in WP-01!
  - Total F3 footprint: **`16.0 MiB`** at `N=65,536`, **`256 MiB`** at `N=1M` (excluding tiny `2.375 KiB` bank and staging buffers).
  - Lower-bound memory traffic per encounter-epoch (read + write of `224 B/cell` hot state): `448 B/cell × 65,536 = 29.4 MB/epoch` (at `N=1M`: `448 MB/epoch`).

### 2.2 Domain-Separated Counter RNG & Exact Upstream `SplitMix64`

- **Upstream `D1_F1_CUBFF_REF`:** Uses exact `SplitMix64` matching `cubff@f212e849` (`common_language.h:150, 174, 421`) so pair-level and multi-epoch golden fixtures match upstream bit-for-bit.
- **Derivative Arms (`D2_F1_SP`, `D4_F3_ACT`, `B1–B4`):** Use domain-separated full-width **Philox-4x32-10** with `uint4 ctr = (epoch_lo, epoch_hi_or_phase, pair_id, (purpose << 16) | byte_or_op)` (zero 32-bit wrap; distinct `purpose` IDs for init, mutation, phase permutation, migration, `MUTATE_PARAM`, and diagnostic sampling).

---

## 3. Race-Free MSL Kernel Pseudocode (R2 & R3 Corrected)

### 3.1 F1 Upstream-Exact Pair Kernel (Safe Aligned Pack/Unpack, No UB Casts)

```metal
kernel void f1_bff_pair_kernel(
    device uint32_t* tape_words [[buffer(0)]],       // [16 * N_CELLS] SoA-by-word
    device const uint32_t* shuf_idx [[buffer(1)]],   // [N_CELLS] upstream Fisher-Yates pairs
    device atomic_uint* chunk_telem [[buffer(2)]],   // Bounded per-chunk counters (host reduces to uint64)
    constant SimParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= p.num_pairs) return;
  uint c0 = p.is_spatial ? spatial_pair_a(tid, p) : shuf_idx[2 * tid];
  uint c1 = p.is_spatial ? spatial_pair_b(tid, p) : shuf_idx[2 * tid + 1];

  // Explicit byte unpack (zero byte-pointer aliasing UB)
  uint8_t tape[128];
  for (uint w = 0; w < 16; ++w) {
    uint32_t v0 = tape_words[w * p.N_CELLS + c0];
    uint32_t v1 = tape_words[w * p.N_CELLS + c1];
    tape[w*4 + 0] = v0 & 0xFFu;        tape[w*4 + 1] = (v0 >> 8) & 0xFFu;
    tape[w*4 + 2] = (v0 >> 16) & 0xFFu; tape[w*4 + 3] = (v0 >> 24) & 0xFFu;
    tape[64 + w*4 + 0] = v1 & 0xFFu;        tape[64 + w*4 + 1] = (v1 >> 8) & 0xFFu;
    tape[64 + w*4 + 2] = (v1 >> 16) & 0xFFu; tape[64 + w*4 + 3] = (v1 >> 24) & 0xFFu;
  }

  // Exact SplitMix64 (cubff ref) or Philox (spatial derivative) pre-execution mutation
  if (p.mut_thresh > 0u) mutate_128(tape, p, tid);

  int h0 = p.use_init_heads ? (tape[0] & 127) : 0;
  int h1 = p.use_init_heads ? (tape[1] & 127) : 0;
  int pc = p.use_init_heads ? 2 : 0;
  uint total_steps = 0u, active_ops = 0u, bracket_scans = 0u;
  for (; total_steps < p.fuel && pc >= 0 && pc < 128; ++total_steps) {
    h0 &= 127; h1 &= 127;
    pc = step_bff_exact(tape, pc, h0, h1, active_ops, bracket_scans);
    if (pc < 0) { total_steps++; break; }
    pc++;
  }

  for (uint w = 0; w < 16; ++w) {
    tape_words[w * p.N_CELLS + c0] = uint32_t(tape[w*4]) | (uint32_t(tape[w*4+1]) << 8)
                                   | (uint32_t(tape[w*4+2]) << 16) | (uint32_t(tape[w*4+3]) << 24);
    tape_words[w * p.N_CELLS + c1] = uint32_t(tape[64+w*4]) | (uint32_t(tape[64+w*4+1]) << 8)
                                   | (uint32_t(tape[64+w*4+2]) << 16) | (uint32_t(tape[64+w*4+3]) << 24);
  }
#if ENABLE_TELEMETRY
  // Bounded per-chunk SIMD sum; host zeroes chunk_telem and accumulates into uint64_t every chunk (zero 32-bit wrap)
  uint s_ops = simd_sum(active_ops), s_scan = simd_sum(bracket_scans);
  if (simd_is_first()) {
    atomic_fetch_add_explicit(&chunk_telem[0], s_ops,  memory_order_relaxed);
    atomic_fetch_add_explicit(&chunk_telem[1], s_scan, memory_order_relaxed);
  }
#endif
}
```

### 3.2 F3 Symmetric Pre-Phase Snapshot + Direct Pair Commit Kernel (R2 & R3 Fixed)

```metal
kernel void f3_pair_phase_kernel(
    device float* act [[buffer(0)]],             // [16 * N_CELLS]
    device CellMetaF3* meta [[buffer(1)]],       // [N_CELLS] alignas(16), int32_t r_micro
    device uint32_t* ops [[buffer(2)]],          // [16 * N_CELLS]
    device float* params [[buffer(3)]],          // [16 * N_CELLS]
    device const float* coeff_bank [[buffer(4)]],// Decoded FP32 bank (8 ops * 144 floats)
    device atomic_uint* safety_flags [[buffer(5)]], // ALWAYS ON even when ENABLE_TELEMETRY==0!
    device atomic_uint* chunk_telem [[buffer(6)]],
    constant SimParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  uint c0, c1;
  if (!get_disjoint_pair_2d(tid, p.color_phase, p.W, p.H, c0, c1)) return;

  // 1. Full symmetric pre-phase snapshots of (a, P, theta, r_micro)
  float a0_pre[16], a1_pre[16], th0_pre[16], th1_pre[16];
  uint32_t P0_pre[16], P1_pre[16];
  for (uint k = 0; k < 16; ++k) {
    a0_pre[k] = act[k * p.N_CELLS + c0];  a1_pre[k] = act[k * p.N_CELLS + c1];
    P0_pre[k] = ops[k * p.N_CELLS + c0];  P1_pre[k] = ops[k * p.N_CELLS + c1];
    th0_pre[k] = params[k * p.N_CELLS + c0]; th1_pre[k] = params[k * p.N_CELLS + c1];
  }
  int32_t r0 = meta[c0].r_micro, r1 = meta[c1].r_micro;

  // 2. Independent evaluation into local deltas + bounded partner write intents
  F3EvalOut out0 = eval_f3_snapshot(a0_pre, a1_pre, P0_pre, th0_pre, r0, coeff_bank, p, c0);
  F3EvalOut out1 = eval_f3_snapshot(a1_pre, a0_pre, P1_pre, th1_pre, r1, coeff_bank, p, c1);

  // 3. Always-on numeric fault check BEFORE clamping; deterministic direct commit
  uint nan_fault = 0u, clips = 0u;
  for (uint k = 0; k < 16; ++k) {
    float v0 = a0_pre[k] + out0.da_self[k] + out1.da_to_partner[k];
    float v1 = a1_pre[k] + out1.da_self[k] + out0.da_to_partner[k];
    if (!isfinite(v0) || !isfinite(v1)) nan_fault = 1u;
    act[k * p.N_CELLS + c0] = clamp_and_count(v0, -p.act_bound, p.act_bound, clips);
    act[k * p.N_CELLS + c1] = clamp_and_count(v1, -p.act_bound, p.act_bound, clips);
    // Conflict priority: incoming partner WRITE_BLOCK4/SLOT overrides self MUTATE_PARAM
    ops[k * p.N_CELLS + c0]    = out1.write_mask[k] ? out1.write_P[k]  : P0_pre[k];
    params[k * p.N_CELLS + c0] = out1.write_mask[k] ? out1.write_th[k] : out0.th_self[k];
    ops[k * p.N_CELLS + c1]    = out0.write_mask[k] ? out0.write_P[k]  : P1_pre[k];
    params[k * p.N_CELLS + c1] = out0.write_mask[k] ? out0.write_th[k] : out1.th_self[k];
  }
  // Exact integer micro-unit resource ledger update (inflow + floor dissipation + overflow log)
  meta[c0].r_micro = commit_resource_exact(r0, out0.exec_cost, p);
  meta[c1].r_micro = commit_resource_exact(r1, out1.exec_cost, p);
  if (nan_fault) atomic_fetch_or_explicit(&safety_flags[0], 1u, memory_order_relaxed);
}
```

### 3.3 Bounded Tile-Local Multi-Interaction Feasibility Design (R3)

Current baseline kernels execute 1 global disjoint pair phase per dispatch (documenting explicitly that this does **not** yet exploit multi-step regional temporal locality). In preflight, we also test a bounded **tile-local feasibility variant** on `256×256` spatial F3: stage a `16×16` cell tile (`256` cells = `16 KiB` activation + `16 KiB` ops? Fits `16×8` = `128` cells cleanly inside `32 KiB` threadgroup memory), execute 2 interior disjoint color phases inside threadgroup memory with `threadgroup_barrier(mem_flags::mem_threadgroup)`, then commit to global memory before the global boundary-crossing phase (zero cross-threadgroup spinlocks, identical logical schedule verified via shifted tile origins). If preflight shows dispatch overhead is small or register spill hurts occupancy, retain the simpler global-phase baseline and log measured tile-local overhead.

---

## 4. Parity, Telemetry, Transactional Checkpointing & Backend Selection

1. **Exact Conservation & Precision (R3 Fixed):**
   - **F3 Resource Ledger:** Exact `int32_t` micro-units (`int64_t` host sum) — **exact `0` conservation residual** across arbitrary grid sizes and steps!
   - **Short-Horizon FP32 vs FP64 Parity:** Single-transition and 100-step deterministic fixtures match `CPU-FP64` within $\le 10^{-5}$.
   - **Long-Horizon Ensemble Equivalence:** Compare `CPU-FP32` vs `Metal-FP32` via predeclared **practical equivalence margins** (TOST / difference in median `||a||_2`, survival, and functional rank within $\pm 5\%$), never misinterpreting non-significant MW/KS as proof of equivalence.
2. **Always-On Safety & 64-Bit Telemetry:** `safety_flags` (`NaN`/`Inf` before clamp) is **always enabled** even when `ENABLE_TELEMETRY=0`. Per-chunk 32-bit atomic counters are sized so `max_ops_per_chunk < 2^30` and reduced to `uint64_t` on host at every command-buffer chunk boundary (zero 32-bit wrap).
3. **Transactional Atomic Checkpointing:** Checkpoint at committed epoch boundary (full causal state: tapes/act/ops/params/meta/RNG/phase/telemetry/config & source hashes). Same-backend restart must be **100% bit-identical** (not `1e-5`). Write immutable `ckpt_<epoch>.bin` + `manifest_<epoch>.json` (`fsync`), then atomically `rename()` a single `CURRENT_MANIFEST` pointer (validating crash safety between renames).
4. **Watchdog & Command-Buffer Safety:** Target measured chunk duration `50–150 ms` (not guaranteed; empirically tuned in preflight), max 2 in-flight buffers, checking `MTLCommandBufferStatusError` **before** consuming any state or telemetry.
5. **Staged Preflight Profiling & Backend Selection (R3 Fixed — No Arbitrary 3× Gap):**
   - **Stage 1 (Screening, ~3 min):** Quick timing on `N ∈ {16384, 65536, 131072}` across 4 realistic regimes: (i) inert F1, (ii) **mixed-divergence F1** (1% long-looping replicators + 99% short/inert — NOT only homogeneous replicators!), (iii) evolutionary snapshot F1, and (iv) active F3.
   - **Stage 2 (Warm Shortlisted Sustained Profile, ~7 min):** Sustained 60s runs on shortlisted `(N, TILE_SIZE)` comparing Metal GPU vs multi-worker C++20 CPU (measuring both single-root latency and aggregate multi-root throughput).
   - **Backend Selection Rule:** Choose the **fastest correct sustained backend** for each arm to maximize scientific developmental exposure (eliminating the prior `1.25–3×` dead zone), while always recording Metal feasibility measurements even if CPU wins on divergent F1.
