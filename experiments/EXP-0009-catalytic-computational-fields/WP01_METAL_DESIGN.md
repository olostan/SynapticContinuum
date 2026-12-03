# EXP-0009 (C³-F) — WP-01 Metal-Native GPU & CPU Parity Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 3 — Addressing Second PI Review)`  
**Target Host (Verified Read-Only 2026-12-03):** Apple M5 Pro (`applegpu_g17s`, 20 GPU cores, 18 CPU cores), 64 GiB unified memory (`max_recommended_working_set_size` = 51.8 GiB, `max_buffer_length` = 38.9 GiB), Metal 4, macOS 27.2.1 (Build 26B131).

---

## 1. Toolchain, Runtime MSL & Verified Struct ABI

- **Build Architecture:** Pure Objective-C++ (`clang++ -std=c++20 -O3 -fno-fast-math -ObjC++ -framework Metal -framework Foundation`) compiling MSL at runtime via `[device newLibraryWithSource:source options:opts error:&err]` with `MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`, and pinned `languageVersion` (zero offline `xcrun metal` dependency or machine changes).
- **Verified `alignas(16)` Structs (`src/c3f_shared_types.h`):** Every shared host/device struct is checked via C++20 `static_assert` on `sizeof`, `alignof`, and `offsetof`:
  - `alignas(16) F1Prov`: **32 B stride** (`lineage_id: u64`, `parent_id: u64`, `birth_epoch: u32`, `edit_count: u32`, `pad: u64` — fixing prior 24 B alignment mismatch!).
  - `alignas(16) CellMetaF3`: **32 B** (`r_micro: int32_t`, `flags: u32`, `lineage_id: u64`, `parent_id: u64`, `birth_epoch: u32`, `edit_count: u32`).
  - `alignas(16) RegionMembership`: **32 B** (`region_id[4]: u32`, `q[4]: float`).
- **FP16 Operator Bank Decoding:** `304 B/op` (`U: 64 half`, `V: 64 half`, `b: 16 half`, `meta: 16 B` = `2,432 B` for 8 ops), decoded deterministically (`half -> float`, 144 floats/op) into `device const float*` at load time.

---

## 2. Memory Layout, Exact RNG Domains & Coalescing Honesty

- **F1 (`64 B/cell` hot + optional `32 B/cell` `F1Prov`):** `4.0 MiB` tapes at `N=65,536`, `8.0 MiB` at `131,072`, `64 MiB` at `1M`. Double-buffered `buf_shuf_idx` (`uint32_t[N]`) overlaps host Fisher-Yates shuffle with GPU execution for `D1_F1_CUBFF_REF` and `B1_F1_INIT`.
  - *Coalescing honesty:* Random Fisher-Yates pair indices produce non-coalesced scattered global loads/stores even under SoA; SoA benefits spatial checkerboard phases.
- **F3 (`256 B/cell` total = `64` act + `64` ops + `64` params + `32` `CellMetaF3` + `32` cold `RegionMembership`; no 256 B/cell outbox in WP-01):** `16.0 MiB` at `N=65,536`, `256 MiB` at `1M`. Lower-bound traffic per encounter-epoch (read + write of `224 B/cell` hot state): `29.4 MB/epoch` at `65,536` (`448 MB/epoch` at `1M`).
- **Exact RNG Separation (Fixed per PI Review #1 & #3):**
  - **Upstream Arms (`D1_F1_CUBFF_REF`, `B1_F1_INIT`):** Exact `SplitMix64` with `seed_fn(x) = SplitMix64(SplitMix64(seed) ^ SplitMix64(x))`, `InitPrograms(seed_fn(0))`, Fisher-Yates `do_shuffle`, and `MutateAndRunPrograms` matching `cubff@f212e849` bit-for-bit.
  - **Spatial F1 & F3 Derivatives (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`, `D4_F3_ACT`, `B2_F3_FIXED`):**
    - Paired F1 spatial arms initialize tapes via `InitPrograms(seed_fn(0))` (identical initial tapes to `D1`!).
    - Runtime stochasticity uses full-width domain-separated **Philox-4x32-10** keyed by `(seed_lo, seed_hi)` with `uint4 ctr = (epoch_lo, (epoch_hi << 8) | phase, cell_or_pair_id, (purpose << 16) | op_or_byte_idx)`. Using `cell_id` (not `pair_id`) for F3 `MUTATE_PARAM` and post-commit mutation guarantees the two participants in a pair **never alias** RNG streams.

---

## 3. Race-Free MSL Kernel Pseudocode (Baseline Global Disjoint Phase)

*Design note (PI Review #3):* WP-01 uses the clean, race-free **global disjoint-phase baseline** (1 disjoint color phase per dispatch). Executing 2 interior tile phases before a boundary phase would alter causal order for boundary-dependent cells unless halo/temporal blocking or an alternate delayed-boundary law is declared; tile-local multi-interaction optimization is therefore deferred until after baseline profiling.

- **F1 Pair Kernel (`f1_bff_pair_kernel`):** Safe explicit shift/mask byte pack/unpack (zero byte-pointer aliasing UB), exact `SplitMix64` (upstream) or Philox (spatial) mutation, canonical `bff.inc.h` switch (`fuel=8192`).
- **F3 Pair Kernel (`f3_pair_phase_kernel`):**
  1. Load full symmetric pre-phase snapshots `(a_pre, P_pre, th_pre, r_micro)` for `(c0, c1)`.
  2. Evaluate slots `0..15` sequentially on `(a_work, th_work)` with **intermediate `isfinite` check after every arithmetic op**, immediate `[-4.0, +4.0]` clamp after `PROJ_LR`, gate-first check on `WRITE_BLOCK4`/`WRITE_SLOT`, and per-channel `DIFFUSE_NBR` weight accumulation `diff_w[c] += 0.25 * alpha_+`.
  3. Commit bounded transport once (`w_eff = min(diff_w, 0.5)`, `delta = w_eff * (a1_pre - a0_pre)`), commit code/params with deterministic conflict priority (incoming partner write overrides self `MUTATE_PARAM`), and commit exact integer `r_micro` (`dissip = r_rem / 200`, always-on resource counters).

---

## 4. Telemetry Overflow Guards, Double-Buffered In-Flight Fences & Transactional Checkpointing

1. **Bracket-Scan Telemetry Bound & Double-Buffered In-Flight Counters (PI Review #3 Fix):**
   - Each executed BFF `[`/`]` op can scan up to `128` bytes (`bracket_scans <= 128 * ops`). Size `epochs_per_cmdbuf` so even worst-case `bracket_scans_per_chunk < 2^30`, zeroing per-chunk 32-bit atomic counters and reducing into `uint64_t` on host after each chunk completes.
   - With `max_inflight_cmdbufs = 2`, allocate **2 independent counter buffers (`chunk_telem[2]`)** paired with `dispatch_semaphore_t` completion handlers so in-flight command buffer `b+1` never races with host readback/zeroing of buffer `b`.
   - `safety_flags` (`NaN`/`Inf` before clamp) and exact integer resource counters are **always enabled** even when `ENABLE_TELEMETRY=0`.
2. **Transactional Atomic Checkpointing:** Checkpoint at committed epoch boundary (full causal state: buffers, RNG epoch/phase, host `uint64_t` telemetry aggregates, config/source/MSL hashes). Write immutable `ckpt_<epoch>.bin` + `manifest_<epoch>.json` (`fsync`), then atomically `rename()` `CURRENT_MANIFEST`. Same-backend restart is **100% bit-identical** (verified in `A7`).
3. **Staged Preflight Profiling & Backend Selection:**
   - **Stage 1 Screening (~3 min):** `N ∈ {16384, 65536, 131072}` across inert F1, **mixed-divergence F1** (1% long loops + 99% short/inert), evolutionary snapshot F1, and active F3.
   - **Stage 2 Warm Sustained Profile (~7 min):** 60s sustained runs comparing Metal GPU vs multi-worker C++20 CPU. Select the **fastest correct sustained backend** per arm while retaining Metal feasibility measurements even if CPU wins on divergent F1.
