# Design D (Programmable Local Microprograms) & GPU-First Hybrid Architecture Critique

> **Scope & Epistemic Status:** `[PROPOSED ARCHITECTURE & FALSIFIABLE PREDICTIONS]` — Independent GPU-first design note for SO-19 (`common_fixture.hpp`, `ContinuumCore v2`). Grounded in the shared fixture layout (`GF_DIM=16`, `GF_K_EDGES=8`, `GF_HIST_SLOTS=4`, `GF_TILE_NODES=256`) and hardware specs of **RTX 3080 Ti** (80 SMs, 6 MB L2, 912 GB/s), **RTX 3060** (28 SMs, 3 MB L2, 360 GB/s), and **Apple M5 Pro Metal** (unified memory, 32 KB threadgroup SRAM, 32-wide simdgroups). No live benchmark numbers are assumed or fabricated.

---

## 1. Design D: Compact Typed Microprogram ISA (GPU-Safe, Zero Launch Explosion)

Heterogeneous morphogenesis requires 6+ coexisting local laws (`FAST_PRED`, `HIST_ASSOC`, `EXPLORE_FORK`, `CONSOLIDATE`, plus novel/evolved laws) without spawning a kernel per law or calling back to the host. Design D encodes each local law as a bounded, statically verified device-resident bytecode table (`MicroProgram[]`) executed in warp-coherent groups.

### 1.1 Fixed 64-Bit `MicroInstr` Encoding & Register File

```cpp
// Fixed 64-bit instruction word (8 B, 1-cycle fetch from L1/constant cache)
// [63:56] opcode (8b) | [55:52] dst (4b) | [51:48] src_a (4b) | [47:44] src_b (4b)
// [43:40] flags (4b: pred_neg, sat, fp16_hint, freeze_guard)
// [39:24] imm16 / param_idx (16b: f16 constant or RegionParams/ConstPool offset)
// [23:16] pred_sreg (8b: scalar predicate reg idx, 0xFF = unconditional)
// [15:0]  aux16 (16b: skip_fwd_offset [1..15] for forward-only predicated skip, or op submode)
struct alignas(8) MicroInstr { uint64_t word; };

static constexpr uint32_t MAX_PROG_LEN = 16u;  // 128 B per MicroProgram (1 cache line pair)
struct alignas(16) MicroProgram {
    uint32_t law_id;
    uint32_t law_version;      // monotonic; stamped into CausalActRecord / checkpoint
    uint64_t program_hash;     // FNV-1a/SipHash over instr[0..len-1] + const_pool
    uint16_t motif_id;         // 0..3 = fused native fast-path; >=4 = interpreter
    uint16_t instr_count;      // <= MAX_PROG_LEN (16)
    uint32_t effect_caps;      // bitmask: ALLOW_FORK, ALLOW_PLASTICITY, ALLOW_SPROUT
    MicroInstr code[MAX_PROG_LEN];
}; // 160 B per law; 64 laws = 10 KB (fits entirely in CUDA constant cache / Metal constant buffer)
```

**Register File (per frontier — fits in GPU registers, zero local-memory spill):**
- **4 × 16D vector slots (`v0..v3`, 256 B fp32 or 128 B fp16):** `v0` preloaded with `z_ctx`, `v1` with `h_carry`, `v2` with `node_z` / scratch, `v3` with `z_pred_next` / accumulator.
- **4 × scalar slots (`s0..s3`, 16 B):** `s0` = `energy`, `s1` = `uncertainty`, `s2` = `salience`, `s3` = `best_dist2` / scratch.
- **Read-only system bindings (indexed via `imm16`):** `RegionParams::mod_vec[0..5]`, `node_elig`, `node_fatigue`, `cadence_dt`, `FreezeMask`.

**Typed Opcode Set (16 core ops — all deterministic, side-effect-bounded):**
- *Vector/Geometry:* `V_AXPY`, `V_NORM_L2`, `V_DOT_S` (writes scalar), `V_TANH`, `V_EDGE_AGG` (8-edge `node_edge_dz` weighted mix), `V_HIST_ATTN` (4-slot `CausalActRecord` associative blend), `V_PROJ_OUT` (16D → `y_pred[4]`).
- *Scalar/Modulation:* `S_FMA`, `S_CLAMP`, `S_CMP_GT` (sets predicate bit), `S_MOD_READ`, `S_CADENCE_UPD`.
- *Bounded Effect Ops (propose-only, never raw `malloc`):* `EFF_EMIT_ACT` (append 1 `CausalActRecord`), `EFF_PROPOSE_FORK` (max 1 per program), `EFF_PROPOSE_SPROUT` (max 1 per program), `EFF_DELTA_ACCUM` (guarded by `FreezeMask`).

### 1.2 Static Verifier Rules (Zero Undefined GPU Behavior)

Every candidate `MicroProgram` (built-in, Vivarium-injected, or evolved) passes a deterministic O(`MAX_PROG_LEN`) static verifier before publication into the device `MicroProgram[]` table:
1. **Termination (Strictly Acyclic DAG):** No backward jumps. `aux16` forward-skip targets must satisfy `pc < target <= instr_count <= 16`. Worst-case execution is strictly bounded at 16 instructions.
2. **Type & Bounds Safety:** Valid opcode; `dst`, `src_a`, `src_b` strictly match vector (`0..3`) vs scalar (`4..7`) operand classes; `imm16` parameter indices bounds-checked against `RegionParams` / `ConstPool`.
3. **Effect & Allocation Caps:** At most 1 `EFF_EMIT_ACT`, 1 `EFF_PROPOSE_FORK`, and 1 `EFF_PROPOSE_SPROUT` per program; any `EFF_DELTA_ACCUM` must carry `freeze_guard=1` so all 9 `FreezeMask` bits remain hardware-enforced.
4. **Canonical Provenance:** Verifier computes `program_hash` and increments `law_version`; rejected programs never enter device memory and log a structured diagnostic without stalling the medium.

### 1.3 Compilation of 6+ Heterogeneous & Evolved Laws

All 6 canonical `ContinuumCore v2` laws plus future evolved/Vivarium-injected laws compile to `<= 16` instructions stored in the same device-resident `MicroProgram[]` table (stamped with `law_version`, `program_hash` — zero host callbacks, zero kernel-per-law launch explosion):

| Law (`law_id`) | `motif_id` | Execution Path | Instr Count | Core Op Sequence & Effect Caps |
|---|---|---|---|---|
| `0: FAST_PRED` | `0` | Fused fast-path | 8 | `V_EDGE_AGG` → `V_AXPY` → `V_NORM_L2` → `V_PROJ_OUT` → `S_CADENCE_UPD` → `EFF_EMIT_ACT` |
| `1: HIST_ASSOC` | `1` | Fused fast-path | 10 | `V_HIST_ATTN` → `V_EDGE_AGG` → `V_AXPY` → `V_PROJ_OUT` → `S_FMA` → `EFF_EMIT_ACT` |
| `2: EXPLORE_FORK` | `2` | Fused fast-path | 12 | `V_EDGE_AGG` → `S_MOD_READ(novelty)` → `S_CMP_GT` → `EFF_PROPOSE_FORK` → `EFF_PROPOSE_SPROUT` → `EFF_EMIT_ACT` |
| `3: CONSOLIDATE` | `3` | Fused fast-path | 11 | `V_HIST_ATTN` → `V_DOT_S` → `S_MOD_READ(lr)` → `EFF_DELTA_ACCUM(freeze)` → `S_CADENCE_UPD` → `EFF_EMIT_ACT` |
| `4: RETRO_CONTRAST` | `4` | Coherent interp | 13 | `V_HIST_ATTN` → `V_AXPY(diff)` → `V_DOT_S` → `S_CMP_GT` → `EFF_PROPOSE_FORK` → `EFF_EMIT_ACT` |
| `5: QUIET_REPLAY` | `5` | Coherent interp | 11 | `V_HIST_ATTN` → `V_TANH` → `V_NORM_L2` → `EFF_DELTA_ACCUM(freeze)` → `EFF_EMIT_ACT` |
| `6..63: EVOLVED / VIVARIUM` | `>= 6` | Coherent interp | `<= 16` | Any statically verified acyclic DAG; promoted to a compiled fast-path only if usage exceeds >15% of waves across an epoch |

### 1.4 Warp-Grouped Dual-Path Execution (Fast-Path + Coherent Interpreter)

Sorting/bucketing active frontiers by `(tile_id, motif_id)` (a single 16-bit radix key per frontier) eliminates warp divergence across heterogeneous laws:
- **Hot Canonical Fast-Path (`motif_id < 4`):** Warps whose lanes all share a canonical law (`LAW_FAST_PRED`, `LAW_HIST_ASSOC`, `LAW_EXPLORE_FORK`, `LAW_CONSOLIDATE`) branch uniformly into specialized, register-fused CUDA/MSL templates — zero instruction-decode overhead.
- **Bounded Interpreter Path (`motif_id >= 4`):** Novel, blended, or Vivarium-injected laws execute in a warp-coherent 16-step `switch(opcode)` loop. Because warps are pre-bucketed by `law_id`, all 32 lanes execute the *identical* `pc` and `opcode` in lockstep (100% SIMD utilization), with forward-only predication handled via lane masks rather than divergent loops.

---

## 2. Critical Architectural Comparison: Design A vs B vs C vs Hybrid

### 2.1 Working-Set & Bandwidth Reality Check (`common_fixture.hpp`)

Per-node SoA footprint in fp32 is **672 B**: `node_z` (64 B) + `node_edge_dst` (32 B) + `node_edge_w` (32 B) + **`node_edge_dz` (512 B — 76% of total!)** + `node_hist_act` (16 B) + `law/region/elig/fatigue` (16 B). Per-frontier state is **176 B** (`FrontierRecord`), and each appended `CausalActRecord` is **144 B**.

| Scale | Total Node SoA (fp32 / fp16-dz) | Frontier State | L2 Fit (3080 Ti 6 MB / 3060 3 MB) | Tile SRAM Fit (`256` nodes) |
|---|---|---|---|---|
| **8K / 1K** (32 tiles) | 5.5 MB / 3.1 MB | 176 KB | Fits 3080 Ti L2; spills 3060 L2 | `node_z` fp16 = **8 KB** (fits); `node_edge_dz` fp16 = **64 KB** (spills Metal 32 KB TG!) |
| **256K / 32K** (1,024 tiles) | 176 MB / 99 MB | 5.6 MB | Strictly DRAM/HBM-bound on all 3 GPUs | `node_z` (8 KB) + `dst/w` (12 KB) + meta (2 KB) = **22 KB** fits all 3 GPUs; stream `edge_dz` |

**Key Hardware Insight:** At `256K/32K`, `node_edge_dz` (134 MB fp32 / 67 MB fp16) dominates memory traffic. Caching `node_z` in SRAM (`256 × 16 × fp16 = 8 KB`) + `edge_dst`/`edge_w` (`12 KB`) gives high reuse for intra-tile routing (75% of edges), while `node_edge_dz` must be stored in fp16 (or low-rank/residual quantized) and loaded only for the winning top-`k` edges rather than staged wholesale into shared memory.

### 2.2 Head-to-Head Comparison Matrix

| Dimension | Design A (Trajectory-Centric Persistent SIMT) | Design B (Spatially Tiled Async Field) | Design C (Vectorized Population / Dataflow) | **Proposed Hybrid (B-Tile + C-Stream + D-ISA)** |
|---|---|---|---|---|
| **Occupancy & Scaling (`8K/1K` → `256K/32K`)** | `1K` frontiers = 32 warps (under-saturates 3080 Ti 80 SMs in lane mode; warp-per-frontier = 1K warps saturates well, but wastes half-warp at `GF_DIM=16`). Scales cleanly to `32K` frontiers. | `8K` = 32 tiles (under-fills 3080 Ti 80 SMs!). `256K` = 1,024 tiles (saturates all 3 GPUs, but load-imbalances on hot tiles). | Excellent SM saturation across both scales via dense 1D grids over compacted active stages. | **Tile-resident virtual blocks** (split hot tiles when `frontiers_in_tile > 64`) + C-style dense compaction for cross-tile & plasticity stages. |
| **Memory BW & L1/SRAM Fit** | Poor spatial locality across warps; random gathers of `node_z`, `edge_dz`, `CausalActRecord` thrash L1/L2 at `256K`. | **Best intra-tile reuse**: pins 8 KB fp16 `node_z` + 12 KB edge headers in SRAM (75% hits). Cross-tile (25%) requires mailbox hop. | Coalesced frontier reads, but re-streams `FrontierRecord` (176 B) between stage kernels (3–4× DRAM amplification). | **Fuses Stages 0–2 inside tile SRAM** (eliminates intermediate `FrontierRecord` DRAM writes); fp16 `node_z` pinned (8 KB), `edge_dz` fetched on-demand. |
| **Warp Divergence** | Severe when lanes hold mixed `law_class`, `unmatched_gap`, or `weak_fork` states. | Low on spatial ops; moderate if mixed laws inhabit the same tile. | **Lowest** — explicit stream compaction separates laws, gaps, and forks into uniform batches. | **Near-zero**: radix-sort frontiers by `(tile_id, motif_id)` within wave; `motif_id < 4` fast-path + coherent D-interpreter. |
| **Atomic Contention** | High global atomic contention on `act_log_head`, `node_elig`, and `NodeDeltaRecord` at hot nodes. | **Tile-local SRAM atomics** for `node_elig`/deltas; single warp-aggregated global `atomicAdd` per tile for `act_log`! | Global atomics or radix-reduce per stage (high bandwidth overhead for scatter-reduce). | **2-level hierarchical aggregation**: tile-SRAM reduction + warp-ballot (`__ballot_sync` / `simd_prefix_exclusive_sum`) single global reserve. |
| **Morphogenesis Cost** | Disruptive: persistent kernels cannot safely rehash/grow arenas without global drain. | Natural tile-local sprout/split proposals; cross-tile merge still needs epoch barrier. | Cleanest structural commit (pure batch transform between waves). | **Async tile-local shadow sprout** in reserved tile slack slots + batched epoch-boundary compaction/remap. |
| **Metal M5 Pro Fit** | Persistent spin-kernels risk Metal watchdog / poor preemption; unified memory lowers sync penalty. | **Great fit**: 22 KB tile fits 32 KB Metal TG SRAM; 32-wide simdgroups match `256` nodes = 8 simdgroups/TG. | Good fit via single `MTLCommandBuffer` indirect dispatch; suffers extra unified-memory BW on stage spills. | **Single `MTLCommandBuffer` / `cudaGraphExec_t` W-wave quantum**; 22 KB TG SRAM works identically on CUDA & Metal. |

### 2.3 Target Hardware Tuning & Scaling Envelope (`8K/1K` → `256K/32K`)

| Target GPU | Compute / Width | Peak BW | L2 / SRAM Budget | `8K/1K` Bottleneck | `256K/32K` Bottleneck & Hybrid Config |
|---|---|---|---|---|---|
| **RTX 3080 Ti** (`sm_86`) | 80 SMs, 32-wide warp | 912 GB/s | 6 MB L2, 100 KB SMEM/SM | **Occupancy-bound** (32 tiles < 80 SMs; requires virtual tile split to 2–4 blocks/tile) | **DRAM-bound** on `edge_dz` + `act_log`; 4 blocks/SM × 22 KB SMEM = 88 KB/SM, `cudaGraphExec_t` W=8 waves |
| **RTX 3060** (`sm_86`) | 28 SMs, 32-wide warp | 360 GB/s | 3 MB L2, 100 KB SMEM/SM | **L2-spill onset** (5.5 MB fp32 > 3 MB L2; fp16 `node_z`/`edge_dz` fits 3.1 MB) | **Strictly BW-bound**; fp16 `edge_dz` + on-demand top-`k` edge fetch cuts traffic ~2.4× |
| **Apple M5 Pro** (Metal 3) | 32-wide simdgroup | ~273–307 GB/s (unified) | SLC + 32 KB TG SRAM | **Low sync overhead** (unified memory); single `MTLCommandBuffer` eliminates launch tax | **32 KB TG SRAM ceiling** forbids staging 64 KB `edge_dz`; 22 KB tile (`node_z`+`dst/w`+meta) fits 1 TG/core cleanly |

---

## 3. Proposed Hybrid GPU-First Architecture ("Tiled-Dataflow + Microprogram ISA")

Combine **Design B's tile SRAM locality**, **Design C's stage/law compaction**, **Design A's multi-step quantum persistence** (via `cudaGraphExec_t` / Metal single-`MTLCommandBuffer`, avoiding unsafe unbounded spin-kernels), and **Design D's compact microprogram table**:

1. **Wave Front-End (Device Radix Bucket — C):** Sort active frontier indices by 24-bit key `(tile_id[14b] | motif_id[6b] | law_sub[4b])` using device-side CUB/Metal radix sort (only 4 B index + 4 B key per frontier = 256 KB at `32K` frontiers, `< 0.08 ms`). Split any tile with `> 64` frontiers into multiple virtual threadblocks to prevent tail latency on hot tiles.
2. **Fused Tile-Resident Execution Quantum (B + D):** Each threadblock cooperatively loads its tile's `256 × 16 × fp16` `node_z` (**8 KB**), `node_edge_dst/w` (**12 KB**), and `node_elig/fatigue` (**2 KB**) into SRAM (**22 KB total** — fits 4 blocks/SM on RTX 3080 Ti/3060 and 1–2 TGs/core on M5 Pro). Frontiers run `K` intra-tile steps (`steps_per_quantum`, e.g. 4–8) in registers:
   - `motif_id < 4` executes the fused native law template; `motif_id >= 4` executes the verified 16-instr `MicroProgram` in lockstep.
   - Intra-tile transitions (75%) stay in SRAM; cross-tile transitions (25%) emit a compact 16 B handoff token `(frontier_idx, dst_tile_id, next_node_id)` into a lock-free tile inbox for the next wave.
   - `CausalActRecord` writes reserve contiguous slabs once per warp via `warp_ballot + atomicAdd(global_act_head, popc)` and stream out coalesced.
3. **Device-Resident Plasticity & Morphogenesis Commit (C):** After `W` waves (one quantum), a single coalesced pass commits accumulated `NodeDeltaRecord`s, runs `OP_WEAK_FORK_EVAL` / `OP_RETRO_CAUSAL_TRAVERSE` on compact worklists, and applies tile-local shadow sprouts into pre-allocated per-tile slack slots (16 slack nodes/tile), deferring full page-growth/rehash to explicit epoch boundaries.

### 3.1 Falsifiable Predictions Against Live A / B / C Benchmarks

All predictions map directly onto `BenchmarkMetrics` (`common_fixture.hpp`) and can be falsified on the first matched A/B/C/Hybrid run:

1. **P1 (Bandwidth Wall at `256K/32K`):** Pure **Design A** will drop below **35% of peak DRAM efficiency** (`est_bw_gb_s` / peak BW) at `256K/32K` due to uncoalesced `node_edge_dz` and `CausalActRecord` gathers, whereas **Design B** and **Hybrid** will achieve **≥ 1.6× higher `transitions_per_sec`** on RTX 3080 Ti and **≥ 1.8×** on bandwidth-tight RTX 3060 / M5 Pro.
2. **P2 (Occupancy Floor at `8K/1K`):** Naive 1-block-per-tile **Design B** (only 32 blocks at `8K` nodes) will underperform **Design A (`mapping_mode=1` warp mode)** and **Design C** on RTX 3080 Ti (80 SMs) by **≥ 1.5×** until virtual tile-splitting or multi-wave fusion is enabled.
3. **P3 (Stage-Spill Penalty in Design C):** Pure **Design C** will incur **≥ 1.4× higher `est_bw_gb_s`** per transition (and higher `kernel_launches` per quantum) than **Hybrid** at `256K/32K` due to repeated `FrontierRecord` (176 B) read/write round-trips across separate stage kernels.
4. **P4 (Design D Interpreter Overhead):** Warp-bucketed `MicroProgram` execution (`motif_id >= 4`, 16 ops) will stay within **≤ 1.25× `wall_ms`** of hardcoded `motif_id < 4` fast-paths on identical math, because execution is memory-bound on `edge_dz`/`CausalActRecord` rather than ALU-bound.
5. **P5 (Atomic Contention Scaling):** Under Zipfian hot-node clustering (Gini `> 0.85`), **Design A** global atomics will degrade `transitions_per_sec` by **≥ 2.0×** (with rising `deferred_or_rejected`), whereas tile-SRAM + warp-aggregated **Hybrid** atomics will degrade by **< 15%**.

---

## 4. Preserving Full SynapticContinuum Scientific Semantics (GPU-Native)

GPU-first layout must never dilute `ContinuumCore v2` invariants or force the CPU to dictate memory layout:

- **Immutable Causal History & Retrospective Reactivation:** `CausalActRecord` lives in a device-resident append-only ring slab (write-once `y_outcome`, `m_snap`, `orig_node_id`, `law_version`, `program_hash`). `OP_RETRO_CAUSAL_TRAVERSE` walks `parent_act_id` pointers via a compact device BFS worklist and emits *new* downstream `Activation` / `NodeDeltaRecord` entries — historical evidence is never mutated in place.
- **Shared-Ancestry Weak Forks & Convergence:** Weak forks spawn a real `FrontierRecord` (`status = WEAK_SPECULATIVE`, `head_act_id = parent_act_id`, zero history duplication). Convergence writes a secondary `converged_from_act_id` link into the new `CausalActRecord` (`flags |= bit3`) and retires the redundant frontier without erasing its causal lineage.
- **Hot → Cold Archival (Device-Initiated, Zero Stall):** When a tile's `act_log` occupancy crosses a watermark, a device-resident quiet-consolidation kernel reduces unpinned (`!HFLAG_PINNED_EXCEPTION`) historical slots into a fixed-size `ColdSummaryPage` (mean `z`, variance, credit mass) and marks the slab reclaimable — fixing the current Metal `cold_summaries_written=0` gap without host-side per-node scans.
- **Live Vivarium `ControlDeltaPacket` & `MicroProgram` Hot-Swap:** Vivarium writes a single double-buffered `ControlDeltaPacket` (448 B) + optional verified `MicroProgram` (160 B) into pinned/unified memory. The GPU polls a single atomic `control_epoch` at quantum boundaries (`0` host syncs), atomically flips the active `RegionParams` / `MicroProgram[]` pointer, and enforces all 9 `FreezeMask` bits natively in hardware.
- **Coherent-Cut Checkpointing (`SC19V3`):** At a quantum boundary (all waves drained, zero in-flight `WorkBatch`), the device snapshots dirty tile bitmasks and copies only modified pages + `act_log` tail + `MicroProgram[]` table via async DMA (`cudaMemcpyAsync` / Metal blit) while the next quantum runs on a copy-on-write page shadow — guaranteeing bit-exact coherent cuts without CPU-dictated AoS layouts.
