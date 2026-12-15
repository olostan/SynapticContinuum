# ContinuumCore v2 — Canonical Architecture Reference & Unexecuted Verification Plan

> **STRICT STATUS NOTICE (`[ARCHITECTURAL CODE & DOCS — UNCOMPILED / UNEXECUTED]`)**  
> Per [PR #86 Review 1 (`7724020289`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724020289) and [Review 2 GPU Amendment (`7724207281`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724207281), this phase is **code and documentation only**. All `ContinuumCore v2` (`so19::continuum::v2`) source files and backend contracts are **uncompiled and unexecuted** pending separate owner authorization. **Zero** compilation, test, kernel launch, parity, or speedup claims are made for `ContinuumCore v2`.

- **Campaign:** EXP-0012 SO-19 ([Issue #85](https://github.com/olostan/SynapticContinuum/issues/85), [SO19_DECISION_LOG.md#D014](SO19_DECISION_LOG.md))
- **Idea Commons Provenance:** [geometric-trajectory-fields-and-weak-forks.md](../../ideas/geometric-trajectory-fields-and-weak-forks.md) (Seeds A–D + Hardware Co-Design)
- **v2 Implemented Architecture on Disk (`[UNCOMPILED / UNEXECUTED]`):**
  - [continuum_arena.hpp](src/continuum/continuum_arena.hpp) (`so19::continuum::v2`: paged SoA arenas, `Handle64`, `IdMapTable`, `DimGroupPage`, `ColdSummaryPage`, `NodeRemapRecord`, `PendingPrediction`, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `OrganPortV2`, `ResourceBudget`, `AccountingStats`, `ContinuumConfigV2`)
  - [continuum_math_common.hpp](src/continuum/continuum_math_common.hpp) (`so19::continuum::v2`: `OpTypeV2`, `WorkItem`, `WorkBatchHeader`, `MorphoProposal`, `SC_HD` math primitives, `NodeDeltaRecord`)
  - [continuum_v2_engine.hpp](src/continuum/continuum_v2_engine.hpp) (`ContinuumV2Engine`, `SensoryEventV2`, `IContinuumBackend*` dispatch, read-only `inspect_snapshot_json`)
  - [continuum_v2_serialize.hpp](src/continuum/continuum_v2_serialize.hpp) (`SC19V3`, `Sc19V3Header`, `MigrationOptionsV3`, `MigrationReportV3`, `migrate_and_restore_v3`)
  - [so19_vivarium_continuum_v2.cpp](src/so19_vivarium_continuum_v2.cpp) (`SO19_CONTINUUM_V2` runtime, `--backend cpu|cuda|metal`, 16 Vivarium v2 controls, `SC19V3` migration & parity CLI)
  - [Makefile](src/continuum/Makefile) (`cpu`, `cuda`, `metal` build definitions; uncompiled)
- **Unified Backends (`IContinuumBackend`, `BackendPlacementTable`, `EquivalenceContract` — all unified on `backend_interface.hpp`, `[UNCOMPILED / UNEXECUTED]`):**
  - [backend_interface.hpp](src/continuum/backends/backend_interface.hpp) (`BackendKind::{CPU_REF, CUDA_GPU, METAL_GPU}`, `OpPlacement`, `BackendPlacementTable`, `EquivalenceContract`, `ContinuumV2State`, `IContinuumBackend`)
  - [backend_cpu.hpp](src/continuum/backends/backend_cpu.hpp) (`CpuContinuumBackend` canonical CPU reference backend)
  - [backend_cuda.hpp](src/continuum/backends/backend_cuda.hpp) + [backend_cuda.cu](src/continuum/backends/backend_cuda.cu) (`CudaContinuumBackend`, persistent discrete VRAM `CudaDeviceArenaView`, `DirtyPageTracker`, `PinnedStagingBuffers`, `HostArenaMirror`, warp-cooperative `sm_86` kernels)
  - [backend_metal.hpp](src/continuum/backends/backend_metal.hpp) + [backend_metal.metal](src/continuum/backends/backend_metal.metal) + [backend_metal.mm](src/continuum/backends/backend_metal.mm) (`MetalContinuumBackend`, `MetalStoragePolicy`, `MetalDeviceCaps`, `MetalStepResult`, MSL compute shaders via `newLibraryWithSource:`)
- **Preserved v1 Foundation (`4d74e5e`):** [continuum_types.hpp](src/continuum/continuum_types.hpp), [continuum_attention.hpp](src/continuum/continuum_attention.hpp), [continuum_retrospective.hpp](src/continuum/continuum_retrospective.hpp), [continuum_morpho.hpp](src/continuum/continuum_morpho.hpp), [continuum_regions_organs.hpp](src/continuum/continuum_regions_organs.hpp), [continuum_engine.hpp](src/continuum/continuum_engine.hpp), [continuum_serialize.hpp](src/continuum/continuum_serialize.hpp).

---

## 1. Explicit Separation of Earlier Verified Evidence

All earlier verified empirical results remain strictly scoped to their original source heads and frozen artifacts:

1. **SO-18 (`#82`, `e71df29` / `2507338`, `SC18V1`):** 20 preserved individuals (`436/436` checkpoints), `PACKET_CARRIED` Track 4 (`128201..128216`), `History x Adaptive Tempo` (`128231..128246`), and Track 5 (`128501..128504`) remain strictly untouched.
2. **SO-19 Tracks 1–4 & `ContinuumCore v1` (`3d9436a` / `4d74e5e`, `SO19_CONTINUUM_V2`):**
   - Sealed Track 1 (`results/so19_track1_unified_sealed_1301xx.json`, `130101..130116`) and Sealed Track 2 (`results/so19_track2_stage4_sealed_1302xx.json`, `130201..130216`).
   - `ContinuumCore v1` surgical causal audit (`results/so19_continuum_causal_audit.json`, `130901..130914`) and 3-host Vivarium v2 run (`results/so19_continuum_vivarium_live.json`, `6/6` living individuals, `x299 -> Lenobox` `0.0` byte-exact `SC19V2` restore).
3. **Strict Anti-Attribution of `HTLF` GPU Measurements:**
   - The Metal/CUDA parity (`<=2.46e-7` over `2,164,608` floats + `1,632` ints) and throughput Pareto frontier (`11.24 MT/s` inference / `6.91 MT/s` `plasticity_on` on RTX 3080 Ti; `6.29 / 4.26 MT/s` on M5 Pro Metal at `B=256, N=65,536`) recorded in `results/so19_gpu_locality_scaling.json` (`src/so19_htlf_metal.mm`, `src/so19_htlf_cuda.cu`) belong **exclusively to the fixed-tile `HTLF` benchmark kernel**.
   - **Those `HTLF` timings DO NOT apply to `ContinuumCore v2`**, which executes dynamic paged arenas, variable-depth trajectories, cross-trajectory dereferencing, weak forks, and causal retrospective walks. No GPU parity, speedup, or feasibility claim may be made for `ContinuumCore v2` until verified under separate authorization.

---

## 2. Capability-by-Backend Matrix (`[UNCOMPILED / UNEXECUTED]`)

Every native capability is classified under one explicit placement contract (zero silent CPU fallbacks):
- **`NATIVE_DEVICE`**: Executed directly on target backend device memory (`CPU_REF` host memory, CUDA discrete VRAM, Metal unified/private GPU buffers).
- **`HYBRID_DEVICE_PROPOSE_HOST_COMMIT`**: Device computes proposals/deltas in parallel; host commits deterministic page allocations, hash-table rehashes, or remaps at causal boundaries.
- **`HOST_ONLY_EXPLICIT`**: Explicitly host-owned (I/O, budget resize, checkpointing, cold compaction) — never disguised as device execution.
- **`DEFERRED`**: Interface boundary preserved; implementation intentionally excluded from this architectural phase.

| Native Capability | v2 Contract Symbol & File (`[UNCOMPILED / UNEXECUTED]`) | v1 Provenance (`4d74e5e`) | CPU Reference (`backend_cpu.hpp`) | CUDA (`backend_cuda.hpp` + `.cu`, `sm_86`) | Metal (`backend_metal.hpp` + `.metal`/`.mm`) | Notes / Integration Status |
|---|---|---|---|---|---|---|
| **Runtime-extensible paged SoA arenas & `ResourceBudget`** | `NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `ColdSummaryPage`, `DimGroupPage`, `ResourceBudget` (`continuum_arena.hpp:262–463, 573–586`) | Fixed `MAX_NODES=192`, `MAX_ACTIVATIONS=4096` (`continuum_types.hpp:42–54`) | `NATIVE_DEVICE` (page ops) / `HOST_ONLY_EXPLICIT` (page growth) | `NATIVE_DEVICE` (`CudaDeviceArenaView` VRAM pools) / `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (growth via `ensure_capacity`) | `NATIVE_DEVICE` (`PRIVATE_HOT_WITH_SHARED_RING` or `UNIFIED_SHARED_ZERO_COPY`) / `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | Unified via `backend_interface.hpp` across `CpuContinuumBackend`, `CudaContinuumBackend`, and `MetalContinuumBackend` (`[UNCOMPILED / UNEXECUTED]`). |
| **Generation-safe `Handle64` & `O(1)` `IdMapTable`** | `Handle64`, `IdMapEntry`, `IdMapTable::lookup/insert/erase/rehash` (`continuum_arena.hpp:141–248`) | Modulo slot hint + linear scan (`continuum_types.hpp:478–555`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (device-readable open-addressing lookup) / `HOST_ONLY_EXPLICIT` (rehash) | `NATIVE_DEVICE` (lookup) / `HOST_ONLY_EXPLICIT` (rehash) | Eliminates modulo aliasing & dormant-slot reinterpretation. |
| **Continuous latent geometry prediction `z_next = F(...)` & soft top-$k$ resolution (Seed A)** | `OP_GEOM_PREDICT_RESOLVE`, `sc_predict_next_geometry`, `sc_geom_affinity`, `geom_unrepresented_thresh` (`continuum_math_common.hpp:32, 125–165`; `continuum_arena.hpp:622`) | `project_query_embed` + nearest `Node::embed[16]` (`continuum_attention.hpp:75–95, 348–679`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`cuda_launch_geom_predict_resolve` + `MORPHO_SPROUT_SHADOW`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`encode_native_step_sequence` -> `geom_predict_resolve`) | Preserves unrepresented gaps (`MORPHO_SPROUT_SHADOW` host commit) instead of forced snapping; `affinity != prob_env`. |
| **Exact + spatial historical attention & cross-trajectory factor dereferencing (Seed C)** | `OP_HIST_ATTN_DEREF`, `NodeRefSlot`, `sc_corr_aware_factor_weight`, `k_deref_trajectories` (`continuum_math_common.hpp:33, 169–182`; `continuum_arena.hpp:276–283, 620`) | `historical_associative_attention` (`continuum_attention.hpp:348–679`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`cuda_launch_hist_attn_deref`) | `NATIVE_DEVICE` (`hist_attn_deref`) | Shared-ancestry multiplicity correction `1/sqrt(1 + shared_hits)` prevents double counting. |
| **Independent trajectory frontier & variable-depth adaptive horizons (Seed B)** | `OP_FRONTIER_PROPAGATE`, `WorkItem`, `WorkBatchHeader`, `TrajectoryPage::{length, horizon_depth, max_horizon_budget, next_ready_time}`, `sc_temporal_depth_weight` (`continuum_math_common.hpp:34, 44–69, 116–122`; `continuum_arena.hpp:400–443`) | Single `current_traj_id` + fixed `K_HORIZONS=3` `FutureBranch[3]` (`continuum_types.hpp:39–40, 161–169`; `continuum_engine.hpp:138–149`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`cuda_launch_work_compact_and_schedule`, `cuda_launch_frontier_propagate_and_fork`) | `NATIVE_DEVICE` (`encode_compact_and_schedule`, `frontier_propagate_and_fork`) | Replaces global tick & fixed `K=3`; supports `batch_size >= 1` + protected rare lane. |
| **Weak speculative forks as runnable native processes (Seed D)** | `OP_WEAK_FORK_EVAL`, `TrajectoryStatusV2::WEAK_SPECULATIVE`, `branched_from_act_id`, `prob_env`, `energy`, `priority`, `cadence_scale` (`continuum_arena.hpp:92, 408, 426–430`; `continuum_math_common.hpp:35, 185–197`) | Passive `FutureBranch[3]` & dormant `manage_trajectory_lifecycle` (`continuum_retrospective.hpp:341–495`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`cuda_launch_frontier_propagate_and_fork`) | `NATIVE_DEVICE` (`max_device_fork_pool`, `frontier_propagate_and_fork`) | Shares immutable prefix without copying path; retro branches use same runnable primitive. |
| **Runnable retrospective causal traversal & evidence-bound predictions** | `OP_RETRO_CAUSAL_TRAVERSE`, `ActivationPage::causal_succ_ids`, `PendingPrediction`, `orig_node_logical_id`, `orig_geom_version` (`continuum_arena.hpp:345–354, 466–479`; `continuum_math_common.hpp:36`) | `act_id+1` scan & `retrospective_revise_and_branch` (`continuum_retrospective.hpp:496–732`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`cuda_launch_retro_causal_traverse`, bounded BFS worklist) | `NATIVE_DEVICE` (`retro_causal_traverse`, bounded BFS worklist) | Strictly separates `OBSERVED` truth from `IMAGINED_FUTURE` / `WEAK_SPECULATIVE`. |
| **Local plasticity, geometry/velocity updates & concurrent mutation accumulators** | `OP_PLASTICITY_GEOM_UPD`, `NodeDeltaRecord`, `ContinuumConfigV2::deterministic_reduction`, `EdgePage::delta_z` (`continuum_math_common.hpp:37, 206–215`; `continuum_arena.hpp:461, 635`) | Direct in-place `update_node_geometry_and_plasticity` (`continuum_morpho.hpp:721–957`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`cuda_launch_plasticity_geom_and_propose`, `NodeDeltaRecord` or `d_node_*_accum` atomics) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`plasticity_geom_and_propose`) | Solves multi-trajectory hot-node write races cleanly via canonical host commit (`deterministic_reduction = 1`). |
| **Sparse cross-segment message routing & delivery** | `OP_SEGMENT_MSG_DELIVER`, `PhysicalSegmentV2`, `SegmentMessageV2` (`continuum_math_common.hpp:38`; `continuum_arena.hpp:509–536`) | `PhysicalSegment[16]` + `SegmentMessage[128]` (`continuum_regions_organs.hpp:339–699`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (segment inbox delivery into `frontier_out`) | `NATIVE_DEVICE` | Physical segments stay decoupled from fluid overlapping `RegionV2`s. |
| **Endogenous quiet consolidation & `SlowManifoldV2`** | `OP_QUIET_CONSOLIDATE`, `SlowManifoldV2` (`continuum_math_common.hpp:39`; `continuum_arena.hpp:538–549`) | `endogenous_quiet_step` (`continuum_regions_organs.hpp:700–885`) | `HOST_ONLY_EXPLICIT` | `HOST_ONLY_EXPLICIT` (`BackendPlacementTable` host boundary for `SlowManifoldV2` Adam + archival) | `HOST_ONLY_EXPLICIT` (with `encode_quiet_consolidation_pass` helper) | Stratified sampling over `OBSERVED` pages; never trains on imagined pages. |
| **Morphogenesis: sprout, split, merge (`NodeRemapRecord`), dim expansion, dormancy, exception pin** | `MorphoProposal`, `MORPHO_*`, `NodeRemapRecord`, `DimGroupPage` (`continuum_math_common.hpp:74–100`; `continuum_arena.hpp:253–271`) | Host sequential `morphogenetic_step` (`continuum_morpho.hpp:958–1289`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`proposals` ring -> `readback_proposals` -> host commit + dirty H2D) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`drain_morpho_proposals` -> host commit) | Avoids device `malloc`/rehash; preserves `orig_node_logical_id` immutability. |
| **Hot-to-cold archival & `SC19V3` checkpointing** | `ColdSummaryPage`, `HFLAG_PINNED_EXCEPTION`, `AccountingStats` (`continuum_arena.hpp:149, 382–396, 588–615`) | `SC19V2` fixed-slab binary (`continuum_serialize.hpp`) | `HOST_ONLY_EXPLICIT` | `HOST_ONLY_EXPLICIT` (`download_dirty_pages` + host archive/write) | `HOST_ONLY_EXPLICIT` (`flush_and_wait` + `download_hot_pages`) | Explicit boundary sync; allows budget expansion & segment repartitioning on restore. |
| **Overlapping fluid regions, 6 local laws & separated temporal controls** | `RegionV2::{law_mix, law_logits, enabled_law_mask, investigator_fixed, freeze_mask, omega_phase, cadence_rate, tau_sens, mod_local}` (`continuum_arena.hpp:484–507`) | `Region[4]` ambient transforms (`continuum_regions_organs.hpp:339–694`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (read/modulate directly inside `sc_predict_next_geometry` & plasticity) | `NATIVE_DEVICE` | Decouples oscillator phase, frontier cadence, and sensory integration tau. |
| **Granular Vivarium `FreezeMask` & live telemetry** | `FreezeMask` (`FREEZE_WEIGHTS`..`FREEZE_LAW_SELECTION`), `AccountingStats` (`continuum_arena.hpp:125–136, 588–615`) | `global_plasticity_frozen`, `global_morphology_frozen` (`continuum_types.hpp:403–404`) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | Covers retro credit, edge creation, dim expansion, consolidation, and organ trust. |
| **External LLM / vision / embodied organs** | `OrganPortV2`, `OrganRoleV2` (`continuum_arena.hpp:117–122, 551–568`) | `OrganPort[6]` (`continuum_regions_organs.hpp:898–988`) | `DEFERRED` (interface preserved) | `DEFERRED` (interface preserved) | `DEFERRED` (interface preserved) | Explicitly deferred in Review 1 & 2; boundary & trust state preserved. |

> **Unified Backend Contract (`backend_interface.hpp`):** All three backends ([backend_cpu.hpp](src/continuum/backends/backend_cpu.hpp), [backend_cuda.hpp](src/continuum/backends/backend_cuda.hpp) + [backend_cuda.cu](src/continuum/backends/backend_cuda.cu), and [backend_metal.hpp](src/continuum/backends/backend_metal.hpp) + [backend_metal.metal](src/continuum/backends/backend_metal.metal) / [backend_metal.mm](src/continuum/backends/backend_metal.mm)) are unified onto the single canonical [backend_interface.hpp](src/continuum/backends/backend_interface.hpp) (`IContinuumBackend`, `BackendKind::{CPU_REF, CUDA_GPU, METAL_GPU}`, `OpPlacement`, `BackendPlacementTable`, `EquivalenceContract`, `ContinuumV2State`), with all standalone `#if !__has_include("backend_interface.hpp")` fallback blocks removed (`[UNCOMPILED / UNEXECUTED]`).

---

## 3. Data Ownership, Residency & Transfer/Synchronization Boundaries

One canonical logical state (`NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `DimGroupPage`, `ColdSummaryPage`, `IdMapTable`, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `RunnableFrontier`) is executed across three physical memory models without per-step full-state transfers or per-activation host synchronization:

### 3.1 Discrete VRAM Residency (CUDA — x299 RTX 3080 Ti `cuda:0` & RTX 3060 `cuda:1`)
- **Single-GPU Domain:** Each individual resides wholly in one 12 GiB GPU VRAM domain (`cuda:0` or `cuda:1`); multi-GPU sharding of one individual is deferred.
- **Persistent Device Ownership (`CudaDeviceArenaView`):** All SoA page pools, open-addressing `IdMapEntry` hash tables, double-buffered `frontier_in` / `frontier_out` / `frontier_compacted` queues, `NodeDeltaRecord`s, per-node device accumulators, `MorphoProposal` rings, and `AccountingStats` remain persistent in discrete VRAM across consecutive native steps (`step_resident_chain`).
- **Incremental Dirty-Page Sync & Pinned Staging:** `DirtyPageTracker` (`backend_cuda.hpp:215–264`) tracks per-page bidirectional `h2d` / `d2h` dirty flags, and `PinnedStagingBuffers` (`cudaMallocHost`) stages only bounded sensory `WorkItem`s, `MorphoProposal`s, `NodeDeltaRecord`s, and `AccountingStats` across three explicit streams (`compute_stream_`, `h2d_stream_`, `d2h_stream_`) ordered by `cudaEvent_t` barriers.

### 3.2 Apple Silicon Unified Memory Discipline (Metal — M5 Pro 64 GiB)
- **Unified RAM $\ne$ Free Synchronization:** Although CPU and GPU share physical LPDDR5/SLC memory on Apple Silicon, reading or mutating buffers mid-command-buffer creates data races and cache-coherency stalls.
- **Dual Residency Policies (`MetalStoragePolicy`, `backend_metal.hpp:117–124`):**
  - `PRIVATE_HOT_WITH_SHARED_RING` (default): Hot SoA page pools live in `MTLResourceStorageModePrivate` to eliminate CPU cache-snooping overhead on hot kernels, with explicit blit staging from `MTLResourceStorageModeShared` rings (`WorkItem`, `MorphoProposal`, `NodeDeltaRecord`, `AccountingStats`).
  - `UNIFIED_SHARED_ZERO_COPY` (diagnostic comparator): Hot pools reside in `MTLResourceStorageModeShared`, strictly barrier-governed.
- **Single-Command-Buffer Multi-Step Encoding:** Dependent compute passes (`compact_and_schedule -> geom_predict_resolve -> hist_attn_deref -> frontier_propagate_and_fork -> retro_causal_traverse -> plasticity_geom_and_propose`) are encoded into **one** `MTLCommandBuffer` separated by `memoryBarrierWithScope:MTLBarrierScopeBuffers`. `waitUntilCompleted` is issued **only** at sensory ingress, morpho-commit, or checkpoint/snapshot boundaries (`flush_and_wait`).

### 3.3 Host$\leftrightarrow$Device Transfer & Synchronization Boundary Table

| Lifecycle Boundary | Frequency | Direction | Exact Transferred Payload | Synchronization Primitive |
|---|---|---|---|---|
| **Initialization / Restore** | Once per run/restore | H $\to$ D | Initial active SoA pages, `IdMapEntry` tables, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `ContinuumConfigV2` | CUDA `ev_h2d_done_`; Metal blit + barrier |
| **Sensory / Control Ingress** | Per external event (optional quiet ticks = `0` B) | H $\to$ D | Bounded sensory `WorkItem` ingress slice + dirty `ContinuumConfigV2`/`RegionV2` control updates | CUDA `h2d_stream_` + `ev_h2d_done_`; Metal `Shared` ring write before command encode |
| **Resident Native Loop (`K` steps)** | Continuous (`K >= 1` steps) | **None (0 B PCIe)** | **Zero** host transfers, **zero** per-activation kernel launches, **zero** prediction readbacks | Device-only double-buffered frontier + `MTLBarrierScopeBuffers` / CUDA stream order |
| **Morphogenesis Commit** | Only when `d_proposal_count > 0` | D $\to$ H then H $\to$ D | **D$\to$H:** active `MorphoProposal` slice (`<= max_morpho_proposals`). **H$\to$D:** only dirty `NodePage`/`DimGroupPage`/`EdgePage`/`IdMapEntry` pages | CUDA `ev_compute_done_` -> `readback_proposals` -> `upload_dirty_pages`; Metal `flush_and_wait(true, false)` |
| **Observation / `SC19V3` Checkpoint** | Periodic (e.g., 100s–1000s ticks) | D $\to$ H | Dirty `d2h` pages + `AccountingStats` (`host_to_device_bytes`, `device_to_host_bytes`) | Explicit `synchronize()` / `flush_and_wait(true, true)` -> `download_dirty_pages` / `download_hot_pages` |

---

## 4. Operator Batching, Fairness & Concurrent Mutation Contracts

### 4.1 Native Selection vs Physical Scheduling
- Native modulation (`RegionV2::mod_local`), local laws, uncertainty, and `TrajectoryPage::cadence_scale` / `next_ready_time` determine *which* trajectories/forks are eligible and compute their `priority` and `prob_env` (`sc_exploration_priority`).
- The physical scheduler **never** overwrites `priority` or collapses independent cadences into a globally synchronous round. It strictly filters `ready_time <= now && expire_time > now`, compacts ready `WorkItem`s into homogeneous `(op_type, dim_group_id)` `WorkBatchHeader` buckets (`continuum_math_common.hpp:62–69`), and dispatches `batch_size >= 1`.

### 4.2 Protected Rare-Priority Lane (Anti-Starvation)
- Rare high-salience exceptions, critical retrospective contradictions, and pinned alternatives set `WorkItem::is_rare_protected = 1`.
- During frontier compaction (`compact_and_schedule`), protected items are placed in a guaranteed prefix of each `WorkBatchHeader` (`rare_lane_count`, bounded by `rare_protected_quota_per_batch`) and dispatched **immediately** even if `item_count == 1`. Batch-filling heuristics cannot silently drop or indefinitely defer rare alternatives.
- Any capacity saturation increments explicit counters in `AccountingStats` (`frontier_overflow_dropped`, `frontier_expired`, `seg_msgs_dropped`, `morpho_proposals_dropped`) — **zero silent loss**.

### 4.3 Concurrent Mutation & Reduction Modes
When multiple concurrently progressing trajectories/forks hit the same shared `NodePage` slot during `OP_PLASTICITY_GEOM_UPD` or `OP_RETRO_CAUSAL_TRAVERSE`, behavior is governed explicitly by `ContinuumConfigV2::deterministic_reduction` (`continuum_arena.hpp:635`, `continuum_math_common.hpp:206–215`):

1. **`deterministic_reduction == 1` (Canonical Parity Mode):** Each work item writes an independent `NodeDeltaRecord` (`node_logical_id`, `act_logical_id`, `lr_eff`, `err_norm`, `d_embed`, `d_y_proto`, `d_fatigue`, `d_meta_tag`). At batch commit, deltas are sorted and reduced in canonical `(node_logical_id, act_logical_id)` order before updating `NodePage` / `DimGroupPage`. Eliminates thread-scheduling race nondeterminism.
2. **`deterministic_reduction == 0` (Fast Device Atomic Mode):** Kernels accumulate directly into device-resident per-node arrays (`d_node_embed_accum`, `d_node_yproto_accum`, `d_node_fatigue_accum`, `d_node_meta_accum`, `d_node_err_accum`, `d_node_accum_hits`) via device atomics and normalize at the batch commit barrier.

### 4.4 `EquivalenceContract` & Permitted Nondeterminism

| Check Tier | Contract Requirement | Permitted Difference |
|---|---|---|
| **Identity, Provenance & Control Decisions** (`deterministic_reduction = 1`) | Exact match across CPU / CUDA / Metal: `0` mismatches on `logical_id`, `generation`, `status`, `causal_succ_ids`, `MorphoProposal` kind/targets, `FreezeMask` gating, and drop/overflow counters. | **Zero** integer or branching divergence permitted for identical inputs & seeds. |
| **Single-Op & Single-Step FP Parity** (`-fno-fast-math -ffp-contract=off` / `--fmad=false`; Metal `MetalBackendConfig::enable_fast_math = false` default) | Element-wise comparison of `z_next`, affinity scores, factor weights, `NodeDeltaRecord`s, and updated SoA floats (`EquivalenceContract::single_step_f32_tol`, `backend_interface.hpp:223`). | `max_abs_diff <= 1e-4f` (multi-step rollout bound `multi_step_f32_tol = 5e-3f` at `backend_interface.hpp:227`; Metal `enable_fast_math = true` is an explicit diagnostic-only override). |
| **Multi-Step `deterministic_reduction = 0` Fast Atomic Mode** | Statistical/behavioral trajectory equivalence under non-associative `atomicAdd` reduction order. | Bounded FP accumulation drift (`<= 1e-3` over short windows); must never alter `OBSERVED` truth or violate `Handle64` invariants. |

---

## 5. `SC19V3` Checkpoint & Schema Migration Design

`SC19V2` ([continuum_serialize.hpp](src/continuum/continuum_serialize.hpp)) serialized fixed-capacity `ContinuumState` slabs (`MAX_NODES=192`, `MAX_ACTIVATIONS=4096`). `SC19V3` extends the padding-free binary + FIPS SHA-256 + atomic `tmp->fsync->rename` contract to support **living capacity expansion, geometry growth, and cross-host segment repartitioning without resetting the individual**:

1. **Header & Schema Metadata (`Sc19V3Header` in [continuum_v2_serialize.hpp](src/continuum/continuum_v2_serialize.hpp)`L317–340`):**
   - Magic `"SC19V3\0\0"`, `schema_version` (`3`), `substrate_id` (`SC19_SUBSTRATE_CONTINUUM_V2 = 106`), `geom_version`, `law_version`, `active_region_count`, `active_segment_count`, `tick`, `native_time`, `next_logical_id`, `flags`, `reserved`, `ResourceBudget` (`budget`: `max_node_pages`, `max_act_pages`, `max_traj_pages`, `max_edge_pages`, `max_cold_pages`, `max_dim_group_pages`, `max_frontier_items`, `max_pending_preds`, `max_seg_messages`, `max_morpho_proposals`, `max_weak_forks_per_traj`, `max_horizon_cap`), `AccountingStats` (`accounting`), `ContinuumConfigV2` (`config`), `core_payload_bytes`, `morpho_payload_bytes`, `node_count`, `edge_count`, and triple SHA-256 verification digests (`core_sha256`, `morpho_sha256`, `envelope_sha256`). (Page pools, `IdMapTable`s, `Rng`, and `RunningStatsV2` are written field-by-field in the deterministic payload sections.)
2. **Stable Logical Identity & `IdMapTable`:**
   - Every `Node`, `Activation`, `Trajectory`, and `Edge` stores monotonic never-reused `uint64_t logical_id` + `uint32_t generation`.
   - `IdMapTable` (or deterministic rebuild from serialized active pages + `MERGED_TOMBSTONE` slots) maps `logical_id -> (page_idx, slot_idx, generation, flags)` in `O(1)`. Stale handles fail generation checks rather than silently aliasing recycled slots.
3. **Immutable Historical Identity vs Present Remap:**
   - `ActivationPage` and `ColdSummaryPage` serialize `orig_node_logical_id` and `orig_geom_version` (never overwritten on merge/split).
   - `NodeRemapRecord` table (`old_node_logical_id`, `new_node_logical_id`, `from_geom_version`, `to_geom_version`, `native_time`) and per-page `DimGroupPage` records (`group_id`, `node_page_idx`, `geom_version`, `active_dims`, `coords`, `velocity`, `diag_precision`) preserve historical interpretability across dimensional growth and node merges.
4. **In-Flight Frontier, Pending Evidence & Control State:**
   - Serializes active `RunnableFrontier` `WorkItem`s, `PendingPrediction`s, `SegmentMessageV2`s, `MorphoProposal`s, `RegionV2`s (including `enabled_law_mask`, `investigator_fixed`, `freeze_mask`, decoupled `omega_phase`/`cadence_rate`/`tau_sens`), `SlowManifoldV2`, and `OrganPortV2` trust state.
5. **Migration & Repartitioning Rules (Zero Reset):**
   - **Capacity growth on load:** Loading a `SC19V3` file saved with `max_node_pages = 8` into a runtime configured with `max_node_pages = 32` (or `max_dim_group_pages = 16 -> 64`) allocates the larger page vector, preserves all loaded pages at identical `page_idx`/`slot_idx`, and expands `IdMapTable` capacity cleanly.
   - **Segment repartitioning:** Changing `MAX_SEGMENTS_V2` / segment count remaps `PhysicalSegmentV2::local_node_pages` and `NodePage::segment_id` while leaving `logical_id`, `generation`, `RegionV2` memberships, and `IdMapTable` intact.
   - **`SC19V2 -> SC19V3` Compatibility:** A dedicated one-way upgrader (or clean v2 lineage root) assigns monotonic `logical_id`s and `generation = 1` to v1 slots, converts `FutureBranch[3]` into `WEAK_SPECULATIVE` trajectories, and links `parent_act_id` -> `causal_succ_ids` explicitly.

---

## 6. Documented GPU Implementation Challenges & Shared Architectural Changes

Designing CUDA (`sm_86`) and Metal backends concurrently forced five concrete revisions to the shared `ContinuumCore v2` architecture:

1. **Warp / SIMD Divergence in Variable-Depth Retrospective Walks:**
   - *Challenge:* Recursive DFS backwards through variable-length `Activation` parent links causes severe warp divergence and stack overflow on GPU threads.
   - *Shared Change:* Replaced `act_id + 1` heuristics and recursive walks with explicit bounded `causal_succ_ids[CAUSAL_SUCC_CAP]` indices (`continuum_arena.hpp:346`) and an iterative breadth-first worklist (`OP_RETRO_CAUSAL_TRAVERSE`, bounded by `retro_max_depth`), dispatched as homogeneous `WorkBatchHeader`s.
2. **Irregular Per-Trajectory Execution vs Coalesced Warps:**
   - *Challenge:* Assigning 1 GPU thread per variable-depth trajectory causes divergent branching across `predict`, `deref`, `retro`, and `morpho`.
   - *Shared Change:* Decomposed trajectory execution into typed `WorkItem`s compacted by `(op_type, dim_group_id)` (`continuum_math_common.hpp:30–69`), enabling coalesced warps/SIMD-groups across trajectories while protecting rare items via `is_rare_protected`.
3. **Hot-Node Concurrent Plasticity Write Hazards:**
   - *Challenge:* Concurrent trajectories resolving to the same popular `NodePage` slot race on `embed`, `y_proto`, `fatigue`, and `meta_tag`.
   - *Shared Change:* Introduced `NodeDeltaRecord` (`continuum_math_common.hpp:206–215`) for deterministic canonical reduction alongside an explicit opt-in fast device atomic mode (`deterministic_reduction = 0`, `d_node_*_accum` in `backend_cuda.hpp:184–189`).
4. **Metal Variable SIMD-Group Width (`[[threads_per_simdgroup]]`):**
   - *Challenge:* CUDA `sm_86` assumes 32-lane warps, whereas Apple Silicon GPUs expose hardware-dependent SIMD widths (`caps_.min_simd_width` / `max_simd_width` via `pipelineState.threadExecutionWidth`).
   - *Shared Change:* Avoided hardcoded 32-lane masks in the shared contract (`DIM_TILE = 16`, `NODE_PAGE_CAP = 64`), binding Metal reductions and worklist compaction to `[[threads_per_simdgroup]]` and `simdgroup_barrier(mem_flags::mem_threadgroup)`.
5. **Runtime Capacity Growth & Dimensional Expansion Without Device `malloc`:**
   - *Challenge:* Fixed compile-time arrays (`192`/`4096`/`256`) block lifelong growth, while per-node device heap allocation fragments VRAM and destroys coalescing.
   - *Shared Change:* Adopted fixed-tile SoA pages (`NodePage`, `DimGroupPage`, `ColdSummaryPage`) with hybrid device-propose (`MorphoProposal`) / host-commit page allocation (`continuum_arena.hpp:262–396`, `continuum_math_common.hpp:74–100`).

---

## 7. Law Frequency, Specialization & Deferred Items

### 7.1 Heterogeneous Law Frequency & Specialization
`LocalLawV2` (`continuum_arena.hpp:70–77`) defines 6 distinct operators that **do not need to run every tick or in every region**:
- **High-cadence sensory/geometric loop:** `LAW_FAST_SENS` (governed by `tau_sens`) and `LAW_GEOM_FLOW` (governed by `cadence_rate`) advance on active sensory and frontier ticks.
- **Independent oscillatory phase:** `LAW_PHASE_BIND` rotates at `omega_phase` (strictly decoupled from `cadence_rate` and `tau_sens`).
- **Event-triggered error/contradiction refinement:** `LAW_PRED_CODE` and `LAW_RETRO_CREDIT` fire conditionally on `PendingPrediction` surprise / contradiction (`OP_RETRO_CAUSAL_TRAVERSE`).
- **Low-sensory-load consolidation:** `LAW_CONSOL_SLOW` operates primarily in `OP_QUIET_CONSOLIDATE` during quiet periods.
- **Native specialization & dormancy:** Each `RegionV2` maintains `law_logits[NUM_LAWS_V2]`, `enabled_law_mask`, and `investigator_fixed` so regions can natively specialize, blend compatible laws, render unused laws dormant, or accept Vivarium interventions without forcing incompatible laws into one monolithic update.

### 7.2 Explicitly Deferred Items
1. **External Pretrained & Embodied Organs (`OrganPortV2`):** Live LLM forward passes, live camera feeds (`I40`), and physical robotics (`I41`) are explicitly **DEFERRED** per Review 1 & 2. The extensible `OrganPortV2` boundary (`trust_evidence`, `trust_weight`, `expr_threshold`, `expr_habituation`, `align_gain`, `last_proposal` in `continuum_arena.hpp:551–568`) is preserved intact.
2. **Multi-GPU Sharding of a Single Individual:** Splitting one individual across x299 `cuda:0` + `cuda:1` is **DEFERRED**; each GPU hosts independent individuals or cohorts in its own 12 GiB VRAM domain.
3. **Compilation, Benchmarking, Tuning & Live Execution:** Strictly **DEFERRED** pending separate owner authorization.

---

## 8. Prepared Unexecuted Future Verification Plan (`[DO NOT EXECUTE]`)

> **WARNING:** The following staged verification plan is **prepared for future use only**. **DO NOT EXECUTE** any compiler, binary, GPU kernel, or host test until explicit owner authorization is granted.

### Stage 0 — Staged Cross-Host Clean Compilation Check
- **Targets:**
  - **M5 Pro:** `clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra` (CPU reference + Objective-C++/Metal `backend_metal.mm` with runtime `newLibraryWithSource` MSL check on `backend_metal.metal`).
  - **x299 (`sm_86`):** `nvcc -std=c++17/20 -O3 --fmad=false -arch=sm_86 -Xcompiler -Wall,-Wextra` (`SC_ENABLE_CUDA`, `backend_cuda.cu`).
  - **Lenobox:** `g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off` (CPU reference portability check).
- **Pre-compile gate:** Confirm `backend_interface.hpp` contract checks (`validate_no_silent_fallback() == true` and `EquivalenceContract::is_valid() == true`) across `backend_cpu.hpp`, `backend_cuda.hpp`, and `backend_metal.hpp`, plus `MetalBackendConfig::enable_fast_math = false` default.

### Stage 1 — Deterministic Single-Op & `batch_size = 1` Equivalence Checks
- Unit-test each `SC_HD` primitive (`sc_temporal_depth_weight`, `sc_geom_affinity`, `sc_predict_next_geometry`, `sc_corr_aware_factor_weight`, `sc_exploration_priority`) and each `OpTypeV2` (`1..8`) at `batch_size = 1` and `batch_size = 64` across CPU Reference, CUDA, and Metal.
- **Pass criteria:** `0` integer/identity/status mismatches; FP `max_abs_diff <= 1e-4f` under `deterministic_reduction = 1` (`EquivalenceContract::single_step_f32_tol`, with `enable_fast_math = false` on Metal).
- **Rare-lane anti-starvation check:** Submit mixed batches with `item_count = 1` and `is_rare_protected = 1` alongside saturated standard queues; verify protected items execute within 1 dispatch with zero drops.

### Stage 2 — Causal Semantics, Identity Safety & Multi-Step `SC19V3` Checkpoint Migration Parity
- **Handle64 & Identity Safety:** Allocate -> retire/merge -> recycle physical slot (`generation` increments); assert stale `Handle64` lookup fails cleanly and never aliases the new node; assert `orig_node_logical_id` / `orig_geom_version` remain immutable across `NodeRemapRecord` merges.
- **Causal & Epistemic Purity:** Verify directed `A->B` vs `B->A` edges remain distinct; verify `IMAGINED_FUTURE` / `WEAK_SPECULATIVE` events (`is_imagined_page == 1`) produce zero changes to `OBSERVED` `y_outcome` or `SlowManifoldV2` when observed training is frozen; verify every bit of `FreezeMask` (`FREEZE_WEIGHTS`..`FREEZE_LAW_SELECTION`).
- **`SC19V3` Migration Parity:** Save `SC19V3` checkpoint at `max_node_pages = 8, MAX_SEGMENTS = 8` -> restore into `max_node_pages = 32, MAX_SEGMENTS = 16` -> advance `N` steps -> compare against unexpanded baseline (`0.0` byte/value divergence on identical operations).

### Stage 3 — Concurrent Mutation & Race Condition Verification
- Launch `256` concurrent trajectories + weak forks targeting a single hot node under:
  1. `deterministic_reduction = 1`: Permute `WorkItem` order in `WorkBatchHeader`; assert bit-identical `NodePage` state after canonical `NodeDeltaRecord` reduction.
  2. `deterministic_reduction = 0`: Assert zero lost updates (`hits == expected_hits`), finite outputs, and bounded numerical drift vs mode `1`.
- Run CUDA `compute-sanitizer --tool racecheck` on x299 and Metal Shader Validation on M5 Pro to rule out shared/threadgroup memory hazards.

### Stage 4 — Device Residency & Transfer Byte Accounting
- Execute `K = 1,000` resident quiet + sparse sensory steps on CUDA and Metal; assert `AccountingStats::host_to_device_bytes` and `device_to_host_bytes` equal **only** sensory ingress, emitted `MorphoProposal` slices, dirty-page commits, and end-of-window checkpoint readback (confirming `0` full-state per-step transfers and `0` silent CPU fallbacks).

### Stage 5 — Whole-Medium Scaling & Scientific Cognitive Validation (Later Separate Charter)
- Only after Stages 0–4 pass: profile `B x N` wall-clock latency, warp/SIMD occupancy, hot/cold `ColdSummaryPage` recall fidelity, and Seeds A–D ablations (`WEAK_SPECULATIVE` vs continuous particle field, `sc_corr_aware_factor_weight` vs un-dedup, variable depth vs `K=3`) on `MorphoWorld` and cached vision streams, keeping all `ContinuumCore v2` measurements strictly separated from historical `HTLF` benchmarks.
