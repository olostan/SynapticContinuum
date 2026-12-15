# ContinuumCore v2 — Canonical Architecture Reference & Unexecuted Verification Plan

> **STRICT STATUS NOTICE (`[ARCHITECTURAL CODE & DOCS — UNCOMPILED / UNEXECUTED]`)**  
> Per [PR #86 Review 1 (`7724020289`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724020289) and [Review 2 GPU Amendment (`7724207281`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724207281), this phase is **code and documentation only**. All `ContinuumCore v2` (`so19::continuum::v2`) source files and backend contracts are **uncompiled and unexecuted** pending separate owner authorization. **Zero** compilation, test, kernel launch, parity, or speedup claims are made for `ContinuumCore v2`.

- **Campaign:** EXP-0012 SO-19 ([Issue #85](https://github.com/olostan/SynapticContinuum/issues/85), [SO19_DECISION_LOG.md#D014](SO19_DECISION_LOG.md))
- **Idea Commons Provenance:** [geometric-trajectory-fields-and-weak-forks.md](../../ideas/geometric-trajectory-fields-and-weak-forks.md) (Seeds A–D + Hardware Co-Design)
- **v2 Implemented Architecture on Disk (`[UNCOMPILED / UNEXECUTED]`):**
  - [continuum_arena.hpp](src/continuum/continuum_arena.hpp) (`so19::continuum::v2`: paged SoA arenas, `Handle64`, `IdMapTable`, `DimGroupPage`, `ColdSummaryPage`, `NodeRemapRecord`, `PendingPrediction`, `DomainOwner`, `DomainOwnership`, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `OrganPortV2`, `ResourceBudget`, `AccountingStats`, `ContinuumConfigV2`)
  - [continuum_math_common.hpp](src/continuum/continuum_math_common.hpp) (`so19::continuum::v2`: `OpTypeV2`, `WorkItem` with `dep_act_id`/`expected_traj_gen`/`stage_phase`, `WorkBatchHeader`, `MorphoProposal`, `SC_HD` math primitives, `NodeDeltaRecord`)
  - [continuum_canonical_ops.hpp](src/continuum/continuum_canonical_ops.hpp) (`[UNCOMPILED / UNEXECUTED]`: single canonical multi-backend transition contract across CPU/CUDA/Metal — `sc_canon_multigroup_dist2`, `sc_canon_predict_geometry_with_transition`, `sc_canon_slow_manifold_eval`, `sc_canon_update_region_mod_and_laws`, `sc_canon_next_ready_time`, `sc_canon_eval_weak_fork_decision`, `sc_canon_pending_pred_matches`, disjoint even/odd host/device IDs, `ACT_FLAG_*`, `WFLAG_*`)
  - [continuum_v2_engine.hpp](src/continuum/continuum_v2_engine.hpp) (`ContinuumV2Engine`, staged `predict_for_sensory_event` -> `ground_sensory_outcome` -> `advance_native_work`, `sync_for_host_boundary`, `IContinuumBackend*` dispatch, read-only `inspect_snapshot_json`)
  - [continuum_v2_serialize.hpp](src/continuum/continuum_v2_serialize.hpp) (`SC19V3`, `Sc19V3Header`, `MigrationOptionsV3`, `MigrationReportV3`, `migrate_and_restore_v3`, `V2ImportReport`, non-mutating `import_sc19_v2_to_v3`)
  - [so19_vivarium_continuum_v2.cpp](src/so19_vivarium_continuum_v2.cpp) (`SO19_CONTINUUM_V2` runtime, `--backend cpu|cuda|metal`, `--import-v2-ckpt`, staged prediction publication, coherent `sync_for_host_boundary` readbacks, 16 Vivarium v2 controls, `SC19V3` migration & parity CLI)
  - [Makefile](src/continuum/Makefile) (`cpu`, `cuda`, `metal` build definitions; uncompiled)
- **Unified Backends (`IContinuumBackend`, `BackendPlacementTable`, `EquivalenceContract` — all unified on `backend_interface.hpp`, `[UNCOMPILED / UNEXECUTED]`):**
  - [backend_interface.hpp](src/continuum/backends/backend_interface.hpp) (`BackendKind::{CPU_REF, CUDA_GPU, METAL_GPU}`, `OpPlacement`, `BackendPlacementTable`, `EquivalenceContract`, `SensoryIngressPacket`, `BimodalReadout`, `ContinuumV2State`, `IContinuumBackend` with `execute_resident_chain`, `query_next_ready_time`, `ingest_event_to_device`, `commit_deltas_resident`)
  - [backend_cpu.hpp](src/continuum/backends/backend_cpu.hpp) (`CpuContinuumBackend` canonical CPU reference backend)
  - [backend_cuda.hpp](src/continuum/backends/backend_cuda.hpp) + [backend_cuda.cu](src/continuum/backends/backend_cuda.cu) (`CudaContinuumBackend`, persistent discrete VRAM `CudaDeviceArenaView`, `DirtyPageTracker`, `PinnedStagingBuffers`, `HostArenaMirror`, warp-cooperative `sm_86` kernels incl. `k_cuda_weak_fork_eval`, `k_cuda_commit_deltas` / `cuda_launch_commit_deltas`, `cuda_launch_ingest_sensory_packet`)
  - [backend_metal.hpp](src/continuum/backends/backend_metal.hpp) + [backend_metal.metal](src/continuum/backends/backend_metal.metal) + [backend_metal.mm](src/continuum/backends/backend_metal.mm) (`MetalContinuumBackend`, `MetalStoragePolicy`, `MetalDeviceCaps`, `MetalStepResult`, MSL compute shaders via `newLibraryWithSource:` incl. `k_metal_weak_fork_eval`, `k_metal_commit_deltas`, `k_metal_ingest_sensory_event`)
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
| **Runtime-extensible paged SoA arenas & `ResourceBudget`** | `NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `ColdSummaryPage`, `DimGroupPage`, `ResourceBudget` (`continuum_arena.hpp:283–613`) | Fixed `MAX_NODES=192`, `MAX_ACTIVATIONS=4096` (`continuum_types.hpp:42–54`) | `NATIVE_DEVICE` (page ops) / `HOST_ONLY_EXPLICIT` (page growth) | `NATIVE_DEVICE` (`CudaDeviceArenaView` VRAM pools) / `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (growth via `ensure_capacity`) | `NATIVE_DEVICE` (`PRIVATE_HOT_WITH_SHARED_RING` or `UNIFIED_SHARED_ZERO_COPY`) / `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | Unified via `backend_interface.hpp` + `continuum_canonical_ops.hpp` (`[UNCOMPILED / UNEXECUTED]`). |
| **Generation-safe `Handle64`, `O(1)` `IdMapTable` & disjoint host/device IDs** | `Handle64`, `IdMapEntry`, `IdMapTable`, `next_host_logical_id` (even), `next_device_logical_id` (odd) (`continuum_arena.hpp:162–269`; `backend_interface.hpp:406–432`) | Modulo slot hint + linear scan (`continuum_types.hpp:478–555`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (device-readable lookup & odd `d_next_device_logical_id`) / `HOST_ONLY_EXPLICIT` (rehash) | `NATIVE_DEVICE` (lookup & odd device IDs) / `HOST_ONLY_EXPLICIT` (rehash) | Eliminates modulo aliasing & host/device ID collisions. |
| **Continuous latent geometry prediction `z_next = F(...)` & multi-`DimGroup` soft resolution (Seed A)** | `OP_GEOM_PREDICT_RESOLVE`, `sc_canon_predict_geometry_with_transition`, `sc_canon_multigroup_dist2`, `EdgePage::delta_z` (`continuum_canonical_ops.hpp:76–131`; `continuum_math_common.hpp:32`) | `project_query_embed` + nearest `Node::embed[16]` (`continuum_attention.hpp:75–95, 348–679`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`k_cuda_geom_predict_resolve` + `MORPHO_SPROUT_SHADOW`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`k_metal_geom_predict_resolve`) | Incorporates `Edge::delta_z` & extra `DimGroupPage`s; preserves unrepresented gaps (`MORPHO_SPROUT_SHADOW`); `affinity != prob_env`. |
| **Historical attention, cross-trajectory deref, `SlowManifoldV2` & `ColdSummaryPage` fallback (Seed C)** | `OP_HIST_ATTN_DEREF`, `sc_canon_slow_manifold_eval`, `sc_corr_aware_factor_weight`, `ColdSummaryPage`, `k_deref_trajectories` (`continuum_canonical_ops.hpp:136–160`; `continuum_arena.hpp:403–417, 651`) | `historical_associative_attention` (`continuum_attention.hpp:348–679`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`k_cuda_hist_attn_deref`) | `NATIVE_DEVICE` (`k_metal_hist_attn_deref`) | Uses visit-specific `h_carry`/`m_snap`, relative causal depth, bimodal `(y_mode1, y_mode2, p_mode1)`, `SlowManifoldV2` blend, and cold fallback (`cold_summary_hits`). |
| **Independent trajectory frontier, `dep_act_id` staging & variable-depth horizons (Seed B)** | `OP_FRONTIER_PROPAGATE`, `WorkItem::{dep_act_id, expected_traj_gen, stage_phase}`, `sc_canon_next_ready_time`, `sc_temporal_depth_weight` (`continuum_math_common.hpp:44–72`; `continuum_canonical_ops.hpp:239–242`) | Single `current_traj_id` + fixed `K_HORIZONS=3` `FutureBranch[3]` (`continuum_types.hpp:39–40, 161–169`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`k_cuda_work_compact_and_schedule`, `k_cuda_frontier_propagate_and_fork`) | `NATIVE_DEVICE` (`k_metal_work_compact_and_schedule`, `k_metal_frontier_propagate_and_fork`) | Per-trajectory concurrency guard in compaction; zero silent drop past `max_batches`; protected rare lane. |
| **Weak speculative forks as dedicated runnable processes (Seed D)** | `OP_WEAK_FORK_EVAL`, `sc_canon_eval_weak_fork_decision`, `TrajectoryStatusV2::WEAK_SPECULATIVE`, `branched_from_act_id` (`continuum_canonical_ops.hpp:247–261`; `continuum_arena.hpp:92, 429`) | Passive `FutureBranch[3]` & dormant `manage_trajectory_lifecycle` (`continuum_retrospective.hpp:341–495`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (dedicated `k_cuda_weak_fork_eval`) | `NATIVE_DEVICE` (dedicated `k_metal_weak_fork_eval`) | Real `Trajectory` records (never `MORPHO_SPAWN_EDGE`); distinguishes terminal `DORMANT`/`EXPIRE` from contradicted `DEAD_END`. |
| **Runnable retrospective traversal & staged evidence-bound predictions** | `OP_RETRO_CAUSAL_TRAVERSE`, `PendingPrediction::{consumed, event_correlation_id, accept_window}`, `sc_canon_pending_pred_matches`, `BimodalReadout` (`continuum_arena.hpp:488–506`; `continuum_canonical_ops.hpp:264–284`; `backend_interface.hpp:346–356`) | `act_id+1` scan & `retrospective_revise_and_branch` (`continuum_retrospective.hpp:496–732`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`k_cuda_retro_causal_traverse`, bounded BFS worklist) | `NATIVE_DEVICE` (`k_metal_retro_causal_traverse`, bounded BFS worklist) | `predict_for_sensory_event` completes prediction BEFORE publishing `AgentPrediction` and BEFORE `ground_sensory_outcome` reveals `y_obs`; `OBSERVED` `y_outcome` write-once (`ACT_FLAG_GROUNDED`). |
| **Local plasticity, 6D modulation, law adaptation & device-resident delta commit** | `OP_PLASTICITY_GEOM_UPD`, `sc_canon_update_region_mod_and_laws`, `commit_deltas_resident()`, `NodeDeltaRecord` (`continuum_canonical_ops.hpp:168–234`; `backend_interface.hpp:532`) | Direct in-place `update_node_geometry_and_plasticity` (`continuum_morpho.hpp:721–957`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`k_cuda_plasticity_geom_and_propose` + device-resident `cuda_launch_commit_deltas`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`k_metal_plasticity_geom_and_propose` + `k_metal_commit_deltas`) | Updates all 6 `mod_local[0..5]`, adapts `law_logits` (when `!investigator_fixed`), honors all 9 `FreezeMask` bits; device-resident deterministic reduction. |
| **Sparse cross-segment message routing & delivery** | `OP_SEGMENT_MSG_DELIVER`, `PhysicalSegmentV2`, `SegmentMessageV2` (`continuum_math_common.hpp:38`; `continuum_arena.hpp:536–563`) | `PhysicalSegment[16]` + `SegmentMessage[128]` (`continuum_regions_organs.hpp:339–699`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` (`k_cuda_segment_msg_deliver`) | `NATIVE_DEVICE` | Physical segments stay decoupled from fluid overlapping `RegionV2`s. |
| **Endogenous quiet consolidation, `SlowManifoldV2` & `query_next_ready_time()`** | `OP_QUIET_CONSOLIDATE`, `SlowManifoldV2`, `IContinuumBackend::query_next_ready_time()`, `quiet_cursor` (`continuum_math_common.hpp:39`; `backend_interface.hpp:408, 523`) | `endogenous_quiet_step` (`continuum_regions_organs.hpp:700–885`) | `HOST_ONLY_EXPLICIT` | `HOST_ONLY_EXPLICIT` (`query_next_ready_time()` + coherent host quiet maintenance boundary) | `HOST_ONLY_EXPLICIT` (`query_next_ready_time()` + `encode_quiet_consolidation_pass` / host boundary) | Eliminates `PLACEMENT_VIOLATION` on silence without silent CPU fallback; stratified sampling over `OBSERVED` pages only. |
| **Morphogenesis: sprout, split, merge (`NodeRemapRecord`), dim expansion, dormancy, exception pin** | `MorphoProposal`, `MORPHO_*`, `NodeRemapRecord`, `DimGroupPage` (`continuum_math_common.hpp:77–103`; `continuum_arena.hpp:274–292`) | Host sequential `morphogenetic_step` (`continuum_morpho.hpp:958–1289`) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`proposals` ring -> `readback_proposals` -> host commit + dirty H2D) | `HYBRID_DEVICE_PROPOSE_HOST_COMMIT` (`drain_morpho_proposals` -> host commit) | Avoids device `malloc`/rehash; preserves `orig_node_logical_id` immutability. |
| **Hot-to-cold archival, `SC19V3` checkpointing & `SC19V2 -> SC19V3` import** | `ColdSummaryPage`, `HFLAG_PINNED_EXCEPTION`, `sync_for_host_boundary()`, `import_sc19_v2_to_v3()` (`continuum_arena.hpp:170–172, 403–417`; `continuum_v2_serialize.hpp`) | `SC19V2` fixed-slab binary (`continuum_serialize.hpp`) | `HOST_ONLY_EXPLICIT` | `HOST_ONLY_EXPLICIT` (`sync_for_host_boundary()` -> `download_dirty_pages` + host archive/write) | `HOST_ONLY_EXPLICIT` (`sync_for_host_boundary()` -> `flush_and_wait` + `download_hot_pages`) | Coherent D2H boundary before serialization/snapshot; non-mutating `import_sc19_v2_to_v3` & zero-reset `migrate_and_restore_v3`. |
| **Overlapping fluid regions, 6 local laws & separated temporal controls** | `RegionV2::{law_mix, law_logits, enabled_law_mask, investigator_fixed, freeze_mask, omega_phase, cadence_rate, tau_sens, mod_local}` (`continuum_arena.hpp:511–534`) | `Region[4]` ambient transforms (`continuum_regions_organs.hpp:339–694`) | `NATIVE_DEVICE` | `NATIVE_DEVICE` | `NATIVE_DEVICE` | Decouples oscillator phase (`omega_phase`), frontier cadence (`cadence_rate`), and sensory integration (`tau_sens`). |
| **Granular Vivarium `FreezeMask` & live telemetry** | `FreezeMask` (`FREEZE_WEIGHTS`..`FREEZE_LAW_SELECTION`), `AccountingStats` (`continuum_arena.hpp:146–157, 615–646`) | `global_plasticity_frozen`, `global_morphology_frozen` (`continuum_types.hpp:403–404`) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | `NATIVE_DEVICE` (mask check) + `HOST_ONLY_EXPLICIT` (controls/snapshots) | Enforces all 9 `FreezeMask` bits across CPU/CUDA/Metal + explicit `pending_preds_expired/bound`, `cold_summary_hits`, `convergence_events`. |
| **External LLM / vision / embodied organs** | `OrganPortV2`, `OrganRoleV2` (`continuum_arena.hpp:138–143, 578–595`) | `OrganPort[6]` (`continuum_regions_organs.hpp:898–988`) | `DEFERRED` (interface preserved) | `DEFERRED` (interface preserved) | `DEFERRED` (interface preserved) | Explicitly deferred in Review 1–3; boundary & trust state preserved. |

> **Unified Backend & Canonical Semantics Contract (`backend_interface.hpp` + `continuum_canonical_ops.hpp`, `[UNCOMPILED / UNEXECUTED]`):** All three backends ([backend_cpu.hpp](src/continuum/backends/backend_cpu.hpp), [backend_cuda.hpp](src/continuum/backends/backend_cuda.hpp) + [backend_cuda.cu](src/continuum/backends/backend_cuda.cu), and [backend_metal.hpp](src/continuum/backends/backend_metal.hpp) + [backend_metal.metal](src/continuum/backends/backend_metal.metal) / [backend_metal.mm](src/continuum/backends/backend_metal.mm)) share ONE canonical state contract ([backend_interface.hpp](src/continuum/backends/backend_interface.hpp)) and ONE canonical transition contract ([continuum_canonical_ops.hpp](src/continuum/continuum_canonical_ops.hpp)), with zero standalone fallback enums and zero silent CPU fallback.

> **Explicit Capacity Note — Runtime-Extensible Pages vs Fixed Region/Segment Upper Bounds (`[UNCOMPILED / UNEXECUTED]`):** `NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `ColdSummaryPage`, and `DimGroupPage` grow dynamically at runtime up to configurable `ResourceBudget` ceilings (and expand live on `SC19V3` restore via `migrate_and_restore_v3`). By contrast, overlapping regions (`MAX_REGIONS_V2 = 8`) and physical locality segments (`MAX_SEGMENTS_V2 = 32`) remain bounded compile-time upper caps (`active_region_count <= 8`, `active_segment_count <= 32`) in this architectural phase, while segment node-page overflow beyond `local_node_pages[8]` expands dynamically via `ContinuumV2State::seg_extra_node_pages` (mirrored as CSR offsets `d_seg_extra_pages` / `d_seg_extra_offsets` on CUDA).

---

## 3. Data Ownership, Residency & Transfer/Synchronization Boundaries (`[UNCOMPILED / UNEXECUTED]`)

One canonical logical state (`ContinuumV2State`: `DomainOwnership`, `NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `DimGroupPage`, `ColdSummaryPage`, `IdMapTable`, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `RunnableFrontier`, `BimodalReadout`, `next_host_logical_id`, `next_device_logical_id`, `quiet_cursor`) is executed across three physical memory models without per-step full-state transfers or per-activation host synchronization:

### 3.1 Explicit `DomainOwnership`, Disjoint ID Ranges & Resident Execution (`[UNCOMPILED / UNEXECUTED]`)
- **Single-Owner Domain Protocol (`DomainOwnership` in `continuum_arena.hpp:118–136`):** Six explicit domains (`hot_pages`, `frontier`, `id_maps`, `regions_mod`, `deltas`, `proposals`) each track `DomainOwner::{HOST, DEVICE, COHERENT_SHARED}` alongside monotonic version counters (`hot_pages_ver`, `frontier_ver`, `id_maps_ver`, `regions_mod_ver`), preventing host/device split-brain overwrites.
- **Disjoint Logical ID Allocation (`backend_interface.hpp:406–432`, `continuum_canonical_ops.hpp:14–17`):**
  - Host allocates **EVEN** IDs (`2, 4, 6, ...`; `next_host_logical_id += 2`).
  - Device allocates **ODD** IDs (`1, 3, 5, ...`; `next_device_logical_id += 2` / `d_next_device_logical_id`).
  - Zero logical-ID collisions between host sensory ingress/morpho commits and device-allocated `Activation`s / `WEAK_SPECULATIVE` `Trajectory` slots.
- **Multi-Wave Device Residency (`execute_resident_chain` & `commit_deltas_resident`):** `IContinuumBackend::execute_resident_chain(max_waves, max_batches_per_wave)` runs consecutive device-resident waves (including device-resident deterministic `commit_deltas_resident()` via `k_cuda_commit_deltas` / `cuda_launch_commit_deltas` and `k_metal_commit_deltas` / `encode_commit_deltas_pass`) without per-wave host delta roundtrips or full-state H2D overwrites.

### 3.2 Discrete VRAM Residency (CUDA — x299 RTX 3080 Ti `cuda:0` & RTX 3060 `cuda:1`)
- **Single-GPU Domain:** Each individual resides wholly in one 12 GiB GPU VRAM domain (`cuda:0` or `cuda:1`); multi-GPU sharding of one individual is deferred.
- **Persistent Device Ownership (`CudaDeviceArenaView`):** All SoA page pools, open-addressing `IdMapEntry` hash tables, double-buffered `frontier_in` / `frontier_out` / `frontier_compacted` queues, `NodeDeltaRecord`s, per-node device accumulators, `MorphoProposal` rings, `d_next_device_logical_id`, `d_min_next_ready_time`, and `AccountingStats` remain persistent in discrete VRAM across consecutive native waves (`execute_resident_chain`).
- **Incremental Dirty-Page Sync & Pinned Staging:** `DirtyPageTracker` (`backend_cuda.hpp:215–290`) tracks per-page bidirectional `h2d` / `d2h` dirty flags, and `PinnedStagingBuffers` (`cudaMallocHost`) stages bounded `CudaSensoryPacket` / `WorkItem` ingress, `MorphoProposal`s, `NodeDeltaRecord`s, scalar `d_min_next_ready_time`, `d_next_device_logical_id`, and `AccountingStats` across three explicit streams (`compute_stream_`, `h2d_stream_`, `d2h_stream_`) ordered by `cudaEvent_t` barriers.

### 3.3 Apple Silicon Unified Memory Discipline (Metal — M5 Pro 64 GiB)
- **Unified RAM $\ne$ Free Synchronization:** Although CPU and GPU share physical LPDDR5/SLC memory on Apple Silicon, reading or mutating buffers mid-command-buffer creates data races and cache-coherency stalls.
- **Dual Residency Policies (`MetalStoragePolicy`, `backend_metal.hpp:88–95`):**
  - `PRIVATE_HOT_WITH_SHARED_RING` (default): Hot SoA page pools live in `MTLResourceStorageModePrivate` to eliminate CPU cache-snooping overhead on hot kernels, with explicit blit staging from `MTLResourceStorageModeShared` rings (`WorkItem`, `MetalSensoryEventPacket`, `MorphoProposal`, `NodeDeltaRecord`, `AccountingStats`).
  - `UNIFIED_SHARED_ZERO_COPY` (diagnostic comparator): Hot pools reside in `MTLResourceStorageModeShared`, strictly barrier-governed.
- **Single-Command-Buffer Multi-Step Encoding:** Dependent compute passes (`k_metal_work_compact_and_schedule -> k_metal_geom_predict_resolve -> k_metal_hist_attn_deref -> k_metal_frontier_propagate_and_fork -> k_metal_weak_fork_eval -> k_metal_retro_causal_traverse -> k_metal_plasticity_geom_and_propose -> k_metal_commit_deltas`) are encoded into **one** `MTLCommandBuffer` separated by `memoryBarrierWithScope:MTLBarrierScopeBuffers`. `waitUntilCompleted` is issued **only** at sensory ingress, morpho-commit, host quiet-maintenance, or checkpoint/snapshot boundaries (`flush_and_wait`).

### 3.4 Host$\leftrightarrow$Device Transfer, Ownership & Synchronization Boundary Table (`[UNCOMPILED / UNEXECUTED]`)

| Lifecycle Boundary | Frequency | `DomainOwnership` Transition | Exact Transferred Payload | Synchronization Primitive |
|---|---|---|---|---|
| **Initialization / Restore / `V2->V3` Import** | Once per run/restore | `HOST` $\to$ `DEVICE` (initial upload) | Initial active SoA pages, `IdMapEntry` tables, `RegionV2`, `PhysicalSegmentV2`, `SlowManifoldV2`, `ContinuumConfigV2` | CUDA `ev_h2d_done_`; Metal `upload_full_state` + blit barrier |
| **Bounded Sensory / Control Ingress** | Per external event (`predict_for_sensory_event` / `ground_sensory_outcome`) | Host stages packet $\to$ `DEVICE` executes (0 full-state H2D overwrite) | Bounded `SensoryIngressPacket` / `CudaSensoryPacket` / `MetalSensoryEventPacket` + new `WorkItem`s (`ingest_event_to_device`) | CUDA `h2d_stream_` + `cuda_launch_ingest_sensory_packet`; Metal `k_metal_ingest_sensory_event` |
| **Resident Native Loop (`execute_resident_chain`)** | Continuous (`max_waves >= 1`) | `DEVICE` owns `hot_pages`, `frontier`, `deltas` | **0 B PCIe full-state**; device-resident `commit_deltas_resident` (`k_cuda_commit_deltas` / `k_metal_commit_deltas`) | Device double-buffered frontier + `MTLBarrierScopeBuffers` / CUDA stream order |
| **Host Quiet Maintenance (`OP_QUIET_CONSOLIDATE`)** | Only when frontier is empty (`query_next_ready_time` $\to$ quiet tick) | `DEVICE` $\to$ `HOST` (explicit coherent boundary) $\to$ `DEVICE` | `query_next_ready_time()` scalar (`8 B`); coherent D2H sync for host `SlowManifoldV2` Adam + `ColdSummaryPage` archival + `quiet_cursor`, then dirty H2D | Explicit `sync_for_host_boundary()` / `HOST_ONLY_EXPLICIT` boundary (never `PLACEMENT_VIOLATION`) |
| **Morphogenesis Commit** | Only when `d_proposal_count > 0` | `DEVICE` $\to$ `HOST` commit $\to$ `DEVICE` dirty pages | **D$\to$H:** active `MorphoProposal` slice (`<= max_morpho_proposals`). **H$\to$D:** only dirty `NodePage`/`DimGroupPage`/`EdgePage`/`IdMapEntry` pages | CUDA `ev_compute_done_` -> `readback_proposals` -> `upload_dirty_pages`; Metal `flush_and_wait(true, false)` |
| **Observation / Snapshot / `SC19V3` Checkpoint** | Periodic (e.g., 100s–1000s ticks) | `DEVICE` $\to$ `HOST` (`sync_for_host_boundary()`) | Coherent dirty pages, device-created pages, `IdMapTable`s, `frontier`, `regions`, `AccountingStats`, `next_device_logical_id` | `engine.sync_for_host_boundary()` -> `sync_device_to_host()` / `download_dirty_pages` / `download_hot_pages` |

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

## 5. `SC19V3` Checkpoint, Schema Migration & `SC19V2 -> SC19V3` Import (`[UNCOMPILED / UNEXECUTED]`)

`SC19V2` ([continuum_serialize.hpp](src/continuum/continuum_serialize.hpp)) serialized fixed-capacity `ContinuumState` slabs (`MAX_NODES=192`, `MAX_ACTIVATIONS=4096`). `SC19V3` extends the padding-free binary + FIPS SHA-256 + atomic `tmp->fsync->rename` contract to support **living capacity expansion, geometry growth, and cross-host segment repartitioning without resetting the individual**:

1. **Header & Schema Metadata (`Sc19V3Header` in [continuum_v2_serialize.hpp](src/continuum/continuum_v2_serialize.hpp)):**
   - Magic `"SC19V3\0\0"`, `schema_version` (`3`), `substrate_id` (`SC19_SUBSTRATE_CONTINUUM_V2 = 106`), `geom_version`, `law_version`, `active_region_count`, `active_segment_count`, `tick`, `native_time`, `next_logical_id` (`max(next_host_logical_id, next_device_logical_id)`), `flags`, `reserved`, `ResourceBudget` (`budget`), `AccountingStats` (`accounting`, incl. `pending_preds_expired`, `pending_preds_bound`, `cold_summary_hits`, `convergence_events`), `ContinuumConfigV2` (`config`), `core_payload_bytes`, `morpho_payload_bytes`, `node_count`, `edge_count`, and triple SHA-256 verification digests (`core_sha256`, `morpho_sha256`, `envelope_sha256`).
   - Core payload deterministically serializes `next_host_logical_id`, `next_device_logical_id`, `quiet_cursor`, `ownership` (`DomainOwnership`), `last_readout` (`BimodalReadout`), `Rng`, `RunningScalarStats`, `RegionV2[MAX_REGIONS_V2]`, `SlowManifoldV2`, and `OrganPortV2[MAX_ORGANS_V2]`.
2. **Stable Logical Identity & `IdMapTable`:**
   - Every `Node`, `Activation`, `Trajectory`, and `Edge` stores monotonic never-reused `uint64_t logical_id` + `uint32_t generation`, partitioned across disjoint host (`even`) and device (`odd`) allocators.
   - `IdMapTable` (verified on load and deterministically rebuilt when requested) maps `logical_id -> (page_idx, slot_idx, generation, flags)` in `O(1)`. Stale handles fail generation checks rather than silently aliasing recycled slots.
3. **Immutable Historical Identity vs Present Remap:**
   - `ActivationPage` and `ColdSummaryPage` serialize `orig_node_logical_id` and `orig_geom_version` (never overwritten on merge/split).
   - `NodeRemapRecord` table and per-page `DimGroupPage` records preserve historical interpretability across dimensional growth and node merges.
4. **In-Flight Frontier, Pending Evidence & Control State:**
   - Serializes active `RunnableFrontier` `WorkItem`s (including `dep_act_id`, `expected_traj_gen`, `stage_phase`), evidence-bound `PendingPrediction`s (`valid`, `consumed`, `is_same_event`, `provenance`, `event_correlation_id`, `created_time`, `expected_time`, `accept_window`), `SegmentMessageV2`s, `MorphoProposal`s, `NodeDeltaRecord`s, `RegionV2`s, `SlowManifoldV2`, and `OrganPortV2` trust state — always preceded by `engine.sync_for_host_boundary()` before `serialize_core()` / `serialize_morpho()` or `write_snapshot()`.
5. **Migration & Repartitioning Rules (`migrate_and_restore_v3`):**
   - **Capacity growth on load:** Loading a `SC19V3` file saved with `max_node_pages = 8` into a runtime configured with `max_node_pages = 32` (or `max_dim_group_pages = 16 -> 64`) allocates the larger page vector, preserves all loaded pages at identical `page_idx`/`slot_idx`, and expands `IdMapTable` capacity cleanly.
   - **Segment repartitioning:** Changing `active_segment_count` (within `MAX_SEGMENTS_V2 = 32`) remaps `PhysicalSegmentV2::local_node_pages`, `seg_extra_node_pages`, and `NodePage::segment_id` while leaving `logical_id`, `generation`, `RegionV2` memberships, and `IdMapTable` intact, and validating disjoint `next_host_logical_id` / `next_device_logical_id` invariants against all live IDs.
6. **Explicit Non-Mutating `SC19V2 -> SC19V3` Importer (`import_sc19_v2_to_v3` & `--import-v2-ckpt <path>`):**
   - `import_sc19_v2_to_v3(const std::string& v2_ckpt_path, ContinuumV2State& out_v3, V2ImportReport& report)` reads an existing `SC19V2` (`SO19_CONTINUUM_V2`, `schema_version = 2`, `substrate_id = 105`) binary checkpoint strictly **read-only** (never mutating the original v2 file!), verifies its SHA-256 envelope (and sibling `.manifest.json` when present), and supports both raw `ContinuumState` payloads and `so19_vivarium_continuum` runtime-wrapped payloads.
   - Imports `Node`s (`embed`, `w_x`, `w_c`, `y_proto`, `y_alt`, `subspace`, `W_local`, `region_weights`, `maturity`, `meta_tag`, `fatigue`), `Activation`s (preserving immutable `orig_node_logical_id`, `y_outcome`, `m_snap`, `h_carry`, reconstructing `causal_succ_ids` and `causal_depth`), `Trajectory`s (converting valid `FutureBranch`es into `WEAK_SPECULATIVE` trajectories), directed `Edge`s, `NodeRemap`s, `Region`s (`omega -> omega_phase`, `tau_sens`), `SlowManifold`, `OrganPort`s, and `Rng` into a clean `ContinuumV2State`.
   - Populates `V2ImportReport` (exported to `import_v2_report.json` when `--import-v2-ckpt` runs) recording exact imported counts AND explicit unavoidable v2$\to$v3 defaults (`cadence_rate = 1.0`, `history_influence = 1.0`, `temporal_decay_tau = 20.0`, `law_mix[LAW_GEOM_FLOW] = 0.0`, fresh empty `PendingPrediction`s, isotropic `diag_precision = 1.0`, and `next_host_logical_id` even / `next_device_logical_id` odd initialized strictly above `max_imported_logical_id`).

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
