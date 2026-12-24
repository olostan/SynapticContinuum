# Campaign 03.5 — Autonomous Systems Decision Journal

**Campaign:** V4 Heterogeneous Execution Efficiency (Issue [#105](https://github.com/olostan/SynapticContinuum/issues/105))  
**Base Commit:** `dec38ccd8bd96e5a0ec3ea27eba7ede2f0e60f19` (merged C03 `main`, `V4AS v3 / V4C2 schema=6`)  
**Branch:** `feat/v4-dev-campaign-03-5`  
**Role:** Independent Heterogeneous Systems Researcher & Scientific Co-Investigator (Neon)  
**Scope:** Records what hardware and runtime traces actually revealed, every architectural pivot, rejected/abandoned alternatives (including negative results), eventual-consistency design trade-offs, and our 100× multi-day scaling analysis.

---

## Decision 1 — Challenging the Premise: GPU Kernel Speed Was Not the Bottleneck

- **Initial expectation:** With `continuum_v4` running CUDA and Metal kernels for `P2b/T1/C2/A3`, we expected GPU dispatch, kernel occupancy, or H2D/D2H transfers to be a major share of wall time.
- **What traces revealed (`dec38cc` baseline across all 3 hosts):**
  - Historical `L0_LIVING_REF` (`V4AS v2`, 95m): `host_prep_ms = 5,013.7 s` (**88.0%** of wall time), `kernel_ms = 4.57 s` (**0.08%**), `prep_ms` grew **5,000×** (`0.16 ms → 821.8 ms`), collapsing `window_items_per_sec` to `17.26 items/s`.
  - Current `V4AS v3 / schema=6` 60s baselines (`dec38cc`):
    - `x299` RTX 3080 Ti: `host_prep_ms = 49,482 ms` (**82.6%**), `kernel_ms = 937 ms` (**1.6%**), `prep_ms` jumped `0.46 ms (dem=0) → 128.6 ms (dem=3)` — a **280× cliff** on the very first slab demotions.
    - `x299` RTX 3060 (`max-frontiers=128`): `host_prep_ms = 50,516 ms` (**84.2%**), `kernel_ms = 555 ms` (**0.9%**), `prep_ms` jumped `1.88 ms → 232.9 ms (dem=3)`.
    - `m5` Apple M5 Pro (Metal): `host_prep_ms = 39,734 ms` (**66.2%**), `kernel_ms = 9,168 ms` (**15.3%**), `prep_ms` jumped `0.26 ms → 29.9 ms`.
    - `lenobox` Ryzen 5650GE (CPU): `host_prep_ms = 37,131 ms` (**61.9%**), `kernel_ms = 10,656 ms` (**17.8%**), `prep_ms` jumped `0.70 ms → 75.5 ms`.
- **Root cause (Layer 1 — Catastrophic `O(N_history)` cliff):** `SlabStore::query_warm_catalog()` and `query_cold_catalog()` executed a single-threaded brute-force linear scan over all `WarmWindowEntry` / `ColdWindowSummary` structs *per frontier*, calling branchy software `v4_f16_to_f32()` on `512` FP16 elements per entry.
- **Decision:** Attack host preparation and cold/warm retrieval first; do not waste quota micro-tuning CUDA kernels that represent `<2%` of wall time.

---

## Decision 2 — Flat `int8` SoA Endpoint Cache + SIMD Batch Retrieval (Iter 1) & Uncovering Hidden `O(N²)` Demotion Freezes (Iter 2A)

- **Iter 1 design:** Added contiguous flat `int8_t` endpoint arrays (`warm_z_start_q8_`/`end`, `cold_z_start_q8_`/`end`) in `SlabStore`, AVX2 / ARM64 NEON `dot_i8_256` and 4-query unrolled `dot_i8_256_x4`, batched `query_cold_catalog_batch` / `query_warm_catalog_batch` with exact FP16 top-K rerank (using a bit-exact 65,536-entry host FP16→FP32 LUT), `O(1)` `warm_act_index_`/`cold_act_index_` hash lookup in `resolve_summary_endpoint`, bounded `PrepWorkerPool`, and adaptive microbatching.
- **What Iter 1 revealed:** Throughput jumped **10.7×** (`106 → 1,136 items/s`), which immediately exposed a **hidden Layer 1.5 bottleneck**: `2.25 s` wall-clock freezes on every slab demotion!
- **Root cause (Layer 1.5):** `enforce_warm_budget_locked()` and `enforce_cold_budget_locked()` called `std::vector::erase(begin())` + full index rebuild for every evicted window during demotion (`O(N²)` per demotion).
- **Iter 2A fix:** Replaced linear-shift eviction with `O(1)` swap-with-last eviction maintaining all SoA arrays and hash maps in `O(1)` time.
- **Outcome:** Eliminated all `2.25 s` demotion freezes; `x299` RTX 3080 Ti jumped to `228,124` committed (`3.22×` base) and `w_ips = 2,220/s` at full `33.5 MB` cold (`20.9×` vs baseline `dem=3`).

---

## Decision 3 — Negative Result & Reversion: Naive Uncentered `OnlineSphericalIVF` (Iter 2B)

- **Hypothesis:** Replacing the linear `int8` scan over `30,000` cold summaries with a lightweight online spherical IVF (`cos_thresh = 0.70`, probing top buckets) would reduce `O(N_cold)` scan cost to sub-linear.
- **Measured result on `x299`:** **Regressed** `prep_ms` from `25.2 ms → 39.7 ms` and dropped committed throughput from `228k → 190k` (`-17%`).
- **Why it failed (scientific diagnosis):**
  1. Real `EG2` embeddings occupy a tight anisotropic cone around a large shared mean vector $\mu$. Uncentered spherical buckets (`cos >= 0.70`) collapsed most cold entries into a few giant hub buckets.
  2. Gathering indirect indices per query (`B×` scattered reads) destroyed hardware prefetching and 4-query SIMD amortization (`dot_i8_256_x4`).
- **Decision:** **Reverted cleanly** from `slab_store.hpp/.cpp` and preserved as a negative result. A viable sub-linear index at 100× scale must (a) **center** vectors by subtracting an online running mean $\mu$ before clustering/quantization, and (b) **invert the loop** to group batch queries by bucket so sequential memory streaming and SIMD multi-query amortization are preserved.

---

## Decision 4 — Hardware-Specific Wins Across the Breadth-First Fleet (Iter 2B)

Rather than mirroring identical parity runs across hosts, each host targeted its own architectural bottleneck:
1. **`m5` (Apple M5 Pro, Metal):** Discovered `ModelWeightsPacket` had a **20-byte header** (`offsetof(W_z) == 20`, `sizeof % 16 == 8`), forcing scalar `float` device loads in `metal_shader_src.hpp` (zero `float4` loads). Padding the header to **32 bytes** (`uint32_t pad_align[3] = {0,0,0}` + `static_assert`) and restoring coalesced `float4` loads in `tg_dot_dev_256`/`tg_dot_dev_512` accelerated Metal `v4_s0_probe` by **2.64×** (`P2a_T1: 1.791 → 0.678 ms`) and **2.13×** (`P2bH_T1: 1.787 → 0.840 ms`) with `max_abs_diff = 7.45e-8` and `0` mismatches.
2. **`lenobox` (Ryzen 5650GE, CPU):** `CpuBatchBackend::execute_batch()` ran single-threaded with scalar `v4_vec_dot`. Adding a persistent reusable thread pool (`min(6, max(1, hw/2))`) for `ready_count >= 4` (with deterministic serial slab publish) plus AVX2+FMA `v4_vec_dot` accelerated `v4_s0_probe` by **5.10×** (`P2bH_T1`) and cut live 60s `kernel_ms` by **2.73×** (`10.66 s → 3.90 s`).
3. **`x299` (Dual-GPU CUDA):** Fixed the PI-flagged `upload_pending_` synchronization bug in `cuda_backend.cu` by splitting `upload_event_busy_` from `upload_pending_` so `upload_slab_meta_and_rows()` always synchronizes `ev_upload_done_` before mutating pinned staging arrays even after `submit_batch_async()` enqueues a stream wait. Verified `0 errors` under `compute-sanitizer --tool memcheck`.

---

## Decision 5 — Lock Contention Removal, Substage Instrumentation & Safe 2-Slot CPU/GPU Overlap (Iter 3–4)

- **Observation:** Even with `PrepWorkerPool`, `host_prep_ms` was scaling sub-linearly across worker threads because `ActivitySilentTrace`, `TrajectoryHistoryTable`, and `GroupHistoryIndex` used exclusive `std::mutex` on read-mostly `ContextBuilder` paths, and `SlabStore::staging_slabs_` shared `mu_` with cold/warm catalog readers. Meanwhile, CUDA and Metal ran strictly single-in-flight (`batches_inflight_max = 1`).
- **Changes:**
  - Upgraded `ActivitySilentTrace::mu_`, `TrajectoryHistoryTable::mu_`, and `GroupHistoryIndex::mu_` to `std::shared_mutex` (with atomic read-path counters in `ActivitySilentTrace`), and gave `SlabStore::staging_slabs_` a dedicated `staging_mu_`.
  - Added 6 lightweight `host_prep` substage timers (`prep_zhead_ms`, `prep_catalog_ms`, `prep_ctx_ms`, `prep_agg_ms`, `prep_staging_ms`, `prep_slab_ms`).
  - Implemented **2-slot CPU/GPU double-buffered overlap** (`inflight_[2]`, `inflight_order_`, per-frontier `inflight_traj_keys_` reservation so two in-flight batches never mutate the same trajectory simultaneously, model-upload drain guard, toggleable via `--no-overlap`).
- **Outcome:**
  - `m5` Metal achieved **64.7% overlapped batches** (`15,321 / 23,695`), pushing `ready_queue_depth p50/p95` to **`0 / 0`** and `w_ips` to `8,420 items/s`.
  - `x299` achieved **34–39% overlapped batches** (`4,484–5,025`) with `0 errors` under live `compute-sanitizer --tool memcheck` and `0` data races under ThreadSanitizer.
  - **Crucial diagnostic from substage timers:** Across all 3 hosts, `prep_catalog_ms` was STILL **63–74% of `host_prep_ms`** (`26.4 s` on `x299`, `16.8 s` on `lenobox`, `13.4 s` on `m5`).

---

## Decision 6 — Eliminating 33.5 MB AoS Cache Pollution & Embracing Continuum's Eventual-Consistency Principle (Iter 5)

- **Diagnosis of why `prep_catalog_ms` stayed high despite 8-thread AVX2 `dot_i8_256_x4`:**
  1. **Hidden 33.5 MB AoS read per batch:** Inside `query_cold_catalog_batch`, the inner loop touched `cold_summaries_[i]` (~1,100 B/struct = **33.5 MB**) on every iteration merely to check `cs.endpoints_exact` and `cs.geom_key`. Combined with `15.4 MB` of `int8` vectors, each batch streamed `~49 MB` (`>20 GB/s` across dual-GPU `x299`, saturating DRAM bandwidth).
  2. **Unnecessary synchronous freshness:** Every trajectory re-scanned all `30,000` cold summaries on every ~4 ms micro-step even when its `z_head` barely moved, and `RendezvousIndex::process_visit_batch` deep-copied all `256` centers × `64` postings on every batch (`218×/sec`) to maintain strict per-batch snapshot freshness.
- **Architectural principle (owner guidance):** Continuum explicitly accepts eventual consistency, asynchronous propagation, and bounded staleness; memory safety, causal provenance, valid structural references, and evidence integrity are invariant, whereas global per-step freshness is not.
- **Iter 5 changes (all toggleable & reversible):**
  1. **Compact SoA filter arrays (`cold_exact_flags_` + `cold_geom_keys_`, ~390 KB vs 33.5 MB):** Zero approximation; cuts DRAM scan traffic **~3.1×**.
  2. **Bounded-staleness per-trajectory cold retrieval cache (`--no-stale-cache` toggle):** Reuses a trajectory's recent cold shortlist when `cos(z_head, cached_z) >= 0.94`, `reuse_count < 4`, `age < 250 ms`, and `geom` matches. All causal watermarks (`public_release_seq`), scope guards, and `resolve_summary_endpoint` provenance checks still execute identically in `ContextBuilder`.
  3. **Coalesced `RendezvousIndex` snapshot publication:** Publishes immutable snapshots at most every `20 ms`, `128` dirty visits, or on new center birth (while keeping synchronous `observe_visit()` immediate for deterministic unit tests).
- **Outcome:**
  - `x299` RTX 3080 Ti (dual-GPU): `w_ips` jumped **`2.36×`** (`3,067 → 7,245 items/s`, **`68.2×`** vs baseline, **flat across `dem=0..57`**), `prep_catalog_ms` dropped **2.40× per item**, CPU% fell (`335% → 264%`), and `p2_cos_error` improved (`0.1720 → 0.1627`).
  - `m5` Metal: `w_ips` broke **`10,010 items/s`** (**`16.17×`** vs baseline), `prep_catalog_ms` fell **2.44×** (`13.43 s → 5.52 s`), CPU% fell (`179.5% → 133.2%`), and genuine idle headroom rose to **`23.3 s` (38.7%)**.

---

## Decision 7 — 100× Multi-Day Scaling Architecture Analysis (Design Perspective)

Looking beyond current 60s–95m runs toward an individual living continuously for several days (**100× more experiences** ≈ `3M` cold windows / `3.3 GB` cold catalog; **100× more concurrent internal processes** ≈ `6,400` frontiers):

### What Scales Cleanly Already
- **Hot slab working set & `O(1)` eviction:** Fixed bounded hot slabs (`16 × 4096` rows) + `O(1)` swap-with-last warm/cold eviction mean passive history growth no longer causes `O(N²)` demotion freezes.
- **2-slot CPU/GPU overlap & `shared_mutex` read concurrency:** Decouples GPU compute from host prep and scales concurrent context reads across CPU cores without global locks.
- **Eventual-consistency trajectory-local caching & coalesced index publication:** Demonstrates that individual trajectories can progress at their own pace with bounded staleness without global synchronization barriers.

### Fundamental Scaling Barriers at 100× (and Proposed Directions)
1. **Linear `O(N_cold)` cold catalog scan (`30k → 3M` entries = `1.54 GB` of `int8` endpoints):**
   - At `30k` entries (`15.4 MB`), our AVX2 SoA scan + bounded-staleness cache sustains `7k–10k items/s`. At `3M` entries (`1.54 GB`), a linear scan would take `~50–100 ms/miss`, violating the principle that passive older history must not slow unrelated activity.
   - **Proposed direction:** A **mean-centered 2-level IVF-PQ or HNSW** index built asynchronously on an immutable versioned snapshot of cold entries:
     - Subtract an online running mean $\mu$ before coarse centroid assignment (preventing the `EG2` hub-bucket collapse we observed in Iter 2B).
     - **Invert batch queries by bucket** (group all cache-miss queries probing bucket $b$ together) to preserve sequential DRAM streaming and 4-query SIMD amortization.
     - **Two-tier hot/cold retrieval gating:** Only query deep multi-day cold archives when active/warm/episodic retrieval has low confidence or high prediction error/surprise (novelty-triggered deep recall), so routine local activity pays `O(1)` cost independent of age.
2. **Monolithic full-state checkpointing (`CheckpointStore`):**
   - Currently serializes hot slabs + warm + full cold catalog into one atomic file (~35–60 MB at 95m → **3.5–6 GB** at multi-day scale), which will saturate the `5 GB/day` write budget and stall the checkpoint thread.
   - **Proposed direction:** **Segmented / append-only immutable cold-archive segments** (content-addressed or generation-sealed cold chunks written *once* when sealed) paired with small incremental checkpoints containing only mutable hot state, `ActivitySilentTrace`, `ModelBank`, `ModulationController`, frontiers, and a manifest of sealed cold segment IDs.
3. **Full-copy `RendezvousIndex::publish_snapshot_locked()` & `O(N_centers)` visit matching:**
   - Currently `max_centers = 256` makes coalesced deep-copy cheap, but at `100×` processes (`25,600` centers) deep-copying all centers on publish will re-emerge as a stall.
   - **Proposed direction:** Partitioned **copy-on-write (CoW) bucket shards** (each spatial bucket holds its own `std::shared_ptr<const BucketShard>`) so updating 1–3 buckets only copies those shards, never the entire index.
4. **Synchronous model-upload drain barrier & single-engine main loop:**
   - Currently `publish_pending_models_if_idle()` drains both in-flight GPU slots before uploading new weights. Under Continuum's eventual-consistency principle, versioned **multi-slot model banks** allow trajectories in flight to finish on model version $v$ while newly prepared batches immediately bind to version $v+1$ with zero drain barrier.
   - At `6,400` concurrent frontiers, sharding frontier queues into independent **trajectory lanes** (each with its own local prep + bounded-staleness cache + async batch submission) avoids a single-threaded coordinator loop.

---

## Remaining Bottleneck & Campaign 04 Recommendation

- **Remaining bottleneck after Iter 5:** `prep_ctx_ms` (`8.7 s` on `m5`, `10.2 s` on `x299`) and `prep_catalog_ms` (`5.5 s` on `m5`, `15.0 s` on `x299` under dual-GPU contention) are now balanced, while `m5` already has **38.7% genuine idle headroom** (`ready_queue_depth = 0`) and `x299` sustains `7,245 items/s` with **flat throughput across 57 slab demotions**.
- **Recommendation for Campaign 04:** The runtime is now **~3.7–4.9× faster** in whole-run committed occurrences and **~16–68× faster** in late-window evaluated throughput under the bounded `32 MiB` cold tier, with all PI B1–B4 integrity issues repaired and verified. **Do not spend further optimization cycles here** before Campaign 04; proceed directly to Campaign 04 developmental research, prioritizing segmented cold-archive checkpoints (above further retrieval optimization) and documenting the existing `16`-hot-slab checkpoint cap before attempting multi-day lifetimes.

---

## Decision 8 — Post-Review Integrity Repairs (PI Review of `fe3bead`, B1–B4)

Static PI engineering review caught four genuine integrity/behavioral issues that were fixed without sacrificing throughput:
1. **B1 (Checkpoint ABI & 30k cold restore):** Bumped `V4_ABI_VERSION` `2→3`, `V4C2 schema_version` `6→7`, and `ModelBank kBankSerVer` `1→2` (with `sizeof(ModelWeightsPacket)` check); made `ContinuumEngine` fail closed on `model_bank_state`/`slab_store_state` deserialization failure; removed the pre-existing `nc > 16384` cap in `SlabStore::deserialize_state` (replacing with checked capacity + byte-size bounds) and fixed missing `WarmWindowEntry::byte_size` reconstruction on restore.
2. **B2 (Ordered-commit output capacity & per-slot GPU metadata):** Moved output slab selection to ordered commit time in `finalize_inflight_batch` (with immediate read-lease release before commit and tiny-slab overlap backpressure) and replaced shared mutable GPU slab metadata arrays with per-slot immutable snapshots (`d_slab_gen_slot_[2]` on CUDA, `buf_slab_gen_[2]` on Metal).
3. **B3 (Exact chronological R0/R1 retention):** Replaced the swap-with-last physical cursor with monotonic logical sequence IDs + per-class deques (`all`/`normal`/`rare`) and chronological serialization, preserving exact R0/R1 victim order across variable sizes, skipped `PROTECTED` entries, and save/restore while keeping `O(1)` flat SoA swap removal.
4. **B4 (M6 budget fidelity & FP16 reference):** Stopped inflating `eff_budget` past M6's granted `lane_prop_budget_` (instead splitting already-granted work across overlap slots), added `--exact-cold-scan` diagnostic toggle, verified `1.0000` top-1 / `1.0000` recall@4 (`15.29×` faster) on `4,000` synthetic anisotropic cone vectors, and documented bounded-staleness cached snapshot staging honestly (verified safe even after cold eviction).
5. **R1 (Alt-commit deadlock & provenance) & R2 (Zero-tombstone retention lists):** Moved primary+alt slab reservation (`need_rows = 1..2`) and endogenous `z_from_pre` capture *outside* `frontiers_mu_` with originating-frontier revalidation before primary append (verified under `rows=4, slabs=4` with `35` forced rollovers and `3` alts, `0` append failures, `0` deadlocks); replaced lazy-tombstone `std::deque` retention queues with exact `O(1)` handle-erased `std::list` queues (`0` tombstones across 250× churn with `PROTECTED` earliest entry); permanently recorded the owner's enduring **lifetime-independent computational cost** principle in `VISION.md`.
