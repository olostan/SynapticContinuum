# SynapticContinuum V4 — Campaign 03.5 Final Report: Heterogeneous Execution Efficiency

> **Path relocation notice (2026-12-24):** `experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/` was relocated to repository-root [`v4/`](../v4/). Historical paths in this report are preserved intact.

**Issue:** [#105](https://github.com/olostan/SynapticContinuum/issues/105) / **PR:** [#106](https://github.com/olostan/SynapticContinuum/pull/106)  
**Pinned Baseline:** `dec38ccd8bd96e5a0ec3ea27eba7ede2f0e60f19` (merged C03 `main`, `V4AS v3 / V4C2 schema=6 / abi=2`)  
**Updated Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 7`, `ModelBank kBankSerVer = 2` (aligned 32 B-header `ModelWeightsPacket`; fails closed on older `schema <= 6` / `abi <= 2`)  
**Branch:** `feat/v4-dev-campaign-03-5`  
**Roadmap Stage:** Infrastructure & Heterogeneous Systems Enablement (between Campaign 03 Stage 4/5 exploration and Campaign 04; no developmental gate promotion claimed)  
**Decision Journal:** [`docs/CAMPAIGN_03_5_DECISION_JOURNAL.md`](CAMPAIGN_03_5_DECISION_JOURNAL.md)  
**Evidence Manifest:** [`docs/campaign03_5_evidence_manifest.json`](campaign03_5_evidence_manifest.json)  
**Status:** `READY TO MERGE (PI B1–B4 + R1–R2 Integrity Fixes Complete)`

---

## Executive Summary

Campaign 03.5 investigated why `continuum_v4` slowed drastically during long developmental lifetimes (collapsing to `17.26 items/s` late in Campaign 03's 95-minute `L0_LIVING_REF` run) and delivered focused, reversible heterogeneous execution improvements across our 3-host fleet (`x299` dual-GPU CUDA, `m5` Apple M5 Pro Metal, `lenobox` Ryzen CPU) without compromising Continuum's native laws, causal watermarks, scope guards, plasticity, modulation, legitimate quiet, or checkpoint/fork semantics.

### Headline Before / After Results (`V4AS v3`, 60s Live Workload)

> **Provenance & metric semantics (PI Review Amendments):**
> - **Whole-run committed speedup** is **~3.66–4.89×** across hosts; **late-window evaluated items/s** (`window_items_per_sec`, which increments on evaluated `ready_count`, *not* committed primary+alt) is **~16–68×** over `dec38cc` baselines at full bounded `32 MiB` cold capacity. Historical `L0_LIVING_REF` (`95m`, `V4AS v2 / schema=5`, `17.26/s`) is cited as illustrative context only, not a matched comparison.
> - **`overlap_batches`** counts batches submitted while a prior slot is still outstanding (`2` slots in flight), **not** proof of simultaneous GPU kernel concurrency on the device.
> - **`idle_ms` / `no_ready_work_ms` / `ready_queue_depth p95=0`** measure **available-ready host idle** (skipping frontiers currently reserved in-flight on another slot), which includes dependency/slot waiting and must not be equated with cognitive quiescence.
> - **CPU `kernel_ms`** after adding `CpuBatchBackend` parallel execution includes parallel dispatch/gather work (different timer semantics than pre-change scalar `kernel_ms`).
> - **Flat late-window throughput** is demonstrated at the **bounded `32 MiB` cold tier** (`~22–30k` summaries), not uncapped multi-day history.

| Host / Device & Workload | Metric | Baseline (`dec38cc`) | Final (Iter 4/5) | Speedup / Delta |
|---|---|---:|---:|---:|
| **`x299` RTX 3080 Ti** (`cuda:0`, dual-GPU concurrent, `active_60s`, `B=16`, `n-tracks=3`, Iter 5) | `window_items_per_sec` (evaluated `ready_count/s`) | `106.2 /s` (`dem=3`) | **`7,244.5 /s`** (`dem=57`, 33.5 MB cold) | **`68.2×`** (illustrative only vs C03 `17.3/s`) |
| | `committed_occurrences` (60s) | `70,813` | **`292,410`** | **`4.13×`** |
| | `host_prep_ms` / `idle_ms` | `49,482 ms` / `—` | `28,509 ms` / **`7,342 ms`** | `7.17×` less prep/item |
| | Overlap (`inflight_max` / `overlap_batches`) | `1` / `0` | **`2` / `6,812`** (37.5%) | Double-buffered CUDA |
| **`x299` RTX 3060** (`cuda:1`, dual-GPU concurrent, `stress_60s`, `B=32`, `max-frontiers=128`, Iter 5) | `window_items_per_sec` (`w_ips`) | `127.8 /s` (`dem=3`) | **`5,670.0 /s`** (`dem=72`, 33.5 MB cold) | **`44.4×`** |
| | `committed_occurrences` (60s) | `71,894` | **`351,781`** | **`4.89×`** |
| | Overlap (`inflight_max` / `overlap_batches`) | `1` / `0` | **`2` / `7,418`** (41.1%) | Double-buffered CUDA |
| **`m5` Apple M5 Pro** (Metal, `m5_60s`, `B=16`, `n-tracks=3`, Iter 5) | `window_items_per_sec` (`w_ips`) | `619.1 /s` (`dem=9`) | **`10,010.0 /s`** (`dem=73`, 33.5 MB cold) | **`16.17×`** |
| | `committed_occurrences` (60s) | `97,830` | **`357,842`** | **`3.66×`** |
| | `host_prep_ms` / `idle_ms` | `39,734 ms` / `1,817 ms` | `15,244 ms` / **`23,325 ms`** (38.7% idle!) | **`9.53×`** less prep/item |
| | Overlap (`inflight_max` / `overlap_batches`) | `1` / `0` | **`2` / `14,031`** (57.9%) | `ready_queue_depth p95 = 0` |
| | `v4_s0_probe` Metal kernel (`P2a_T1` / `P2bH_T1`) | `1.791 / 1.787 ms` | **`0.678 / 0.840 ms`** | **`2.64×` / `2.13×`** |
| **`lenobox` Ryzen 5650GE** (CPU, `lbx_60s`, `B=16`, `n-tracks=3`, Iter 4) | `window_items_per_sec` (`w_ips`) | `188.6 /s` (`dem=3`) | **`8,778.9 /s`** (`dem=65`, 33.5 MB cold) | **`46.5×`** |
| | `committed_occurrences` (60s) | `72,788` | **`320,977`** | **`4.41×`** |
| | `kernel_ms` / `idle_ms` | `10,656 ms` / `4,734 ms` | **`3,900 ms`** / **`16,666 ms`** (27.8% idle) | **`2.73×`** faster CPU backend |
| | `v4_s0_probe` CPU (`P2bH_T1` / `b=4096`) | `5.638 ms` / `104k/s` | **`1.105 ms`** / **`529k/s`** | **`5.10×` / `5.09×`** |

All optimized runs maintained **`leaked_rejected == 0`**, **`nonfinite_rejects == 0`**, **`model_upload_failures == 0`**, and matched or improved predictive accuracy (`p2_cos_error: 0.1588–0.1627`, `selected_policy_cos_error: 0.2331–0.2379`).

---

## 1. Root-Cause Diagnosis & Implemented Mechanisms

Profiling exposed a **three-layer bottleneck** (documented in detail in [`CAMPAIGN_03_5_DECISION_JOURNAL.md`](CAMPAIGN_03_5_DECISION_JOURNAL.md)):

1. **Layer 1 — `O(N_history)` Cold/Warm Retrieval Cliff & 33.5 MB AoS Bandwidth Saturation (`runtime/slab_store.*`, `common/v4_types.hpp`):**
   - Replaced per-frontier brute-force FP16 catalog scans with contiguous flat `int8_t` SoA endpoint arrays (`warm_z_start_q8_`/`end`, `cold_z_start_q8_`/`end`), compact SoA filter metadata (`cold_exact_flags_` + `cold_geom_keys_`, cutting per-batch scan traffic from `~49 MB` to `~15.8 MB`), AVX2/NEON `dot_i8_256` & 4-query unrolled `dot_i8_256_x4`, parallel chunked `query_cold_catalog_batch` / `query_warm_catalog_batch` with exact FP16 top-K rerank (via bit-exact 65,536-entry host FP16→FP32 LUT), and `O(1)` `warm_act_index_`/`cold_act_index_` lookups.
2. **Layer 1.5 — Hidden `O(N²)` Demotion Freezes (`runtime/slab_store.cpp`):**
   - Replaced `std::vector::erase(begin())` + map rebuild per evicted entry in `enforce_warm_budget_locked` / `enforce_cold_budget_locked` with `O(1)` swap-with-last eviction, eliminating `2.25 s` wall-clock freezes per slab demotion.
3. **Layer 2 — Host Prep Serialization, Lock Contention, Hardware Backends & Eventual Consistency:**
   - **Parallel host prep & adaptive microbatching (`runtime/continuum_engine.*`):** Persistent `PrepWorkerPool` (`--prep-threads`, default `min(8, max(1, hw/3))`), adaptive batch dispatch (`--no-adaptive-batch`), 6 lightweight `host_prep_ms` substage timers, and throttled `poll_commands()` (50 ms).
   - **Read-mostly lock scalability:** Upgraded `ActivitySilentTrace::mu_`, `TrajectoryHistoryTable::mu_`, and `GroupHistoryIndex::mu_` to `std::shared_mutex` (with atomic read-path counters in `ActivitySilentTrace`) and gave `SlabStore::staging_slabs_` a dedicated `staging_mu_`.
   - **Safe 2-slot CPU/GPU double-buffered overlap (`--no-overlap`):** `inflight_[2]` + `inflight_order_` + per-frontier `inflight_traj_keys_` reservation + model-upload drain guard.
   - **Eventual-consistency trajectory cold cache (`--no-stale-cache`) & coalesced `RendezvousIndex` publication:** Per-trajectory bounded-staleness cold shortlist reuse (`cos >= 0.94`, `reuse < 4`, `age < 250 ms`, full watermark/scope/provenance checks preserved) and coalesced `RendezvousIndex` snapshot publication (`20 ms` / `128` visits / new center birth).
   - **Backend-specific fixes (breadth-first across fleet):**
     - `m5` Metal (`common/v4_batch_abi.hpp`, `backends/metal_shader_src.hpp`): Padded `ModelWeightsPacket` header from 20 B → 32 B (`pad_align[3]` + `static_assert`) and restored coalesced `float4` device loads.
     - `lenobox` CPU (`backends/cpu_backend.cpp`, `common/v4_math_hd.hpp`, `Makefile`): Added persistent reusable CPU backend thread pool (`min(6, max(1, hw/2))`), AVX2+FMA / NEON `v4_vec_dot`, and `-march=native` / `-mcpu=native`.
     - `x299` CUDA (`backends/cuda_backend.cu`): Fixed PI-flagged `upload_pending_` synchronization hazard by splitting `upload_event_busy_` from `upload_pending_`.
4. **Pre-existing C03 Cleanup (`runtime/checkpoint_store.cpp`, `apps/v4_test_c02_parity_ckpt.cpp`):**
   - Aligned `kCkptSchemaV4C2 = 6u` and error messages (`< 6`) with writer `schema_version = 6`, and added narrow regression tests rejecting `schema_version = 4` and `5` while verifying `schema_version = 6` round-trip including `activity_silent_state`.

---

## 2. Substage Decomposition, Scaling & Memory Profile

### `host_prep_ms` Substage Breakdown (60s Runs, Full `33.5 MB` Cold Tier)

| Host / Run | Total `host_prep_ms` | `prep_catalog_ms` | `prep_ctx_ms` | `prep_slab_ms` | `prep_zhead_ms` | `prep_staging_ms` | `prep_agg_ms` | `kernel_ms` | `publish_index_ms` | `idle_ms` | CPU% / Max RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `x299` RTX 3080 Ti (Iter 4) | `36,000 ms` | `26,428 ms` (73.4%) | `7,348 ms` | `951 ms` | `339 ms` | `271 ms` | `77 ms` | `2,647 ms` | `4,592 ms` | `5,320 ms` | `335%` / `358 MiB` |
| **`x299` RTX 3080 Ti (Iter 5)** | **`28,509 ms`** | **`14,951 ms`** (52.4%) | `10,237 ms` | `1,439 ms` | `411 ms` | `477 ms` | `108 ms` | `4,329 ms` | `6,617 ms` | **`7,342 ms`** | **`264%`** / `370 MiB` |
| **`x299` RTX 3060 Stress (Iter 5)** | **`32,411 ms`** | **`17,316 ms`** (53.4%) | `11,656 ms` | `1,640 ms` | `420 ms` | `427 ms` | `123 ms` | `4,376 ms` | `9,228 ms` | `2,884 ms` | **`313%`** / `380 MiB` |
| `m5` Metal (Iter 4) | `21,362 ms` | `13,432 ms` (62.9%) | `7,174 ms` | `404 ms` | `107 ms` | `7 ms` | `20 ms` | `16,859 ms` | `1,991 ms` | `20,754 ms` | `180%` / `296 MiB` |
| **`m5` Metal (Iter 5)** | **`15,244 ms`** | **`5,515 ms`** (36.2%) | `8,712 ms` | `590 ms` | `131 ms` | `7 ms` | `26 ms` | `16,704 ms` | `2,771 ms` | **`23,325 ms`** | **`133%`** / `306 MiB` |
| `lenobox` CPU (Iter 4) | `22,677 ms` | `16,793 ms` (74.1%) | `4,586 ms` | `788 ms` | `164 ms` | `4 ms` | `24 ms` | `3,900 ms` | `2,193 ms` | `16,666 ms` | `146%` / `245 MiB` |

### Throughput Stability Across Age / Slab Demotions (`x299_iter5_active_60s`)
- Baseline (`dec38cc`): collapsed from `~3,000/s` (`dem=0`) → `106.2/s` (`dem=3`, **28× drop** at `t=60s`).
- Final (`Iter 5`): **`6,589/s` (`t=15s, dem=0`) → `6,576/s` (`t=30s, dem=20`) → `7,222/s` (`t=40s, dem=35`) → `7,244.5/s` (`t=55s, dem=57`, full 33.5 MB cold)** — flat throughput across 57 slab demotions with zero age cliff.

### Negative Finding Preserved
- **Uncentered `OnlineSphericalIVF` (`cos=0.70`) in `SlabStore` (Iter 2B):** Tested on `x299`, regressed `prep_ms` from `25.2 → 39.7 ms` (`228k → 190k` committed) due to `EG2`'s tight-cone mean collapsing entries into hub buckets and scattered gathers breaking 4-query SIMD streaming. Reverted cleanly; centered 2-level IVF-PQ with bucket-grouped batch queries is documented as the 100×-scale path in the Decision Journal.

---

## 3. PI Engineering Review Repairs (B1–B4) & Verification Audits

Following PI static review of `fe3bead`, four focused integrity/behavioral issues were repaired and verified with dedicated regressions (`apps/v4_test_c03_5_integrity.cpp`):

1. **B1 — Checkpoint ABI/Schema Compatibility & Full Cold-Tier Restore (`common/v4_types.hpp`, `learning/model_bank.cpp`, `runtime/checkpoint_store.*`, `runtime/continuum_engine_learn.cpp`, `runtime/slab_store.cpp`):**
   - Bumped `V4_ABI_VERSION` `2 → 3`, `CheckpointPayload::schema_version` / `kCkptSchemaV4C2` `6 → 7` (header and body checks strictly agree), and `ModelBank` `kBankSerVer` `1 → 2` (recording `sizeof(ModelWeightsPacket)`). Old populated `schema=6/abi=2` and `kBankSerVer=1` checkpoints fail closed.
   - `ContinuumEngine` restore now **fails closed** on incompatible/corrupt `model_bank_state` or `slab_store_state` rather than silently continuing.
   - Removed the pre-existing `nc > 16384` cap in `SlabStore::deserialize_state` (replacing it with overflow-checked capacity + declared-record-byte bounds) and fixed `WarmWindowEntry::byte_size` reconstruction on restore.
   - *Known capacity limits documented:* `SlabStore::serialize_state` retains at most `16` most-recent hot slabs (`AUD-V4-031b`); `ModelBank` caps specialist regimes at `256`.
   - **Verified (`test_b1_ckpt_and_30k_cold_restore`):** Old `kBankSerVer=1` fails closed; new `schema=7/abi=3` populated base+specialist `ModelBank` + **30,000-entry cold-tier `SlabStore`** + `ActivitySilentTrace` save → restore & fork match exact counts (`30,000`), weights, versions, endpoints, and cold retrieval (`window #15000`).
2. **B2 — Ordered-Commit Output Slab Capacity & Per-Slot Immutable GPU Metadata (`runtime/continuum_engine.cpp`, `backends/cuda_backend.cu`, `backends/metal_backend.mm`):**
   - Moved output-slab acquisition to ordered commit time in `finalize_inflight_batch` (tracking `touched_out_slabs` across rollovers), released completed batch read leases before commit, and added tiny-slab backpressure before admitting a second overlapping slot — zero global barrier, zero output overfill.
   - Replaced shared mutable `d_slab_gen_`/`d_slab_valid_len_` (CUDA) and `buf_slab_gen_`/`buf_slab_len_` (Metal) with **per-slot immutable metadata snapshots** (`d_slab_gen_slot_[2]` / `buf_slab_gen_[2]`), eliminating cross-stream / cross-command-buffer metadata races while keeping row payloads append-only and lease-protected.
   - **Verified (`test_b2_tiny_slab_overlap_rollover` + live CUDA `compute-sanitizer`):** Tiny-slab (`rows_per_slab=8`, `n_slabs=6`) run committed `42` primaries + `1` alt across `2` slab rollovers with **`commit_append_failures == 0`**, `invalid_identity_discards == 0`, `stale_async_discards == 0`; live CUDA `compute-sanitizer --tool memcheck` passed with **0 errors**.
3. **B3 — Exact Chronological R0/R1 Retention Order (`runtime/slab_store.*`):**
   - Preserved `O(1)` flat SoA swap-with-last physical storage while tracking exact logical insertion order via monotonic sequence IDs + per-class deques (`all`, `normal`, `rare`) and serializing warm/cold tiers in chronological order.
   - **Verified (`test_b3_exact_retention_order`):** Exact R0 FIFO (including `[1,2,3]+4 → save/restore → +5` evicting `#2`, not `#4`) and R1 mixed-class (`PROTECTED`, `RARE_CONTRADICTORY`, `ORDINARY_OBSERVED`, variable sizes) eviction parity.
4. **B4 — Respecting M6 Lane Budget & Full-Catalog FP16 Reference (`runtime/continuum_engine.cpp`, `runtime/slab_store.*`, `apps/continuum_v4_run.cpp`):**
   - Removed `eff_budget` inflation to `32/64`; total in-flight items now strictly obey M6's granted `lane_prop_budget_` (with `adaptive_microbatch` splitting *already-granted* work across overlap slots).
   - Added `--exact-cold-scan` full-catalog FP16 diagnostic toggle and honestly documented that bounded-staleness cached cold shortlists (`--no-stale-cache` to disable) stage retained immutable snapshots directly without re-resolving presence (preserving `SUMMARY` provenance, IDs, and watermarks).
   - **Verified:**
     - **M6 allocation sensitivity (`x299` `cuda:0`, 10s, seed 301):** `normal` (`5,612` committed, `bs max=8`, `mod_rev=49`, `m6_batches=2,237`), `fixed` (`7,421`, `bs max=12`, `mod_rev=0`, `m6_batches=0`), `shuffled` (`11,036`, `bs max=15`, `mod_rev=49`, `m6_batches=2,538`), all with `commit_append_failures == 0` and `leaked_rejected == 0`.
     - **Full-catalog FP16 vs `int8`+FP16-rerank synthetic anisotropic cone reference (`N=4,000` authored cone vectors, `Q=64`, not historical `EG2` corpus):** **`top1 = 1.0000`**, **`recall@4 = 1.0000`**, **`mean_regret = 0.000000`**, **`max_regret = 0.000000`**, **`94.02 ms → 6.15 ms` (`15.29×` faster)**; evicted-during-cache snapshot staging preserves `SUMMARY` provenance, `window_id`, and `max_public_release_seq`.
     - **Post-fix performance preserved (`x299` `cuda:0`, 30s, seed 301):** `104,119` committed (`98.2%` of pre-fix `106,003`), `window_items_per_sec = 5,404/s`, `commit_append_failures = 0`, `p2_cos_error = 0.0947`, `selected_policy_cos_error = 0.2393`, `leaked_rejected = 0`, `nonfinite_rejects = 0`.
5. **Final Re-Review Corrections (R1–R2) & Enduring Principle:**
   - **R1 (Alt-commit deadlock & source provenance):** `finalize_inflight_batch` now captures endogenous `z_from_pre` and reserves `need_rows = bo.emitted_alt ? 2 : 1` via `ensure_write_slab()` *outside* `frontiers_mu_`, revalidating the originating frontier before appending primary (preventing recursive-lock deadlocks, orphaned primaries, or lost source provenance on demotion). Verified (`test_r1_alt_commit_under_slab_pressure`, `rows_per_slab=4, n_slabs=4`, 30s timeout): `143` primaries, `3` alts, `35` forced rollovers, `commit_append_failures == 0`, `invalid_identity_discards == 0`.
   - **R2 (Zero-tombstone retention lists):** Replaced lazy-tombstone `std::deque` retention queues with exact `O(1)` `std::list` handle-erased queues (`warm_all_list_`, `warm_normal_list_`, `warm_rare_list_` and cold equivalents). Verified (`test_r2_retention_churn_zero_tombstones`, 200 churn inserts + restore + 50 more under R0 & R1 with `PROTECTED` earliest entry `#1`): `warm=4, aux=7..8`, `cold=8, aux=16` (strictly `<= 2× live`, zero tombstone leak).
   - **Enduring architectural principle recorded:** Added *lifetime-independent computational cost* ($O(1)$ local / $O(\log N)$ or bounded-budget discovery; bounded retention distinct from arbitrary destruction of development) to [`VISION.md`](../VISION.md).
6. **Cross-Host Parity & Concurrency Suites:**
   - `make check-headers` (`g++ -Wall -Wextra -Werror` + `nvcc`): **PASS**.
   - `v4_test_c03_foundations`: **ALL PASS**.
   - `v4_test_c02_parity_ckpt` (`x299` CPU ↔ `cuda:0`/`cuda:1` `max_abs_diff <= 2.83e-7`; `m5` CPU ↔ Metal `max_abs_diff <= 1.04e-7`; `exact_dec = 1`; `schema=7/abi=3` round-trip + rejection of `schema=2..6` and `abi=2`): **ALL PASS**.
   - ThreadSanitizer (`-fsanitize=thread`, `--prep-threads 4`, 210 batches): **0 data races, 0 deadlocks**.
   - Full machine-readable evidence manifest with fixture & telemetry SHA-256 hashes: [`docs/campaign03_5_evidence_manifest.json`](campaign03_5_evidence_manifest.json).

---

## 4. Exact Reproduction Commands & Fleet Accounting

- **Common 60s active command (`x299` `cuda:0`, `m5` `metal`, `lenobox` `cpu`):**
  ```bash
  ./continuum_v4_run --individual-dir <DIR> --backend <cuda|metal|cpu> --device 0 --seed 301 --host-id <HOST> \
    --fixture <FIXTURE_DIR>/v4_world_dev_c03_long_eg2.bin \
    --c02-items <FIXTURE_DIR>/v4_world_dev_c03_long_eg2_items.json \
    --c02-split train_dev --world-step-ms 250 \
    --pred-law P2b --sel-law T1 --context-law C2 --assoc-law A3 --index-mode on \
    --n-tracks 3 --c03-reconnect-ingress --c03-endogenous-p1 --c03-protect-assoc-slots \
    --c03-activity-silent --enable-native-acquisition \
    --duration-sec 60 --obs-interval-sec 5 --microscope-interval-sec 10 --microscope-max-mb 16 --ckpt-interval-sec 0
  ```
- **Hardware / Fleet Used & Released:**
  - `x299` (i9-10920X, RTX 3080 Ti + RTX 3060): ~15 min total active compute across baselines, Iterations 1–5, and audits. All processes exited; GPUs idle.
  - `m5` (Apple M5 Pro 18c, 64 GiB, Metal): ~4 min total active compute (baseline, Iter 2B, Iter 4, Iter 5). Remote git working tree restored to `dec38cc` and `/tmp/c03_5_*.patch` removed.
  - `lenobox` (Ryzen 5 PRO 5650GE 6c/12t, CPU): ~3 min total active compute (baseline, Iter 2B, Iter 4). Remote git working tree restored to `dec38cc` and `/tmp/c03_5_*.patch` removed.
  - Total elapsed wall time: ~52 minutes (well under the 2–3 hour budget; soft early stop invoked after achieving 16×–68× gains + full audit suite).
