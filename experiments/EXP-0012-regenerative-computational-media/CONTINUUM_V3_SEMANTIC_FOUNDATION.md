# ContinuumGPU v3 Semantic Foundation — Architecture Decision & Capability-Preservation Matrix

- **Campaign:** EXP-0012 SO-19 ([Issue #85](https://github.com/olostan/SynapticContinuum/issues/85), PR #86)
- **Governing Specification:** Integrated PI Design Comments [1/3 `7752189933`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7752189933), [2/3 `7752203609`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7752203609), [3/3 `7752221372`](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7752221372)
- **Frozen Shared Contract:** [continuum_v3_semantic_contract.hpp](src/gpu_first/continuum_v3_semantic_contract.hpp)

---

## 1. Architectural Decision & Explicit Evidence Corrections

1. **One Integrated Medium on GPU-First B+D Physical Execution:**
   - We retain **Design B** (spatially tiled 256-node physical neighborhoods with `256 × 32 × fp16 = 16 KB` SRAM geometry, ping-pong local active lists, versioned cross-tile mailboxes) and **Design D** (statically verified 64-bit acyclic `<= 16`-op `MicroProgramV3S` law table) as the **physical execution substrate**, while elevating the full SynapticContinuum semantic contract onto it.
   - **Three distinct graphs:** (1) mutable semantic node/association geometry (`NodeV3S`, `EdgeV3S`, `NodeRemapRecord`), (2) immutable historical causal activation DAG (`ActRecordV3S` with `parent_a` + optional `parent_b` for true convergence), and (3) physical tiles & cross-tile semantic routing (`SemanticHashIndex` 6-bit LSH across tiles).
   - **Real Pretrained Semantic Geometry (`S3_DIM = 32`):** Uses cached `openai/clip-vit-base-patch32@3d74acf9` (`pixel_single_zca.bin`, 512D → 32D PCA projection with measured kNN-10 recall & related-vs-unrelated margin vs original 512D space; zero class oracle fed to the medium) + `GeometryRegistry` (`GeometryKey{space_id, version}`) + explicit offline `GeometryBridge` affine/orthogonal migration smoke.
2. **Explicit Correction of Earlier Incomparable Claims (`3898590` vs `8a89a01`):**
   - Earlier `8a89a01` `v3` prototype throughput (`185.9M trans/s` on RTX 3080 Ti) is **not directly comparable** to `3898590` `v2` (`810 ops/s`) as a pure speedup ratio because `v3` (`8a89a01`) omitted generation-checked `HotRef` validation, semantic-indexed cold retrieval, protected pending predictions, real history-steered continuous vector forecasting, decoupled timing (`cadence/tau/omega`), and real pretrained geometry, and ran 8,192 concurrently active frontiers vs `v2`'s ~1.44 ops/step.
   - Earlier `8a89a01` `v3` also used 32-bit modulo ring indexing (`cursor % cap`) which could silently alias overwritten hot slots, and lacked `parent_b` DAG convergence records (counting same-node collisions as convergences). Those semantic defects are **repaired in `v3s` (`continuum_v3_semantic_contract.hpp`)**.

---

## 2. Capability-Preservation Matrix (Parts 1–3 vs `v2`, `v3-proto`, and `v3s-semantic`)

Status legend: `native` = device-resident & causally verified; `hybrid` = device compute + coherent host boundary for growth/checkpoint/migration; `partial` = core mechanism operational with documented scope limits; `missing` = absent in that revision; `deferred` = contract/hook preserved for SO-20.

| Capability (PI Parts 1–3) | `v2` (`3898590`) | `v3-proto` (`8a89a01`) | `v3s` Semantic Foundation (This Revision) | Notes / Verification Target |
|---|---|---|---|---|
| **64-bit logical keys (`Node/Act/Traj/Pred/Evid/Summary`), zero reserved, near-wrap & fork namespace** | `partial` (64-bit IDs, no fork namespace) | `missing` (32-bit IDs, wrap-unsafe) | **`native`** (`LineageNamespace`, `alloc_logical_key`, `fork_lineage`) | Near-wrap boundary & fork namespace unit tests on CPU/CUDA/Metal |
| **Generation-safe `HotRef` / `ColdRef` / `ResolveStatus::{EXACT, SUMMARY, EXPIRED, NOT_YET_PUBLISHED}`** | `partial` (`Handle64`, no `ColdRef`/pub guard) | `missing` (modulo slot aliasing) | **`native`** (`HotRef{slot,gen,expected_key}`, `pub_state`) | Forced hot-ring recycle + node prune/reuse -> zero aliasing |
| **Multi-tier memory hierarchy (Hot ring + Protected rare/pending + Semantic-LSH Cold summaries + Explicit expiration)** | `partial` (host/idle archival; Metal `0` writes) | `partial` (random/strided cold, no semantic index) | **`native`** (64-bucket semantic LSH cold index + `ProtectedRareStore`) | Protected rare & pending survive ring wrap; semantic cold retrieval verified |
| **Bounded associative node history refs (salience/recency/diversity/rare, not `cursor % cap`)** | `partial` (ring per node) | `missing` (`cursor % 4` overwrite) | **`native`** (`NodeHistEntry[8]` utility eviction preserving rare) | Distinct contexts at same node retained & retrieved |
| **Real pretrained embedding ingress + `GeometryRegistry` (`space_id, version`) + offline migration bridge** | `missing` (synthetic 16D) | `missing` (synthetic 16D) | **`hybrid`** (cached CLIP ViT-B/32 512D→32D PCA + `GeometryBridge`) | Measured kNN-10 recall vs 512D; orthogonal bridge smoke; online migration `deferred` |
| **History-conditioned continuous vector prediction (`z_hat_h1`, conditional `z_hat_h2`, `uncertainty`, `env_likelihood != priority`)** | `partial` (scalar `y_pred`, weak 2-step) | `missing` (history did not steer `z_next`) | **`native`** (5-source factor gather -> continuous movement `z_hat_h1/h2`) | Causal ablation/shuffle tests: own, nearby, cross-tile, other-traj history |
| **Optional subsequent candidate resolution + explicit `UNMATCHED` hypothesis** | `partial` | `partial` | **`native`** (`resolved_node_key = 0` preserves `z_hat_h1`) | Unmatched vector triggers tentative node without forcing nearest match |
| **Protected one-shot `PendingPrediction` + strict delayed grounding (reject wrong/dup/expired; no silence truth)** | `native` (`PendingPrediction`) | `missing` (grounded live frontier) | **`native`** (`PendingPredV3S[512]` protected table) | Wrong, duplicate, expired observations explicitly rejected; silence = 0 grounding |
| **Decoupled native timing (`cadence_dt`, `tau_sens`, `omega_phase`) + independent ready times** | `native` | `missing` (collapsed to single `dt`) | **`native`** (3 separate fields + `next_ready_time`) | Weak branch advances at distinct cadence; `SCTRL_SET_TIMING` verified |
| **Concurrent weak branches + true 2-parent DAG convergence (`parent_a` & `parent_b`)** | `partial` (weak forks, no `parent_b`) | `missing` (collision counter only) | **`native`** (`PROV_CONVERGENCE` new `ActRecordV3S` with `parent_a != parent_b`) | Independent branches converge into new causal occurrence without mutating parents |
| **Read-only retrospective reactivation (without rewriting evidence; explicit `EXPIRED` miss)** | `partial` | `partial` | **`native`** (`PROV_RETRO_BRANCH` from retained ancestor; `retro_expired_misses`) | Contradiction reactivates ancestor; old `z_observed`/`m_snap` verified immutable |
| **Coupled morphogenesis (`TENTATIVE -> MATURE -> DORMANT/PRUNED` + `NodeRemap`, immutable `orig_node_key`)** | `native` | `partial` (instant active, no remap) | **`native`** (`NodeMaturity`, `NodeRemapRecord`) | Pruned/reused node preserves old activation `orig_node_key` |
| **6D modulation affecting recall/cadence/priority/plasticity + verified Design D `MicroProgramV3S`** | `native` (no Design D) | `native` (Design D) | **`native`** (`verify_microprogram_s3` + behavioral effect test) | Invalid program rejected; modulation/law change alters recall & cadence |
| **Cross-tile semantic neighbor lookup + tile-local SRAM B+D execution** | `missing` (LSH per segment only) | `missing` (intra-tile only) | **`native`** (`SemanticHashIndex` 64-bucket cross-tile lookup + 16 KB SRAM) | Cross-tile neighbor retrieval explicitly verified |
| **Minimal asynchronous `OrganPacketV3S` boundary** | `deferred` (`OrganPortV2`) | `missing` | **`deferred`** (contract `OrganPacketV3S` wired for sensory/grounding; live LLM deferred) | Preserved cleanly for SO-20 |
| **Coherent-cut `SC19V4S` persistence + headless Vivarium runner** | `native` (`SC19V3` + Go runner) | `partial` (`SC19V4` basic) | **`hybrid`** (`SC19V4S` full integrity + malformed reject + headless runner) | Pending pred, rare history & live branches survive save/restore; bad ckpt rejected |
| **Online dual-space migration, autonomous law evolution, adaptive >32D dim groups, live LLM organ** | `deferred` | `deferred` | **`deferred`** (explicitly scoped to SO-20) | Contracts & version hooks retained |

---

## 3. End-to-End Causal State Transaction Trace

1. **Sensory Perturbation (`OrganPacketV3S`, `direction=0`)** arrives in `GeometryKey(1,1)` -> does **not** carry class labels -> perturbs or spawns a ready frontier with `z_head`, `vel_cur`, `ctx_carry`, `tau_sens`.
2. **Ready Frontier Step (Native Clock `local_time >= next_ready_time`):**
   - Resolve `head_ref` via generation-checked `HotRef` -> `RESOLVE_EXACT` / `RESOLVE_SUMMARY` / `RESOLVE_EXPIRED` (never aliased).
   - **Gather Historical Factors** (respecting `GeometryKey` compatibility): (a) own causal ancestry, (b) current node's bounded `NodeHistEntry[8]`, (c) nearby nodes (intra-tile SRAM + cross-tile `SemanticHashIndex`), (d) other trajectory fragments (deduplicating shared `parent_a`), (e) semantic-bucketed `ColdSummaryV3S`.
   - **Continuous Movement Prediction (`SMOP_PREDICT_CONT`):** compute `z_hat_h1` from `(z_head, vel_cur, ctx_carry, weighted_hist_vel, mod_vec, prog, dt)` and genuine 2nd-step conditional rollout `z_hat_h2`, plus `uncertainty` and `env_likelihood` (distinct from `priority`/`energy`).
   - **Commit `PendingPredV3S`** into protected table (`committed=1, grounded=0`) **before** resolution and **before** any future observation.
   - **Optional Sparse Candidate Resolution (`SMOP_RESOLVE_CAND`):** query compatible semantic nodes; set `resolved_node_key` if within `unmatched_thresh_sq`, else `0` (`UNMATCHED`) and propose `NODE_TENTATIVE` sprout if persistent gap.
   - **Publish Immutable `ActRecordV3S` (`SMOP_EMIT_ACT`):** reserve slot, write payload, publish `pub_state=1` with generation `gen`; update node's bounded `NodeHistEntry[8]` by salience/recency/rare utility; advance independent `next_ready_time` using `cadence_dt` & `mod_vec[2]`.
   - **Weak Branch / Convergence / Retrospective:** spawn `FRONTIER_WEAK` at distinct cadence; create new `PROV_CONVERGENCE` occurrence with `parent_a != parent_b` when two independent frontiers meet; on grounded contradiction, reactivate retained ancestor into `FRONTIER_RETRO` without altering old evidence.
3. **Delayed Observation Grounding (`OrganPacketV3S`, `direction=1`):** matches protected `PendingPredV3S` strictly by `(corr_id, committed==1, grounded==0, expired==0, |obs_time - expected_time| <= accept_window)`; rejects wrong/duplicate/expired packets; writes immutable `z_observed`; updates directed `EdgeV3S::delta_z` & node `z_proto` (honoring `FreezeMask`); triggers retrospective branch if `pred_err_l2 > prog.retro_thresh`.
4. **Endogenous Silence (`I_ext = 0`):** zero observations, zero fabricated ground truth (`outcomes_grounded` unchanged); frontiers continue or enter `FRONTIER_QUIESCENT` organically based on energy/uncertainty/modulation.

---

## 4. EmbeddingGemma-2 Multimodal Geometry, Qwen Organ Boundary, Critic Audit & Verification (`results/so19_v3s_semantic_foundation.json`)

1. **Hierarchical Pretrained Geometry (`google/embeddinggemma-2` + CLIP Fallback):**
   - Cached local `google/embeddinggemma-2` (`mlx-community/embeddinggemma-2-8bit@7505ef2f`, `768D` native, `STS` prompt `"task: sentence similarity | query: "`, L2 unit sphere) yields **Matryoshka `256D` kNN-5 recall = `0.8375`** vs `768D` (`128D = 0.6750`, `32D = 0.4833`) and **multilingual EN/UK/ES/JA cosine `0.979` vs unrelated `0.742` (`margin = +0.2371`)**.
   - **Coarse-to-Fine GPU Locality:** `S3_DIM = 32` (`16 KB/tile` fp16 SRAM) performs fast tile + cross-tile LSH candidate narrowing; `S3_FINE_DIM = 256` (`d_node_z_fine`, fp16 slab) performs Matryoshka-256 fine cosine reranking (`55,821` fine refines on CUDA 15s smoke, `696,320` on Metal 15s smoke); selected `768D` `SourceAnchorV3S` records are retained for future expansion/migration.
   - **Documented Upstream Tooling Blocker:** `mlx_vlm 0.7.12` (`gemma4/vision.py`) expects 4D `(B,C,H,W)` `pixel_values` while `EmbeddingGemma2Processor` produces pre-patched 3D `(1,2520,768)`. Multilingual EmbeddingGemma-2 `768D → 256D/32D` is verified natively on CUDA and Metal; cached `openai/clip-vit-base-patch32` (`pixel_single_zca.bin`, 480 images, `512D → 32D`, `kNN-10 = 0.559`, `sep = +0.230`) remains verified on CPU ref.
   - **Future Qwen Associative Organ Boundary:** `OrganPacketV3S` carries distinct `organ_space_key` and `needs_learned_bridge`; all three backends strictly reject unbridged foreign-organ packets (never directly comparing Qwen hidden states with EmbeddingGemma-2 vectors).

2. **Independent Semantic & Concurrency Critic Audit — All P0 & P1 Resolved:**
   - **P0-1 (Torn reads & locks):** Added full seqlock pre/post `pub_state + gen + act_key` validation bracketed by `__threadfence()` (CUDA) and MSL 3.2 `atomic_thread_fence(mem_device, seq_cst, device)` (Metal), plus Metal per-node `node_locks` around `NodeHistEntry[8]` and atomic `visit_count`/`useful_hits`.
   - **P0-2 (Foreign-organ & NaN rejection):** Enforced strict rejection of unbridged foreign `organ_space_key` and non-finite `z_vec`/`vel_obs` across CPU Ref, CUDA, and Metal.
   - **P0-3 (CUDA concurrent grounding):** Guarded CUDA grounding plasticity with `node_locks` and closed the expired-vs-grounded race.
   - **P1-1/3/4/5:** Added CUDA `frontier_z_fine` movement tracking & Metal Step 5 Matryoshka-256 reranking, `PendingPredV3S` overflow guard (`S3_INVALID_SLOT`), Metal `protected_rare` active-pending guard & backwards Source 4 scan, `SC19V4S` header+payload FNV-1a64 integrity checksum, and genuine `MicroProgramV3S::code[]` opcode execution across all 3 backends.

3. **Verified Acceptance & 15-Second Resident Smoke Summary (`results/so19_v3s_semantic_foundation.json`):**
   - **CPU Reference (M5 Pro, `so19_v3s_acceptance`):** **16/16 PASS** (`0` warnings; CLIP `kNN-10 = 0.559`, all 5 causal ablations verified, orthogonal bridge `heldout_knn_recall = 1.0`, header tamper + foreign-organ + NaN rejection verified).
   - **Apple Metal 3.2 (M5 Pro, `continuum_v3s_metal`):** **11/11 PASS** (`0` warnings, `embeddinggemma2` loaded); 15s smoke (`8K/1K`): `139,264` useful transitions / `139,291` published activations (`9,240 trans/s`), `696,320` Matryoshka-256 fine refines, `901,297` cross-tile nearby hits, `124,871` cold summaries, `10,094` protected rare, `27,392` silence transitions, `finite_ok=1`, `SC19V4S` saved.
   - **NVIDIA CUDA RTX 3080 Ti (`continuum_v3s_cuda`, `cuda:0`):** **11/11 PASS**; 15s smoke (`8K/1K`): `55,821` useful transitions / `59,027` published activations (`3,711 trans/s`), `55,821` Matryoshka-256 fine refines, `1.91M` cross-tile nearby hits, `767k` cold summary hits, `262` grounded outcomes, `182` retro branches, `10,736` silence transitions, `45.3 MB` VRAM, `top1pct_visit_share = 0.426`, `SC19V4S` PASS.
   - **NVIDIA CUDA RTX 3060 (`continuum_v3s_cuda`, `cuda:1`):** **11/11 PASS**; 15s smoke (`8K/1K`): `55,905` useful transitions / `59,112` published activations (`3,724 trans/s`), `55,905` fine refines, `1.90M` cross-tile hits, `263` grounded outcomes, `185` retro branches, `45.3 MB` VRAM, `SC19V4S` PASS.

4. **Residual Risks & Deferred SO-20 Scope:**
   - CUDA `k_v3s_tile_step` uses 255 registers (`localSizeBytes = 3,456 B`, `maxActiveBlocks/SM = 2`); splitting the 5-source gather into a register-lean stage or adding warp-cooperative 256D cosine (`full_warp_cos256`) is tracked cleanly for SO-20 if needed.
   - **Honest Fine Geometry Labeling:** Current `v3s` performs **32D history-conditioned continuous prediction + Matryoshka-256 fine contextual retrieval/reranking** (not a full 256D continuous forecast); CUDA persists both `node_z_fine` and `frontier_z_fine` (`FINE_FLAG_NODE | FINE_FLAG_FRONTIER | FINE_FLAG_ANCHORS`), Metal persists `node_z_fine` + anchors (`FINE_FLAG_NODE | FINE_FLAG_ANCHORS`, `frontier_bytes = 0`), and CPU Ref explicitly marks coarse-only (`fine_dim = 0`).
   - Online dual-space migration, autonomous law discovery, live Qwen associative organ integration, and long-term developmental qualification remain explicitly deferred to SO-20.

---

## 5. Bounded Semantic Closure (`7753287954` / `7753673271` / `7753693038`, `results/so19_v3s_bounded_closure.json`)

1. **P0 Lifetime & Causal Closure Completed Across CPU Ref, CUDA, and Metal:**
   - **A (Fine State + Atomic POSIX Save + Prompt Profile):** `SC19V4S` upgraded to `v5` with `FineStateSection` persisting exact raw `fp16` `node_z_fine` (+ `frontier_z_fine` on CUDA) and `SourceAnchorV3S` records via atomic same-directory `.tmp.<pid>` → `fsync` → `rename` → parent-dir `fsync` (`write_atomic_sc19v4s`), rejecting coarse-only restore in fine mode and enforcing `prompt_profile_hash` at ingress and checkpoint load.
   - **B (Causal DAG `parent_b`, Not Proximity):** Replaced post-forecast mutable frontier scans with immutable previous-wave `HeadSnapshotV3S`; `rec.parent_b` is recorded **only** when another trajectory's published activation genuinely contributed nonzero causal velocity weight during Source 4 gather (`prox_pb = 0` verified for close encounters).
   - **C (Atomic `PendingLifecycle`, Exact `(target_pred_key, target_horizon)`, Safe Protection & Monotonic Keys):** Single atomic `PendingLifecycle` CAS (`PEND_COMMITTED -> PEND_CLAIMED -> PEND_GROUNDED`, mutually exclusive with `PEND_EXPIRED`), exact `(target_pred_key, target_horizon)` matching with ambiguous `corr_id` rejection, non-overwriting `evacuate_to_protected`, and strictly monotonic 48-bit key allocation (returning `KEY_NONE` at boundary instead of XOR wrap alias).
   - **E (Minimal Reusable Headless `--mode live` Runner):** Implemented on CUDA and Metal (`--duration-sec`, `--ckpt-in`, `--ckpt-out`, `--ckpt-interval-sec`, `--obs-interval-sec`) with zero forced energy top-ups and zero fabricated observations from `z_hat_h1`; verified start → silence → atomic checkpoint → fresh resume.
2. **Supplement 2 Measured GPU Diagnosis & Targeted Fixes (`results/so19_v3s_bounded_closure.json`):**
   - Replaced 512-slot linear retention scans with a device-resident exact `16K` open-addressing `RetainedDirEntry` directory and unified cross-wave scheduling onto one authoritative dispatcher (`deferred_ready = 0`).
   - **Measured 3060 vs 3080 Ti Explanation:** At `8K/1K` (`32` tiles = `32` CTAs, `26` nonempty tiles, `3.88` mean ready frontiers/tile), 54 of RTX 3080 Ti's 80 SMs sit idle (`124.6k trans/s` vs RTX 3060's `135.9k trans/s` across 28 SMs). At `64K/8K` (`256` tiles saturating all 80 SMs at `2` active blocks/SM), **RTX 3080 Ti scales 5.74× to `715.4k trans/s` (`2.20×` RTX 3060's `325.1k trans/s`)**, and **M5 Pro Metal reaches `971.3k trans/s` (`332.1k` at `8K/1K`)**, with `deferred_ready = 0` and honest natural quiescence (`512` / `4,096` quiescent primary frontiers without forced stimulus).
   - **All Acceptance Suites PASS:** CPU Ref **16/16**, Metal **11/11**, RTX 3080 Ti **11/11**, RTX 3060 **11/11** (`0` compiler warnings).
