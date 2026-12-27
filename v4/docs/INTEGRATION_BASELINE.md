# SynapticContinuum V4 — Integration Baseline & Chief Architect Teach-Back

> **Historical baseline (PR #91, 2026-12-20):** This document reflects the initial V4 S0–S5 integration baseline. Note that `x299` `cuda:1` has since been upgraded from RTX 3060 to RTX 5060 Ti (`sm_120`), and V4 has progressed through Campaign 07 (PR #118). See [`../../CURRENT_STATE.md`](../../CURRENT_STATE.md) and [`../../RESEARCH_FLEET.md`](../../RESEARCH_FLEET.md) for current state.

- **Branch**: `feat/continuum-v4-integrated`
- **Pinned Design SHA**: `42bd58f2f0b36a283616f40d91cfa3c8855559b3` (PR #89 merged; 5 canonical design blobs identical to `ee2e84682760168a513788e222915f0742c3c88e`)
- **Charter**: GitHub Issue #90 (body + all 3 steering amendments) and Issue #88 through D97
- **Session Envelope**: 12h wall-clock checkpoint (`2026-12-19T11:46 PST` → `2026-12-19T23:46 PST`), hard cap 30 min per individual scratch run, incremental scratch budget ≤ 30 GB fleet-wide, native checkpoint write cap ≤ 5 GB/day (~3.31 MiB/min).
- **Governance**: One autonomous continuous implementation, verification, and tuning round; one final PI/owner review (`READY FOR V4 INTEGRATED IMPLEMENTATION REVIEW`). No self-merge to `main`, no long scientific campaigns.

---

## 1. Complete Causal Loop (Chief Architect Teach-Back)

Continuum V4 and Vivarium form two decoupled, asynchronous streams:
- **Continuum** owns immutable occurrences, temporal histories, context construction, continuous vector prediction, continuation selection, endogenous recall/priming/bridges, dispositions, representation development, modulation, and initiative.
- **Vivarium** owns lifecycle supervision, leases, checkpoints/forks, bounded headless observability (§3B), independent situated experience delivery, and isolated scientific scoring (`Z`).

### Trace A: New Situated Observation (`OBSERVED_REPORT`)
1. **World → Organ → Ingress**: Vivarium's developmental environment advances under its own clock/epoch and emits a monotone `public_release_seq`. A sensory organ encodes only the observable prefix in registered geometry `G0` (256D L2-normalized FP16, pinned `EmbeddingGemma-2` profile) with source/receipt/acquisition intervals and group/track hints—never hidden entity IDs, future frames, or ground truth.
2. **Occurrence Publication**: Ingress validates schema, finite norm, geometry key, `prompt_profile_hash`, and bounds, then publishes an immutable `Occurrence` (`ActId = {ns_epoch, local_seq}`, `OccRole::OBSERVED_REPORT`) into a producer-owned SoA slab (`WRITING → PUBLISHED`). Physical row hints (`PhysHint{slab_id, row_idx, expected_gen}`) are stored beside logical `ActId`s, never used as identity.
3. **Context Construction (As-Of)**: The continuation owner prepares a compact `PreparedWorkQueueDescriptor` + `PreparedContextItem` (`C0/C1/C2`). It pairs the fresh own predecessor/suffix with bounded older anchors, independent other-trajectory windows, co-context siblings, optional `A1` active primed windows (**merged pre-shortlist**, outside unprimed top-32), optional `A3` durable bridges, optional lagged `RendezvousIndex` shortlist, optional `H` context state, and latest compatible `M6` modulation snapshot. Every consumed derived view carries a conservative transitive `max_public_release_seq` watermark.
4. **Batch-Level Lease & Native GPU Execution**: Before kernel dispatch, the host/dispatcher acquires **one coarse `SlabReadLease` per unique referenced slab epoch** (C5: **zero per-row/thread lease atomics in GPU kernels**). CUDA or Metal executes coalesced 256D gather (checking bounds, gen, valid_len, and `ActId` read-only), computes base `F1` (`512` features independent of `H`) + optional `H` residual adapter, produces 0–4 continuous ambient displacement candidates (`P0`/`P1`/`P2a`/`P2b`, `N(z + clip(d, 2.0))`), and runs `T0`/`T1` selection (`q = R + 0.1p - 0.2r_rep + 0.1·ctx_M + 0.1·d1_disp`, optional weak branch when `1-dot ≥ 0.1` and within `0.15`, or `PARK/NO_ACTION` when `q ≤ 0`).
5. **Owner-Local Publication & Commitment**: Output rows are written to a pre-reserved output slab span and released after completion fence; lease releases on completion. Sampled eligible world forecasts atomically seal a `PredictionCommitment` receipt (`PredId`, `PROSPECTIVE_PUBLIC`, horizon, sealed context recipe, watermarks) *strictly before* `target_release_seq` in an isolated commitment table (cap 4096).
6. **Asynchronous Evidence & Learning**: Later public reports arrive independently. `evidence_matcher` matches by `(target, time_domain, interval±tol)` and verifies `receipt_seq < target_release_seq` and no consumed watermark `≥ target_release_seq`. Appends immutable `Evidence`, normalizes effective credit per independent transition group (`sum ≤ 1`), updates source reliability (Beta `a=b=1`, cap 64), and appends immutable `ContextRecipe`s to a byte-capped sample store. Background `learner_ridge` fits adaptive scale-aware SVD ridge (`P2a`/`P2b` + zero-init `H` residual) on chronological independent groups, publishes at `influence = 0` for one-step shadow validation (or isolated lineage fork for stateful laws), and promotes compatible versions that genuinely alter subsequent GPU batches.

### Trace B: Silent Thought (Zero External Ingress)
When external sensory ingress and organ replies are disabled:
1. Previously eligible/delayed/parked heads may still wake from their own scheduled due boundary (`next_due_ms = t_boundary + c0*(1 + floor(log2(1 + local_steps)))`, capped `16*c0`), an already-issued recall cue, or a surviving `A1` active primed window (`tau = 10s`, keyed by `(WindowId, role)`). No wall-clock pulse invents new thought and no energy floor forces firing.
2. Same GPU batch contract gathers retained context, runs `P0–P2b` + `T1`, emits an `OccRole::IMAGINED` (or `RECALLED`) occurrence with actual causal parents (≤ 1 primary + 3 material contributors), pulses `A1` priming and `A2` approximate-context habituation (32-entry role/history-aware cosine ring), and optionally nominates `A3` bridges (consolidated only on distinct-episode reuse) or `Rn0` distinctions.
3. Imagined occurrences never enter empirical world-outcome denominators and never self-certify truth. They can causally alter subsequent recall, priming, `M6` modulation, `D1` scoped contingencies, `G_internal` non-horizon inquiry, or `E0` optional expression attempts (with separate `r_expr` `tau=30s` trace). If all heads park with no due/cue/wait, the medium lawfully becomes quiet.

### Why V4 Is Neither an LLM, Reactive Graph, nor Random Walk (and Limits)
- **Not an LLM**: No token stream or language ontology runs inside propagation; coordinates are continuous 256D vectors with versioned geometry profiles, and pretrained embeddings are defeasible priors, not truth.
- **Not a reactive graph**: Rendezvous points are mutable, derived, optional reverse indexes; disabling them leaves occurrences, context, and predictions intact with zero coordinate mutation.
- **Not a random walk**: History-conditioned predictions (`P1`/`P2a`/`P2b`), independent group-normalized evidence credit, prospective public release cuts, and `A1`/`A3`/`H1`/`D1` plasticity couple past experience and internal activity to future dispositions.
- **Honest scientific caveat**: Implementing V4 establishes an investigable causal medium and controlled probes. It **does not guarantee** emergent mature cognition, generalization advantage over simpler baselines, or subjective experience; null empirical results are reported honestly alongside working mechanics.

---

## 2. Verified Fleet Preflight & Resource Leases (2026-12-19T11:46 PST)

| Host | Hardware | Free RAM / Disk | Toolchains | Active Workloads & Lease | Scratch Root |
|---|---|---|---|---|---|
| `x299` (`192.168.86.102`) | i9-10920X (12c/24t), RTX 3080 Ti (12 GiB), RTX 3060 (12 GiB) | 50+ GiB RAM / 820 GiB `/mnt/work` | `nvcc 12.4` (`sm_86`), `g++ 15.2`, `clang++ 21.1.8`, `go 1.27.5`, `gh` (`/mnt/work/tools/mise/shims`) | User approved stopping `llama-server` (stopped cleanly 2026-12-19); full ~12 GiB free on `cuda:0` and `cuda:1`. Dynamic `cudaMemGetInfo` clamp reserving ≥ 512 MiB headroom; default V4 lease **≤ 6 GiB** on `cuda:0` / `cuda:1` (sequential GPU runs, no uncontrolled dual-GPU full load). | `/mnt/work/v4_scratch/` |
| `m5` (`192.168.86.31`) | Apple M5 Pro (18c, 64 GiB unified) | ~24+ GiB reclaimable / 389 GiB free | Apple `clang++ 21.0.0`, `go 1.27.4`, Metal MSL 3.2 runtime compile (`newLibraryWithSource`), `openrsync` | Clean of continuum/vivarium jobs. Lease: **≤ 4 GiB unified memory**. Cached `embeddinggemma-2-8bit@7505ef2f` + venv `~/code/SynapticContinuum/.venv/bin/python`. | `/Users/olostan/v4_scratch/` |
| `lenobox` (`192.168.86.61`) | Ryzen 5 PRO 5650GE (12t, 30 GiB) | 28 GiB RAM / 404 GiB free | `g++ 15.2`, `go 1.27.5`, `rsync 3.5.2` (**NO `zlib1g-dev`**; C++ targets must NOT depend on libz!) | Clean (`ollama serve` idle). Lease: **≤ 8 GiB RAM, ≤ 8 threads**. | `/home/olostan/v4_scratch/` |

### Verified Cached Geometry Fixtures (Zero Downloads)
- `eg2_fixture.bin` present on `x299` (`~/.cache/synaptic-continuum/so19_embeddinggemma2/eg2_fixture.bin`) and `m5` (identical SHA256 `24d2236be09ac3cba94cd67431d983bd39bcf0d14a926b37e32168e89cf0a3e2`), copied to `x299:/mnt/work/v4_scratch/fixtures/` and `lenobox:~/v4_scratch/fixtures/`. Layout: `uint32 n_items(48)`, `uint32 src_dim(768)`, `float32[48*768]` L2-normalized, `uint32 modality[48]` (all 0 = text).
- Richer developmental world fixture `v4_world_eg2.bin` + `manifest.json` (SHA256) to be generated offline on `m5` using cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` (`STS: 'task: sentence similarity | query: '`) and synced to `v4_scratch/fixtures/` on `x299` and `lenobox`.

---

## 3. Asset Reuse Manifest

| Existing Asset | Status | Rationale |
|---|---|---|
| `vivarium/watchdog.go`, `contract.go`, `commands.go`, `v2_commands.go` | **Reused / Adapted** | Reuse Go host health probes (`HostHealth`, Darwin/Linux mem/thermal), gzip chunk conventions, individual dir/manifest conventions, and process lifecycle safety without mutating v1/v2 handlers or tests. |
| `vivarium/v2_ui.go` | **Intentionally Replaced (§3B)** | Old UI server exposed unauthenticated `POST /api/control` and HTML. New V4 `v4_api.go` serves strictly read-only versioned `/api/v1/*` JSON endpoints (405 on mutations, configurable `0.0.0.0` bind, bounded history/pagination). |
| `src/gpu_first/Makefile`, `continuum_v3s_cuda.cu`, `continuum_v3s_metal.mm` | **Adapted Patterns Only** | Reuse `-arch=sm_86`, `--fmad=false` / `newLibraryWithSource` MSL 3.2 runtime compile, and `MTLResourceStorageModeShared`. Intentionally reject v3s tile-as-ontology, inline back-index updates, global scans, and per-row locks. |
| `eg2_fixture.bin` (`embeddinggemma-2-8bit@7505ef2f`) | **Reused Read-Only** | Real verified multilingual 768D→256D Matryoshka text embeddings (zero downloads). |
| `so06..so09_remote_runner.py` & `node_telemetry.py` | **Adapted Patterns** | Reuse scoped SSH/rsync + compact JSON manifest patterns in `src/continuum_v4/tools/fleet_sync_run.py`; no destructive `--delete` against existing checkouts. |
| `src/gpu_first/*`, `runs/`, `so18/`, `so19*`, `so13_sealed/` | **Preserved Untouched** | Frozen historical evidence and reference implementations remain immutable. |

---

## 4. Component-to-Contract Map

| Component / Package | Canonical Refs | Owner | Backend / Placement | Key Invariants & Missing/Stale Policy | Executable Test |
|---|---|---|---|---|---|
| `common/v4_*.hpp`, `backends/backend_iface.hpp` | `01` §§1–6, `03` §§1–2 | `contract-core` | Shared portable C++ / `CONTINUUM_HD` | 128-bit `LogicalId`, `PhysHint != identity`, C4 `proj32` non-Matryoshka guard, C3 base F1=512 separate from H, C5 batch leases | S0/S1 compile + `v4_suite` |
| `backends/cuda_backend.*`, `apps/v4_s0_probe.cpp` | `03` §§1–2, D94, C5 | `cuda-backend` | x299 RTX 3080 Ti / 3060 (`sm_86`) | Zero per-gather atomics, read-only gen/bounds/ActId check, dynamic `cudaMemGetInfo` lease clamp, nonfinite reject | `v4_s0_probe --backend cuda` |
| `backends/metal_backend.*`, `tools/extract_v4_world_eg2.py` | `03` §§1–2, D94, C5 | `metal-backend` | m5 Apple M5 Pro (MSL 3.2) | Runtime `newLibraryWithSource`, `MTLResourceStorageModeShared`, simdgroup-cooperative 256D gather, exact ABI parity | `v4_s0_probe --backend metal` |
| `backends/cpu_backend.*`, `runtime/*`, `apps/continuum_v4_run.cpp` | `01` §§3,5–6, `03` §§1–6, C1–C5 | `native-runtime` | CPU oracle/fallback + runtime orchestration (dispatches CUDA/Metal/CPU) | Batch-epoch leases, slab lifecycle, C0/C1/C2 + A1 pre-shortlist + A2 ring + A3 bridges + D0/D1 + M6 + async ckpt/fork/downtime | `v4_suite` S0–S4 + Vivarium runs |
| `world_organs/*`, `learning/*` | `01` §4, `02` §§1–6, C2–C5 | `world-learn` | CPU irregular/fit + publishes resident model snapshots to GPU | Monotone `public_release_seq`, transitive watermarks, group credit ≤1, adaptive SVD ridge, H1a/H1b, `G_c`/`G_internal`/`E0`, single-winner waits | `v4_suite` S1–S4 |
| `vivarium/v4_*.go` + `serve-api` | #90 §3B, D97, `VIVARIUM.md` | `vivarium-obs` | Go service on x299/m5/lenobox | Strictly read-only GET `/api/v1/*`, cached async sampling (~2–5s), no GPU sync, explicit `null`+`missing_reason`, unified-memory labeling | `go test ./...` + live cross-host curl |
| `apps/v4_suite.cpp` | `04` §§3–4 | `verifier` | x299 CUDA, m5 Metal, lenobox CPU | Independent adversarial audits, C1–C5 seams, swapped-future leak tests, shadow/fork isolation, torn ckpt, observer-off parity | `v4_suite --all` |

---

## 5. Dependency DAG & Swarm Execution Waves

```mermaid
flowchart LR
    W0["W0: contract-core (ABI, math, geometry, Makefile)"]
    W0 --> W1["W1: cuda-backend (S0 CUDA)"]
    W0 --> W2["W2: metal-backend (S0 Metal + EG2 world fixture)"]
    W0 --> W3["W3: native-runtime (CPU oracle, slabs)"]
    W0 --> W5["W5: world-learn (dev_world, evidence_matcher)"]
    V7["W7a: vivarium-obs (read-only /api/v1/*)"]
    W1 & W2 & W3 & W5 & V7 --> G0["G0: Physical S0 Probe + Go Tests"]
    G0 --> G1["G1: S1 GPU Living Loop + 60-120s Vivarium Runs + Live API"]
    G1 --> G23["G2/G3: S2 Ridge/H1/A3 + S3 M6/D1/Ckpt/Fork + 2-5m Runs"]
    G23 --> G45["G4/G5: S4 Organs/G/E0 + S5 Configs + 15-30m Runs + Final PR"]
```

---

## 6. Operational File Sizing & Security Rules
- Handwritten V4 source files target **≤ 600 LOC** (justify exceptions explicitly if device shader embedding requires it).
- No `zlib` dependency in C++ (Go `compress/gzip` handles archive/telemetry compression).
- No large binaries/checkpoints/raw run logs committed to Git.
- No destructive `rsync --delete` against existing repositories or reference directories.
- No unauthenticated mutation/control/exec endpoints on the §3B HTTP listener.
