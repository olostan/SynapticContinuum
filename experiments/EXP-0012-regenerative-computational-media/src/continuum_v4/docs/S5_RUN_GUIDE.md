# SynapticContinuum V4 — S5 Run Guide & Architecture Reference

- **Branch**: `feat/continuum-v4-integrated`
- **Pinned Design SHA**: `42bd58f2f0b36a283616f40d91cfa3c8855559b3`
- **Verified Fixture**: `v4_world_eg2.bin` (`n=128`, `d=768→256`, SHA256 `b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20`)

---

## 1. Component-to-Contract Matrix

| Component | Owner | Backend / Placement | Key Invariants | Verification |
|---|---|---|---|---|
| `common/v4_*.hpp`, `backends/backend_iface.hpp` | `contract-core` | Shared portable C++17/20 (`V4_HD`) | 128-bit `LogicalId`, `PhysHint != identity`, C4 `proj32` guard, C3 `F1=512` independent of `H`, C5 batch leases, zero zlib | `make check-headers` (`g++` + `nvcc`) |
| `backends/cuda_backend.{hpp,cu}`, `backends/cuda_kernels.cuh` | `cuda-backend` | `x299` RTX 3080 Ti (`cuda:0`) / RTX 3060 (`cuda:1`) | Dynamic `cudaMemGetInfo` clamp (`>=512 MiB` headroom, `<=6 GiB` lease), **0 SASS atomics**, pinned staging | `v4_s0_probe --backend cuda`, `v4_suite --gate all` |
| `backends/metal_backend.{hpp,mm}`, `backends/metal_shader_src.hpp` | `metal-backend` | `m5` Apple M5 Pro (MSL 3.2) | Runtime `newLibraryWithSource`, `MTLResourceStorageModeShared`, `<=4 GiB` unified lease, **0 atomics**, byte-exact ABI check | `v4_s0_probe --backend metal`, `v4_suite --gate all` |
| `backends/cpu_backend.{hpp,cpp}`, `runtime/*`, `apps/continuum_v4_run.cpp` | `native-runtime` | CPU oracle + orchestration (dispatches CUDA/Metal/CPU) | Batch-epoch leases, hot→warm→cold demotion (C4 exact endpoints), `A0/A1/A2/A3`, `D0/D1`, `M6`, atomic 2-root checkpoints, S4 `OrganHub`/`G_c`/`G_internal`/`E0`/`F_m` | `v4_suite --gate all`, 15m/3m/2m runs |
| `world_organs/*`, `learning/*` | `world-learn` | CPU irregular/fit → GPU model upload | Monotone `public_release_seq`, C5 8-watermark cut, group credit `<=1.0`, dual/primal SVD ridge, `H1a`/`H1b`, `OrganHub` single-winner wait | `test_w5`, `test_w6`, `test_w9`, `v4_suite --gate all` |
| `vivarium/v4_*.go` (`serve-api`) | `vivarium-obs` | Go stdlib-only on `x299`/`m5`/`lenobox` | Strictly read-only GET/HEAD `/api/v1/*` (405 on mutations), 49 cataloged metrics, `.jsonl.gz` history surviving restart, unified-memory honest labeling | `go test -race ./...`, cross-host `curl` |
| `apps/v4_suite.cpp`, `apps/v4_suite_s23.cpp`, `apps/v4_suite_s4.cpp` | `verifier` | `x299` CPU/CUDA:0/CUDA:1, `m5` Metal, `lenobox` CPU | Adversarial seams (C1–C5), swapped-future leak tests, torn checkpoint, shadow/fork isolation, S4 single-winner/E0/observer-off parity | `v4_suite --gate all` |

---

## 2. Implemented Dataflow

```mermaid
flowchart LR
    W["DevWorld (v4_world_eg2.bin)\nprefix release queue"] -->|"OBSERVED_REPORT"| S["SlabStore\n(WRITING->PUBLISHED->RETIRING->RECLAIMED)"]
    S -->|"C5 SlabReadLease\n(once per batch epoch)"| CB["ContextBuilder (C0/C1/C2)\n+ A1 pre-shortlist + A3"]
    A["AssociationStore\n(A1 tau=10s, A2 ring, r_expr tau=30s)"] --> CB
    R["RendezvousIndex\n(optional derived, off/lag/on)"] -.-> CB
    CB -->|"PreparedContextItem"| GPU["IBatchBackend\n(CUDA / Metal / CPU)"]
    GPU -->|"BatchOutputItem\n+ primary/alt FP16 rows"| S
    S -->|"observed anchor"| EM["EvidenceMatcher\n(C5 8-watermark cut, credit<=1)"]
    EM --> SS["SampleStore -> RepH1 -> LearnerRidge\n(validation-gated upload_model)"]
    SS -.->|"active_model_"| GPU
    S --> OH["OrganHub + G_c / G_internal / E0 / F_m\n(single-winner wait, fork abandon)"]
    OH -.->|"OBSERVED_REPORT / intent"| S
    S --> CK["CheckpointStore\n(2-root atomic, 5 GB/day cap)"]
    S -.->|"async JSON sidecar"| API["Vivarium serve-api\nread-only /api/v1/*"]
```

---

## 3. Reproducible Build & Run Commands

### Build (zero `-lz` dependency on all hosts)
```bash
cd experiments/EXP-0012-regenerative-computational-media/src/continuum_v4
make check-headers
make s0_probe
make suite
make run
```
Binaries default to `/mnt/work/v4_scratch/builds/` on `x299` and `~/v4_scratch/builds/` on `m5`/`lenobox`.

### Remote Sync (`m5` or `lenobox`, NEVER uses `--delete`)
```bash
python3 tools/fleet_sync_run.py --host m5 --remote-cmd "make run && make suite"
python3 tools/fleet_sync_run.py --host lenobox --remote-cmd "make run && make suite"
```

### Verification Suite (all 5 host/backend targets)
```bash
$BUILD_DIR/v4_suite --gate all --backend cuda  --device 0 --fixture $FIX --json $LOGS/s4_cuda0.json
$BUILD_DIR/v4_suite --gate all --backend cuda  --device 1 --fixture $FIX --json $LOGS/s4_cuda1.json
$BUILD_DIR/v4_suite --gate all --backend metal            --fixture $FIX --json $LOGS/s4_metal.json
$BUILD_DIR/v4_suite --gate all --backend cpu              --fixture $FIX --json $LOGS/s4_cpu.json
```

### S5 Bounded Runs (see `configs/s5_*.json`)
```bash
# x299 RTX 3080 Ti (15 min)
/mnt/work/v4_scratch/builds/continuum_v4_run \
  --backend cuda --device 0 --host-id x299 \
  --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
  --individual-dir /mnt/work/v4_scratch/runs/s5_cuda0_15min \
  --duration-sec 900 --silence-after-sec 450 --silence-dur-sec 90 \
  --obs-interval-sec 2 --microscope-interval-sec 0 \
  --pred-law P2b --sel-law T1 --context-law C2 --assoc-law A3 \
  --rep-law H1b --disp-law D1 --mod-mode normal --retention-policy R1 \
  --index-mode on --rdv-birth-dist 0.08 --max-frontiers 64 --batch-target 16 \
  --ckpt-out /mnt/work/v4_scratch/runs/s5_cuda0_15min/checkpoints \
  --ckpt-interval-sec 120 --seed 40500
```

### Read-Only §3B Observability API
```bash
$BUILD_DIR/vivarium --root $RUNS_ROOT serve-api --bind 0.0.0.0:8420 --host-id x299
curl -s http://127.0.0.1:8420/api/v1/health | jq .
curl -s http://127.0.0.1:8420/api/v1/hosts | jq .
curl -s "http://127.0.0.1:8420/api/v1/telemetry/latest?host=x299&run=s5_cuda0_15min" | jq .
curl -s "http://127.0.0.1:8420/api/v1/telemetry/history?run=s5_cuda0_15min&last_sec=120&bucket_sec=10" | jq .
```

---

## 4. Resource, Security & Failure Policy
- **GPU Leases**: `x299` `cuda:0`/`cuda:1` dynamic `cudaMemGetInfo` clamp reserving `>=512 MiB` free headroom (`<=6 GiB` cap); `m5` Apple M5 Pro `<=4 GiB` unified memory (honestly labeled `unified_memory: true, dedicated_vram_bytes: null`); `lenobox` `<=8 GiB` RAM / `<=8` threads.
- **Run Caps**: Hard cap `30 min` per scratch run; incremental scratch budget `<=30 GB` fleet-wide; native checkpoint write cap `<=5 GB/day`.
- **Security**: `serve-api` exposes strictly read-only GET/HEAD `/api/v1/*` JSON routes (405 on POST/PUT/PATCH/DELETE, no `/api/control`, no HTML/UI, bounded response size). `fleet_sync_run.py` never runs `rsync --delete`.
- **Failure Handling**: Non-finite vectors rejected cleanly (`nonfinite_rejects`). Stale `PhysHint`s rejected read-only (`stale_hint_misses`). Torn checkpoints fall back to previous valid root (`ckpt_prev.v4c`). Incompatible `H` basis rotations fall back to `H0`.

---

## 5. Final S5 Run Results (To Be Populated After 15-Min Runs Complete)

| Run ID | Host / Backend | Duration | `items/s` | `p0` / `p1` / `p2` err | `evidence_matched` / `leaked` | `a3` / `d1` / `rdv` | `organ` / `e0` | `ckpt` / `demotions` | Mem / Temp |
|---|---|---|---|---|---|---|---|---|---|
| `s5_cuda0_15min` | `x299` `cuda:0` | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| `s5_metal_15min` | `m5` Metal | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| `s5_cpu_120s` | `lenobox` CPU | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

---

## 6. Unresolved Scientific Questions & Next Comparison Candidates
- Does `P2b+H1b` produce statistically reliable held-out prospective advantage over `P0`/`P1` on larger, noisier multi-modal worlds beyond the 128-item `v4_world_eg2.bin` cone?
- Does a compact slab-hint batch ABI (removing inline `PreparedContextItem` 11 KiB H2D copies) materially improve discrete-GPU end-to-end throughput once `max_frontiers` scales to 8K–64K?
- Do `G_c`, `G_internal`, and `E0` develop causally measurable history-sensitive preferences compared to matched passive/random/disabled controls across longer multi-hour lifetimes?
- Can real image/audio encoders registered under separate `GeometryKey`s establish validated cross-modal bridges without semantic leakage?
