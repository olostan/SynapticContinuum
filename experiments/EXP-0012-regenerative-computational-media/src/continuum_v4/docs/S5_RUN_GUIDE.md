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

### Progressive Async Telemetry Monitoring Cadence
For long-running runs, poll cached read-only `/api/v1/telemetry/latest` (zero native/GPU overhead) on a progressive cadence: **`10s → 30s → 1m → 2m → 4m → every 3m`**. At each checkpoint, inspect:
- **Propagation**: `items_per_sec`, `imagined_emitted`, `alt_emitted`, `stale_hint_misses`, `nonfinite_rejects`.
- **Silence integrity**: `in_silence`, `silence_obs_ingested` (must remain `0`).
- **Structure & learning**: `rdv_centers`, `p2_model_version`, `law_shadow_evals`, `p0_cos_error`/`p1_cos_error`/`p2_cos_error`, `h1_dim`.
- **Memory & durability**: `a3_bridges`, `d1_entries`, `slab_demotions`/`slab_reclaims`, `ckpt_count`/`ckpt_bytes_written`.
- **Organs & initiative**: `organ_queries_dispatched`/`organ_waits_resumed`/`organ_timeouts`, `e0_attempts`/`e0_withheld`, `fm_pred_err`.
- **Host health**: GPU VRAM / unified memory allocated, utilization, thermals, and power draw.

---

## 4. Resource, Security & Failure Policy
- **GPU Leases**: `x299` `cuda:0`/`cuda:1` dynamic `cudaMemGetInfo` clamp reserving `>=512 MiB` free headroom (`<=6 GiB` cap); `m5` Apple M5 Pro `<=4 GiB` unified memory (honestly labeled `unified_memory: true, dedicated_vram_bytes: null`); `lenobox` `<=8 GiB` RAM / `<=8` threads.
- **Run Caps**: Hard cap `30 min` per scratch run; incremental scratch budget `<=30 GB` fleet-wide; native checkpoint write cap `<=5 GB/day`.
- **Security**: `serve-api` exposes strictly read-only GET/HEAD `/api/v1/*` JSON routes (405 on POST/PUT/PATCH/DELETE, no `/api/control`, no HTML/UI, bounded response size). `fleet_sync_run.py` never runs `rsync --delete`.
- **Failure Handling**: Non-finite vectors rejected cleanly (`nonfinite_rejects`). Stale `PhysHint`s rejected read-only (`stale_hint_misses`). Torn checkpoints fall back to previous valid root (`ckpt_prev.v4c`). Incompatible `H` basis rotations fall back to `H0`.

---

## 5. Final Verified S5 Run Results (Commit `76c0efb`)

All 10 runs exited cleanly (`finite_ok=true`, `stale_hint_misses=0`, `nonfinite_rejects=0`, `silence_obs_ingested=0`, `organ_timeouts=0`).

| Run ID | Host / Backend | Dur / `lifetime_ms` | `items/s` (`batch_ms`) | `p0` / `p1` / `p2` (`ver`) | `evid` / `clean` / `leak` | `a3` / `d1` / `rdv` | `organ` resumed/q | `ckpt` / `demote` | Mem / Peak Temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v4_final_cuda0_15m` (`50100`) | `x299` `cuda:0` 3080 Ti | 900s / `899,984` | `71.0k` (`0.225`) | `0.1443`/`0.3115`/`0.3041` (`v7`, `sh=16`) | `540`/`508`/`0` | `810`/`4`/`34` | `3137`/`3137` | `7` (`346KB`) / `225` | `39.3 MiB` / `53.2°C` |
| `v4_final_cuda0_restore_60s` (`50100`) | `x299` `cuda:0` 3080 Ti | 60s / `971,280` (+~11s dt) | `33.3k` (`0.240`) | `0.1467`/`0`/`0.1494` (`v2`, `sh=2`) | `640`/`0`/`600`† | `1712`/`4`/`30` | `231`/`231` | `0` / `0` | `39.3 MiB` |
| `v4_final_cuda0_holdout_90s` (`50901`) | `x299` `cuda:0` 3080 Ti | 90s / `89,997` | `64.2k` (`0.249`) | `0.1501`/`0.2476`/`0.1530` (`v1`, `sh=1`) | `46`/`45`/`0` | `70`/`3`/`2` | `278`/`278` | `0` / `62` | `39.3 MiB` |
| `v4_final_cuda0_obsoff_30s` (`50903`) | `x299` `cuda:0` 3080 Ti | 30s / `29,995` | `133.4k` (`0.120`) | `0.1384`/`0.2779`/`0` (`v0`) | `16`/`13`/`0` | `25`/`3`/`1` | `101`/`101` | `0` / `19` | `39.3 MiB` |
| `v4_final_cuda0_obson_30s` (`50903`) | `x299` `cuda:0` 3080 Ti | 30s / `29,996` | `135.0k` (`0.118`) | `0.1421`/`0.2876`/`0` (`v0`) | `16`/`14`/`0` | `25`/`3`/`1` | `101`/`101` | `0` / `19` | `39.3 MiB` |
| `v4_final_cuda1_120s` (`50103`) | `x299` `cuda:1` 3060 | 120s / `119,989` | `65.8k` (`0.243`) | `0.1472`/`0.2298`/`0.1654` (`v1`, `sh=2`) | `66`/`61`/`0` | `100`/`4`/`4` | `395`/`395` | `0` / `62` | `39.3 MiB` / `44.6°C` idle |
| `v4_final_metal_15m` (`50101`) | `m5` Metal M5 Pro | 900s / `899,999` | `11.4k` (`1.40`) | `0.1445`/`0.2732`/`0.2624` (`v6`, `sh=16`) | `540`/`508`/`0` | `810`/`4`/`26` | `3152`/`3152` | `7` (`346KB`) / `255` | `38.2 MiB` unified |
| `v4_final_metal_restore_60s` (`50101`) | `m5` Metal M5 Pro | 60s / `975,601` (+15.6s dt) | `5.5k` (`1.45`) | `0.1462`/`—`/`0.1602` (`v2`, `sh=2`) | `650`/`0`/`619`† | `1726`/`4`/`39` | `235`/`235` | `0` / `0` | `38.2 MiB` unified |
| `v4_final_metal_holdout_90s` (`50902`) | `m5` Metal M5 Pro | 90s / `89,997` | `10.5k` (`1.52`) | `0.1489`/`0.2479`/`0.1410` (`v1`, `sh=1`) | `46`/`43`/`0` | `70`/`4`/`3` | `276`/`276` | `0` / `50` | `38.2 MiB` unified |
| `v4_final_cpu_lenobox_2m` (`50102`) | `lenobox` CPU Ryzen | 120s / `119,992` | `6.2k` | `0.1472`/`0.2298`/`0.1781` (`v1`, `sh=2`) | `66`/`59`/`0` | `100`/`4`/`3` | `396`/`396` | `1` (`7.2KB`) / `72` | host RAM |

† On restore continuations, C5 conservatively rejected `600` (`cuda:0`) / `619` (`m5`) post-restore matches against the fresh `DevWorld`'s reset `public_release_seq=1`; follow-up: persist `DevWorld::next_release_seq_` inside checkpoints.

### `v4_suite --gate all` Cross-Host Matrix (`19/19 PASS` on all 5 targets, `95/95` green)
- `x299` `cpu`: **19/19 PASS**
- `x299` `cuda:0` (RTX 3080 Ti): **19/19 PASS**
- `x299` `cuda:1` (RTX 3060): **19/19 PASS** (G4 matrix)
- `m5` `metal` (Apple M5 Pro, 4-simdgroup `float4`): **19/19 PASS**
- `lenobox` `cpu` (Ryzen 5 PRO 5650GE): **19/19 PASS**

### §3B Read-Only Observability API Verification
- **49 cataloged metrics** verified live across `x299` (`go test -race ./...`), `m5` (`go test ./...`), and `lenobox` (`go test ./...`).
- Live cross-host `curl` federation (`lenobox → x299`, `m5 → x299`, `x299 → m5`), `cursor` pagination, `bucket_sec` downsampling, `POST /api/v1/control` → `405`, unreachable peer non-blocking, and `.jsonl.gz` history survival across `serve-api` restart all passed.
- Observer overhead on matched 30s `cuda:0` runs: `4,251` vs `4,241` ticks (**`0.2%` delta**).

---

## 6. Unresolved Scientific Questions & Next Comparison Candidates
- **Online `p2_cos_error` vs `p0_cos_error` on multi-step stochastic episodes**: During unstarved 15m runs (around `t=400s`), online `p2_cos_error` (~`0.33`) trailed `p0_cos_error` (~`0.14`) because `record_observed_transition_sample()` populates only single-step `slots[0]` rather than full multi-step observed history slots `1..3`. In `v4_suite` (`s2_1_pred_laws_gpu_model_swap`), `P2a`/`P2b` beats `P0` cleanly when multi-step/cue features are present. Populating full ordered history slots `0..3` for online learner samples is a high-value next-stage candidate (see `DECISION_JOURNAL.md` Decision #5).
- Does `P2b+H1b` produce statistically reliable held-out prospective advantage over `P0`/`P1` on larger, noisier multi-modal worlds beyond the 128-item `v4_world_eg2.bin` cone?
- Does a compact slab-hint batch ABI (removing inline `PreparedContextItem` 11 KiB H2D copies) materially improve discrete-GPU end-to-end throughput once `max_frontiers` scales to 8K–64K?
- Do `G_c`, `G_internal`, and `E0` develop causally measurable history-sensitive preferences compared to matched passive/random/disabled controls across longer multi-hour lifetimes?
- Can real image/audio encoders registered under separate `GeometryKey`s establish validated cross-modal bridges without semantic leakage?
