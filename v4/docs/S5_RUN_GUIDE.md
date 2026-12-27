# SynapticContinuum V4 — S5 Run Guide & Round 2 Verification Reference

> **Historical run guide (PR #91, 2026-12-20):** Preserved for traceability of the initial V4 S0–S5 bring-up. Note that the `x299` fleet and V4 runtime have evolved through Campaign 07 (PR #118); see [`../../CURRENT_STATE.md`](../../CURRENT_STATE.md) and [`../../RESEARCH_FLEET.md`](../../RESEARCH_FLEET.md) for current state.

- **Branch / PR**: `feat/continuum-v4-integrated` → `main` (PR #91, **not merged**)
- **Frozen Code SHA**: Bounded final PI closure (**P0-A, P0-B, P0-C**) on `feat/continuum-v4-integrated` (prior historical SHAs: `581210f` for 25/25 suite & 90s holdouts, `098b948` for Metal restore, `53bd0d6` for 15-minute runs; Round 1 baseline `a81a411`; merged design SHA `42bd58f2f0b36a283616f40d91cfa3c8855559b3`)
- **Checklist Closure**: See [CHECKLIST_27_TRACEABILITY.md](CHECKLIST_27_TRACEABILITY.md) (**27/27 CLOSED**)
- **Verified Fixture**: `v4_world_eg2.bin` (`n=128`, `d=768→256`, SHA256 `b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20`)

---

## 1. Component-to-Contract Matrix

| Component | Backend / Placement | Key Invariants | Verification |
|---|---|---|---|
| `common/v4_*.hpp`, `backends/backend_iface.hpp` | Portable C++17/20 (`V4_HD`) | 128-bit `LogicalId`, `PhysHint != identity`, C4 `proj32` guard, C3 `F1=512`, C5 batch leases, frozen ABI (`FrontierDesc` 192 B, `PreparedContextItem` 11,176 B, `BatchOutputItem` 2,208 B), zero `libz` | `make check-headers` (`g++` + `nvcc`) |
| `backends/cuda_backend.{hpp,cu}`, `backends/cuda_kernels.cuh` | `x299` RTX 3080 Ti (`cuda:0`) / RTX 3060 (`cuda:1`) | Dual non-blocking streams (`stream_upload_` + `stream_compute_`), double-buffered pinned staging, `<=6 GiB` lease clamp, **0 SASS atomics**, `126` regs/thread, `16 B` local frame | `v4_s0_probe --scale-probe`, `v4_suite --gate all` |
| `backends/metal_backend.{hpp,mm}`, `backends/metal_shader_src.hpp` | `m5` Apple M5 Pro (MSL 3.2) | Runtime `v4_abi_check`, 4-simdgroup `float4`, double-buffered async `addCompletedHandler:`, `<=4 GiB` unified lease, **0 MSL atomics**, exact `committed_occurrences` parity (`098b948`) | `v4_s0_probe --backend metal`, `v4_suite --gate all` |
| `backends/cpu_backend.{hpp,cpp}`, `runtime/*`, `apps/continuum_v4_run.cpp` | CPU oracle + multi-lane orchestrator | Zero developed state fresh init, 3 async worker lanes (Index/Learn/Ckpt), `std::shared_mutex` `SlabStore`, `"V4S2"` hot/warm/cold + full-pool restore (`AUD-V4-037`), `A0–A3`/`D0–D1`/`M6`, strict 14-command JSON control, external EG2 Microscope | `v4_suite --gate all` (`assay_1..6`), Wave D runs |
| `world_organs/*`, `learning/*` | Stateful async `DevWorld`, `EvidenceMatcher`, `OrganHub`, `ModelBank` | Distinct per-timestamp `GroupId`, `DEPICTED_VS_LIVE`, `CONTEXT` regime cue, C5 8-watermark cut, variance-balanced ridge (`lam_z=lam/256`), `H1b` heap-allocated fit (`AUD-V4-035`), async `OrganHub` + `OrganFeedbackHint`, `G_c`/`G_internal`/`E0`/`F_m` | `v4_suite` (`s2_1..s4_4`, `assay_2..3`) |
| `vivarium/v4_{lifecycle,microscope,api,sampler}.go` | Go stdlib-only on `x299`/`m5`/`lenobox` | Full V4 CLI (`init`/`launch`/`control`/`checkpoint`/`fork --launch`/`steer`/`lineage`/`watchdog`), `"V4CK"` magic check, reference mutation guard, strictly read-only `/api/v1/*` (**72** metrics + `/api/v1/microscope`, `405` on mutations) | `go test -race ./...`, live federated `curl` |
| `apps/v4_suite.cpp`, `v4_suite_s23.cpp`, `v4_suite_s4.cpp`, `v4_verify_assays_{123,456}.cpp`, `v4_verify_p0_closure.cpp` | `x299` CPU, `cuda:0`, `cuda:1`, `m5` Metal | 19 unit/adversarial controls + 6 closed-loop assays + 3 P0 causal closure assays (`--gate all` / `--gate p0`) | **28/28 × 4 = 112/112 PASS** (closure SHA); prior `25/25 × 5 = 125/125` (`581210f`) |

---

## 2. Reproducible Build, Verification & Vivarium Lifecycle Commands

### Build (zero `-lz` dependency on all hosts)
```bash
cd v4
make check-headers && make s0_probe && make suite && make run
```
Binaries default to `/mnt/work/v4_scratch/builds/` on `x299` and `~/v4_scratch/builds/` on `m5`/`lenobox`.

### Remote Sync (`m5` or `lenobox`, NEVER uses `rsync --delete`; remote login shell is `fish`)
```bash
python3 tools/fleet_sync_run.py --host m5 --remote-cmd "make s0_probe && make suite && make run"
python3 tools/fleet_sync_run.py --host lenobox --remote-cmd "make suite && make run"
```

### Physical Probe & Full Verification Suite (all 5 targets)
```bash
$BUILD_DIR/v4_s0_probe --backend cuda --device 0 --fixture $FIX --scale-probe --json $LOGS/s0_cuda0.json
$BUILD_DIR/v4_s0_probe --backend metal           --fixture $FIX
$BUILD_DIR/v4_suite --gate all --backend cuda  --device 0 --fixture $FIX --json $LOGS/suite_cuda0.json
$BUILD_DIR/v4_suite --gate all --backend cuda  --device 1 --fixture $FIX --json $LOGS/suite_cuda1.json
$BUILD_DIR/v4_suite --gate all --backend metal            --fixture $FIX --json $LOGS/suite_metal.json
$BUILD_DIR/v4_suite --gate all --backend cpu              --fixture $FIX --json $LOGS/suite_cpu.json
```

### Vivarium V4 Managed Lifecycle (init / launch / control / fork / steer / restore)
```bash
VIV=/mnt/work/v4_scratch/builds/vivarium
ROOT=/mnt/work/v4_scratch/runs

# 1. Initialize & launch a managed V4 run
$VIV --root $ROOT init --individual-id my_v4_run --substrate-name continuum_v4 \
  --substrate-version v4.0 --binary-path /mnt/work/v4_scratch/builds/continuum_v4_run \
  --backend cuda --dtype f32 --host x299 --seed 60901 --role experimental
# Add extra_args (--device, --fixture, --pred-law P2b, --rep-law H1b, --silence-after-sec, --silence-dur-sec, --microscope-interval-sec, --manifest, --host-id) in meta.json
$VIV --root $ROOT launch --individual-id my_v4_run --max-wall-sec 90 --ckpt-interval-sec 45 --telemetry-interval 2 --lease-hours 0.5

# 2. Live steering commands (all 14 typed commands supported; blocked on role=reference)
$VIV --root $ROOT control --individual-id my_v4_run --type install_law --payload '{"law":"C1_live","family":"CONTEXT"}'
$VIV --root $ROOT control --individual-id my_v4_run --type ramp_law --payload '{"law":"C1_live","target_prob":0.5,"duration_ms":10000}'
$VIV --root $ROOT control --individual-id my_v4_run --type pause_lane --payload '{"lane":"index"}'
$VIV --root $ROOT control --individual-id my_v4_run --type resume_lane --payload '{"lane":"index"}'
$VIV --root $ROOT control --individual-id my_v4_run --type checkpoint --payload '{}'

# 3. Restore (pass --allow-binary-mismatch only after rebuilt binary) & isolated fork
$VIV --root $ROOT launch --individual-id my_v4_run --max-wall-sec 60 --ckpt-interval-sec 45 --telemetry-interval 2 --lease-hours 0.5
$VIV --root $ROOT fork --source my_v4_run --dest my_v4_fork --launch --max-wall-sec 30 --telemetry-interval 2

# 4. Read-only §3B observability API (72 metrics + /api/v1/microscope)
$VIV --root $ROOT serve-api --bind 0.0.0.0:8420 --host-id x299 --peers m5=http://192.168.86.31:8420
curl -s http://127.0.0.1:8420/api/v1/health | jq .
curl -s "http://127.0.0.1:8420/api/v1/microscope?run_id=my_v4_run&limit=2" | jq .
```

### Progressive Async Telemetry Monitoring Cadence
Poll cached read-only `/api/v1/individuals?run_id=...` / `/api/v1/telemetry/latest` (zero native/GPU overhead) at **`10s → 30s → 1m → 2m → 4m → every 3m`**.

---

## 3. S0 Physical Probe & Scale Results (`581210f`)

- **`x299` `cuda:0` (RTX 3080 Ti)**: `all_ok: true`, `0` mismatches across all 6 parity cases (`P0_T0`, `P0_T1_tang`, `P1_T0`, `P1_T1`, `P2a_T1`, `P2bH_T1`), `max_abs_diff = 1.19e-7..2.38e-7`, `126` regs/thread, `16 B` local frame/spill, `occupancy_est = 0.333`, **0 SASS atomics**.
  - `--scale-probe`: `B=1024` `1.84 ms` (`556.1k items/s`, `7.44 GB/s`) → `B=4096` `7.41 ms` (`553.1k items/s`, `7.40 GB/s`) → `B=8192` `14.76 ms` (`554.9k items/s`, `7.43 GB/s`) → `B=16384` `29.45 ms` (`556.4k items/s`, `7.45 GB/s`) → **`B=32768` `58.20 ms` (`563.0k items/s`, `7.54 GB/s`, `972.2 MiB`)**.
- **`m5` `metal` (Apple M5 Pro, `098b948` / `581210f`)**: `all_ok: true`, `0` mismatches across all 6 parity cases (`max_abs_diff = 1.19e-7..1.79e-7`), **0 MSL atomics**, `B=4096` `5.91 ms` (**`692.8k items/s`**).

---

## 4. Round 2 Verification Matrix (`581210f`)

### `v4_suite --gate all` (19 unit controls + 6 closed-loop assays = **25/25 × 5 = 125/125 PASS**)
| Target | Suite Result | Highlighted Assay Checks |
|---|---|---|
| `x299` `cpu` | **25/25 PASS** | `assay_1` `hist_diff=0.150`, `idx_pause_delta=192`, `assay_2` `p2_v=2 regimes=2 a3=1797`, `assay_5` `20000→20209` |
| `x299` `cuda:0` (RTX 3080 Ti) | **25/25 PASS** | `assay_1` `hist_diff=0.150`, `idx_pause_delta=192`, `assay_2` `p2_v=2 regimes=2 a3=1354`, `assay_5` `20000→20245` |
| `x299` `cuda:1` (RTX 3060) | **25/25 PASS** | `assay_1` `hist_diff=0.150`, `idx_pause_delta=192`, `assay_2` `p2_v=2 regimes=2 a3=1649`, `assay_5` `20000→20237` |
| `m5` `metal` (Apple M5 Pro) | **25/25 PASS** | `assay_1` `hist_diff=0.150`, `idx_pause_delta=195`, `assay_2` `p2_v=2 regimes=2 a3=1531`, `assay_5` `20000→20187` |
| `lenobox` `cpu` (Ryzen 5 PRO 5650GE) | **25/25 PASS** | `assay_1` `hist_diff=0.150`, `idx_pause_delta=195`, `assay_2` `p2_v=2 regimes=2 a3=1793`, `assay_5` `20000→20177` |

### Bounded Final Closure Verification (`P0-A`, `P0-B`, `P0-C` on `feat/continuum-v4-integrated`)
- **`v4_suite --gate all` (19 unit + 6 assays + 3 P0 causal closure assays = 28/28 × 4 = 112/112 PASS)**:
  - `x299` `cpu`: **28/28 PASS** (`assay_p0a` `demote=10 cold=39 post_rest_recalls=119`, `assay_p0b` `wait_nonblock=4`, `assay_p0c` `ben_A=0.880 ben_B=-1.314 act_g=1 wh_b=2 sil_int_q=2 g_int=2`)
  - `x299` `cuda:0`: **28/28 PASS** (`assay_3` `3/3`, `assay_p0a` `demote=11 cold=39 post_rest_recalls=142`, `assay_p0b` `wait_nonblock=7`, `assay_p0c` `ben_A=0.882 ben_B=-1.314 act_g=1 wh_b=2 sil_int_q=2 g_int=2`)
  - `x299` `cuda:1`: **28/28 PASS** (`assay_3` `7/7`, `assay_p0a` `demote=11 cold=39 post_rest_recalls=142`, `assay_p0b` `wait_nonblock=7`, `assay_p0c` `ben_A=0.883 ben_B=-1.314 act_g=1 wh_b=2 sil_int_q=2 g_int=2`)
  - `m5` `metal`: **28/28 PASS** (`assay_3` `7/9`, `assay_p0a` `demote=12 cold=39 post_rest_recalls=144`, `assay_p0b` `wait_nonblock=5`, `assay_p0c` `ben_A=0.883 ben_B=-1.314 act_g=1 wh_b=2 sil_int_q=3 g_int=3`)
- **Short 45s Integrated Runs (`--pred-law P2b --rep-law H1b --silence-after-sec 20 --silence-dur-sec 5`)**:
  - `x299` `cuda:0` (`seed=92001`): `finite_ok=true`, `nonfinite_rejects=0`, `stale_hint_misses=0`, `leaked_rejected=0`, `silence_obs_ingested=0`, `P2=0.1693 < P0=0.1972 < P1=0.2394`, `committed=19,542==useful`, `organ=7/7` (`0` timeouts/refusals/pub_fail), `feedback=7`, `gc_evals=18 done/96 cens`, `native_actions=1/132 wh`, `scripted=0`, `action_evals=5/37 cens`, `fm_pred_err=0.0020`.
  - `m5` `metal` (`seed=92002`): `finite_ok=true`, `nonfinite_rejects=0`, `stale_hint_misses=0`, `leaked_rejected=0`, `silence_obs_ingested=0`, `P2=0.1450 < P0=0.1921 < P1=0.3095`, `committed=32,022==useful`, `organ=9/9` (`0` timeouts/refusals/pub_fail), `feedback=11`, `gc_evals=28 done/36 cens`, `native_actions=1/126 wh`, `scripted=0`, `action_evals=17/44 cens`, `fm_pred_err=0.0081`.
- **`v4_s0_probe` (closure SHA)**: `all_ok: true`, `0` mismatches across all 6 parity cases; CUDA `B=4096` `552.9k items/s` (`126` regs/thread, `16 B` local frame, `0` SASS atomics); Metal `B=4096` **`767.0k items/s`** (`0` MSL atomics).

### Historical Wave D Verification Matrix (`53bd0d6` / `098b948` / `581210f`)
Every run below finished with `finite_ok=true`, **`leaked_rejected=0`**, **`nonfinite_rejects=0`**, **`silence_obs_ingested=0`**, **`organ_timeouts=0`**, and **prospective `P2 < P0 < P1`** on matched 3-way cohorts:

| Run ID (Code SHA) | Host / Backend | Dur / `lt_ms` (`sim_ms`) | `obs` / `img` / `alt` | `clean`/`cens`/`contra` | `P2` / `P0` / `P1` (`v`, `reg`) | `rdv`/`a3`/`d1` | `demote` / `org q/r` / `act` | `fm_err` / `ckpt` / `comm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v4_r2_d1_cuda0_60s` + 30s restore (`53bd0d6`) | `x299` `cuda:0` | 30s rest / `146,084` (`52,041`) | `48` / `1,047` / `0` | `67`/`6`/`12` | `0.1398`/`0.1568`/`0.2431` (`v3`, `2`) | `20`/`4,032`/`72` | `0` / `25/25` / `5` | `0.0138` / `1` / `1,047` |
| `v4_r2_d1_metal_60s` (`53bd0d6`†) | `m5` `metal` | 60s / `59,999` (`59,922`) | `169` / `15,824` / `1` | `123`/`0`/`12` | `0.1468`/`0.1814`/`0.2852` (`v4`, `2`) | `213`/`2,256`/`71` | `0` / `2/2` / `60` | `0.0073` / `2` / `0`† |
| `v4_r2_d2_cuda1_120s` (`53bd0d6`) | `x299` `cuda:1` | 120s / `119,999` (`119,944`) | `236` / `40,733` / `7` | `278`/`42`/`30` | `0.1407`/`0.1676`/`0.2817` (`v3`, `2`) | `256`/`5,385`/`121` | `0` / `85/85` / `22` | `0.0080` / `1` / `40,740` |
| `v4_r2_d2_cpu_lenobox_120s_v2` (`53bd0d6`) | `lenobox` `cpu` | 120s / `119,998` (`119,946`) | `238` / `218,100` / `101` | `335`/`6`/`24` | `0.1450`/`0.1737`/`0.2790` (`v4`, `2`) | `217`/`4,776`/`127` | `39/39` / `11/10` / — | `0.0040` / `1` / `0`† |
| `v4_r2_d2_fork_30s` (`53bd0d6`) | `x299` `cuda:0` | 30s / `334,419` (`52,025`) | `49` / `1,193` / `4` | `69`/`6`/`12` | `0.1449`/`0.1552`/`0.2635` (`v3`, `2`) | `21`/`4,094`/`72` | `0` / — / — | — / `1` / — |
| `d2_obsoff_30s` / `d2_obson_30s` (`53bd0d6`) | `x299` `cuda:0` | 30s / `29,999` | `12,054` / `12,524` batches | `56` / `53` clean | `18,249.2` vs `18,257.8 items/s` (**`0.05%` delta**) | — | — | `0` leak / `0` nonfin |
| `v4_r2_final_cuda0_15m` (`53bd0d6`) | `x299` `cuda:0` | 900s / `899,999` (`899,995`) | `1,947` / `375,908` / `714` | `2,949`/`210`/`282` | **`0.1282`/`0.1723`/`0.2898`** (`v15`, `2`) | `256`/`16,384`/`366` | `78/78` / `28/28` / `170` | `0.0059` / `2`‡ / `377,209` |
| `v4_r2_final_metal_15m` (`53bd0d6`†) | `m5` `metal` | 900s / `899,999` (`899,968`) | `2,012` / `62,159` / `9` | `3,064`/`186`/`306` | **`0.1080`/`0.1744`/`0.3199`** (`v21`, `2`) | `256`/`16,384`/`402` | `1/1` / `203/203` / `225` | `0.0075` / `2`‡ / `0`† |
| `v4_r2_final_cuda0_15m` restore (`581210f`) | `x299` `cuda:0` | 60s / `8,648,830` (`245,904`) | `135` / `1,529` / `0` | `193`/`36`/`6` | **`0.1665`/`0.1817`/`0.3086`** (`v6`, `2`) | `29`/`7,288`/`219` | `1/1` / `0/0` / `12` | `0.0062` / `1` / `1,529` |
| `v4_r2_final_metal_15m` restore (`098b948`) | `m5` `metal` | 60s / `8,411,874` (`660,191`) | `137` / `2,763` / `0` | `221`/`12`/`12` | **`0.0931`/`0.1783`/`0.3109`** (`v18`, `2`) | `18`/`16,097`/`342` | `0` / `105/105` / `12` | `0.0073` / `1` / `2,763` |
| `v4_r2_final_cuda0_holdout_90s` (`581210f`) | `x299` `cuda:0` | 90s / `89,999` (`89,972`) | `193` / `41,225` / `18` | `243`/`6`/`48` | **`0.1359`/`0.1725`/`0.2693`** (`v5`, `2`) | `201`/`4,153`/`100` | `0` / `1/1` / `18` | `0.0080` / `1` / `41,243` |
| `v4_r2_final_metal_holdout_90s` (`581210f`) | `m5` `metal` | 90s / `89,998` (`89,973`) | `231` / `79,137` / `5` | `240`/`6`/`24` | **`0.1295`/`0.1689`/`0.2890`** (`v4`, `2`) | `256`/`5,250`/`106` | `5/5` / `2/2` / `61` | `0.0068` / `1` / `79,142` |

† Pre-`098b948` Metal `committed_occurrences` check bug (fixed in `098b948` and verified in Metal restore `2,763` and Metal 90s holdout `79,142`). On CPU (`cpu_backend.cpp:530,550`), `committed_occurrences` only counts direct backend slab writes (`can_write_out`), whereas `ContinuumEngine` commits rows on the host (`imagined_emitted=218,100`, `alt_emitted=101` on `lenobox` 120s). Also note `v4_r2_d1_cuda0_60s` live `control` commands (`install_law`, `ramp_law`, `set_modulation`, `pause_lane`/`resume_lane`, `checkpoint`) all returned `"effective"` (`audit_seq=12` in D1, `13` in `v4_r2_final_cuda0_15m`). `m5` D1 60s observed `e0_attempts=1, e0_deliveries=1, e0_withheld=289`.
‡ `CheckpointStore` enforces its `5 GB/day` / `64 MiB` burst SSD write-wear cap (`checkpoint_store.hpp:68-69`). With `59–65 MB` schema-v2 checkpoints, 15m runs saved 2 burst checkpoints (`15:09:58` / `sim_ms~186s` on `x299`; `15:16:35` / `sim_ms~600s` on `m5`), and subsequent post-15m restores reflected exact real wall downtime (`+2h20m` CUDA, `+2h10m` Metal) from those saved checkpoints.

---

## 5. Resource, Security & Failure Policy
- **GPU Leases**: `x299` dynamic `cudaMemGetInfo` clamp (`>=512 MiB` headroom, `<=6 GiB` cap); `m5` `<=4 GiB` unified (`unified_memory: true, dedicated_vram_bytes: null`); `lenobox` `<=8 GiB` RAM / `<=8` threads.
- **Run Caps**: Hard cap `30 min`/scratch run, `<=30 GB` fleet scratch, `<=5 GB/day` native checkpoint write cap.
- **Security**: `serve-api` exposes strictly read-only `GET`/`HEAD` `/api/v1/*` (`405` on `POST`/`PUT`/`PATCH`/`DELETE`). `fleet_sync_run.py` never uses `rsync --delete`.

---

## 6. Unresolved Scientific Questions & Next Candidates
Previously open Round 1 items (`DevWorld::next_release_seq_` persistence across restore, and multi-step `slots[0..3]` online learner history) are **CLOSED** in Round 2 (verified by `leaked_rejected=0` on restores and consistent prospective `P2 < P0 < P1` across all 5 targets). Remaining scientific questions for authorized future campaigns:
1. **Scale beyond 128-item EG2**: Does `P2b+H1b` retain prospective held-out advantage on larger, noisier, multi-modal worlds with real image/audio encoders registered under distinct `GeometryKey`s?
2. **Long-horizon developmental dynamics**: Do `G_c`, `G_internal` (currently `0` triggers on EG2), and `E0` (sparse `0–1` attempts, thousands withheld) develop causally distinguishable history-dependent initiative over multi-hour lifetimes against matched passive/random/disabled controls?
3. **Cold-tier recall under tighter RAM budgets**: `cold_recalls=0` across 15m runs because warm summaries fit in RAM; verify recall fidelity and latency under constrained warm budgets.
4. **Compact CUDA slab-hint batch ABI**: Removing inline `PreparedContextItem` (`11,176 B`) H2D copies may improve end-to-end discrete-GPU throughput when `max_frontiers` scales to 8K–64K (currently PCIe transfer-dominated at `7.54 GB/s` at `B=32768`).
