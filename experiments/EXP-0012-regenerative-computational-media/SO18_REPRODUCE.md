# EXP-0012 SO-18 — Complete Reproduction & Local Storage Manifest

- **Campaign:** EXP-0012 SO-18 — *Continuum Vivarium: Persistent Developmental Lifetimes & Scientifically Safe Integration*
- **Charter:** [olostan/SynapticContinuum#82](https://github.com/olostan/SynapticContinuum/issues/82)
- **Branch:** `experiment/exp-0012-so18-continuum-vivarium`
- **Verification, Audit & Non-Overclaim Statement:** Separate-OS-process checkpoint/resume parity (`0.0` byte diff) and sealed multi-host runs (`M5 Pro`, `x299`, `Lenobox`) were executed and checksum-verified within this campaign. Independent internal Hydrogen verification audits (`D005` pre-freeze adversarial audit and closeout integrity/safety audit, plus post-seal `5/5` `go test`) **PASS**. **Independent third-party clean-checkout reproduction has NOT been performed; no claim of independent clean-checkout reproduction is made without an actual rerun.**

---

## 1. Exact Git Commit Lineage & Branch Size Audit

| Milestone / Role | Commit SHA (Full) | Short | Notes |
| :--- | :--- | :--- | :--- |
| **Base Verified `main`** | `f1e38e6610a5c5222b5bfb9937d1baab28d6f393` | `f1e38e66` | Merge of SO-17 (`#81`) |
| **Prospective Freeze #1 (Vivarium + Cohorts A/B)** | `4df2fffa963918376b11bb50065560d798e5addb` | `4df2fff` | Contract v1.0, Go supervisor/watchdog, `so18_vivarium_{common,sc12,rcomm}`, `so18_overnight_cohorts_spec.json` |
| **Prospective Freeze #2 (Track 4 + T5 Script)** | `cd4fa54ab4861600574656ad161d665c850fcaff` | `cd4fa54` | `so18_t4_continuous_history.cpp`, `so18_t5_temporal_organ_attention.py`, `so18_t4_confirmation_spec.json`, discovery JSONs |
| **Prospective Freeze #3 (Cohort C + T5 Spec)** | `82b83c0066ebd84fcbb6beed8eabc57a51a91e4c` | `82b83c0` | Sealed Track 4 `1282xx`, `so18_vivarium_packet.cpp`, `so18_cohort_c_spec.json`, `so18_t5_organ_confirmation_spec.json` |
| **Live Forking & Sealed T5 Organ Swap** | `e7af1f76e11f99c618cd0e250aa9fe152bba0e48` | `e7af1f7` | `so18_live_fork_steering.json`, `so18_t5_organ_sealed_1285xx.json` |
| **Surgical `History × Adaptive Tempo` Fix** | `f9f312ef291a195548f0d9674bd135c05a876a8c` | `f9f312e` | `adaptive_omega_decoupled_sens` + `so18_t4_tempo_fix_discovery_22822x.json` |
| **Prospective Freeze #4 (`History × Tempo` Sealed)** | `4c06da287da7ad464f728af80d77d2089a83c106` | `4c06da28` | `so18_t4_tempo_confirmation_spec.json` |
| **Mid-Run PI Diagnostics & Sealed Tempo Results** | `15dd623f671d6a597ffaf276c55bebb2b2c436cb` | `15dd623` | `so18_mid_cohort_ab_plasticity.json`, `so18_mid_cohort_c_divergence.json`, `so18_t4_tempo_sealed_12823x.json` |
| **Overnight Completion & Registry Manifest** | `d96b25b1253066481c1723f41b53f66c5bbb1a97` | `d96b25b` | `so18_overnight_trajectories_summary.json`, `so18_lifetime_registry_manifest.json` |
| **Merged `origin/main` (2026-12-14 Vision/Method)** | `59d0304e50326c10ac234e95a25975ab31c08cf3` | `59d0304` | Preserved root `VISION.md`, `VIVARIUM.md`, `RESEARCH_METHOD.md`, `ROADMAP.md`, `notes/` |
| **Branch Reconciliation Merge Commit** | `d89d2faa654e97cea11555392b59f46a8db55b34` | `d89d2fa` | Current branch head prior to closeout docs |

**Full-History Git Blob Audit Command (excluding merged `origin/main` docs):**
```bash
git rev-list --objects origin/main..HEAD | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' | awk '$1=="blob" {c++; s+=$2} END {printf "blobs=%d bytes=%d (%.2f KiB)\n", c, s, s/1024}'
```
- Sealed campaign snapshot (`f1e38e66..d96b25b`): `38` newly introduced blobs totaling **`1,344,069` bytes (`1,312.57 KiB`)** across `30` changed files (`24,107` insertions; zero `.bin`, `.jsonl`, or model weight blobs committed).
- Post-reconciliation `origin/main..HEAD` snapshot (prior to final closeout doc edits): `43` newly introduced blobs totaling **`1,522,452` bytes (`1,486.77 KiB`)** (excluding `origin/main` docs; zero `.bin`, `.jsonl`, or model weight blobs committed).

---

## 2. Host, Toolchain & Model Snapshot Environments

| Host | Hardware & OS | Captured Toolchains & Runtimes | HuggingFace Snapshot Revisions | Explicitly Uncaptured |
| :--- | :--- | :--- | :--- | :--- |
| **`M5 Pro`** (`macbook64.lan`) | Apple M5 Pro (`18` CPU cores, `64 GiB` RAM, `darwin/arm64`) | `Apple clang version 21.0.0 (clang-2100.4.1.1)`, `go version go1.27.4 darwin/arm64` (`vivarium/go.mod`: `go 1.22`), `Python 3.11.6`, `torch 2.11.0`, `transformers 5.22.1`, `numpy 2.4.4` | N/A (CPU / RAM-only native runs) | — |
| **`x299`** | Intel i9-10920X (`12c/24t`, `61 GiB` RAM, `linux/amd64`), `NVIDIA GeForce RTX 3080 Ti` (`12 GiB`, `cuda:0`), `NVIDIA GeForce RTX 3060` (`12 GiB`, `cuda:1`) | `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0` (`-O3 -std=c++20 -pthread`), static `vivarium-linux-amd64` (`go1.27.4` cross-compile), `/mnt/work/sc13_venv/.venv/bin/python`, `dtype=torch.bfloat16`, `local_files_only=True`, `OMP_NUM_THREADS=2` | Both model (`AutoModelForCausalLM.from_pretrained(..., local_files_only=True)`) and tokenizer (`AutoTokenizer.from_pretrained(..., local_files_only=True)`) pinned to immutable local HF snapshots: `Qwen/Qwen3-4B` rev `1cfa9a7208912126459214e8b04321603b3df60c` (`cuda:0`, `36L`, `32 Q`, `8 KV`, `d_head=128`, `H=2560`); `HuggingFaceTB/SmolLM2-1.7B-Instruct` rev `31b70e2e869a7173562077fd711b654946d38674` (`cuda:1`, `24L`, `32 Q`, `32 KV`, `d_head=64`, `H=2048`) | Exact minor Python / PyTorch / CUDA / `transformers` package versions inside `/mnt/work/sc13_venv` during SO-18 execution (`torch.bfloat16` & model revisions captured in `so18_t5_organ_sealed_1285xx.json`) |
| **`Lenobox`** | AMD Ryzen 5 PRO 5650GE (`6c/12t`, `~30 GiB` RAM, `linux/amd64`) | `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`, static `vivarium-linux-amd64` | N/A (pure C++20 native workloads) | Exact `glibc` / `libstdc++` minor build |
| **`Gamian`** | WSL2 `RTX 4050` | Offline (`Host is down` at `2026-12-14 08:39 PST`) | — | No SO-18 workloads executed |

---

## 3. Exact Build, Verification & Confirmation Commands

All paths relative to `experiments/EXP-0012-regenerative-computational-media/` unless noted.

### 3.1 Go Supervisor & Watchdog Builds + Tests (`vivarium/`)
```bash
cd experiments/EXP-0012-regenerative-computational-media/vivarium
go test -v ./...   # 5/5 PASS (incl. post-seal TestLaunchRefusesDestructiveModeOnRegisteredIndividual)
go build -o ../build/vivarium .
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o ../build/vivarium-linux-amd64 .
```

### 3.2 Native C++20 Binaries (`clang++ 21.0.0` on M5 Pro; `g++ 15.2.0` on x299 / Lenobox)
```bash
# Example on M5 Pro (substitute g++ on Linux x86_64):
CXX="clang++" # or "g++"
$CXX -O3 -std=c++20 -pthread src/so18_vivarium_sc12.cpp -o build/so18_vivarium_sc12
$CXX -O3 -std=c++20 -pthread src/so18_vivarium_rcomm.cpp -o build/so18_vivarium_rcomm
$CXX -O3 -std=c++20 -pthread src/so18_vivarium_packet.cpp -o build/so18_vivarium_packet
$CXX -O3 -std=c++20 -pthread src/so18_t4_continuous_history.cpp -o build/so18_t4
```

### 3.3 Parity, Recovery, and Qualification Harnesses (Scratch-Only Safety Warning!)
> [!CAUTION]
> **Direct-CLI Destruction Hazard (`src/so18_vivarium_common.hpp` `L1204`, `L1334`):** Frozen `src/so18_vivarium_common.hpp` (`45254f1e...`, immutable as-sealed) calls `std::filesystem::remove_all(base_dir)` inside `run_verify_parity_common` and `run_test_recovery_common`. Do **NOT** pass `--individual-dir <existing_individual_dir>` to `--mode verify-parity` or `--mode test-recovery`. Post-seal Go supervisor `vivarium/commands.go` (`L283–312`, verified by `TestLaunchRefusesDestructiveModeOnRegisteredIndividual`) fails closed on non-`run`/`qualify` modes for registered individuals; direct C++20 binary invocations in those modes must omit `--individual-dir` or target only an empty scratch directory (scheduled for scratch-isolation refactor before any future campaign).

```bash
# Separate-OS-process 2-hop, 3-hop, --no-telemetry (final state equality + zero telemetry/event files),
# and --no-ckpt --ckpt-interval-sec 0 (final-write equality) parity (0.0 diff):
./build/so18_vivarium_sc12 --sc12-variant single_scale --seed 228111 --mode verify-parity
./build/so18_vivarium_rcomm --seed 228101 --mode verify-parity
./build/so18_vivarium_packet --seed 228301 --mode verify-parity

# 13/13 recovery & command-queue assertions (empty temp dir only):
./build/so18_vivarium_sc12 --sc12-variant single_scale --seed 228111 --mode test-recovery
./build/so18_vivarium_rcomm --seed 228101 --mode test-recovery
./build/so18_vivarium_packet --seed 228301 --mode test-recovery

# Long-horizon qualification checks:
./build/so18_vivarium_sc12 --sc12-variant single_scale --seed 228111 --mode qualify --max-ticks 200000
./build/so18_vivarium_rcomm --seed 228101 --mode qualify --max-ticks 500000
./build/so18_vivarium_packet --seed 228301 --mode qualify --max-ticks 100000
```

### 3.4 Sealed Confirmation CLIs & §5 Trajectory Export Provenance
> [!NOTE]
> **§5 Exporter Provenance & Confound Scope (`src/so18_t4_continuous_history.cpp` `export_trajectories_jsonl`, `L2565–2747`):** In the exported files below, host `tick_hooks` align samples by true event stage (`post-step_tick`); Stage 2 (`L2649–2666`) selects the youngest valid hub slot (`min age_phys`) rather than proving trajectory identity; **Stage 3 (`L2667–2677`) directly assigns `b.slots[3].age_dt = static_cast<double>(ev.dt)`** (environment truth enters slot 3's 73-D vector, NOT `current_snapshot` where `age_dt = 0.0`); and Stage 4 (`L2678–2691`) captures `h_now/p_now` post-`step_tick`. Therefore the timing / `EQUAL_SLOT_CURRENT_SNAPSHOT` comparison is **confounded by explicit world `ev.dt`**, `TRANSPARENT_LINEAR_READOUT` receives the exact same explicit duration (`age_dt/10`), and separate trained model-specific adapters in `so18_t5_temporal_organ_attention.py` operate strictly offline on these exported files (**supervised offline event-aligned history decoding with explicit true elapsed duration**, not leak-free timing inference or live organ swaps). A clean causal native-only exporter is deferred to future work.

```bash
# Track 4 Sealed Confirmation (Lenobox, n=16, commit cd4fa54):
./so18_t4 --seed-base 128201 --verify-parity
./so18_t4 --seed-base 128201 --n-seeds 16 --tempo-mode all --threads 8 --out results/so18_t4_sealed_1282xx.json

# History x Adaptive Tempo Sealed Confirmation (x299 /dev/shm, n=16, commit 4c06da28):
./so18_t4 --seed-base 128231 --verify-parity
./so18_t4 --seed-base 128231 --n-seeds 16 --tempo-mode all --threads 8 --out /dev/shm/so18_t4_tempo/so18_t4_tempo_12823x.json
# (+ M5 Pro RAM-only T=500k stability fork on seeds 128251..128254, 4 threads)

# Export event-aligned trajectories with explicit slot-3 ev.dt for §5 offline decoding:
for S in 128501 128502 128503 128504; do
  ./so18_t4 --seed $S --export-trajectories /mnt/work/so18/trajectories/so18_t4_traj_${S}.jsonl
done

# §5 Supervised Offline History Decoding (x299 Dual-GPU, cuda:0 Qwen3-4B + cuda:1 SmolLM2-1.7B-Instruct):
OMP_NUM_THREADS=2 HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python \
  src/so18_t5_temporal_organ_attention.py \
  --trajectories /mnt/work/so18/trajectories/so18_t4_traj_${S}.jsonl \
  --both-x299 --seed $S --epochs 10 --batch-size 8 --lr 0.003 --cpu-threads 2 \
  --out /tmp/so18_t5_organ_${S}.json
```

---

## 4. SHA-256 Checksums of Frozen Sources, Specs & Result Artifacts

All checksums verified via `shasum -a 256` on branch head `d89d2faa`.

### 4.1 Native C++20, Python & Go Sources (`src/`, `vivarium/`)

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `src/so18_vivarium_common.hpp` | Common Vivarium C++20 v1.0 contract + SHA-256 + parity/recovery | `45254f1e3bbbdf5d2b82c2fe53f09874b27bbb5b59703bba1f750524c3bd574d` |
| `src/so18_vivarium_sc12.cpp` | Cohort A `SC12_V2_SINGLE_SCALE` runtime wrapper | `6b4ac4f3f028bf1b79d66373722616463ee13e32186ea6537ad974b2771c9a4d` |
| `src/so18_vivarium_rcomm.cpp` | Cohort B `NATIVE_R_COMM_V2` runtime wrapper | `4df9749afecf8a8114ee39b390b7637fe999bff4756419e5adc55f5a862eb4a0` |
| `src/so18_vivarium_packet.cpp` | Cohort C `CONTINUOUS_PACKET_CONTINUUM` runtime wrapper | `7af18e0d56dbe9fd465fa98a34c994e138c2e1a254c8cb1a4278343e83e79654` |
| `src/so18_t4_continuous_history.cpp` | Track 4 & `History × Tempo` substrate (`4c06da28` / `f9f312e`) | `e54aebf6b63d6c65a5f4fc33aeb6d3ed3619adc6ccd1eb361f4b203bb90443dd` |
| `src/so18_t5_temporal_organ_attention.py` | §5 Temporal Organ Attention (`DynamicCache` + RoPE + Ridge) | `419a78a0adf054a2fbad2de937245f14b898527c19040702daa3bbf41b374b8c` |
| `src/sc12_reciprocal_continuum.hpp` | Preserved unmodified SO-12 reference substrate | `bc513c42a7fe724a6e98199843f0371fe3884b074f7b2a3cdc479bdf743b5f3a` |
| `src/so17_t1a_longitudinal.cpp` | Preserved unmodified SO-17 reference substrate | `8d7c8c68ce5f896813fe2efe7ad214500dcb7fbdd97e18e9f1ac7b0cb7054712` |
| `src/common.hpp` | Shared header included by `so17_t1a_longitudinal.cpp` (unmodified) | `55b230a37c0c194a6412f843e4b4fd38bbbe782a08e9c48c8601145f76e068eb` |
| `vivarium/VIVARIUM_CONTRACT.md` | Protocol specification v1.0 | `3dba862ca5c8583a98b5a559f1bb52bb7f122d64e607199e0c0e579a40be1834` |
| `vivarium/go.mod` | Go module (`go 1.22`) | `c837d35f46ca5d22d1e920305fcbe836fb9c057bee89485233588914fbca61bc` |
| `vivarium/main.go` | CLI dispatcher | `7e1bfdfeef8b408df28a6ba5b5f82c882995cd4c5a11b1017e0bde14312f8eb2` |
| `vivarium/contract.go` | File schemas, atomic IO, registry & verification | `549dd6db1e69beb34cabc262763582e7c9f65e1c529cf50359d5f27a1e1e7eca` |
| `vivarium/commands.go` | Supervisor subcommands (`init/launch/fork/steer/stop/...`) | `e369d4c2bd503bcbea230a92671205976fddeb3055b76bf72affb1f586f9b69f` |
| `vivarium/watchdog.go` | Deterministic safety watchdog (`darwin` + `linux`) | `4844b37621eee6c171bff8fffa9f43544d4b2c560ee22277e15cb6dc94314d6d` |
| `vivarium/vivarium_test.go` | Go lifecycle, queue-cap, corrupt-ckpt & watchdog unit tests | `cfd22e5f484feb369e0b62dba3c781e2c7f91f4f415d74a590d0ca4ee2b49ea3` |

*(Note: `so18_t4_continuous_history.cpp` at commit `cd4fa54` for `128201..128216` had SHA-256 `d74fd94150b69eb52fbc9d88136ff90ddcb0b7824bc6831223dd8e11080bc5c0`, recorded in `configs/so18_t4_confirmation_spec.json`, before commit `f9f312e` added `adaptive_omega_decoupled_sens` yielding `e54aebf6...`. Post-seal safety guard & manifest updates added on top of `d89d2faa` without altering any frozen C++/Python substrate or sealed result JSON: `vivarium/VIVARIUM_CONTRACT.md` `525d8ac522c3b3056867cff84bfe9421dd728d97b6a2fb01785725a2943a0545`, `vivarium/commands.go` `27d731b0e227a85533195c4a18201e9787c033f87c8f22638fbd84b63d5075af`, `vivarium/vivarium_test.go` `87642a4c3ac58b33917f6e53e9e45e558ca8a40dcfdc21425d4230cb6417dac6`, and `configs/so18_lifetime_registry_manifest.json` `cf2ec75c5fccb0eec16aa041b9aa3fa8fcde9f31cb5c14c0f71aae642b2d3767`.)*

### 4.2 Prospective Configs & Committed Result JSONs (`configs/`, `results/`)

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `configs/so18_overnight_cohorts_spec.json` | Cohorts A & B prospective launch spec | `4c833901b7972e890987fdd6acfb3afc7abf95e37f640962d8ac78fe296b1a9f` |
| `configs/so18_cohort_c_spec.json` | Cohort C prospective launch spec | `3b13d519e8657e2a65a07113985d3a36b71e29b3bc72b226b2db65fc4017a7d3` |
| `configs/so18_t4_confirmation_spec.json` | Track 4 `1282xx` prospective confirmation spec | `82a2ad7c2cc1e7441e6b3689d01a9157c3db6f43c901d7af2bc542f04dd42543` |
| `configs/so18_t4_tempo_confirmation_spec.json` | `History × Tempo` `12823x` prospective spec | `5b1835f2cfc0efa9e6af6b2f69e8529cf58f315ac33a52383b22efed95a35582` |
| `configs/so18_t5_organ_confirmation_spec.json` | §5 Organ Attention `1285xx` prospective spec | `4e0468d3c1e9b0a0bcaaed4316a63711def03ee411a68dd6c539e74af785f7b4` |
| `configs/so18_lifetime_registry_manifest.json` | Exported 20-individual local checkpoint manifest | `e82b92089b3fa65fa1e1aa5b85f03152ea2993956710bc1d5023cd03281712eb` |
| `results/so18_t4_discovery_2282xx.json` | Track 4 initial `n=8` discovery | `7b3fffd84b6f34d4f74888806f9d11093f77bb51041b87985655512409153b83` |
| `results/so18_t4_v2_discovery_22821x.json` | Track 4 post-audit `n=8` discovery | `a49294f8859dc37201ac41f62cc9a8ae5d7ce1225374c5172fd46f32c16d9c32` |
| `results/so18_t4_sealed_1282xx.json` | **Track 4 `n=16` sealed confirmation** | `71bdcb82bc3f464ff5eeda327ac1ba7975e9349b1b67975517cebed0f6d80b7c` |
| `results/so18_t4_tempo_fix_discovery_22822x.json` | `History × Tempo` surgical discovery (`n=8`) | `5a9b98b080de39c68fdfc0b9cb7e1368167f949d299a78722be655f15c24d909` |
| `results/so18_t4_tempo_sealed_12823x.json` | **`History × Tempo` `n=16` + `500k` sealed confirmation** | `e94d5820656f0c364610dba0e4aef2977bc5989d94cbed678be192423e5ec8a9` |
| `results/so18_t5_organ_sealed_1285xx.json` | **§5 Dual-GPU Organ Swap (`n=4`) sealed confirmation** | `5afe87f001e86e247251db90bd16a5b10f16ed0c54d1ffaf908c3ab556016749` |
| `results/so18_live_fork_steering.json` | Live fork, OS-parity, counterfactual steer & cross-host restore | `985ea72f687c993a4d9d26d05cec737adff3fdf2cab234887ede07e9313c3779` |
| `results/so18_mid_cohort_ab_plasticity.json` | Mid-run Cohort A & B causal plasticity/habituation diagnostics | `247f7460f008244edf8cc9c854124516ef3fc6161d3d797c025b0ec8626a778d` |
| `results/so18_mid_cohort_c_divergence.json` | Mid-run Cohort C forensic norm & counterfactual diagnostics | `65b63273287e0e88e8a7c132e45df39ded7cc72fabc13ca0b62a323048a342d7` |
| `results/so18_overnight_trajectories_summary.json` | Final 12-lineage 8–9h telemetry/checkpoint summary | `a4932e9d5d584bc393beee10dbe39c915dcff78b000b9cdffdf2bd479dece1f4` |

---

## 5. Local Durable Storage Index (Not Committed to Git)

- **Checkpoint Schema & Accounting (`SC18V1`, `436` Verified Checkpoints):** `Cohort A 146 [37+37+36+36] + Cohort B 146 [37+37+36+36] + Cohort C 128 [32×4] + 8 forks 16 [2×8] = 436` verified `SC18V1` checkpoints on disk (`configs/so18_lifetime_registry_manifest.json`).
- **Retention & Backup Status (`local_backup_status`):** **`local host disk only; no automated off-host backup`** (`x299` `/mnt/work/so18/vivarium_data`, `M5 Pro` `/Users/olostan/.local/share/synaptic-continuum/vivarium`, `Lenobox` `/home/olostan/so18/vivarium_data`).
- **Future Bounded RAM-First Policy (`D011` Refinement):** Future vivarium runs should keep telemetry/event logs in **bounded** RAM buffers (e.g., fixed-size ring buffers) while **retaining periodic durable atomic checkpoints**, as signal handlers cannot guarantee recovery across power loss or `SIGKILL`.

### 5.1 12 Final Ancestral Checkpoints & Raw Telemetry/Event Logs

From `configs/so18_lifetime_registry_manifest.json` and `results/so18_overnight_trajectories_summary.json` (all `20/20` checkpoints verified on disk at `2026-12-14T21:18:09Z`):

| Cohort / Host | Individual ID | Final Checkpoint Path | Ckpt Bytes | Final Checkpoint SHA-256 | Raw `telemetry.jsonl` / `events.jsonl` Paths, Sizes & SHA-256 |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **A** (`x299`) | `sc12_ref_128001` | `/mnt/work/so18/vivarium_data/sc12_ref_128001/checkpoints/ckpt_000037_t79262437.bin` | `809,016` | `93470dbd92790ce1199fd604a1a71124257f5f7257ae6fdb706a138de1b8fd3e` | `telemetry.jsonl`: `1,430,187 B`, `67963e664b4a2badef78749262d55e9a17a888a1615acfe11e0db542cf670328` |
| **A** (`x299`) | `sc12_ref_128002` | `/mnt/work/so18/vivarium_data/sc12_ref_128002/checkpoints/ckpt_000037_t79551805.bin` | `809,016` | `56b6cee3b951e29668b48a498d5872293e44619cd46e739081f556570024b19a` | `telemetry.jsonl`: `1,429,404 B`, `d8b374d94e31a6da6b57c2e061652f953092cee869c1d7341268af23cced4b59` |
| **A** (`x299`) | `sc12_ref_128003` | `/mnt/work/so18/vivarium_data/sc12_ref_128003/checkpoints/ckpt_000036_t79474332.bin` | `808,993` | `194d1f6663ba21310a480736483ab445a393a9545bcffadc5447a95d562f39a8` | `telemetry.jsonl`: `1,433,608 B`, `d195d5df851f22a1d7fd2c07646912156f6eaab508539560d980afe5a88189d4` |
| **A** (`x299`) | `sc12_ref_128004` | `/mnt/work/so18/vivarium_data/sc12_ref_128004/checkpoints/ckpt_000036_t79297029.bin` | `808,993` | `dfe792cae07bfe39d1fb02bd2b92252ecf575d29777d98790c456fae2e0b6ad7` | `telemetry.jsonl`: `1,430,105 B`, `3be043b8c0e4674c2a9fcbb28e2abc674d75399443508c59cb1aaf97c2109559` |
| **B** (`M5 Pro`) | `rcomm_ref_128011` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_ref_128011/checkpoints/ckpt_000037_t163286315.bin` | `1,119,108` | `b2a420d64474c53ec6d6f9b72e1fc49496651fa2863a0a080495bd2467625100` | `telemetry.jsonl`: `4,535,432 B`, `b51f4a682fdcb05c92e08c0d21ede9529c38f0874d6bceeeaba438d11ab7b4ea`<br>`events.jsonl`: `2,234,747,730 B`, `b99d2bef31236902bed920b3e599baea3cac5f1d4752d9dce60f0c081562bd72` |
| **B** (`M5 Pro`) | `rcomm_ref_128012` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_ref_128012/checkpoints/ckpt_000037_t164011394.bin` | `1,119,122` | `6b0ca1882e5fa5f5918615c878964517b47985a515db4d02bd0f237548a1d543` | `telemetry.jsonl`: `4,556,968 B`, `bceac74e43b56cd6e15a7ddf8c383f60b6a51c225480bb83c15914e2e6ef0e17`<br>`events.jsonl`: `2,714,027,740 B`, `25770392f0894805b939694de4754e917d04fb1e6ab0c44bf4c50d597134011c` |
| **B** (`M5 Pro`) | `rcomm_ref_128013` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_ref_128013/checkpoints/ckpt_000036_t164809279.bin` | `1,119,094` | `56b6403fed5c5b9f5327267b5c5285e9c9e19f5737028ec57842122ca877ff9d` | `telemetry.jsonl`: `4,581,189 B`, `c8fd333d3dcdf9062008ca138cc0ff1427f673ab88af09d2872ac2ce5df8382c`<br>`events.jsonl`: `3,101,243,018 B`, `d7eb970606f046a37fe00fe405cc9122d95f8a6533bbe8a0acd21e37fdbeb635` |
| **B** (`M5 Pro`) | `rcomm_ref_128014` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_ref_128014/checkpoints/ckpt_000036_t163688330.bin` | `1,119,077` | `468c146aa9bd503ced6f564143a3ba3d93c7396434f7e7774ff8e6b873a0cda6` | `telemetry.jsonl`: `4,548,203 B`, `9fe458e004c0cdb297d5cb67c8d859c84870464048985726c8faf8574bdd038d`<br>`events.jsonl`: `2,971,180,926 B`, `19b8495db16c0d3589a82a057afde7e69c79e7617df3c88bb2310e9c46534456` |
| **C** (`Lenobox`) | `packet_exp_128021` | `/home/olostan/so18/vivarium_data/packet_exp_128021/checkpoints/ckpt_000032_t333638718.bin` | `2,361,820` | `a93f76487ed7c728b53b38d950a167317fc50e71117867a2ba8202783df85115` | `telemetry.jsonl`: `5,595,660 B`, `2edafcc81a17a7b19920f40186d9d1ff770a51b0d1457cae4209d0c0a8f87a94` |
| **C** (`Lenobox`) | `packet_exp_128022` | `/home/olostan/so18/vivarium_data/packet_exp_128022/checkpoints/ckpt_000032_t333864537.bin` | `2,359,046` | `625cd329a0d4340c34f55e342f1231308c543411fe60e945414f5cd1f57b8e69` | `telemetry.jsonl`: `5,596,992 B`, `3b19599b511e1b27123f34885e3a32a59fc4ec18f1a586187d9827c8d36b497a` |
| **C** (`Lenobox`) | `packet_exp_128023` | `/home/olostan/so18/vivarium_data/packet_exp_128023/checkpoints/ckpt_000032_t333229528.bin` | `2,365,548` | `29b2fda55b7a8d75171adba65cfa276317d5d6e3bdda65c8952390d9c103a4b3` | `telemetry.jsonl`: `5,596,101 B`, `104a67223599ff6a82285286fa9042c1512a8d92a5162b04fa7aa649d680dc72` |
| **C** (`Lenobox`) | `packet_exp_128024` | `/home/olostan/so18/vivarium_data/packet_exp_128024/checkpoints/ckpt_000032_t333386714.bin` | `2,363,294` | `937e635518a0eed1340a155ba41a27d5f4d2f8cb408231af85a1ef2a0385ca45` | `telemetry.jsonl`: `5,590,021 B`, `939095f38f7cd51ea38dfbd5c7b9d11bb9fbc07b2545a3935c7690f0c78b56b5` |

### 5.2 8 Preserved Experimental Fork Checkpoints (`so18_lifetime_registry_manifest.json`)

| Individual ID | Parent | Host | Final Checkpoint Path | Bytes | SHA-256 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `sc12_fork_128001_ctrl` | `sc12_ref_128001` | `x299` | `/mnt/work/so18/vivarium_data/sc12_fork_128001_ctrl/checkpoints/ckpt_000005_t6813344.bin` | `809,016` | `7158a36da204d13396845c8c4e5f63e0cf2d1a1abb276bf0f42fbd7fe846dd48` |
| `sc12_fork_128001_steer` | `sc12_ref_128001` | `x299` | `/mnt/work/so18/vivarium_data/sc12_fork_128001_steer/checkpoints/ckpt_000005_t6813344.bin` | `809,041` | `c542d4b7ad7995a2016252a885f4ab1a1a5eadc16b544224954734243f85644d` |
| `sc12_fork_128002_ctrl` | `sc12_ref_128002` | `x299` | `/mnt/work/so18/vivarium_data/sc12_fork_128002_ctrl/checkpoints/ckpt_000005_t6856928.bin` | `809,016` | `3fb9491bf9c9f5387fd63ca10cded3d32b36030b34e7bad150da3ee79c8c4c98` |
| `sc12_fork_128002_steer` | `sc12_ref_128002` | `x299` | `/mnt/work/so18/vivarium_data/sc12_fork_128002_steer/checkpoints/ckpt_000005_t6856928.bin` | `809,044` | `ee2f08b603c87763ed472f760a07ab7310defc680d14759f23cf5960edbb9b2b` |
| `rcomm_fork_128011_ctrl` | `rcomm_ref_128011` | `M5 Pro` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_fork_128011_ctrl/checkpoints/ckpt_000005_t12954336.bin` | `1,119,118` | `95a158a1d9a07a470fa3fa334c926f0589f53cf58303543b876a7a0a538448a5` |
| `rcomm_fork_128011_steer` | `rcomm_ref_128011` | `M5 Pro` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_fork_128011_steer/checkpoints/ckpt_000005_t12954336.bin` | `1,119,149` | `54e36294c7f3a0717f21715ea0b38db582e99599ad429cf8b97c1159af68442e` |
| `rcomm_fork_128012_ctrl` | `rcomm_ref_128012` | `M5 Pro` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_fork_128012_ctrl/checkpoints/ckpt_000005_t13023392.bin` | `1,119,117` | `9e7edf0fb967e9a51611d8633167d38a73fd77bf9d3601d738a62ec52ef41201` |
| `rcomm_fork_128012_steer` | `rcomm_ref_128012` | `M5 Pro` | `/Users/olostan/.local/share/synaptic-continuum/vivarium/rcomm_fork_128012_steer/checkpoints/ckpt_000005_t13023392.bin` | `1,119,143` | `e6bd8a14ffaa48e9f3fbae7b3151eb02fa9d0d1c5bb7059cf2c59d32e632cb46` |

### 5.3 §5 Exported Trajectory JSONLs (`x299`) & Preserved Local SO-17 `.jsonl` Files (`M5 Pro`)

| Host | Local Path | Bytes | SHA-256 | Notes |
| :--- | :--- | ---: | :--- | :--- |
| `x299` | `/mnt/work/so18/trajectories/so18_t4_traj_128501.jsonl` | `6,750,424` | `621275adab5bb5363297be4260380b21243840f3c058c92dc6dfb0b78ba9ea26` | §5 Organ Swap seed `128501` (explicit slot-3 `ev.dt`) |
| `x299` | `/mnt/work/so18/trajectories/so18_t4_traj_128502.jsonl` | `6,731,336` | `dcdc0c3507e740947b24736933133920f75599cf74ce89bc287a11320411fd15` | §5 Organ Swap seed `128502` (explicit slot-3 `ev.dt`) |
| `x299` | `/mnt/work/so18/trajectories/so18_t4_traj_128503.jsonl` | `6,729,708` | `f7d576bc8f1857d4634fb2393465cd29af0cca8754928ed3a406cef6c16143e3` | §5 Organ Swap seed `128503` (explicit slot-3 `ev.dt`) |
| `x299` | `/mnt/work/so18/trajectories/so18_t4_traj_128504.jsonl` | `6,713,876` | `57728c04b76330a189caf2ca14ed4275f946521b90f16dadb67992f8c3a82e71` | §5 Organ Swap seed `128504` (explicit slot-3 `ev.dt`) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_chronicle_raw.jsonl` | `17,045,641` | `833e02e01804697aba2b15c8941b57070ea0bad7f637dc10fa33c8d6bb048b84` | Untracked local SO-17 `.jsonl` (`.gitignore`d) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_sealed_packets.jsonl` | `6,125,964` | `89b5e5b0735a04c174f3adec70c86dced9ccac9b3c0516c0151d86b04efda139` | Untracked local SO-17 `.jsonl` (`.gitignore`d) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_diag_packets.jsonl` | `1,489,253` | `f1d230ee9744c728be06b6f215c397ba8557d3cef574dd367f89439e25675235` | Untracked local SO-17 `.jsonl` (`.gitignore`d) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_v2_diag_packets.jsonl` | `1,183,875` | `5155ab0fe708e0c6aa2e1788721d3b5addabf9776dcb06540dced5e9afc922e7` | Untracked local SO-17 `.jsonl` (`.gitignore`d) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_t1b_synth_packets.jsonl` | `349,329` | `057b135930ec9a0a718fa278fda6db65fdbbd5f30b2d529e059d321572c406c1` | Untracked local SO-17 `.jsonl` (`.gitignore`d) |
| `M5 Pro` | `experiments/EXP-0012-regenerative-computational-media/results/so17_first_voice_chronicle.jsonl` | `38,227` | `901d0fd4a38628f1a1801d526a623a8514d12ee0f99d320b9a67936edd9a09cc` | Committed SO-17 chronicle |

---

## 6. Non-Executing Fork-First Bounded Resume Placeholders (Pending Owner Lease)

> [!CAUTION]
> **DO NOT RESUME PRESERVED ORIGINALS IN-PLACE OR RUN WITHOUT OWNER LEASE:** Preserve all 12 ancestral directories untouched (`configs/so18_lifetime_registry_manifest.json` `safety_notice`). Every command below is an **explicitly non-executing, fork-first, bounded placeholder** (`SC18V1` schema; supervisor binaries `/mnt/work/so18/vivarium-linux-amd64` on `x299`, `experiments/EXP-0012-regenerative-computational-media/build/vivarium` on `M5 Pro`, `/home/olostan/so18/vivarium-linux-amd64` on `Lenobox`). Note: the post-seal Go CLI flag is `--lease-until-utc` (the manifest's historical field prints `--lease-until`). Never pass `--mode verify-parity` or `--mode test-recovery` against any registered individual directory.

```bash
# Cohort A (x299 — SC12_V2_SINGLE_SCALE; substrate /mnt/work/so18/so18_vivarium_sc12):
/mnt/work/so18/vivarium-linux-amd64 fork --root /mnt/work/so18/vivarium_data --parent-id sc12_ref_128001 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000037_t79262437 && /mnt/work/so18/vivarium-linux-amd64 launch --root /mnt/work/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/mnt/work/so18/vivarium-linux-amd64 fork --root /mnt/work/so18/vivarium_data --parent-id sc12_ref_128002 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000037_t79551805 && /mnt/work/so18/vivarium-linux-amd64 launch --root /mnt/work/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/mnt/work/so18/vivarium-linux-amd64 fork --root /mnt/work/so18/vivarium_data --parent-id sc12_ref_128003 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000036_t79474332 && /mnt/work/so18/vivarium-linux-amd64 launch --root /mnt/work/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/mnt/work/so18/vivarium-linux-amd64 fork --root /mnt/work/so18/vivarium_data --parent-id sc12_ref_128004 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000036_t79297029 && /mnt/work/so18/vivarium-linux-amd64 launch --root /mnt/work/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE

# Cohort B (M5 Pro — NATIVE_R_COMM_V2; substrate build/so18_vivarium_rcomm):
/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium fork --root /Users/olostan/.local/share/synaptic-continuum/vivarium --parent-id rcomm_ref_128011 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000037_t163286315 && /Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium launch --root /Users/olostan/.local/share/synaptic-continuum/vivarium --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium fork --root /Users/olostan/.local/share/synaptic-continuum/vivarium --parent-id rcomm_ref_128012 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000037_t164011394 && /Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium launch --root /Users/olostan/.local/share/synaptic-continuum/vivarium --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium fork --root /Users/olostan/.local/share/synaptic-continuum/vivarium --parent-id rcomm_ref_128013 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000036_t164809279 && /Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium launch --root /Users/olostan/.local/share/synaptic-continuum/vivarium --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium fork --root /Users/olostan/.local/share/synaptic-continuum/vivarium --parent-id rcomm_ref_128014 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000036_t163688330 && /Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/build/vivarium launch --root /Users/olostan/.local/share/synaptic-continuum/vivarium --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE

# Cohort C (Lenobox — CONTINUOUS_PACKET_CONTINUUM; substrate /home/olostan/so18/build/so18_vivarium_packet):
/home/olostan/so18/vivarium-linux-amd64 fork --root /home/olostan/so18/vivarium_data --parent-id packet_exp_128021 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000032_t333638718 && /home/olostan/so18/vivarium-linux-amd64 launch --root /home/olostan/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/home/olostan/so18/vivarium-linux-amd64 fork --root /home/olostan/so18/vivarium_data --parent-id packet_exp_128022 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000032_t333864537 && /home/olostan/so18/vivarium-linux-amd64 launch --root /home/olostan/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/home/olostan/so18/vivarium-linux-amd64 fork --root /home/olostan/so18/vivarium_data --parent-id packet_exp_128023 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000032_t333229528 && /home/olostan/so18/vivarium-linux-amd64 launch --root /home/olostan/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
/home/olostan/so18/vivarium-linux-amd64 fork --root /home/olostan/so18/vivarium_data --parent-id packet_exp_128024 --child-id <NEW_FORK_ID> --from-ckpt ckpt_000032_t333386714 && /home/olostan/so18/vivarium-linux-amd64 launch --root /home/olostan/so18/vivarium_data --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
```
