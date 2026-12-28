# Research fleet — living operational evidence

**Owner/PI revision, 2026-12-14 — the morphogenetic, heterogeneous era.** The revised north star and governing research direction below take precedence over older *prospective* architecture choices and campaign suggestions. Earlier evidence, hypotheses and accepted campaign charters remain historically scoped and immutable. SO-18 (#82, PR #84) and SO-19 (#85, PR #86) have since completed; #83 was withdrawn. See [CURRENT_STATE.md](CURRENT_STATE.md) for current V4 state. See [VISION.md](VISION.md), [VIVARIUM.md](VIVARIUM.md), [RESEARCH_METHOD.md](RESEARCH_METHOD.md), and the [transition record](notes/2026-12-14-morphogenetic-era.md).

## Fleet breadth-first allocation principle (2026-12-23)

Enduring owner directive ([issue #101 comment 8011177098](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098)): **multiple research nodes exist to amplify discovery breadth and speed, not to duplicate verification across platforms.**

- Assign *distinct* hypotheses, candidate laws, architectures, ablations, or experience/learning conditions to each independent host and independent GPU (`x299` `cuda:0`, `x299` `cuda:1`, `m5`, `lenobox`, etc.).
- Do **not** launch redundant parity runs across CPU/CUDA/Metal merely because a host is idle, and do **not** treat exploratory runs as cross-platform qualification. Keep a focused compile/smoke check on the backend actually executing a run; defer cross-platform numeric/behavioral parity until a promising mechanism earns targeted confirmation/qualification.
- Separate scientific replication / matched causal controls (often on one suitable platform) from redundant hardware parity; justify any deliberate duplicate run explicitly.
- In campaign reports, explicitly state **which differing hypotheses each host/device explored and why that allocation was useful**.

---

## Operational clarification (2026-12-14)

x299 relocated to cold garage per owner; verify real power/thermal/condensation conditions, free capacity and leases before future use. Existing SO18 resource leases take priority and remain unchanged. Vivarium should run native individuals independently of research-agent availability inside explicit leases, with bounded deterministic supervision, checkpoint and safe-stop. No additional campaign or indefinite operation authorized. #83 withdrawn, wait for SO18 review. All below timing records are historical measurements, not present availability guarantees.

---

## Earlier material — retain scoped evidence and compatible principles

Updated 2026-12-13. Private hardware only; no employer resources or paid cloud without separate owner authorization. Verify actual availability, memory, thermal/PCIe and family-use constraints at launch. Prefer aggregate laboratory throughput over fastest single job.

## Inventory and default routing (updated 2026-12-26, Campaign 07 hardware verification)
- M5 Pro, 64 GiB, reported 18 CPU cores (`mac.lan`, `arm64`): rapid C++ discovery, interactive debugging, MLX/Metal and differentiable MPS prototypes. Preserve interactive responsiveness.
- **x299** (i9-10920X 12c/24t, `384 KiB` L1d / `12 MiB` L2 / `19.3 MiB` L3, `62 GiB` usable RAM, CUDA Toolkit `13.5.79` at `/usr/local/cuda-13.5`, Driver `620.70.06`, `nsys`/`ncu`/`compute-sanitizer` installed):
  - **`cuda:0` — NVIDIA GeForce RTX 3080 Ti** (`PCI 0000:1a:00`, `CC 8.6` / `sm_86`, `80` SMs, `11.65 GiB` VRAM [`12,288 MiB` nominal], **`6.00 MiB` L2**, `4.12 MiB` MaxPersistingL2, `384-bit` bus, PCIe Gen3 x16 max, `2100/9501 MHz` max SM/mem, `350 W` cap, `ClusterLaunch=0`, `CooperativeLaunch=1`). Best for wide SM-compute sweeps, matched-prefix causal fork matrices, and high-bandwidth DRAM workloads.
  - **`cuda:1` — NVIDIA GeForce RTX 5060 Ti** (`PCI 0000:68:00`, `CC 12.0` / `sm_120`, Blackwell, `36` SMs, **`15.53 GiB` VRAM** [`16,311 MiB` nominal], **`32.00 MiB` L2** [`5.33×` 3080 Ti], **`20.00 MiB` MaxPersistingL2** [`4.85×`], `128-bit` bus, PCIe Gen3 x8 max [x299 platform Gen3 limit], `3210/14001 MHz` max SM/mem, `180 W` cap [`198 W` max], **`ClusterLaunch=1`**, `CooperativeLaunch=1`). Replaces historical RTX 3060. Best for L2-resident collective/reflective dynamics, larger VRAM individuals/history banks, lower-latency small batches, and `~1.38×` higher reflective throughput/W (`13.6K` vs `9.8K` interests/sec/W measured in C07). Note: check live `nvidia-smi` for concurrent host workers (e.g. external `hmind` python worker observed using `~2.73 GiB` on `cuda:1`).
  - `GPU0 <-> GPU1` topology: `NODE` (single NUMA 0). `rlease` CLI not installed in PATH on `x299`.
  - *(Historical: prior `RTX 3060 12 GiB` references in SO-13..SO-19 and C05/C06 sections below remain accurate for those historical runs.)*
- Lenobox: supporting CPU node; check actual configuration/availability.
- Gamian: WSL2 RTX 4050 6 GiB, family gaming machine; use only when available, avoid interference. Check actual configuration/availability.
- x299 GPU sharing: when the `resource-leased` daemon is running, v4 CUDA binaries and llama-router clients lease before use (exit 75 if busy); see [v4/docs/GPU_LEASE.md](v4/docs/GPU_LEASE.md).

## SO-13 measured practical timings (owner-provided summary of sealed JSONs)
Source: EXP-0012 runs/so13_sealed and SO13_REPRODUCE, PR #74. Equal batch dimensions, different seed bands, compilers and thread counts (M5 clang++ 8 threads, x299 g++ 15.2 16 threads). Not controlled hardware microbenchmarks.

| Native workload | M5 seconds | x299 seconds | x299/M5 |
|---|---:|---:|---:|
| W1 T=4000, 7 arms, 8 roots | 4.15 | 7.62 | 1.84 |
| W2A T=4000, 8 arms, 8 roots | 5.87 | 9.44 | 1.61 |
| W2B T=8000, 8 arms, 8 roots | 13.54 | 24.09 | 1.78 |
| W3B T=4000, 4 arms, 8 roots | 5.95 | 10.50 | 1.76 |
| W4B T=3200, 7 arms, 8 roots | 7.40 | 8.26 | 1.12 |

x299 W1 T=16000 independent background batch: 43.92 s.

| Cached W4A 16-description forward suite | Backend | Wall seconds |
|---|---|---:|
| Qwen3-0.6B | M5 MPS fp32 | 3.65 |
| SmolLM2-1.7B-Instruct | RTX 3060 bf16 | 4.28 |
| Qwen3-4B | RTX 3080 Ti bf16 | 5.39 |

Different models, precision and device; not a controlled accelerator speed ratio. Owner reported W3A cold downloads dominated elapsed time; separate download/load/warmup from steady-state inference in future. MPS fp16/bf16 attention compatibility issues previously reported; check numerical validity. GPU concurrency was useful, not proof of no contention. Do not assume two arbitrary 4B–8B models fit 12 GiB each; account for weights, activations and cache.

## Scheduling
One heavy lease per CPU node or GPU unless measured independent concurrency is safe; distinct seeds and job IDs, avoid duplicate work. Coordinate CPU load with GPU jobs on x299. Avoid repetitive benchmarks unless shape/scale/backend changes materially; profile actual bottlenecks before porting. Record wall times, backend, threads, dtype, model revision, seeds, and cold/warm state. CUDA native substrate experiments at larger N are a promising option, not a mandatory threshold. Keep run status/leases locally and summarize compactly in reports. No paid cloud, unattended permanent deployment or new hardware purchases implied.

## SO-14 measured practical timings (2026-12-13, EXP-0012 `runs/so14_sealed`)
- **M5 Pro Metal GPU (`MTLResourceStorageModeShared`, runtime shader compile via `newLibraryWithSource`, zero `xcrun metal` CLI required; note GB/s figures are effective bandwidth from estimated bytes/time, not measured physical DRAM bandwidth):**
  - Track C2 `I30` Complex-Valued Field (`T=2,000` ticks): `N=1024` `0.0766 s` (`110.2 GB/s` effective, `18.8x` vs 1T CPU, parity `2.98e-07`); `N=4096` `0.688–0.693 s` (`193.9–195.2 GB/s` effective).
  - Track C3A `I30` Plastic Complex STDP (`N=1024..2048`): `0.127 s` (`N=1024`, `430.7 GB/s` effective, `17.8x` vs 4T CPU, parity `2.32e-06`) / `0.566 s` (`N=2048`, `387.4 GB/s` effective).
  - Track C4 `I33` Dual-Component Complex STDP + Multi-Region CTC (`N=1024..2048`): `322–415 GB/s` effective, CPU↔Metal parity `2.98e-08`.
  - Track C5 `I30`/`I33` `M=2..4` Shared-Hub Capacity Boundary & 3-Way CTC (`N=2048..4096`, 512 MB Metal buffers): `315–384 GB/s` effective (`n=8` sealed total `7m01s`).
  - Track C6 `I36` Higher-Dimensional Phase Manifolds (`S^3` Quaternions & `T^2` Dual-Band, `N=2048`, `float4`/neuron, `4 B/synapse` = `8x` less selected synaptic storage than `S^1 K=2`): `445–466 GB/s` effective (`11.5x` faster wall time than `S^1 K=2`, CPU↔Metal parity `5.96e-08`, `n=8` sealed total `4m39s`).
- **Native C++20 CPU (`8` threads M5 Pro `clang++` vs `8` threads Lenobox / x299 `g++`):**
  - Track A W1 (`8` arms, `8` roots, `T=9,000`): M5 Pro `1.08 s` vs x299 `4.56 s` (`4.22x`).
  - Track A W2 (`7` arms, `8` roots, `T=9,000`): M5 Pro `1.41 s` vs x299 `4.87 s` (`3.45x`).
  - Track A W4 (`7` arms, `8` roots, `T=10,000`): M5 Pro `0.86 s` vs Lenobox `2.30 s` (`2.67x`) vs x299 `3.08 s` (`3.58x`).
  - Track A W5 (`4` arms, `8` roots, `T=9,000`): M5 Pro `1.44 s` vs Lenobox `3.90 s` (`2.71x`) vs x299 `4.17 s` (`2.90x`).
  - Track A W6 (`5` arms, `16` roots, `T=6,000`): Lenobox `4.98 s`.
  - Track C1 (`6` arms, `8` roots, `T=4,000`, 4t): M5 Pro `9.11 s` vs x299 `23.75 s` (`2.61x`).
  - Track C7 (`4` arms, `16` roots, `T=4,000`): Lenobox `12 s`.
  - Track D (`12` sep-CMA-ES runs × `2,080` evals + `168` zero-shot runs up to `N=1024`): M5 Pro CPU 8t `4m33s`.
- **x299 Dual-GPU PyTorch/CUDA `bf16` (`cuda:0` RTX 3080 Ti + `cuda:1` RTX 3060, concurrent post-PSU-fix):**
  - Track B W3 (Oracle Info-Loss Decomposition, `Qwen3-4B` + `SmolLM2-1.7B` concurrent): `< 1 min`.
  - Track B W4 (`M=2` Multi-Slot Backprop Discovery, `n=4` concurrent): `544.0 s` (`cuda:0`) / `611.0 s` (`cuda:1`), total `10m15s` with zero observed PSU/thermal faults under this workload.
  - Track B W5 & W6 (Unsupervised Anchor Ridge Dual-Solution Discovery, `n=4` concurrent): `3m54s` (W5) / `4m35s` (W6).
- **Operational Note (x299 & Fleet):** Login shell is `fish`; wrap bash syntax with `bash -lc "..."`. Local Python venv is `/mnt/work/sc13_venv/.venv/bin/python` with `HF_HOME=/mnt/work/cache/huggingface` (`local_files_only=True`). Early in SO-14 Track B W1, simultaneous full-load dual-GPU `bf16` backward passes tripped a power-supply reboot (`llama-server.service` auto-started on reboot and was stopped via `systemctl --user stop llama-server.service`). **Update (2026-12-13 13:15 PST):** Owner inspected and fixed the x299 power supply; subsequent concurrent dual-GPU runs (Track B W3–W6) completed without faults (observed stability under reported workloads, not a permanent hardware guarantee). Lenobox (12c, 29 GiB RAM) was restored mid-campaign and used for multi-host sealed confirmations; Gamian (`192.168.86.53:2222`) remained unreachable via SSH.

## SO-15 measured practical timings (2026-12-13, EXP-0012 `runs/so15_sealed`)
- **M5 Pro MPS & Metal GPU:**
  - Real `Imagenette2-160` vision-organ extraction (`MPS`): `ResNet18` + `MobileNetV3-Large` (`1,200` photos) `4.05 s`; `DINOv2-ViT-S/14` + `ResNet18` + `ViT-B/16` (`1,700` photos) `21.66 s`.
  - Track 3A Metal GPU (`S^3 × K=2` & `T^2 × K=2`, `N=512, M=4`): `~90.6–92.6 ms/root` (`n=16` sealed `< 8 s`).
- **x299 Concurrent Dual-GPU `bf16` (`cuda:0` RTX 3080 Ti + `cuda:1` RTX 3060, zero faults):**
  - Track 2 (`320` live forward passes/model): `Qwen3-4B` `13.80 s` (`cuda:0`) concurrently with `SmolLM2-1.7B` `8.65 s` (`cuda:1`).
  - Wave 2B True Patchscopes (`10,304` live batched forward passes/model): `Qwen3-4B` `72.9 s` (`cuda:0`) concurrently with `SmolLM2-1.7B` `74.2 s` (`cuda:1`).
- **Lenobox (`12c`, `g++ -O3 -std=c++20`):**
  - Track 1A (`12` arms × `16` roots), Track 3B (`4` arms × `16` roots), and Wave 2D-1 (`5` arms × `3` regimes × `16` roots vs `BOCPD`): `< 2 s` each.

## SO-16 measured practical timings (2026-12-13, EXP-0012 `runs/so16_sealed`)
- **M5 Pro (`18c`, 64 GiB, MPS/CPU):**
  - CIFAR-100 3-organ (`ResNet18` + `DINOv2-ViT-S/14` + `ViT-B/16`, `2,400` photos) + `BGE-small-en-v1.5` + `multilingual-e5-small` (5 languages `EN/ES/FR/DE/UK`) extraction on MPS: `< 30 s` total.
  - Sealed Python/NumPy & C++20 suites (`n=16` roots each): `W1A` (`< 2 s`), `W1B` (`< 2 s`), `W2A` (`10.584 s`), `W2D` (`< 2 s`), `W4A` (`< 2 s`), `W4B` (`0.2 s`), `W4C` (`< 2 s`), `W4D` (`0.19 s`), `W5B` (`0.90 s`).
- **x299 Concurrent Dual-GPU `bf16` (`cuda:0` RTX 3080 Ti + `cuda:1` RTX 3060, `4` concurrent dual-GPU sealed suites, zero PSU/thermal faults):**
  - `W1C` (`n=8` Patchscopes adversarial controls, `Qwen3-4B` + `SmolLM2-1.7B` concurrent): `181.95 s` (`cuda:0`) / `202.53 s` (`cuda:1`).
  - `W2B` (`n=8` 2-concept zero-shot relational Patchscopes + post-withdrawal distillation): `187.01 s` (`cuda:0`) / `164.84 s` (`cuda:1`).
  - `W3B` (`n=8` fallible LLM epistemic vigilance + token-free `h_L_out`): `~5 min`.
  - `W5A` (`n=8` task-conditioned multi-layer `L50/L75/LFIN` token-free hidden-state consultation): `969.0 s` (`cuda:0`) / `967.1 s` (`cuda:1`) concurrent — dominated by CPU OpenBLAS contention on `2560×2560` primal ridge solves (`n_sup=4`); future scripts should use dual/Woodbury `n×n` solve (`<30 s` wall time).
- **Lenobox (`12c`, `g++ -O3 -std=c++20`):**
  - `W1D` (`n=16` phase vs 2-real showdown): `< 2 s`.
  - `W2C` (`n=16` local dendritic excess-SNR metaplasticity): `< 2 s`.
  - `W3C` (`n=16` `15,000`-tick scheduled multi-organ online learner + in-process disk save/load of final `W_old`/`W_new` on `4` roots): `~12 s`.
  - `W5C` (`n=16` `5,000`-tick 2-hop/3-hop silent recombination & echo-chamber guardrail): `~11 s`.


## SO-19 measured practical timings & hardware Pareto frontier (2026-12-14, EXP-0012 `results/so19_gpu_locality_scaling.json`)
- **Full-State CPU↔GPU Parity (`HTLF` Sparse Tiled Field, `TILE_W=32`, `per_tile_bytes=8080`, `T=200, NT=64, B=16`, `2,164,608` floats + `1,632` ints):**
  - M5 Pro Metal (`MTLResourceStorageModeShared`, runtime `newLibraryWithSource`, `simdgroup_barrier`): `max_abs_diff = 2.384e-7` (`inference_only`) / `2.459e-7` (`plasticity_on`), `0/1632` int mismatches.
  - x299 RTX 3080 Ti (`cuda:0`, `sm_86`, `--fmad=false`, `__syncwarp`) & RTX 3060 (`cuda:1`): `max_abs_diff = 1.788e-7` (`inference_only`) / `2.384e-7` (`plasticity_on`), `0/1632` int mismatches.
- **Honest CPU-vs-GPU Scaling Pareto Frontier (`N_TILES=16..2048` [`N=512..65,536`], `K_ACTIVE=4`, `0.24%` active bytes at `N=65,536`):**
  - **Single individual (`B=1`, `N=65,536`):** M5 Pro CPU 1T wins (`6.84 us/tick` inference / `7.88 us/tick` plasticity_on) vs Metal (`90.5 / 80.6 us`), RTX 3080 Ti (`55.0 / 72.5 us`), RTX 3060 (`56.1 / 73.3 us`) due to GPU launch-latency overhead at 4 warps.
  - **Batched population (`B=256`, `N=65,536`, `4.23 GB` alloc / `10.22 MB` active/tick):**
    - `inference_only`: RTX 3080 Ti **`91.10 us/tick` (`11.24 MT/s`, `5.3x` vs CPU 8T, `28.9x` vs CPU 1T, `7,700x` vs Dense)**; RTX 3060 **`139.78 us/tick` (`7.33 MT/s`)**; M5 Pro Metal **`162.69 us/tick` (`6.29 MT/s`, `4,312x` vs Dense)**; M5 Pro CPU 8T `482.21 us/tick`.
    - `plasticity_on`: RTX 3080 Ti **`148.27 us/tick` (`6.91 MT/s`, `4.2x` vs CPU 8T, `21.9x` vs CPU 1T)**; RTX 3060 **`212.75 us/tick` (`4.81 MT/s`)**; M5 Pro Metal **`240.30 us/tick` (`4.26 MT/s`, `2.6x` vs CPU 8T)**; M5 Pro CPU 8T `626.10 us/tick`.
- **3-Host CPU Cache-Locality Comparison (`B=1, K_ACTIVE=4`, `N=128..65,536`, constant `40.9 KB` active/tick):**
  - M5 Pro (`128 KB` P-L1d): `5.80 -> 7.02 us/tick` (**`393.1x`** vs Dense `2,759.8 us`).
  - Lenobox (Ryzen 5 PRO 5650GE, `32 KB` L1d / `16 MB` L3): `10.69 -> 12.37 us/tick` (**`400.6x`** vs Dense `4,955.7 us`).
  - x299 (i9-10920X, `32 KB` L1d / `1 MB` L2 / `19.3 MB` L3): `14.54 -> 18.99 us/tick` (**`394.2x`** vs Dense `7,486.2 us`, showing L2->L3 spill at `NT=128->256`).
- **RAM-First Gzip Telemetry Footprint (`vivarium_v2`, Track 4 1.55h cohorts):** `10.56x–12.41x` lossless compression (`32.7 MB` total across all 3 hosts at 1h vs SO-18's `~11.2 GB` raw `events.jsonl` on M5 Pro), `0` dropped records.
