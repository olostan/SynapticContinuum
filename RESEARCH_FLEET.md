# Research fleet — living operational evidence

Updated 2026-12-13. Private hardware only; no employer resources or paid cloud without separate owner authorization. Verify actual availability, memory, thermal/PCIe and family-use constraints at launch. Prefer aggregate laboratory throughput over fastest single job.

## Inventory and default routing
- M5 Pro, 64 GiB, reported 18 CPU cores: rapid C++ discovery, interactive debugging, MLX/Metal and differentiable MPS prototypes. Preserve interactive responsiveness.
- x299: i9-10920X 12c/24t, reported 61 GiB usable RAM, RTX 3080 Ti 12 GiB cuda:0 and RTX 3060 12 GiB cuda:1 in SO-13. Prefer PyTorch CUDA bf16 hidden-state/vision extraction, distinct concurrent GPU jobs, native CUDA scale experiments where warranted, and long independent CPU sweeps. Rediscover device IDs and capacity; no assumption of zero shared host contention.
- Lenobox: supporting CPU node; check actual configuration/availability.
- Gamian: WSL2 RTX 4050 6 GiB, family gaming machine; use only when available, avoid interference. Check actual configuration/availability.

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
