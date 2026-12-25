# GPU leases on shared hosts (`resource-leased`)

On a host running a [`resource-leased`](https://github.com/olostan/resource-leased) daemon (currently `x299`), v4 takes a lease before it uses a GPU or the llama.cpp router, so it takes turns with other tenants. Leases are cooperative: this is scheduling, not a security boundary, and it changes no computation, seed or output.

The daemon is detected by its socket, not by hostname. Without one, everything behaves as before, silently and with no dependency.

## What leases what

| GPU use | Lease | Where |
|---|---|---|
| Every CUDA binary (`continuum_v4_run`, `v4_s0_probe`, `v4_suite` and its assays, `v4_test_c03_5_integrity`, ...) | `gpu0` / `gpu1` | `IBatchBackend::init` in `backends/cuda_backend.cu` |
| Two-GPU tests (`v4_test_decode_status`, `v4_test_c02_parity_ckpt`) | `gpu0`, then `gpu1` | `cuda_reserve_gpus({0, 1})` before the first backend |
| Semantic organ, contextual reader, I50 appraisal, microscope LLM rerank, OpenAI-compatible embedding client | the daemon resource whose `endpoint` serves the URL (`llm` for the router at `127.0.0.1:8080`), `use=<model>`, per request | `tools/rlease_lease.py` |
| `tools/bench_v4_scale.py`, Vivarium launches | none of their own | the CUDA child leases for itself |

No lease: CPU backend; Metal and MLX (EmbeddingGemma extraction, `c03_i50_observer_appraisal.py`), which are Mac only; `tools/fleet_sync_run.py` remote commands (the remote host applies its own rules); `make check-headers` and `make cuda` (compile only); model-server `GET /models` probes (they load nothing); requests to endpoints the daemon does not list. An endpoint the daemon lists for a CPU-only server (such as `embed` on port 8081) is leased under that name, as the daemon asks, and blocks no GPU.

## Behavior

- **GPU identity.** The CUDA ordinal is turned into a PCI bus id, and its position in PCI-bus order gives `gpu<N>`. `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` are therefore handled.
- **Lifetime.** A GPU lease is tied to the process's connection and kept until exit (the CUDA context lives that long). A crash or `kill` releases it. An `llm` lease lasts for one request; concurrent requests for one model in a process share it.
- **Busy.** The process queues, says so on stderr, and after `V4_GPU_LEASE_WAIT` exits with status **75**. It never proceeds without the lease or falls back to CPU. The organ server instead answers that query `BUSY` (`gpu_lease_unavailable`).
- **Broken daemon.** A socket that does not answer properly is an error (status 1), not a silent bypass.
- **Deadlock.** GPUs are taken in ascending order, and a GPU below one already held is only tried without waiting.
- **Timings.** Native waiting happens before the backend, the run's `--duration-sec` clock and all benchmark buckets. Python `llm_latency_ms` excludes it; the organ server's end-to-end `latency_ms` includes it.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `V4_GPU_LEASE` | `auto` | `auto`: lease if the daemon socket exists. `required`: also fail without it. `off`: never lease |
| `V4_GPU_LEASE_WAIT` | `5m` | longest wait (`0`, `90s`, `10m`, `1h30m`). The organ server caps it at its LLM timeout |
| `V4_GPU_LEASE_TTL` | `30m` (GPU), `5m` (`llm`) | advisory estimate shown to others; never expires a lease |
| `V4_GPU_LEASE_PRIORITY` | `normal` | `low`, `normal`, `high` |
| `RLEASE_SOCKET` | daemon default | `$XDG_RUNTIME_DIR/resource-leased.sock`; if that variable is unset, `/run/user/$UID/...`, then `/tmp/resource-leased-$UID.sock` |

## Limitations

- **Outer holds.** v4 does not know that a wrapper already holds a lease: under `rlease acquire gpu0 ...`, run with `V4_GPU_LEASE=off`, or the process waits for its own wrapper.
- **CUDA and the router together.** `llm` spans both GPUs, so while a CUDA run holds either one, organ requests to the router are refused or wait. An experiment that needs both at once on this host cannot run under the daemon's current model.
- **External watchdogs** (for example Vivarium `--max-wall-sec`) count lease waiting; set `V4_GPU_LEASE_WAIT` to fit.
- **Daemon restart** forgets leases while their holders keep running; v4 does not monitor for that.
- Scripts outside `v4/` (including PyTorch work under `experiments/`) are not covered.

## Tests

`python3 v4/tools/test_gpu_lease.py` runs both helpers against a private daemon and uses no GPU (`apps/v4_test_gpu_lease.cpp` is its native driver).
