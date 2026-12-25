# GPU leases on shared hosts (`resource-leased`)

On a host running a [`resource-leased`](https://github.com/olostan/resource-leased) daemon (currently `x299`), v4 takes a lease before it uses a GPU or the llama.cpp router, so it takes turns with other tenants. Leases are cooperative: this is scheduling, not a security boundary, and it changes no computation, seed or output.

The daemon is detected by its socket, not by hostname. Without one, everything behaves as before, silently and with no dependency. The decision is made once: a process that has seen the daemon stays managed, and if the daemon then goes away that is an error, never a fallback to unleased use.

## What leases what

| GPU use | Lease | Where |
|---|---|---|
| Every CUDA binary (`continuum_v4_run`, `v4_s0_probe`, `v4_suite` and its assays, `v4_test_c03_5_integrity`, ...) | `gpu0` / `gpu1` | `IBatchBackend::init` in `backends/cuda_backend.cu` |
| Two-GPU tests (`v4_test_decode_status`, `v4_test_c02_parity_ckpt`) | `gpu0`, then `gpu1` | `cuda_reserve_gpus({0, 1})` before the first backend |
| Semantic organ, contextual reader, I50 appraisal, microscope LLM rerank, OpenAI-compatible embedding client | the daemon resource whose `endpoint` serves the URL (`llm` for the router at `127.0.0.1:8080`), `use=<model>`, per request | `tools/rlease_lease.py` |
| `tools/bench_v4_scale.py`, Vivarium launches | none of their own | the CUDA child leases for itself |

No lease: CPU backend; Metal and MLX (EmbeddingGemma extraction, `c03_i50_observer_appraisal.py`), which are Mac only; `tools/fleet_sync_run.py` remote commands (the remote host applies its own rules); `make check-headers` and `make cuda` (compile only); model-server `GET /models` probes (they load nothing); requests to endpoints the daemon does not list. An endpoint the daemon lists for a CPU-only server (such as `embed` on port 8081) is leased under that name, as the daemon asks, and blocks no GPU.

## Behavior

- **GPU identity.** The CUDA ordinal is turned into a PCI bus id, and its position in PCI-bus order gives `gpu<N>`, so `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` are handled. If the grant's `CUDA_VISIBLE_DEVICES` names another index, the two numberings disagree and the process stops.
- **Lifetime.** A GPU lease is tied to the process's connection and kept until exit. A crash or `kill` releases it. A model-server lease lasts for exactly one request, so waiters are served between requests.
- **All or none.** A process that needs two GPUs never waits while holding one: it queues for one while holding nothing, takes the others only if free, otherwise releases everything and retries within the one `V4_GPU_LEASE_WAIT`.
- **Busy.** The process queues, says so on stderr, and at the end of the wait exits with status **75**. It never proceeds without the lease or falls back to CPU.
- **Lease lost** (released by someone else, or the daemon stopped or died). Every granted connection is watched for the whole hold. A native process ends at once with status **76**, with no success artifacts; `continuum_v4_run` marks `status.json` `failed` if it can within one second. Python shuts down the in-flight request, discards any result and raises `LeaseError`. Nothing is reacquired: a long-running Python process refuses further leased requests until it is restarted.
- **Organ server.** One deadline (90% of the smaller of the LLM timeout and the query's budget) covers the status lookup, queueing, model unloading and both model requests. A lease failure answers the query with `BUSY` (`gpu_lease_busy`), `TIMEOUT` (`gpu_lease_deadline`) or `ERROR_UNKNOWN` (`gpu_lease_lost`, `gpu_lease_error`), and nothing is persisted.
- **Broken daemon.** A socket that does not answer properly is an error (status 1), not a silent bypass.
- **Which endpoints.** In `required` mode a model URL that the daemon does not list is refused; in `auto` it passes as unmanaged. A URL matching several resources is refused in both.
- **Model ids** are sent unchanged as the lease `use`. One outside `A-Za-z0-9._:/+-` (1-128 characters) is refused.
- **Timings.** Native waiting happens before the backend, the run's `--duration-sec` clock and all benchmark buckets. Python `llm_latency_ms` excludes it; the organ server's end-to-end `latency_ms` includes it.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `V4_GPU_LEASE` | `auto` | `auto`: lease if the daemon socket exists. `required`: also fail without it. `off`: never lease |
| `V4_GPU_LEASE_WAIT` | `5m` | longest wait (`0`, `90s`, `10m`, `1h30m`); in the organ server the query deadline also applies |
| `V4_GPU_LEASE_TTL` | `30m` (GPU), `5m` (model server) | advisory estimate shown to others; never expires a lease |
| `V4_GPU_LEASE_PRIORITY` | `normal` | `low`, `normal`, `high` |
| `RLEASE_SOCKET` | daemon default | `$XDG_RUNTIME_DIR/resource-leased.sock`; if that variable is unset, `/run/user/$UID/...`, then `/tmp/resource-leased-$UID.sock` |

## Restarting the daemon

The daemon keeps leases in memory, and a restarted one knows nothing about earlier holders. v4 holders notice the closed connection and stop, but not instantaneously: until a process has exited (or the model server has dropped a cancelled request), the new daemon may grant the same hardware to someone else. So **drain before restarting or upgrading**: wait until `rlease status` shows nothing held, and use `rlease reload` for configuration changes, which keeps leases. Holding grants back after a restart would have to be done by `resource-leased` itself (follow-up there).

## Limitations

- **Outer holds.** v4 does not know that a wrapper already holds a lease, so it waits for its own wrapper. Set `V4_GPU_LEASE=off` only when the outer lease covers exactly the devices this process uses (restrict them with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>`). v4 then does not watch that lease; the wrapper is responsible for it.
- **CUDA and the router together.** `llm` spans both GPUs, so while a CUDA run holds either one, organ requests to the router are refused or wait. An experiment that needs both at once on this host cannot run under the daemon's current model. A composite resource in the daemon configuration is a possible follow-up.
- **External watchdogs** (for example Vivarium `--max-wall-sec`) count lease waiting; set `V4_GPU_LEASE_WAIT` to fit.
- Scripts outside `v4/` (including PyTorch work under `experiments/`) do not lease by themselves; wrap them, as `AGENTS.md` asks.

## Tests

`python3 v4/tools/test_gpu_lease.py` runs both helpers against a private daemon and uses no GPU (`apps/v4_test_gpu_lease.cpp` is its native driver). `tools/semantic_organ/tests/test_semantic_organ.py` covers the organ server's query boundary the same way.
