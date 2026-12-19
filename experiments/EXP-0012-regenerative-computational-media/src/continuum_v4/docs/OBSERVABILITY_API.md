# Vivarium V4 Read-Only Observability API (§3B / D97)

`vivarium serve-api` exposes a strictly **read-only, versioned HTTP/JSON API** (`/api/v1/*`) for observing Continuum V4 hosts, GPU devices, individuals, and bounded telemetry history without impacting native GPU/CPU compute.

## Security & Safety Guarantees
- **Read-only only**: Only `GET` and `HEAD` are permitted. `POST`, `PUT`, `PATCH`, and `DELETE` return HTTP `405` with a typed JSON error (`{"error": {"code", "message", "details"}}`).
- **No mutation/control routes**: `/api/control`, `/`, `/ui`, WebSockets, and HTML are intentionally not mounted.
- **Unauthenticated private-LAN listener**: Defaults to loopback (`127.0.0.1:8420`); explicit `--bind 0.0.0.0:8420` is allowed for private-LAN monitoring.
- **Bounded & non-blocking**: HTTP handlers read only cached in-memory snapshots (plus bounded on-disk gzip chunks for historical queries). They never shell out, never synchronize GPUs, and never block on unreachable peers.
- **Request/response guards**: Path > 512 bytes → `414`, query > 2048 bytes → `413`, JSON response > 4 MiB → `413`.
- **Finite & honest telemetry**: `NaN`/`Inf` are sanitized to `null` with `missing_reason: "non_finite"`. Unsupported or restricted sensors report `null` + `missing_reason`.

## CLI Usage

```bash
vivarium --root /mnt/work/v4_scratch/vivarium serve-api \
  --bind 127.0.0.1:8420 \
  --host-id x299 \
  --sample-interval-sec 2 \
  --history-hours 6 \
  --max-ring-mb 64 \
  --max-disk-mb 128 \
  --peers m5=http://192.168.86.31:8420,lenobox=http://192.168.86.61:8420
```

| Flag | Default | Description |
|---|---|---|
| `--root` | `$VIVARIUM_ROOT` | Vivarium root directory containing individual dirs |
| `--bind` | `127.0.0.1:8420` | Listen address (`0.0.0.0:8420` allowed) |
| `--host-id` | local hostname | Logical host identifier |
| `--sample-interval-sec` | `2.0` | Background sampler cadence (seconds) |
| `--history-hours` | `6.0` | In-memory ring retention window (hours) |
| `--stale-after-sec` | `max(10, 3*interval)` | Age threshold before marking samples stale |
| `--max-ring-mb` | `64` | Bounded RAM ring buffer cap (MiB) |
| `--max-disk-mb` | `128` | Rotating gzip archive cap under `<root>/_v4_api_history/` |
| `--peers` | `""` | Comma-separated peer endpoints (`name=http://ip:port`) |

## Endpoints

### `GET /api/v1/health`
Service uptime, version (`v4-api-1.0`), `read_only: true`, `host_id`, `bind`, sampler status/cadence/`last_sample_utc`/`sample_age_ms`/`stale`/error counts, ring & disk retention stats, and peer health (`ok` | `unreachable` | `pending`).

### `GET /api/v1/hosts`
Local host (plus cached peers) with CPU cores/load/utilization (`util_pct` delta on Linux; honest `null` on first sample or Darwin), RAM total/used/available/free/pressure/swap, disk free, thermal Celsius (`null` + `missing_reason` when restricted on Darwin), watchdog audit summary, and per-GPU devices.
- **Linux/CUDA**: `nvidia-smi` metrics with `unified_memory: false`, stable `device_id: "cuda:<idx>"` and UUID.
- **Darwin/Apple Silicon**: `unified_memory: true`, `dedicated_vram_bytes: null`, `vram_missing_reason: "apple_unified_memory_shared_with_host_ram"` (never fakes dedicated VRAM or double-counts host RAM).

### `GET /api/v1/individuals`
Filters: `state` (`running|stopped|paused|faulted|all`), `host`, `backend`, `run_id` (or `run`).
Discovers current and recent completed individuals from `<root>/<id>/meta.json`, `status.json`, `v4_telemetry_latest.json` (preferred) or `telemetry_summary.json`, plus process RSS for live local PIDs.

### `GET /api/v1/individuals/{id}`
Run-specific detail including `meta`, `status`, checkpoint list, `v4_telemetry_latest`, `telemetry_summary`, `law_profile`, `sample_age_ms`, `stale`, and `missing_fields`.

### `GET /api/v1/metrics/catalog`
Metric definitions (`metric`, `unit`, `kind`, `scope`, `source`, `nullable`, `description`). Includes **72** metrics covering host/device telemetry, S0–S4 runtime/learning counters, and Round 2 honest metrics (`prospective_p0/p1/p2_cos_error`, `prospective_censored`, `prospective_contradictions`, `learner_fits`, `window_items_per_sec`, `prep_ms`, `device_ms`, `idle_ms`, `ready_breadth`, `useful_candidates`, `committed_occurrences`, `cold_recalls`, `dormant_revivals`, `organ_feedback_sent`, `active_regime_models`, `control_audit_seq`, `lane_drops`, `rdv_visits_dropped`, `protected_declined`, `e0_deliveries`, `e0_replies` — always `null` when absent, never invented `0`).

### `GET /api/v1/microscope`
Filters: `host`, `run_id` (or `run`), `traj_id`, `from`, `to`, `limit` (default `100`, capped at `500`).
Strictly read-only bounded reader over `microscope_samples.jsonl` (and rotated `microscope_*.jsonl`, capped at 8 MiB read / 4 MiB JSON response). Returns `405` on `POST`/`PUT`/`PATCH`/`DELETE`. Supports best-effort peer federation (reports `unavailable` if remote peer lacks the endpoint).

### `GET /api/v1/telemetry/latest`
Filters: `host`, `device`, `run` (or `individual`/`run_id`), `metric` (comma-separated).
Returns latest cached sample per series with `wall_utc`, `wall_epoch_ms`, `lifetime_ms` (kept separate from wall clock), `sample_age_ms`, `stale`, and `value` (`null` + `missing_reason` when unavailable/non-finite).

### `GET /api/v1/telemetry/history`
Filters: `host`, `device`, `run` (`individual`/`run_id`), `metric` (comma-separated), `from`, `to` (RFC3339 or epoch s/ms), `last_sec`, `bucket_sec` (downsampled `min`/`max`/`mean`/`count`/`null_count`), `limit` (default `200`, capped at `1000`), `cursor` (opaque base64 pagination).
Serves recent data from the RAM ring buffer and seamlessly reads rotating `.jsonl.gz` chunks on disk for stopped runs or windows older than the ring (survives service restarts). Response includes `retention` coverage (`oldest_epoch_ms`, `newest_epoch_ms`, `ring_samples`, `disk_chunks`, `disk_read`, `ring_evicted`, `dropped_samples`, `gaps_detected`).

## Example Queries

```bash
curl -s http://127.0.0.1:8420/api/v1/health | jq .sampler,.retention
curl -s http://127.0.0.1:8420/api/v1/hosts | jq '.hosts[] | {host_id, cpu: .cpu.util_pct, gpus}'
curl -s 'http://127.0.0.1:8420/api/v1/individuals?state=running' | jq '.individuals[] | {individual_id, backend, process_rss_bytes, stale}'
curl -s 'http://127.0.0.1:8420/api/v1/telemetry/latest?metric=gpu_util_pct,gpu_vram_used_bytes' | jq .samples
curl -s 'http://127.0.0.1:8420/api/v1/telemetry/history?run=my-run&last_sec=600&bucket_sec=10&limit=100' | jq '{total_matched, returned, has_more, retention}'
```

## Live 15-Min Verification Sample

Captured live during concurrent `v4_final_cuda0_15m` (`x299`, RTX 3080 Ti CUDA:0) and `v4_final_metal_15m` (`m5`, Apple M5 Pro Metal) runs with `--peers m5=http://192.168.86.31:8420,dead=http://192.168.86.250:8420` (49 cataloged metrics, `read_only: true`):

```json
// lenobox -> http://192.168.86.102:8420/api/v1/health
{"status":"ok","host_id":"x299","version":"v4-api-1.0","read_only":true,"sampler_age_ms":1834,"peers":[{"name":"dead","status":"unreachable","stale":true},{"name":"m5","status":"ok","stale":false}]}

// m5 -> http://192.168.86.102:8420/api/v1/individuals?state=running
{"count":2,"runs":[
  {"individual_id":"v4_final_metal_15m","host":"m5","backend":"metal","tick":2959,"stale":false,"process_rss_bytes":111509504,"items_per_sec":16053.5,"organ_queries_dispatched":103},
  {"individual_id":"v4_final_cuda0_15m","host":"x299","backend":"cuda","tick":5716,"stale":false,"process_rss_bytes":271192064,"items_per_sec":141884,"organ_queries_dispatched":151}
]}

// x299 -> /api/v1/telemetry/history?run=v4_final_cuda0_15m&metric=items_per_sec&last_sec=180&bucket_sec=60
{"downsampled":true,"total_matched":2,"returned":2,"buckets":[{"min":136612,"max":141924,"mean":139417.75,"count":4},{"min":133298,"max":145943,"mean":138704.47,"count":15}]}

// POST /api/v1/control -> HTTP 405
```

Verified: `cursor` pagination (page 1 & 2, `limit=5`, `total_matched=57`), `metric=` filtering across live + stopped runs (`host=m5` aligned from `v4_telemetry_latest.json`), `disk_chunks=8` active rotation, and non-blocking unreachable peer reporting (`dead`).
