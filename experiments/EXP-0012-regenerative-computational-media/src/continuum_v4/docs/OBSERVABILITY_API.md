# Vivarium V4 Read-Only Observability API (§3B / D97)

`vivarium serve-api` exposes a strictly **read-only, versioned HTTP/JSON API** (`/api/v1/*`) for observing Continuum V4 hosts, GPU devices, individuals, semantic microscope samples, and bounded telemetry history without impacting native GPU/CPU compute.

## Security & Safety Guarantees
- **Read-only only**: Only `GET` and `HEAD` are permitted. `POST`, `PUT`, `PATCH`, and `DELETE` return HTTP `405` with a typed JSON error (`{"error": {"code", "message", "details"}}`).
- **No mutation/control routes**: `/api/control`, `/`, `/ui`, WebSockets, and HTML are intentionally not mounted.
- **Unauthenticated private-LAN listener**: Defaults to loopback (`127.0.0.1:8420`); explicit `--bind 0.0.0.0:8420` is allowed for private-LAN monitoring.
- **Bounded & non-blocking**: HTTP handlers read only cached in-memory snapshots (plus bounded on-disk gzip chunks for historical queries and capped `8 MiB` reads / `4 MiB` responses for `/api/v1/microscope`). They never shell out, never synchronize GPUs, and never block on unreachable peers.
- **Request/response guards**: Path > 512 bytes → `414`, query > 2048 bytes → `413`, JSON response > 4 MiB → `413`.
- **Finite & honest telemetry**: `NaN`/`Inf` are sanitized to `null` with `missing_reason: "non_finite"`. Unsupported or restricted sensors report `null` + `missing_reason`.

## CLI Usage

```bash
vivarium --root /mnt/work/v4_scratch/runs serve-api \
  --bind 0.0.0.0:8420 \
  --host-id x299 \
  --sample-interval-sec 2 \
  --history-hours 6 \
  --max-ring-mb 64 \
  --max-disk-mb 128 \
  --peers m5=http://192.168.86.31:8420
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

- **`GET /api/v1/health`**: Service uptime, version (`v4-api-1.0`), `read_only: true`, `host_id`, `bind`, sampler status/cadence/`sample_age_ms`/`stale`/error counts, ring & disk retention stats, and peer health (`ok` | `unreachable` | `pending`).
- **`GET /api/v1/hosts`**: Local host + cached peers with CPU cores/load/utilization (`util_pct` delta on Linux; honest `null` + `missing_reason` on Darwin), RAM/disk/thermal, and per-GPU devices (`unified_memory: false` + CUDA UUID/VRAM/temp/watts on Linux; `unified_memory: true, dedicated_vram_bytes: null, vram_missing_reason: "apple_unified_memory_shared_with_host_ram"` on Apple Silicon).
- **`GET /api/v1/individuals`**: Filters: `state` (`running|stopped|paused|faulted|all`), `host`, `backend`, `run_id` (or `run`). Counts `.v4c` checkpoints (`checkpoint_count`) and reports `v4_telemetry_latest.json` + process RSS for live PIDs.
- **`GET /api/v1/individuals/{id}`**: Run-specific detail including `meta`, `status`, checkpoint list, `v4_telemetry_latest`, `law_profile`, `sample_age_ms`, `stale`, and `missing_fields`.
- **`GET /api/v1/metrics/catalog`**: Metric definitions (`metric`, `unit`, `kind`, `scope`, `source`, `nullable`, `description`). Includes **72** metrics covering host/device telemetry, S0–S4 runtime/learning counters, and Round 2 honest metrics (`prospective_p0/p1/p2_cos_error`, `prospective_censored`, `prospective_contradictions`, `learner_fits`, `window_items_per_sec`, `prep_ms`, `device_ms`, `idle_ms`, `ready_breadth`, `useful_candidates`, `committed_occurrences`, `cold_recalls`, `dormant_revivals`, `organ_feedback_sent`, `active_regime_models`, `control_audit_seq`, `lane_drops`, `rdv_visits_dropped`, `protected_declined`, `e0_deliveries`, `e0_replies` — always `null` when absent, never invented `0`).
- **`GET /api/v1/microscope`**: Filters: `host`, `run_id` (or `run`), `traj_id`, `from`, `to`, `limit` (default `100`, capped at `500`). Strictly read-only bounded reader over `microscope_samples.jsonl` (8 MiB file read cap / 4 MiB JSON response cap), with best-effort peer federation and `405` on mutations.
- **`GET /api/v1/telemetry/latest`**: Filters: `host`, `device`, `run`, `metric` (comma-separated). Latest cached sample per series with separate `wall_utc`/`wall_epoch_ms` and `lifetime_ms`.
- **`GET /api/v1/telemetry/history`**: Filters: `host`, `device`, `run`, `metric`, `from`, `to`, `last_sec`, `bucket_sec` (downsampled `min`/`max`/`mean`/`count`/`null_count`), `limit` (default `200`, max `1000`), `cursor`. Serves recent RAM ring + rotating `.jsonl.gz` chunks surviving restart.

## Example Queries

```bash
curl -s http://127.0.0.1:8420/api/v1/health | jq .sampler,.retention,.peers
curl -s http://127.0.0.1:8420/api/v1/hosts | jq '.hosts[] | {host_id, cpu: .cpu.util_pct, gpus}'
curl -s 'http://127.0.0.1:8420/api/v1/individuals' | jq '.individuals[] | select(.individual_id | startswith("v4_r2_")) | {host, individual_id, state, checkpoint_count}'
curl -s 'http://127.0.0.1:8420/api/v1/microscope?run_id=v4_r2_final_metal_holdout_90s&limit=1' | jq .
curl -s 'http://127.0.0.1:8420/api/v1/telemetry/history?run=v4_r2_final_cuda0_holdout_90s&metric=prospective_p2_cos_error,prospective_p0_cos_error&last_sec=180&bucket_sec=15' | jq .
```

## Live Round 2 Federated Verification Sample (`581210f`, **72** cataloged metrics)

Captured live from `x299` (`http://127.0.0.1:8420`, `--peers m5=http://192.168.86.31:8420`) immediately after the `v4_r2_final_*_holdout_90s` runs (`v4_r2_api_capture.json`):

```json
// GET /api/v1/health -> 200
{"host_id":"x299","read_only":true,"version":"v4-api-1.0","peers":[{"name":"m5","url":"http://192.168.86.31:8420","status":"ok","stale":false,"sample_age_ms":1796}],"sampler":{"status":"running","cadence_sec":2,"sample_count":4737,"error_count":0},"retention":{"ring_samples":134972,"disk_chunk_count":135,"disk_bytes":2171754,"ring_evicted":0,"dropped_samples":0,"gaps_detected":0,"flush_errors":0}}

// GET /api/v1/metrics/catalog -> 200
{"count":72}

// GET /api/v1/hosts -> 200 (Apple Silicon honest unified-memory labeling)
{"host_id":"m5","gpus":[{"device_id":"metal:0","backend":"metal","unified_memory":true,"dedicated_vram_bytes":null,"vram_missing_reason":"apple_unified_memory_shared_with_host_ram","temp_c":null,"temp_missing_reason":"restricted_on_darwin"}]}

// GET /api/v1/individuals -> 200 (exact .v4c checkpoint_count verified)
[{"host":"x299","individual_id":"v4_r2_final_cuda0_15m","checkpoint_count":2,"finite_ok":true},
 {"host":"m5","individual_id":"v4_r2_final_metal_15m","checkpoint_count":2,"finite_ok":true},
 {"host":"x299","individual_id":"v4_r2_final_cuda0_holdout_90s","checkpoint_count":1,"finite_ok":true},
 {"host":"m5","individual_id":"v4_r2_final_metal_holdout_90s","checkpoint_count":1,"finite_ok":true}]

// GET /api/v1/microscope?run_id=v4_r2_final_metal_holdout_90s&limit=2 -> 200 (federated from m5)
{"run_id":"v4_r2_final_metal_holdout_90s","host":"m5","lifetime_ms":85663,"traj_id":"1:160111","sample":{"act_id":"1:160114","context_contributors":5,"external_approx_anchor_only":true,"h_version":4,"model_version":4,"parents":["1:160110","1:153296","1:157630","1:157620"],"mod_m":[-0.0688837,0.0818309,0.0331059,0.104821,-0.061955,0.156839],"top3_anchors":[{"cos":0.970217,"idx":10,"label":"A heavy ball accelerates gently downward along a tilted wooden ramp."}]}}

// GET /api/v1/telemetry/history?run=v4_r2_final_cuda0_holdout_90s&metric=prospective_p2_cos_error,prospective_p0_cos_error&last_sec=180&bucket_sec=15 -> 200
{"downsampled":true,"total_matched":13,"returned":13,"has_more":false}

// POST /api/v1/control -> HTTP 405 | POST /api/v1/microscope -> HTTP 405
{"error":{"code":"method_not_allowed","message":"HTTP POST is not allowed; V4 observability API is strictly read-only","details":{"allowed":"GET, HEAD","method":"POST"}}}
```

**Measured observer overhead** (matched 30s `x299` `cuda:0` runs, `d2_obsoff_30s.json` vs `d2_obson_30s.json`): `batches=12,054` vs `12,524`, `items_per_sec = 18,249.2` vs `18,257.8` (**`0.05%` delta**).
