# Continuum V4 Developmental Observatory — Run Guide

This guide covers building, running, inspecting, and safely stopping the **read-only** React/Tailwind/Vite live Vivarium observatory, SSE stream, and REST API (`vivarium serve-api --observatory`).

## Security & Operating Contract

- **Strictly read-only (`GET`/`HEAD` only)** on all REST endpoints, SSE (`/api/v1/events`), and static observatory routes. All mutating HTTP verbs (`POST`, `PUT`, `PATCH`, `DELETE`) return `405 Method Not Allowed` with `Allow: GET, HEAD`.
- **No public write steering or unauthenticated control endpoints.** Existing `vivarium ui` (`v2_ui.go`) is untouched and **never** mounted on the V4 API listener. Use the trusted local `vivarium steer` CLI for interventions.
- **No CDN or external fonts at runtime.** All React/Recharts/React Flow assets are built offline and embedded directly into the Go binary via `//go:embed all:observatory/dist`.
- **Strict CSP:** `script-src 'self'` (no `unsafe-inline` or `unsafe-eval`), `default-src 'self'`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, no permissive CORS headers.
- **Default API-only behavior preserved:** omitting `--observatory` leaves `/` returning `404` and keeps `/api/v1/events` disabled.
- **Real data only:** missing or unavailable sensors/counters remain `null` (displayed as `—` with `missing_reason`), never coerced to `0`.

## Reproducible Build

```bash
# 1. Build frontend static assets (pinned lockfile)
cd experiments/EXP-0012-regenerative-computational-media/vivarium/observatory
npm ci
npm run typecheck
npm test
npm run build

# 2. Build & test Vivarium Go binary (embeds observatory/dist)
cd ..
go test -race ./...
go build -o /mnt/work/v4_scratch/work_c/vivarium .
```

No Node.js process is required at deployment/runtime.

## Running the Observatory

```bash
# API-only mode (default, unchanged)
./vivarium --root /path/to/vivarium_root serve-api --bind 127.0.0.1:8420

# API + embedded React observatory + SSE stream
./vivarium --root /path/to/vivarium_root serve-api \
  --observatory \
  --bind 127.0.0.1:8420 \
  --host-id x299 \
  --sample-interval-sec 2 \
  --history-hours 6 \
  --max-ring-mb 64 \
  --max-disk-mb 128 \
  --sse-max-conns 16
```

To bind for private LAN inspection from a phone/tablet, explicitly pass `--bind 0.0.0.0:8420` (do **not** expose publicly). Optional federation uses `--peers m5=http://192.168.86.31:8420,lenobox=http://...`.

## Safe Scoped Scratch Launch Helper

```bash
chmod +x experiments/EXP-0012-regenerative-computational-media/tools/run_developmental_v4.sh

# Dry-run plan check
./experiments/EXP-0012-regenerative-computational-media/tools/run_developmental_v4.sh \
  --vivarium-bin /mnt/work/v4_scratch/work_c/vivarium \
  --v4-bin /path/to/continuum_v4_run \
  --root /mnt/work/v4_scratch/my_run \
  --individual-id v4_smoke_01 \
  --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
  --manifest experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/configs/v4_world_eg2_manifest.json \
  --microscope-sec 1 \
  --microscope-max-mb 32 \
  --semantic-mode mixed \
  --semantic-endpoint 127.0.0.1:18741 \
  --semantic-timeout-sec 30 \
  --organ-events-max-mb 32 \
  --duration-sec 60 \
  --lease-sec 180 \
  --dry-run
```

> **Note on EG2 Manifest & Runtime Status:** For the 128-item `v4_world_eg2.bin` fixture (`sha256=b7a0ddcc...`), always pass `src/continuum_v4/configs/v4_world_eg2_manifest.json` (which contains all 128 `items[]` entries) rather than the 48-item `eg2_manifest.json` summary manifest. When `m5` / EG2 MLX weights (`7505ef2f8ddef45efef6d060865f27989b3c9cec`) are unreachable, the semantic organ service honestly reports `INCOMPATIBLE`/encoder-unavailable instead of mocking EG2 or mixing `Qwen3-Embedding` vectors into EG2 geometry; episodic organ interactions and Strategy 1/2 microscope interpretation run fully end-to-end on real pre-extracted EG2 fixtures.

## Reconciled V4 Native Flags

- Microscope (#93): `--microscope-interval-sec SEC`, `--microscope-max-mb MB`, `--observer-off` (strictly suppresses capture)
- Semantic organ (#94): `--semantic-organ-endpoint 127.0.0.1:18741`, `--semantic-organ-mode episodic|semantic|mixed` (default `episodic`), `--semantic-organ-timeout-sec SEC` (default `30`, max `120`), `--semantic-profile-fingerprint HEX`, `--organ-events-max-mb MB` (default `32`), `--organ-events-diagnostic-text` (opt-in only)
- Checkpoint & commit accounting: `--ckpt-burst-mb MB` (default `64`; skipped checkpoints exposed via `ckpt_skipped_count` / `ckpt_last_skip_reason`). Backend-emitted candidates (`backend_emitted_candidates`) are tracked separately from host-published native commits (`committed_occurrences == imagined_emitted + alt_emitted`), with explicit counters for `invalid_identity_discards`, `stale_async_discards`, `commit_append_failures`, `alt_cap_discards`, and `shadow_batches_skipped`.
- Companion docs: `docs/V4_SEMANTIC_MICROSCOPE_SCHEMA.md`, `src/continuum_v4/docs/SEMANTIC_ORGAN_V4.md`

## Lineage Isolation, Commissioned Geometry & Forking (`fork-state`)

Each semantic organ SQLite DB is bound strictly to **one** `lineage_id` (verified on open, query, and feedback; mismatches are rejected rather than sharing corpus or association state across parent/child lineages). Both server and client strictly require a verified commissioned geometry key and non-empty exact `profile_fingerprint` — blank fingerprints are never treated as wildcards, and foreign same-dimension geometries are rejected before replay or encoding.

To fork a live individual with isolated semantic organ state, give the child its own SQLite DB **and** its own loopback organ endpoint (never point a forked child at the parent's live DB or port):

```bash
# 1. Fork the native Vivarium individual checkpoint/lineage
./vivarium --root $ROOT fork --parent-id $ID --child-id ${ID}_fork --role fork

# 2. Fork the semantic organ SQLite DB via consistent online backup (new lineage_id)
python3 experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/tools/semantic_organ/cli.py fork-state \
  --src-db /path/to/organ/parent.sqlite --src-lineage v4_main \
  --dst-db /path/to/organ/child.sqlite  --dst-lineage v4_fork

# 3. Serve the child DB on a dedicated loopback port (e.g. 18742) with verified fixture/manifest
python3 experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/tools/semantic_organ/cli.py serve \
  --host 127.0.0.1 --port 18742 \
  --db /path/to/organ/child.sqlite --lineage-id v4_fork \
  --verify-fixture /path/to/v4_world_eg2.bin \
  --verify-manifest experiments/EXP-0012-regenerative-computational-media/src/continuum_v4/configs/v4_world_eg2_manifest.json \
  --llm-url http://127.0.0.1:8080/v1 --model qwen3

# 4. Forward port 18742 (if organ runs on m5) and point the child V4 run at 127.0.0.1:18742
ssh -N -L 18742:127.0.0.1:18742 m5
# Note: child lineage_id is carried by the forked native checkpoint (vivarium fork);
# launch child with:
#   --ckpt-in /path/to/child_ckpt
#   --semantic-organ-endpoint 127.0.0.1:18742
#   --semantic-profile-fingerprint <commissioned_hex_fingerprint>
```

## Trusted Local CLI Commands (Verified)

```bash
# Initialize & launch
./vivarium --root $ROOT init \
  --individual-id $ID \
  --substrate-name continuum_v4 --substrate-version 4.0 \
  --binary-path $V4_BIN --backend cpu --host x299 --role experimental

./vivarium --root $ROOT launch \
  --individual-id $ID --max-wall-sec 60 --lease-sec 180 --ckpt-interval-sec 45

# Inspect / status
./vivarium --root $ROOT status --individual-id $ID --json
./vivarium --root $ROOT inspect --individual-id $ID --json

# Steer (trusted local CLI only; audit ack written to acks/)
./vivarium --root $ROOT steer \
  --individual-id $ID \
  --type ramp_law \
  --payload '{"law":"P2b","target_weight":0.5}' \
  --wait --timeout-sec 30

# Checkpoint, fork & stop
./vivarium --root $ROOT checkpoint --individual-id $ID --reason manual
./vivarium --root $ROOT fork --parent-id $ID --child-id ${ID}_fork --role fork
./vivarium --root $ROOT stop --individual-id $ID
```

## Read-Only API & SSE Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /api/v1/health` | Sampler freshness, retention ring/disk stats, peer statuses, SSE stats |
| `GET /api/v1/hosts` | Host CPU/RAM/disk/thermal/GPU snapshots (`unified_memory` never double-counted) |
| `GET /api/v1/individuals?state=all&host=&backend=` | Registered & peer individuals |
| `GET /api/v1/individuals/{id}?host=` | Individual detail (disambiguates duplicate IDs across peers) |
| `GET /api/v1/metrics/catalog` | Discovered metric definitions, units, kinds, and nullability |
| `GET /api/v1/telemetry/latest?host=&run=&metric=` | Latest sanitized samples with `stale` & `missing_reason` |
| `GET /api/v1/telemetry/history?host=&run=&metric=&last_sec=600&bucket_sec=5&limit=600` | Raw or bucketed history with cursor pagination |
| `GET /api/v1/microscope?host=&run_id=&traj_id=&act_id=&include_vectors=1&limit=120` | Retained microscope samples (v1 and additive v2) |
| `GET /api/v1/organ/events?host=&run_id=&intent_id=&phase=&status=&from=&to=&include_diagnostic=1&limit=100` | Bounded/federated `organ_events.jsonl` (schema=1) reader with `_local=1` cycle prevention |
| `GET /api/v1/events?host=&run_id=` | Shared SSE broadcaster (`snapshot`, `metrics_delta`, `microscope_sample`, `organ_event`, `health`, `gap`); bounded queue (8), max conns (16), heartbeat (15s), per-write deadline via `ResponseController` |

### Quick Verification with `curl`

```bash
curl -s http://127.0.0.1:8420/api/v1/health | jq .
curl -s http://127.0.0.1:8420/api/v1/organ/events?limit=5 | jq .
curl -N -H 'Accept: text/event-stream' http://127.0.0.1:8420/api/v1/events
```
