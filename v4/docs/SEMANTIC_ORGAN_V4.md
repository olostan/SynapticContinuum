# SynapticContinuum V4 — Independently Stateful Semantic Model Organ (#94)

**Status:** Implemented on branch `feat/v4-stateful-semantic-organ` from base `1111a3be41c79c6905f822d86441ff6dd2c6ff06`.

## Hardware / Runtime Status (x299, 2026-12-22)
- **Local LLM (`qwen4`):** LIVE via `llama-server.service` at `http://127.0.0.1:8080/v1` (`Qwen4-35B-A3B-UD-IQ4_XS`). Verified with real chat completions calls.
- **EmbeddingGemma-2 (`mlx-community/embeddinggemma-2-8bit`, snapshot `7505ef2f8ddef45efef6d060865f27989b3c9cec`):** **BLOCKER — runtime unavailable on x299 and lenobox.** `m5` (`192.168.86.31:22`) is currently unreachable (`No route to host`). No EG2 weights exist on `x299` or `lenobox`. Per policy:
  - Production code NEVER mocks EG2 embeddings.
  - `Qwen3-Embedding-0.6B` is NOT silently substituted into EG2 geometry (it has its own explicit `OpenAICompatEmbeddingClient` interface with `is_eg2_compatible=False` requiring a separately commissioned profile & fixture).
  - When no verified EG2 runtime is present, `V4SO/1 HELLO` reports `ready=0, encoder_available=0` and `QUERY` returns `STATUS_INCOMPATIBLE` (`3`) honestly.

## Architecture Overview
- **Zero GPU ABI changes:** `common/v4_records.hpp` is untouched. All semantic organ types and wire codecs live in host-only `world_organs/semantic_organ_protocol.hpp`.
- **Off-mutex transport:** `OrganHub` keeps its existing episodic worker thread and `mu_` intact and adds a separate bounded external transport worker (`ext_worker_`, request queue cap `8`, result inbox cap `64`, feedback outbox cap `64`). All socket I/O uses non-blocking `connect()` + `poll()` deadlines strictly outside both `mu_` and `ext_mu_`.
- **Default preserved:** `--semantic-organ-mode episodic` remains the default. Opt-in modes: `semantic`, `mixed`.
- **Two-phase commit & non-OK safety:** External `SemanticReplyBundle` (`1 primary + <=3 related`) converts explicitly via `map_semantic_status_to_native()` (no `reinterpret_cast`). Non-OK (`TIMEOUT`, `REFUSED`, `INCOMPATIBLE`, `BUSY`, `ERROR_UNKNOWN`) releases the waiter cleanly without publishing a zero-vector occurrence. On `OK`, a fresh `GroupId` groups all published members (`role=RECALLED`, `member_role=QUERY_RESULT`, `shared_provenance=1`, `primary_parent=req_fd.head_act_id`).

## V4SO/1 Wire Protocol
Frame header (12 bytes, little-endian): `magic="V4SO"` (4B), `version=1` (`u16`), `kind` (`u16`: 1=QUERY, 2=RESPONSE, 3=FEEDBACK, 4=ACK, 5=HELLO), `payload_bytes` (`u32`, cap `65536`).
- All integers little-endian, IDs `(u64 ns_epoch, u64 local_seq)`, strings `u16`-prefixed UTF-8 (`<=128B`), floats finite IEEE `f32`.
- Response strictly echoes lineage, `intent_id`, `wait_generation`, `geom_key`, `profile_fingerprint`, and `max_public_release_seq <= as_of_public_release_seq`.
- Loopback-only binding and client endpoint validation (`127.0.0.1`, `[::1]`, `localhost`).

## Shared Encoder Contract (`tools/semantic_common/eg2_encoder.py`)
- Exact refactored MLX EmbeddingGemma-2 forward pass from `tools/extract_v4_world_eg2.py` (lazy MLX/tokenizers import so Linux hosts can import and verify fixtures).
- `EmbeddingProfile` with canonical SHA-256 `.fingerprint()` and `.to_geometry_key_dict()`.
- `project_768_to_256(vec)` matches `common/v4_geometry.hpp` (first 256 Matryoshka dims + L2 normalize).
- `load_fixture_bin(path)` (supports raw legacy & `V4WG` header), `verify_fixture_manifest(bin, manifest)`, and `verify_encoder_against_fixture(...)`.

## `organ_events.jsonl` Schema=1
Emitted off the hot path by `OrganEventsLogger` (queue cap 256, default 32 MiB cap across `.jsonl` + `.jsonl.1`..`.jsonl.3`). All IDs & `wait_generation` are exact strings. `resume` is emitted **only** after confirmed publication + `commit_resumed_wait`. `diagnostic_text` is opt-in only via `--organ-events-diagnostic-text`.

Example record:
```json
{"schema":1,"event_id":"ev:1","wall_epoch_ms":1797943800123,"lifetime_ms":1250,"host":"x299","run_id":"ind_demo","lineage_id":"v4_main","intent_id":"1:42","wait_generation":"1","phase":"resume","capability":"semantic_external","traj_id":"1:10","source_act_id":"1:25","result_act_ids":["1:31","1:32"],"group_id":"1:5","status":"OK","latency_ms":142.50,"model_profile_fingerprint":"<sha256>","state_revision":"7","provenance":"derived_shared","reason":"committed_and_resumed","diagnostic_text":null}
```

## Operator Guide (When `m5` Is Online)
1. On `m5`, import versioned reference corpus into a per-lineage SQLite DB:
   ```bash
   python3 tools/semantic_organ/cli.py import-corpus \
     --db ~/v4_scratch/organ/parent.sqlite --lineage-id v4_main \
     --input tools/semantic_organ/data/reference_corpus_v1.jsonl
   ```
2. Start loopback-only organ service on `m5` (pointing `--llm-url` at local/tunneled OpenAI-compatible server):
   ```bash
   python3 tools/semantic_organ/cli.py serve \
     --host 127.0.0.1 --port 18741 \
     --db ~/v4_scratch/organ/parent.sqlite --lineage-id v4_main \
     --verify-fixture ~/v4_scratch/fixtures/v4_world_eg2.bin \
     --verify-manifest configs/v4_world_eg2_manifest.json
   ```
3. From `x299`, forward port `18741` over SSH (never expose inference publicly):
   ```bash
   ssh -N -L 18741:127.0.0.1:18741 m5
   ```
4. Launch V4 individual with semantic organ enabled:
   ```bash
   ./continuum_v4_run --backend cpu --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
     --manifest /mnt/work/v4_scratch/fixtures/eg2_manifest.json \
     --semantic-organ-endpoint 127.0.0.1:18741 --semantic-organ-mode semantic \
     --semantic-organ-timeout-sec 30 --individual-dir /mnt/work/v4_scratch/run1 --duration-sec 120
   ```
5. Fork organ state cleanly via SQLite online backup:
   ```bash
   python3 tools/semantic_organ/cli.py fork-state \
     --src-db ~/v4_scratch/organ/parent.sqlite --src-lineage v4_main \
     --dst-db ~/v4_scratch/organ/child.sqlite --dst-lineage v4_child
   ```

## CLI Flags Added
- `--semantic-organ-endpoint HOST:PORT` (loopback only)
- `--semantic-organ-mode episodic|semantic|mixed` (default: `episodic`)
- `--semantic-organ-timeout-sec SEC` (default: `30`, clamped `1..120`)
- `--semantic-profile-fingerprint HEX`
- `--organ-events-max-mb M` (default: `32`)
- `--organ-events-diagnostic-text` (opt-in only)

## Remaining Limitations
- End-to-end live EG2 text encoding + native semantic resume with real EG2 vectors awaits `m5` availability (or an owner-authorized alternative embedding model with its own commissioned fixture).
- `organ_events.jsonl` does not expose raw prompts or secrets.
