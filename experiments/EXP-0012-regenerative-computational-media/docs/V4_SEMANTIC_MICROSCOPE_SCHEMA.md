# V4 Semantic Microscope — JSONL v2 Schema, API & Interpreter Guide

**Issue:** #93 (`feat/v4-semantic-microscope`)  
**Base commit:** `1111a3be41c79c6905f822d86441ff6dd2c6ff06`  
**Scope:** Observation-only external scientific instrument. Never feeds back into native cognition, never accesses hidden world truth, and never claims to decode subjective thought.

---

## 1. Native C++ Capture (`runtime/microscope.{hpp,cpp}`)

- **Flags** (added in isolated block in `apps/continuum_v4_run.cpp` and `EngineConfig`):
  - `--microscope-interval-sec SEC` (default `0` = completely off, zero copy)
  - `--microscope-max-mb MB` (default `32`, total rotating cap across up to 4 files)
  - `--observer-off` (suppresses capture completely even when `--microscope-interval-sec > 0`)
- **Bounded async observer queue:** `kQueueCap = 32` records, `kMaxRecordBytes = 32 KiB` per JSONL line. Producer calls `try_capture(MicroscopeCaptureV2)` using `try_lock` and drops on full/contended without blocking the engine. Off-producer writer thread performs `top3_anchors`, JSONL formatting, size capping, and rotating append.
- **Size capping (<= 32 KiB):** Progressive drop preserving all required IDs:
  1. Complete (`primary_z`, `history[].z_256`, `alternatives[].z_256`)
  2. Drop `history[].z_256` (`history_vectors_dropped: true`, `capture_status: "partial"`)
  3. Drop `alternatives[].z_256` (`capture_status: "partial"`)
  4. Drop `primary_z` (`capture_status: "partial"`)
- **Rotation & restart continuity:** Rotates `microscope_samples.jsonl` -> `.jsonl.1` .. `.jsonl.4` bounded by `--microscope-max-mb` (default 32 MiB). On startup/restart, inspects existing files and continues `sample_id` sequence `<ns_epoch>:<seq>` above previous max. Write errors trigger 30s backoff after 5 consecutive failures.
- **Defect fixes vs V03:**
  - Rotating/seeded ready-item selection (`microscope_cursor_`) replaces always-`bi == 0`.
  - Captures both `OBSERVED_REPORT` (minimal ingress hook) and `IMAGINED` occurrences (post-append).
  - Strict self-contained JSON manifest validator checks `fixture_sha256`, `n_items`, `src_dim`, `modality`, and exact row `id == index` alignment (refuses shifted labels).
  - Distinct `material_parents` (actual `primary_parent`, `extra_parents`, `p1_contributor`) vs `context_slots` (selected recipe inputs with `discovery_route`, `rel_time_ms`, `time_known`, `role`, `score`, `priming_val`, `evidence_flags`, `public_release_seq`).
  - Actual retained `walk_own` trajectory history (`history`, up to 8 points, `history_newest_first: true`).
  - Alternatives distinguish committed occurrences (`kind: "occurrence"`, `is_committed: true`, real `act_id`/`traj_id`) from uncommitted candidates (`kind: "candidate"`).
  - `specific_evidence` linked by exact `matcher_->evidence_view()->lookup_act(om.act_id, ...)` (`null` if unavailable); `matched_obs_cos_err` is `null` when unavailable, while global error is separated into `run_global_last_matched_err`.
  - RFC-8259 JSON escaping (including control chars `< 0x20` as `\u00xx`), finite numbers (`null` for NaN/Inf), wide string IDs `"ns:seq"`.
  - Backward-compatible `top3_anchors` preserved.

---

## 2. JSONL v2 Real Examples (x299 CPU Run, `1111a3b` + `feat/v4-semantic-microscope`)

Vectors abbreviated as `"<256 floats>"` below for readability; full arrays are stored on disk and returned by `GET /api/v1/microscope?include_vectors=1`.

### Real `OBSERVED_REPORT` sample (`sample_id: "1:1"`)
```json
{
  "schema": 2,
  "sample_id": "1:1",
  "wall_epoch_ms": 1797944098819,
  "lifetime_ms": 0,
  "in_silence": false,
  "run_id": "ind",
  "lineage_id": "v4_main",
  "act_id": "1:17",
  "traj_id": "1:18",
  "group_id": "1:4",
  "role": "OBSERVED_REPORT",
  "member_role": "ENTITY",
  "depicted_hint": 1,
  "track_hint": "3",
  "geometry": {
    "space_id": "1",
    "version": 1,
    "dim": 256,
    "prompt_profile_hash": "41705e4c7cde044c",
    "model_id": "mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)",
    "snapshot_rev": "7505ef2f8ddef45efef6d060865f27989b3c9cec",
    "fixture_sha256": "b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20",
    "manifest_valid": true
  },
  "profile_id_full": "0:0",
  "profile_id": 0,
  "model_version": 0,
  "h_version": 0,
  "mod_rev": "0",
  "source_time_ms": 0,
  "time_domain": "SIM_MS",
  "source_id_hash": "8495477154381327242",
  "max_public_release_seq": "1",
  "branch_local_steps": 0,
  "parents": [],
  "material_parents": [],
  "context_contributors": 0,
  "context_slots": [],
  "history_newest_first": true,
  "history_truncated": false,
  "history": [
    {
      "act_id": "1:17",
      "group_id": "1:4",
      "role": "OBSERVED_REPORT",
      "member_role": "ENTITY",
      "depicted_hint": 1,
      "source_time_ms": null,
      "receipt_ms": 0,
      "public_release_seq": "1",
      "z_256": "<256 floats>"
    }
  ],
  "history_vectors_dropped": false,
  "primary_z": "<256 floats>",
  "has_alt": false,
  "alternatives": [],
  "specific_evidence": null,
  "matched_obs_cos_err": null,
  "run_global_last_matched_err": null,
  "mod_m": [0, 0, 0, 0, 0, 0],
  "active_law_weights": "P1_T1_C2_A3_H1a_D1_idx-on",
  "external_approx_anchor_only": true,
  "top3_anchors": [
    {"idx": 8, "row_id": 8, "cos": 1, "label": "A red ball rolls smoothly from left to right across the wooden floor.", "category": "ball_rolling", "lang": "en"},
    {"idx": 83, "row_id": 83, "cos": 0.95057, "label": "A real physical red ball rolls across the actual wooden table inside this room.", "category": "depicted_vs_live", "lang": "en"},
    {"idx": 118, "row_id": 118, "cos": 0.940242, "label": "A red ball rolls off the edge of the wooden table and falls to the floor.", "category": "multilingual", "lang": "en"}
  ],
  "capture_status": "complete",
  "capture_reason": null
}
```

### Real `IMAGINED` sample (`sample_id: "1:3"`)
```json
{
  "schema": 2,
  "sample_id": "1:3",
  "wall_epoch_ms": 1797944099821,
  "lifetime_ms": 1001,
  "in_silence": false,
  "run_id": "ind",
  "lineage_id": "v4_main",
  "act_id": "1:47",
  "traj_id": "1:38",
  "group_id": "1:5",
  "role": "IMAGINED",
  "member_role": "ENTITY",
  "depicted_hint": 0,
  "track_hint": "3",
  "geometry": {
    "space_id": "1",
    "version": 1,
    "dim": 256,
    "prompt_profile_hash": "41705e4c7cde044c",
    "model_id": "mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)",
    "snapshot_rev": "7505ef2f8ddef45efef6d060865f27989b3c9cec",
    "fixture_sha256": "b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20",
    "manifest_valid": true
  },
  "profile_id_full": "1:2",
  "profile_id": 2,
  "model_version": 0,
  "h_version": 0,
  "mod_rev": "11",
  "source_time_ms": null,
  "time_domain": "LIFETIME_MS",
  "source_id_hash": null,
  "max_public_release_seq": "5",
  "branch_local_steps": 1,
  "parents": ["1:17", "1:36", "1:33"],
  "material_parents": [
    {"act_id": "1:17", "kind": "primary"},
    {"act_id": "1:36", "kind": "extra"},
    {"act_id": "1:33", "kind": "extra"},
    {"act_id": "1:17", "kind": "p1_contributor", "score": 0.55205},
    {"act_id": "1:36", "kind": "p1_contributor", "score": 0},
    {"act_id": "1:33", "kind": "p1_contributor", "score": 0}
  ],
  "context_contributors": 6,
  "context_slots": [
    {"slot": 0, "act_id": "1:36", "window_id": null, "discovery_route": "OWN", "role": "OBSERVED_REPORT", "member_role": "MOTION", "rel_time_ms": 1000, "time_known": true, "same_track": true, "track_known": true, "is_summary": false, "score": 1, "priming_val": 0, "evidence_flags": 0, "public_release_seq": "5"},
    {"slot": 5, "act_id": "1:33", "window_id": "1:33", "discovery_route": "A1_PRIMED", "role": "OBSERVED_REPORT", "member_role": "ENTITY", "rel_time_ms": 0, "time_known": true, "same_track": false, "track_known": false, "is_summary": false, "score": 0.55442, "priming_val": 0.25, "evidence_flags": 0, "public_release_seq": "4"}
  ],
  "history_newest_first": true,
  "history_truncated": false,
  "history": "<3 retained TrajSteps, newest-first>",
  "history_vectors_dropped": false,
  "primary_z": "<256 floats>",
  "has_alt": false,
  "alternatives": [],
  "specific_evidence": null,
  "matched_obs_cos_err": null,
  "run_global_last_matched_err": null,
  "mod_m": [0, 0.010006, 0.030001, 0.034992, 0.030001, 0.020008],
  "active_law_weights": "P1_T1_C2_A3_H1a_D1_idx-on",
  "external_approx_anchor_only": true,
  "top3_anchors": [
    {"idx": 18, "row_id": 18, "cos": 0.999999, "label": "A small sphere slips off the shelf and plunges through open air.", "category": "ball_falling", "lang": "en"},
    {"idx": 22, "row_id": 22, "cos": 0.916371, "label": "A glass marble tumbles off the lip of the desk and drops quickly.", "category": "ball_falling", "lang": "en"},
    {"idx": 105, "row_id": 105, "cos": 0.916206, "label": "A falling sphere reverses direction in midair and floats back to the waiting hand.", "category": "reversed_motion", "lang": "en"}
  ],
  "capture_status": "complete",
  "capture_reason": null
}
```

---

## 3. Go Read API (`GET /api/v1/microscope`)

- **Backward compatible:** Preserves `samples[].sample` map shape.
- **Query parameters:**
  - Existing: `host`, `run_id` (`run`), `traj_id`, `from`, `to`, `limit` (default 100, max 500)
  - New: `act_id`, `lifetime_from_ms`, `lifetime_to_ms`, `include_vectors=1` (default **off** — strips `primary_z`, `history[].z_256`, `alternatives[].z_256`), `local_only=1` (cycle guard for peer fan-out)
- **Additive response fields:**
  - `samples[]`: `sample_id`, `act_id`, `role`, `interpretation_status` (`"ok" | "ambiguous" | "not_interpreted"`), `interpretation` (precomputed sidecar from `microscope_interpretations.jsonl`, keyed by `sample_id`; never invokes live inference).
  - `coverage`: `oldest_wall_epoch_ms`, `newest_wall_epoch_ms`, `oldest_lifetime_ms`, `newest_lifetime_ms`, `files_read`, `bytes_read`, `global_byte_cap` (32 MiB), `truncated_by_budget`, `partial_trailing_lines`, `corrupt_lines`, `oversize_lines`, `duplicate_sample_ids`, `cache_hit`, `sidecar_loaded`, `sidecar_count`.
- **File enumeration & safety:** Exact bounded rotation names (`microscope_samples.jsonl`, `.1`..`.16`, plus legacy `microscope_*.jsonl`), excludes `microscope_interpretations.jsonl`, 32 MiB global scan cap, 2s scan deadline, 1.2s per-peer deadline, `local_only=1` prevents peer recursion, all filters forwarded to peers. Cached per `(indDir, file name/size/mtime signature)` in bounded LRU (32 entries).

---

## 4. Python Interpreter (`src/continuum_v4/tools/semantic_microscope/`)

Imports shared encoder primitives from `tools/semantic_common/eg2_encoder.py` when present on the integrated branch, and validates EG2 fixture SHA-256 + row IDs standalone when run on this branch.

### Strategies
1. **`nearest_anchors_cosine`** — exact cosine top-k against validated typed anchors with `top1_top2_margin` and leave-one-out category-calibrated ambiguity thresholds. On the real 128-item, 15-category EG2 256D fixture (`chance = 0.0667`), leave-one-out top-1 category accuracy is **`0.3984` (~6× chance)**, with `min_cosine = 0.86486`, `median_same_vs_diff_margin = -0.00781`, and `ambiguity_margin = 0.005` — confirming calibrated ambiguity reporting is essential.
2. **`ordered_window_beam`** — bounded beam alignment (`beam_width=4`, `<=8` points, `<=5` candidates/step) over oldest-to-newest retained trajectory steps, combining cosine sum with relational compatibility bonuses (group co-occurrence / advancing time / observed-to-imagined continuity) only when actual metadata exists. Distinguishes same-endpoint / different-history windows both in beam output and in cache key (`history_signature_sha256`).
3. **`llm_candidate_rerank` (optional)** — loopback-only local OpenAI-compatible candidate generation (`<=8` candidates) + verified EG2 encoding + cosine rerank (Vec2Text-inspired search, never claimed as direct inversion). Explicitly returns `encoder_unavailable` when no commissioned EG2 runtime (`m5` MLX) is reachable and `geometry_mismatch` for foreign profiles.

### CLI Examples
```bash
PY=/mnt/work/sc13_venv/.venv/bin/python
cd experiments/EXP-0012-regenerative-computational-media/src/continuum_v4

PYTHONPATH=tools $PY -m semantic_microscope.cli verify-fixture \
  --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
  --manifest configs/v4_world_eg2_manifest.json

PYTHONPATH=tools $PY -m semantic_microscope.cli interpret-file \
  --input /mnt/work/v4_scratch/work_a/ind/microscope_samples.jsonl \
  --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
  --manifest configs/v4_world_eg2_manifest.json \
  --out /mnt/work/v4_scratch/work_a/ind/microscope_interpretations.jsonl \
  --cache-db /mnt/work/v4_scratch/work_a/interp_cache.sqlite

PYTHONPATH=tools $PY -m semantic_microscope.cli interpret-api \
  --api-url http://127.0.0.1:18751 --run-id ind \
  --fixture /mnt/work/v4_scratch/fixtures/v4_world_eg2.bin \
  --manifest configs/v4_world_eg2_manifest.json \
  --out /mnt/work/v4_scratch/work_a/ind/microscope_interpretations.jsonl
```

### Real Sidecar Example (`sample_id: "1:3"`, abridged)
- `strategy`: `"nearest_anchors_cosine+ordered_window_beam"`
- `top_category`: `"ball_falling"`, `top1_cosine`: `1.0`, `top1_top2_margin`: `0.083629`, `ambiguous`: `false`
- `window_beam.hypotheses[0]`: `category_sequence: ["ball_rolling", "ball_falling", "ball_falling"]`, `row_id_sequence: [8, 18, 18]`, `total_score: 3.04`, `beam_margin_top1_top2: 0.049427`, `relation_notes: ["start", "none", "same_group_same_episode+obs_to_imagined_episode_link"]`

---

## 5. Known Limitations & Blockers
- **EG2 live text encoding blocker:** `m5` (`192.168.86.31:22`) was unreachable during preflight, and no EmbeddingGemma-2 snapshot (`7505ef2f8ddef45efef6d060865f27989b3c9cec`) / MLX runtime exists on `x299` or `lenobox`. Per charter, EG2 is NOT mocked and `Qwen3-Embedding` is NOT substituted into EG2 geometry. Strategies 1 & 2 work end-to-end against real pre-extracted EG2 fixtures; Strategy 3 (`llm_candidate_rerank`) honestly reports `encoder_unavailable` until a commissioned EG2 encoder is reachable.
- **Note on `continuum_engine.cpp` pre-existing duplicate increment:** While adding the ingress observer hook, a pre-existing duplicate `metrics_.observed_ingested += 1ULL;` was observed in `ingest_world_packets()`; left untouched as outside Issue #93 scope.
- **`TrajStep::source_time_ms == 0`:** `TrajStep` does not store a separate `source_time_known` bit, so the microscope conservatively reports `history[].source_time_ms: null` when `hs.source_time_ms == 0` rather than fabricating knowledge; top-level `OBSERVED_REPORT` records preserve `source_time_ms: 0` directly from `ObservationPacket`.
- **Single-run scope note:** In the initial 60s CPU run, `alt_emitted` was `0` and `specific_evidence` had `0` exact `act_id` matches (`alternatives: []`, `specific_evidence: null`). In the paired 30s ON run, `sample_id: "1:50"` (`act_id: "1:125018"`) captured a real uncommitted alternative (`kind: "candidate"`, `is_committed: false`, `act_id: null`, `traj_id: null`, `cand_index: 0`, `score: 0.55902`).

---

## 6. Verification Measurements (x299 CPU)
- **Observer-off check (`--microscope-interval-sec 1 --observer-off --duration-sec 5`):** output dir completely empty (0 files created).
- **Paired 30s overhead check (CPU backend, real EG2 fixture + manifest):**
  - `OFF (interval=0)`: `tick=17460`, `batches=8490`, `imagined_emitted=65246`, `alt_emitted=46`, `window_items_per_sec=1038.96`, `last_batch_ms=0.190 ms`, `prep_ms=28.42 ms`
  - `ON (interval=1s, 943.7 KiB, 55 samples: 26 OBSERVED_REPORT / 29 IMAGINED)`: `tick=15760`, `batches=7788`, `imagined_emitted=65419` (+0.3%), `alt_emitted=44`, `window_items_per_sec=1017.89` (-2.0%), `last_batch_ms=0.185 ms`, `prep_ms=28.75 ms` (+1.2%)
- **60s real capture:** 107 complete records (48 `OBSERVED_REPORT`, 59 `IMAGINED`, 79 distinct `traj_id`, 107 distinct `act_id`, `6831..29211` bytes/line, `manifest_valid=true` on all 107, `history` len 1..8 avg 4.77, `context_slots` len 0..12 avg 6.03), 107 interpreted sidecar records, verified live via `GET /api/v1/microscope` on `127.0.0.1:18751` with `corrupt_lines=0`, `partial_trailing_lines=0`, `oversize_lines=0`, `duplicate_sample_ids=0`.
