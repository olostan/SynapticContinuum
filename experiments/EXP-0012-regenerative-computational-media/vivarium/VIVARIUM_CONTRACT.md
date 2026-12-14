# Vivarium Contract (`v1.0`) — Persistent Developmental Runtime Protocol

Architecture-independent, zero-dependency, file-backed lifecycle specification for persistent developmental individuals in `EXP-0012` (SO-18+).

## 1. Design Principles

1. **Substrate-Owned Dynamics:** The native binary owns its state, update laws, plasticity, RNG, and internal time. The Vivarium supervisor CLI (`vivarium`) and safety watchdog (`vivarium watchdog`) never mutate internal weights or activations directly.
2. **Observer-Neutral & Detached:** Native processes run detached (`setsid` / `nohup` semantics) and continue running if the controller, SSH session, or agent disconnects.
3. **Atomic Durability:** Every JSON metadata file, command, ack, status snapshot, and binary checkpoint is published via `<path>.tmp.<pid>` -> `fsync` -> `rename`. Readers ignore `*.tmp*`.
4. **No Large Blobs in Git:** All runtime state lives under a durable local directory (never `/tmp`, never inside the git working tree). Only compact exported lineage manifests (`lifetime_registry_manifest.json`) are repo-committable.

---

## 2. Durable Local Directory Layout

Default root: `~/.local/share/synaptic-continuum/vivarium` (override via `--root` or `VIVARIUM_ROOT`).

```text
<VIVARIUM_ROOT>/
├── lifetime_registry.json
├── watchdog_audit.jsonl
└── <individual_id>/
    ├── meta.json                  # Immutable lineage & build metadata
    ├── status.json                # Atomic live process & lease status
    ├── telemetry.jsonl            # Sparse append-only snapshots
    ├── runtime.log                # Detached stdout/stderr log
    ├── cmd_seq.json               # Controller monotonic command seq counter
    ├── commands/                  # Bounded queue (max 64 pending *.cmd.json)
    │   └── 000001_<cmd_id>.cmd.json
    ├── acks/                      # Processed acknowledgements
    │   └── <cmd_id>.ack.json
    └── checkpoints/               # Atomic binary checkpoints + manifests
        ├── ckpt_000001_t0.bin
        ├── ckpt_000001_t0.manifest.json
        └── latest.json
```

`individual_id` must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`.

---

## 3. Exact Native Binary CLI Contract

Every compliant native runtime binary **MUST** accept all of the following flags:

| Flag | Type | Description |
| :--- | :--- | :--- |
| `--individual-dir <dir>` | path | Individual directory (`<VIVARIUM_ROOT>/<individual_id>`). |
| `--seed <u64>` | uint64 | Initial PRNG seed. Ignored for PRNG initialization if `--resume-ckpt` restores saved RNG state. |
| `--mode <mode>` | enum | One of `run`, `qualify`, `verify-parity`. |
| `--telemetry-interval <N>` | uint64 | Append one JSONL row to `telemetry.jsonl` every `N` ticks (`N >= 1`). |
| `--ckpt-interval-sec <S>` | float | Write periodic checkpoint every `S` wall-clock seconds (`0` disables periodic checkpoints). |
| `--max-ticks <T>` | uint64 | Stop cleanly at `tick >= T` (`0` = unlimited). |
| `--max-wall-sec <W>` | float | Stop cleanly once elapsed wall/compute budget `W` seconds is reached (`0` = unlimited). |
| `--resume-ckpt <path>` | path | Path to `.bin` checkpoint to restore from; must verify sibling `.manifest.json` `bin_sha256` before loading. |
| `--no-telemetry` | flag | Suppress all writes to `telemetry.jsonl` (for instrumentation on/off neutrality tests). |
| `--no-ckpt` | flag | Suppress all writes to `checkpoints/` (for checkpointing on/off neutrality tests). |

### Mode Semantics
- `run`: Persistent execution loop. Polls `commands/`, emits `acks/`, updates `status.json`, appends `telemetry.jsonl` (unless `--no-telemetry`), writes `checkpoints/` (unless `--no-ckpt`).
- `qualify`: Bounded finite/stability/recovery self-qualification check; exits `0` on pass, non-zero on failure.
- `verify-parity`: Separate-process or internal full-state checkpoint/resume parity verification (`0.0` max diff across all serialized matrices, buffers, queues, and RNG state); exits `0` on exact parity, non-zero otherwise.

### Exit & Fault Semantics
- On clean stop (`stop` command, `max_ticks`, `max_wall_sec`, or `SIGTERM`): write final checkpoint (unless `--no-ckpt` or already faulted), update `status.json` to `state: "stopped"` with `exit_reason`, and exit `0`.
- On non-finite state (`NaN` / `Inf`) or corrupt resume checkpoint: **do not** emit a corrupt checkpoint as `latest.json`, update `status.json` to `state: "faulted"` (`finite_ok: false`, `exit_reason`), and exit non-zero.
- On `VIVARIUM_LEASE_UNTIL_UTC` env var (set by `vivarium launch`): native binary should preserve that ISO-8601 UTC timestamp in `status.json["lease_until_utc"]` (or preserve existing `status.json["lease_until_utc"]` if present).

---

## 4. File Schemas (`schema_version: "1.0"`)

### 4.1 `meta.json` (Immutable)
Written once by `vivarium init` or `vivarium fork`. Never modified after creation.

```json
{
  "schema_version": "1.0",
  "individual_id": "ref_rec_r01",
  "root_id": "ref_rec_r01",
  "parent_individual_id": null,
  "parent_ckpt_id": null,
  "parent_ckpt_sha256": null,
  "substrate_name": "ReciprocalContinuum",
  "substrate_version": "so12-ref-v1",
  "binary_path": "/abs/path/to/binary",
  "binary_sha256": "64-hex-chars",
  "config_sha256": "64-hex-chars",
  "backend": "cpu",
  "dtype": "f64",
  "compiler": "clang++ 16.0.0",
  "host": "mac.lan",
  "created_utc": "2026-12-14T11:40:00Z",
  "seed": 228001,
  "role": "reference"
}
```
Allowed `role` values: `"reference"`, `"experimental"`, `"fork"`.

### 4.2 `commands/<seq_6>_<cmd_id>.cmd.json` (Bounded Queue: Max 64 Pending)
Enqueued atomically by `vivarium steer` / `vivarium checkpoint` / `vivarium stop` / `vivarium watchdog`. Max 64 pending `*.cmd.json` files allowed in `commands/`.

```json
{
  "schema_version": "1.0",
  "cmd_id": "cmd-000001-a1b2c3d4",
  "seq": 1,
  "type": "steer_env",
  "issued_utc": "2026-12-14T11:45:00Z",
  "ttl_sec": 300,
  "payload": {}
}
```
Allowed `type` values:
- `"checkpoint"` — write consistent checkpoint immediately; optional payload `{"milestone": bool, "reason": str}`.
- `"stop"` — graceful checkpoint-and-stop; optional payload `{"checkpoint": bool, "reason": str}`.
- `"steer_env"` — bounded external environment / input regime parameter change.
- `"attach_organ"` — attach auxiliary organ interface (payload specifies organ id/version/params).
- `"detach_organ"` — detach auxiliary organ interface.
- `"inject_probe"` — inject controlled diagnostic probe stimulus.
- `"noop"` — liveness / round-trip ack test without perturbing dynamics.

**Binary Processing Rules:**
1. Scan `commands/*.cmd.json` sorted lexicographically (ignore `*.tmp*`).
2. If `acks/<cmd_id>.ack.json` already exists (or `seq` already seen in duplicate check), write/keep `rejected_duplicate` (or skip) and unlink the `.cmd.json`.
3. If `ttl_sec > 0` and `now_utc > issued_utc + ttl_sec`, write ack with `status: "rejected_stale"` and unlink `.cmd.json`.
4. If `schema_version != "1.0"` or `type` unsupported by this substrate, write ack with `status: "rejected_unsupported"` and unlink `.cmd.json`.
5. Otherwise apply atomically at tick boundary, write `acks/<cmd_id>.ack.json` atomically FIRST, then unlink `commands/<file>.cmd.json`.

### 4.3 `acks/<cmd_id>.ack.json`
```json
{
  "schema_version": "1.0",
  "cmd_id": "cmd-000001-a1b2c3d4",
  "seq": 1,
  "type": "checkpoint",
  "applied_tick": 12000,
  "applied_utc": "2026-12-14T11:45:01Z",
  "status": "applied",
  "detail": "ckpt_000003_t12000"
}
```
Allowed `status` values:
`"applied"`, `"rejected_stale"`, `"rejected_duplicate"`, `"rejected_unsupported"`, `"error"`.

### 4.4 `checkpoints/`
Filenames:
- Binary blob: `ckpt_<seq_6>_t<tick>.bin` (e.g., `ckpt_000003_t12000.bin`; `<seq_6>` is `%06llu`, `<ckpt_id>` is `ckpt_<seq_6>_t<tick>`).
- Manifest: `ckpt_<seq_6>_t<tick>.manifest.json`.
- Pointer: `latest.json`.

**Atomic Write Order (MUST follow in order):**
1. Write `ckpt_<seq_6>_t<tick>.bin.tmp` -> `fsync` -> `rename` to `ckpt_<seq_6>_t<tick>.bin`.
2. Compute SHA-256 of `.bin` on disk (or streamed bytes).
3. Write `ckpt_<seq_6>_t<tick>.manifest.json.tmp` -> `fsync` -> `rename` to `ckpt_<seq_6>_t<tick>.manifest.json`.
4. Write `latest.json.tmp` -> `fsync` -> `rename` to `latest.json`.
5. Enforce retention policy: keep genesis (`is_genesis: true`), all milestones (`is_milestone: true`), and the most recent `N` (default `5`) checkpoints; delete older unpinned `.bin` + `.manifest.json` pairs only after step 4 completes.

**Manifest Schema (`ckpt_<seq_6>_t<tick>.manifest.json`):**
```json
{
  "schema_version": "1.0",
  "ckpt_id": "ckpt_000003_t12000",
  "seq": 3,
  "tick": 12000,
  "individual_id": "ref_rec_r01",
  "root_id": "ref_rec_r01",
  "bin_filename": "ckpt_000003_t12000.bin",
  "bin_sha256": "64-hex-chars",
  "bin_bytes": 1048576,
  "created_utc": "2026-12-14T11:45:01Z",
  "active_compute_sec": 4.812,
  "wall_elapsed_sec": 12.504,
  "experiential_events": 1200,
  "substrate_name": "ReciprocalContinuum",
  "substrate_version": "so12-ref-v1",
  "dtype": "f64",
  "backend": "cpu",
  "seed": 228001,
  "rng_state_sha256": "64-hex-chars",
  "is_genesis": false,
  "is_milestone": false,
  "reason": "command"
}
```

**`latest.json` Schema:**
```json
{
  "schema_version": "1.0",
  "ckpt_id": "ckpt_000003_t12000",
  "seq": 3,
  "tick": 12000,
  "bin_filename": "ckpt_000003_t12000.bin",
  "manifest_filename": "ckpt_000003_t12000.manifest.json",
  "bin_sha256": "64-hex-chars",
  "updated_utc": "2026-12-14T11:45:01Z"
}
```

**Fail-Closed Resume Rule:**
When loading `--resume-ckpt <path>`, the native binary MUST locate its `.manifest.json`, verify `bin_sha256` and `bin_bytes` against `<path>` BEFORE mutating/running state, and verify internal binary magic/version/checksum. Any mismatch MUST exit non-zero and mark `status.json` `state: "faulted"`.

### 4.5 `telemetry.jsonl` (Sparse Append-Only)
Appended only every `--telemetry-interval` ticks (suppressed when `--no-telemetry` is set). Each line is one JSON object:

```json
{
  "wall_utc": "2026-12-14T11:45:00Z",
  "active_compute_sec": 4.801,
  "wall_elapsed_sec": 12.400,
  "paused_sec": 0.0,
  "tick": 12000,
  "experiential_events": 1200,
  "quiet_frac": 0.42,
  "mean_act": 0.0312,
  "max_abs_act": 0.841,
  "finite_ok": true,
  "weight_norm": 18.42,
  "mod_summary": {"mean": 0.12, "max": 0.45},
  "pending_cmds": 0,
  "last_ckpt_id": "ckpt_000002_t10000"
}
```

### 4.6 `status.json` (Atomic Live Status)
Updated atomically at launch, periodically (heartbeat), on pause/resume, and on exit/fault.

```json
{
  "schema_version": "1.0",
  "individual_id": "ref_rec_r01",
  "pid": 48120,
  "host": "mac.lan",
  "state": "running",
  "lease_until_utc": "2026-12-15T03:00:00Z",
  "last_heartbeat_utc": "2026-12-14T11:45:05Z",
  "tick": 12000,
  "finite_ok": true,
  "last_ckpt_id": "ckpt_000003_t12000",
  "exit_reason": null
}
```
Allowed `state` values: `"running"`, `"paused"`, `"stopped"`, `"faulted"`.

---

## 5. Post-Seal Safety Addendum (2026-12-14)

1. **Direct-CLI Destructive Mode Hazard (`fs::remove_all`):**
   Frozen C++20 runtime helper `src/so18_vivarium_common.hpp` (`sha256:45254f1e3bbbdf5d2b82c2fe53f09874b27bbb5b59703bba1f750524c3bd574d`) calls `std::filesystem::remove_all(base_dir)` inside `run_verify_parity_common` (L1195, `remove_all` at L1204) and `run_test_recovery_common` (L1325, `remove_all` at L1334) whenever invoked directly via CLI (`--mode verify-parity` or `--mode test-recovery`). Direct diagnostic CLI runs **MUST ONLY** target an empty temporary scratch directory (or omit `--individual-dir` so an isolated temp directory is generated), **NEVER** a durable individual root or live `VIVARIUM_ROOT`.
2. **Supervisor Fail-Closed Guard (`vivarium launch`):**
   Post-seal `vivarium launch` (`vivarium/commands.go`) refuses `--mode verify-parity`, `--mode test-recovery`, and any mode other than `run` or `qualify` when targeting a registered individual directory (or any directory containing `meta.json` or `checkpoints/`), failing closed before modifying state or spawning the native binary.
3. **Bounded RAM-First Logging & Periodic Durable Checkpoints:**
   Future RAM-first runtime telemetry/event logging should buffer into bounded in-memory ring buffers rather than unbounded heap growth, while retaining periodic durable atomic checkpoints (`checkpoints/`). Signal handlers (`SIGTERM`/`SIGINT`) cannot guarantee crash recovery on power loss, `SIGKILL`, or hard faults, so periodic durable checkpointing remains mandatory for preserved individuals.
