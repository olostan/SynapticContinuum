# EXP-0012 SO-18 Decision Log (Rolling Decision DAG)

- **Campaign:** SO-18 — Continuum Vivarium: Persistent Developmental Lifetimes & Scientifically Safe Integration
- **Charter:** GitHub Issue [#82](https://github.com/olostan/SynapticContinuum/issues/82)
- **Base Verified `main`:** `f1e38e6610a5c5222b5bfb9937d1baab28d6f393`
- **Branch:** `experiment/exp-0012-so18-continuum-vivarium`
- **Launch Timestamp:** `2026-12-14T03:32:06-08:00` (PST)
- **Operating Envelope:** 12–16 hours (`15:32–19:32 PST`); hard stop `2026-12-14T19:32:00-08:00`; closeout/verification window reserved from `<= 18:00 PST`.
- **Fresh Seed Bands (verified collision-free across SO-14..SO-17):**
  - Discovery: `228xxx` / `229xxx`
  - Sealed Confirmation: `128xxx` / `129xxx`
- **Inherited Gate State (zero premature promotions):** `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`.

---

## Decision DAG

### D001 — Phase 0 Fleet & Inheritance Audit Synthesis (`2026-12-14 03:36 PST`)
- **Parent Evidence:** Fleet Health Packet (M5 Pro, x299, Lenobox, Gamian); Candidate Substrate Compatibility Map (SO-09..SO-17 source audit); SO-17 raw `.jsonl` SHA-256 verification.
- **Alternatives Considered:**
  1. Treat `SO-17 Track 4` (`PACKET_CARRIED`) directly as the overnight reference organism. *Rejected:* episodic (`reset_stream_state()` per episode), host `PathState` routing, `6/35` 2-slot FIFO reversal bug, supervised BPTT.
  2. Build a single brand-new "unified" substrate combining all SO-12..SO-17 mechanisms before launching lifetimes. *Rejected:* violates §3 nonlinear safety discipline and risks spending half the campaign on unverified integration.
  3. Select two genuinely distinct, already-continuous C++20 substrates as preserved reference lineages (`ReciprocalContinuum` from SO-12 and `ExpressiveContinuumV2` from SO-17 T1A), wrap them in a minimal architecture-independent vivarium contract, qualify them at long horizons (`T=60k -> 500k+`), and launch parallel overnight cohorts early while developing a clean reset-free continuous activation-carried history substrate (`SO18_CONTINUOUS_PACKET`) in parallel. **SELECTED.**
- **Rationale:** Preserves architectural diversity (heterogeneous-timescale reciprocal E/I sheets + STC vs factorized `R_comm` + efference consequence prediction), respects nonlinear sensitivity by leaving reference laws untouched, closes SO-12's same-process partial-diff and SO-17's CLI/parity gaps, and guarantees early start of actual 8+ hour wall-clock native trajectories.
- **Resource Lease:** M5 Pro (`<= 8` CPU cores for native cohorts + dev), x299 (`<= 12` CPU cores initially; cold garage `28°C` CPU / `26.6°C` GPUs; `llama-server.service` left intact until GPU organ stage), Lenobox (hold until DevCadence CI `make race` clears), Gamian (unallocated unless needed).
- **Stopping Criterion:** Phase 1 runtime + parity + recovery tests pass before launching overnight cohorts; any reference substrate failing long-horizon (`T >= 500k`) qualification is diagnosed rather than silently reset.

### D002 — Minimal Architecture-Independent Vivarium Contract (`2026-12-14 03:38 PST`)
- **Parent Evidence:** Charter §2, `ideas/persistent-lifetimes-and-scientifically-safe-integration.md`.
- **Alternatives Considered:**
  1. HTTP/DB service or multi-node orchestration daemon. *Rejected:* unnecessary complexity, higher observer/scheduling risk, violates §2 minimalism.
  2. File-backed atomic command queue + atomic `write+fsync+rename` binary checkpoints + sparse JSONL telemetry + lightweight stdlib Python supervisor CLI (`vivarium_ctl.py`) + deterministic `watchdog.py`. **SELECTED.**
- **Rationale:** Zero external dependencies, native C++20 processes run completely independently if controller/Neon disconnects, easy cross-host SSH invocation (M5 Pro, x299, Lenobox), trivial to verify instrumentation on/off and checkpointing on/off neutrality (`0.0` diff), and atomic crash-safe checkpoint publication with SHA-256 verification.
- **Stopping Criterion:** Pass all 6 lifecycle & recovery tests (OS-process full-byte parity, instrumentation on/off neutrality, checkpointing on/off neutrality, kill/restart, corrupt/partial checkpoint rejection, idempotent/stale command & version rejection) on disposable copies before launching overnight cohorts.

### D003 — Go Supervisor Switch & Phase 1 Qualification Findings (`2026-12-14 03:49 PST`)
- **Parent Evidence:** Owner directive (avoid Python runtime fragility across 3.11/3.12/3.14 fleet); Worker A Go `vivarium` build (`go test` PASS, `darwin/arm64` + `linux/amd64` static ELF); Worker B C++20 parity/recovery/60k qualification packet.
- **Key Findings:**
  1. **Go Supervisor & C++20 Wrappers Verified:** Both `so18_vivarium_sc12` and `so18_vivarium_rcomm` passed 100% full-state separate-OS-process byte/SHA-256 parity (`0.0` diff across 2-hop and 3-hop restores), observer neutrality (`--no-telemetry` and `--no-ckpt` `0.0` diff), and 13/13 recovery/command assertions, plus E2E `build/vivarium` lifecycle.
  2. **Negative Qualification Discovery (`SC12_RECIPROCAL_CONTINUUM` default `two_pool_protect=true`):** At `T=60,000` continuous mixed exposure, monotonic `w_dd_plast -> w_dd_mat` consolidation without `W_mat` decay locks `R_deep` into a persistent reverberatory plateau around `t ~ 2,500–3,000` (`quiet_frac=0.0067`, `last_fam_val_gap=2e-6`). Verified present in original `so12_e1_reciprocal_life --mode long50k`. **Decision:** Do NOT silently patch `sc12_reciprocal_continuum.hpp`; reject unmodified `SC12_TWO_POOL` from 8h overnight cohort, preserve as negative nonlinear-compatibility evidence, and test a versioned homeostatic `SC12_SINGLE_SCALE` / bounded-`W_mat` fork separately.
  3. **Promising Reference (`ExpressiveContinuumV2` / `so18_vivarium_rcomm`):** Healthy at `T=60,000` (`5,508.8 ticks/s` on 1 M5 Pro core, `finite_ok=true`, `45.0%` quiet, `1,794` emits = `1,432` sens + `362` quiet, bounded norms).
- **Next Actions:**
  - Qualify `so18_vivarium_rcomm` (and a versioned `SC12_v2` with bounded `W_mat` row-norm homeostasis) at `T = 500,000` ticks across `n=4` independent discovery roots (`228101..228104`), checking embedded learning/retention/reversal competence + quiet recovery before launching the 8+ hour overnight cohorts on M5 Pro and x299.
  - Launch parallel high-priority §4 investigation: build clean, reset-free, path-ID-free `so18_t4_continuous_history.cpp` (`ContinuousPacketContinuum`) with `K=4` content-addressed/salience-gated hub slots (`>=3` concurrent unequal-dwell paths), local online predictive/eligibility updates, and equal-budget controls (`NODE_LOCAL_MATCHED`, `HISTORY_DISABLED`, `HISTORY_SHUFFLED`, `ORDER_REVERSED`, `TIME_ONLY`, `GRU_MATCHED`).

### D004 — Long-Horizon Qualification Results & Launch of 9-Hour Overnight Reference Cohorts (`2026-12-14 03:56 PST`)
- **Parent Evidence:** Qualification & Fleet Deployment Packet (`T=500k` `n=4` `so18_vivarium_rcomm` `228101..228104`; `T=200k` `n=4` `SC12_v2` variant factorial `228111..228114`; `x299` `g++ 15.2` compile + `verify-parity` PASS; `lenobox` CI cleared).
- **Key Qualification Findings:**
  1. **`SC12_v2` Nonlinear Compatibility Matrix (`T=200k`, `n=4`):**
     - `default` (`two_pool_protect=true`): **FAIL 4/4** — reverberatory plateau (`d_mean_act=0.41–0.57`, `quiet_rest_frac=0.000`, `fam_val_gap/rev_val_gap ≈ 0`).
     - `bounded_wmat` (`two_pool_protect=true` + `w_dd_mat` cap `0.35f`): **PARTIAL/FAIL 4/4** — cures plateau (`quiet_rest_frac=0.63–1.00`), but monotonic consolidation in `w_in/w_sd/w_ds` still smears `R_deep` (`fam_val_gap/rev_val_gap <= 0`).
     - `single_scale` (`two_pool_protect=false`): **PASS 4/4** — stationary `weight_norm` (`~90.7`), clean quiet rest (`quiet_rest_frac=0.91–0.95`), strong `fam_val_gap` (`+0.514..+0.747`) and `rev_val_gap` (`+0.823..+1.239`).
  2. **`so18_vivarium_rcomm` (`NATIVE_R_COMM_V2`, `T=500k`, `n=4`):** **PASS 4/4** — finite, bounded norms, `quiet_frac ~ 0.451`, declining `quiet_emit_ratio` (`0.094–0.257 -> 0.042–0.123`). Open longitudinal watch item: slow upward `W_dd` norm drift (`27–32 -> 36–40` over 500k ticks) — will be tracked over 9h.
- **Decision:** Prospectively commit Phase 1 infrastructure + `configs/so18_overnight_cohorts_spec.json`, then immediately launch two parallel 9.0-hour (`32,400 s`) independent reference cohorts (lease hard stop `2026-12-14T16:30:00-08:00`, deterministic Go `watchdog` active on both hosts):
  - **Cohort A (`SC12_SINGLE_SCALE_REF`):** `4` independent roots (`128001..128004`) on `x299` (`/mnt/work/so18/vivarium_data`, 4 CPU cores of 24t, `ckpt_interval=900s`, `telemetry_interval=50000`).
  - **Cohort B (`NATIVE_R_COMM_V2_REF`):** `4` independent roots (`128011..128014`) on `M5 Pro` (`~/.local/share/synaptic-continuum/vivarium`, 4 CPU cores of 18c, `ckpt_interval=900s`, `telemetry_interval=50000`).
- **Stopping Criterion:** Safe checkpoint-and-stop at `max-wall-sec=32400` (~13:00 PST) or immediately by `watchdog` on any `finite_ok=false`, seizure/dead fault, or thermal/RAM threshold breach. Zero automatic restarts of faulted lineages.
