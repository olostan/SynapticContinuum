# Campaign 18 Phase II — Persistent Evolvable Vivarium & Seven-Day Living Individual Proposal

**Status:** **PROPOSAL ONLY — AWAITING OWNER AUTHORIZATION**  
**Prepared by:** Autonomous Scientific Co-Investigator (Gemini Neon)  
**Date:** 2027-01-01  
**Governing Charter:** [Issue #143](https://github.com/olostan/SynapticContinuum/issues/143), [PI Continuation Charter](https://github.com/olostan/SynapticContinuum/issues/143#issuecomment-8300632086), and [Owner Vivarium Clarification](https://github.com/olostan/SynapticContinuum/issues/143#issuecomment-8300839481).  
**Boundary:** No 7-day run has been launched. No compute authorization has been extended. No self-merge or V5 promotion.

---

## 1. Scientific Purpose: A Persistent, Observable, Experimentally Evolvable Vivarium

Per Valentyn's clarification ([comment 8300839481](https://github.com/olostan/SynapticContinuum/issues/143#issuecomment-8300839481)), the 7-day (168-hour) window is **not** an unattended endurance benchmark that runs blindly and discards its individual. It is the **foundational 168-hour observation and developmental window** of a persistent, non-intrusively observable vivarium in which:

1. **A durable individual (`Continuum-G v4`)** lives continuously across natural environmental regimes (novelty waves, routine repetition, quiet intervals, delayed disambiguating conflicts, and unannounced structural shifts) using **zero host phase controllers** — receiving only raw `(x, y)` observations via `observe(x, y)` and evolving endogenously via continuous-time event-driven reactions (`Gillespie` propensity $\Lambda_t$).
2. **Researchers observe without steering:** Event-derived telemetry exposes active pool composition, compact continuation recipes, emergent rendezvous centers, reciprocal modulation $M_t$, operator lineage, epistemic status counts, and resource usage — **strictly read-only**, never injecting hidden ticks, stimuli, or investigator probes into the primary's trajectory.
3. **Causal sibling forks test hypotheses cleanly:** Whenever longitudinal telemetry reveals a scientific surprise (e.g., an unexpected modulation shift, a stagnant continuation family, or a candidate mathematical law improvement), researchers **clone a validated snapshot** of the primary and run matched-information sibling experiments (`Original-v4` vs `Candidate-v4+` vs `Shuffled/Frozen Control`) off to the side.
4. **Substrate improvements preserve the individual (no forced newborns):** As experimentally demonstrated in **Wave 8B** (`cg_v4_migration_study.json`, `n=32`: `32/32` exact pre-upgrade rollback, `32/32` grounded memory & operator preservation, `0/32` spurious post-migration false wakes after refractory unit rescaling, and `8.96×` prospective improvement on upgraded depth-3 continuations), candidate substrate upgrades are validated on cloned siblings first, then applied atomically to the primary at its **current** state during local quiescence — with pre-upgrade snapshots, rollback verification, and an immutable `MigrationRecord` ledger. **Sibling memories are never spliced back into the primary.**

---

## 2. Host Selection & Explicit Resource Envelope

### Target Host: `lenobox` (CPU-only, Zero Exclusive GPU Reservation)
Verified live on `lenobox` (`2027-01-01`):
- **Hardware:** AMD Ryzen 5 PRO (`12` threads, `x86_64`), `30 GiB` RAM (`28 GiB` free), `440 GiB` free disk on `/`, `19d 10h` uptime, load average `0.00`.
- **Why `lenobox` CPU instead of `x299` GPUs?**
  - Wave 8C single-individual scaling (`docs/campaign18_p2_evidence/cg_v4_scaling_bench.json`) measured ONE living `Continuum-G v4` individual directly on `lenobox`:
    - **Tier 1** (`4 ops, 32 imag, 64 recipes, 32 rdv`): `51.5 KB` RAM, `18.1 µs/reaction` (`52,267 useful constructions/s`), `5.8 µs/observe`, `0.19 µs/dormant check`.
    - **Tier 2** (`16 ops, 64 imag, 128 recipes, 64 rdv`): `119.5 KB` RAM, `60.5 µs/reaction` (`16,494 useful constructions/s`), `9.0 µs/observe`, `1.14 µs/dormant check`.
    - **Tier 3** (`32 ops, 128 imag, 256 recipes, 128 rdv`): `242.1 KB` RAM, `287.7 µs/reaction` (`3,476 useful constructions/s`), `14.9 µs/observe`, `4.10 µs/dormant check`.
  - A persistent 7-day individual needs **0 exclusive GPU leases**, leaving `x299 gpu0` (RTX 3080 Ti) and `x299 gpu1` (RTX 5060 Ti) completely free for parallel sibling sweeps or other campaigns.

### Hard Resource Caps (Enforced via `systemd` / `ulimit` + In-Process Guards)
| Resource | Proposed Hard Cap | Expected Steady-State (Tier 3) | Enforcement |
|---|---|---|---|
| **Wall Duration** | `168.0 h` (7 days) | `168.0 h` | Supervisor watchdog + clean checkpoint exit |
| **CPU Allocation** | `1` core (`CPUQuota=100%`, `nice +10`) | `< 2%` during quiet; `< 35%` during active bursts | `systemd-run --user` / `cpulimit` |
| **Resident RAM** | `512 MiB` hard ceiling | `< 5 MiB` (individual core ~`250 KB` + buffers) | `MemoryMax=512M` + bounded pool/recipe/rdv caps |
| **Disk Storage** | `2.0 GiB` total across logs + snapshots | `~45 MiB` (event-derived JSONL + hourly rotating snapshots) | Ring-buffered snapshot retention (keep all milestone snapshots + last 24 hourly + pre-upgrade snapshots) |
| **GPU Lease** | `0 min` (CPU-only primary) | `0 min` | No `rlease` required on `lenobox` |

---

## 3. Minimal Vivarium Architecture (Simple, Auditable, Non-Intrusive)

No heavy orchestration platform is needed. The minimal persistent vivarium consists of **four clean Unix primitives**:

1. **Primary Life Daemon (`cg_v4_vivarium_daemon`):**
   - Runs a single `ContinuumGV4` individual in continuous-time event-driven mode (`Gillespie` $\Delta t = -\ln(u)/\Lambda_t$; sleeps cleanly on `poll()` / condition variable when $\Lambda_t = 0$ — **zero polling thought clock**, **zero housekeeping-triggered wakeups**).
   - Accepts ordinary environmental `(x, y)` streams over a local append-only named pipe / socket (`env_stream.fifo`) from a separate, independently seeded **World Generator Process** (`vivarium_world_stream`).
   - **Strict channel separation:** Every incoming record is tagged at the transport boundary as one of `{EXPERIENCE, INTERVENTION, CONTROL_SNAPSHOT_REQ}` — the individual's `observe(x, y)` sees ONLY raw `(x, y)` from `EXPERIENCE`, never tags or investigator queries.
2. **Atomic Validated Checkpointing (`CGV4_V1` + `sha256` + IEEE-754 `state_hash()`):**
   - Writes full causal state (individual `ContinuumGV4` + pending environment queue + world generator RNG state) to `<snap>.tmp`, calls `fsync()`, verifies `deserialize()` round-trip + exact `state_hash()`, then atomically `rename()`s into `snapshots/`.
   - **Zero-cost on silence:** Checkpoints trigger only when state has changed since the last snapshot (`step_clock` or `obs_count` advanced) OR on explicit pre-upgrade/fork request — never waking a quiet individual.
3. **Read-Only Telemetry & Observation (`telemetry_events.jsonl` + `status.json`):**
   - Emits event-derived JSONL entries ONLY on actual state transitions (operator birth/specialization, reaction fired, rendezvous cross-lineage hit, modulation shift $|\Delta M_t| > 0.05$, quiet entry/exit, snapshot saved, migration applied).
   - A lightweight read-only CLI/HTML inspector reads `status.json` and `telemetry_events.jsonl` without touching the running daemon.
4. **Causal Fork & Live Substrate Migration Workflow:**
   - **Step A (Clone):** Request an atomic validated snapshot `S_k` of the primary (primary continues uninterrupted).
   - **Step B (Shadow / Sibling Experiment):** Run matched siblings on `S_k` (`Original-v4` vs `Candidate-v4+` vs `Matched Control`) on `m5` or `x299` to verify: (i) preserved competencies, (ii) zero epistemic/eviction regressions, (iii) prospective benefit, and (iv) bit-exact rollback.
   - **Step C (Live Primary Migration — only if validated & approved):** Signal `SIGUSR1` (quiesce-and-checkpoint) on the primary -> save immutable pre-upgrade snapshot `S_pre` -> run `migrate(S_pre)` -> validate post-migration invariants (e.g., refractory unit preservation, `0` occurrence mutations, `MigrationRecord` appended) -> atomically resume primary on new substrate, logging the exact wall-time discontinuity. If any invariant fails, auto-rollback to `S_pre`.

---

## 4. Non-Scripted Streaming World Design (7-Day Natural Ecology)

Instead of scripted benchmark phases, the independent world process streams a continuous, stochastic ecology over 168 hours:
- **Continuous Mixture of Latent Laws:** 6–12 overlapping rotated-subspace + nonlinear (`tanh`/`sin`) dynamical laws that drift, recur, and occasionally split into specialized sub-laws (`T -> T' -> T''`).
- **Natural Silence & Routine Intervals:** Multi-hour periods of routine well-explained observations and genuine environmental quiet (testing whether the individual genuinely stays quiet with `0` spurious churn and near-zero CPU).
- **Ambient NoisyTV Distractors:** Unstructured high-norm noise bursts interleaved unpredictably (testing `0` false wakes and `0` spurious operator births).
- **Delayed Disambiguating Outcomes:** Rare observations arriving hours after competing imaginations collided at an emergent rendezvous center — testing whether reciprocal modulation $M_t$ preserved sensitivity to the conflict axis across hours of intervening routine experience!

---

## 5. Abort Conditions & Safe-Stop / Recovery Protocol

The supervisor automatically pauses (`SIGTERM` -> atomic checkpoint -> clean exit) and alerts the owner if ANY of the following occur:
1. **Invariant failure:** Any `NaN`/`Inf` in state vectors, epistemic status violation (`OBSERVED_FACT` mutated or self-confirmed), or `deserialize()` round-trip hash mismatch.
2. **Resource anomaly:** RSS exceeds `256 MiB` (half of hard cap), disk usage exceeds `1.5 GiB`, or CPU stays `> 90%` continuously for `> 15 min` during an expected quiet interval (runaway churn).
3. **Runaway silent activity:** Sustained endogenous reactions (`> 10,000` consecutive reactions) without external input or new non-alias constructions (alias/churn loop).
4. **Manual owner stop:** Clean `SIGTERM` triggers an immediate atomic checkpoint so the individual is **never lost** and can be resumed or inspected later.

---

## 6. Explicit Owner Approval Needed Before Launch

To begin the 7-day persistent vivarium window on `lenobox`, we request explicit owner approval for:
1. **Wall-time & Host Authorization:** `168 h` (7 days) on `lenobox` CPU (`1` core cap, `512 MiB` RAM cap, `2 GiB` disk cap, `0` GPU leases).
2. **Observability Format:** Confirm whether read-only CLI + JSONL + periodic Markdown digest in `docs/campaign18_p2_evidence/vivarium_7d/` is preferred, or if a lightweight local read-only web dashboard on `lenobox` is also desired.
3. **Migration Governance:** Confirm that live substrate migrations on the primary individual require owner sign-off (while cloned sibling experiments remain authorized within the campaign envelope).
