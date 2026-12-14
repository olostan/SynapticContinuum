# EXP-0012 SO-18 Handoff — Persistent Developmental Lifetimes & Scientifically Safe Integration

- **Predecessor Campaign:** SO-17 (`experiment/exp-0012-so17-first-voice`, base `main` `b8bd377fc897d0140f6fc18339922e2cddd074e6`, merged `origin/main` `b9d2ede`; see [SO17_REPORT.md](SO17_REPORT.md) and [SO17_DECISION_LOG.md](SO17_DECISION_LOG.md)).
- **Governing Alignment:** [ideas/persistent-lifetimes-and-scientifically-safe-integration.md](../../ideas/persistent-lifetimes-and-scientifically-safe-integration.md) (no execution authorization or multi-day continuation is granted by this handoff; SO-18 detailed charter should be written after SO-17 final review).
- **Current Gate State Inherited (`G5 OPEN`):** `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`.
- **Consumed SO-17 Seed Bands (DO NOT REUSE):** Discovery `226xxx`/`227xxx`; Sealed Confirmation `126xxx`/`127xxx` (plus SO-16 `224xxx`/`225xxx` & `1241xx..1258xx`).
- **Proposed Fresh SO-18 Seed Bands (verify zero prior collision at launch):** Discovery `228xxx`/`229xxx`; Sealed Confirmation `128xxx`/`129xxx`.
- **Fleet & Lease Policy:**
  - **M5 Pro** (`64 GiB`, `clang++` C++20 / MLX) and **Lenobox** (`6c/12t`, `~30 GiB`) for native continuous lifetimes and CPU sweeps.
  - **`x299` (`3080 Ti 12GB` + `3060 12GB`):** 100% evacuated before garage relocation; **verify post-relocation availability and thermal/power limits** before scheduling any dual-GPU workloads.
  - **Optional `Gamian` Lease (`RTX 4050 6GB VRAM`, `16 GiB DDR5`, modern CPU):** Preserve as an optional overnight compute lease (exact CPU/reachability to verify) with an explicit family-use safe-release boundary and no assumption of continuous availability.
  - **Hard Horizon:** SO-18 targets an **actual overnight developmental campaign** after design/safety qualification, with **no multi-day continuation without explicit owner authorization**.

---

## 1. Core Transition: From Continuum-Per-Experiment to Persistent Developmental Individuals

SO-17 delivered scoped sealed precursors (`Track 1A` `NATIVE_R_COMM_V2`, `Track 1B` `Organ C-Anchor`/`C-Cal` offline verbalization, `Track 2B` `ADAPTIVE_TEMPO_SYMMETRIC`, `Track 4` `PACKET_CARRIED` on a synthetic DAG) alongside crucial falsifications and engineering caveats (per-episode resets and FIFO exit swaps in Track 4; engineered `has_sens` switches in Track 1A; conditional `noinput_consol_drive` scheduling in Track 2B; `STATELESS_INPUT_CHANGE_B3` outperforming stateful clocks on discrete jumps; cold-start `h_mid -> r_text` collapse in Track 3).

Following [persistent-lifetimes-and-scientifically-safe-integration.md](../../ideas/persistent-lifetimes-and-scientifically-safe-integration.md), SO-18 shifts from isolated per-experiment runs to **persistent, versioned developmental individuals**:

1. **Preserve Unchanged Viable Reference Implementations & Continuing Lineages:**
   - Keep frozen SO-17 viable substrates (e.g., `NATIVE_R_COMM_V2` and `ADAPTIVE_TEMPO_SYMMETRIC` / `PACKET_CARRIED` baselines) as immutable runnable reference controls rather than rewriting or normalizing/resetting native state to mask instability.
   - Start viable reference lifetimes early on independent ancestral roots while candidate modifications are tested separately; never overwrite an original developmental lineage.
2. **Minimal Architecture-Independent Persistent Runtime Infrastructure:**
   - Keep the native state and update dynamics architecture-owned, wrapped in a minimal CLI/socket/SSH lifecycle layer providing:
     - **Versioned Checkpoint Lineage:** Immutable individual/checkpoint IDs, parent lineage, code/build/backend/dtype/hardware hashes, active compute time vs wall-clock vs experiential time, RNG, modulation, plasticity, in-flight activation-carried history, pending asynchronous queues, and organ version/state.
     - **Full-State Verification:** Verify separate-OS-process checkpoint/resume parity across **all** serialized matrices, buffers, queues, and RNGs (closing the Track 2B/Track 4 `max_abs_diff` field omissions documented in `SO17_REPORT.md` §5A).
     - **Observer-Neutral Telemetry & Bounded Live Steering:** Sparse, read-only default observation validated with instrumentation on/off and checkpointing on/off controls; asynchronous, typed, timestamped, idempotent interventions applied only on counterfactual forks initially (no hidden host phase/task oracle; forks correlated within root, no pseudoreplication).
   - Never spend the entire campaign building infrastructure or distributed dashboards; keep storage local/private and commit manifests/hashes only.
3. **Staged, Scientifically Controlled Admission (Nonlinear Compatibility First):**
   - Explicitly treat **nonlinear interaction** as a core scientific risk: combining individually successful SO-17 mechanisms—parameters, formulas, numerical precision, accumulation/execution order, propagation, plasticity, temporal history, and adaptive regional tempo—can drive a continuing trajectory into dormancy, saturation, oscillation, instability, or loss of acquired competence. Do **not** assume composability or attempt simultaneous all-mechanism integration.
   - Use staged go/no-go checks on isolated forks before admission: finite states, bounded activity, nontrivial recovery, retained associations + novel learning, stability across roots/perturbations, meaningful quiet/no-input dynamics, and thermal/resource headroom. Preserve crashes and negative results rather than tuning holdouts or resetting failed runs.
4. **Actual Overnight Developmental Lifetimes (Not Raw Tick Counts Alone):**
   - Evaluate continuous overnight lifetimes across independent ancestral roots and paired counterfactual forks with matched experience streams, uninterrupted reference controls, multiple developmental regimes and quiet intervals, ongoing native plasticity rather than scheduled host replay, and actual active-compute / wall / experiential time accounting.

---

## 2. Optional, Evidence-Driven Staged Research Probes (Not Mandatory Integration)

The following SO-17 open horizons remain **optional, evidence-driven staged probes** to be admitted on forks only when prior stages qualify safely—**never** as mandatory simultaneous integration or checklist-style `G5` gate advancement:

- **Activation-Carried History Probes (`Track 4` -> [activation-carried-predictive-history.md](../../ideas/activation-carried-predictive-history.md)):**
  - Address Track 4's documented synthetic-task bounds (`Agent::PathState` host routing, `path_id` matching at stage 2, `6/35 = 17.1%` FIFO exit-order reversal when `dt1 - dt2 > 3`, per-episode `reset_stream_state()`, supervised `y_true`, host-scheduled replay, and non-parity in total queue/parameter/compute).
  - If warranted by fork safety checks: test salience-gated merging beyond 2-packet FIFO (`K > 2`), persistent non-reset lifetimes, `T >= 120k` adaptive-tempo integration, or layer-specific frozen-LLM `K/V` temporal-slot conditioning against equal-slot snapshot and shuffled-history controls.
- **Developmental Organ Use & Expressive Attribution (`Track 1A/1B/3` -> [developmental-organ-use-and-expressive-self-supervision.md](../../ideas/developmental-organ-use-and-expressive-self-supervision.md)):**
  - Note Track 1B Sealed (`1261xx`) left `Qwen3-4B C-Cal HELDOUT_UNSEEN` (`0.5135 < 0.65`), `C-Anchor TwinDiv` (`0.3469 < 0.70`, `K=20`), `SmolLM2` raw sham (`0.7266/0.6992 < 0.85`), and `NOIN_INT`/`LATE_ATTACH` (`~0.10–0.25`) gaps, alongside `16/16` offline within-root `CAL` fallback overlap (`NOIN_INT` `16/16`, `LATE_ATTACH` `15/16`).
  - If pursued on forks: initialize from an anchor-commissioned interface (`K > 20` or continuous coordinates) rather than cold-start `h_mid -> r_text` soft-prefix alignment (which collapsed `0.3889 -> 0.0278` in Track 3), align in calibrated readout space with bounded listener consequences, and run factorial `E_theta x A_phi` controls; compare latent predictive return against occasional independent decoding rather than autoregressive feedback on every event.
  - Also optional: testing whether `NATIVE_R_COMM_V2`'s engineered `has_sens` mode switches (`SO17_REPORT.md` §2.2) can be replaced or refined by learned modulation, and closing `LATE_ATTACH` (`0.6972` vs `0.8315`) and `HAB_Q` (`0.7608` vs `0.7611` `FIXED_THRESHOLD_ALERT`) gaps.
- **Adaptive Tempo Continuous-Drift & Salience-Buffer Probes (`Track 2B`):**
  - `Track 2B` falsified stateful `omega_r` clocks against `STATELESS_INPUT_CHANGE_B3` on piecewise `||Δu|| > 0.35` jumps, showed `R5..R7` duty increases relied on explicit `noinput_consol_drive=0.28` scheduling, and saw `T=120k` `endo_buf` FIFO eviction fail `H-T2B.3` (`2H/3H 0.6875/0.4688`), with `2B-v2` restoring `0.8438/0.7188` only at discovery `H=128, T=16k`.
  - If justified: test slow sub-threshold continuous drift without abrupt jumps and validate salience-retained non-FIFO `endo_buf` at `T >= 120,000` (preserving `D05` non-energy reporting).
- **`G5` Assessment:** Any candidate promotion of `G5` from `OPEN` requires causal evidence from persistent continuing individuals (native initiative/content attribution, non-trivial consequence loops, preserved stability without oracle shortcuts or checklist aggregation) vetted by independent adversarial audit.
