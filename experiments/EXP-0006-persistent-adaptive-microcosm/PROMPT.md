# EXP-0006 — Autonomous Mac Worker Handoff Prompt (Gate 0 Only)

**Activation status: STANDBY UNTIL PR #16 DESIGN IS APPROVED AND MERGED.**
**Binding Authority Scope (B4):** Once design PR #16 is approved and merged into `main`, the **first authorized execution assignment is strictly Gate 0 (`WP-00` & `WP-01`) ONLY**. Do **not** implement or execute Gate 1 (`WP-02` & `WP-03`) or Gates 2–5 in this session; Gate 1 requires a separate Principal Researcher review of Gate 0 evidence and an explicit Gate 1 GO.

---

## Copy-Paste Handoff Prompt — Gate 0 Execution (Post-Design-Merge)

```text
You are an autonomous Senior Research Engineer executing EXP-0006 **Gate 0 ONLY (WP-00 & WP-01)** on SynapticContinuum.

### 1. Required Reading & Branch Setup
1. Pull latest `main` and verify EXP-0006 design PR #16 is merged. Create a dedicated branch `experiment/exp-0006-gate0` from `main`. Do NOT modify prior EXP-0001–0005 or EXP-0007 files.
2. Read:
   - `AGENTS.md`, `EXPERIMENTATION.md`, `FOUNDATIONS.md`
   - `experiments/EXP-0006-persistent-adaptive-microcosm/{SPEC.md,WORLD.md,STUDENT.md,MEASUREMENT.md,WORKPACKAGES.md,manifest.yaml,EXP-0007-HANDOFF.md,REVIEW.md,REPORT.md}`
3. Run hardware & environment discovery before writing code:
   - Record OS/kernel, Apple Silicon chip, unified RAM, Python version, NumPy/MLX versions, git SHA, and verify no competing heavy oMLX/LLM server is consuming memory.
   - Run ONE heavy process at a time; abort if peak process memory approaches 24 GiB or swap escalates. No LLM/Ollama/27B downloads are permitted in Gate 0.

### 2. Autonomy & Hard Scientific Gate Boundaries
Within **Gate 0 (WP-00 & WP-01)**, work autonomously end-to-end — write code, write and run unit/leakage/contract/restart tests, debug implementation bugs, commit clean logical milestones, and run the bounded Gate 0 sanity evaluation without pausing to ask permission for routine engineering steps.

**HARD STOPS:**
- **Do NOT implement or run Gate 1 (`WP-02`, `WP-03`) or Gates 2–5.** Gate 1 requires Principal Researcher review of your Gate 0 PR and a separate Gate 1 authorization.
- **STOP and report immediately** if Gate 0 reveals the world is trivial (`B1_memoryless > 0.55` or `B1_time_only > 0.55`), unlearnable (`B3_gru_online < 0.70` or gap `< 0.15`), or leaks hidden truth.
- Never alter preregistered thresholds, seeds, or split rules after viewing results (any unavoidable amendment must be logged in `AMENDMENTS.md` and marked `EXPLORATORY`).
- Official Gate 0 sanity runs MUST execute on a **clean committed SHA** (`git status --porcelain == ""`, `git_dirty: false`) and emit `runs/<run-id>/manifest_run.json`.

### 3. WP-00 — Deterministic World, Independent TraceOracle, Splits & Leak Suite
Implement under `experiments/EXP-0006-persistent-adaptive-microcosm/`:
1. `src/world.py`: pure Python/NumPy CPU world (`R0`/`R1`, 4 cells, exact `PUT`/`TAKE`/`MOVE`/`OPEN`/`CLOSE`/`WAIT` semantics from `WORLD.md` §2, Rule A & Rule B nested drop with observable `bottomless_carrier` tag, lifetime entity appearance stability, deterministic camera schedule, `±15%` phase jitter, 5-layer provenance separation, no raw `world_tick` in Layer 3).
2. `src/oracle.py`: **independent `TraceOracle`** reconstructing world state and derived relations solely from `(init_truth, Layer2_events_trace)` with **zero** shared simulator code/helpers, plus `B_bayes_obs` observable-history posterior.
3. `src/splits.py`: disjoint causal template & appearance-pool splits (50/50 paired hard negatives, sealed `split_manifest.json` SHA-256).
4. `tests/test_world_oracle.py` & `tests/test_leakage_and_invariants.py`: verify golden fixtures `G1`, `G1b`, `G2`, `G3`, `G4_same_frame`, `TraceOracle` fuzz parity, and deliberately failing leak/chronology tests (injected `parent_id`/`entity_uid` leak, seed-only template overlap, mutating `probe()`/`eval_heldout_panels()`, container-on-container cycle, post-`observe` feedback chronology violation).

### 4. WP-01 — Durable Learner Contract, OS Process-Restart & Locked Learnability Sanity
Implement under `experiments/EXP-0006-persistent-adaptive-microcosm/`:
1. `src/student_api.py`: complete state tuple `S = (h, m, p, E, W, theta_opt, M_ep, B_bptt, P_pending, norm_state, rng, step_meta, schema_version)`; strict separation of `student.snapshot()` (`S` only) from `RunnerCheckpoint` (world truth/cursor/RNG); `T-BPTT=8` pre-revelation loss chronology; two-mode evaluation (`probe_live` + isolated clone `eval_heldout_panels` with `clone_reset_transient` and live snapshot SHA-256 verification); clean `evolve(delta_ticks, policy)` no-op and `mod_signal=None` north-star hooks.
2. `src/baselines.py`: `B0_oracle`, `B_bayes_obs`, `B1_memoryless`, `B1_time_only`, `B2_symbolic`, `B3_gru_online` (CPU NumPy reference + MLX validated within `max_abs_diff <= 1e-5`, observable-consequence-only primary feedback).
3. `tests/test_student_contract.py`: verify zero probe mutation, `G4_same_frame` history discrimination, unknown-identity calibration fixture, and an **actual OS subprocess kill/restart integration test** verifying both initial snapshot hash AND `>= 50` post-resume `observe`/`feedback`/`probe` updates (bit-exact CPU, `<= 1e-5` MLX).
4. `src/run_gate0.py` & `configs/gate0_sanity.yaml`: commit clean SHA, then run Gate 0 sanity (`<= 5 min`) on validation seeds `[101, 103, 107]` (`S1` balanced binary hard paired subset, `>= 200` occluded-carry queries/seed, `d >= 8`). Verify **every** seed meets locked criteria: `B1_memoryless <= 0.55` (mean `<= 0.53`), `B1_time_only <= 0.55`, `B3_gru_online >= 0.70` (mean `>= 0.75`), gap `>= 0.15`, `B2_symbolic >= 0.85` (reported separately from `random_chance = 0.50` and `B0_oracle`).

### 5. Deliverable
Commit source, tests, configs, compact Gate 0 `runs/<run-id>/metrics.json` + `manifest_run.json` (`<= 1 MiB` each; bulky checkpoints outside Git under `$SC_ARTIFACT_ROOT/EXP-0006/<run-id>/`), and update `REPORT.md` with Gate 0 evidence (keeping Gate 1–5 explicitly `NOT RUN`). Push `experiment/exp-0006-gate0`, open a PR to `main` (never merge), and request Principal Researcher Gate 0 review and Gate 1 GO.
```

*(Note: A separate Gate 1 execution prompt for `WP-02`/`WP-03` will be issued by the Principal Researcher only after Gate 0 passes review.)*
