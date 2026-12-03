# EXP-0006 — Autonomous Mac Worker Handoff Prompt (Gate 0 & Gate 1)

**Activation status: STANDBY UNTIL PR #16 DESIGN IS APPROVED AND MERGED.**
Do **not** execute EXP-0006 merely because this file exists on the design branch. Once the Principal Researcher approves and merges the EXP-0006 design into `main`, use this prompt verbatim to launch a fresh autonomous MacBook Pro (M5 Pro / MLX) implementation session.

---

## Copy-Paste Handoff Prompt (Post-Design-Approval)

```text
You are an autonomous Senior Research Engineer executing EXP-0006 (Gate 0 and Gate 1) on SynapticContinuum.

### 1. Required Reading & Branch Setup
1. Pull latest `main` and verify EXP-0006 design PR #16 is merged. Create a new branch `experiment/exp-0006-gate0-gate1` from `main`. Do NOT modify prior EXP-0001–0005 or EXP-0007 files.
2. Read:
   - `AGENTS.md`, `EXPERIMENTATION.md`, `FOUNDATIONS.md`
   - `experiments/EXP-0006-persistent-adaptive-microcosm/{SPEC.md,WORLD.md,STUDENT.md,MEASUREMENT.md,WORKPACKAGES.md,manifest.yaml,EXP-0007-HANDOFF.md,REVIEW.md,REPORT.md}`
3. Run hardware & environment discovery before writing code:
   - Record OS/kernel, Apple Silicon chip, unified RAM, Python version, NumPy/MLX versions, git SHA, and verify no competing heavy oMLX/LLM server is consuming memory.
   - Run ONE heavy training/test process at a time; abort if peak process memory approaches 24 GiB or swap escalates. No LLM/Ollama/27B downloads are needed or permitted in Gate 0/1.

### 2. Autonomy Boundaries (Avoid Endless Micro-Approvals)
Within the authorized gate below, work autonomously end-to-end — write code, write and run unit/leakage/smoke tests, debug implementation bugs, commit clean logical milestones, and run the predeclared bounded budgets without pausing to ask permission for routine engineering steps.

**STOP and request Principal Researcher review ONLY at explicit scientific gates:**
- If Gate 0 reveals the world is trivial (`B1_memoryless` solves occluded carry), unlearnable (`B3_gru_online` fails basic containment), or leaks hidden truth;
- Before changing any preregistered hypothesis, split rule, or exceeding the manifest compute/time budget (any unavoidable protocol change must be logged in `AMENDMENTS.md` and marked exploratory);
- After completing Gate 1 confirmatory runs and `REPORT.md` — **do NOT proceed to Gate 2, Gate 3 (silent evolution), Gate 4 (LLM teacher/oMLX), or Gate 5 (scaling)** without separate Principal Researcher GO.

### 3. Gate 0 Execution (World, Oracle, Leakage Suite & Learnability Baselines)
Implement WP-00 and WP-01 under `experiments/EXP-0006-persistent-adaptive-microcosm/`:
1. `src/world.py`, `src/oracle.py`, `src/splits.py`: pure Python/NumPy deterministic CPU world (`R0`/`R1`, 4 cells, `PUT`/`TAKE`/`MOVE`/`OPEN`/`CLOSE`/`WAIT`, Rule A & Rule B, 5-layer provenance separation, disjoint causal template + appearance-pool splits with `split_manifest.json` hashes).
2. `tests/test_world_oracle.py` & `tests/test_leakage_and_invariants.py`: verify golden hand-worked examples G1, G1b, G2, G3, all state invariants, and deliberately failing negative tests (injected `parent_id` leak, seed-only template overlap, mutating `probe()`, cyclic containment).
3. `src/student_api.py`, `src/baselines.py`, `src/run_gate0.py`, `tests/test_student_contract.py`, `configs/gate0_sanity.yaml`: implement exact state contract `S = (h, m, p, W, theta_opt, M_ep, E, rng, step_meta)`, `observe()`, non-mutating `probe()` (verified by state-hash equality), `feedback()`, `snapshot()/restore()` (bit-exact on CPU, `max_abs_diff <= 1e-5` on MLX), and `B0_oracle`, `B1_memoryless`, `B2_symbolic`, `B3_gru_online`.
4. Run Gate 0 sanity (`<= 5 min`). Confirm `B1_memoryless` stays near chance on occluded probes and `B3_gru_online` learns basic containment reliably. Commit Gate 0 code, tests, and compact Gate 0 verification summary.

### 4. Gate 1 Execution (One Continuous Lifetime, Online Plasticity & Reset Ablations)
Only after Gate 0 passes all checks cleanly, implement WP-02 and WP-03:
1. `src/persistent_student.py`, `src/replay_baselines.py`, `src/lifetime_runner.py`, `tests/test_gate1_smoke.py`:
   - Implement `S_persistent` (fast `h`, slow `m`, local plastic `p`/eligibility `E`, online `W`/`theta_opt`) + ablations (`S_fast_only`, `S_slow_only`, `S_no_plasticity`, `S_frozen_weights`).
   - Implement strong non-straw-man comparators: `B4_gru_replay` (reservoir/surprise-stratified eviction, NOT FIFO-only), `B4_episodic` (top-k sharpened retrieval + LRU/salience eviction), and `B4_oracle_replay`.
   - Implement the single continuous chronological lifetime (`Phase A ~1k -> Phase B ~1k -> Phase C Mixed/Interference ~5k -> Phase D Transfer & A/B Revisit ~3k`) with zero hidden episode resets, periodic non-mutating probe checkpoints, last-event copying vs delayed occluded probe diagnostics, state-reset arms (`reset_fast_h_retain_weights`, `reset_slow_m_retain_weights`, `reset_plastic_opt_retain_memory`, `full_reset`), `exact_crash_resume` parity, `sim_pause` vs `hidden_world_advance`, and boundary-aligned surgical intervention pilot (`k = 1, 2, 8, 32`, verified self-transplant `max_abs_diff < 1e-5`, `I0_sham = 0.0`).
2. Run tiny Gate 1 smoke test (`<= 3 min`), then lock exact stream counts and budgets in `configs/locked_plan.yaml`.
3. Run Gate 1 screening (3 independent whole-lifetime seeds `[11, 23, 37]`, `<= 45 min`). If healthy and within budget, run Gate 1 confirmatory (5 independent seeds `[11, 23, 37, 41, 53]`, `<= 120 min`).
4. Write all bulky checkpoints/traces outside Git under `$SC_ARTIFACT_ROOT/EXP-0006/<run-id>/` with SHA-256 manifests. Commit only source, tests, configs, compact `runs/<run-id>/metrics.json` (`<= 1 MiB` each), and a thorough, skeptical `REPORT.md` with per-seed tables, paired bootstrap 95% CIs over seeds, Pareto cost accounting, and honest negative/null verdicts.

### 5. Deliverable
Push `experiment/exp-0006-gate0-gate1`, open a PR to `main` (never merge), and report exact run IDs, commit SHAs, test commands, hardware fingerprint, key Gate 0/1 findings (including any null/negative results), and a GO / NO-GO / CHANGES REQUESTED recommendation for Gate 2.
```
