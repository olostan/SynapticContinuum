# EXP-0006 — Longitudinal Scientific Report (Gate 0 Evidence & Independent Review)

**Date:** 2026-12-03  
**Status:** **GATE 0 (`WP-00` & `WP-01`) EXECUTED — READY FOR PRINCIPAL RESEARCHER REVIEW** · **GATES 1–5: NOT RUN**  
**Branch:** `experiment/exp-0006-gate0` (branched from merged PR #16 `main` at `e60e710a02a1bc9b519d3ef29dab278881f519ff`)  
**Official Clean-SHA Run:** `runs/gate0_20261203T082645Z/` (`git_sha: 34a61eace445b86d622c40c4510f1cea82cbfcf3`, `git_dirty: false`, `provenance_tag: OFFICIAL`)  
**Independent Scientific Verdict (Gate 0):** **PASS (Foundation & Instrument Validated, with 3 Concrete Pre-Gate-1 Caveats)**

---

## 1. Provenance, Hardware & Environment

| Field | Verified Value |
|---|---|
| Official Run ID | `gate0_20261203T082645Z` |
| Official Clean Git SHA | `34a61eace445b86d622c40c4510f1cea82cbfcf3` (`git_dirty: false`) |
| Exact Command | `.venv/bin/python experiments/EXP-0006-persistent-adaptive-microcosm/src/run_gate0.py --config experiments/EXP-0006-persistent-adaptive-microcosm/configs/gate0_sanity.yaml` |
| Config SHA-256 | `7cc47424c5ae77898615ab06c454b75d2ff10a6b173c21179a5fe74f2e66a9fc` (`configs/gate0_sanity.yaml`) |
| Split Manifest SHA-256 | `f45127ac0591610a0b0f82ea3491f3d73238691b2ee538b94fee15a9bbe1b4b6` |
| Host Hardware | Apple M5 Pro, 64 GiB unified RAM (`Darwin 27.2.0 arm64`, `macOS-27.2.1-arm64-arm-64bit`) |
| Runtime Versions | Python `3.11.15`, NumPy `2.4.6`, MLX `0.32.4` (`Device(gpu, 0)`), PyTest `9.2.0` |
| Competing Heavy Processes | None (`omlx-server` idle at `~900 MiB` RSS; zero LLM downloads or calls) |
| Wall Time / Peak RSS | `242.48s` (budget `<= 300s`) / `0.4084 GiB` (cap `<= 24.0 GiB`) |
| Evidence Artifacts (Git) | `runs/gate0_20261203T082645Z/metrics.json` (`13 KiB`), `manifest_run.json` (`1.6 KiB`) — both `<= 1 MiB` |
| External Checkpoints | `~/sc_artifacts/EXP-0006/gate0_20261203T082645Z/seed_{101,103,107}_b3_checkpoint.json` (SHA-256 logged in `manifest_run.json`; retained locally outside Git) |

Per-seed Layer 3 stream SHA-256 hashes (`manifest_run.json`):
- Seed `101`: `1bd0c1095e65a597b2e5484997a36d52c36dd1e5a9cc343fe77b18be0f07047d`
- Seed `103`: `3bebe049b569f2c02ec5f0a8ca0c46c7c03e7fe1604a7be3a8929a282c5fb7f7`
- Seed `107`: `e1cf16cdaa58c9e01f814a0b5192299e70e05e72e9f61c905165622ceb01da66`

---

## 2. What Was Observed (Gate 0 Verification & Quantitative Sanity)

### 2.1 Deterministic Unit, Oracle, Leakage & Contract Suites (`24/24` PASS in `2.06s`)
Command: `.venv/bin/pytest -v experiments/EXP-0006-persistent-adaptive-microcosm/tests/`

- **WP-00 World & Independent `TraceOracle` (`tests/test_world_oracle.py`, 9/9 PASS):**
  - AST-verified zero imports/shared helpers between `src/oracle.py` and `src/world.py`.
  - Golden hand-worked fixtures `G1`, `G1b`, `G2`, `G3` (Rule B nested drop + delayed reveal), and `G4_same_frame` (bit-identical final `ObservationEvent`, opposite histories/labels) match 100% between `WorldSimulator` and independent `TraceOracle`.
  - 220-trajectory randomized fuzz parity across Rule A & Rule B (`N=3` and `N=5`) passed with 0 mismatches.
  - `B_bayes_obs` verified exact against brute-force enumeration on tiny worlds, properly uncertain under pre-evidence ambiguity, and `0.500` on `unknown_identity` fixtures.
  - Paired `S1` hard-negative audit verified 50/50 class balance, `d >= 8` distractors, bit-identical final `ObservationEvent`, and matched `dt`/sequence lengths.
- **WP-00 Deliberately Failing Leak & Invariant Suite (`tests/test_leakage_and_invariants.py`, 6/6 PASS):**
  - All 5 mandatory negative-injection audits (`WORLD.md` §6) caught and failed injected faults: (1) hidden `parent_id`/`entity_uid` leak, (2) seed-only template/appearance split overlap, (3) mutating `probe()`/`eval_heldout_panels()`, (4) container-on-container cycle & simulator/oracle mismatch, and (5) post-`observe` feedback chronology violation.
- **WP-01 Durable Learner Contract, Parity & OS Restart (`tests/test_student_contract.py`, 9/9 PASS):**
  - Zero live-state mutation verified by `sha256(student.snapshot())` across `probe_live` and Mode B `eval_heldout_panels` (`clone_reset_transient` & `clone_carried_state`).
  - `G4_same_frame` discrimination: `B1_memoryless` outputs bit-identical logits on both histories; `B2_symbolic` and `B_bayes_obs` separate them cleanly.
  - Nonzero pre-revelation gradient + finite-difference numerical gradient verification (`< 5e-4`) on `B3GRUOnlineLearner(backend="cpu")`.
  - **CPU vs. MLX numerical parity (`metrics.json` & pytest):** `max_abs_diff = 2.384e-7` (`max_logit_diff = 1.490e-7`, `max_grad_diff = 8.941e-8`, `max_w_diff = 2.384e-7`, `max_h_diff = 2.012e-7`) — well within `<= 1.0e-5`.
  - **Bounded `B_bptt` & `P_pending`:** `B_bptt` stores detached pre-state tensors (`7,536` bytes constant over 100+ steps, no nested snapshots); `P_pending` enforces `max_pending=64` with explicit FIFO overflow drop counting.
  - **Actual OS Subprocess Kill/Restart Parity:** Multi-process child execution (`subprocess.run`) saving `RunnerCheckpoint`, exiting, reloading in a fresh OS process, and running `55` (`>= 50`) subsequent `observe`/`feedback`/`probe` updates matches uninterrupted execution **bit-exact (`0.0`) on CPU** and within **`<= 1e-5` on MLX**.

### 2.2 Locked Gate 0 Quantitative Sanity (`S1` Hard Paired, `200` Queries/Seed, `d >= 8`)

All validation runs used locked validation seeds `[101, 103, 107]` (`100` positive + `100` negative paired hard queries per seed, `~13,214` live observations and `1,199` observable-consequence `OPEN(c)` gradient steps per seed, `B3_gru_online` `|W| = 114,081`, `T-BPTT = 8`, `bptt_bytes = 7,536`). Confirmatory seeds `[41, 53, 61, 67, 71]` and screening seeds `[11, 23, 37]` were **never accessed**.

| Comparator | Role | Seed 101 | Seed 103 | Seed 107 | Mean | Locked Threshold | Status |
|---|---|---:|---:|---:|---:|---|---|
| `random_chance` | Reference | `0.500` | `0.500` | `0.500` | `0.500` | `0.500` (separate) | Reference |
| `B0_oracle` | Privileged ceiling | `1.000` | `1.000` | `1.000` | `1.000` | Reported separately | Ceiling |
| `B_bayes_obs` | Observable Bayes ceiling | `1.000` (`NLL 1e-6`) | `1.000` (`NLL 1e-6`) | `1.000` (`NLL 1e-6`) | `1.000` | Reported separately | Ceiling |
| `B2_symbolic` | Disclosed Rule A tracker | `1.000` (`NLL 0.0003`) | `1.000` (`NLL 0.0003`) | `1.000` (`NLL 0.0003`) | `1.000` | `>= 0.85` / seed | **PASS** |
| `B1_memoryless` | Current-frame MLP (`|W|=9,089`) | `0.500` (`NLL 0.775`) | `0.500` (`NLL 0.759`) | `0.500` (`NLL 0.777`) | `0.500` | `<= 0.55` / seed, mean `<= 0.53` | **PASS** |
| `B1_time_only` | Schedule shortcut control | `0.500` (`NLL 0.739`) | `0.500` (`NLL 0.740`) | `0.500` (`NLL 0.740`) | `0.500` | `<= 0.55` / seed | **PASS** |
| `B3_gru_online` | Online GRU (`T-BPTT=8`, `|W|=114,081`) | `0.935` (`NLL 0.161`, `Brier 0.037`) | `0.750` (`NLL 1.329`, `Brier 0.253`) | `0.990` (`NLL 0.177`, `Brier 0.038`) | **`0.892`** | `>= 0.70` / seed, mean `>= 0.75` | **PASS** |
| `B3 - B1_mem` gap | Non-triviality gap | `+0.435` | `+0.250` | `+0.490` | **`+0.392`** | `>= 0.15` / seed | **PASS** |

**Training & Resource Diagnostics (`B3_gru_online`):**
- Loss trajectory (`first 10 -> last 10` online `OPEN` feedbacks): seed `101`: `0.679 -> 0.036`; seed `103`: `0.702 -> 0.107`; seed `107`: `0.683 -> 0.062`.
- Compute per seed: `1,199` `grad_steps` / `bptt_seq_evals`, `~4.395e9` total MACs (`1.358e9` obs forward + `1.012e9` BPTT forward + `2.025e9` backward), `78.0s – 83.0s` CPU wall time per seed.
- **Disjoint Unseen-Appearance Diagnostic** (50 paired queries using disjoint `train` appearance pool, keeping `heldout` sealed):
  - `B2_symbolic`: `1.000` (all seeds) · `B_bayes_obs`: `1.000` (all seeds)
  - `B3_gru_online`: **`0.500` (seed 101, NLL `1.300`) · `0.500` (seed 103, NLL `2.256`) · `0.580` (seed 107, NLL `1.634`) — mean `0.527`** (chance!).

---

## 3. Executed vs. NOT RUN Matrix

| Scope / Gate | Status | Evidence / Reason |
|---|---|---|
| Gate 0 (`WP-00`): World, Independent `TraceOracle`, `B_bayes_obs`, Splits, Leak Suite | **EXECUTED (PASS)** | `15/15` tests in `test_world_oracle.py` & `test_leakage_and_invariants.py` |
| Gate 0 (`WP-01`): Student Contract, `B0–B3`, CPU/MLX Parity, OS Restart, Locked Sanity | **EXECUTED (PASS)** | `9/9` tests in `test_student_contract.py`; official run `runs/gate0_20261203T082645Z/` |
| Gate 1 (`WP-02` & `WP-03`): `S_persistent`, `B4_gru_replay`, `B4_episodic`, `A→B→C→D1→D2`, Resets, Transplants | **NOT RUN** | Unauthorized until Principal Researcher Gate 0 review & explicit Gate 1 GO |
| Gates 2–5: Modulation, Silent Evolution (`evolve`), Teacher/Semantic Bridge, Scaling | **NOT RUN** | Deferred independent gates |

---

## 4. Strongest Alternative Explanations, Confounds & Design Critiques

Exercising independent scientific judgment (and synthesizing our two independent `/swarm` audits: `design-critic` pre-implementation and blind `gate0-critic` post-run), we flag **five concrete limitations and potential flaws in the current Gate 0/1 setup**:

1. **CRITICAL CONFOUND — Appearance Memorization vs. Relational Generalization (`0.892` vs `0.527`):**
   - In `run_gate0.py`, both the online validation stream and `S1` paired evaluation used the 5 fixed entities from `SPLIT_SURFACE_POOLS["validation"]`. When we evaluated the exact same trained `B3_gru_online` clones on **disjoint unseen appearances** (`train` surface pool, keeping `heldout` sealed), balanced accuracy collapsed to **`0.527`** with severe overconfidence (**NLL `1.300–2.256`**).
   - *Why:* Over 13,200 observations with only 2 fixed tokens (`X0, X1`) and 2 fixed containers (`C0, C1`), a standard GRU with concatenation readout `[q(e_a), q(e_b), h]` memorizes those 4 surface vectors instead of learning appearance-invariant variable binding.
   - *Implication for Gate 1 (`H1` / `panel_transfer`):* Unless Gate 1 introduces appearance rotation/diversity across the lifetime OR tests architectures with content-addressable/bilinear key matching, `B3_gru_online` (and likely any concatenation-readout learner) will fail `panel_transfer` at `~0.50` even if it masters within-lifetime retention.
2. **Design Tension — `T-BPTT=8` Credit-Assignment Blind Spot on `d >= 8` Revelations:**
   - As flagged by `design-critic`, when `d >= 8` distractors intervene between `PUT/CLOSE/MOVE` and `OPEN(c)`, the causal write events sit at `<= t-9`, strictly outside `[t-8 .. t-1]`. Consequently, `W` receives **zero** write-path gradient from `d >= 8` revelations—only retention/readout gradients.
   - `B3_gru_online` succeeded on `S1` (`d >= 8`) in Gate 0 *because* `_make_gate0_online_stream` mixed short-delay (`d in 0..2`) and long-delay (`d in 8..12`) episodes so `T-BPTT=8` could learn write-path encoding on short delays and generalize retention to `d >= 8`. Gate 1's `configs/locked_plan.yaml` must explicitly specify the short-vs-long delay mixture; otherwise, a pure `d >= 8` regime would artificially starve all `T-BPTT=8` learners of write-path gradients.
3. **Seed-to-Seed Miscalibration & Variance (`seed=103`):**
   - While all seeds exceeded `0.70`, seed `103` scored `0.750` with **NLL `1.329`** and **Brier `0.253`** (worse than uniform `0.693 / 0.250` on calibration despite `0.750` accuracy!), compared to `0.935 / NLL 0.161` (seed `101`) and `0.990 / NLL 0.177` (seed `107`). Online single-sample `T-BPTT=8` without replay exhibits noticeable optimization variance and overconfident errors, reinforcing the need for NLL/Brier reporting alongside balanced accuracy in Gate 1.
4. **Known Implementation Gaps Before Gate 1 (Not Blocking Gate 0):**
   - `B_bayes_obs` (`src/oracle.py`) does not yet marginalize unobserved `EXOGENOUS_MOVE` transitions in the unobserved region; in Gate 1 Phase C, re-observing an exogenously moved entity will collapse the current exact-filter posterior to zero unless extended with an explicit exogenous-transition prior.
   - `_make_gate0_online_stream` (`src/run_gate0.py:126-131`) has a minor quirk where `delay == 0` leaves `A0` in `R0` while `C0, C1` are in `R1`, making that `OPEN` `INVALID` (skipped by feedback; the container is then `OPEN`ed on the next cycle, yielding `1,199` valid `OPEN`s with zero leakage).
   - `P_pending` is implemented and unit-tested (`test_student_contract.py`), but `run_gate0.py` resolves `OPEN(c)` pre-revelation queries directly at tick `t` rather than round-tripping through `P_pending`.
5. **Compute Headroom:**
   - Pure-CPU `B3_gru_online` took `242.48s` (`81%` of the `300s` Gate 0 budget) for 3 seeds × `13,200` obs. Gate 1 (`5` confirmatory seeds × `10,000` obs × `10+` arms) will require executing on the validated MLX backend (`max_abs_diff = 2.38e-7 <= 1e-5`) and benchmarking MLX wall-time before locking `configs/locked_plan.yaml`.

---

## 5. Independent Verdict, What Would Change Our Mind & Pre-Gate-1 Recommendations

- **Independent Verdict:** **PASS (Gate 0 Instrument Validated).** The world simulator, genuinely independent `TraceOracle`, `B_bayes_obs`, 5-layer provenance isolation, leak/chronology audit suite, durable learner state contract, CPU/MLX parity (`2.38e-7`), and OS subprocess kill/restart parity (`0.0` CPU / `<= 1e-5` MLX across `55` post-resume steps) all work as specified, and the `S1` hard paired task is verified non-trivial (`B1_memoryless = B1_time_only = 0.500`, `B3_gru_online = 0.892`, `B2_symbolic = B_bayes_obs = 1.000`).
- **What would change our mind:** If switching `S1` to disjoint unseen appearances were required *inside* Gate 0 (rather than Gate 1 `panel_transfer`), our current `B3_gru_online` (`0.527` unseen-appearance) would FAIL Gate 0—demonstrating that either the lifetime stream lacks appearance diversity or the baseline architecture needs content-addressable binding.
- **3 Targeted Recommendations Before Authorizing Gate 1 (`WP-02` / `WP-03`):**
  1. **Extend `B_bayes_obs` for unobserved `EXOGENOUS_MOVE` transitions** before Phase C so pre-evidence calibration against `B_bayes_obs` never collapses when hidden moves occur.
  2. **Explicitly decide the Gate 1 appearance-diversity & delay-mix contract** in `configs/locked_plan.yaml`: (a) specify the short-delay (`d < 8`) vs. long-delay (`d >= 8`) mix so `T-BPTT=8` has well-posed write-path gradients, and (b) decide whether `panel_transfer` tests zero-shot novel appearances after rotating `train`-pool appearances during Phase A–C (recommended) or within-pool novel compositions.
  3. **Benchmark `run_gate0.py --backend mlx` wall-time** (and wire `P_pending` logging into the runner) at the start of WP-02 so Gate 1 Stage 1/2 stays safely inside the `90 min` budget.

---

## 6. Implementation & Independent Swarm Review Summary

### Committed Files (`experiment/exp-0006-gate0`)
- `src/world.py` — Deterministic CPU `WorldSimulator`, 5-layer provenance, `validate_world_state()`, `assert_no_truth_leakage()`, `assert_probe_nonmutating()`, `assert_pre_revelation_chronology()`.
- `src/oracle.py` — Zero-shared-code `TraceOracle`, `assert_trace_oracle_parity()`, exact `B_bayes_obs`.
- `src/splits.py` — Disjoint template & appearance pools, `generate_paired_s1_queries()`, `generate_heldout_panels()`, `build_split_manifest()`, `assert_disjoint_splits()`.
- `src/student_api.py` — Full `S` contract, `LearnerSnapshot` vs `RunnerCheckpoint`, bounded `BPTTBuffer` & `PendingPredictionsTable`, `probe_live()`, `eval_heldout_panels()`, `extract_pre_revelation_queries()`.
- `src/baselines.py` — `B0OracleComparator`, `BBayesObsComparator`, `B1MemorylessLearner`, `B1TimeOnlyLearner`, `B2SymbolicLearner`, `B3GRUOnlineLearner` (CPU NumPy reference + MLX Metal).
- `src/run_gate0.py` & `configs/gate0_sanity.yaml` — Clean-SHA Gate 0 sanity runner and locked config.
- `tests/test_world_oracle.py`, `tests/test_leakage_and_invariants.py`, `tests/test_student_contract.py` — `24/24` passing.
- `runs/gate0_20261203T082645Z/{metrics.json,manifest_run.json}` — Official clean-SHA evidence (`<= 15 KiB` total).

### Independent `/swarm` Criticism Synthesis
- **`design-critic` (pre-implementation):** Identified the `T-BPTT=8` vs. `d >= 8` write-path blind spot, the `direct_inside(C, X)` type-shortcut trap in `WORLD.md` §4, `P_pending` pre-revelation recomputation semantics, and explicit `B_bayes_obs` prior declarations — all incorporated into WP-00/WP-01 before running official sanity.
- **`gate0-critic` (post-run blind review, no preferred verdict):** Independently audited all source, tests, and raw `metrics.json`/`manifest_run.json`; confirmed `TraceOracle` independence, `24/24` tests, `2.38e-7` CPU/MLX parity, and OS restart parity; independently flagged the `0.527` unseen-appearance collapse, `B_bayes_obs`'s Phase C `EXOGENOUS_MOVE` gap, seed 103's `1.329` NLL miscalibration, the `delay==0` `INVALID` `OPEN` quirk, and CPU wall-time headroom; rendered an independent **PASS (with 2 critical pre-Gate-1 caveats)**.

**Gate 0 deliverable status:** **READY FOR GATE 0 SCIENTIFIC REVIEW.** Gate 1 (`WP-02`/`WP-03`) has NOT been implemented or executed.
