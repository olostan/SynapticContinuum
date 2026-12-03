# EXP-0006 — Longitudinal Measurement, Evaluation Modes, Reset Ablations, and Statistical Protocol

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03; B1–B4 review corrections applied).**
Every claim requires **chronological trajectory evidence**, matched-information baselines, exact non-mutating evaluation isolation, and boundary-aligned causal interventions. No empirical data exist yet.

## 1. Locked Quantitative Gate 0 Pass/Fail Criteria (B4)

Before Gate 0 is declared PASS (and before any Gate 1 authorization is requested), Gate 0 executes a bounded `<= 5 minute` verification suite on **validation seeds `[101, 103, 107]`**:
1. **World, `TraceOracle` & Leak Suites:** All golden fixtures (`G1`, `G1b`, `G2`, `G3`, `G4_same_frame`), state invariants, `TraceOracle` fuzz parity, and deliberately failing leak/chronology tests pass (`0` failures).
2. **Contract Parity:** `probe()` state-hash mutation = `0`; `snapshot()/restore()` bit-exact on CPU and `max_abs_diff <= 1e-5` on MLX (including `>= 50` post-resume updates).
3. **Locked Quantitative Learnability Thresholds (Balanced Binary Hard Paired `S1` Validation Subset, `>= 200` occluded-carry queries/seed, 50/50 class balance, `d >= 8` distractors):**
   - Must hold on **every** validation seed in `[101, 103, 107]` (reported per-seed and mean; thresholds locked before scoring; any adjustment requires explicit logged rationale before results):
     - `B1_memoryless` balanced accuracy **`<= 0.55`** per seed (mean `<= 0.53`).
     - `B1_time_only` balanced accuracy **`<= 0.55`** per seed (verifies no timestamp/schedule shortcut).
     - `B3_gru_online` balanced accuracy **`>= 0.70`** per seed (mean `>= 0.75`).
     - Absolute gap `B3_gru_online - B1_memoryless` **`>= 0.15`** per seed.
   - **Separate Chance & Ceilings:** Report `random_chance = 0.50`, `B2_symbolic` observable-information ceiling (require `>= 0.85` on `S1`), and `B0_oracle` privileged hidden-state ceiling as separate rows. Never conflate `B0_oracle` with the observable ceiling.
   - **Abort rule:** If any criterion fails, **STOP**, diagnose the world/feedback/baseline bug, and do not proceed to Gate 1.

## 2. Two-Mode Evaluation Protocol (B1 — Resolving Held-Out Underdetermination)

Every checkpoint evaluation cleanly separates two distinct measurement outcomes — never querying a live checkpoint directly with unknown held-out world entities:

### Mode A — Live-State Retention Probes (`probe_live`)
- Queries the live learner on entities with **known observable history in the current lifetime** (especially delayed occluded queries after `d >= 8` intervening events).
- Oracle labels are evaluator-only; `entity_refs` uses `(appearance_vec, coarse_type)` only.
- **Invariant:** `sha256(student.snapshot())` before and after `probe_live` MUST be identical.

### Mode B — Independent Frozen Held-Out Scenario Rollouts (`eval_heldout_panels`)
- Each held-out scenario `s` in `panel_A`, `panel_B`, and `panel_transfer` is a sealed tuple `(obs_prefix: list[ObservationEvent], query_type, entity_refs, oracle_label, bayes_obs_posterior)` containing the complete legal observation prefix (including initial appearance references) and **zero** hidden oracle initial state.
- **Isolation & Clone Discard Protocol:** For each scenario `s`:
  1. `snap_live = student.snapshot()`; `H_before = sha256(snap_live)`.
  2. Instantiate an isolated clone `clone = restore(snap_live)` (in an isolated evaluator boundary with zero shared mutable state, RNG, replay buffer, or `norm_state`).
  3. **Clone Working-State Initialization:**
     - **Primary standardized transfer (`clone_reset_transient`):** Reset transient working buffers (`clone.h = 0, clone.E = 0, clone.B_bptt = empty, clone.P_pending = empty`) while retaining durable learned state (`m, p, W, M_ep` according to the arm).
     - **Optional secondary transfer (`clone_carried_state`):** Retain `clone.h` from `snap_live` (logged separately to test live-working-state interference).
  4. **Prefix Plasticity Policy (Zero `feedback()` Calls):**
     - **Primary frozen durable-knowledge transfer:** Freeze `W`, `theta_opt`, local plastic weights `p`, `M_ep` writes, and `norm_state` during `s.obs_prefix`; permit ordinary working-state updates (`h`, `m`) across `s.obs_prefix`.
     - **Optional zero-feedback adaptation arm:** Explicitly labeled separate arm allowing unsupervised local plasticity `p` during `s.obs_prefix` (still zero feedback labels). Any test supplying feedback labels is a separate adaptation test, never frozen transfer.
  5. Feed `s.obs_prefix` via `clone.observe(...)`, call `clone.probe(s.query_type, s.entity_refs)`, record logits, and **discard `clone`**.
  6. Assert `sha256(student.snapshot()) == H_before` (zero live mutation).
- **Unknown-identity calibration fixture:** Include scenarios querying an `appearance_vec` never observed in `obs_prefix`; verify calibrated near-prior entropy rather than hallucinated relations.

## 3. Gate 1 Chronological Lifetime Schedule & Predeclared Primary Endpoints (B2, B4)

Gate 1 runs ONE continuously maintained from-scratch learner per seed across blockwise unannounced phases (jittered `±15%` per seed; exact config committed in `configs/locked_plan.yaml` before screening):
- **Phase A (`~1,000 ± 15%` obs):** Rule A.
- **Phase B (`~1,000 ± 15%` obs):** Unannounced shift to Rule B.
- **Phase C (`~5,000 ± 15%` obs):** Rule B + distractors, delayed gaps, boundary entity introductions, and occasional hidden moves.
- **Phase D (`~3,000 ± 15%` obs):** Block `D1` (`~1,500 ± 15%` obs, unannounced Rule A revisit) → Block `D2` (`~1,500 ± 15%` obs, unannounced Rule B revisit + novel compositions).

**Predeclared Primary Confirmatory Endpoints (2):**
1. **Delayed-Occluded Rule A Retention (`F_A_delayed`):** Balanced accuracy on `panel_A` delayed occluded probes (`d >= 8` distractors) at end of Phase C and during Block D1 revisit, plus forgetting delta `acc(end Phase A) - acc(end Phase C)`.
2. **Delayed-Occluded Rule B Adaptation (`AUC_B_delayed` & `L_adapt`):** Area under the post-evidence `panel_B` delayed-occluded balanced accuracy curve across Phase B, plus observations to cross `>= 0.70` (`unreachable` recorded intact, never dropped).

**Secondary / Diagnostic Metrics:**
- `panel_transfer` unseen-appearance / depth-2 balanced accuracy, cross-entropy (NLL), and Brier calibration (including pre-evidence / irreducibly ambiguous probes scored strictly against `B_bayes_obs`).
- Block D1 recovery speed (`R_A`).
- **Last-event copying diagnostic:** Separate immediate-cue probes from delayed occluded probes (`d >= 8`).
- **Full compute & memory Pareto accounting:** `|W|`, `|p|`, `bytes(h, m, p, E)`, `bytes(M_ep)`, `forward_macs_obs`, `forward_macs_bptt`, `backward_macs`, `plastic_macs`, `bptt_seq_evals`, wall time, and peak RSS.

## 4. Separated Reset Ablations & OS Process-Restart Test (B3)

Every reset arm executes at the **exact pre-step boundary** immediately after phase-end `probe()` and before the first `observe()` of the next phase. **Anti-reintroduction rule:** Any reset of `h`, `m`, `p/E`, or `W` MUST simultaneously clear `B_bptt` and invalidate `P_pending` (`full_reset` also resets `norm_state`) so pre-reset states cannot leak back into `W` or `p` on the next `feedback()`.

| Arm | What Is Reset | What Is Retained | Attribution Target |
|---|---|---|---|
| `uninterrupted_lifetime` | Nothing | Full `S` | Primary continuous learner |
| `reset_fast_h` | `h=0`, `B_bptt`, `P_pending` | `m, p, E, W, theta_opt, M_ep, norm_state` | Fast working state vs durable state |
| `reset_slow_m` | `m=0`, `B_bptt`, `P_pending` | `h, p, E, W, theta_opt, M_ep, norm_state` | Cross-phase utility of slow state `m` |
| `reset_plastic_p_E` | `p=0, E=0`, `B_bptt`, `P_pending` | `h, m, W, theta_opt, M_ep, norm_state` | Local plasticity/eligibility causality (separated from optimizer!) |
| `reset_opt` | `theta_opt` reinit, `B_bptt`, `P_pending` | `h, m, p, E, W, M_ep, norm_state` | Online optimizer momentum causality |
| `reset_W_only` | `W, theta_opt` reinit, `B_bptt`, `P_pending` | `h, m, p, E, M_ep, norm_state` | Learned weights vs local plastic/working/episodic memory |
| `frozen_W` (`S_frozen_weights`) | `eta_W = 0` from `t=0` (optional `S_frozen_W_postA` post-Phase A) | `h, m, p, E` active | Adaptation without weight gradients |
| `full_reset` | Full `S` reinit (incl. `norm_state`) | Nothing | Lifetime continuity vs fresh start |
| `exact_crash_resume` | **Actual OS subprocess exit & reload** from `RunnerCheckpoint` at `obs = [500, 1500, 4000, 8000]` | Full `RunnerCheckpoint` | Verified across `>= 50` post-resume `observe`/`feedback`/`probe` steps (CPU bit-exact; MLX `<= 1e-5` on logits & `UpdateRecord`) |
| `sim_pause` vs `hidden_world_advance` | Wall-clock pause (sim clock halted) vs unseen exogenous world advance | Full `S` | Clock-halt reliability vs partial-observability inference |

## 5. Boundary-Aligned State-Transplant Pilot (Gate 1 Elementary Pilot; B3)

- **Donor selection:** Capture donor and recipient at the **exact same pre-step boundary** (`before observe(t_iv)`), within the **same phase** and **matched visible frame / query context** at `t_iv`, differing strictly in **prior occluded history** (e.g., Donor observed `PUT(X0, C0)` before occlusion; Recipient observed `PUT(X1, C0)`).
- **Arms on identical future external stream `obs_{t_iv .. t_iv+32}` (zero query-label leakage):**
  1. `I0_sham` (donor = self; verified `max_abs_diff < 1e-5`, flip rate `0.0`).
  2. `I1_irrelevant_donor` (donor differs only in an occluded distractor unrelated to the queried target; tests specificity).
  3. `I2_counterfactual_donor` (donor has opposite occluded target history; component-isolated `h`-only, `m`-only, `p`-only transplants).
- **Outcomes at `k = 1, 2, 8, 32`:** Report **directional counterfactual flip rate** (flips toward donor's occluded belief, not random breakage), `|delta_logit|`, and held-out NLL delta.

## 6. Disjoint Seeds, Descriptive 5-Seed Framing & Provenance (B4)

- **Strictly disjoint whole-trajectory seed sets (zero overlap):**
  - Gate 0 / Tuning / Validation: `[101, 103, 107]` (validation templates only)
  - Gate 1 Screening: `[11, 23, 37]` (3 independent lifetimes)
  - Gate 1 Confirmatory (untouched): `[41, 53, 61, 67, 71]` (5 **strictly disjoint** independent lifetimes)
  - Sealed held-out panel world seeds: `[211, 223, 227, 229, 233]` (generated once via `split_manifest.json` SHA-256 without inspection)
- **Exploratory demotion rule:** Reusing screening seeds `[11, 23, 37]` in final aggregates or modifying `configs/locked_plan.yaml` after screening MUST be logged in `AMENDMENTS.md` and tagged `EXPLORATORY` in `metrics.json` and `REPORT.md`.
- **Descriptive 5-seed framing & anti-equivalence rule:** Five trajectories constitute a **small descriptive pilot**, not a high-powered equivalence test. Report all 5 per-seed values, paired differences `Delta_i`, mean/median, min–max, sign count (e.g., `4/5`), and descriptive bootstrap 95% CI over seeds. **Never** claim equivalence from nonsignificance (state *"inconclusive / no consistent advantage observed"*).
- **Missing/failed arms:** Every predeclared arm/seed MUST appear in `metrics.json` and `REPORT.md` with status (`COMPLETED | FAILED_DIVERGED | ABORTED_BUDGET | NOT_RUN`), failure step, and explicit denominator (`k/5`). No post-hoc selection of winning checkpoints or memory policies.
- **Clean committed SHA requirement:** Official Gate 0 and Gate 1 runs MUST abort if `git status --porcelain != ""` (`git_dirty: false`) unless `--allow-dirty-exploratory` is passed (which forces `EXPLORATORY_DIRTY`). Every run emits `runs/<run-id>/manifest_run.json` containing the 40-char `git_sha`, exact CLI command, `locked_plan.yaml` SHA-256, `split_manifest.json` SHA-256, per-seed stream hashes, external `$SC_ARTIFACT_ROOT` checkpoint SHA-256 manifest, and hardware/OS/Python/NumPy/MLX versions.
