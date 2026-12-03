# EXP-0006 — Longitudinal Measurement, Reset Ablations, Interventions, and Statistical Protocol

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03 for Gate 0 & Gate 1).**
This experiment cannot be judged from a final-score bar chart, an activity plot, or short reset trials. Every claim requires **chronological trajectory evidence**, matched-information baselines, non-mutating held-out probes, and boundary-aligned causal interventions. No empirical data exist yet.

## 1. Gate 0 Evaluation Protocol (Sanity, Leakage, and Learnability)

Before any Gate 1 lifetime run is authorized, Gate 0 executes a bounded `< 5 minute` verification suite:
1. **World & Oracle Unit Suite:** Golden examples `G1`, `G1b`, `G2`, `G3` (see [WORLD.md](WORLD.md)); exhaustive small-state invariant checks (acyclicity, conservation, no teleport, deterministic ordering); impossible-action rejection.
2. **Deliberately Failing Leak Suite:** Confirms test harness catches and fails injected `parent_id` leaks, seed-only template collisions, mutating `probe()` implementations, and transductive normalization.
3. **Learnability Sanity (`S0` and `S1`, 1–3 screening seeds):** Run `B0_oracle`, `B1_memoryless`, `B2_symbolic`, and `B3_gru_online` on short occluded containment streams (`N=3` and `N=5`).
   - **Pass criterion:** `B1_memoryless` remains near chance on occluded carry probes; `B3_gru_online` reliably learns occluded containment above chance and approaches `B2_symbolic` on held-out `S1` templates; zero state-hash mutation on `probe()`.
   - **Abort criterion:** If `B1_memoryless` solves occluded probes (leakage/trivial world) or `B3_gru_online` fails basic containment (broken observation/feedback), **STOP** and fix/amend the world before proceeding to Gate 1.

## 2. Gate 1 Chronological Lifetime Schedule

Gate 1 tracks **ONE continuously maintained learner instance** per independent seed across a single chronological stream (provisional counts below; exact counts pre-locked in `configs/locked_plan.yaml` after Gate 0 smoke):

| Phase | Provisional Length | World Regime | Scientific Measurement Target |
|---|---:|---|---|
| **Phase A** | `~1,000` obs | Rule A (standard carry), occlusion, gaps `d in {0, 8, 32}` | Initial acquisition AUC, compositional transfer on disjoint Rule A templates |
| **Phase B** | `~1,000` obs | Unannounced shift to Rule B (tagged carrier drops contents on `MOVE`) | Adaptation lag (obs to cross `0.70` balanced acc on Rule B), resistance to anchoring vs last-event copying |
| **Phase C** | `~5,000` obs | Interference, mixed contexts, partial cues, new entity appearances, delayed consequences, occasional hidden moves | Long-horizon stability, memory retention under interference, calibration under partial observability |
| **Phase D** | `~3,000` obs | Disjoint novel compositions (depth 2, unseen pairs) + explicit revisit to Rule A and Rule B contexts | Catastrophic forgetting of Rule A, recovery speed on A revisit, novel compositional transfer |

### Non-Mutating Periodic Probe Checkpoints
At predeclared cumulative observation checkpoints `obs = [0, 100, 250, 500, 1000, 1250, 1500, 2000, 3500, 5000, 7000, 8500, 10000]`:
- Snapshot state hash `H_before = sha256(student.snapshot())`.
- Evaluate read-only `student.probe()` on three frozen held-out panels (disjoint causal templates and appearance pools, **zero** feedback applied):
  1. `panel_A`: held-out Rule A occluded containment & direction asymmetry
  2. `panel_B`: held-out Rule B contradictory-carry & delayed revision
  3. `panel_transfer`: held-out unseen entity pairs, role permutations, and depth-2 nesting
- Assert `sha256(student.snapshot()) == H_before` (strictly non-mutating).

## 3. Primary Metrics & Anti-Shortcut Diagnostics

For every checkpoint and independent trajectory seed, compute:
1. **Balanced Accuracy & Probabilistic Calibration:** Balanced accuracy, cross-entropy (NLL), and Brier score on `panel_A`, `panel_B`, and `panel_transfer`, alongside chance and `B0_oracle` ceiling.
2. **Head-to-Head Learning Curve AUC:** Area under balanced accuracy and negative log-loss curves vs. cumulative experienced observations (not wall-clock time).
3. **Adaptation Lag (`L_adapt`):** Cumulative observations after the Phase A→B transition required to reach a predeclared held-out `panel_B` threshold (`>= 0.70` balanced accuracy, or `unreachable` if never crossed).
4. **Catastrophic Forgetting (`F_A`) & Recovery (`R_A`):**
   - `F_A = acc(panel_A at end of Phase A) - acc(panel_A at end of Phase B / Phase C)`.
   - `R_A` = observations in Phase D revisit required to recover `>= 90%` of pre-shift `panel_A` accuracy.
5. **Posterior Correction vs. Last-Event Copying Diagnostic (Lesson from EXP-0007 H6):**
   - Explicitly separate probes where the most recent visible event directly names the target entity from **delayed occluded probes** where the target has been occluded across `d >= 8` intervening distractor events.
   - Report accuracy on both subsets separately; a learner that only copies the last visible event/label will fail delayed occluded probes and will be flagged as a shortcut.
6. **Resource & Cost Accounting (Pareto, Not Success):** Total FLOPs/MACs, online gradient steps, local plastic steps, replay draws, model parameter bytes, explicit episodic memory bytes (`M_ep`), wall-clock time (train and probe), and peak process RSS.
7. **Explanatory Dynamics (Diagnostic Only, Never Success Metrics):** `h`/`m`/`p` norm, effective rank, weight/plasticity drift, update counts, and NaN/divergence flags.

## 4. Mandatory Gate 1 State-Reset, Interruption, and Replay Ablations

On the **exact same seeded chronological world streams**, run paired comparator arms:

| Arm | What Is Reset / Modified | Scientific Purpose |
|---|---|---|
| `uninterrupted_lifetime` | Nothing reset across Phases A→D | Primary persistent-learner condition |
| `reset_fast_h_retain_weights` | Reset `h = 0` at phase boundaries (and periodic intervals); retain `m, p, W, theta_opt, M_ep` | Isolates contribution of fast working state vs slow/plastic/weight memory |
| `reset_slow_m_retain_weights` | Reset `m = 0` at phase boundaries; retain `h, p, W, theta_opt, M_ep` | Tests whether slow state `m` actually carries cross-phase utility |
| `reset_plastic_opt_retain_memory` | Reset `p, E, theta_opt` at phase boundaries; retain `W` and allowed `M_ep` | Isolates local plasticity & optimizer momentum from durable weights |
| `full_reset` | Reinitialize `h, m, p, W, theta_opt, M_ep, E` at each phase boundary | Measures whether lifetime continuity helps or hurts (negative transfer) vs fresh start |
| `bounded_replay` vs `oracle_replay` | `B4_gru_replay` (bounded strong eviction) vs `B4_oracle_replay` (unbounded balanced replay) | Bounds how much forgetting is solvable by replay alone |
| `exact_crash_resume` | Kill process and reload from `snapshot()` at predeclared ticks (`obs = 500, 1500, 4000, 8000`) | Verifies H6 exact state/optimizer/RNG/cursor parity vs uninterrupted run |
| `sim_pause` vs `hidden_world_advance` | Compare wall-clock pause (sim tick halted, zero drift) against observation gap where hidden world advances unseen | Separates clock-halt engineering reliability from partial-observability inference |

## 5. Boundary-Aligned Causal Interventions (Gate 1 Pilot & Gate 2 Expansion)

Following EXP-0007's H7 state-boundary lesson, every state intervention MUST satisfy:
1. **Exact State-Boundary Alignment:** Capture and inject candidate state components `(h, m, p, M_ep)` at the **exact same pre-step boundary** `t_iv` (before `observe(t_iv)`). Verify **self-transplant parity** (`donor = self` yields `max_abs_diff < 1e-5` on all downstream logits).
2. **Matched Future Stream & Sham Control:** After intervening at `t_iv`, continue both intervened and control clones through the **exact same future external observation stream** with zero hidden-world modification. Include `I0_sham` (snapshot + identical re-injection, expected delta = `0.000`).
3. **Multi-Offset Downstream Consequences:** Measure paired prediction flip rate, mean `|delta_logit|`, and held-out NLL change at offsets **`k = 1, 2, 8, 32`** steps after `t_iv` (not merely immediate `k=0` readout sensitivity). An effect that vanishes by `k=1..2` is reported as **transient propagation only**, not durable causal memory.

*(Gate 3 silent-evolution controls — independently varying observation gap `d in {0, 8, 32, 128}` and internal steps `k in {0, 1, 8, 32, 128}` against freeze, analytical decay, noise, and equal-compute replay — are deferred until Gate 3 is authorized.)*

## 6. Statistical Protocol & Reporting Discipline

- **Independent trajectories only:** Screening uses **3** independent whole-lifetime seeds `[11, 23, 37]`; confirmatory uses **5** independent whole-lifetime seeds `[11, 23, 37, 41, 53]`; tuning uses `[101, 103]` strictly on validation templates. Never pool correlated checkpoints from one trajectory as independent samples.
- **Uncertainty quantification:** Report per-seed values, mean ± std, and paired differences (`S_persistent - B3_gru_online`, `S_persistent - B4_gru_replay`) with bootstrap 95% confidence intervals over **seeds**.
- **Provenance:** Log git SHA, dirty flag, hardware/OS/Python/NumPy/MLX versions, exact CLI command, split hashes, world stream hashes, online update logs, and checkpoint SHA-256 digests. Store compact JSON/CSV aggregates (`<= 1 MiB` per file) in `runs/<run-id>/`; keep bulky checkpoints outside Git under `$SC_ARTIFACT_ROOT/EXP-0006/<run-id>/`.
- **Negative results intact:** If `B3_gru_online` or `B4_gru_replay` matches or outperforms `S_persistent`, report the full paired evidence honestly without post-hoc hypothesis rewriting.
