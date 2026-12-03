# EXP-0006 — Persistent Adaptive Microcosm: Preregistered Scientific Design

**Status: DESIGN ONLY / NOT RUN.** Original design 2026-10-24; refreshed 2026-12-03 following merged [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`) and [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md). Independent Principal Researcher review and approval are required before implementation and before each subsequent scientific gate. Follow [../../EXPERIMENTATION.md](../../EXPERIMENTATION.md) and [../../FOUNDATIONS.md](../../FOUNDATIONS.md). This experiment is separate from [E006-live-feedback](../E006-live-feedback.md) (proposal), [EXP-0005](../EXP-0005-scientific-simulation-substrates/SPEC.md) (design-only substrate study), and [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (completed MLX semantic-inheritance study).

## 1. Primary Scientific Question and Falsification

**Primary question (one sentence):**
> Can ONE continuously maintained learner, moving through a chronological partially observed and nonstationary world, incrementally alter its own persistent parameters/plastic state, retain and revise useful relational knowledge across thousands of experiences, and outperform or reveal different tradeoffs from serious same-information GRU/SSM, symbolic-belief, and bounded episodic/replay alternatives?

**Primary falsification (one sentence):**
> If a same-information time-aware GRU/SSM or GRU+bounded-replay baseline equals or exceeds the persistent learner on held-out relational generalization, A→B→A retention/adaptation, and boundary-aligned causal interventions (or if apparent gains vanish after matching compute, feedback, and leakage controls), then the proposed persistent/plastic mechanism is unnecessary in this regime and the null hypothesis **H0** stands.

### Scope and Non-Claims
The tiny causal world is an **experimental instrument**, not a game, product, or benchmark leaderboard. We do **not** claim thought, subjective experience, consciousness, biological fidelity, or general real-world cognition. A high benchmark score, constant nonzero activation, animation, large hidden state, fluent language explanation, or successful checkpoint reload alone is **not** a scientific success. The null result that `GRU + bounded replay` suffices is a valuable, reportable outcome.

### Constraints Inherited from EXP-0007 (and EXP-0001–0004)
- **EXP-0007 (`581d556`):** Raw frozen Qwen features (`0.6B`, `9B`, `27B` dense, `35B-A3B` MoE) did not establish semantic-transfer superiority over exact oracle numerical factors (`R0_scratch_attr` was a privileged ceiling, not a matched sensory baseline). Short 9-step reset episodes and frozen-parameter distractor sweeps (`D=1024`) are **not** a continuous lifetime (`100/1k/10k` continual streams and reset regimes were explicitly **NOT RUN**). Simple episodic lookup failed at `D=16/64` due to FIFO eviction and at `D=256..1024` due to dense softmax dilution — design-specific weaknesses, not proof that neural memory wins. Surgical retrieval interventions (`H7`) showed transient `k=1..2` propagation (`4%` final-probe flips), not durable memory. Naive frozen-block recurrence (`H4`) drifted/collapsed.
- **EXP-0001 / EXP-0002:** Explicit timestamp shortcuts can mask trace effects and uncalibrated idle-time computation degraded performance (EXP-0001); sustained homeostatic activity and causal sensitivity of internal events do not establish semantic autonomy (EXP-0002).
- **EXP-0003 / EXP-0004:** Native C++ engines validate scheduling/CSR performance, not cognitive semantics; do not import LIF dynamics into EXP-0006 merely for speed.

### Operational Definitions
- **Persistent operational identity:** ONE learner instance persists across an entire chronological lifetime `S = (h, m, p, W, theta_opt, M_ep, E, rng, step_meta, schema_version)` without hidden resets between short episodes, without re-encoding a text transcript, and with deterministic checkpoint/resume.
- **Fast working state (`h`), slow latent state (`m`), local plastic state (`p`/`E`), trainable weights (`W`/`theta_opt`), and bounded explicit episodic memory (`M_ep`):** Distinct persistence substrates explicitly separated and independently ablated (see [STUDENT.md](STUDENT.md)).
- **Experience-based development:** Online updates driven strictly by observable events and allowed feedback that improve teacher-free held-out relational prediction, calibration, retention, or adaptation lag. Weight norm, entropy, or oscillation is not learning.
- **Continuity under interruption:** Four distinct conditions that must never be conflated: (i) observation gap with world frozen vs unseen world advancing; (ii) wall-clock pause (simulated clock halted, zero state change); (iii) crash/restart restoring exact `(h, m, p, W, theta_opt, M_ep, E, rng)` and world cursor; (iv) deferred Gate 4 teacher outage/withdrawal.

## 2. Phase-Gated Program (Near-Term Focus vs. Deferred Gates)

EXP-0006 preserves its full original scientific scope (hypotheses H0–H6), but **strictly stages execution** so each gate must pass before any later gate is authorized:

| Gate | Status | Scientific Focus | Entry / Trigger Criterion |
|---|---|---|---|
| **Gate 0** | **NEAR-TERM FOCUS** (pending design GO) | World correctness, independent oracle, leak-proof disjoint templates, and learnability baselines (`B0`–`B3`). No pretrained LLM, no teacher, no silent evolution. | Design review GO on PR #16. |
| **Gate 1** | **NEAR-TERM FOCUS** (first scientific milestone) | **One continuous chronological lifetime** (`A → B → Mixed/Interference → Transfer & A/B Revisit`, ~10k observations) with online plasticity/gradients, non-mutating periodic probes, state-reset ablations, crash/resume parity, and matched `GRU` / `GRU+replay` / `episodic` comparators. | Gate 0 PASS (world invariants, zero leakage, baseline learnability confirmed). |
| **Gate 2** | **DEFERRED** (conditional) | Causally meaningful retrieval and learned modulation: boundary-aligned surgical interventions (`k=1, 2, 8, 32+` offsets) with sham, transplant, and pathway ablations. | Gate 1 demonstrates genuine online learning and retention beyond last-event label copying. |
| **Gate 3** | **DEFERRED** (conditional) | Silent autonomous evolution (`evolve(dt)`): test whether internal computation during observation gaps improves calibration/inference over matched-compute freeze/decay/noise/replay controls. | Gate 1/2 pass and an explicit hypothesis motivates idle-time compute. |
| **Gate 4** | **DEFERRED** (conditional) | Optional semantic inheritance (learned bridge, not raw frozen features) and/or sparse local LLM teacher (oMLX/Qwen or Ollama) with paused sim time, deterministic validation, and teacher withdrawal. | Gate 1 teacher-free learning succeeds and a distinguishable teacher/bridge hypothesis is preregistered. |
| **Gate 5** | **DEFERRED** (conditional) | Scaling ladder (`N=12..24`, depth 3–4, longer horizons) and optional pretrained perception/LoRA sources with unchanged learned parameterization. | Earlier gates show credible mechanism advantage with bounded memory/compute growth. |

## 3. Competing Preregistered Hypotheses

Near-term Gate 0/1 primarily tests **H0, H1, H3, and H6**; **H2, H4, and H5** are preserved from the original EXP-0006 design and gated to Gates 2–5.

- **H0 (Null / Strong Alternatives — Active in Gates 0–5):** A same-information time-aware GRU/SSM, GRU+bounded-replay, strong episodic memory, or explicit symbolic tracker matches or exceeds the persistent learner on held-out relational generalization, A→B→A retention/adaptation, and causal interventions once observable inputs, update budgets, parameter/memory costs, and leakage controls are matched.
- **H1 (Relational Induction & Compositional Generalization — Active in Gates 0–1):** Using variable-entity shared encoders (no fixed ID-indexed slots), a learner trained on restricted causal templates generalizes to disjoint held-out role permutations, entity compositions, and occluded containment updates beyond memoryless baselines. *Falsifier:* Fails to beat `B1_memoryless` on disjoint templates, or succeeds only when hidden parent/relation truth leaks into observations.
- **H3 (Continual Online Adaptation & Retention — Primary Gate 1 Hypothesis):** Over a single uninterrupted chronological lifetime (`A → B → Mixed → Transfer & A/B Revisit`) without teacher intervention or hidden episode resets, a persistent learner with fast/slow/plastic state incrementally adapts to contradictory rule B and retains or rapidly recovers rule A better (or with a strictly characterized accuracy/memory/compute Pareto tradeoff) than matched online GRU, GRU+strong-replay, and state-reset controls. *Falsifier:* Adaptation is merely within-episode last-event label copying, old rule A collapses outside retention bounds relative to GRU+replay, or resetting slow/plastic state (`reset_slow_m`, `reset_plastic_opt`) does not degrade long-horizon performance.
- **H6 (Exact Interruption & State-Boundary Reliability — Active in Gate 1):** Lossless checkpoint+resume reproduces an uninterrupted deterministic CPU reference run (and matches MLX within documented numerical tolerance) across `(h, m, p, W, theta_opt, M_ep, E, rng)` and world cursor; simulated clock pause produces zero state drift; read-only probes mutate zero state bytes. *Falsifier:* Any silent state/optimizer/RNG divergence or probe mutation. **H6 is engineering reliability, not cognition.**
- **H2 (Endogenous Idle-Time Utility — Deferred to Gate 3):** Under matched observations, elapsed world time, and total compute, autonomous `h/m` evolution during observation gaps improves downstream calibration or inference over freeze, analytical decay, noise, event-only, and equal-compute replay controls. *Falsifier:* No gain after equalizing compute, or degradation as in EXP-0001.
- **H4 (Sparse External Teacher / Semantic Bridge — Deferred to Gate 4):** Checkpointed, simulator-validated local LLM curriculum/feedback (or a learned low-rank/contrastive semantic bridge) improves *teacher-free* held-out acquisition/retention beyond matched deterministic oracle feedback, random/shuffled feedback, and scratch controls. *Falsifier:* Benefit vanishes under matched exposure/compute or collapses upon teacher withdrawal.
- **H5 (Architecture-Unchanged Scaling — Deferred to Gate 5):** Unchanged learned parameterization transfers to larger object sets (`N=12..24`), deeper nesting (depth 3–4), and longer horizons without fixed-ID slot expansion. *Falsifier:* Requires adding per-ID slots or retraining from scratch.

## 4. Core Experimental Comparators (Gate 0 & Gate 1)

To avoid a bloated Cartesian matrix, Gate 0 and Gate 1 focus on a tight, high-information comparator set sharing **identical student-visible observations, timestamps, and online feedback opportunities** (see [STUDENT.md](STUDENT.md) for exact equations and byte accounting):

1. **`B0_oracle` (Privileged Truth Ceiling):** Independent simulator ground-truth oracle. Has hidden state access; **never** treated as a fair competing learner.
2. **`B1_memoryless`:** MLP over current visible observation frame only. Detects trivial single-frame leakage or memory-free shortcuts.
3. **`B2_symbolic` (Disclosed Privileged-Rule Tracker):** Deterministic symbolic belief tracker observing the exact same masked stream, with **explicitly disclosed** hand-coded world-rule A (and optionally an explicit rule-change detector variant). Not a fair learned neural baseline; establishes the rule-known partial-observability ceiling and exposes how hand-coded rules break when rule B arrives.
4. **`B3_gru_online` (Primary Strong Neural Baseline):** Trainable time-aware GRU (and optional diagonal SSM `B3_ssm_online`) with variable-entity set encoder, explicit elapsed-time input `dt`, matched parameter count, and **matched online gradient updates** (`W`, `theta_opt`) across the full lifetime.
5. **`B4_gru_replay` & `B4_episodic` (Strong Memory/Replay Competitors):**
   - `B4_gru_replay`: `B3_gru_online` augmented with a bounded episodic replay buffer using **strong retention/eviction** (reservoir or surprise/recency-stratified eviction — explicitly **not** FIFO-only) and matched replay update budget.
   - `B4_episodic`: Non-parametric / key-value episodic retriever with **top-k sharpened retrieval and LRU/salience eviction** (explicitly avoiding EXP-0007's FIFO and dense softmax dilution failure modes).
   - Optional upper bound in Gate 1: `B4_oracle_replay` (unbounded/oracle-stratified replay ceiling) to bound how much forgetting is solvable by replay alone.
6. **`S_persistent` (Candidate Persistent Learner + Focused Ablations):** Fast working state `h`, slow state `m`, optional local plastic weights/eligibility `p`/`E`, and online trainable weights `W`/`theta_opt` over the same variable-entity encoder. Focused ablations:
   - `S_fast_only` (slow state `m` disabled)
   - `S_slow_only` (fast working state `h` bypassed)
   - `S_no_plasticity` (online gradient `W` only, local `p`/`E` disabled)
   - `S_frozen_weights` (after optional warmup, online `W` frozen; tests pure activation/plastic state)
7. **Lifetime State-Reset & Interruption Arms (Gate 1):** Applied on identical chronological streams to `S_persistent` and `B3_gru_online`:
   - `uninterrupted_lifetime`
   - `reset_fast_h_retain_weights`
   - `reset_slow_m_retain_weights`
   - `reset_plastic_opt_retain_memory`
   - `full_reset` (at phase boundaries)
   - `exact_crash_resume` (periodic kill/reload parity check)

*(Gate 3 silent-evolution controls — freeze, analytical decay, noise, equal-compute replay — are defined in [MEASUREMENT.md](MEASUREMENT.md) and deferred until Gate 3.)*

## 5. Statistical Plan, Seeds, and Primary Metrics

- **Experimental unit:** One complete independently seeded chronological learner trajectory (`~10k` observations in Gate 1). **Never** treat repeated checkpoints along one trajectory as independent seeds.
- **Preregistered seeds:**
  - Screening trajectories: `[11, 23, 37]` (3 independent lifetimes)
  - Confirmatory trajectories: `[11, 23, 37, 41, 53]` (5 independent lifetimes)
  - Hyperparameter/architecture tuning: `[101, 103]` (validation templates only; locked before held-out)
  - Held-out evaluation world seeds: `[211, 223, 227, 229, 233]`
- **Disjoint splits:** Train, validation, and held-out sets are disjoint on **causal templates** (action sequences, entity-role permutations, appearance assignments, nesting structures), not RNG seeds alone.
- **Primary metrics (all scored teacher-free on read-only held-out probes):**
  1. Held-out relational balanced accuracy and cross-entropy / Brier score (calibrated belief probabilities).
  2. Head-to-head **AUC of longitudinal learning curves** across experience count (not merely final accuracy).
  3. **Adaptation lag** after A→B rule shift (observations required to cross predeclared accuracy/calibration threshold on rule B).
  4. **Catastrophic forgetting & recovery** on rule A (accuracy immediately before B minus accuracy after B and after interference; recovery speed on A revisit).
  5. **Posterior revision vs. last-event copying check:** accuracy on delayed occluded inferences where the last visible event alone is ambiguous or contradicts the cached surface label.
  6. **Causal intervention effect** (boundary-aligned state ablation/transplant minus `I0_sham` across future offsets `k=1, 2, 8, 32+`).
- **Resource & Pareto accounting:** Record total FLOPs/MACs, online learning updates, model parameter bytes, explicit episodic memory bytes, wall-clock time, and peak RSS. Report paired per-seed differences with bootstrap 95% CI over independent trajectory seeds.
- **Exploratory promise threshold (not a proof of cognition):** A candidate mechanism warrants advancing from Gate 1 to Gate 2 if it shows reproducible held-out improvement (e.g., >=5 percentage points on A→B→A retention or held-out composition AUC, or a documented strict Pareto advantage in memory/compute at matched accuracy) with consistent per-seed sign across confirmatory trajectories, zero leakage, and verified causal dependence on persistent state.

## 6. Confound Isolation & Stopping Rules

- **No asymmetric oracle inputs:** Every competing learner receives identical masked observation tensors and identical feedback timing/signals.
- **No transductive normalization:** Feature scaling/statistics are computed strictly from past/train observations, never across held-out splits.
- **No hidden episode resets:** `h`, `m`, `p`, `W`, `theta_opt`, and `M_ep` persist across the full Gate 1 stream except in explicitly named reset arms.
- **Read-only probes:** `probe()` must be verified via state-hash equality before and after every evaluation checkpoint.
- **No post-hoc retuning:** Hyperparameters and stream lengths are locked in `configs/locked_plan.yaml` after Gate 0/pilot smoke; any subsequent change is logged in `AMENDMENTS.md` and demotes affected runs to exploratory.
- **Hard stop rules:** Abort and diagnose immediately if (a) any leakage or world-invariant test fails, (b) `B1_memoryless` solves occluded/compositional tasks (trivial world), (c) `B3_gru_online` fails Gate 0 basic containment learnability (broken world or feedback), (d) crash/resume diverges beyond documented numerical tolerance, or (e) memory pressure exceeds host caps (`24 GiB` target on 64 GiB Mac; `6 GiB` on 16 GiB Linux). If `B3_gru_online` or `B4_gru_replay` matches or beats `S_persistent` cleanly in Gate 1, **report the null result intact** and stop or redesign rather than endlessly tuning.

## 7. Cross-References
- [WORLD.md](WORLD.md) — Independent causal world, masked observations, golden examples, and leak tests.
- [STUDENT.md](STUDENT.md) — Formal state contract, online-update semantics, variable-entity encoding, and baselines.
- [MEASUREMENT.md](MEASUREMENT.md) — Gate 0/1 chronological schedule, reset ablations, interventions, and statistical reporting.
- [WORKPACKAGES.md](WORKPACKAGES.md) — Concrete Gate 0 / Gate 1 work packages, filenames, commands, and stop rules.
- [PROMPT.md](PROMPT.md) — Autonomous Mac worker handoff prompt for Gate 0 and Gate 1 after design approval.
- [manifest.yaml](manifest.yaml) — Hardware profile (M5 Pro 64 GiB / MLX + Linux CPU ref), budgets, seeds, and gate matrix.
- [TEACHER.md](TEACHER.md) (Gate 4 deferred), [SCALING.md](SCALING.md) (Gate 5 deferred), [PRIOR_ART.md](PRIOR_ART.md), [REVIEW.md](REVIEW.md), [REPORT.md](REPORT.md) (NOT RUN), [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md).
