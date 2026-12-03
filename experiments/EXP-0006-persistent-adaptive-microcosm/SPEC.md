# EXP-0006 — Persistent Adaptive Microcosm: Preregistered Scientific Design

**Status: DESIGN ONLY / NOT RUN.** Original design 2026-10-24; refreshed 2026-12-03 following merged [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`), [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md), and Principal Researcher B1–B4 review corrections. Independent Principal Researcher GO is required before Gate 0 execution, and a separate Gate 0 evidence review GO is required before Gate 1 execution. Follow [../../EXPERIMENTATION.md](../../EXPERIMENTATION.md) and [../../FOUNDATIONS.md](../../FOUNDATIONS.md).

## 1. Primary Scientific Question, Falsification & North-Star Scope

**Primary question (one sentence):**
> Can ONE continuously maintained learner, moving through a chronological partially observed and nonstationary world, incrementally alter its own persistent parameters/plastic state, retain and revise useful relational knowledge across thousands of experiences, and outperform or reveal different tradeoffs from serious same-information GRU/SSM, symbolic-belief, and bounded episodic/replay alternatives?

**Primary falsification (one sentence):**
> If a same-information time-aware GRU/SSM or GRU+bounded-replay baseline equals or exceeds the persistent learner on held-out relational generalization, A→B→A retention/adaptation, and boundary-aligned causal interventions (or if apparent gains vanish after matching compute, parameters, feedback, and leakage controls), then the proposed persistent/plastic mechanism is unnecessary in this regime and the null hypothesis **H0** stands.

### North-Star Alignment & Foundation-vs.-Mechanism Distinction
EXP-0006 is a **foundational test of experience altering persistent organization**, not an attempt to engineer better LLM inference or agent orchestration. The broader SynapticContinuum north star (see [../../VISION.md](../../VISION.md), [../../THEORY.md](../../THEORY.md)) aims later to study ongoing internally generated predictions/associations alongside external signals, variable temporal prioritization (gain, decay, update cadence, horizon, allocation, learning), a multidimensional modulatory state with reciprocal dynamics, offline semantic/affective inheritance from LLMs (via learned bridge, distillation, or revisable priors — never runtime LLM prioritization), and speaking as an optional emergent expression rather than an operating clock.

- **Clean future interfaces, zero premature bloat:** Gate 0/1 preserves `evolve(delta_ticks, policy)` (no-op `k=0`) and optional `mod_signal: Optional[Array] = None` hooks without implementing vector modulation or endogenous idle evolution now. Scalar `err_mod` in `S_persistent` is strictly a local learning control, **not** evidence of multidimensional feelings.
- **Foundation success vs. mechanism advantage:** Explicitly separate (a) **foundation success** (leak-free world, independent `TraceOracle`, two-mode non-mutating evaluation, exact OS process-restart parity, strong `GRU+replay`/`episodic` baselines) from (b) **mechanism advantage** (`S_persistent` beating matched baselines). A null **H0** result in Gate 1 falsifies only this specific `S_persistent` candidate on this microcosm; it does **not** automatically terminate broader research into spontaneous dynamics or alternative substrates.

### Binding Decisions (Locked 2026-12-03)
1. **From-scratch Gate 1 primary:** Primary Gate 1 runs start from random initialization `W` at `t=0` with zero hidden warmup and zero pretrained encoder. Gate 0 debug/sanity runs never seed confirmatory states.
2. **Common `T-BPTT = 8` default:** Bounded `T-BPTT = 8` is the common default for all gradient learners (`B3_gru_online`, `B4_gru_replay`, `S_persistent`); locked after validation-only feasibility, with `T-BPTT = 16` allowed only as a documented validation alternative. Exact pre-revelation loss chronology, detach/recompute boundaries, length-`T` replay sequences, and MACs/gradient/replay compute accounting are specified in [STUDENT.md](STUDENT.md) §2.
3. **Observable structural tag + blockwise unannounced shift:** The `bottomless_carrier` visual tag is present in both Rule A and Rule B (not a rule-version bit); global regime switches remain unannounced and Phase D revisits are blockwise unannounced (`D1` Rule A → `D2` Rule B; [WORLD.md](WORLD.md) §3).

### Constraints Inherited from EXP-0007 (and EXP-0001–0004)
- **EXP-0007 (`581d556`):** Raw frozen Qwen features did not beat privileged oracle numerical factors (`R0_scratch_attr` was asymmetric, not matched-sensory); 9-step reset episodes and frozen-param distractor sweeps (`D=1024`) were not continual lifetimes (`100/1k/10k` streams were NOT RUN); FIFO eviction and dense softmax dilution were straw-man weaknesses of `S0`; `H7` retrieval interventions were transient (`k=1..2`, `4%` final flips); naive frozen-block loops (`H4`) collapsed.
- **EXP-0001 / EXP-0002 / EXP-0003–0004:** Explicit `dt` shortcuts and uncalibrated silence degradation (EXP-0001); sustained activity != semantic autonomy (EXP-0002); C++ LIF engines are engineering references only, not imported semantics (EXP-0003/4).

## 2. Phase-Gated Authority & Execution Program (B4)

Merging this design PR authorizes **Gate 0 (`WP-00` & `WP-01`) ONLY** (once the Principal Researcher issues the Gate 0 execution assignment). **Gate 1 (`WP-02` & `WP-03`) is blocked** until Principal Researcher review of Gate 0 evidence grants an explicit Gate 1 GO. Future Gates 2–5 (or separate experiments) require a verified foundation plus an independent preregistered hypothesis and Principal Researcher review — they are **not** forced to depend on winning a Gate 1 benchmark.

| Gate | Status | Scientific Focus | Authorization / Entry Criterion |
|---|---|---|---|
| **Gate 0** | **NEXT AUTHORIZED SCOPE** (upon design GO + merge) | World correctness, independent `TraceOracle`, 5-layer provenance, leak/chronology tests, learner state contract, and locked quantitative learnability sanity (`B0`–`B3`, `B1_time_only`). | Principal Researcher Design GO & PR #16 merge. |
| **Gate 1** | **BLOCKED ON GATE 0 REVIEW** | **One continuous from-scratch lifetime** (`A → B → C → D1 → D2`, jittered `±15%`), `T-BPTT=8` + local plasticity, two-mode evaluation, separated reset ablations, OS crash/resume parity, and elementary state-transplant pilot. | **Principal Researcher Gate 0 Evidence Review GO.** |
| **Gate 2** | **DEFERRED** (independent gate) | Expanded boundary-aligned causal retrieval and vector modulation (`k=1..64`, pathway toggles, modulator transplants). | Verified Gate 0/1 foundation + independent preregistered hypothesis + PI review. |
| **Gate 3** | **DEFERRED** (independent gate) | Silent autonomous evolution (`evolve(dt)`) vs freeze, analytical decay, noise, and equal-compute replay controls. | Verified foundation + independent idle-compute hypothesis + PI review. |
| **Gate 4** | **DEFERRED** (independent gate) | Optional offline semantic inheritance (learned bridge / distillation) and/or sparse local LLM teacher (`oMLX`/Qwen or optional Ollama) with paused sim time and teacher withdrawal. | Verified foundation + independent semantic/teacher hypothesis + PI review. |
| **Gate 5** | **DEFERRED** (independent gate) | Architecture-unchanged scaling ladder (`N=12..24`, depth 3–4, longer horizons) and optional pretrained perception/LoRA. | Verified foundation + independent scaling hypothesis + PI review. |

## 3. Competing Preregistered Hypotheses

Near-term Gate 0/1 tests **H0, H1, H3, and H6**; **H2, H4, and H5** are preserved for deferred Gates 2–5.
- **H0 (Null / Strong Alternatives):** A same-information `B3_gru_online`, `B4_gru_replay`, `B4_episodic`, or `B2_symbolic` baseline matches or exceeds `S_persistent` on held-out relational generalization, A→B→A retention/adaptation, and boundary-aligned interventions once inputs, `|W|` (`±5%`), `T-BPTT=8`, feedback, and compute are controlled.
- **H1 (Relational Induction — Gate 0/1):** Variable-entity shared encoders generalize to disjoint causal templates and unseen appearances beyond `B1_memoryless` and `B1_time_only`.
- **H3 (Continual Online Adaptation & Retention — Gate 1 Primary):** Over one uninterrupted from-scratch lifetime with observable-consequence-only feedback, `S_persistent` achieves superior delayed-occluded Rule A retention (`F_A_delayed`) and/or Phase B adaptation (`AUC_B_delayed` / `L_adapt`), or a documented accuracy/memory/compute Pareto tradeoff, vs `B3_gru_online`, `B4_gru_replay`, `B4_episodic`, and separated reset controls (`reset_fast_h`, `reset_slow_m`, `reset_plastic_p_E`, `reset_opt`, `reset_W_only`, `frozen_W`, `full_reset`).
- **H6 (Exact Interruption & State-Boundary Reliability — Gate 0/1):** Actual OS subprocess crash/resume reproduces uninterrupted state AND `>= 50` post-resume updates (CPU bit-exact; MLX `<= 1e-5`); read-only probes and isolated held-out clones mutate zero live state bytes. **H6 is engineering reliability, not cognition.**
- **H2 (Endogenous Idle-Time Utility — Deferred Gate 3):** Autonomous `evolve(dt)` improves downstream calibration/inference over matched-compute freeze/decay/noise/replay.
- **H4 (Sparse Teacher / Offline Semantic Bridge — Deferred Gate 4):** Validated sparse teacher or learned bridge improves teacher-free held-out acquisition/retention beyond oracle-only and shuffled controls.
- **H5 (Architecture-Unchanged Scaling — Deferred Gate 5):** Unchanged parameterization `W` transfers to `N=12..24`, depth 3–4, and longer horizons without per-ID slot hacks.

## 4. Core Comparators & Statistical Plan Summary (B3, B4)

- **Core comparators:** `B0_oracle` (privileged ceiling), `B_bayes_obs` (observable Bayes ceiling), `B1_memoryless`, `B1_time_only` (validation shortcut control), `B2_symbolic` (disclosed rules), `B3_gru_online` (`T-BPTT=8`), `B4_gru_replay` (length-`T` sequences, reservoir/surprise eviction, MACs-matched & matched-`bptt_seq_evals` controls), `B4_episodic` (top-k sharpened + LRU/salience), `B4_oracle_replay` (Stage 2 ceiling), and `S_persistent` (`|W|` matched within `±5%` to `B3_gru_online`) + ablations (`S_fast_only`, `S_slow_only`, `S_no_plasticity`, `S_frozen_weights`).
- **Strictly disjoint whole-trajectory seed sets:**
  - Gate 0 / Tuning / Validation: `[101, 103, 107]`
  - Gate 1 Screening: `[11, 23, 37]` (3 lifetimes)
  - Gate 1 Confirmatory (untouched): `[41, 53, 61, 67, 71]` (5 strictly disjoint lifetimes)
  - Sealed held-out panel world seeds: `[211, 223, 227, 229, 233]`
- **Descriptive 5-seed framing:** Report all 5 per-seed values, paired `Delta_i`, mean/median, min–max, sign count, descriptive bootstrap 95% CI, and every missing/failed arm (`k/5`). Nonsignificance on `N=5` is *"inconclusive / no consistent advantage observed"*, never proof of equivalence. Official evidence runs require a clean committed SHA (`git_dirty: false`) and `manifest_run.json`.

## 5. Hard Stopping Rules
Abort immediately if: (a) any Gate 0 world/oracle/leak/chronology test fails, (b) Gate 0 locked quantitative thresholds (`B1_memoryless <= 0.55`, `B1_time_only <= 0.55`, `B3_gru_online >= 0.70`, gap `>= 0.15` per validation seed) fail, (c) OS crash/resume diverges beyond tolerance, or (d) process RSS approaches host caps (`24 GiB` Mac / `6 GiB` Linux). If `B3_gru_online` or `B4_gru_replay` matches or beats `S_persistent` cleanly in Gate 1, report **H0** intact without post-hoc tuning.

## 6. Cross-References
[WORLD.md](WORLD.md) · [STUDENT.md](STUDENT.md) · [MEASUREMENT.md](MEASUREMENT.md) · [WORKPACKAGES.md](WORKPACKAGES.md) · [PROMPT.md](PROMPT.md) · [manifest.yaml](manifest.yaml) · [REVIEW.md](REVIEW.md) · [TEACHER.md](TEACHER.md) · [SCALING.md](SCALING.md) · [PRIOR_ART.md](PRIOR_ART.md) · [REPORT.md](REPORT.md) · [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md).
