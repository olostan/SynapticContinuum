# EXP-0006 — Persistent Adaptive Microcosm

**Status: DESIGN ONLY / NOT RUN.** Refreshed 2026-12-03 following merged [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`) and [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md).

This experiment investigates **continuous, experience-driven internal learning across one chronological lifetime** — not developing a mini-game, watching attractive dynamical animations, running short reset episodes, or evaluating an LLM's conversational answers.

**Primary research question:**
> Can ONE continuously maintained learner, moving through a chronological partially observed and nonstationary world, incrementally alter its own persistent parameters/plastic state, retain and revise useful relational knowledge across thousands of experiences, and outperform or reveal different tradeoffs from serious same-information GRU/SSM, symbolic-belief, and bounded episodic/replay alternatives?

### Near-Term Focus vs. Deferred Gates
- **Near-term focus (Gate 0 + Gate 1):**
  - **Gate 0:** Independent deterministic CPU world/oracle (`R0`/`R1` containment & occlusion), 5-layer provenance separation, golden hand-worked fixtures, deliberately failing leak tests, disjoint causal templates, and learnability baselines (`B0`–`B3`).
  - **Gate 1 (First Scientific Milestone):** ONE continuously maintained learner over a `~10k`-observation chronological stream (`A → B → Mixed/Interference → Transfer & A/B Revisit`) with online plasticity/gradients, non-mutating periodic probes, state-reset ablations (`reset_fast_h`, `reset_slow_m`, `reset_plastic_opt`, `full_reset`), `exact_crash_resume` parity, boundary-aligned causal interventions, and serious non-straw-man `GRU+replay` / `episodic` comparators.
- **Deferred conditional gates (not prerequisites for Gate 0/1):**
  - **Gate 2:** Expanded causal retrieval/modulation interventions.
  - **Gate 3:** Silent autonomous evolution (`evolve(dt)`) vs matched-compute freeze/decay/noise/replay.
  - **Gate 4:** Optional semantic inheritance (learned bridge) and/or sparse local LLM teacher (`oMLX`/Qwen or optional Ollama).
  - **Gate 5:** Architecture-unchanged scaling ladder (`N=12..24`, depth 3–4, longer horizons) and optional pretrained perception.

### Primary Host & Reference Hardware
- **Primary host:** MacBook Pro M5 Pro (~64 GiB unified RAM, native MLX/Metal; runtime-verified before execution).
- **Reference backend:** Deterministic NumPy/CPU world, oracle, and numerical reference (optional Linux Ryzen 5 PRO 5650GE / ~16 GiB CPU reference preserved).

### Design Package
- [SPEC.md](SPEC.md): primary question, falsification, phase gates, hypotheses (H0–H6), comparators, statistical plan, and stopping rules.
- [WORLD.md](WORLD.md): 2-region containment/occlusion world, 5-layer provenance separation, A→B→A chronology, golden examples, and leak tests.
- [STUDENT.md](STUDENT.md): formal state contract `S = (h, m, p, W, theta_opt, M_ep, E, rng, step_meta)`, online-update semantics, variable-entity encoding, and fair baselines.
- [MEASUREMENT.md](MEASUREMENT.md): Gate 0/1 evaluation schedule, reset/interruption ablations, boundary-aligned interventions, and anti-shortcut diagnostics.
- [WORKPACKAGES.md](WORKPACKAGES.md): concrete Gate 0 / Gate 1 work packages, filenames, pass/fail criteria, rerun commands, and stop rules.
- [PROMPT.md](PROMPT.md): autonomous Mac worker handoff prompt for Gate 0 and Gate 1 (post-design-approval).
- [manifest.yaml](manifest.yaml): hardware profiles, budgets, preregistered seeds, and gate matrix.
- [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md): post-EXP-0007 scientific synthesis and constraints.
- [REVIEW.md](REVIEW.md): Principal Researcher critical review checklist and misleading-positive failure modes.
- [TEACHER.md](TEACHER.md): deferred Gate 4 sparse local LLM teacher / semantic bridge protocol (`oMLX`/Qwen or Ollama).
- [SCALING.md](SCALING.md): deferred Gate 5 extrapolation ladder and anti-shortcuts.
- [PRIOR_ART.md](PRIOR_ART.md): literature and prior SynapticContinuum experiments (EXP-0001–0007).
- [REPORT.md](REPORT.md): **NOT RUN** until empirical evidence exists.

No implementation or execution is authorized until Principal Researcher design review is complete and PR #16 is merged. Source of truth: [../../EXPERIMENTATION.md](../../EXPERIMENTATION.md) and [../../FOUNDATIONS.md](../../FOUNDATIONS.md).
