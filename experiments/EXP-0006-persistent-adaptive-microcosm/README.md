# EXP-0006 — Persistent Adaptive Microcosm

**Status: DESIGN ONLY / NOT RUN.** Refreshed 2026-12-03 following merged [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`), [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md), and Principal Researcher B1–B4 review corrections.

### North-Star Scope Note
EXP-0006 is a **foundational test of experience altering persistent internal organization** — not a mini-game, LLM inference optimization, or agent orchestration demo. Later SynapticContinuum work targets ongoing internally generated predictions alongside external signals, variable temporal prioritization, multidimensional reciprocal modulation, and optional offline LLM semantic/affective inheritance (never runtime LLM prioritization). Here we preserve clean interfaces (`evolve` no-op, `mod_signal=None`) without implementing those later layers prematurely, and we explicitly separate **foundation success** (leak-free world, independent `TraceOracle`, two-mode non-mutating evaluation, exact OS process restart, strong baselines) from **mechanism advantage** (`S_persistent` beating matched baselines). A null **H0** result in Gate 1 does **not** terminate broader research into spontaneous dynamics.

**Primary research question:**
> Can ONE continuously maintained learner, moving through a chronological partially observed and nonstationary world, incrementally alter its own persistent parameters/plastic state, retain and revise useful relational knowledge across thousands of experiences, and outperform or reveal different tradeoffs from serious same-information GRU/SSM, symbolic-belief, and bounded episodic/replay alternatives?

### Phased Authority & Gates
- **Authorized next step after design PR #16 merge: Gate 0 (`WP-00` & `WP-01`) ONLY** — deterministic CPU world, independent `TraceOracle`, 5-layer provenance, leak/chronology tests, complete learner state contract (`T-BPTT=8`), OS subprocess restart test, and locked quantitative learnability sanity (`B1_memoryless <= 0.55`, `B1_time_only <= 0.55`, `B3_gru_online >= 0.70`, gap `>= 0.15` on validation seeds `[101, 103, 107]`).
- **Blocked on Gate 0 Review: Gate 1 (`WP-02` & `WP-03`)** — ONE continuously maintained from-scratch learner over a jittered blockwise unannounced lifetime (`A → B → C → D1 → D2`), observable-consequence-only primary feedback, two-mode evaluation (`probe_live` + isolated clone `eval_heldout_panels`), separated reset ablations (`reset_plastic_p_E`, `reset_opt`, `reset_W_only`, `frozen_W`, etc.), `|W|` matched `±5%`, disjoint screening `[11, 23, 37]` vs confirmatory `[41, 53, 61, 67, 71]` seeds, and elementary state-transplant pilot.
- **Deferred independent gates (Gates 2–5):** Causal retrieval/vector modulation, silent evolution (`evolve(dt)`), optional offline semantic bridge / sparse local LLM teacher (`oMLX`/Qwen or Ollama), and architecture-unchanged scaling — each requires verified foundation + independent preregistered hypothesis + Principal Researcher review.

### Primary Host & Reference Hardware
- **Primary host:** MacBook Pro M5 Pro (~64 GiB unified RAM, native MLX/Metal; peak RSS `< 24 GiB`, 1 heavy process at a time).
- **Reference backend:** Deterministic NumPy/CPU world, `TraceOracle`, and CPU reference learner (optional Linux Ryzen 5 PRO 5650GE / ~16 GiB CPU reference preserved).

### Design Package
- [SPEC.md](SPEC.md): primary question, falsification, north-star scope, binding decisions, phase authority, hypotheses (H0–H6), and stopping rules.
- [WORLD.md](WORLD.md): 2-region containment/occlusion world, independent `TraceOracle`, exact mechanics, blockwise unannounced A/B revisit, `G1`–`G4` golden fixtures, and leak tests.
- [STUDENT.md](STUDENT.md): complete durable state tuple `S`, separated `LearnerSnapshot` vs `RunnerCheckpoint`, `T-BPTT=8` pre-revelation chronology, `±5%` parameter matching, and baselines.
- [MEASUREMENT.md](MEASUREMENT.md): locked Gate 0 thresholds, two-mode evaluation (`probe_live` + clone rollouts), separated resets, OS restart test, transplant pilot, and disjoint seeds.
- [WORKPACKAGES.md](WORKPACKAGES.md): Gate 0 (`WP-00`/`01`) and Gate 1 (`WP-02`/`03`) deliverables, commands, and hard stop rules.
- [PROMPT.md](PROMPT.md): autonomous Mac worker handoff prompt scoped strictly to **Gate 0 (`WP-00` & `WP-01`)** post-design-merge.
- [manifest.yaml](manifest.yaml): hardware profiles, locked Gate 0 criteria, disjoint seed sets, and gate matrix.
- [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md): post-EXP-0007 synthesis and constraints.
- [REVIEW.md](REVIEW.md): Principal Researcher critical review checklist and misleading-positive failure modes.
- [TEACHER.md](TEACHER.md) (Gate 4 deferred), [SCALING.md](SCALING.md) (Gate 5 deferred), [PRIOR_ART.md](PRIOR_ART.md), [REPORT.md](REPORT.md) (**NOT RUN**).

No implementation or execution is authorized until Principal Researcher design review is complete and PR #16 is merged. Source of truth: [../../EXPERIMENTATION.md](../../EXPERIMENTATION.md) and [../../FOUNDATIONS.md](../../FOUNDATIONS.md).
