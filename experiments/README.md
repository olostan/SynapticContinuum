# Experiment proposals

> **Historical record (pre-V4):** `E001`–`E006` and `EXP-0001`–`EXP-0012` (SO-01–SO-19) are preserved here as immutable historical proposals, reports, negative results, and evidence. Active V4 development lives in [`v4/`](../v4/), summarized in [`CURRENT_STATE.md`](../CURRENT_STATE.md).

Experiments here are **proposals**, not claims of executed research. Start with the smallest decisive test and baseline. No required order or mandatory implementation.

- [E001 — Frozen middle-block recurrence](E001-frozen-block-loops.md) — inference-only retrofit.
- [E002 — Latent cellular automaton](E002-latent-ca.md) — self-organized neural dynamics on controlled formal tasks.
- [E003 — Feedback adapters and LoRA](E003-feedback-adapters.md) — small post-training to support recurrence.

- [E004 — Timed greeting](E004-timed-greeting.md) — learn a delayed output event after HI, including silence and output-feedback controls.
- [E005 — Temporal memory ablation](E005-temporal-memory-ablation.md) — compare delayed synaptic response, shared traces and simple timestamp-aware recurrence.
- [E006 — Live delayed feedback](E006-live-feedback.md) — test event-associated modulation and independent regression guardrails without whole-state snapshots.

**Executed:** [EXP-0007 — Semantic inheritance and experience-corrected latent dynamics](EXP-0007-semantic-inheritance/REPORT.md) — MLX experiments on frozen Qwen features, negative semantic-transfer results, short-lived associative interference and limited recurrent weight reuse. The report explicitly documents which long-stream tests were **NOT RUN**.

**Executed (Gate 0 only; Gate 1 paused):** [EXP-0006 — Persistent Adaptive Microcosm](EXP-0006-persistent-adaptive-microcosm/REPORT.md) — PR #23 merged at `c73f675`. Gate 0 instrument/engineering checks passed, while the corrected locked learnability criterion on `B3_gru_online` **FAILED** (`1.000 / 0.800 / 0.500`; role-swap collapse `1.000 -> 0.227`; `~75%` of writes beyond `T-BPTT=8`). Preserve this negative finding; **Gate 1 is paused** (neither authorized nor abandoned). See [EXP-0007 handoff](EXP-0006-persistent-adaptive-microcosm/EXP-0007-HANDOFF.md).

**Current Design Proposal (NOT RUN):** [EXP-0008 — Emergent Computational Dynamics: First-Principles Substrates](EXP-0008-emergent-computational-dynamics/SPEC.md) — **DESIGN ONLY, NOT RUN**. Three mathematically closed first-principles substrates (`SEPRS-core`, `HPF-AE-v3`, `C³-local`), 6–8h native C++20 M5 Pro discovery campaign, sound circuit breakers & FIFO budget reallocation, competing-risk survival statistics, and standalone new-session execution prompt ([PROMPT.md](EXP-0008-emergent-computational-dynamics/PROMPT.md)). Awaiting final PI design review.

For each executed test, save the revision, model and dataset provenance, commands, training configuration, seeds, matched compute, all outcomes including failures, and environment constraints. Summaries go to [results/](../results/). Large checkpoints do not belong in Git.


## Executable research series (EXP-####)

- [EXP-0001 — Temporal memory](EXP-0001-temporal-memory/REPORT.md)
- [EXP-0002 — Event-driven dynamics](EXP-0002-event-driven-dynamics/REPORT.md)
- [EXP-0003 — Native engine scaling](EXP-0003-native-engine-scaling/REPORT.md)
- [EXP-0004 — Topology and adaptive scheduling](EXP-0004-topology-adaptive-scheduling/REPORT.md) — completed Linux report, [benchmark catalog](EXP-0004-topology-adaptive-scheduling/BENCHMARK_CATALOG.md).
- [EXP-0005 — Scientific simulation substrates](EXP-0005-scientific-simulation-substrates/SPEC.md) — DESIGN ONLY, NOT RUN; [work packages](EXP-0005-scientific-simulation-substrates/WORKPACKAGES.md), [external architecture analysis](EXP-0005-scientific-simulation-substrates/ARCHITECTURES.md). Scientific claims and code from past experiments are not automatically transferred; EXP-0005 remains subject to independent review.
- [EXP-0006 — Persistent adaptive microcosm](EXP-0006-persistent-adaptive-microcosm/REPORT.md) — Gate 0 merged (PR #23, `c73f675`): instrument PASS, locked Gate 0 learnability **FAIL** (preserved); Gate 1 **PAUSED**.
- [EXP-0007 — Semantic inheritance](EXP-0007-semantic-inheritance/REPORT.md) — Phase 1 & Phase 2 repaired runs executed; continual long-stream H6 tests **NOT RUN**.
- [EXP-0008 — Emergent computational dynamics](EXP-0008-emergent-computational-dynamics/SPEC.md) — **DESIGN ONLY, NOT RUN**; [architectures](EXP-0008-emergent-computational-dynamics/ARCHITECTURES.md), [scale & time](EXP-0008-emergent-computational-dynamics/SCALE_AND_TIME.md), [measurement](EXP-0008-emergent-computational-dynamics/MEASUREMENT.md), [work packages](EXP-0008-emergent-computational-dynamics/WORKPACKAGES.md).
- [EXP-0010 — Inherited computational ecology](EXP-0010-inherited-computational-ecology/FINDINGS.md) — WP01-A, WP03-A0/A1, WP04-KC, WP05-KC completed and audited.
- [EXP-0011 — Latent Modulation Discovery (LMD-01)](EXP-0011-latent-modulation-discovery/SPEC.md) — **COMPLETED & OFFLINE-AUDITED (READY TO MERGE)**; linked to Issue #35 / PR #36; scoped negative on `F1` prospective observational incremental transfer and `F3` `L47` supervised-by-family residual-prototype steering, plus small exploratory `L31` steering lead (`2.33%` mean signed projection fraction, no net practical rubric gain); [audited report](EXP-0011-latent-modulation-discovery/REPORT.md), [offline audit](EXP-0011-latent-modulation-discovery/results/lmd01_raw_audit.json), [LMD-02 bridge design](EXP-0011-latent-modulation-discovery/LMD02_BRIDGE_DESIGN.md).
