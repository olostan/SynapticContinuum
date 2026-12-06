# EXP-0012 SO-03 — Scientific Investigation Ledger

Immutable chronological record of hypotheses, experiments, decisions, negative results, and validations for SO-03 (`olostan/SynapticContinuum#48`).

- **Accepted Base Main SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Hard Heavy-Execution Deadline:** `2026-12-06T10:03:10-08:00` (+15m non-compute closeout cap `10:18:10-08:00`)

---

## Entry 001 — `2026-12-06T00:05-08:00` — Campaign Initialization & Baseline Audit
- Verified `main` matches PI release SHA `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`.
- Verified runtime hardware: Apple M5 Pro (`18` cores = `6` super + `12` performance; `20`-core Metal 4 GPU; `64 GiB` unified RAM; `448 GiB` free disk; Apple Clang `21.0.0`).
- Identified immediate runtime bottleneck in `src/common.hpp:180-198`: `parallel_for` creates and joins `T-1` OS threads per simulation step.
- Preserved all SO-01 and SO-02 Phase 1 (`M1`) / Phase 2 (`M5`, `M4`) sources and run artifacts strictly immutable.
- Initiated Phase 0 parallel 4-worker Hydrogen medium swarm (`lit-scout`, `perf-architect`, `diag-auditor`, `substrate-theorist`).
