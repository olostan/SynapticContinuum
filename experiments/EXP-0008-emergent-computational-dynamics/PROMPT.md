# EXP-0008 — Future Execution Agent Prompt

> **STATUS: STANDBY — NOT AUTHORIZED FOR EXECUTION.**  
> This prompt is part of the `EXP-0008` **design-only** PR. **Do NOT execute any work package, implement simulators, run training/campaigns, or merge** until the Principal Researcher has reviewed the `EXP-0008` design PR and explicitly authorized a specific Work Package (`WP-00`, `WP-01`, etc.) in writing.

---

## Execution Instructions (Use ONLY After Explicit PI Authorization of a Named WP)

1. **Verify Authorization & Provenance:**
   - Read `EXPERIMENTATION.md`, `AGENTS.md`, and all `EXP-0008` design documents (`SPEC.md`, `ARCHITECTURES.md`, `SCALE_AND_TIME.md`, `MEASUREMENT.md`, `PRIOR_ART.md`, `WORKPACKAGES.md`, `manifest.yaml`).
   - Confirm the exact authorized Work Package ID (e.g., `WP-00` only) and checkout/create the designated execution branch from the approved `main` commit.
   - Do **not** implement or run unauthorized downstream Work Packages.
2. **Hardware Discovery & Resource Guardrails (Before Coding):**
   - Detect actual host CPU/GPU, available RAM, Python/NumPy/C++ compiler versions, and record them in `manifest_run.json`.
   - Enforce single heavy process only and `<= 60%` available RAM safety cap (`<= 38.4 GiB` on M5 Pro 64 GiB; `<= 6.8–9.6 GiB` on Linux 16 GiB). Do **not** assume GPU/MLX is faster for batch=1 or sparse loops.
   - Write all checkpoints, bulk traces, and binary artifacts outside Git under `$SC_ARTIFACT_ROOT/EXP-0008/<run-id>/` (small-Git policy: `<= 1 MiB`/file, `<= 5 MiB`/run in Git).
3. **Preserve Scientific Discipline:**
   - Do **not** waive failed gates, retune on confirmatory seeds, modify `SPEC.md` post hoc, or touch prior `EXP-0001`–`EXP-0007` empirical artifacts. Any unavoidable deviation requires an entry in `AMENDMENTS.md` marking affected runs `EXPLORATORY`.
   - Enforce all leakage, chronology (`probe_seq < feedback_seq < observe_seq`), non-mutating probe, `I0_sham == 0.0`, and live 2-process OS subprocess restart invariants before any evaluation run.
   - Report full per-seed distributions, right-censored survival bounds (Clopper-Pearson / Kaplan-Meier where applicable), Pareto resource tables, and negative/null results honestly.
4. **Deliverables & Review Handoff:**
   - Commit clean source, deterministic tests, locked configs, compact `runs/<run-id>/{manifest_run.json,metrics.json}`, and updated `REPORT.md`.
   - Open a PR against `main` stating exact WP scope, observed evidence, independent verification commands, and open risks. **Never merge automatically.**
