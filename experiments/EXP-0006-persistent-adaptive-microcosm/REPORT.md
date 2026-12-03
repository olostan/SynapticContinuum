# EXP-0006 — Longitudinal Scientific Report

**Status: NOT RUN — DESIGN ONLY.** Original design 2026-10-24; refreshed 2026-12-03 following [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`) and [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md).

No world runtime, neural learner, online-plasticity lifetime, state-reset ablation, crash/resume parity test, causal intervention, or deferred Gate 2–5 workload has been executed or validated by this design PR.

## Required Sections Once Gate 0 & Gate 1 Execute
1. Exact approved design commit SHA, runtime hardware fingerprint (M5 Pro 64 GiB / MLX and/or CPU reference), and any logged `AMENDMENTS.md`.
2. **Gate 0 verification:** Golden hand-worked oracle tests (`G1`, `G1b`, `G2`, `G3`), deliberately failing leak tests, disjoint template split hashes, and learnability sanity (`B0`–`B3`).
3. **Gate 1 longitudinal curves:** Per-seed chronological trajectories (`A → B → Mixed → Transfer & A/B Revisit`) for `S_persistent` (+ ablations) vs `B1_memoryless`, `B2_symbolic`, `B3_gru_online`, `B4_gru_replay`, `B4_episodic`, and `B4_oracle_replay`.
4. **Anti-shortcut & forgetting diagnostics:** Adaptation lag `L_adapt`, catastrophic forgetting `F_A`, Phase D recovery `R_A`, and delayed occluded probes (`d >= 8`) vs last-event copying.
5. **State-reset & interruption arms:** `uninterrupted_lifetime`, `reset_fast_h`, `reset_slow_m`, `reset_plastic_opt`, `full_reset`, `exact_crash_resume` parity, and `sim_pause` vs `hidden_world_advance`.
6. **Boundary-aligned causal interventions:** Self-transplant parity (`< 1e-5`), `I0_sham`, and paired downstream effects at `k = 1, 2, 8, 32`.
7. **Resource & Pareto accounting:** Parameter bytes, explicit episodic memory bytes, FLOPs/MACs, online update counts, wall-clock time, and peak RSS.
8. **Statistical verdicts & explicit NOT RUN matrix:** Paired bootstrap 95% CIs over independent whole-trajectory seeds (`[11, 23, 37, 41, 53]`), all failures/negative results intact, and explicit NOT RUN status for deferred Gates 2–5.
9. **Decision:** Independent Principal Researcher GO / CHANGES REQUESTED / NO-GO for Gate 2.
