# EXP-0006 — Longitudinal Scientific Report

**Status: NOT RUN — DESIGN ONLY.** Original design 2026-10-24; refreshed 2026-12-03 following [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (`581d556`), [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md), and Principal Researcher B1–B4 review corrections.

No world runtime, `TraceOracle`, neural learner, online-plasticity lifetime, state-reset ablation, OS crash/resume test, causal intervention, or deferred Gate 2–5 workload has been executed or validated by this design PR.

## Required Sections Once Authorized Gates Execute
1. Clean committed SHA (`git_dirty: false`), `manifest_run.json`, runtime hardware fingerprint (M5 Pro 64 GiB / MLX and/or CPU reference), and any logged `AMENDMENTS.md`.
2. **Gate 0 evidence (required before Gate 1 GO):** Golden fixtures (`G1`, `G1b`, `G2`, `G3`, `G4_same_frame`), independent `TraceOracle` fuzz parity, deliberately failing leak/chronology tests, sealed `split_manifest.json` SHA-256, OS subprocess restart parity (`>= 50` post-resume updates), and locked per-seed validation thresholds on `[101, 103, 107]` (`B1_memoryless <= 0.55`, `B1_time_only <= 0.55`, `B3_gru_online >= 0.70`, gap `>= 0.15`, `B2_symbolic >= 0.85`, plus `random_chance` and `B0_oracle`).
3. **Gate 1 longitudinal curves (after Gate 0 GO):** Per-seed chronological trajectories (`A → B → C → D1 → D2`, jittered `±15%`) across strictly disjoint confirmatory seeds `[41, 53, 61, 67, 71]` (separate from screening `[11, 23, 37]`) for both `probe_live` and isolated clone `eval_heldout_panels`.
4. **Primary endpoints & anti-shortcut diagnostics:** Delayed-occluded Rule A retention (`F_A_delayed`), Phase B adaptation (`AUC_B_delayed` & `L_adapt`), pre-evidence calibration vs `B_bayes_obs`, and immediate-cue vs delayed-occluded (`d >= 8`) comparison.
5. **Separated reset & interruption arms:** `uninterrupted_lifetime`, `reset_fast_h`, `reset_slow_m`, `reset_plastic_p_E`, `reset_opt`, `reset_W_only`, `frozen_W`, `full_reset`, OS `exact_crash_resume`, and `sim_pause` vs `hidden_world_advance`.
6. **Elementary state-transplant pilot:** Self-transplant parity (`< 1e-5`), `I0_sham`, `I1_irrelevant_donor`, `I2_counterfactual_donor` directional flips and NLL delta across `k = 1, 2, 8, 32`.
7. **Resource & Pareto accounting:** `|W|` (verified `±5%` match), `|p|`, `bytes(h, m, p, E)`, `bytes(M_ep)`, `forward_macs_obs`, `forward_macs_bptt`, `backward_macs`, `plastic_macs`, `bptt_seq_evals`, wall time, and peak RSS.
8. **Descriptive 5-seed statistics, arm-status table (`k/5`) & explicit NOT RUN matrix:** All 5 per-seed values, paired `Delta_i`, mean/median, min–max, sign count, descriptive bootstrap 95% CI, anti-equivalence note, all missing/failed arms intact, and explicit `NOT RUN` status for deferred Gates 2–5.
9. **Decision:** Independent Principal Researcher GO / CHANGES REQUESTED / NO-GO (separating foundation success from mechanism advantage).
