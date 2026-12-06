# EXP-0012 WP03 — Specification: Autonomous Computational Medium Refinement

- **Parent Experiment:** EXP-0012 (`experiments/EXP-0012-regenerative-computational-media`)
- **Research Brief:** GitHub Issue #42 + PI/Owner Homeostasis & Longitudinal Responsiveness Addendum
- **Immutable Baseline:** Exact recovered WP02 C1 Wave A 5-parameter law (PR #41, merged commit `f29ff2c`):
  - `rec_gain = 2.52693963`, `rec_inh = 0.732210755`, `lat_inh = 1.24159658`, `div_norm = 1.81398022`, `coinc_scale = 0.807009101`, `bg_diff = 0.0500000007`, `bg_to_rec = 0.349999994`, `rec_to_bg = 0.400000006`.
- **Budget:** 45 minutes nominal / 60 minutes absolute hard cap; single workload; `<= 40 GiB` RSS; no 15M production campaign.

---

## 1. Predeclared Acceptance Criteria (Calibrated Before Optimization)

All criteria are treated as a multidimensional vector with hard validity gates and minimum functional floors (no scalarized "intelligence" score, no moving goalposts after inspecting holdout):

1. **Hard Validity Gates (100% of evaluated roots):**
   - `finite_ok == true` on all state channels across all steps (including `3,000`-step longitudinal trajectories).
   - `all_dose_balanced == true` (`max_all_branch_dose_diff <= 0.05`, `hist_dose_diff <= 0.05`).
   - Exact clone parity: `hist_2x2_sham == 0.0`.
   - No centralized occupancy controller, no cue-ID rules, no decoder leakage.
2. **Longitudinal Autonomous Stability & Late-Stage Capacity (`3,000` post-warm steps at `65k`):**
   - Sustained bounded occupancy: `0.15 <= bg_act(t=3000) <= 0.85` (WP02 baseline: `0.985`, ratcheting toward 100%).
   - Bounded phase synchronization: `kuramoto_R(t=3000) < 0.25` (WP02 baseline: `0.617`, global phase-locking).
   - Non-zero balanced active↔dormant turnover (`a2d > 0.005`, `d2a > 0.005` per 200-step window) and nontrivial local spatial correlation (`local_corr > 0.02`, below global lock).
   - Late-stage matched-dose responsiveness (`t_warm = 3000`): `late_mar30 >= 0.08`, `late_mar30 / mar30 >= 0.75`, and frozen discovery-only decoder `LateAcc >= 90%` (WP02 baseline: `33.3%` chance!).
3. **Recovery Without Reset & Repeated/Alternating/Burst Capacity:**
   - Single-stimulus recipient recovery at `t = +500` without external reset: `max(c0_r0, c1_r1, c2_r2) < 0.15` (WP02 baseline: `0.5156` permanently latched).
   - Alternating distinct stimulus selectivity after prior `C2` + `250` steps: `alt_mar30 >= 0.08` (WP02 baseline: `-0.2050`).
   - Burst (`C0 @ 0, C1 @ 60, C2 @ 120`) + `400` steps silence recovery: `burst_mar30 >= 0.08` (WP02 baseline: `-0.0002`).
4. **Preserved & Improved Selectivity & Finite Retention:**
   - `mar30 >= 0.10`, `mar60 >= 0.09`, `btw120 >= 0.04`, `btw240 >= 0.025` (no regression vs WP02 baseline).
   - Frozen discovery-only decoder balanced accuracy across canonical + jitter + amplitude (`0.80x`, `1.20x`) variants `>= 90%`, retaining `>= 25pp` excess over aggregate linear readout at `65k`.
5. **Functional Reciprocal Modulation (`R -> B` and `B -> R`) & Controls:**
   - `R -> B` preserved: `hist_2x2_bg >= 0.35` intact, collapsing to `0.0000` under `CUT_REC_TO_BG`.
   - `B -> R` causal role on downstream recipients: reproducible drop under `CUT_BG_TO_REC` and `STATIC_BG_GAIN` on `mar30` AND on post-recovery delayed history (`t_probe = 180`), with explicit comparison against `PASSIVE_M_ONLY` and `PHASE_SHUFFLED_BG`.
6. **Structural Relaxation Robustness (`C3`):**
   - Preserve `C3_COEFF_ONLY (0.50)` and `C3_ROLE_ONLY (0.25)` (`mar30 >= 0.08`).
   - Improve `C3_BRIDGE_ONLY (0.10)` and test `C3_BRIDGE_ONLY (0.25)` honestly across fresh roots.
7. **Scale Confirmation (`65k`, `256k`, `1M`):**
   - Confirm primary incumbent vs WP02 baseline under identical local laws on genuinely fresh sealed holdout roots (`65k: 90001..90004`, `256k: 90101..90102`, `1M: 90201..90202`).

---

## 2. Panel Split & Anti-Leakage Protocol

- **Regression Fixture:** WP02 seed `60001` (`65k`) for bit-exact baseline parity (`|diff| < 1e-7`).
- **Discovery / Iterative Refinement Panel:** `16k` scouts (`2001, 2002`) and `65k` discovery validation (`2001..2004`).
- **Frozen Decoder Fit:** Fit strictly on `65k` discovery roots (`2001..2004`) and persisted to `runs/wp03/wp03_frozen_decoder.json` **before** evaluating any sealed holdout root.
- **Sealed Final Holdout (Never Tuned Against):**
  - `65k` (`4` roots): `90001..90004` (`3,000`-step longitudinal)
  - `256k` (`2` roots): `90101..90102` (`2,000`-step longitudinal)
  - `1M` (`2` roots): `90201..90202` (`1,000`-step longitudinal)
