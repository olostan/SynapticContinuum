# EXP-0012 SO-02 — Chronological Investigation Ledger

- **Objective:** `olostan/SynapticContinuum#46` (SO-02 — Endogenous computational continuity and useful autonomous activity)
- **Base Commit:** `dee88408478e280c58ec78db9108516e84d88706` (`main`)
- **Campaign Start:** `2026-12-05T21:17:39-08:00` (Nominal cap: `23:17:39`, Absolute cap: `00:17:39`)

---

## Entry 0 — Campaign Initialization & Predeclared Protocol (T+00:05)
- **State:** Verified PR #45 merged at `dee88408478e280c58ec78db9108516e84d88706` with PI acceptance `#issuecomment-7452148561` and release amendment `#issuecomment-7452160565`. Checked out clean branch `experiment/exp-0012-so02-endogenous-continuity`.
- **Root-Cause Diagnosis of SO-01 Dormancy:** In `so01_medium.hpp`, `bg_eff` enters `A0..A2` and `B0..B2` strictly multiplicatively on `intra_a`. Once an episode recovers (`intra_a -> 0`), `drive <= 0 < th (0.15)` permanently without external sensory `coinc`. Furthermore, Org B's leaky integrator (`emit_slow_decay = 0.94`) cannot distinguish Sustained vs. Fragmented matched-dose emissions.
- **Predeclared Protocol:** Committed `SO02_SPEC.md`, `SO02_LEDGER.md`, and `so02_manifest.yaml` with strictly separated discovery (`4001..4004`) vs. sealed holdout (`98001..98004`, `98101..98102`) roots, held-out history variants (`V_C, V_D`), competing mechanism families (`M1`, `M2`, `M3`), and fail-closed gates for G0–G4 + Cross-Regime.
- **Next Strategy:** Open research PR early; implement `so02_medium.hpp` and fast discovery screening harness (`so02_disc.cpp`) comparing Baseline 0 (`SO01_incumbent`), `M1` (plastic BG-fluctuation recurrent medium), `M2` (non-plastic rebound), and `M3` (cross-org reciprocal re-entry) on `16k` discovery seeds `4001, 4002`.
