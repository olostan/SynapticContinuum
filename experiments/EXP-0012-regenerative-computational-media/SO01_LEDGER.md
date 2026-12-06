# EXP-0012 SO-01 — Investigation Ledger

**Started:** 2026-12-05 19:08 PST (`2026-12-06 03:08 UTC`)  
**Base Commit:** `cc72064` (`main`, post-WP03 merge)  
**Lead:** Antigravity Neon  
**Budget:** 2h nominal (until 21:08 PST) / 3h absolute (until 22:08 PST)

---

## Status Dashboard

| Goal | Status | Current Best Evidence | Next Step |
| :--- | :---: | :--- | :--- |
| **G0** (Life & capacity under continuous stim) | `IN PROGRESS` | Root cause of H1 12k-step saturation identified analytically ($\mu_{\text{active}} = -0.2335 > \mu_{\text{SN}} = -0.2894$) | Test local overcrowding-return homeostasis + radial/trace coupling balance on 12k-step stress test |
| **G1** (Internal activation → downstream Org B) | `DESIGNED` | Protocol & zero-leakage architecture predeclared in `SO01_SPEC.md` | Implement Org A → shared internal emitter → Org B medium & causal cut/rescue suite |
| **G2** (Context-sensitive internal computation) | `DESIGNED` | Source × Context factorial + probe-only context-cut controls predeclared | Integrate Org B local modulatory context state into SO-01 medium |
| **G3** (Indirect, less address-dependent comm) | `PLANNED` | Shared untyped emitter pool + receptor-state selection designed | Test multi-receiver selection vs. fixed typed-bridge control |
| **G4** (Composition / multi-hop / feedback) | `EXPLORATORY` | Conditional on G0–G2 | Evaluate if time remains after G0–G2/G3 holdout |

---

## Chronological Log

### Entry 0 — Campaign Initialization & First-Principles Diagnosis (19:08–19:15 PST)
- Checked out `main` at `cc72064`, verified clean tree and M5 Pro (`18` cores, `64 GiB` RAM).
- Read Issue #44, PI release amendment (`#issuecomment-7450270714`), `WP03_REPORT.md`, `wp03_medium.hpp`, `wp02_org.hpp`.
- **Root-cause diagnosis of WP03 H1 G0 bottleneck:**
  - In `step_wp03` (`role == 4`), radial Hopf term is $\dot{r} = (\mu + 1.25 r^2 - 1.35 r^4) r$, with saddle-node bifurcation at $\mu_{\text{SN}} = -1.25^2 / (4 \times 1.35) = -0.28935$.
  - During stimulation, `rm_eff = rec_to_bg * rec_mod ≈ +0.42` drives dormant oscillators above $\mu = 0$ onto the limit cycle.
  - After stimulation ends, even at `act = 1.0` (`nbr_amp ≈ 0.85`, `fat_v ≈ 0.50`), H1 gives $\mu = -0.04 - 0.11(0.85) - 0.20(0.50) = -0.2335 > -0.2894$, so recruited oscillators are **permanently trapped** above the saddle-node!
  - **Candidate physical fixes to test in Cycle 1 (strictly local, zero global controller):**
    1. **Local overcrowding-return homeostasis:** Increase `bg_amp_inh` (and/or nonlinear local density inhibition `nbr_amp^2` + `bg_fatigue_gain`) so that when local `nbr_amp` exceeds equilibrium (~`0.55–0.65`) and `fat_v` is elevated, $\mu$ crosses below $\mu_{\text{SN}} = -0.2894$, turning excess oscillators dormant until local `nbr_amp` drops back to equilibrium (`~0.35–0.45`) where $\mu > \mu_{\text{SN}}$ stabilizes the remaining active oscillators (preventing extinction!).
    2. **Decouple `rec → bg` radial recruitment from modulatory trace `m`:** Scale radial forcing (`rec_to_bg_rad_scale < 1`) separately from `m[i]` accumulation (`rec_to_bg`), preserving the delayed `R → B → R` loop (~79% `m`, ~21% dynamic amp) without unselectively recruiting 100% of dormant background oscillators.
    3. **Combined mechanism:** Moderate radial coupling + overcrowding-return homeostasis so stimulus-recruited oscillators participate transiently in dynamic `R → B → R` and then return to balanced equilibrium (`act ≈ 0.45–0.55`, `R < 0.05`) with healthy two-way turnover!
- Created branch `experiment/exp-0012-so01-selective-internal-comp`, committed `SO01_SPEC.md`, `so01_manifest.yaml`, `SO01_LEDGER.md`, and opened early research PR.
