# EXP-0012 SO-01 — Operational Protocol & Scientific Specification

- **Objective Issue:** `olostan/SynapticContinuum#44` (including PI Release Amendment `#issuecomment-7450270714`)
- **Base Commit:** `cc72064bf38b8740eea7619fa382c34a8736bb2e` (`main`, post-WP03 merge)
- **Branch:** `experiment/exp-0012-so01-selective-internal-comp`
- **Status:** `PREDECLARED — ACTIVE INVESTIGATION`
- **Budget:** `2h` nominal / `3h` absolute cumulative wall cap; M5 Pro (`18` cores, `64 GiB` RAM, `<= 40 GiB` RSS cap); single coordinated heavy execution on host.

---

## 1. Immutable Reference & Regression Fixtures

All prior WP02 and WP03 artifacts and configs remain untouched:
- `v0_wp02_baseline`: exact recovered WP02 C1 5-param + 3-param law.
- `wp03_H1_clean_m990`: frozen WP03 primary incumbent (solves no-cue homeostasis & recipient recovery, but saturates background `act → 1.0`, `R → 0.588` under 12k-step continuous stimulation).
- `wp03_H2_balanced`: frozen WP03 Pareto alternative.
- Exposed WP02/WP03 seeds (`60001`, `90001..90004`, `95001..95002`, `95101`) are used **strictly as regression comparators**, never as SO-01 holdout validation.

---

## 2. Strictly Separated Seed Splits

- **Discovery / Calibration / Ablation:**
  - `16k`: `3001, 3002`
  - `65k`: `3001, 3002, 3003, 3004`
- **Sealed Holdout Validation (frozen before evaluation; zero tuning on these seeds):**
  - `65k` (primary claimed behavior, 4 independent fresh roots): `96001, 96002, 96003, 96004`
  - `256k` (medium-scale confirmation, 2 independent fresh roots): `96101, 96102`
  - `1M` (large-scale confirmation, 1 independent fresh root): `96201`

All readouts/decoders (if used) are fit **exclusively on discovery roots (`3001..3004`)** and frozen (with full weights exported to JSON) before any holdout root is touched.

---

## 3. Goal-by-Goal Operational Definitions, Effect Floors & Falsifiers

### G0 — Preserve Computational Life & Capacity Under Continuous Stimulation
**Known Bottleneck (from WP03 closeout):** In H1, cumulative `rec → bg` radial forcing (`rm_eff ≈ +0.42`) pushes dormant Hopf oscillators past $\mu = 0$ onto the active limit cycle, while local inhibition + fatigue at 100% occupancy (`mu ≈ -0.2335`) remains above the saddle-node bifurcation ($\mu_{\text{SN}} = -0.2894$), trapping oscillators active permanently.

**Operational Gates (tested on 12,000-step continuously stimulated stress test, 32 mixed cues, NO resets, AND same-lifetime G1/G2 runs):**
1. **Hard validity:** 100% finite, zero NaNs, `sham == 0.0`, matched-branch dose diff `<= 5%`, no global occupancy target/controller, no cue-ID routing, no runtime decoder.
2. **Bounded non-saturated background across all ages (`0, 3k, 6k, 9k, 12k`):** `0.15 <= bg_act <= 0.80`, `Kuramoto R < 0.25`.
3. **Active↔dormant turnover:** `a2d > 0.001` AND `d2a > 0.001` per 200-step window after initial transient.
4. **Recipient recovery without reset:** `rec_max_r < 0.05` at every diagnostic checkpoint (`0, 3k, 6k, 9k, 12k`) and at `t = +500` post-cue.
5. **Selectivity & drift vs. information separation:** Raw `mar30 >= 0.10` at every age; report **both** frozen early decoder accuracy (target `>= 85%`) and fresh/late-calibrated readout accuracy to distinguish manifold drift from lost information.
6. **Preserved delayed `R → B → R` causal loop:** Post-recovery (`pre_max_r < 0.01`) delayed interaction at `t_probe = 180`: `hist_del_rec >= 0.05`, collapsing by `>= 5×` under `CUT_BG_TO_REC_PROBE_ONLY` and `CUT_REC_TO_BG_THRU`.

---

### G1 — Internal Activation Becomes a Stimulus (Org A → Internal Emission → Org B)
**Architecture & Zero-Leakage Invariant:**
- Two physically distinct distributed computational organizations (**Org A** and **Org B**) coexist in the same continuous medium.
- External sensory stimulation (`port_in`) injects **exclusively** into Org A's sensory module `S_A`.
- **Hard Edge Audit:** `count(edges from port_in or S_A to any Org B node) == 0`.
- Org A's computational assemblies (`A0, A1, A2`) project internally to Org B via **sparse, shared, untyped internal edges** (no `A_k → B_k` dedicated destination wiring; Org B performs a local temporal/receptive transformation rather than a 1-to-1 copy).

**Operational Gates (3 informative patterns `C0, C1, C2` + jitter `J0..J2` + amp `0.8x/1.2x` + 2 matched-energy nuisances `N6, N7` + no-cue `N8`; NO second external event):**
1. **Downstream Org B selectivity:** Robust margin `B_mar >= 0.08` on Org B's own regional features (`btw_B - max(jit_B, nuis_B)`).
2. **Distributed selectivity vs. global aggregate:** Frozen discovery-only regional Org B readout accuracy `>= 90%` on holdout variants, exceeding global-aggregate Org B readout by `>= 25 pp` (ruling out total-activity or global ignition wave).
3. **Internal dose accounting:** Report actual delivered internal signal dose `dose(A → B)` across `C0, C1, C2, N6, N7`.
4. **Autonomous Org B recovery:** `B_recov_max_r < 0.05` by `t = +500` without reset.
5. **Causal mediation & rescue (cloned common-time controls):**
   - `CUT_A_TO_B_PROBE_ONLY` (cut ONLY at `t >= 14`, strictly AFTER external cue ended at `t = 8`): collapses `B_btw` by `>= 10×` (ruling out direct external stimulus leakage).
   - `SHUFFLE_A_TO_B_TEMPORAL` / `ENERGY_MATCHED_UNSTRUCTURED` (matched total internal energy, scrambled temporal/pattern structure): collapses `B_mar` by `>= 3×` (ruling out unselective internal energy wave).
   - `RESCUE_A_TO_B` (transplanting/replaying Org A's recorded internal emission into a cut/un-stimulated Org B): restores `>= 80%` of intact `B_mar`.
   - `SHAM_CLONE == 0.0`.

---

### G2 — Context-Sensitive Internal Computation (Source × Context Factorial in Org B)
**Operational Setup:**
- Org B possesses an endogenous local modulatory/receptivity context state (`Ctx_X` vs `Ctx_Y` vs `Ctx_Neutral`), established prior to Org A stimulation and allowed to recover so Org B's active firing `pre_B_max_r < 0.01` before Org A is even stimulated.
- Org A is then stimulated (`C0`, `C1`, `C2`, or no-cue) and emits the **same** internal pattern (verified `emit_dose_diff <= 5%` across contexts).

**Operational Gates:**
1. **Non-additive Source × Context factorial interaction:** `G2_interact >= 0.08` (norm of `[f_B(Ctx_X, Emit) - f_B(Ctx_X, NoEmit)] - [f_B(Ctx_Y, Emit) - f_B(Ctx_Y, NoEmit)]`), after subtracting residual prior-context drift.
2. **Qualitative / routing shift (not mere uniform scalar gain):** At least one Org A emission reverses or shifts the dominant/signed Org B response across `Ctx_X` vs `Ctx_Y` (explicitly measured via signed Org B contrast and cosine/winner change).
3. **Matched-context source selectivity preserved:** Within each context (`Ctx_X`, `Ctx_Y`), distinct Org A emissions (`C0, C1, C2`) remain selectively distinguishable (`B_mar >= 0.06`).
4. **Probe-only causal controls:**
   - `CUT_B_CTX_MOD_PROBE_ONLY` (severing Org B's local context/background modulation ONLY during emission arrival): collapses `G2_interact` by `>= 5×`.
   - `CUT_A_TO_B_PROBE_ONLY`: collapses `G2_interact` by `>= 10×`.
   - `PASSIVE_M_B_PROBE_ONLY` vs `STATIC_BG_B_PROBE_ONLY`: quantifies dynamic carrier vs. slow modulatory trace `m`.

---

### G3 — Indirect, Less Address-Dependent Communication (Stretch, Conditional on G0–G2)
- Shared untyped Org A emitter pool feeding multiple candidate receiver organizations/subpopulations (`Org B1`, `Org B2`) with zero destination-addressed wiring.
- Changing local receptor/modulatory state in `Org B1`/`Org B2` alters which receiver responds to the **exact same** Org A emission without modifying any sender edge or address.
- Explicit comparison against a **fixed typed-bridge control** (`A_k → B_k`), shuffled/irrelevant emissions, and matched topology/compute controls.

### G4 — Composition (Exploratory, Conditional on G0–G2)
- Multi-hop (`Org A → Org B → Org C`) or closed-loop (`Org A → Org B → Org A`) internal propagation within the same continuous lifetime, with full recovery and causal cut/rescue on the downstream link.
