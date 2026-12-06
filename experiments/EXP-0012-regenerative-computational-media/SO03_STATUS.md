# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Final Status:** `FOCUSED SCIENTIFIC CLOSEOUT COMPLETE — READY TO MERGE` *(awaiting owner authorization)*
- **Last Updated:** `2026-12-06T09:33:00-08:00`
- **Campaign Start → Overnight Stop → PI Review Closeout:** `2026-12-06T00:03:10-08:00` → `03:31-08:00` (`~3h 28m`) → `09:33-08:00` (non-compute closeout only; zero battery reruns)
- **Charter:** `olostan/SynapticContinuum#48` · **PI Review:** `PR #49#issuecomment-7461583546`
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (SO-01/SO-02 strictly untouched)
- **Frozen Candidate SHA:** `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a` (`0` bytes diff on `src/` & `SO03_SPEC.md` §1–§4)
- **Research Branch / PR:** `experiment/exp-0012-so03-adaptive-computational-ecology` / `olostan/SynapticContinuum#49`

---

## Focused PI Closeout Summary (Zero Reruns, Original Evidence Preserved)
1. **Reconciled Claims 1–5 (`SO03_REPORT.md` & `SO03_SPEC.md` §5 Addendum):**
   - **Claim 1 (`P1_MOD_STP`):** **Strong Partial** (`65k acc=0.781, mnA=+0.343`, `256k acc=0.875`, `Hs|D|=0.036`; `3/4` negative worst `min_a`, `256k` per-root `min_a=[-0.254,+0.255]`, fails `no_bore` necessity, `G4` null).
   - **Claim 2 (`P2_BG_ADAPT`):** **Partial; `BG_B` attribution falsified** (`65k UA=+0.424, UB=+0.174`; `PASSIVE` margin `+0.081 < +0.10`, `99503 UB < CUT`, extended `t=60..220` window also yields `M5_REF UB=+0.157/+0.175`, `P2_no_bg_adapt` `+0.187` matches `P2_intact`; `CUT_BG_TO_A` training ITIs & `V_K == SO02 V_G` disclosed).
   - **Claim 3 (`Track D`):** **Falsified on `P2_BG_ADAPT`** (`0.391` loses to `M5_REF` `0.688/0.812`, `cut_inter`, `no_idle`, `fW > fZ`); `P2_no_bg_adapt` (`0.65625` vs `sham 0.53125`, `+0.125 < +0.15`, `fZ 0.234 < fW 0.531`) preserved as Pareto lead.
   - **Claim 4 (`50k` / `256k` / `G2`):** **Partial overall** (`50k` scoped continuity positive `0` latched, `sw_ok=true`; **`G2` replay/pulse blocked** as artificial `+0.35` boost positive control & unequal-dose waveform test only; `256k`/`ablation65k` `cut_bg`/`rescue_bg` explicitly marked **`NOT EXECUTED`**; `65k G1 CUT_A_TO_B` residual `B` `0.314–0.396` disclosed).
   - **Claim 5 (`SO03_C_Fluid`):** **Partial exploratory result** (`4/4` per-seed stdout recovered in `runs/so03_holdout/logs/suite_b_fluid.log`; `NoPlast` coupling, `reset_c2_fast`, examiner-triggered `IntAcc`, and `100` vs `140` step `S/F` dose caveats documented).
2. **Artifacts, Digests & Docs Recovered/Updated:**
   - Recovered all 5 raw holdout task logs (`runs/so03_holdout/logs/suite_a..e.log`, including all 4 per-seed fluid stdout lines).
   - Added full SHA256 digests + explicit `unexecuted_and_unavailable` accounting to `so03_manifest.yaml`.
   - Committed Phase 0 `lit-scout` citations/equations in `SO03_LITERATURE.md` and updated `SO03_NAV_GRAPH.md` with actual decisions, falsifications, `P2_no_bg_adapt`, and successor handoff.
   - Candidly reconciled the `~3h 30m` stop decision (premature relative to `10h` soft horizon; no automatic resumption without owner authorization).

---

## Successor Handoff & Resume Procedure
Preserve all 5 Pareto references (`M5_REF`, `SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, **`P2_no_bg_adapt`**, `SO03_P3_TwoPoolGen`, `SO03_C_Fluid`). Next campaign (`SO-04`, fresh seeds `>= 99701`) should first harden apparatus invariants (full-state `isfinite`, true factorial G2 replay & matched-dose controls, Track D/CR `Watchdog` + `sw`/`cw` audits, continuous `50k` detector, per-variant JSONs, 100% full-law G4 ITIs) and pursue `P1 + P2_no_bg_adapt` unification, inhibition-gated Track D, and isolated-Oja / continuous-lifetime fluid regions.
