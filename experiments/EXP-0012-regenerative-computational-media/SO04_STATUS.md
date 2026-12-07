# EXP-0012 SO-04 — Live Research Status (`CAMPAIGN CLOSEOUT — READY FOR SCIENTIFIC OBJECTIVE REVIEW`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`; PI Interim Steering: `PR #51#issuecomment-7466541262`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (`0` bytes diff on all SO-01/02/03 files)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & `SO04_SPEC.md`)
- **Campaign Window:** `2026-12-06T10:14:34-08:00` → `2026-12-06T16:33-08:00` (`6h 18m` total; authorized 6h soft horizon reached, strictly non-compute closeout after `16:30`)
- **Total Sealed Holdout Compute:** `16,529.61 s` (`6` suites, `20` JSON artifacts, `14` `/usr/bin/time -l` logs), peak RSS **`1,036.9 MiB` (`1.01 GiB`)**, **`0` swaps**.
- **Final Verdict:** `SUBSTANTIAL SCIENTIFIC ADVANCE — SCOPED PARTIAL + CLAIM 5 FULL PASS` — **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (see [SO04_REPORT.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO04_REPORT.md)).

---

## Final Summary of Completed Evidence

- **Suite A (`long50k`, `99701..99702`):** `SO04_DualComp_P2` `0` latches, `100% b_rec`, `aged50k = 0.8750 (+0.411)` vs `SO03_P2 0.531 (+0.127)`.
- **Suite B (`fluid_holdout`, `99701..99704`):** **Claim 5 FULL PASS** (`SO04_Fluid_Unified`: isolated Oja `5.17×`, continuous no-reset `latch=0 / IntAcc=1.000`, selective perturb `-21.2% vs -4.9%`, matched-dose `tf=145.6×`, endogenous Fluid G2 `0.4525`, `267×–2,375×` collapse).
- **Suite C (`ablation65k`, `99701..99704`):** Double causal necessity proven on `4/4` roots (`no_dend: 0.938 -> 0.531`; `no_vip: mnA +0.441 -> +0.287`).
- **Suite D (`holdout65k`, `99701..99704`):** `SO04_DualComp_P2` `Aged = 0.922` (`+18.8pp` over `P1`), `G2 = 0.510` (`9.55×` cut), `G4 UA = +0.276 / UB = +0.188` (disclosed `w_xz < w_xw` 2-hop retention mechanism), `Track D = 0.500 vs sham 0.281 (+0.219)`.
- **Suite E (`holdout65k_fulllaw`, `99701..99704`, 100% `NONE` ITI):** `SO04_F12_Quiet` first positive 4-root full-law mean (`UA = +0.152, UB = +0.053`, `Aged = 0.906`, `Track D = 0.648 vs sham 0.445 [+0.203]`) while `M5_REF` (`-0.004`) and `SO03_P2` (`-0.014`) collapsed.
- **Suite F (`holdout256k`, `99801..99802`):** `SO04_DualComp_P2` **`Aged = 1.000 / 1.000` (`minA = +0.257 / +0.136`, `4/4` phases on `2/2`!)**, `G2 = 0.507 (12.0×)`, `G4 UA = +0.278 / UB = +0.095`, `Track D = 0.656 vs sham 0.312 (+0.344)`.
- **Artifacts:** `SO04_REPORT.md`, `SO04_SPEC.md`, `SO04_LEDGER.md`, `SO04_NAV_GRAPH.md`, `SO04_LITERATURE.md`, `so04_manifest.yaml`, `so04_analyze.py`, `runs/so04_holdout/`, `runs/so04_holdout_fulllaw/`.
