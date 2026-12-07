# EXP-0012 SO-04 — Live Research Status (`FOCUSED CLOSEOUT COMPLETE — READY TO MERGE`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`; Final PI Review: `PR #51#issuecomment-7468558029`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (`0` bytes diff on all SO-01/02/03 files)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & `SO04_SPEC.md`)
- **Campaign Execution Window & Overrun Disclosure:** Start `10:14:34-08:00`; hard heavy-compute cutoff `16:14:34-08:00`; closeout cap `16:29:34-08:00`. All 6 sealed holdout suites ran sequentially (`16,529.61 s`, peak RSS `1,036.9 MiB`, `0` swaps). Suites A–E and `holdout256k s=99801` completed before cutoff (`16:03:27`); **`holdout256k s=99802` (`16:03:27 → 16:30:25`) exceeded the heavy-compute cutoff by `15m 51s`**, and initial closeout commit `ef750ec` (`16:32:54`) exceeded the closeout cap by `3m 20s` due to lacking a global absolute-deadline watchdog. Preserved honestly without rerun or extension.
- **Final Verdict:** `SUBSTANTIAL SCIENTIFIC ADVANCE — SCOPED PARTIAL + CLAIM 5 AGGREGATE PASS` — **`READY TO MERGE`** *(awaiting owner authorization; see [SO04_REPORT.md](SO04_REPORT.md))*.

---

## Reconciled Summary of Completed Evidence

- **Claim 1 (`SO04_DualComp_P2` — `STRONG PARTIAL`):** `65k` `Aged = 0.922` vs `P1 0.734` (all 4 minima negative); `ablation65k` `no_dend` drops acc on `4/4`, `no_vip` ties acc on `99702` while dropping `mnA` on `4/4`; `no_bga` mixed (higher harvest `0.781` vs `0.406`, worse specificity `-0.438` vs `-0.344`). Controlled G4 `UA +0.276` (`< +0.35`), `UB +0.188`, `w_xz < w_xw` on `4/4` (2-hop retention plausible, not proven).
- **Claim 2 (`STRONG PARTIAL`):** Real endogenous history-conditioned G2 (`0.510 / 0.0533 = 9.55×`, misses `0.04 / 10×`; `M5 0.516` equally strong; age/settle & carrier-proxy caveats disclosed).
- **Claim 3 (`PARTIAL OVERALL`):** `long50k` `0` latches, `terminal_open=1` each, `aged50k = 0.875` beats `P2 (0.531)` but loses to same-root `P1 (1.000)`, low `H_trans (0.034)`; `256k` `Aged = 1.000` (`minA > 0`), `G4 UA = +0.278 (< +0.30, < M5 +0.318)`, `99802` completed `15m 51s` past cutoff.
- **Claim 4 (`PARTIAL`):** Full-law `SO04_F12_Quiet` `UA = +0.152` (`4/4` positive vs `M5 -0.004 / P2 -0.014`), **but `shuf_dose_ok = false` on `4/4` `F12_Quiet` roots** (unmatched shuffle not a valid control); Track D cycling (`fZ < fW`) remains.
- **Claim 5 (`SO04_Fluid_Unified` — `AGGREGATE NUMERIC PROTOCOL PASS`, engineered pools):** All 5 aggregate floors cleared across 4 roots (`Oja 5.17×`, `latch=0 / IntAcc=1.0`, `Pert -21.23% vs -4.94%` [2 roots `< 20%`], `MatchedTF 145.6×` at carrier dose `38.7–45.0`, `Fluid G2 0.4525`, `267–2,375×` collapse).
- **Artifacts:** [SO04_REPORT.md](SO04_REPORT.md), [SO04_SPEC.md](SO04_SPEC.md), [SO04_LEDGER.md](SO04_LEDGER.md), [SO04_NAV_GRAPH.md](SO04_NAV_GRAPH.md), [SO04_LITERATURE.md](SO04_LITERATURE.md), [so04_manifest.yaml](so04_manifest.yaml), [so04_analyze.py](so04_analyze.py).
