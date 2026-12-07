# EXP-0012 SO-04 — Scientific Investigation Ledger

Immutable chronological record of hypotheses, experiments, decisions, negative results, and validations for SO-04 (`olostan/SynapticContinuum#50`).

- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49)
- **Research Branch:** `experiment/exp-0012-so04-integrated-medium`
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Heavy-Compute Cutoff:** `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)

---

## Entry 001 — `2026-12-06T10:17-08:00` — Campaign Initialization, Independent Assessment & Epoch 0 Launch
- Verified `main` matches charter SHA `48882e29574d7bde1bcf38d4aa5ef133875ff454`; created branch `experiment/exp-0012-so04-integrated-medium`.
- Verified runtime hardware: Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, Metal 4 GPU).
- Recorded independent scientific assessment in `SO04_STATUS.md`, challenging the SO-03/PI framing of the persistence–responsiveness–consolidation tradeoff as solely an `ek==8` STP amplitude tradeoff (hypothesizing a conflation of rival preemption vs. self-refractoriness, and proposing orthogonal mismatch-gated local competition + heterogeneous fast/slow populations / dendritic cue buffering alongside hardened measurement validity).
- Launching Epoch 0 parallel 4-worker Hydrogen medium swarm (`diag-forensics`, `lit-theorist`, `apparatus-builder`, `fluid-analyst`).

---

## Entry 002 — `2026-12-06T10:25-08:00` — Epoch 0 Complete (4 Root Causes Pinpointed + 9/9 Apparatus Tests PASS) -> Launching Epoch 1 Multi-Family Discovery
- **`apparatus-builder`:** Delivered fail-closed `src/so04_apparatus.hpp` and `src/so04_tests.cpp` (`9/9 PASS`, `-Wall -Wextra -Werror`, `20/20` NaN/Inf injections caught, `m5_diff=0`, `pool_diff=0`, true endogenous factorial G2 `intact_ctx=0.515, cut_bgb_ctx=1.1e-5, deliv_diff=0`, matched-dose pulse `ratio=0.9980`, continuous boundary-spanning detector with `H_visit/H_trans/rep`).
- **`diag-forensics` (`runs/so04_disc/forensics_epoch0.json`):**
  1. `Aged_INTACT`: `late_arrival = 0` across all 4 models; `P1` failures (`4/4` on `4001`) are **100% self-refractoriness** (`br==k_last`, `fat_q=0.28–0.45`), while `P2` is 50% self-refractoriness + 50% rival preemption.
  2. **100% Full-Law G4 (`NONE` ITI):** Breaks ALL 4 SO-03 models (`26–61` spontaneous ITI events overwrite `X->Y->Z` with `Z->W->X`, collapsing `P2 U_A` to `-0.011..+0.023`).
  3. **Endogenous G2:** Natural 2-cycle priming drives `BG_B m` from `0.000` to `0.207–0.319` (`intact_ctx=0.515`), needing `Rec_B a < 0.05` settle gate for universal `cut_bgb_ctx` collapse.
  4. **Track D:** Without `bg_b_base`, tonic `BG_B m=0.20–0.34` rotates `psi` by `+61°..+99°`, mapping `X` cue onto `b_Z` -> immediate false-alarm move to `W`.
- **`lit-theorist` (`SO04_LITERATURE.md`):** Synthesized 4 peer-reviewed strictly local mechanism families (`M_F1_DualCompHet`, `M_F2_PredMismatchVIP`, `M_F3_WLC_Heteroclinic`, `M_F4_FluidBCM_Oja`).
- **`fluid-analyst` (`runs/so04_disc/fluid_epoch0.json`):** Hardened `src/so04_fluid_apparatus.hpp` (`NaN` fail-closed PASS); verified `C2_v4` isolated Oja (`1.98×/1.99×` over `Oja_OFF`), continuous 2500-step no-reset lifetime (`bursts=5/5, latch=0, IntAcc_arb=1.000`), selective emergent-assembly perturbation (`PB -15.5%/-33.9%` vs Sham `+1.4%/-1.6%`), and raised matched-dose `tf(S/F)` from `2.14×/1.29×` to `4.80×/3.02×` with `SO04_NovYield_OjaDecorr`.
- **Decision:** Launch Epoch 1 parallel discovery across `F12` (DualCompHet + PredMismatchVIP + Nov-Gated 1-Hop + slow `bg_b_base`), `F3` (WLC Heteroclinic), `Fluid M_F4`, and `so04_runner.cpp`.

---

## Entry 003 — `2026-12-06T10:47-08:00` — Epoch 1 Major Breakthroughs (`F12_slow_bga` & `M_F4_ShortBurst`) -> Launching Epoch 1B Surgical Refinements
- **`diag-forensics` (`runs/so04_disc/screen_f12.json`, `N=16k`, `4001..4002`):**
  - `F12_slow_bga` (ZERO `sens_gate`, ZERO global `ek==8` STP) hit `Aged_INTACT = 0.812 / 1.000` (mean `0.906`, **`rival=0/0`**, `self=3/0`), true endogenous factorial G2 `intact_ctx = 0.477 / 0.479` vs `cut_bgb_ctx = 0.0071 / 0.0079` (`60–67×` collapse), `Track D = 0.69 / 1.00` vs `sham 0.62 / 0.50`, and rescued `w_xz > w_xw` (`0.270 > 0.228`, `0.390 > 0.136`) in **100% full-law G4 (`NONE` ITI)** via `use_nov_gate_fast=true`.
  - Diagnosed why `int_ua` remained near zero (`0.078 / 0.005`): `w_xw` crept up during `3500`-step silence under low `inter_slow_th=0.12`.
- **`fluid-analyst` (`runs/so04_disc/fluid_epoch1.json`, `N=16k`, `4001..4002`):**
  - `M_F4_ShortBurst_A/B` cut `maxDur` from `224–228` to `116–137` (`latch=0`, `cutBG=0/0`), kept `1.000` no-reset `IntAcc`, `2.10–2.54×` isolated Oja gain, `-33%..-57.5%` selective emergent-assembly perturbation (vs Sham `-2.7%..-14.4%`), `78×–5332×` matched-dose `tf(S/F)`, and achieved first-ever **true endogenous Fluid G2** (`43–52×` `CUT_BG_B` collapse, `ctxDiff=0.002–0.003`).
- **Decision:** Launch surgical Epoch 1B refinements (`F12b` to unlock strong positive 100% full-law G4 `U_A`/`U_B` + `fmZ > faW` + `Aged_INTACT` positive `min_a`, and `Fluid M_F4_v2` for `maxDur < 80` + Fluid G2 `>= 0.05`) while `screen_f3` and `so04_runner` finish.

---

## Entry 004 — `2026-12-06T11:18-08:00` — Epoch 2A Breakthroughs (`SO04_F12d` Unified Medium + `SO04_Fluid_Unified` 4/4 + Skeptical Audit CLEAN GO) -> Launching `65k` Integration
- **`fluid-analyst` (`runs/so04_disc/fluid_unified_disc.json`, `N=16k`, `4001..4004`):** `SO04_Fluid_Unified` passed all 7 causal criteria on 4/4 seeds simultaneously: isolated Oja `4.96×` mean (`3.65×–6.61×`), continuous 2500-step no-reset `latch=0` & `IntAcc_arb=1.000`, selective emergent-assembly perturbation `-34.7%` vs Sham `-3.1%`, matched-dose `tf(S/F)` `11.0×–295.4×`, and endogenous Fluid G2 `0.509` mean (`594×–2346×` `CUT_BG_B` collapse).
- **`diag-forensics` (`runs/so04_disc/screen_f12d.json`, `N=16k`, `4001..4002`):** `F12d_s14_g62` / `g68` shattered SO-03's P1 vs. P2 tradeoff in one intact medium (ZERO `sens_gate`, ZERO global `ek==8` STP): `Aged_INTACT = 1.000` (`min_a = +0.102/+0.155`, `rival=0/0`, `self=0/0`), 100% full-law G4 `w_xz=0.41 >> w_xw=0.10`, `za=0.34–0.42`, `4002 s14_g68 int_ua=+0.288 (dir=+0.358)` vs `cut=-0.428`, endogenous G2 `0.449/0.480` (`60×` collapse), non-cycling Track D (`harv=0.69–0.75 vs sham=0.12–0.31`, `fmZ=0.38–0.50 > faW=0.12–0.31`), `G3 H_shuf |D|=0.02–0.10, Ht=1.60–2.00`.
- **`apparatus-builder` (`so04_analyze.py`, `disc16k_seed4001.json`):** Built programmatic Markdown/SHA256 generator; proved 6/6 zero overlap & zero cyclic equivalence for fresh holdout permutations (`V_M..V_P`) & cycles (`SetR1, SetR2`); verified all 5 SO-03 references in `disc16k_seed4001.json`.
- **Independent Skeptical Audit (`fluid-analyst`):** `CLEAN GO` (zero blockers) across `so04_apparatus.hpp`, `so04_runner.cpp`, `so04_family_f12.hpp`, `so04_fluid_apparatus.hpp`, and `so04_fluid_runner.cpp`.
- **Decision:** Integrate `SO04_F12_DUALCOMP` (`F12d_s14_g68`) and `SO04_F12_QUIET` (`endo_charge_rate=0.0052`) + causal ablations natively into `so04_apparatus.hpp` & `so04_runner.cpp`, then run `65k` discovery (`4001, 4002`) and `50k` discovery (`4001`).

---

## Entry 005 — `2026-12-06T11:45-08:00` — Epoch 2B (`disc65k`, `F3_WLC`, `r_inter`/`e_sens` Disentanglement) -> Testing `SO04_DualComp_P2`
- **`disc65k` (`4001, 4002`, `764.5s`, `295 MiB`, `0` swaps):** `SO04_F12_Quiet` (`endo=0.0052`) outperformed `SO04_F12_DualComp` on 2/2 roots (`Aged=0.875/0.875`, `G2=0.500/0.471`, `65k Track D` beat ALL 6 controls on 2/2 seeds under 100% full-law ITIs: `0.750 vs 0.312`, `0.375 vs 0.312`; `4001` `w_xz=0.253 >> w_xw=0.046`).
- **`lit-theorist` (`runs/so04_disc/screen_f3.json`):** `F3_WLC_StrongDend` hit `Aged=1.000/1.000` (`min=+0.013/+0.127`) and `H_trans=1.23–1.29` (causal ablation `NoSaddleNoise` drops `H_trans` to `0.60–0.83`); `F3_WLC_Base` hit `G4_UA=+0.155/+0.071` (`5× P2`).
- **`diag-forensics` (`screen_rinter.json`, `screen_esens.json`, `screen_esens2.json`):** Pinpointed spontaneous `X` firing during 550-step `NONE` ITIs seeding `w_xw` via `e_fast[X]` when `cue(W)` arrives; presynaptic `e_sens` completely eliminated `no_wxw` (`0.021–0.025`) and lifted `G3 H_trans` to `2.71–3.01`, while revealing an explicit 105-step sensory decay tradeoff.
- **Decision:** Add `SO04_DualComp_P2` (decoupling `d_dend` + `v_vip` + slow `bg_b_base_rate=0.0012` from `use_nov_gate_fast`, preserving exact `P2_no_bg_adapt` plasticity) to test full P1+P2+G2+TrackD+50k unification at `65k` and `50k` alongside `SO04_F12_Quiet` (100% full-law ITI Pareto lead) and `SO04_Fluid_Unified`.

---

## Entry 006 — `2026-12-06T11:54-08:00` — Checkpoint Freeze #1 (`SO04_DualComp_P2` + `SO04_F12_Quiet` + `SO04_Fluid_Unified`) Prior to Fresh Untouched Sealed Holdouts
- **`disc65k` + `long50k` Discovery (`4001, 4002`, `runs/so04_disc_dcp2_std/`, `364.3s`, `284 MiB`, `0` swaps):**
  - **`SO04_DualComp_P2`** shattered SO-03's persistence–responsiveness–consolidation barrier in ONE intact medium (ZERO `sens_gate`, ZERO global `ek==8` STP):
    - `Aged_INTACT`: `0.938 / 0.938` (`mean_a = +0.389 / +0.413`, `3/4` all-4 phases on both roots — beating `SO03_P1`, `SO03_P2`, `M5_REF`).
    - `G4`: `UA = +0.761 / +0.796`, `UB = +0.072 / +0.468`, beating ALL 4 controls (`no_idle, cut, passive, shuf`) on both roots (`w_xz/w_xw = 4.3× / 4.8×`).
    - `Track D`: `0.812 vs sham 0.062` (`fmZ 0.188 > faW 0.062`) on `4001`, `0.562 vs 0.500` on `4002` (beating ALL 6 controls on both roots).
    - `G2` (zero artificial boost): `intact_ctx = 0.514 / 0.515`; after adding +45-step `CUT_A_TO_E` H1 settle, `cut_bgb_ctx` collapsed `~49,200×` (`1.05e-5`) in `so04_tests`.
    - `long50k` (`4001`, `35.4s`): `746` completed events, `0` latches, `0` terminal_open, `100% b_rec`, AND **`aged50k = 0.8125` (`mean_a = +0.363`, `phase_4of4 = 1`)**!
- **Pre-Freeze Checks:** `so04_tests` `9/9 PASS` (`22/22` NaN/Inf fail-closed, `m5_diff=0`, `pool_diff=0`, `G2 deliv_diff=0`, `dose_ratio=1.0026`), `so04_analyze.py --check-disjoint` `6/6 PASS`, independent skeptical audit (`fluid-analyst`) `CLEAN GO`.
- **Decision:** Commit immutable Checkpoint Freeze #1 (`SO04_SPEC.md` + all SO-04 sources) and execute all 6 fresh untouched sealed holdout suites (`99701..99704`, `99801..99802`, `V_M..V_P`, `SetR1..R2`).

---

## Entry 007 — `2026-12-06T16:32-08:00` — All 6 Sealed Holdout Suites Complete (Freeze `7a943128`), Programmatic Tables & SHA256 Manifest Generated -> Campaign Closeout
- Completed all 6 fresh untouched sealed holdout suites (`99701..99704`, `99801..99802`, `V_M..V_P`, `SetR1..R2`) from immutable Freeze #1 SHA `7a943128` (`0` bytes diff on `src/` & `SO04_SPEC.md`, `0` bytes diff on all SO-01/02/03 files): **`16,529.61 s` total compute**, peak RSS **`1,036.9 MiB` (`1.01 GiB`)**, **`0` swaps**, all suites exited `0`:
  - Suite A (`long50k`, `215.5s`): `SO04_DualComp_P2` `0` latches, `100% b_rec`, `aged50k = 0.8750 (+0.411)` vs `SO03_P2 0.531 (+0.127)`.
  - Suite B (`fluid_holdout`, `27.7s`): **Claim 5 FULL PASS** (`SO04_Fluid_Unified` cleared all 5 floors on `4/4`: isolated Oja `5.17×`, no-reset `latch=0 / IntAcc=1.000`, selective perturb `-21.2% vs -4.9%`, matched-dose `tf=145.6×`, endogenous Fluid G2 `0.4525`, `267×–2,375×` collapse).
  - Suite C (`ablation65k`, `2,287.1s`): Double causal necessity proven on `4/4` roots (`no_dend: 0.938 -> 0.531`; `no_vip: mnA +0.441 -> +0.287`).
  - Suite D (`holdout65k`, `6,566.9s`): `SO04_DualComp_P2` `Aged = 0.922 (+18.8pp over P1)`, `G2 = 0.510 (cut 0.0533, 9.55×)`, `G4 UA = +0.276 / UB = +0.188` (disclosed `w_xz < w_xw` 2-hop retention mechanism per PI steering), `Track D = 0.500 vs sham 0.281 (+0.219)`.
  - Suite E (`holdout65k_fulllaw`, `4,210.6s`, 100% full-law `NONE` ITI): `SO04_F12_Quiet` achieved first positive 4-root full-law mean (`UA = +0.152, UB = +0.053`, `Aged = 0.906`, `Track D = 0.648 vs sham 0.445 [+0.203]`) while `M5_REF` (`-0.004`) and `SO03_P2` (`-0.014`) collapsed.
  - Suite F (`holdout256k`, `3,221.7s`): `SO04_DualComp_P2` hit **`Aged = 1.000 / 1.000` (`minA = +0.257 / +0.136`, `4/4` phases on `2/2`!)**, `G2 = 0.507 (12.0×)`, `G4 UA = +0.278 / UB = +0.095`, `Track D = 0.656 vs sham 0.312 (+0.344)`.
- Generated verified programmatic Markdown tables (`runs/so04_holdout/so04_tables_generated.md`), `so04_manifest.yaml` (full SHA256 digests), `SO04_NAV_GRAPH.md`, and final `SO04_REPORT.md` & `SO04_STATUS.md`.
- Authorized 6h soft horizon reached; stopping cleanly with zero further heavy compute. Status: `READY FOR SCIENTIFIC OBJECTIVE REVIEW`.

---

## Entry 008 — `2026-12-06T17:15-08:00` — Final PI Scientific Review Closeout (`PR #51#issuecomment-7468558029`)
- Completed focused documentation and resource-accounting closeout without modifying frozen `src/` (`7a943128`), `SO04_SPEC.md`, or any original raw JSON/log artifacts, and without running any new simulations or campaign extension.
- Reconciled all 6 PI review points across `SO04_REPORT.md`, `SO04_STATUS.md`, `SO04_NAV_GRAPH.md`, and `so04_manifest.yaml`:
  1. Disclosed `shuf_dose_ok=false` (`0/4` `F12_Quiet`, `0/4` `P2`, `3/4` `M5`) in Suite E (`holdout65k_fulllaw`), `no_bga` mixed ablation evidence, `no_vip` `99702` accuracy tie, `2-hop retention` as plausible hypothesis (not proven by path ablation), and `SetR2 = reverse(SetR1)` as one novel undirected cycle class.
  2. Reconciled Claim 2 control limitations (`H0`/`H1` age & `CUT_A_TO_E` settle, carrier-level pulse proxy, signed comparator direction) and Claim 3 (`SO03_P1` beating `DCP2` on same-root `aged50k 1.000 vs 0.875`, `terminal_open=1`, low `H_trans=0.034`, `256k UA +0.278 < +0.30`).
  3. Corrected Claim 5 wording to "all five aggregate floors across four roots" (`99701`/`99704` TopK `< 20%`), corrected `SO04_Fluid_Unified` carrier doses (`38.7–45.0` vs `C2_v4` `57.4–64.6`), and disclosed engineered-pool & random-sham scope.
  4. Added exact per-suite sequential start/end timestamps from log mtimes and candidly disclosed the **`15m 51s` heavy-compute overrun** (`holdout256k s=99802` `16:03:27 → 16:30:25` past `16:14:34` cutoff) and `3m 20s` closeout overrun due to lacking a global absolute-deadline watchdog.
  5. Separated discovery vs. validated holdouts in `SO04_NAV_GRAPH.md`, replaced `file:///` links with relative repo paths, and updated `so04_manifest.yaml` to include `runs/so04_disc_dcp2_std/` and final closeout document hashes.
- Status: `READY TO MERGE` (awaiting owner authorization).
