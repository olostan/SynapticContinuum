# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & `SO04_SPEC.md`)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~183 min` (`3h 03m`) elapsed / `~177 min` (`2h 57m`) remaining (`Epoch 3: Checkpoint #1 Sealed Holdout Validation`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `1` active coordinated workload (`task-323`: `holdout65k` seeds `99702..99704`), peak RSS `308 MiB`, `0` swaps.

---

## 1. Completed Sealed Holdout Evidence (Freeze `7a943128`, Fresh Untouched Roots `99701..99704`)

1. **Suite B (`fluid_holdout`, `4/4` roots `99701..99704`, `27.72s`) — CLAIM 5 FULL PASS:**
   - `SO04_Fluid_Unified` cleared all 5 predeclared floors (`fin=sw=dose=1` on `4/4`): isolated Oja **`5.17×`** mean (`4.03–6.06×`), continuous no-reset **`latch=0, cutBG=0, IntAcc_arb=1.000`** (`4/4`), selective perturbation **`-21.25%` vs Sham `-4.95%`** (`16.3pp >= 15pp`), matched-dose `tf(S/F)` **`145.6×`** mean, and true endogenous Fluid G2 **`0.452`** mean (**`267×–2,375×` `CUT_BG_B` collapse**).
2. **Suite A (`long50k`, `2/2` roots `99701..99702`, `215.47s`) — CLAIM 3 (50k) PASS:**
   - `SO04_DualComp_P2`: `sw_ok=true`, `723/746` events, `0` latches, `0` unrecovered, `100% b_rec`, **`aged50k = 0.8750` (`mean_a = +0.412`)** vs `SO03_P2_BGAdapt` (`0.5313`, `+0.127`).
3. **Suite C (`ablation65k`, `4/4` roots `99701..99704`) — DOUBLE CAUSAL NECESSITY PROVEN (`4/4`):**
   - `DCP2_intact`: `Aged_INTACT` mean **`acc = 0.9375`** (`[1.000, 0.812, 0.938, 1.000]`, `2/4` roots with positive `minA +0.164/+0.185`), **`mnA = +0.441`**, `12/16` all-4 phases; endogenous G2 **`0.5095`** (`9.6×` cut collapse); `G4 UB` **`+0.196`**.
   - **`DCP2_no_dend`** collapses on `4/4`: `acc 0.9375 -> 0.5313`, `mnA +0.441 -> +0.229`, `4of4 12 -> 0`.
   - **`DCP2_no_vip`** collapses on `4/4`: `acc 0.9375 -> 0.7813`, `mnA +0.441 -> +0.287`, `minA -0.337..-0.492`.
4. **Suite D (`holdout65k`, `seed 99701` complete; `99702..99704` running now) — `SO04_DualComp_P2` DOMINATES ALL 4 BASELINES SIMULTANEOUSLY ON `99701`:**
   - **`SO04_DualComp_P2`:** `Aged = 0.938 (mnA +0.415, 3/4)` | `G2 = 0.510 (cut 0.061, tf 0.000/0.514 dr 1.0026)` | `G4 UA = +0.424` (beats `cut +0.258, pas -0.128, shf +0.159`), **`UB = +0.296`** | `TD = 0.500 vs sham 0.281 (+0.219)`!
   - *vs* `SO03_P1_ModSTP`: `Aged = 0.750`, `G2 = 0.092`, `G4 UA = -0.042, UB = -0.026`.
   - *vs* `SO03_P2_BGAdapt`: `Aged = 0.625`, `G2 = 0.096`, `G4 UA = +0.201, UB = +0.157`, `TD = 0.188 vs sham 0.375`.
   - *vs* `P2_NO_BG_ADAPT`: `Aged = 0.625`, `G2 = 0.515`, `G4 UA = +0.201, UB = -0.021`, `TD = 0.469 vs sham 0.375`.
   - *vs* `M5_REF`: `Aged = 0.562`, `G2 = 0.516`, `G4 UA = +0.496, UB = +0.055`, `TD = 0.531 < sham 0.656`.

---

## 2. Active & Remaining Schedule (`~2h 57m` remaining)

- **Running now (`task-323`, ~62 min -> ~14:20):** Suite D (`holdout65k` seeds `99702, 99703, 99704`).
- **Next (`~14:20–15:15`, ~55 min):** Suite E (`holdout65k_fulllaw`, `--full_law_iti 1`, `99701..99704`) + Suite F (`holdout256k`, `99801..99802`).
- **Final Epoch (`~15:15–16:14`, ~59 min):** Reassess full Checkpoint #1 results; run targeted follow-up probe if any high-leverage gap remains, then execute independent skeptical post-holdout audit, programmatic table/SHA256 manifest generation (`so04_analyze.py`), `SO04_REPORT.md`, `SO04_NAV_GRAPH.md`, final `SO04_LEDGER.md` & `SO04_STATUS.md`.
- **Last Safe Checkpoint:** Commit `d73707a` (pushing `ablation65k s=99704` + `holdout65k s=99701` now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
