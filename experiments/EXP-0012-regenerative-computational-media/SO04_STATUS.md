# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~63 min` elapsed / `~297 min` remaining (`Epoch 2: Unified Integration, 65k Discovery & Pre-Freeze Audit`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `1` active CPU job (`exp0012_so04_screen_f3` finishing), `< 0.2 GiB` RSS, `0` swaps. Independent skeptical audit (`fluid-analyst`) = **`CLEAN GO` (0 blockers)**.

---

## 1. Landmark Epoch 1–2A Breakthroughs (Discovery Seeds `4001..4004`, `N=16k`)

1. **Unified Adaptive Medium (`SO04_F12d_s14_g62` / `g68`, `runs/so04_disc/screen_f12d.json`) — Shatters SO-03's P1 vs. P2 Tradeoff in ONE Intact Medium (ZERO `sens_gate`, ZERO global `ek==8` STP):**
   - **`Aged_INTACT`:** **`1.000`** with **positive worst-case `min_a = +0.102 / +0.155`** (`self = 0/0`, `rival = 0/0`) — solving BOTH self-refractoriness (via local dendritic plateau buffer `d_i`) and rival preemption (via mismatch-gated lateral yielding `v_vip`) without depleting silent replay!
   - **100% Full-Law G4 (`NONE` ITI, ZERO `CUT_BG_TO_A`):** `w_xz = 0.41 >> w_xw = 0.10` (`4.1×` selectivity), `za = 0.34–0.42 >> wa = 0.17`; `4002 s14_g68` achieved **`int_ua = +0.288 (dir = +0.358)` vs `cut = -0.428`** (`+0.716` contrast over CUT!). Identified high no-probe baseline `zan = 0.35` at `16k` as the sole remaining drag on `4001`; testing `65k` + `SO04_F12_QUIET` (`endo_charge_rate = 0.0052`) next.
   - **True Endogenous Factorial G2 (ZERO artificial boost, `Rec_B < 0.05` settle):** **`intact_ctx = 0.449 / 0.480`** vs **`cut_bgb_ctx = 0.0075 / 0.0078`** (**`60×` collapse**!).
   - **Non-Cycling Zero-Oracle Track D (100% Full-Law ITI!):**
     - `4001 s14_g62`: **`harv = 0.69` vs `sham = 0.12` (`+0.57`), `cut = 0.19`, `fmZ = 0.38 > faW = 0.12`**!
     - `4002 s14_g68`: **`harv = 0.75` vs `sham = 0.31` (`+0.44`), `cut = 0.12`, `fmZ = 0.50 > faW = 0.31`**!
   - **`G3 H_shuf` Dynamical Diversity:** **`|D| = 0.02–0.10`, `H_trans = 1.60–2.00`**!
2. **Causal Fluid Ecology (`SO04_Fluid_Unified`, `runs/so04_disc/fluid_unified_disc.json`, `4/4` Discovery Seeds `4001..4004`):**
   - Passes **ALL 7 causal criteria simultaneously on 4/4 seeds** (`finite_ok=1, sw_ok=1, dose_ok=1`):
     - Isolated `Pool_B` Oja gain: **`6.61×, 5.10×, 3.65×, 4.49×`** (mean **`4.96×`** over `Oja_OFF` with `Pool_A` plast ON!).
     - Continuous 2500-step no-reset lifetime: `latch = 0`, `cutBGA = 0`, `maxDur = 105–142`, **`IntAcc_arb = 1.000`** (`4/4`).
     - Selective emergent-assembly perturbation (`M=256`): **`-27.0%, -36.3%, -34.3%, -41.3%`** (mean **`-34.7%`**) vs Sham **`-3.1%`**.
     - Exact matched-dose `tf(S/F)` (`dose_ratio = 0.998–1.002`): **`11.0×, 108.3×, 295.4×, 129.6×`**.
     - True endogenous Fluid G2: **`ctxDiff = 0.329, 0.568, 0.568, 0.571`** (mean **`0.509`**) → `cutBGB = 0.00024–0.00055` (**`594×–2346×` collapse**!).
3. **Apparatus, Disjointness & Skeptical Audit:**
   - `so04_tests`: **`9/9 PASS`** (`20/20` NaN injections caught, `m5_diff=0`, `pool_diff=0`).
   - `so04_analyze.py --check-disjoint`: **`6/6 PASS`** proving fresh holdout permutations (`V_M..V_P`) & cycles (`SetR1, SetR2`) have zero overlap and zero cyclic equivalence with all SO-01/02/03 permutations/cycles.
   - Independent skeptical audit (`fluid-analyst`): **`CLEAN GO` (0 blockers)**.

---

## 2. Candidate Portfolio (6 Preserved References + SO-04 Candidates)

| Candidate | Status | Scope / Key Discovery Evidence |
|---|---|---|
| `M5_REF`, `SO03_P1`, `SO03_P2`, `P2_no_bg_adapt`, `SO03_P3` | Preserved References | Verified in `disc16k_seed4001.json`: all 5 fail 100% full-law G4 (`UA <= 0` except P3 `+0.250` with `Aged=0.500`) |
| `SO03_C_Fluid` (`C2_v4`) | Preserved Reference | `Oja=1.98×`, `tf_matched=1.29–2.14×`, `Fluid G2=0.0001` |
| **`SO04_F12_DUALCOMP`** (`F12d_s14_g68`) | Discovery (`16k` → `65k` next) | `Aged=1.000 (min +0.155)`, `G2=0.45–0.48 (60×)`, `w_xz=0.41>>0.10`, `G4_full UA=+0.288`, `TD=0.75 vs sham 0.31 (fmZ 0.50 > faW 0.31)`, `Hs |D|=0.02, Ht=2.00` |
| **`SO04_F12_QUIET`** | Integrating for `65k` | Same as `SO04_F12_DUALCOMP` with `endo_charge_rate=0.0052` to reduce no-probe `zan` |
| **`SO04_Fluid_Unified`** | Ready for Freeze (`4/4` disc) | `Oja=4.96×`, `latch=0`, `IntAcc=1.000`, `Pert=-34.7% vs -3.1%`, `tf=11–295×`, `Fluid G2=0.509 (594–2346×)` |
| `SO04_F3_WLC_*` | Finishing (`16k`) | Competing WLC heteroclinic family |

---

## 3. Immediate Choice & Rolling Next-Opportunity Queue

- **Immediate (`11:18–11:55`):**
  1. `apparatus-builder`: Integrate `SO04_F12_DUALCOMP`, `SO04_F12_QUIET`, and causal ablations (`no_dend`, `no_vip`, `no_nov_fast`, `no_bga`) natively into `so04_apparatus.hpp` & `so04_runner.cpp`; verify `so04_tests` passes `9/9` including NaN checks on `d_dend`/`v_vip`.
  2. Run `disc65k` (`seeds 4001, 4002`) + `long50k` discovery (`seed 4001`, checking BOTH 50k continuity AND 50k mature responsiveness!) on `SO04_F12_DUALCOMP` & `SO04_F12_QUIET`.
- **Next (`12:00–13:30`):** Freeze Checkpoint #1 (`SO04_SPEC.md`, fresh untouched seeds `99701..99704` at `65k`/`16k`, `99801..99802` at `256k`, `99701..99702` at `50k`), execute sealed holdouts + ablations, and reserve Epoch 4 (`13:30–15:30`) to push the strongest unresolved frontier (e.g., `50k` mature responsiveness, fluid `65k`/long-lifetime, or second unified freeze on `>= 99901`).
- **Last Safe Checkpoint:** Commit `edc2439` (pushing 1h checkpoint now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
