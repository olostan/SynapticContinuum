# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~32 min` elapsed / `~328 min` remaining (`Epoch 1: Multi-Family Discovery — F12 & Fluid breakthroughs; F3 & runner finishing`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `2` active CPU jobs (`exp0012_so04_runner --mode disc16k`, `exp0012_so04_screen_f3`), `< 0.3 GiB` RSS, `0` swaps.

---

## 1. Major Epoch 1 Breakthroughs (Discovery Seeds `4001, 4002`, `N=16k`)

1. **Family F12 (`F12_slow_bga`, `runs/so04_disc/screen_f12.json`) — Breakthrough Unified Candidate (ZERO `sens_gate`, ZERO global `ek==8` STP):**
   - **`Aged_INTACT`:** **`0.812 / 1.000`** (mean **`0.906`**, **`rival = 0/0`**, `self = 3/0`, `late = 0/0`), beating `F12_no_dend` (`0.750 / 0.375`, `rival = 2/6`) — proving dendritic plateau buffer `d_i` + mismatch lateral yielding `v_vip` eliminates rival preemption completely and cuts self-refractoriness in half!
   - **True Endogenous Factorial G2 (ZERO artificial boost, `Rec_B < 0.05` settle):** **`intact_ctx = 0.477 / 0.479`** vs **`cut_bgb_ctx = 0.0071 / 0.0079`** (**`60×–67×` collapse**!), proving timescale-separated `bg_b_base_rate = 0.0012` preserves full G2 context reception while reducing Track D `faW`!
   - **100% Full-Law G4 (`NONE` ITI, ZERO `CUT_BG_TO_A`):** `use_nov_gate_fast = true` **rescued `w_xz > w_xw`** (`0.270 > 0.228` on `4001`, **`0.390 > 0.136`** on `4002`), whereas `F12_no_nov_fast` inverted (`w_xz < w_xw`). Remaining gap: `w_xw` (`0.136–0.228`) still crept up during `3500`-step silence, keeping `int_ua` near zero (`0.078 / 0.005`). **Immediate Epoch 1B target:** raise `inter_slow_th` (`0.12 -> 0.22–0.30`) + `eta_ltd_base` to keep `w_xw < 0.05` and unlock strong positive **100% full-law `U_A` AND `U_B`**, plus refine `bg_b_base_rate`/readout to push `Track D` `first_move_z > false_alarm_w`!
2. **Causal Fluid Ecology (`M_F4_ShortBurst_A` & `B`, `runs/so04_disc/fluid_epoch1.json`):**
   - Cut `max_burst_dur` nearly in half (`224–228` → **`116–137`** steps, `latch=0`, `cutBG=0/0`), preserved **`1.000 / 1.000` continuous no-reset `IntAcc`**, **`2.10×–2.54×` isolated `Pool_B` Oja gain** (over `Oja_OFF` with `Pool_A` plast ON), **`-33% to -57.5%` selective emergent-assembly perturbation** (vs Sham `-2.7% to -14.4%`), and **`78×–5332×` exact matched-dose `tf(S/F)`** (`dose_ratio = 1.000`).
   - **First-ever True Endogenous Fluid G2:** `ctxDiff = 0.00304 / 0.00207` → `cutBGB = 0.00007 / 0.00004` (**`43×–52×` collapse** under `CUT_BG_B_TO_B`). Next target: boost Fluid G2 amplitude to `>= 0.05` and `max_burst_dur < 80` steps.
3. **In Flight:** `lit-theorist` (`screen_f3`, Winnerless Competition `M_F3_WLC_Heteroclinic`) and `apparatus-builder` (`so04_runner --mode disc16k`) finishing shortly.

---

## 2. Candidate Portfolio (6 References + SO-04 Discovery)

| Candidate | Status | Scope / Key Discovery Evidence (`16k`, `4001..4002`) |
|---|---|---|
| `M5_REF`, `SO03_P1`, `SO03_P2`, `P2_no_bg_adapt`, `SO03_P3` | Immutable References | All 5 fail 100% full-law G4 (`NONE` ITI); `P1` fails self-refractoriness; `M5`/`P2_no_bg_adapt` suffer `+61°..+99°` Track D `faW` rotation |
| `SO03_C_Fluid` (`C2_v4`) | Immutable Reference | `maxDur=224–228`, `Oja=1.98×`, `tf_matched=1.29–2.14×`, `Fluid G2=0.0001` |
| **`SO04_F12_slow_bga`** | Discovery (`16k`) | `Aged=0.906` (`rival=0/0`), `G2=0.478` (`60–67×` cut collapse), `TD=0.69/1.00` vs `sham 0.62/0.50`, `w_xz>w_xw` in 100% full-law G4; needs `w_xw<0.05` for positive `U_A`/`U_B` |
| **`SO04_M_F4_ShortBurst_A/B`** | Discovery (`16k`) | `maxDur=116–137`, `IntAcc=1.000` (no reset), `Oja=2.1–2.5×`, `Pert=-33..-58%`, `tf_matched=78–5332×`, `Fluid G2=43–52×` collapse |
| `SO04_F3_WLC_*` | Running (`16k`) | Competing heteroclinic/WLC family |

---

## 3. Immediate Next Choice & Rolling Queue

- **Immediate (`10:47–11:15`):**
  - `diag-forensics` -> `F12b` surgical refinement (`inter_slow_th=0.22..0.30` + `eta_ltd_base` + dendritic `g_d` for 100% `Aged_INTACT` + positive 100% full-law G4 `U_A`/`U_B` + `fmZ > faW`).
  - `fluid-analyst` -> `M_F4_v2` (`maxDur < 80` + Fluid G2 `ctxDiff >= 0.05` with `>= 20×` `CUT_BG_B` collapse).
- **Next (`11:15–12:30`):** Synthesize `F12b` + `F3` winners into `so04_apparatus.hpp`, run `65k` discovery (`4001, 4002`) + `50k` continuity & `50k` mature responsiveness, then prepare Checkpoint Freeze #1 (`SO04_SPEC.md`, fresh untouched seeds `>= 99701`).
- **Last Safe Checkpoint:** Commit `38d9e91`.
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
