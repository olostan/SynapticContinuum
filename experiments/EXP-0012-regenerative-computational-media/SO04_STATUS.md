# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~90 min` elapsed / `~270 min` remaining (`Epoch 2B: 65k Discovery, Plasticity-Disentanglement & Pre-Freeze Preparation`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `0` heavy jobs running (adding `SO04_DualComp_P2`), peak RSS `295 MiB`, `0` swaps.

---

## 1. Epoch 2A–2B Scientific Findings (`65k` Discovery & Mechanism Disentanglement)

1. **`disc65k` (`4001, 4002`, `runs/so04_disc/disc65k_seed4001.json`, `disc65k_seed4002.json`, `764.5s`, `295 MiB`):**
   - `SO04_F12_Quiet` (`endo=0.0052`) beat `SO04_F12_DualComp` (`endo=0.0065`) on 2/2 `65k` roots:
     - **`Aged_INTACT`:** `acc = 0.875 / 0.875` (`mean_a = +0.379`, vs `M5_REF 0.563`, `P2 0.563–0.688`, `P1 0.688–0.750`), ZERO `sens_gate` / ZERO global `x_stp`.
     - **True Endogenous Factorial G2 (ZERO artificial boost):** `ctx = 0.500 / 0.471`, `cut = 0.062 / 0.011`, `dr = 0.9980`.
     - **Track D (100% Full-Law `NONE` ITI):** Beat ALL 6 controls on 2/2 `65k` seeds (`4001`: `0.750` vs `sham 0.312`, `cut 0.250`, `pas 0.125`, `no_idle 0.625`; `4002`: `0.375` vs `sham 0.312`, `cut 0.125`, `pas 0.062`, `no_idle 0.250`).
     - **100% Full-Law G4 (`NONE` ITI):** `4001` achieved `w_xz = 0.253 >> w_xw = 0.046` (`5.45×`) and `int_ua = +0.000` vs `cut = -0.335, shuf = -0.343, no_idle = -0.511`, but `no_idle` still had ITI-leaked `w_xw = 0.113–0.142`.
2. **Mechanism Disentanglement (`screen_rinter.json` & `screen_esens2.json` — Why 100% Full-Law `NONE` ITIs Are Fundamentally Hard):**
   - Pinpointed exact biophysical cause of `no_idle w_xw`: during 550-step `NONE` ITIs, spontaneous `X` firing leaves `e_fast[X] > 0` when `cue(W)` arrives, so novelty-gated `eta_fast` directly writes `w_xw`.
   - Presynaptic sensory-tagged eligibility `e_sens` (`ESens_r08`) **completely eliminated `no_wxw` (`0.021–0.025`)** and boosted `G3 H_shuf` to `|D|=0.05, H_trans=2.71–3.01`, while showing a genuine timescale tradeoff with 105-step `cue(X)->cue(Y)` decay.
3. **Competing Heteroclinic Family (`screen_f3.json`):**
   - `F3_WLC_StrongDend` hit `Aged = 1.000/1.000` (`min = +0.013/+0.127`) and `H_trans = 1.23–1.29` (causal ablation `NoSaddleNoise` drops `H_trans` to `0.60–0.83`), confirming WLC saddle asymmetry causally drives dynamical diversity, though weaker than `F12` on `G2` and `Track D`.
4. **High-Leverage Hypothesis Being Tested Next (`SO04_DualComp_P2`):**
   - Decouple the two breakthroughs! Combine **exact `P2_no_bg_adapt` plasticity** (`use_nov_gate_fast = false`) + our **3 silence-zero SO-04 mechanisms** (`d_dend` + `v_vip` + slow `bg_b_base_rate = 0.0012`) to test whether ONE single intact medium simultaneously achieves:
     - `Aged_INTACT >= 0.875` (ZERO `sens_gate`, ZERO global `x_stp`, beating `P1`!),
     - `G4 UA >= +0.40, UB >= +0.18` (matching/beating `P2_no_bg_adapt` & `M5_REF`!),
     - True Endogenous Factorial `G2 >= 0.45` (`>= 40×` collapse, ZERO artificial boost!),
     - Non-cycling `Track D` (`intact >> sham`, `fmZ > faW`),
     - `50k` uninterrupted continuity (`0` latches) + strong `50k` mature responsiveness!

---

## 2. Candidate Portfolio (6 References + SO-04 Candidates)

| Candidate | Status | Scope / Key Discovery Evidence |
|---|---|---|
| `M5_REF`, `SO03_P1`, `SO03_P2`, `P2_no_bg_adapt`, `SO03_P3`, `SO03_C_Fluid` | Preserved References | Verified bit-exact in `so04_tests` (`9/9 PASS`) |
| **`SO04_DualComp_P2`** | Integrating now (`65k` + `50k` next) | Pure P1+P2+G2+TrackD unification (`P2` plasticity + `d_dend` + `v_vip` + slow `bg_b_base_rate=0.0012`) |
| **`SO04_F12_Quiet`** | Discovery (`65k` `4001..4002`) | Best 100% Full-Law (`NONE` ITI) specialist (`Aged=0.875`, `G2=0.47–0.50`, `65k TD` beats all 6 controls on 2/2 seeds, `5.45×` `w_xz/w_xw`) |
| **`SO04_Fluid_Unified`** | Ready for Freeze (`4/4` disc) | Passes all 7 fluid causal criteria on `4/4` seeds (`Oja=4.96×`, `latch=0`, `IntAcc=1.000`, `Pert=-34.7%`, `tf=11–295×`, `Fluid G2=0.509`, `594–2346×` collapse) |
| `SO04_F3_WLC` | Discovery comparator (`16k`) | Proves WLC saddle asymmetry causally boosts `H_trans` (`1.23–1.29` vs `0.60–0.83` ablated) |

---

## 3. Immediate Next Steps & Checkpoint

- **Immediate (`11:45–12:10`):** Run `disc65k` (`4001, 4002`, `--full_law_iti 0` and `1`) + `long50k` discovery (`4001`) on `SO04_DualComp_P2` (~8 min).
- **Next (`12:15–13:45`):** Freeze Checkpoint #1 (`SO04_SPEC.md`, fresh untouched seeds `99701..99704` at `65k`/`16k`, `99701..99702` at `50k`, `99801..99802` at `256k`, disjoint `V_M..V_P` & `SetR1..R2`) and execute sealed holdouts + ablations (~60–75 min), leaving ~2h for Epoch 4 follow-up discovery/refinement + closeout!
- **Last Safe Checkpoint:** Commit `22b928e` (pushing 1.5h snapshot now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
