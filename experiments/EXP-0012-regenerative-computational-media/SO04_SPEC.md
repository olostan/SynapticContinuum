# EXP-0012 SO-04 — Predeclared Scientific Protocol & Checkpoint Freeze #1 (`Integrated Adaptive Computational Medium`)

- **Objective Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/SO-02/SO-03 sources & artifacts preserved strictly immutable, `0` bytes diff)
- **Pre-Freeze Independent Skeptical Audit (`fluid-analyst`):** `CLEAN GO` (`0` blockers across `so04_apparatus.hpp`, `so04_runner.cpp`, `so04_fluid_apparatus.hpp`, `so04_fluid_runner.cpp`; `so04_tests` `9/9 PASS`, `22/22` NaN/Inf fail-closed checks; `so04_analyze.py --check-disjoint` `6/6 PASS`)

---

## 1. Frozen SO-04 Candidate Portfolio (+ All 6 Preserved References)

All SO-04 candidates have **ZERO `sens_gate`**, **ZERO `sens_ff_inh`**, and **ZERO global `ek==8` STP** (`x_stp` / `rep_e`).

| Candidate ID | Mechanism Class | Strictly Local Additions vs Immutable `M5_REF` / `SO03_C_Fluid` | Primary Scientific Target |
|---|---|---|---|
| **`M5_REF`**, **`SO03_P1_ModSTP`**, **`SO03_P2_BGAdapt`**, **`P2_NO_BG_ADAPT`**, **`SO03_P3_TwoPoolGen`**, **`SO03_C_Fluid` (`C2_v4`)** | 6 Immutable Portfolio References | Preserved bit-exact (`0.00e+00` parity on `M5_REF`) | Direct apples-to-apples baselines |
| **`SO04_DualComp_P2`** | Dual-Compartment Dendritic Plateau (`d_dend`) + Bimodal `tau_q` + Mismatch Lateral Yielding (`v_vip`) + Timescale-Separated `BG_B` Adaptation (`bg_b_base_rate=0.0012`) + `P2` Plasticity | Solves self-refractoriness (`d_dend`, `0` in silence) and rival preemption (`v_vip`, `0` in silence) without depleting silent replay; slow `bg_b_base_rate=0.0012` preserves endogenous G2 while fixing Track D `+90°` `faW` rotation | **Unified persistence–responsiveness–consolidation–G2–TrackD–50k medium** (breaks P1 vs P2 tradeoff in one intact lifetime) |
| **`SO04_F12_Quiet`** | Same `d_dend` + `v_vip` + `bg_b_base_rate=0.0012` + Novelty-Gated 1-Hop / `inter_drive`-Gated 2-Hop Plasticity (`endo_charge_rate=0.0052`) | Suppresses spontaneous 1-hop overwriting during 550-step `NONE` ITIs (`full_law_iti=1`) | **100% Full-Law (`NONE` ITI) G4 & Track D specialist** (where all 5 SO-03 references collapse) |
| **`SO04_Fluid_Unified`** | Unpartitioned Fluid Ecology (`Pool_A` `M_F4_G2_A` + `Pool_B/BG_B` `M_F4_G2_C`, ZERO `A0..A3`/`B0..B3` IDs or `kCos4`/`b_base_ang`) | Shortened burst duration (`bg_fatigue_rate=0.10`), novelty yielding + Oja decorrelation, and strengthened endogenous `BG_B -> Pool_B` context coupling | **Causal Fluid Ecology** (isolated Oja, continuous no-reset lifetime, selective emergent-assembly perturbation, matched-dose transform, true endogenous Fluid G2) |

---

## 2. Strictly Disjoint Discovery / Sealed Holdout Split (`so04_analyze.py --check-disjoint` 6/6 PASS)

- **Discovery (exposed):** `seeds = {4001..4004}`, permutations `{V_A..V_D}`, cycles `{SetP1, SetP2}`.
- **SO-03 Historical Holdouts (immutable, NOT reused):** `seeds = {99501..99504, 99601..99602}`, permutations `{V_I..V_L}`, cycles `{SetQ1, SetQ2}`.
- **SO-04 Fresh Untouched Sealed Holdouts (ZERO prior runs before this freeze):**
  - **Fresh Graph/Init Roots:** `99701..99704` (`65k` & `16k` fluid, `n=4`), `99701..99702` (`long50k`, `n=2`), `99801..99802` (`256k`, `n=2`).
  - **Fresh Disjoint Permutations (zero exact overlap with `V_A..V_L`):** `V_M = {0,2,3,1}`, `V_N = {1,3,2,0}`, `V_O = {2,3,1,0}`, `V_P = {3,2,0,1}`.
  - **Fresh Disjoint G3 Cycles (zero exact overlap & zero cyclic equivalence with `SetA, SetP1, SetP2, SetQ1, SetQ2`):** `SetR1 = {0,2,3,1}`, `SetR2 = {1,3,2,0}`.

---

## 3. Predeclared Primary Claims, Meaningful Effect Floors, and Falsifiers (Checkpoint #1)

1. **Claim 1 — Unified Persistence–Responsiveness–Consolidation Without `sens_gate` or Global `ek==8` STP (`SO04_DualComp_P2` on `holdout65k`, `n=4` fresh roots `99701..99704`):**
   - *Phenotype:* In ONE intact medium (`SO04_DualComp_P2`, `--full_law_iti 0` apples-to-apples with SO-03):
     - (a) **Responsiveness:** `mean(Aged_acc) >= 0.85` AND `mean(Aged_mean_a) >= +0.35`, beating `M5_REF`, `SO03_P2_BGAdapt`, and matching/beating `SO03_P1_ModSTP`.
     - (b) **Consolidation:** Positive `mean(G4 U_A) >= +0.35` AND positive `mean(G4 U_B) >= +0.15`, beating `CUT`, `PASSIVE`, `SHUFFLED` (`shuf_dose_ok = true`), `NO_IDLE`, AND crushing `SO03_P1_ModSTP` (`U_A` margin `>= +0.30`).
     - (c) **Causal Necessity (`ablation65k`, `n=4`):** Ablating `d_dend` (`no_dend`) or `v_vip` (`no_vip`) degrades `Aged_INTACT` (`acc` or `mean_a`), and ablating `bg_b_base` (`no_bga`) degrades Track D `first_z - false_w` or `harvest`.
   - *Falsifier:* `SO04_DualComp_P2` fails either `Aged_acc >= 0.80` OR `G4 U_A >= +0.25` OR fails to beat `CUT`/`PASSIVE`/`SHUF`, or neither `no_dend` nor `no_vip` degrades responsiveness.
2. **Claim 2 — True Endogenous History-Conditioned Factorial G2 & Matched-Dose Temporal Transform (`holdout65k`, `n=4`):**
   - *Phenotype:* With **ZERO artificial boost to `role 12`** (`zero_artificial_boost = true`), identical per-node `E_A(t)` replay (`max_delivered_ea_diff <= 1e-5`, `rx_ea_diff <= 1e-4`), no-emission subtraction, and `CUT_BG_B_TO_REC_B` in BOTH `H0` and `H1`: `SO04_DualComp_P2` achieves `mean(intact_ctx_diff) >= 0.40` with `>= 10×` collapse under `CUT_BG_B_TO_REC_B` (`cut_bgb_ctx_diff <= 0.04`). Under matched delivered L1 pulse dose (`0.99 <= dose_ratio <= 1.01`), `|tf_fast - tf_slow| >= 0.25` (exact matched-dose nonlinear temporal-profile discrimination).
   - *Falsifier:* `intact_ctx_diff < 0.30`, collapse `< 5×`, `max_delivered_ea_diff > 1e-4`, or `dose_matched_ok == false`.
3. **Claim 3 — 50,000-Step Continuous Vitality & Mature 50k Responsiveness (`long50k`, `n=2` fresh roots `99701..99702`) + `256k` Scaling (`99801..99802`):**
   - *Phenotype:* Using single continuous `So04ContinuousDetector` (`sw_ok = true`, `0` NaNs): `SO04_DualComp_P2` achieves `0` latches, `0` unrecovered episodes, `100% b_rec`, AND `aged50k acc >= 0.75` (`mean_a >= +0.30`, beating `SO03_P1` and `SO03_P2` at `age=50,000`). At `256k` (`n=2`), `SO04_DualComp_P2` preserves `Aged_acc >= 0.85`, positive `G4 U_A >= +0.30`, and `G2 intact_ctx >= 0.40`.
   - *Falsifier:* Any latch, `sw_ok == false`, or `aged50k acc < 0.70`.
4. **Claim 4 — Zero-Oracle Track D & 100% Full-Law (`NONE` ITI) Comparison (`holdout65k` + `holdout65k_fulllaw`, `n=4`):**
   - *Phenotype:* On `holdout65k`, `SO04_DualComp_P2` beats `OPEN_LOOP`, `SHAM_ACTUATOR` (`harvest_intact - harvest_sham >= +0.15`), `CUT_A_TO_B`, `CUT_INTER_A`, `PASSIVE`, and `NO_IDLE`. On `holdout65k_fulllaw` (`--full_law_iti 1`, ZERO `CUT_BG_TO_A`), `SO04_F12_Quiet` outperforms `M5_REF` and `SO03_P2_BGAdapt` on `w_xz / w_xw` selectivity and Track D harvest (explicitly reporting bounded partial status if `U_A <= 0`).
   - *Falsifier:* `SO04_DualComp_P2` fails to beat `SHAM_ACTUATOR`, `CUT_INTER_A`, or `PASSIVE` on mean harvest.
5. **Claim 5 — Causal Fluid Ecology (`SO04_Fluid_Unified` vs `C2_v4_baseline`, `fluid_holdout`, `n=4` fresh roots `99701..99704`):**
   - *Phenotype:* With ZERO `A0..A3`/`B0..B3` IDs, ZERO `kCos4`/`b_base_ang`, ZERO `reset_c2_fast`, and `finite_ok=sw_ok=dose_ok=1` on `4/4` roots:
     - Isolated `Pool_B` Oja gain `>= 3.0×` over `Oja_OFF` (`Pool_A` plast ON);
     - Continuous 2500-step no-reset lifetime: `latch = 0`, `cutBGA = 0`, `IntAcc_arb >= 0.95`;
     - Selective emergent-assembly perturbation (`M=256`): `mean(TopK) <= -20%` and beats `Sham` by `>= 15` percentage points;
     - Matched-dose `tf(S/F) >= 5.0×` (`0.99 <= dose_ratio <= 1.01`);
     - True endogenous Fluid G2: `mean(ctxDiff) >= 0.25` with `>= 100×` collapse under `CUT_BG_B_TO_B`.
   - *Falsifier:* Any of the 5 floors fails on the 4-root mean, or any `finite_ok`/`sw_ok`/`dose_ok` fails.

---

## 4. Exact Reproduction Commands (Checkpoint #1)

```bash
cd experiments/EXP-0012-regenerative-computational-media
./build/exp0012_so04_tests --out runs/so04_holdout
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_runner","--mode","long50k","--models","SO03_P1_ModSTP,SO03_P2_BGAdapt,SO04_DualComp_P2,SO04_F12_Quiet","--out","runs/so04_holdout","--max_wall","300"],timeout=360).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_fluid_runner","--mode","holdout","--out","runs/so04_holdout"],timeout=600).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_runner","--mode","ablation65k","--models","DCP2_intact,DCP2_no_dend,DCP2_no_vip,DCP2_no_bga","--full_law_iti","0","--out","runs/so04_holdout","--max_wall","1800"],timeout=1860).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_runner","--mode","holdout65k","--models","M5_REF,SO03_P1_ModSTP,SO03_P2_BGAdapt,P2_NO_BG_ADAPT,SO04_DualComp_P2","--full_law_iti","0","--out","runs/so04_holdout","--max_wall","3600"],timeout=3660).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_runner","--mode","holdout65k","--models","M5_REF,SO03_P2_BGAdapt,SO04_F12_Quiet","--full_law_iti","1","--out","runs/so04_holdout_fulllaw","--max_wall","1800"],timeout=1860).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so04_runner","--mode","holdout256k","--models","M5_REF,SO03_P1_ModSTP,SO04_DualComp_P2","--full_law_iti","0","--out","runs/so04_holdout","--max_wall","2400"],timeout=2460).returncode)'
```
