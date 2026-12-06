# EXP-0012 SO-03 — Predeclared Scientific Protocol & Candidate Freeze (`Adaptive Computational Ecology`)

- **Objective Issue:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Research Branch / PR:** `experiment/exp-0012-so03-adaptive-computational-ecology` / `olostan/SynapticContinuum#49`
- **Accepted Base Main SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca` (merged PR #47 / SO-02 Phase 1 & Phase 2; all SO-01/SO-02 sources & artifacts preserved strictly immutable)
- **Pre-Freeze Independent Audit:** `GO` (`diag-auditor`, all 5 blockers & 3 warnings resolved and verified; `so03_tests` `8/8 PASS` with `-Wall -Wextra -Werror`)

---

## 1. Frozen Pareto Candidate Portfolio (Zero `sens_gate` / Zero `sens_ff_inh` on All SO-03 Candidates)

| Candidate ID | Mechanism Class | Strictly Local Additions vs Immutable `M5_REF` (`1ceda428`) | Primary Target Phenotype |
|---|---|---|---|
| **`M5_REF`** | Immutable Incumbent | Exact wrapper of `step_so02_p2` (`so02_m5_default()`; `0.00e+00` parity) | Reference baseline |
| **`SO03_P1_ModSTP`** | Local `e_slow`-Gated STP + 3D Modulation | Removes `sens_gate`/`sens_ff_inh`; adds `e_slow`-gated `x_stp[e]`, 3D local modulation `(nu_nov, h_bore, nu_nbr)`, novelty-gated LTD, and adaptive `BG_B` baseline | Arbitrary-phase `Aged_INTACT` responsiveness & G3 non-collapse specificity |
| **`SO03_P2_BGAdapt`** | Local Slow Habituation + Adaptive `BG_B` + 3D Modulation | Removes `sens_gate`/`sens_ff_inh`; adds thresholded slow `rep_e[e]` (`th=0.28`), 3D modulation `(nu_nov, h_bore, nu_nbr)`, `w_drive_gain=0.58`, and adaptive `BG_B` baseline (`bg_b_base_rate=0.005`) | Downstream Org B offline utility (`U_B_sub`), Org A `U_A_sub`, and **Track D** zero-oracle closed-loop foraging |
| **`SO03_P3_TwoPoolGen`** | Two-Pool STP (`rep_e -> x_stp`) + 3D Modulation | Removes `sens_gate`/`sens_ff_inh`; reserve-pool `rep_e[e]` gates fast RRP `x_stp[e]` (`th=0.18, U=0.65`) + 3D modulation + adaptive `BG_B` baseline | Unified generalist bridging responsiveness, G3 specificity, and G4 |
| **`SO03_C_Fluid`** | Unpartitioned Fluid Ecology (`C2_v4_bore_inh` + `TrackC_Hybrid` Oja `Pool_B`) | Zero pre-assigned `A0..A3`/`B0..B3` roles, zero `kCos4`/`b_base_ang`, zero `sens_gate`; overlapping assemblies + local Oja `r_i in R^4` receptive plasticity | Non-hardwired fluid self-organization, Oja `Pool_B` amplification, non-relay `tf(S/F)`, arbitrary-phase interruption |

---

## 2. Discovery / Sealed Holdout Split (Strictly Disjoint)

- **Discovery (already exposed):** `seeds = {4001..4004}`, G3 cycles `{SetP1_0213, SetP2_2031}`, G4/Track D permutations `{V_A..V_D}`.
- **Fresh Untouched Sealed Holdouts (ZERO prior runs before this frozen commit):**
  - `holdout65k` (`N=65,536`): `4` fresh roots `99501..99504`, fresh G3 cycles `SetQ1_0312 = {0,3,1,2}` & `SetQ2_1032 = {1,0,3,2}`, fresh G4/Track D permutations `V_I = {0,3,2,1}`, `V_J = {1,2,0,3}`, `V_K = {2,0,3,1}`, `V_L = {3,1,0,2}` (`16` root×variant pairs; `128` Track D closed-loop trials/arm).
  - `holdout256k` (`N=262,144`, `4` coupled groups): `2` fresh roots `99601..99602`, permutations `V_I, V_J`.
  - `long50k` (`N=65,536`, **`50,000` uninterrupted silent steps**): `2` fresh roots `99501..99502`, `P1_MOD_STP` & `P2_BG_ADAPT`, plus intact 4-phase sensory probe at `age = 50,000`.
  - `ablation65k` (`N=65,536`): `4` fresh roots `99501..99504`, proving causal necessity of `x_stp`, `h_bore`, `nu_nov` on `P1_MOD_STP` (`Aged_INTACT`) and `BG_B` baseline adaptation (`no_bg_adapt`) on `P2_BG_ADAPT` (`G4 U_B_sub` & `Track D`).
  - `fluid_holdout` (`N=16,384`): `4` fresh roots `99501..99504`, permutations `V_I, V_J`.

---

## 3. Predeclared Primary Claims, Meaningful Effect Floors, and Falsifiers

1. **Claim 1 — Arbitrary-Phase Aged Intact Responsiveness Without `sens_gate` (`SO03_P1_ModSTP` vs `M5_REF` & Ablations):**
   - *Phenotype:* After uninterrupted learned-cycle silence, 4-phase intact (`100% NONE`) sensory probes (`t_wait = {0, 15, 35, 60}`) achieve `mean(T1_acc) >= 0.75` and `mean(T1_mnA) >= +0.30` (beating `M5_REF` by `>= +0.20` on `T1_mnA`), and ablating `x_stp` (`no_stp`) or `h_bore` (`no_bore`) degrades `T1_mnA` / `T1_acc`.
   - *Falsifier:* `P1_MOD_STP` fails to beat `M5_REF` on `T1_mnA` or `T1_acc`, or `no_stp`/`no_bore` does not degrade performance.
2. **Claim 2 — Downstream Org B Offline Transitive Utility (`SO03_P2_BGAdapt` vs `M5_REF` & Controls):**
   - *Phenotype:* On `16` fresh `65k` pairs (`99501..99504 × V_I..V_L`), `P2_BG_ADAPT INTACT_SILENCE` achieves positive `U_A_sub >= +0.25` AND positive downstream `U_B_sub >= +0.15`, beating `CUT_SILENCE`, `PASSIVE_ELAPSED`, dose-matched `SHUFFLED` (`<= 5%` error), `M5_REF`, AND `P2_no_bg_adapt` ablation (`>= +0.15` on `U_B_sub`).
   - *Falsifier:* `U_B_sub` fails to beat `CUT`, `PASSIVE`, `SHUFFLED`, `M5_REF`, or `no_bg_adapt` by `>= +0.10`, or `shuf_dose_ok == false`.
3. **Claim 3 — Zero-Oracle Closed-Loop Active Predictive Foraging (`Track D`, `SO03_P2_BGAdapt` vs 6 Matched Controls & `M5_REF`):**
   - *Phenotype:* Across `128` fresh `65k` closed-loop trials/arm (zero reward oracle, constant `(k*+1)%4` body geometry), `P2_BG_ADAPT INTACT_SILENCE` beats `OPEN_LOOP`, `SHAM_ACTUATOR` (exact `Z <-> W` yoked), `CUT_A_TO_B`, `PASSIVE_ELAPSED`, `CUT_INTER_A`, `NO_IDLE`, and `M5_REF` (`harvest_rate_INTACT - harvest_rate_SHAM >= +0.15`, `harvest_rate_INTACT > M5_REF`).
   - *Falsifier:* `INTACT_SILENCE` fails to beat `SHAM_ACTUATOR`, `CUT_A_TO_B`, `PASSIVE_ELAPSED`, or `M5_REF`, or succeeds via indiscriminate cycling (`false_alarm_W >= first_move_Z`).
4. **Claim 4 — Ultra-Long `50,000`-Step Vitality, `256k` Scale Generalization, & G2 Replay Fix:**
   - *Phenotype:* `sw_ok == true`, `0` NaNs, `0` latching across `50,000` uninterrupted silent steps (`W0..W4` all active), `G2 t=0 replay interact >= 0.40` (`rx_diff <= 1e-4`), and positive `256k` (`4` coupled groups) G1/G2/G4 generalization.
5. **Claim 5 — Non-Hardwired Fluid Ecology (`SO03_C_Fluid`, Zero `A0..A3`/`B0..B3` IDs or `kCos4`/`b_base_ang`):**
   - *Phenotype:* Across `4` fresh roots `99501..99504`, `C2_v4_bore_inh` maintains overlapping assemblies (`Jaccard >= 0.20`), `Oja_mB >= 3x NoPlast`, `tf(S/F) >= 3x`, `IntAcc >= 0.90`, `CUT_BG_A = 0`; `TrackC_Hybrid` achieves `AccB >= 0.95`, `Oja_mB >= 2x NoPlast`, `tf(S/F) >= 100x`.

---

## 4. Exact Reproduction Commands

```bash
cd experiments/EXP-0012-regenerative-computational-media
make build/exp0012_so03_tests build/exp0012_so03_runner build/exp0012_so03_fluid_runner build/exp0012_so03_metal_verify
./build/exp0012_so03_tests --out runs/so03_disc
./build/exp0012_so03_metal_verify
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so03_runner","--mode","long50k","--out","runs/so03_holdout","--max_wall","300"],timeout=360).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so03_fluid_runner","--mode","holdout","--out","runs/so03_holdout"],timeout=420).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so03_runner","--mode","ablation65k","--out","runs/so03_holdout","--max_wall","1800"],timeout=1860).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so03_runner","--mode","holdout65k","--out","runs/so03_holdout","--max_wall","3600"],timeout=3660).returncode)'
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so03_runner","--mode","holdout256k","--out","runs/so03_holdout","--max_wall","2400"],timeout=2460).returncode)'
```
