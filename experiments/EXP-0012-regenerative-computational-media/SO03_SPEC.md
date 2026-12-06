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

---

## 5. PI Scientific Review Addendum (`2026-12-06`, Focused Closeout Reconciliation)

*Predeclared protocol above (§1–§4, frozen SHA `1b0f718c`) is preserved strictly unchanged. This addendum reconciles predeclared claim mappings, protocol limitations, and artifact provenance following the PI review (`PR #49#issuecomment-7461583546`) without rerunning any experimental battery.*

1. **Claim 1 (`SO03_P1_ModSTP`) — STRONG PARTIAL (Fails Predeclared Boredom-Ablation Necessity):**
   - `65k` (`n=4`): mean `acc = 0.78125` vs `M5_REF 0.5625`, mean `mnA = +0.34308` vs `+0.10177` (all `4/4` roots improve over `M5_REF`), **but** worst-case `min_a` is negative on `3/4` roots (`-0.2605, +0.5111, -0.2697, -0.2506`). At `256k` (`n=2`), `acc = 0.875` vs `0.625`, per-root `min_a = [-0.2538, +0.2552]` (mean `+0.0007`, **not** minimum!).
   - `ablation65k`: `P1_no_stp` reduces mean responsiveness (`mnA: +0.3154 -> +0.1819, acc: 0.750 -> 0.578`), `P1_no_nov` is mixed across roots (`+0.5139` on `99501`, `-0.0416` on `99502`, `+0.0864` on `99503`, `+0.4900` on `99504`), and **`P1_no_bore` fails predeclared necessity** (`mnA = +0.3340, acc = 0.7656` vs `P1_intact +0.3154, 0.7500`).
2. **Claim 2 (`SO03_P2_BGAdapt`) — PARTIAL (Mechanism Superiority & `bg_b_base` Necessity FALSIFIED):**
   - Narrower Org A/Org B utility is supported at `65k` (`UA=+0.4244`, `UB=+0.1735` vs `CUT=-0.0918`, `SHUF=+0.0400`), **but**: `UB` margin over `PASSIVE (+0.0928)` is `+0.0807 < +0.10`; root `99503` has `P2 UB (+0.0126) < CUT (+0.0472)`; extending the Org B probe window (`t=60..220`) also reveals `M5_REF UB = +0.1567` (`65k`) and `+0.1746 > P2 +0.1600` (`256k`); and `P2_no_bg_adapt` (`+0.1871`) matches/exceeds `P2_intact` (`+0.1833`). Thus Claim 2 attribution to `BG_B` adaptation is falsified.
   - **Protocol disclosures:** G4 runner `550`-step training ITIs still use `CUT_BG_TO_A` (not 100% full-law training), no rescue arm, fixed `(Z+3)%4` Org B mapping, and aggregate JSONs omit per-variant rows (unavailable on disk; `16` pairs are `4` roots × `4` permutations, not `16` independent roots).
   - **Permutation & cycle provenance:** `V_K = {2,0,3,1}` exactly matches exposed SO-02 Phase 2 `V_G = {2,0,3,1}` (and `V_I = {0,3,2,1}` is the reverse of `V_A`); `SetQ2_1032` is cyclically equivalent to `SetA_0123`'s reverse. Properly characterized as **fresh graph roots with partially novel permutations/cycles**, not wholly untouched variants.
3. **Claim 3 (`Track D` Closed-Loop Foraging) — FALSIFIED ON `P2_BG_ADAPT`:**
   - `P2_BG_ADAPT` (`0.3906`) loses to `M5_REF` (`0.6875` at `65k`, `0.8125` at `256k`), `cut_inter` (`0.4375`), and `no_idle` (`0.4453`), and exhibits `false_w (0.2109) > first_z (0.0938)`.
   - `P2_no_bg_adapt` (`ablation65k`, `V_I, V_J`) reaches `0.65625` vs `sham = 0.53125` (`+0.125 < +0.15` predeclared floor; ties `cut_inter` on `99503`, loses to `sham` on `99502`; `first_z = 0.2344 < false_w = 0.5312`) — valuable Pareto lead, **not** validated predictive foraging. Motor port is a fixed engineered mapping and forked trials discard online experience.
4. **Claim 4 (`50k` Continuity, `256k` Scaling, & `G2`) — PARTIAL OVERALL (G2 Replay/Pulse Subclaim Blocked; `50k` Scoped Continuity Positive):**
   - **G2 Audit Blocker:** `run_g2` records one cue, injects identical carrier + artificial `+0.35` boost to `role 12` `m`, compares LIVE vs replay B output (`rx_diff`) rather than delivered signal, and `CUT_BG_B` runs without boost (exporting peak `~0.51635`). Pulse test overwrites carrier with unequal doses (`34×0.50` vs `3×0.95`). Valid ONLY as an **artificial-context sensitivity positive control and unequal-dose waveform discrimination** — NOT history-conditioned context reception or matched-dose temporal transformation.
   - **`50k`/`256k` Scope:** `long50k` confirms bounded persistent activity (`0` latched, `sw_ok=true`), using separate 10k-window detectors (can truncate boundary-spanning episodes). `65k` `G1 CUT_A_TO_B` shows residual `max B = 0.314–0.396` from seeded checkpoint transient. At `256k` and `ablation65k`, `full_g1_12k = false` **skips `cut_bg` and `rescue_bg`** (JSON default `0` / `true` values are **NOT EXECUTED**, not evidence of cut/rescue success). Cross-Regime loop does not explicitly audit `sw`/`cw` counters.
5. **Claim 5 (`SO03_C_Fluid`) — PARTIAL EXPLORATORY RESULT (Not Full Emergent Claim 5):**
   - `C2_v4` eliminates fixed 4-assembly IDs within engineered `S_A/A/B/BG/carrier` pools, **but** uses preassigned `S_A` cue masks, `NoPlast` disables both `A` plasticity and `B` Oja (not isolated Oja effect), `IntAcc` is examiner-triggered conditioned interruption with `reset_c2_fast` resets, `S/F` compares `100` vs `140` steps without delivered-dose audit, and aggregate JSON lacks per-seed fields (4 per-seed stdout lines recovered in `runs/so03_holdout/logs/suite_b_fluid.log`).
6. **Audited vs. Unmeasured Runtime Invariants:**
   - `step_so03` checks `isfinite` on `a/r/m/q/v` only (not `e_fast/e_slow/r_exc/h_bore/nu_nov/bg_b_base/w_e/x_stp/rep_e`); `run_track_d_pair` bypasses `Watchdog` and `sw`/`cw` counters inside arms; fluid `step()` is `void` without per-step finite checks. Prospective apparatus hardening is required for successor campaigns.
