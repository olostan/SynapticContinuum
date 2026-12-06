# EXP-0012 WP03 — Scientific Report: Autonomous Computational Medium Refinement

- **Status:** `READY TO MERGE` (Autonomous refinement + sealed validation + focused PI scientific closeout complete; all historical WP02 and WP03 artifacts preserved untouched)
- **Branch:** `experiment/exp-0012-wp03-medium-refinement` (PR #43)
- **Base Commit:** `f29ff2c39f295f12a09bca6444a708d796b7151d` (`main`, after PR #41 WP02 merge)
- **Provenance Note:** Initial WP03 code, spec, Cycles 0–6 discovery logs, and sealed validation artifacts were committed together in `e8ed14e` (executor-reported predeclaration and sealed holdout split). This focused closeout adds an independent commit on new fresh seeds (`95001, 95002, 95101`) with full auditable decoder weights (`W_agg_lin` for Baseline/H1/H2), per-branch predictions/confusion/doses, a `12,000`-step continuously stimulated stress test, probe-only causal clarification, and a `1M × 3,000`-step paired confirmation, while preserving frozen `H1`, `H2`, and all historical `runs/wp03/*` files untouched.
- **Hardware:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, macOS `27.2.1`, Apple Clang `21.0.0`)
- **Cumulative Execution Budget:** `~14.9 min` compute wall (`~740 s` main WP03 + `146.95 s` closeout; well within `45 min` nominal / `60 min` cumulative hard cap); Peak RSS `405.28 MiB` (`254.41 MiB` in closeout, `<= 40 GiB` cap); Swap delta `0.00 MiB`; `0` cooperative watchdog aborts (cooperative in-process `Watchdog` used; no external OS kill wrapper triggered).

---

## 1. Executive Summary & Core Scientific Findings

Starting from the bit-exact recovered WP02 C1 baseline (verified to `|diff| = 1.52e-9` on WP02 seed `60001`), we ran **7 autonomous refinement cycles** (Cycle 0 baseline diagnosis + Cycles 1–6 targeted ablations, reversions, and Pareto selection), **sealed validation** (`65k × 4`, `256k × 2`, `1M × 2`), and the **focused PI closeout** (`65k × 2` `12,000`-step continuously stimulated stress test, probe-only causal clarification, and `1M × 3,000`-step paired check).

### Primary Incumbent (`wp03_H1_clean_m990`, Frozen)
`wp03_H1_clean_m990` preserves **all 8 original WP02 C1 parameters untouched** and adds strictly local, decentralized homeostatic laws (no centralized occupancy controller, no cue-ID rules, using previously unused `v[i]` in `role==4` and `q[i]` in `role==1..3`):
- **Background Local Homeostasis (`role == 4`):** local neighbor amplitude inhibition (`bg_amp_inh = 0.11`), Sakaguchi-Kuramoto rotated diffusive coupling (`bg_phase_frust = 0.85 rad`), mild local activity-dependent fatigue/recovery (`bg_fatigue_rate = 0.005`, `bg_fatigue_recov = 0.005`, `bg_fatigue_gain = 0.20`), and `bg_m_decay = 0.990`.
- **Recipient Cooperative Quadratic Fatigue (`role == 1..3`):** slow local fatigue `q[i]` (`rec_fatigue_rate = 0.028`, `rec_fatigue_recov = 0.011`, `rec_fatigue_th = 0.23`) entering drive quadratically (`-3.9 * q^2`).

### What Is Demonstrated vs. Honest Limits (Scoped to Tested Finite Horizons)
1. **Autonomous Background Homeostasis (No-Cue Aging, `3,000` Steps):**
   - At `65k` (`90001..90004`, `3,000` steps), WP02 baseline occupancy rose to `0.9397–1.000` (mean `0.9847`) with `R = 0.6174`, whereas `H1` stabilized at `0.4802–0.4909` (mean `0.4834`), `R = 0.0170`, `local_corr = 0.0750`, and balanced active↔dormant turnover (`0.0068 / 0.0090` per 200-step window).
   - At **`1M` (`95101`, `3,000` steps, closeout)**: WP02 rose to `act = 0.9520`, `R = 0.3586`, `LateAcc = 2/6 (33.3%)`, whereas `H1` held **`act = 0.4828`, `R = 0.0041`, `LateAcc = 6/6 (100%)`**.
   - **Important nuance on WP02 late responsiveness:** WP02's late raw margin was still positive (`+0.1292` at `65k`, `+0.1269` at `1M`), so WP02 lost **compatibility with the early frozen readout** (`16/48` across 8 roots vs `H1`'s `48/48`), not all stimulus information.
2. **Continuously Stimulated `12,000`-Step Stress Test (Closeout — Critical Limit Characterized!):**
   - Under uninterrupted mixed external stimulation (`8` spaced/amplitude-varied/burst cues per `3,000` steps, `32` total cues across `12,000` steps / `~16.5` cycles, NO resets) on fresh `65k` roots (`95001, 95002`):
     - **WP02 Baseline collapsed completely by `age = 3000`:** `rec_r = 0.5158` (latched), `act = 1.0000`, `R → 0.838`, `mar30 = -0.0002`, `acc = 4/12` (chance).
     - **`H1` preserved recipient recovery and selectivity across all `12,000` steps:** `rec_r = 0.0000` at every age (`0, 3000, 6000, 9000, 12000`), **`mar30 = +0.1271..+0.1294`** at every age (zero selectivity collapse!).
     - **Honest H1 limit exposed:** Under repeated strong external stimulation, cumulative `rec → bg` forcing recruited dormant background oscillators (`act: 0.45 → 0.980 @ 3k → 1.000 @ 9k–12k`, `R: 0.006 → 0.588`), shifting the background state off the early `act ≈ 0.45` manifold so the **early frozen decoder** dropped to `4/12` at `age >= 3000` despite strong positive `mar30 = +0.128`. Thus, H1 solves autonomous no-cue equilibrium and recipient recovery under continuous stimulation, while **stimulus-driven `rec → bg` background recruitment** remains a clearly characterized target for future refinement.
3. **Causal Clarification of Reciprocal Modulation (`R → B → R`, Closeout):**
   - At `t_probe = 180` AND `t_probe = 320` on fresh `65k` roots (`95001, 95002`), measured pre-probe recipient activity was **`pre_r = 0.00000`** (confirming genuine post-recovery probing) with **`del_dose_diff = 0.00e+00`**.
   - **Encoding vs. Retrieval cleanly separated:** `CUT_BG_TO_REC_PROBE_ONLY` (`0.0052` at `t=180`; `0.0005` at `t=320`) matched `CUT_BG_TO_REC_THRU` (`0.0045` / `0.0005`, **27.5×–31.7× drop** vs `INTACT = 0.1428` / `0.0075`), and `CUT_REC_TO_BG_THRU` also collapsed `del_rec` to `0.0045` (`del_bg = 0.0000`). Both `R → B` encoding and `B → R` retrieval are causally necessary for the delayed downstream recipient interaction.
   - **Exact mechanism of `B → R` in H1:** Because `bg_osc_to_rec = 0` in H1, **amplitude-preserving `PHASE_ONLY_SHUFFLE`** gave `del_rec = 0.1427` (identical to `INTACT = 0.1428` — **zero direct phase-dependent signaling**). Whole **`QUADRATURE_SHUFFLE`** (swapping `(a,r)` pairs including amplitude and active/dormant placement) dropped `del_rec` by `15.1%` (`0.1213`), and **`PASSIVE_M_PROBE_ONLY`** (replacing dynamic `bg_in` amplitude readout with static tonic while retaining dynamic `bg_m`) dropped `del_rec` by `21.1%` (`0.1126`). Thus `B → R` is carried ~79% by slow `bg_m` and ~21% by dynamic background amplitude/spatial placement (not oscillator phase).
4. **Honest Partial Results:**
   - **Discovery vs. Holdout decoder excess (`65k` H1):** On `65k` discovery (`2001..2004`), `H1` achieved `reg = 91.67%` vs `aggL = 72.92%` (`+18.75pp`, partial vs `>=25pp` target); on `65k` sealed holdout (`90001..90004`), `H1` achieved `44/48 (91.7%)` vs `26/48 (54.2%)` (`+37.5pp`, pass).
   - **`C3_BRIDGE_ONLY (rho = 0.25)`:** Positive on `65k` discovery (`+0.0537`) and `256k` holdout (`2/2`, `+0.0539` vs WP02 `-0.0659`), but bimodal on `65k` holdout (`-0.0758` mean, `2/4` positive vs WP02 `-0.0451`). No claim of percolation threshold or universal bridge robustness.
   - **Coefficient-only control (`wp03_ctrl_coeff_only`):** Failed in the tested regime (`act = 0.988`, `R = 0.518`, `alt = -0.224`); we do not claim impossibility of all parameter-only regimes.

---

## 2. Regression & Parity Verification (`WP02 8/8 PASS`, `WP03 6/6 PASS`)

Verified in `runs/wp03_closeout/wp03_tests.json`:
- `WP02_C1_ExactBaselineParity`: **PASS** (`seed=60001`, `mar30 = 0.11091886`, `diff = 1.52e-9`).
- `WP03_CloneSham_DoseBal`: **PASS** (`sham = 0.0`, `max_dd = 1.33e-9`, `h_dd = 2.25e-10`).
- `WP03_Interventions_Valid`: **PASS** (`cut_r2b_bg = 0.0`, all interventions finite).
- `WP03_Homeostasis_FiniteBounded`: **PASS** (`act = 0.443`, `R = 0.065`).
- `WP03_PhaseOnlyShuffle_ExactAmp`: **PASS** (`max_amp_diff = 5.96e-8`, `mask_diff = 0`, `ph_changed = 906`).
- `WP03_Watchdog_AbortSafe`: **PASS** (`finite_ok = false`, `cps = 0`, clean abort without crash).

---

## 3. Autonomous Refinement Ledger (Cycles 0–6, Preserved Untouched)

All refinement decisions were made on discovery seeds (`16k: 2001..2002`, `65k: 2001..2004`; logs in `runs/wp03/cycle*.jsonl`):
- **Cycle 0:** Diagnosed WP02 C1 oversaturation (`0.981`), sync (`R=0.512`), recipient latching (`r(500)=0.516`), `alt=-0.133`, `burst=-0.0002`, inert `B→R`, and `br25=-0.083`.
- **Cycle 1 (`10` configs):** `bg_amp_inh=0.12` stabilized occupancy (`0.452→0.462`, `R=0.050`); `bg_phase_frust=1.0–1.45` eliminated sync (`R=0.010`) alone; mild fatigue stayed above the Hopf saddle-node.
- **Cycle 2 (`8` configs):** Strong bg fatigue (`gain=0.58–0.65`) caused **negative result: synchronized extinction** (`act→0`, reverted). `bg_amp_inh=0.14 + frust=0.85` achieved balanced turnover (`a2d=0.0046, d2a=0.0056`). Linear `rec_fatigue` fixed latching (`r(500)=0, alt=+0.080`) but reduced `mar30` (`0.105→0.082`).
- **Cycle 3 (`8` configs):** Anti-latching exposed `3.4×` `cutB2R` drop in `hist_2x2_rec`. `mod_lat` and strong `osc_kick` degraded selectivity/burst (reverted).
- **Cycle 4 (`7` configs):** Quadratic `q²` recipient fatigue restored `mar30=0.102`, `r(500)=0`, `alt=+0.098`, `burst=+0.115`. `sens_receptive_gate` regressed `br25` to `-0.297` (reverted); `bg_mod_th_shift=0.07` regressed `alt_mar30` to `-0.186` (reverted). Mild `bg_fatigue` boosted balanced turnover (`a2d=0.007, d2a=0.009`).
- **Cycle 5 (`5` configs + `65k` `2001..2004`):** `wp03_ctrl_coeff_only` failed homeostasis and recovery in tested regime. `P1`/`P4` showed `22–57×` `cutB2R` drop on delayed `t=180` history.
- **Cycle 6 (`3` hybrids, `65k` `2001..2004`):** Selected **`wp03_H1_clean_m990`** as primary winner (`mar30=0.1115`, `mar60=0.1152`, `btw240=0.0583`, `alt=0.107`, `burst=0.131`, `br25=+0.054`, `reg/aggL=91.7%/72.9%` = `+18.75pp`); archived **`wp03_H2_balanced`** on Pareto frontier; rejected `H3` (`alt=-0.003`).

---

## 4. Preserved Sealed Validation Summary (`runs/wp03/wp03_final_validation_trace.jsonl`)

| Scale & Arm (Fresh Roots) | Valid | `mar30` | `mar60` | `btw240` | `EarlyVarAcc` (`reg/aggC/aggL`) | `LateAcc` (`reg`) | `bg_act` (`end`) | `R` (`end`) | `max_r(500)` | `alt_mar30` | `burst_mar30` | `C3 br10 / br25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `65k` WP02 (`90001..90004`, `3k`) | 4/4 | +0.1098 | +0.1036 | 0.0439 | 44/34/31 of 48 | 8/24 (33.3%) | 0.9847 | 0.6174 | 0.5156 | -0.2050 | -0.0002 | +.1829 / -.0451 |
| **`65k` WP03 H1** (`90001..90004`, `3k`) | 4/4 | **+0.1110** | **+0.1146** | **0.0583** | **44/28/26 of 48** | **24/24 (100%)** | **0.4834** | **0.0170** | **0.0000** | **+0.1065** | **+0.1310** | **+.2207** / -.0758 |
| `65k` WP03 H2 (`90001..90004`, `3k`) | 4/4 | +0.1231 | +0.1297 | 0.0623 | 44/30/26 of 48 | 24/24 (100%) | 0.4834 | 0.0170 | 0.0000 | +0.1140 | +0.1576 | +.1791 / -.1267 |
| `256k` WP02 (`90101..90102`, `2k`) | 2/2 | +0.1099 | +0.1037 | 0.0441 | 22/17/15 of 24 | 4/12 (33.3%) | 0.8477 | 0.2596 | 0.5156 | -0.2132 | -0.0002 | +.2290 / -.0659 |
| **`256k` WP03 H1** (`90101..90102`, `2k`) | 2/2 | **+0.1110** | **+0.1147** | **0.0583** | **22/18/17 of 24** | **12/12 (100%)** | **0.4793** | **0.0042** | **0.0000** | **+0.1067** | **+0.1311** | +.2153 / **+.0539** |
| `1M` WP02 (`90201..90202`, `1k`) | 2/2 | +0.1098 | +0.1036 | 0.0437 | 22/18/16 of 24 | 4/12 (33.3%) | 0.6709 | 0.0216 | 0.5156 | -0.1767 | -0.0002 | — |
| **`1M` WP03 H1** (`90201..90202`, `1k`) | 2/2 | **+0.1111** | **+0.1146** | **0.0582** | **22/20/19 of 24** | **12/12 (100%)** | **0.4755** | **0.0054** | **0.0000** | **+0.1066** | **+0.1314** | — |

*Exact individual trajectory on seed `90001` (`runs/wp03/wp03_holdout_traj_90001.json`, corrected from pooled means):* WP02 `bg_act: 0.44919 → 0.99893`, `H1 bg_act: 0.44879 → 0.48016` over `3,000` steps.

---

## 5. Focused PI Closeout (`runs/wp03_closeout/*`, Fresh Seeds `95001, 95002, 95101`)

Full auditable decoders (including `W_agg_lin` for Baseline, H1, and H2) are in `runs/wp03_closeout/wp03_closeout_decoders.json`. All per-branch predictions, confusion matrices, matched vs. amplitude-variant delivered doses, fatigue, and clipping metrics are in `runs/wp03_closeout/wp03_closeout_stress_12k.jsonl`.

### 5.1 Continuously Stimulated `12,000`-Step Stress Test (`65k`, `95001..95002`, Mean of 2 Roots, No Resets)

| Arm | Age (`t`) | Cycles | `mar30` | Early Decoder `reg` | `bg_act` | `Kuramoto R` | `rec_max_r` | `corr / shuf_corr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WP02_BASELINE` | `0` | 0.00 | +0.1107 | 22/24 (91.7%) | 0.4498 | 0.0063 | 0.0000 | 0.0105 / 0.0006 |
| `WP02_BASELINE` | `3000` | 5.58 | **-0.0002** | 8/24 (33.3%) | 1.0000 | 0.3012 | **0.5158** | 0.2311 / -0.0015 |
| `WP02_BASELINE` | `6000` | 11.84 | **-0.0002** | 8/24 (33.3%) | 1.0000 | 0.4957 | **0.5158** | 0.3926 / +0.0010 |
| `WP02_BASELINE` | `9000` | 18.09 | **-0.0002** | 8/24 (33.3%) | 1.0000 | 0.5924 | **0.5158** | 0.6675 / -0.0042 |
| `WP02_BASELINE` | `12000` | 24.34 | **-0.0002** | 8/24 (33.3%) | 1.0000 | 0.8379 | **0.5158** | 0.7334 / +0.0030 |
| **`WP03_WINNER_H1`** | `0` | 0.00 | +0.1119 | 22/24 (91.7%) | 0.4491 | 0.0064 | 0.0000 | 0.0053 / 0.0004 |
| **`WP03_WINNER_H1`** | `3000` | 3.37 | **+0.1282** | 8/24 *(manifold drift)* | 0.9798 | 0.0895 | **0.0000** | 0.0680 / -0.0009 |
| **`WP03_WINNER_H1`** | `6000` | 7.41 | **+0.1283** | 8/24 *(manifold drift)* | 0.9994 | 0.4097 | **0.0000** | 0.2190 / +0.0009 |
| **`WP03_WINNER_H1`** | `9000` | 11.93 | **+0.1283** | 8/24 *(manifold drift)* | 1.0000 | 0.5774 | **0.0000** | 0.3589 / -0.0042 |
| **`WP03_WINNER_H1`** | `12000` | 16.56 | **+0.1283** | 8/24 *(manifold drift)* | 1.0000 | 0.5878 | **0.0000** | 0.3706 / +0.0030 |

### 5.2 Probe-Only vs. Throughout-History Causal Clarification on Frozen `H1` (`65k`, `95001..95002`)

Full per-root data with delivered doses and signed terms in `runs/wp03_closeout/wp03_closeout_causal.jsonl` (`del_dose_diff = 0.00e+00`, `pre_max_r = 0.00000` across all arms):

| Intervention | `t_probe = 180`: `del_rec` / `del_bg` | `t_probe = 320`: `del_rec` / `del_bg` | Mechanistic Interpretation |
| :--- | :---: | :---: | :--- |
| `INTACT` | **0.1428** / 0.4121 | **0.0075** / 0.1591 | Baseline delayed post-recovery interaction |
| `CUT_BG_TO_REC_THRU` | 0.0045 / 0.2831 | 0.0005 / 0.1495 | 31.7× / 15× drop (encoding + retrieval) |
| **`CUT_BG_TO_REC_PROBE_ONLY`** | **0.0052** / 0.2869 | **0.0005** / 0.1540 | **27.5× / 15× drop at retrieval alone** |
| `CUT_REC_TO_BG_THRU` | 0.0045 / 0.0000 | 0.0005 / 0.0000 | `R → B` encoding strictly necessary |
| `CUT_BOTH_THRU` | 0.0045 / 0.0000 | 0.0005 / 0.0000 | Matches single-direction cuts |
| `STATIC_BG_PROBE_ONLY` | 0.0045 / 0.2871 | 0.0005 / 0.1541 | Static tonic cannot substitute for dynamic bg |
| `PASSIVE_M_PROBE_ONLY` | 0.1126 / 0.4078 | 0.0050 / 0.1565 | -21% / -33%: dynamic `bg_in` amp adds over `bg_m` |
| **`PHASE_ONLY_SHUFFLE`** | **0.1427** / 0.4024 | **0.0075** / 0.1479 | **Zero phase-only effect** (`bg_osc_to_rec = 0`) |
| `QUADRATURE_SHUFFLE` | 0.1213 / 0.3903 | 0.0053 / 0.1325 | -15% / -29%: spatial amp/active placement effect |

### 5.3 Matched `1M × 3,000`-Step Paired Confirmation (`seed = 95101`, `runs/wp03_closeout/wp03_closeout_1m_3k.json`)

| Arm (`N = 1,048,576`, `3,000` steps) | Valid | `mar30` | `late_mar30` | `LateAcc` | `bg_act (0 → 3000)` | `Kuramoto R (3000)` | Cycles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WP02_BASELINE_1M_3K` | YES | +0.1099 | +0.1269 | 2/6 (33.3%) | 0.4498 → 0.9520 | 0.3586 | 4.39 |
| **`WP03_WINNER_H1_1M_3K`** | YES | **+0.1112** | +0.1127 | **6/6 (100%)** | **0.4490 → 0.4828** | **0.0041** | 3.75 |

---

## 6. Criterion-by-Criterion Scorecard (Exact Finite Exposure)

| Predeclared Criterion (`WP03_SPEC.md`) | Status | Finite Exposure & Evidence |
| :--- | :---: | :--- |
| 1. Hard validity gates (finite, dose `<=5%`, `sham==0`, no central controller) | **PASS** | `100%` valid across all discovery, sealed holdout (`65k/256k/1M`), and closeout runs (`WP02 8/8`, `WP03 6/6`). |
| 2a. Autonomous no-cue homeostasis (`3,000` steps: `0.15<=act<=0.85`, `R<0.25`, balanced turnover, `LateAcc>=90%`) | **PASS** | `65k` (`4` roots, `3k` st): `act=0.483, R=0.017, a2d/d2a=.0068/.0090, LateAcc=24/24`. `1M` (`95101`, `3k` st): `act=0.483, R=0.004, LateAcc=6/6`. |
| 2b. Continuously stimulated `12,000`-step stability (`65k`, `2` roots, `32` cues) | **PARTIAL** | **PASS** on recipient recovery (`rec_r=0.0000`) & selectivity (`mar30=+0.1283` at `t=12k`); **FAIL/LIMIT** on background recruitment (`act→1.000`, `R→0.588`, early decoder `4/12`) under repeated `rec→bg` forcing. |
| 3. Recovery without reset (`max_r(500)<0.15`), alternating (`>=0.08`), burst (`>=0.08`) | **PASS** | `max_r(500)=0.0000`, `alt_mar30=+0.1065..+0.1067`, `burst_mar30=+0.1310..+0.1314` across `65k/256k/1M`. |
| 4. Selectivity (`mar30>=.10`, `mar60>=.09`, `btw240>=.025`) & variant accuracy (`>=90%`, `>=25pp` excess) | **PARTIAL (disc) / PASS (holdout)** | Margins pass everywhere (`mar30=.1110, mar60=.1146, btw240=.0583`). `EarlyVarAcc=91.7%` everywhere; `65k` excess over `aggL` is `+18.75pp` on discovery (partial) and `+37.5pp` on sealed holdout (pass). |
| 5. Reciprocal modulation (`R→B` & `B→R` causal necessity + controls) | **PASS** | `CUT_REC_TO_BG` & `CUT_BG_TO_REC_PROBE_ONLY` both collapse post-recovery `Del(180/320)` `15–32×`; `PHASE_ONLY_SHUFFLE` confirms zero direct phase signaling; `PASSIVE_M` & `QUADRATURE_SHUFFLE` quantify `bg_m` (~79%) vs dynamic amplitude/placement (~21%). |
| 6. Structural relaxation (`C3_COEFF 0.50`, `C3_ROLE 0.25`, `C3_BRIDGE 0.10/0.25`) | **PARTIAL** | **PASS** on `coeff50` (`+.1099`), `role25` (`+.0989`), `br10` (`+.2207`), `256k br25` (`+.0539`); **PARTIAL** on `65k br25` (`-.0758`, `2/4` positive). |
| 7. Scale confirmation (`65k`, `256k`, `1M`) | **PASS** | Matched `65k` (`3k`), `256k` (`2k`), `1M` (`1k` × 2 + `3k` × 1) all replicate cleanly. |

**Completion Status:** `READY TO MERGE`
