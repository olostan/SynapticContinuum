# EXP-0012 WP03 — Scientific Report: Autonomous Computational Medium Refinement

- **Status:** `READY FOR MEDIUM REFINEMENT SCIENTIFIC REVIEW` (Do NOT merge or proceed to next milestone without PI review)
- **Branch:** `experiment/exp-0012-wp03-medium-refinement`
- **Base Commit:** `f29ff2c39f295f12a09bca6444a708d796b7151d` (`main`, after PR #41 WP02 merge)
- **Hardware:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, macOS `27.2.1`, Apple Clang `21.0.0`)
- **Cumulative Execution Budget:** `~12.5 min` compute wall (`~25 min` total session wall, well within `45 min` nominal / `60 min` absolute hard cap); Peak RSS `405.28 MiB` (`0.40 GiB` / `40 GiB` cap); Swap delta `0.00 MiB`; `0` watchdog aborts.
- **Preserved Artifacts:** All WP02 files (`src/wp02_*`, `runs/wp02_*`, `WP02_REPORT.md`) remain completely untouched.

---

## 1. Executive Summary & Core Scientific Findings

Starting from the bit-exact recovered WP02 C1 baseline (verified to `|diff| = 1.52e-9` on WP02 seed `60001`), we conducted **7 autonomous scientist-in-the-loop refinement cycles** (Cycle 0 baseline diagnosis + Cycles 1–6 targeted mechanism ablations, reversions, and Pareto selection) followed by **sealed independent final validation** across `65k` (`4` fresh roots), `256k` (`2` fresh roots), and `1M` (`2` fresh roots).

### Primary Discovery: Why WP02 C1 Lost Long-Term Computational Capacity

Cycle 0 longitudinal diagnosis (`3,000` steps) revealed **four specific physical failure modes** in WP02 C1:
1. **Background Oversaturation & Runaway Kuramoto Phase-Locking:** Without local homeostatic inhibition or phase frustration, diffusive coupling (`bg_diff = +0.05`) exceeded the Kuramoto synchronization threshold and ratcheted dormant oscillators irreversibly past the shallow Hopf barrier (`r_u ≈ 0.18`). Over `3,000` steps at `65k`, `bg_act` climbed `0.451 → 0.985`, amplitude heterogeneity collapsed (`std: 0.42 → 0.088`), and Kuramoto order parameter `R` surged `0.006 → 0.617`. **Crucially, this drift destroyed late-stage manifold compatibility:** a frozen discovery-only decoder trained on early responses collapsed to **`33.3%` (pure chance: `8/24` at `65k`, `4/12` at `256k`, `4/12` at `1M`)** on late-stage matched-dose stimuli!
2. **Permanent Recipient Latching & Post-Stimulus Capacity Collapse:** Recipient modules `R1` and `R2` latched permanently at `u = 0.5156` (`r(500) = [0.0000, 0.5156, 0.5156]`) with zero recovery without external reset. Consequently, alternating-stimulus selectivity collapsed (`alt_mar30 = -0.2050` at `65k`, `-0.2132` at `256k`, `-0.1767` at `1M`) and post-burst recovery collapsed (`burst_mar30 = -0.0002` across all scales).
3. **Inert `B → R` in History Interaction:** Because `R1/R2` remained permanently latched, `CUT_BG_TO_REC` and `STATIC_BG_GAIN` had virtually zero effect on downstream recipient history interaction (`Del(180)`: intact `0.985`, `static 0.990`, `passM 0.986`).
4. **Bridge Rewiring Fragility:** `C3_BRIDGE_ONLY (rho=0.25)` was negative on average (`-0.0451` at `65k`, `-0.0659` at `256k`).

### Primary Incumbent (`wp03_H1_clean_m990`): Purely Local Homeostasis Laws

`wp03_H1_clean_m990` preserves **all 8 original WP02 C1 parameters untouched** and adds strictly local, decentralized homeostatic laws (no centralized occupancy controller, no cue-ID logic, no extra state arrays beyond unused `v[i]` in `role==4` and `q[i]` in `role==1..3`):
- **Background Local Homeostasis (`role == 4`):**
  - Local neighbor amplitude inhibition: `-bg_amp_inh * nbr_amp` (`bg_amp_inh = 0.11`) on radial excitability `rad`.
  - Sakaguchi-Kuramoto phase frustration: `bg_phase_frust = 0.85 rad` on local diffusive coupling `(sx, sy)`.
  - Mild local activity-dependent fatigue/recovery (`v[i]`): `bg_fatigue_rate = 0.005`, `bg_fatigue_recov = 0.005`, `bg_fatigue_gain = 0.20` — creating asynchronous local active↔dormant cycling.
  - Slightly longer local background modulatory trace: `bg_m_decay = 0.990` (vs `0.985`).
- **Recipient Cooperative Quadratic Fatigue (`role == 1..3`):**
  - Slow local exhaustion `q[i]` (`rec_fatigue_rate = 0.028`, `rec_fatigue_recov = 0.011`, `rec_fatigue_th = 0.23`) entering drive quadratically as `-rec_fatigue_gain * q^2` (`rec_fatigue_gain = 3.9`). Because `q^2` is negligible during the early `+30/+60` selectivity window and decisive after sustained firing (`>120` steps), it preserves/improves early selectivity while terminating permanent latching and restoring full receptivity without external resets.

**Key Sealed Holdout Results (`wp03_H1_clean_m990` vs `WP02_BASELINE` across `65k`, `256k`, `1M`):**
- **Late-Stage Computational Capacity (`LateAcc` with frozen discovery-only decoder):** **`100.0%` (`24/24` at `65k`, `12/12` at `256k`, `12/12` at `1M`)** vs WP02 baseline's **`33.3%` chance (`8/24`, `4/12`, `4/12`)**!
- **Longitudinal Equilibrium (`3,000` steps at `65k`, `3.75` cycles):** `bg_act: 0.451 → 0.483` (vs `0.985`), Kuramoto `R = 0.0170` (vs `0.6174`, **36× reduction**), `amp_std = 0.3888` (vs `0.0875`), balanced active↔dormant turnover (`a2d = 0.0068`, `d2a = 0.0090`), and structured local correlation (`corr = 0.0750`).
- **Recovery Without Reset, Alternating & Burst Capacity:** `max_r(500) = 0.0000` across all 3 scales (vs `0.5156`), `alt_mar30 = +0.1065 / +0.1067 / +0.1066` (vs `-0.2050 / -0.2132 / -0.1767`), `burst_mar30 = +0.1310 / +0.1311 / +0.1314` (vs `-0.0002`).
- **Selectivity & Finite Retention (Improved across all horizons & scales):** `mar30 = 0.1110` (vs `0.1098`), `mar60 = 0.1146` (vs `0.1036`), `btw120 = 0.1237` (vs `0.0989`), `btw240 = 0.0583` (vs `0.0439`). Early variant balanced accuracy `44/48 (91.7%)` at `65k` with **`+37.5pp` excess** over aggregate linear (`26/48 = 54.2%`).
- **Genuine Reciprocal `R → B → R` Causal Loop & Dynamic Oscillator Contribution:** On post-recovery delayed history (`t_probe = 180`), `wp03_H1` achieves `intact = 0.1429` (`65k`/`256k`) and `0.1431` (`1M`), collapsing **32.5×** under `CUT_BG_TO_REC` (`0.0044`) and **31.8×** under `STATIC_BG_GAIN` (`0.0045`), while `PASSIVE_M_ONLY` drops **21.1%** (`0.1127`) and `PHASE_SHUFFLED_BG` drops **15.0%** (`0.1215`) — proving that both slow `bg_m` and active dynamic oscillator state causally modulate downstream recipient responses. Pareto alternative `wp03_H2_balanced` amplifies this further (`intact = 0.4095` vs `passM = 0.2023`, `2.0×` dynamic oscillator excess).
- **Honest Partial Result (`C3_BRIDGE_ONLY` at `rho = 0.25`):** `wp03_H1` improves `C3_COEFF_ONLY (0.50)` (`0.1099` vs `0.1085`), `C3_ROLE_ONLY (0.25)` (`0.0989` vs `0.0969`), `C3_BRIDGE_ONLY (0.10)` (`0.2207` vs `0.1829`), and `C3_BRIDGE_ONLY (0.25)` at `256k` (`+0.0539` vs `-0.0659`) and `65k` discovery (`+0.0537` vs `-0.0807`), **but remains bimodal at `65k` sealed holdout (`-0.0758` mean: 2/4 roots positive `+0.0663, +0.0479`, 2/4 negative `-0.2092, -0.2082`, vs WP02 `-0.0451`)**. Per protocol, we did not re-tune on holdout and report this partial result explicitly.

---

## 2. Regression & Baseline Parity Verification (`4/4 PASS`)

Verified in `runs/wp03/wp03_tests.json` (plus WP02's original `8/8` suite verified intact):

| Test | Status | Evidence |
| :--- | :---: | :--- |
| `WP02_C1_ExactBaselineParity` | **PASS** | Seed `60001` (`65k`): `mar30 = 0.11091886` (`diff = 1.52e-9`), `btw240 = 0.04364768`, `2x2_bg = 0.53377161` |
| `WP03_CloneSham_DoseBal` | **PASS** | `sham = 0.0`, `max_dd = 1.33e-9`, `h_dd = 2.25e-10` |
| `WP03_Interventions_Valid` | **PASS** | `cut_r2b_bg = 0.0`, `passive_m` & `phase_shuffled_bg` finite and bounded |
| `WP03_Homeostasis_FiniteBounded` | **PASS** | Local fatigue/inhibition/frustration finite and bounded (`act = 0.443`, `R = 0.065`) |

---

## 3. Autonomous Refinement Ledger (Cycles 0–6, Including Negative Results & Reversions)

All refinement decisions were made strictly on discovery seeds (`16k: 2001..2002`, `65k: 2001..2004`). Full machine-readable logs are persisted in `runs/wp03/cycle*.jsonl`.

| Cycle | Focus & Tested Hypotheses | Key Quantitative Outcome | Decision |
| :---: | :--- | :--- | :--- |
| **Cycle 0** | Baseline diagnosis (`65k`, `3000` steps, `2001..2002`) | Identified oversaturation (`0.981`), sync (`R=0.512`), latching (`r(500)=0.516`), `alt=-0.133`, `burst=-0.0002`, inert `B→R`, `br25=-0.083` | Baseline frozen |
| **Cycle 1** | Individual bg homeostasis (`16k`, `3000` steps, 10 configs): `bg_fatigue`, `bg_amp_inh`, `bg_phase_frust` | `bg_amp_inh=0.12` stabilized occupancy (`0.452→0.462`, `R=0.050`); `bg_phase_frust=1.0–1.45` killed sync (`R=0.010`) alone; mild fatigue stayed above Hopf saddle-node (`μ=-0.2894`) | **Promoted** `bg_amp_inh` + `bg_phase_frust` |
| **Cycle 2** | Saddle-node active↔dormant cycling + linear recipient fatigue (`16k`, `3000` steps, 8 configs) | Strong bg fatigue (`gain=0.58–0.65`) caused **negative result: synchronized extinction** (`bg_act→0.0`). `bg_amp_inh=0.14 + frust=0.85` achieved balanced turnover (`a2d=0.0046, d2a=0.0056, R=0.013`). Linear `rec_fatigue` fixed latching (`r(500)=0, alt=+0.080, burst=+0.090`) but reduced `mar30` (`0.105→0.082`) | **Reverted** strong bg fatigue; **Refined** recipient fatigue to quadratic `q²` |
| **Cycle 3** | Individual `B→R` pathways (`mod_coinc`, `mod_th`, `mod_lat`, `osc_kick`) + receptive gate (`16k`, `2000` steps, 8 configs) | Anti-latching exposed **3.4× causal `cutB2R` drop** in `hist_2x2_rec` (`0.583→0.173`). `mod_lat` & strong `osc_kick` degraded selectivity/burst (`burst=-0.114`) | **Reverted** `mod_lat` & strong `osc_kick`; kept `mod_th` for Cycle 4 test |
| **Cycle 4** | Quadratic `q²` recipient fatigue + bandpass receptive gate + mild bg fatigue (`16k`, `3000` steps, 7 configs) | `c4_qfat_B` (no gate) recovered `mar30=0.102`, `r(500)=0`, `alt=+0.098`, `burst=+0.115`, **`br25=+0.094`**. Adding `sens_receptive_gate` **regressed `br25` to `-0.297`**; adding `bg_mod_th_shift=0.07` **regressed `alt_mar30` to `-0.186`**. Mild `bg_fatigue` (`0.005/0.005/0.20`) boosted balanced turnover (`a2d=0.007, d2a=0.009`) | **Reverted** `sens_receptive_gate` & `bg_mod_th_shift`; **Promoted** `q²` + mild `bg_fatigue` |
| **Cycle 5** | Pareto candidates `P1–P4` + **coefficient-only control** (`16k` + `65k` `2001..2004`) + delayed `t=180` `B→R` probe | `wp03_ctrl_coeff_only` **failed** homeostasis (`act=0.988, R=0.518`), latching (`0.514`), `alt=-0.224`, `burst=-0.013` (proving structural laws are required). `P1` & `P4` showed **22–57× `cutB2R` drop** on delayed `t=180` history and `21–60%` dynamic oscillator drop under `passM` | **Promoted** `P1`/`P4` hybrid to Cycle 6 |
| **Cycle 6** | Hybrid Pareto selection (`65k`, `2001..2004`, `3000` steps): `H1`, `H2`, `H3` | `H1` beat WP02 on **every metric** (`mar30=0.1115, mar60=0.1152, btw240=0.0583, act=0.483, R=0.018, r(500)=0, alt=0.107, burst=0.131, br25=+0.054`). `H2` maximized selectivity (`0.1234`) & delayed `B→R` (`0.409`) trading off `br25=-0.060`. `H3` regressed `alt=-0.003` | **Froze `H1`** as primary winner, **`H2`** as Pareto archive; **Rejected `H3`** |

---

## 4. Sealed Independent Final Validation (`65k`, `256k`, `1M`)

All runs below used **genuinely fresh sealed holdout roots** (`65k: 90001..90004`, `256k: 90101..90102`, `1M: 90201..90202`) and **frozen discovery-only decoders** (`runs/wp03/wp03_frozen_decoder.json`) persisted before holdout execution. Full per-root traces are in `runs/wp03/wp03_final_validation_trace.jsonl`.

### 4.1 Core Selectivity, Late-Stage Capacity, Longitudinal Equilibrium, and Recovery

| Scale & Arm | Valid | `mar30` | `mar60` | `btw120` | `btw240` | `EarlyVarAcc` (`reg/aggC/aggL`) | **`LateAcc` (`reg`)** | `bg_act` (`end`) | `Kuramoto R` | `a2d / d2a` | `max_r(500)` | `alt_mar30` | `burst_mar30` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`65k` WP02 Baseline** (`3k` st) | 4/4 | +0.1098 | +0.1036 | 0.0989 | 0.0439 | 44/34/31 of 48 | **8/24 (33.3%)** | 0.9847 | 0.6174 | .0073/.0428 | 0.5156 | -0.2050 | -0.0002 |
| **`65k` WP03 Winner H1** (`3k` st) | 4/4 | **+0.1110** | **+0.1146** | **0.1237** | **0.0583** | **44/28/26 of 48** | **24/24 (100%)** | **0.4834** | **0.0170** | **.0068/.0090** | **0.0000** | **+0.1065** | **+0.1310** |
| **`65k` WP03 Pareto H2** (`3k` st) | 4/4 | +0.1231 | +0.1297 | 0.1318 | 0.0623 | 44/30/26 of 48 | **24/24 (100%)** | 0.4834 | 0.0170 | .0068/.0090 | 0.0000 | +0.1140 | +0.1576 |
| **`256k` WP02 Baseline** (`2k` st) | 2/2 | +0.1099 | +0.1037 | 0.0990 | 0.0441 | 22/17/15 of 24 | **4/12 (33.3%)** | 0.8477 | 0.2596 | .0103/.0500 | 0.5156 | -0.2132 | -0.0002 |
| **`256k` WP03 Winner H1** (`2k` st) | 2/2 | **+0.1110** | **+0.1147** | **0.1237** | **0.0583** | **22/18/17 of 24** | **12/12 (100%)** | **0.4793** | **0.0042** | **.0064/.0093** | **0.0000** | **+0.1067** | **+0.1311** |
| **`1M` WP02 Baseline** (`1k` st) | 2/2 | +0.1098 | +0.1036 | 0.0986 | 0.0437 | 22/18/16 of 24 | **4/12 (33.3%)** | 0.6709 | 0.0216 | .0106/.0548 | 0.5156 | -0.1767 | -0.0002 |
| **`1M` WP03 Winner H1** (`1k` st) | 2/2 | **+0.1111** | **+0.1146** | **0.1235** | **0.0582** | **22/20/19 of 24** | **12/12 (100%)** | **0.4755** | **0.0054** | **.0053/.0106** | **0.0000** | **+0.1066** | **+0.1314** |

### 4.2 Reciprocal Modulation Interventions (`R→B` & `B→R`), Controls, and `C3` Robustness

| Scale & Arm | `h_bg` (`int / cutR2B`) | `mar30` (`int / static / cutB2R`) | **`Del(180) rec` (`int / cutB2R / static / passM / shuf`)** | `C3 coeff50` | `C3 role25` | `C3 br10` | `C3 br25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`65k` WP02 Baseline** | 0.5338 / 0.0000 | 0.1098 / 0.0983 / 0.0902 | 0.9849 / 0.8877 / 0.9904 / 0.9860 / 0.9027 *(latched)* | +0.1085 | +0.0969 | +0.1829 | -0.0451 |
| **`65k` WP03 Winner H1** | 0.5294 / 0.0000 | 0.1110 / 0.1014 / 0.0942 | **0.1429 / 0.0044 / 0.0045 / 0.1127 / 0.1215** | **+0.1099** | **+0.0989** | **+0.2207** | -0.0758 *(2/4+)* |
| **`65k` WP03 Pareto H2** | 0.5247 / 0.0000 | 0.1231 / 0.1066 / 0.0965 | **0.4095 / 0.0047 / 0.0044 / 0.2023 / 0.3834** | +0.1216 | +0.1131 | +0.1791 | -0.1267 |
| **`256k` WP02 Baseline** | 0.5342 / 0.0000 | 0.1099 / 0.0984 / 0.0903 | 0.9850 / 0.9883 / 0.9903 / 0.9859 / 0.9021 *(latched)* | +0.1087 | +0.0975 | +0.2290 | -0.0659 |
| **`256k` WP03 Winner H1** | 0.5296 / 0.0000 | 0.1110 / 0.1014 / 0.0941 | **0.1429 / 0.0044 / 0.0045 / 0.1127 / 0.1213** | **+0.1100** | **+0.0994** | +0.2153 | **+0.0539** *(2/2+)* |
| **`1M` WP02 Baseline** | 0.5343 / 0.0000 | 0.1098 / 0.0985 / 0.0904 | 0.9853 / 0.9902 / 0.9910 / 0.9863 / 0.9019 *(latched)* | — | — | — | — |
| **`1M` WP03 Winner H1** | 0.5297 / 0.0000 | 0.1111 / 0.1016 / 0.0944 | **0.1431 / 0.0044 / 0.0045 / 0.1127 / 0.1214** | — | — | — | — |

### 4.3 Longitudinal Trajectory Comparison on Fresh Holdout Seed `90001` (`65k`, `3,000` Steps)

Full checkpoint trace in `runs/wp03/wp03_holdout_traj_90001.json`:
- **WP02 Baseline:** `bg_act`: `0.451 (t=0) → 0.686 (t=1050) → 0.878 (t=2100) → 0.985 (t=3000)`; `R`: `0.007 → 0.031 → 0.175 → 0.617`.
- **WP03 Winner H1:** `bg_act`: `0.451 (t=0) → 0.473 (t=1050) → 0.480 (t=2100) → 0.483 (t=3000)`; `R`: `0.006 → 0.011 → 0.015 → 0.017`; `mean_cycles = 3.75`; `corr = 0.075` (structured local correlation vs `0` for phase-shuffled null).

---

## 5. Honest Scope, Limitations & Open Questions for Next Milestone

1. **No Overclaim of Cognition or Learning:** All improvements establish a cleaner, dynamically stable, non-latching, reciprocally modulated **computational physics** on the modular `C1` scaffold. We make no claim of general cognition, durable synaptic learning, or eternal autonomous activity beyond tested horizons (`3,000` steps / `~3.75` intrinsic cycles).
2. **Bridge Rewiring Boundary (`rho = 0.25`):** While `wp03_H1` substantially improves `C3_BRIDGE_ONLY (0.10)` (`+0.2207`) and achieves `2/2` positive at `256k` (`+0.0539`), `65k` at `rho = 0.25` sits on a stochastic percolation boundary (2/4 positive, 2/4 negative). Future work moving away from fixed typed bridges will likely require local receptive plasticity or higher multi-path fan-in rather than single-channel gating.
3. **1M Horizon Scope:** To stay well within the 45-minute nominal budget, `1M` longitudinal confirmation ran `1,000` post-warm steps (`1.27` cycles) rather than `3,000` steps; all scale-matched quantities (`mar30`, `mar60`, `btw240`, `LateAcc`, `recov`, `alt`, `burst`, `Del(180)`) matched `65k` and `256k` to 3–4 decimal places.

**Completion Status:** `READY FOR MEDIUM REFINEMENT SCIENTIFIC REVIEW`
