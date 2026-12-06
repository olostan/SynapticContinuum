# EXP-0012 WP02 — Scientific Report: Controlled Organization in a Warm Computational Medium

- **Status:** `READY_TO_MERGE` (Adaptive campaign + focused PI scientific closeout complete; all historical Wave 1, Wave A, and Wave B artifacts preserved untouched; NOT merged)
- **Branch:** `experiment/exp-0012-wp02-controlled-organization` (PR #41)
- **Immutable Launch Commits:**
  - Wave A (Release-gate freeze + Stage 1–4 adaptive campaign): `63d56f082baf21e5c768dbb14ca33c11f014cd5a`
  - Wave B (Additive exploratory `1M` `rec_inh=0.60` holdout + deeper `F6` topology contrast): `f94b8c88615085b71d4b9f3bae1b37927c38264c`
  - Closeout (Bit-exact Wave A param recovery, matched-scale `65k`/`1M` audit, persisted discovery-only decoder, `2,000`-step multi-period observation): `fad21a8560886766dd8ef38ac8058a94410f5440`
- **Hardware:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM, macOS `27.2.1`, Apple Clang `21.0.0`)
- **Total Wall Time & Memory:** `552.97 s` (`9.22 min` total = `146.44 s` Wave A + `306.11 s` Wave B + `100.42 s` Closeout); Peak RSS `224.47 MiB` (`0.22 GiB` / `40 GiB` cap); Swap delta `0.00 MiB`; `0` watchdog aborts.

---

## 1. Executive Summary & Scientific Scope

This report documents EXP-0012 WP02 across three preserved, versioned phases: **Wave A** (Stage 1–4 adaptive campaign), **Wave B** (additive `1M` exploratory holdout + `200`-candidate `F6` topology contrast), and the **Focused Scientific Closeout** addressing every methodological and reproducibility point from the PI scientific review on PR #41.

**Observed Findings (Executor-Reported, Strictly Scoped to Tested Engineered Substrates):**
1. **Exact Wave A Parameter Recovery & Discrepancy Resolution (Closeout):**
   - Wave A Stage 1 calibration (`Rng(20260201ULL)`, `18` iterations on discovery seeds `2001, 2002` at `N=16,384`) mutated **5** parameters including `rec_inh`, whereas Wave A stdout only printed 4 rounded values and Wave B hardcoded those 4 rounded values with `rec_inh = 0.60`.
   - Deterministic replay in closeout recovered the **bit-exact** 5-parameter Wave A winner (`iter=14`): `rec_gain=2.52693963`, **`rec_inh=0.732210755`**, `lat_inh=1.24159658`, `div_norm=1.81398022`, `coinc_scale=0.807009101` (persisted with full 18-iteration dual-root `2001/2002` trace in `runs/wp02_closeout/c1_recovered_params.json`), matching Wave A Stage 4 `seed=60001` with **`|diff| = 0.000e+00`** across `mar30`, `mar60`, `btw240`, `hist_2x2_all`, and `hist_2x2_bg`.
   - Historical **Wave B1** (`1M` holdout) is therefore explicitly relabeled as an exploratory `rec_inh = 0.60` configuration rather than an exact Wave A scale match.
2. **Matched-WaveA-Config Scale Confirmation (`65k` vs `1M`, Closeout) & Auditable Decoder Evidence:**
   - Under the **bit-exact** Wave A 5-parameter law on fresh paired seeds (`80001..80002` at `65k`; `80101..80102` at `1M`), `C1_REF_COUPLED` and all three post-warm cuts show near-exact scale invariance across the `16×` size jump:
     - `C1_REF_COUPLED`: `mar30 = +0.1090` (`65k`) vs `+0.1107` (`1M`); `mar60 = +0.1029` vs `+0.1044`; `btw240 = 0.0441` vs `0.0439`; `2x2_all = 0.7805` vs `0.7807`; `2x2_bg = 0.5337` vs `0.5342`; `2x2_neut_bg = 0.4414` vs `0.4412`; probe dose imbalance `hist_dose_diff <= 4.16e-10`.
   - Using a **persisted discovery-only frozen decoder** (`runs/wp02_closeout/c1_frozen_decoder.json`, fit strictly on `2001..2003` at `65k` before any holdout evaluation):
     - At `65k`, intact `C1_REF_COUPLED` scores `6/6` regional vs `4/6` aggregate centroid and `4/6` aggregate linear (consistent with Wave A's `12/12` vs `8/12` and `8/12` across `60001..60004`).
     - At `1M`, intact `C1_REF_COUPLED` scores `6/6` regional, `6/6` aggregate centroid, and `4/6` aggregate linear — showing honestly that at `1M`, lower finite-size variance allows the 4-dim aggregate centroid (which includes global `m`) to separate the 3 canonical classes. Thus, regional decoding excess over the two tested aggregate decoders at `65k` is evidence of regional information beyond those two readouts, **not** proof that global information is absent or that cognition emerged.
   - Note also: jitter and nuisance robustness are evaluated via feature-space RMS distance margins (`mar30`, `mar60`), not rejection/classification rates.
3. **Causal Dissociation via Post-Warm Directional Cuts & `2×2` (+ Neutral) History:**
   - `CUT_REC_TO_BG` drives `2x2_bg` and `2x2_neut_bg` to **`0.0000`** at both `65k` and `1M`, reduces `mar30` by **4.0×** (`+0.1090 -> +0.0275` at `65k`; `+0.1107 -> +0.0280` at `1M`), reduces `btw240` by **17×** (`0.0441 -> 0.0026` at `65k`; `0.0439 -> 0.0026` at `1M`), and degrades frozen intact-decoder regional accuracy from `6/6` to `4/6`.
   - `CUT_BG_TO_REC` and `STATIC_BG_GAIN` each modestly reduce `mar30`, `mar60`, and `btw240`, while **retaining `6/6` canonical decoding and `2x2_bg ≈ 0.535`**. Therefore, recipient-driven background dynamics carry history and strongly amplify selectivity/retention, but we **do not** claim that a full reciprocal loop is strictly necessary for canonical decoding, nor have we separated dynamic oscillator phase participation from passive slow `m` traces (deferred to next WP).
   - `C1_ENDPOINT_REWIRE` (Wave A, preserving exact `edge_kind` histogram) collapses to near-chance (`reg_acc = 41.7% @ 30`, `33.3% @ 60`, `mar30 = -0.0008`, `2x2_bg = 0.0002`).
4. **Multi-Period Background Observation (`2,000` Steps, `~3` Intrinsic Cycles, Closeout):**
   - Because `omega in [0.09, 0.15]` with `dt = 0.1` yields a `420–700` step oscillator period, `80 warm + 240 post-cue` was shorter than one cycle.
   - Over `2,000` post-warm steps at `N=65,536` (`seed=80201`, `runs/wp02_closeout/wp02_multiperiod_traj.json`), the autonomous `NO_CUE` background completes **`2.970` full `2π` cycles** (`bg_amp: 0.438 -> 0.740`), with slow diffusive recruitment of subthreshold oscillators (`bg_act: 0.452 -> 0.872`). Between-class regional separation `btw_reg(t)` decays smoothly across cycles (`0.14199` at `t=50` -> `0.04278` at `t=250` -> `0.02384` at `t=500` -> `0.02123` at `t=1000` -> `0.01578` at `t=2000`), confirming **finite retention** (no claim of permanent latching or stationary multi-period equilibrium).
5. **Exploratory `C3` Relaxation Intervals, `M=32` Scaffold Replication, & `F6` Bytecode Lead:**
   - `C3` single-axis discovery sweeps (`N=65,536`, 2 roots each) map exploratory tested intervals (not general critical thresholds):
     - `C3_COEFF_ONLY`: applies multiplicative jitter `±0.30 * rho` (`±15%` at `rho = 0.50`) to selected recipient drive/threshold terms (not `±50%` of all coefficients); survives `rho = 0.50` (`mar30 = +0.1100`).
     - `C3_ROLE_ONLY`: `rho` controls swap-event fraction (`0.1665` at `0.25`, `0.3361` at `0.50`, not unique final changed fraction); positive at `0.25` (`+0.0997`), negative at `0.50` (`-0.0920`).
     - `C3_BRIDGE_ONLY`: rewires the 4 designated bridge slots per node (not all 16 edges) while preserving `edge_kind`; positive at `0.10` (`+0.1095`), negative at `0.25` (`-0.0834`).
     - `C3_COMBINED` at `rho = 0.25` retains positive `mar30` (`+0.0958`) while `2x2_bg` drops sharply (`0.1638` vs `0.5347`), underscoring multi-metric evaluation.
   - `256k` `M=32` shared multi-group stimulation replicates the 8-module group scaffold (`mar30 = +0.1113` vs `+0.1117` at `M=8`); it eliminates the preflight dilution artifact but is **not** evidence of new collective capabilities.
   - `F6` Wave B2 (`200` candidates per policy on `T4_DEGREE_HET` vs `T3_MODULAR`, **matched candidate count, NOT equal VM work** — `19.86e9` vs `15.43e9` VM ops = `1.29×`, different mutation depth, 1 trajectory per policy/topology): `F6_WB_T4_HET_EVO` reached positive held-out margins (`+0.0068` @ `+24`, `+0.0043` @ `+60` at `65k`; `+0.0089` at `1M`, `act=0.395`) vs `F6_WB_T4_HET_RAND` (`+0.0052`, `+0.0011` at `65k`; `+0.0085` at `1M`, `act=0.578`), while `T3_MODULAR` remained negative (`-0.0028` / `-0.0023`). `F6_WAVE1_BANK` (`4840355618860697114`) was **all-dose ineligible** (`0/4` at `65k`, `0/2` at `1M`) due to `±1.0` saturation clipping, not zero response. No causal superiority claim for evolution is made.

---

## 2. Release-Gate Regression Suite (`8/8 PASS`)

Re-verified on final closeout binary (`fad21a8`, `runs/wp02_closeout/wp02_tests.json`):

| Test | Status | Observed Evidence |
| :--- | :---: | :--- |
| `F6_BankLoader_ExactHash` | **PASS** | `progs=6`, exact hash `4840355618860697114` |
| `C1_AllBranch_Dose_Finite` | **PASS** | `bg=0.4543`, `max_dose_diff=3.74e-09` across all 8 non-empty branches |
| `C1_History2x2_ShamZero` | **PASS** | `2x2_all=0.7869`, `2x2_bg=0.5353`, `sham=0.0` |
| `C1_PostWarm_DirectionalCuts` | **PASS** | `intact_bg=0.5353`, `cut_both_bg=0.0`, `cut_r2b_bg=0.0`, `static_bg=0.5353` |
| `C3_EndpointRewire_PreservesEK` | **PASS** | `rewire_frac=1.0`, exact `edge_kind` histogram preserved |
| `C3_RoleSwap_PreservesCounts` | **PASS** | `realized_swap_frac=0.1810`, exact role counts preserved |
| `M32_SharedInput_MultiGroup` | **PASS** | `port_in=512`, `per_group=128/128/128/128` |
| `Watchdog_CooperativeAbort` | **PASS** | `exit=WALL_CAP_ABORT` |

---

## 3. Closeout Matched-WaveA-Config Confirmation (`65k` & `1M`)

Using the bit-exact recovered Wave A 5-parameter law (`rec_gain=2.52693963, rec_inh=0.732210755, lat_inh=1.24159658, div_norm=1.81398022, coinc_scale=0.807009101`) and persisted discovery-only frozen decoder (`runs/wp02_closeout/c1_frozen_decoder.json`, fit on `2001..2003` at `65k`). Full per-root features, predictions, branch doses, probe doses, and signed history terms are archived in `runs/wp02_closeout/wp02_closeout_trace.jsonl.gz`.

| Scale (`N`) | Arm (Fresh Seeds) | `acc30` (`reg/aggC/aggL`) | `mar30` | `mar60` | `btw240` | `2x2_all` | `2x2_bg` | `2x2_neut_bg` | `hist_dose_diff` | Bal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `65,536` | `C1_REF_COUPLED` (`80001..80002`) | **6 / 4 / 4** of 6 | +0.1090 | +0.1029 | 0.0441 | 0.7805 | 0.5337 | 0.4414 | `4.16e-10` | 2/2 |
| `65,536` | `C1_STATIC_BG_GAIN` | 6 / 4 / 4 of 6 | +0.0976 | +0.0908 | 0.0398 | 0.7814 | 0.5340 | 0.4414 | `4.16e-10` | 2/2 |
| `65,536` | `C1_CUT_BG_TO_REC` | 6 / 5 / 4 of 6 | +0.0895 | +0.0819 | 0.0371 | 0.7825 | 0.5346 | 0.4418 | `4.16e-10` | 2/2 |
| `65,536` | `C1_CUT_REC_TO_BG` | **4 / 2 / 2** of 6 | +0.0275 | +0.0170 | **0.0026** | 0.6691 | **0.0000** | **0.0000** | `4.16e-10` | 2/2 |
| `1,048,576` | `C1_REF_COUPLED` (`80101..80102`) | **6 / 6 / 4** of 6 | +0.1107 | +0.1044 | 0.0439 | 0.7807 | 0.5342 | 0.4412 | `4.71e-11` | 2/2 |
| `1,048,576` | `C1_STATIC_BG_GAIN` | 6 / 6 / 4 of 6 | +0.0992 | +0.0923 | 0.0398 | 0.7816 | 0.5346 | 0.4413 | `4.71e-11` | 2/2 |
| `1,048,576` | `C1_CUT_BG_TO_REC` | 6 / 6 / 4 of 6 | +0.0911 | +0.0834 | 0.0372 | 0.7827 | 0.5351 | 0.4416 | `4.71e-11` | 2/2 |
| `1,048,576` | `C1_CUT_REC_TO_BG` | **4 / 2 / 2** of 6 | +0.0280 | +0.0172 | **0.0026** | 0.6691 | **0.0000** | **0.0000** | `4.71e-11` | 2/2 |

---

## 4. Multi-Period Intrinsic Oscillator Trajectory (`2,000` Steps, `N = 65,536`, `seed = 80201`)

Sampled from `runs/wp02_closeout/wp02_multiperiod_traj.json` (81 checkpoints, every 25 steps post-warm):

| Post-Warm `t` | `no_cue` Unwrapped Cycles | `no_cue_bg_act` | `no_cue_bg_amp` | `no_cue_bg_m` | `c0_bg_m` | `btw_reg(t)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.000` | `0.452` | `0.438` | `0.0000` | `0.0000` | `0.00000` |
| `50` | `0.094` | `0.470` | `0.446` | `0.0000` | `0.5081` | `0.14199` |
| `100` | `0.181` | `0.500` | `0.452` | `0.0000` | `0.4514` | `0.11602` |
| `250` | `0.432` | `0.568` | `0.467` | `0.0000` | `0.3043` | `0.04278` |
| `500` | `0.851` | `0.613` | `0.501` | `0.0000` | `0.2536` | `0.02384` |
| `1000` | `1.626` | `0.685` | `0.572` | `0.0000` | `0.2500` | `0.02123` |
| `1500` | `2.322` | `0.774` | `0.648` | `0.0000` | `0.2500` | `0.02097` |
| `2000` | `2.970` | `0.872` | `0.740` | `0.0000` | `0.2500` | `0.01578` |

---

## 5. Preserved Historical Wave A & Wave B Results (With Full Disclosures)

### 5.1 Wave A Stage 4 Locked `65k × 4` Holdout (Seeds `60001..60004`, Exact Wave A `rec_inh=0.732210755`)

| Arm | `reg@30` | `aggC@30` | `aggL@30` | `reg@60` | `mar30` | `mar60` | `btw240` | `2x2_all` | `2x2_bg` | Bal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_REF_COUPLED` | 12/12 | 8/12 | 8/12 | 12/12 | +0.1107 | +0.1044 | 0.0441 | 0.7806 | 0.5338 | 4/4 |
| `C1_STATIC_BG_GAIN` | 12/12 | 8/12 | 8/12 | 12/12 | +0.0992 | +0.0922 | 0.0399 | 0.7815 | 0.5342 | 4/4 |
| `C1_CUT_BG_TO_REC` | 12/12 | 8/12 | 8/12 | 12/12 | +0.0910 | +0.0834 | 0.0374 | 0.7826 | 0.5347 | 4/4 |
| `C1_CUT_REC_TO_BG` | 12/12 | 8/12 | 8/12 | 12/12 | +0.0280 | +0.0173 | 0.0026 | 0.6691 | 0.0000 | 4/4 |
| `C1_ENDPOINT_REWIRE` | 5/12 | 4/12 | 4/12 | 4/12 | -0.0008 | -0.0007 | 0.0000 | 0.0001 | 0.0002 | 4/4 |
| `C2b_F3_PLUS_F2_TIME` | 8/12 | 6/12 | 8/12 | 8/12 | -0.1204 | -0.1319 | 0.0001 | 0.0006 | 0.0009 | 4/4 |
| `C3_COEFF_010` | 12/12 | 8/12 | 8/12 | 12/12 | +0.1106 | +0.1043 | 0.0441 | 0.7806 | 0.5338 | 4/4 |
| `C3_ROLE_005` | 12/12 | 8/12 | 7/12 | 12/12 | +0.1088 | +0.1022 | 0.0426 | 0.7804 | 0.5335 | 4/4 |
| `C3_BRIDGE_005` | 12/12 | 8/12 | 8/12 | 12/12 | +0.1042 | +0.0999 | 0.0426 | 0.8416 | 0.4997 | 4/4 |

### 5.2 Wave B1 Exploratory `1M × 2` Holdout (Relabeled: `rec_inh = 0.60`, Rounded 4 Params, Seeds `70201..70202`)

Preserved untouched as an exploratory `rec_inh = 0.60` configuration (`runs/wp02_waveb/wp02_waveb_summary.json`): `C1_REF_COUPLED_1M` (`mar30=+0.1397, btw240=0.0569, 2x2_bg=0.5241`), `C1_CUT_BG_TO_REC_1M` (`+0.1022, 0.0425, 0.5326`), `C1_CUT_REC_TO_BG_1M` (`+0.0328, 0.0030, 0.0000`), `C1_STATIC_BG_GAIN_1M` (`+0.1142, 0.0466, 0.5313`), `C1_ENDPOINT_REWIRE_1M` (`-0.0004, 0.0000, 0.0000`), `C3_COEFF_010_1M` (`+0.1396`), `C3_ROLE_005_1M` (`+0.1374`), `C3_BRIDGE_005_1M` (`+0.1318`).

### 5.3 Preserved `F6` Bytecode Evolution Summary (Wave A & Wave B2)

| Wave & Arm | Topology | Candidates / Actual VM Ops | `65k` Elig | `65k` `act` | `65k` `mar24` | `65k` `mar60` | `1M` Elig | `1M` `mar24` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave A `F6_EVO_WINNER` | `T4_DEGREE_HET` | `80` / `6.85e9` | 4/4 | 0.343 | -0.0004 | -0.0015 | 2/2 | -0.0009 |
| Wave A `F6_RAND_MOTIF_WINNER` | `T4_DEGREE_HET` | `80` / `6.16e9` | 4/4 | 0.431 | -0.0023 | -0.0033 | 2/2 | -0.0023 |
| Wave A `F6_WAVE1_BANK` | `T4_DEGREE_HET` | Frozen Wave 1 | **0/4** (inelig.) | — | — | — | **0/2** (inelig.) | — |
| Wave A `F6_HAND_MOTIFS` | `T4_DEGREE_HET` | Hand-seeded | 4/4 | 0.188 | -0.0048 | -0.0042 | 2/2 | -0.0036 |
| Wave A `F6_FULL_RANDOM` | `T4_DEGREE_HET` | Unseeded | 4/4 | 0.167 | 0.0000 | 0.0000 | 2/2 | 0.0000 |
| Wave B2 `F6_WB_T4_HET_EVO` | `T4_DEGREE_HET` | `200` / `19.86e9` | 4/4 | 0.395 | +0.0068 | +0.0043 | 2/2 | +0.0089 |
| Wave B2 `F6_WB_T4_HET_RAND` | `T4_DEGREE_HET` | `200` / `15.43e9` | 4/4 | 0.578 | +0.0052 | +0.0011 | 2/2 | +0.0085 |
| Wave B2 `F6_WB_T3_MOD_EVO` | `T3_MODULAR` | `200` / `19.17e9` | 4/4 | 0.131 | -0.0028 | -0.0032 | 2/2 | -0.0026 |
| Wave B2 `F6_WB_T3_MOD_RAND` | `T3_MODULAR` | `200` / `15.48e9` | 4/4 | 0.478 | -0.0023 | -0.0034 | 2/2 | -0.0022 |

---

## 6. Explicit Data-Completeness Disclosures

- **Wave A trace scope (`141` rows):** `runs/wp02_campaign/wp02_trace.jsonl.gz` logs continuous-arm rows (`S1_CALIB` root `2001` only, `S1_CUTS`, `S1_ARMS`, `S2_C3_RELAX`, `S3_SCALE_256K`, `S3_PROTECTED_1M`, `S4_HOLDOUT`). It does **not** contain per-root Wave A `F6` search/holdout rows, raw feature vectors, or the second calibration root `2002`. Those missing Stage 1 calibration rows (`2001` & `2002`) were deterministically recovered in `runs/wp02_closeout/c1_recovered_params.json`, and full auditable per-root features/predictions/doses are provided for the closeout matched-scale runs in `runs/wp02_closeout/wp02_closeout_trace.jsonl.gz` (`16` rows). Wave A `F6` raw per-root holdout rows remain summarized only in `wp02_campaign_summary.json` (not retroactively fabricated).
- **Trace row counts (`141 + 40 + 16 = 197` logged rows)** reflect logged trace entries, not total independent lifetimes or search evaluations.
- All checked-in files under `runs/wp02_*` are `<= 22 KiB` (`<< 1 MiB` Small-Git cap). Exact SHA-256 checksums are in `wp02_manifest.yaml`.
