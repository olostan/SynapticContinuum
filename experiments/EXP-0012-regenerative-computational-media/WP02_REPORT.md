# EXP-0012 WP02 — Scientific Report: Controlled Organization in a Warm Computational Medium

- **Status:** `READY_FOR_SCIENTIFIC_REVIEW` (Executor-reported adaptive campaign complete; independent audit/review requested; NOT merged)
- **Branch:** `experiment/exp-0012-wp02-controlled-organization` (PR #41)
- **Campaign Launch Commits:**
  - Wave A (Release-gate freeze + Stage 1–4 adaptive campaign): `63d56f082baf21e5c768dbb14ca33c11f014cd5a`
  - Wave B (Additive 1M-node causal/relaxation holdout + deeper `F6` topology contrast): `f94b8c88615085b71d4b9f3bae1b37927c38264c`
- **Hardware:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM, macOS `27.2.1`, Apple Clang `21.0.0`)
- **Total Wall Time & Memory:** `452.55 s` (`7.54 min` total = `146.44 s` Wave A + `306.11 s` Wave B, well inside `45 min` nominal / `60 min` hard cap); Peak RSS `224.47 MiB` (`0.22 GiB` / `40 GiB` cap); Swap delta `0.00 MiB`; `181` total durable trace rows (`141` Wave A + `40` Wave B), `0` watchdog aborts.

---

## 1. Executive Summary (Observed Evidence vs. Scope Limits)

This campaign addressed all 5 PI design-review findings on PR #41, passed `8/8` automated release-gate regression checks (`runs/wp02_campaign/wp02_tests.json`), and executed a two-wave adaptive campaign (`Wave A` + additive `Wave B`) across `65k`, `256k`, and `1,048,576` (`1M`) nodes using strictly fresh, never-reused held-out seeds (`60001+` in Wave A; `70101+` in Wave B).

**Key Observed Results (Executor-Reported, Pending Independent Review):**
1. **Robust, Non-Trivial Regional Selectivity in a Warm Oscillatory Medium (`C1_REF_COUPLED` — Observed):**
   - On `65k × 4` locked fresh holdout (`60001..60004`), `C1_REF_COUPLED` achieves **`100.0%` frozen regional accuracy** at both `t+30` and `t+60`, beating **both** the frozen 4-dim aggregate nearest-centroid decoder (`66.7%`) and the frozen 4-dim `L2`-regularized linear aggregate decoder (`66.7%`) by **`+33.3 pp`**.
   - Selectivity margin is strongly positive against **all 3 within-class jitters** and **both same-energy nuisances** (`NUIS_ALT_PORT` alternating-sign and `NUIS_TEMP_POL` temporal polarity inversion): `mar30 = +0.1107`, `mar60 = +0.1044`, `btw30 = 0.1499`, `jit30 = 0.0393`, `nuis30 = 0.0025` (~60× nuisance rejection), with `4/4` all-branch dose balance (`max_dose_diff <= 4e-9`).
   - Long-horizon separation persists through `t+240` (`btw240 = 0.0441` at `65k`; `btw240 = 0.0569` at `1M`). We make **no claim of permanent latching** beyond the measured `+240` step horizon.
2. **Causal Dissociation via Post-Warm Directional Cuts & Genuine `2×2` Factorial History (Observed):**
   - Applying cuts strictly **after** a matched warm checkpoint (zero topology change) isolates each directional pathway on both `65k` (`60001..60004`) and `1M` (`70201..70202`):
     - **Intact `C1_REF_COUPLED`:** `2x2_all = 0.7806`, `2x2_bg = 0.5338` (`sham = 0.0000`); at `1M`: `mar30 = +0.1397`, `btw240 = 0.0569`, `2x2_bg = 0.5241`.
     - **`CUT_REC_TO_BG`:** `2x2_bg` collapses to **`0.0000`** (both `65k` and `1M`), `mar30` drops **4.0–4.3×** (`+0.1107 -> +0.0280` at `65k`; `+0.1397 -> +0.0328` at `1M`), and `btw240` collapses **17–19×** (`0.0441 -> 0.0026` at `65k`; `0.0569 -> 0.0030` at `1M`).
     - **`CUT_BG_TO_REC`:** `mar30` drops `+0.1107 -> +0.0910` (`65k`) and `+0.1397 -> +0.1022` (`1M`); `btw240` drops `0.0441 -> 0.0374` (`65k`) and `0.0569 -> 0.0425` (`1M`).
     - **`STATIC_BG_GAIN`** (freezing dynamic `bg_m` context while keeping tonic background amplitude): `mar30` drops `+0.1107 -> +0.0992` (`65k`) and `+0.1397 -> +0.1142` (`1M`), isolating the dynamic context-modulation contribution from static tonic gain.
     - **`C1_ENDPOINT_REWIRE`** (preserving exact `edge_kind` histogram, rewiring bridge endpoints only): completely collapses selectivity (`reg_acc = 41.7%` at `t+30`, `33.3%` at `t+60`, `mar30 = -0.0008` at `65k` / `-0.0004` at `1M`, `2x2_bg <= 0.0002`), proving structured modular bridge topology is causally necessary.
     - **`ARCH_ABLATION_R0` / `ARCH_ABLATION_R1`** (Stage 1): collapsing either receptor population destroys selectivity (`mar30 = -0.2991` / `-0.0258`; `R1` ablation collapses `2x2_all` to `0.0001`).
3. **Single-Axis Progressive Relaxation (`C3`) Reveals Distinct Structural Breakdown Thresholds (Observed):**
   - `C3_COEFF_ONLY` (node parameter heterogeneity up to `±50%`): survives intact through `rho = 0.50` (`mar30 = +0.1100`, `2x2_bg = 0.5347`), and holds at `1M` (`rho = 0.10`: `mar30 = +0.1396`, `btw240 = 0.0569`).
   - `C3_ROLE_ONLY` (exact count-preserving role swaps): remains positive through `rho = 0.25` (`mar30 = +0.0997`), breaks between `0.25` and `0.50` (`mar30 = -0.0920`). At `1M` (`rho = 0.05`), `mar30 = +0.1374`, `btw240 = 0.0552`.
   - `C3_BRIDGE_ONLY` (endpoint-only bridge rewiring preserving `edge_kind`): most sensitive axis — stays positive through `rho = 0.10` (`mar30 = +0.1095`, `2x2_bg = 0.4729`) and breaks between `0.10` and `0.25` (`mar30 = -0.0834`, `2x2_bg = 0.1350`). At `1M` (`rho = 0.05`), `mar30 = +0.1318`, `btw240 = 0.0553`.
4. **Honest Negative Results on Alternative Mechanism Families (`C2a`, `C2b`) & Clean `M=32` Scaling:**
   - `C2a_F3_PLUS_F5_LOCAL` (local refractory without multi-timescale traces) fails temporal binding (`mar30 = 0.0000` at `1M`).
   - `C2b_F3_PLUS_F2_TIME` (multi-timescale traces without lateral inhibition / coincidence gating) fails nuisance rejection (`nuis30 = 0.1210` overwhelms `btw30 = 0.0007`, yielding `mar30 = -0.1204`, `reg_acc = 66.7%` = `agg_lin_acc`).
   - `M=32` shared multi-group stimulation (`256k`) completely eliminates the preflight 4× dilution artifact: `M=8` (`bg=0.451, mar30=+0.1117, 2x2_bg=0.5344`) vs `M=32` (`bg=0.451, mar30=+0.1113, 2x2_bg=0.5342`).
5. **Independent `F6` Bytecode Evolution: Budget- and Topology-Dependent Positive Robust Selectivity (Partial / Nuanced):**
   - **Wave 1 `F6` bank audit finding:** `F6_WAVE1_BANK` (`hash=4840355618860697114`) failed WP02's all-branch dose balance gate (`0/4` at `65k`, `0/2` at `1M`) because its perturbation-amplifying dynamics saturate nodes near `±1.0`, causing polarity-asymmetric pulse clipping on the same-energy nuisance branches.
   - **Wave A (`80v80` evals on `T4_DEGREE_HET`):** Both `F6_EVO_WINNER` (`mar24 = -0.0004`, `act = 0.343`, `bal = 4/4`) and `F6_RAND_MOTIF_WINNER` (`mar24 = -0.0023`, `act = 0.431`, `bal = 4/4`) remained slightly negative (honest negative at `80` evals).
   - **Wave B (`200v200` evals on `T4_DEGREE_HET` vs `T3_MODULAR`):**
     - On `T4_DEGREE_HET`, deeper search unlocked **positive, unsaturated, all-branch dose-balanced robust selectivity** on strictly fresh held-out graphs: `F6_WB_T4_HET_EVO` achieved `mar24 = +0.0068`, `mar60 = +0.0043` at `65k` (`4/4` balanced, `act = 0.395`) and `mar24 = +0.0089` at `1M` (`2/2` balanced, `act = 0.394`).
     - **Honest comparator nuance:** The matched-space random baseline `F6_WB_T4_HET_RAND` also reached positive margin (`mar24 = +0.0052`, `mar60 = +0.0011` at `65k`; `mar24 = +0.0085` at `1M`, `act = 0.578`), with `evo_ops = 19.86e9` vs `rand_ops = 15.43e9` (`1.29×` VM-ops due to longer evolved loops). Thus, the seeded motif/mutation space itself enables positive `F6` selectivity on `T4_DEGREE_HET`, while iterative evolution provides a clear advantage at longer horizons (`+60` steps: `+0.0043` vs `+0.0011`, ~4× higher) and cleaner occupancy (`0.395` vs `0.578`).
     - On `T3_MODULAR`, both `F6_WB_T3_MOD_EVO` (`mar24 = -0.0028`) and `F6_WB_T3_MOD_RAND` (`mar24 = -0.0023`) remained negative, demonstrating topology dependence.

---

## 2. Release-Gate Verification (`8/8 PASS`)

Executed via `./build/exp0012_wp02 --mode wp02_tests --out runs/wp02_campaign` prior to Wave A (`63d56f0`) and re-verified prior to Wave B (`f94b8c8`):

| Test | Status | Observed Evidence |
| :--- | :---: | :--- |
| `F6_BankLoader_ExactHash` | **PASS** | `progs=6`, exact hash `4840355618860697114` from `runs/wave1_closeout/f6_frozen_bank.json` |
| `C1_AllBranch_Dose_Finite` | **PASS** | `bg=0.4543`, `max_dose_diff=3.74e-09` across all 8 non-empty branches |
| `C1_History2x2_ShamZero` | **PASS** | `2x2_all=0.7869`, `2x2_bg=0.5353`, `sham=0.0` (exact clone) |
| `C1_PostWarm_DirectionalCuts` | **PASS** | `intact_bg=0.5353`, `cut_both_bg=0.0`, `cut_r2b_bg=0.0`, `static_bg=0.5353` |
| `C3_EndpointRewire_PreservesEK` | **PASS** | `rewire_frac=1.0`, exact `edge_kind` histogram preserved |
| `C3_RoleSwap_PreservesCounts` | **PASS** | `realized_swap_frac=0.1810`, exact role counts preserved |
| `M32_SharedInput_MultiGroup` | **PASS** | `port_in=512`, `per_group=128/128/128/128` (constant 1/32 node fraction) |
| `Watchdog_CooperativeAbort` | **PASS** | `exit=WALL_CAP_ABORT` on synthetic expired deadline |

---

## 3. Controlled Organization Results (Wave A `65k` & Wave B `1M` Locked Holdouts)

Stage 1 calibration on discovery seeds (`10001..10002`) selected `rec_gain=2.5269, div_norm=1.8140, lat_inh=1.2416, coinc_scale=0.8070` (`best_obj=0.7418`). All Stage 4 (`65k`, seeds `60001..60004`) and Wave B1 (`1M`, seeds `70201..70202`) evaluations used these strictly frozen parameters and discovery-only decoder normalizers.

### 3.1 Locked `65k × 4` Holdout (Wave A Stage 4, Seeds `60001..60004`)

| Arm | `reg_acc@30` | `aggC@30` | `aggL@30` | `reg_acc@60` | `btw30` | `jit30` | `nuis30` | `mar30` | `mar60` | `btw240` | `2x2_all` | `2x2_bg` | Bal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_REF_COUPLED` | **100.0%** | 66.7% | 66.7% | **100.0%** | 0.1499 | 0.0393 | 0.0025 | **+0.1107** | **+0.1044** | **0.0441** | 0.7806 | **0.5338** | 4/4 |
| `C1_STATIC_BG_GAIN` | 100.0% | 66.7% | 66.7% | 100.0% | 0.1399 | 0.0407 | 0.0025 | +0.0992 | +0.0922 | 0.0399 | 0.7815 | 0.5342 | 4/4 |
| `C1_CUT_BG_TO_REC` | 100.0% | 66.7% | 66.7% | 100.0% | 0.1343 | 0.0432 | 0.0024 | +0.0910 | +0.0834 | 0.0374 | 0.7826 | 0.5347 | 4/4 |
| `C1_CUT_REC_TO_BG` | 100.0% | 66.7% | 66.7% | 100.0% | 0.0431 | 0.0151 | 0.0002 | +0.0280 | +0.0173 | **0.0026** | 0.6691 | **0.0000** | 4/4 |
| `C1_ENDPOINT_REWIRE` | 41.7% | 33.3% | 33.3% | 33.3% | 0.0002 | 0.0001 | 0.0010 | -0.0008 | -0.0007 | 0.0000 | 0.0001 | 0.0002 | 4/4 |
| `C2b_F3_PLUS_F2_TIME` | 66.7% | 50.0% | 66.7% | 66.7% | 0.0007 | 0.0003 | 0.1210 | -0.1204 | -0.1319 | 0.0001 | 0.0006 | 0.0009 | 4/4 |
| `C3_COEFF_010` | 100.0% | 66.7% | 66.7% | 100.0% | 0.1499 | 0.0393 | 0.0025 | +0.1106 | +0.1043 | 0.0441 | 0.7806 | 0.5338 | 4/4 |
| `C3_ROLE_005` | 100.0% | 66.7% | 58.3% | 100.0% | 0.1455 | 0.0368 | 0.0024 | +0.1088 | +0.1022 | 0.0426 | 0.7804 | 0.5335 | 4/4 |
| `C3_BRIDGE_005` | 100.0% | 66.7% | 66.7% | 100.0% | 0.1394 | 0.0352 | 0.0031 | +0.1042 | +0.0999 | 0.0426 | 0.8416 | 0.4997 | 4/4 |

### 3.2 Locked `1M × 2` Holdout (Wave B1, Fresh Seeds `70201..70202`, Horizon `+240`)

| Arm (`N = 1,048,576`) | `bg_act` | `mar30` | `mar60` | `btw240` | `2x2_all` | `2x2_bg` | Bal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_REF_COUPLED_1M` | 0.451 | **+0.1397** | **+0.1349** | **0.0569** | 0.5615 | **0.5241** | 2/2 |
| `C1_STATIC_BG_GAIN_1M` | 0.451 | +0.1142 | +0.1078 | 0.0466 | 0.7742 | 0.5313 | 2/2 |
| `C1_CUT_BG_TO_REC_1M` | 0.451 | +0.1022 | +0.0948 | 0.0425 | 0.7776 | 0.5326 | 2/2 |
| `C1_CUT_REC_TO_BG_1M` | 0.451 | +0.0328 | +0.0201 | **0.0030** | 0.6621 | **0.0000** | 2/2 |
| `C1_ENDPOINT_REWIRE_1M` | 0.623 | -0.0004 | -0.0003 | 0.0000 | 0.0000 | 0.0000 | 2/2 |
| `C3_COEFF_010_1M` | 0.451 | +0.1396 | +0.1347 | 0.0569 | 0.5615 | 0.5241 | 2/2 |
| `C3_ROLE_005_1M` | 0.451 | +0.1374 | +0.1320 | 0.0552 | 0.5613 | 0.5238 | 2/2 |
| `C3_BRIDGE_005_1M` | 0.453 | +0.1318 | +0.1286 | 0.0553 | 0.5424 | 0.4898 | 2/2 |

### 3.3 Single-Axis Progressive Relaxation Thresholds (Wave A Stage 2A, `N = 65,536`)

| Relaxation Axis | `rho=0.01` | `rho=0.025` | `rho=0.05` | `rho=0.10` | `rho=0.25` | `rho=0.50` | Breakdown Interval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `C3_COEFF_ONLY` (`mar30` / `2x2_bg`) | +0.1111 / 0.535 | +0.1111 / 0.535 | +0.1111 / 0.535 | +0.1111 / 0.535 | +0.1109 / 0.535 | **+0.1100 / 0.535** | `> 0.50` (robust) |
| `C3_ROLE_ONLY` (`mar30` / `2x2_bg`) | +0.1108 / 0.535 | +0.1104 / 0.535 | +0.1094 / 0.534 | +0.1073 / 0.534 | +0.0997 / 0.533 | **-0.0920 / 0.529** | `(0.25, 0.50]` |
| `C3_BRIDGE_ONLY` (`mar30` / `2x2_bg`) | +0.1098 / 0.528 | +0.1070 / 0.517 | +0.1039 / 0.500 | +0.1095 / 0.473 | **-0.0834 / 0.135** | +0.0040 / 0.005 | `(0.10, 0.25]` |
| `C3_COMBINED` (`mar30` / `2x2_bg`) | +0.1095 / 0.528 | +0.1062 / 0.517 | +0.1025 / 0.500 | +0.1018 / 0.472 | +0.0958 / 0.164 | **-0.2423 / 0.040** | `(0.25, 0.50]` |

---

## 4. Independent `F6` Bytecode Evolution Results (Wave A & Wave B)

All `F6` candidates were evaluated with **common fixed init/port seeds** across discovery graphs (`16k × 2`), strict finite + all-branch dose balance (`<= 5%`) + occupancy (`0.05 < act < 0.85`) gating, and then frozen on disk before locked holdout (`65k × 4` + `1M × 2`, never-reused seeds).

| Wave & Arm | Topology | Search Budget (`evals` / `VM ops`) | `65k` Bal | `65k` `act` | `65k` `mar24` | `65k` `mar60` | `1M` Bal | `1M` `act` | `1M` `mar24` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave A `F6_EVO_WINNER` | `T4_DEGREE_HET` | `80` / `6.85e9` | 4/4 | 0.343 | -0.0004 | -0.0015 | 2/2 | 0.344 | -0.0009 |
| Wave A `F6_RAND_MOTIF_WINNER` | `T4_DEGREE_HET` | `80` / `6.16e9` | 4/4 | 0.431 | -0.0023 | -0.0033 | 2/2 | 0.431 | -0.0023 |
| Wave A `F6_WAVE1_BANK` | `T4_DEGREE_HET` | Frozen Wave 1 | **0/4** | 0.000* | 0.0000* | 0.0000* | **0/2** | 0.000* | 0.0000* |
| Wave A `F6_HAND_MOTIFS` | `T4_DEGREE_HET` | Hand-seeded | 4/4 | 0.188 | -0.0048 | -0.0042 | 2/2 | 0.188 | -0.0036 |
| Wave A `F6_FULL_RANDOM` | `T4_DEGREE_HET` | Unseeded random | 4/4 | 0.167 | 0.0000 | 0.0000 | 2/2 | 0.167 | 0.0000 |
| **Wave B `F6_WB_T4_HET_EVO`** | `T4_DEGREE_HET` | `200` / `19.86e9` | **4/4** | **0.395** | **+0.0068** | **+0.0043** | **2/2** | **0.394** | **+0.0089** |
| Wave B `F6_WB_T4_HET_RAND` | `T4_DEGREE_HET` | `200` / `15.43e9` | 4/4 | 0.578 | +0.0052 | +0.0011 | 2/2 | 0.579 | +0.0085 |
| Wave B `F6_WB_T3_MOD_EVO` | `T3_MODULAR` | `200` / `19.17e9` | 4/4 | 0.131 | -0.0028 | -0.0032 | 2/2 | 0.130 | -0.0026 |
| Wave B `F6_WB_T3_MOD_RAND` | `T3_MODULAR` | `200` / `15.48e9` | 4/4 | 0.478 | -0.0023 | -0.0034 | 2/2 | 0.479 | -0.0022 |

*\*`F6_WAVE1_BANK` failed the all-branch dose balance gate (`0/4` at `65k`, `0/2` at `1M`) due to `±1.0` state saturation clipping on polarity-inverted nuisance pulses.*

---

## 5. Limitations, Scope Discipline & Artifact Provenance

- **No overclaims:** All results are strictly scoped to the tested synthetic temporal-binding tasks (`3` interval classes + `3` jitters + `2` same-energy nuisances + `2×2` history interaction) up to `t+240` steps and `1M` nodes. No claims of general cognition, Lyapunov chaos, permanent latching, or distributed redundancy are made.
- **Executor-reported status:** All metrics above are executor-reported from local runs on Apple M5 Pro; independent reproduction from the frozen launch commits and persisted bytecode banks is welcome.
- **Small-Git compliance:** All checked-in artifacts under `runs/wp02_campaign/` and `runs/wp02_waveb/` are `<= 12 KiB` each (well under the `1 MiB` limit). Exact SHA-256 checksums are recorded in `wp02_manifest.yaml`.
