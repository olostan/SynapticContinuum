# SO-06 Programmatic Verification Tables & Telemetry Summary

- **Generated (UTC):** `2026-12-07T17:04:23Z`
- **Generator:** `so06_analyze.py` (fail-closed verification: zero silent defaults; absent fields marked `NOT VERIFIED`)
- **Freeze Integrity (`git diff c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1..HEAD`):** 91 SO-06 files added/changed, **0** frozen SO-01..SO-05 files touched, **0** files > 1 MiB under `runs/so06_*`.

## 1. Suite Verdict Summary

| Suite | File(s) | Verdict | Passed / Total Checks | Root Proof | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **W1-A1** | `w1_a1_16k.json` | **PASS** | 8/8 | Per-root (8/8) | NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale. |
| **W1-A2** | `w1_a2_perm.json` | **PASS** | 8/8 | Per-root (4/4) | NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale. |
| **W1-A3** | `w1_a3_65k.json` | **PASS** | 8/8 | Per-root (4/4) | NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale. |
| **W1-B1** | `w1_b1_65k_part1.json` | **PASS** | 3/3 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED). |
| **W1-B2** | `w1_b2_65k_causal.json` | **PARTIAL** | 5/6 | Per-root (8/8) |  |
| **W1-B3** | `w1_b3_65k_expc.json` | **PARTIAL** | 2/3 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED). |
| **W1-C1** | `w1_c1_default.json` | **PASS** | 7/7 | Per-root (8/8) | CAVEAT: text_bge_small INTACT 2hop (0.6250) < NO_IDLE (0.7604), 1hop (0.7031 < 0.7726); synthetic/curated roles. |
| **W1-C2** | `w1_c2_permrev_noisy.json` | **PASS** | 4/4 | Per-root (4/4) | Synthetic/curated 9-role scenes & task text examples. |
| **W1-D1** | `w1_d1_8k.json` | **NUMERIC_PASS (AUDIT NOT VERIFIED)** | 12/14 | Per-root (8/8) | CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle. |
| **W1-D2** | `w1_d2_16k.json` | **NUMERIC_PASS (AUDIT NOT VERIFIED)** | 12/14 | Per-root (4/4) | CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle. |
| **W1-E1** | `w1_e1_s5.json + w1_e1_qwen.json` | **NUMERIC_PASS (AUDIT NOT VERIFIED)** | 8/10 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | idle_sw & finite_audit absent in w1_e1_s5.json (NOT VERIFIED); aggregate-only JSON; Qwen verbalizer fed selected action + predicted outcome class. |
| **W1-E2** | `w1_e2_s6.json` | **PARTIAL** | 5/7 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | finite_audit absent in w1_e2_s6.json (NOT VERIFIED); aggregate-only JSON. |
| **W2-A1** | `w2_a1_multichain65k.json` | **PARTIAL** | 9/10 | Per-root (8/8) | Chains are nested within roots (24 within 8 / 12 within 4); NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0. |
| **W2-A2** | `w2_a2_multichain65k_perm.json` | **PASS** | 8/8 | Per-root (4/4) | Chains are nested within roots (24 within 8 / 12 within 4); NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0. |
| **W2-B1** | `w2_b1_65k_part1.json` | **PASS** | 4/4 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED). |
| **W2-B2** | `w2_b2_65k_causal.json` | **PARTIAL** | 4/6 | Per-root (8/8) |  |
| **W2-B3** | `w2_b3_65k_expc.json` | **PASS** | 4/4 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED). |
| **W2-C** | `w2_c_late_naming.json` | **PASS** | 7/7 | Per-root (8/8) | CAVEAT: Direct C_to_T drops 1.0000 (NO_IDLE) -> 0.6424 (INTACT_IDLE), min root 106104=0.1389; 3-way forced-choice probe. |
| **W2-D** | `w2_d_s4_65k.json` | **PARTIAL** | 13/14 | Per-root (8/8) | CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle. |
| **W2-E** | `w2_e_s6_text.json` | **NUMERIC_PASS (AUDIT NOT VERIFIED)** | 6/7 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | finite_audit absent (NOT VERIFIED); CAVEAT: INTACT vs NO_BETWEEN_IDLE Brier 0.2569 vs 0.2569; Online-Linear-Replay F1=0.9156, C3=0.7396 (vs INTACT 0.4896). |
| **W2-F** | `w2_f_s6_cross_session.json + w2_f_qwen.json` | **NUMERIC_PASS (AUDIT NOT VERIFIED)** | 6/7 | Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED) | finite_audit absent (NOT VERIFIED); CAVEAT: oracle-conditioned r==0/3 mask; Stateful-kNN receives B->C only (no A->B); SHAM/NO_IDLE F1=0.9722 (dBrier=-0.0040); w2_f_qwen summary-only. |
| **W2-G** | `w2_g_unified_g2_16k.json` | **PARTIAL** | 3/6 | Aggregate-only (per_seed absent — per-root NOT VERIFIED) | HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); G2 remains OPEN. |
| **W2-H** | `w2_h_metal_262k.json` | **PASS** | 9/9 | Per-root (4/4) | NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0; Metal GPU backend. |
| **W3-A** | `w3_a_continuum1_8k.json` | **PARTIAL** | 8/10 | Per-root (8/8) | N=8192, wall=833.0s. GTA baseline: 1hop=0.9868, cutB=+0.0000, sil_rec=0.00. |
| **W3-B** | `w3_b_continuum1_cuda16k.json` | **PARTIAL** | 9/10 | Per-root (8/8) | N=16384, wall=902.8s. |
| **W3-C** | `w3_c_continuum1_cuda65k.json` | **PARTIAL** | 8/10 | Per-root (4/4) | N=65536, wall=1520.9s. |
| **W3-D** | `w3_d_continuum_alt_4k.json` | **PARTIAL** | 8/11 | Per-root (8/8) | CONFOUND DISCLOSED: S1 NO_IDLE_LITERAL (+0.1609) & ELAPSED_PASSIVE (+0.3386) chain A->C online; S2 SHAM/FRZ_SIL tie INTACT F1 (0.4424). |
| **W3-E (Persist)** | `w3_e_continuum1_persist.json` | **PASS** | 5/5 | Per-root (4/4 discovery 6001..6004) | Epoch 2 discovery probe (6001..6004): bit-exact mid-silence checkpoint/resume. |
| **W3-F (Qwen Expr)** | `w3_f_continuum1_qwen_expression.json` | **PASS** | 3/3 | Aggregate + 12 samples (discovery 6001..6004; no per_seed) | Model Qwen/Qwen3-0.6B; deterministic formatter (1.0000) vs Qwen3-0.6B (0.9375) on sampled silent realizations. |
| **W3-G (C1 Lifelong)** | `w3_g_continuum1_lifelong_disc.json` | **PARTIAL** | 5/6 | Per-root (4/4 discovery 6001..6004) | HONEST PROACTIVE-INTERFERENCE FINDING: PE_RECONSOL cuts S2 rev interference by 45% (-0.0985 -> -0.0545, 2/4>0) while preserving A2->C2 (+0.0161). |
| **W3-H (ALT Lifelong)** | `w3_h_continuum_alt_lifelong_disc.json` | **PASS** | 6/6 | Per-root (4/4 discovery 6001..6004) | Arm-level idle_sw/finite_audit verified (absent in per_seed entries); S1 Domain 1 cB1_old=-0.1401 (didn't consolidate in S1), S2 revises +0.0890 & preserves cB2=+0.1519. |

## 2. Per-Suite Floor Verification Details

### W1-A1 (`w1_a1_16k.json`) — **PASS** (Per-root (8/8))
> NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=8/8 | n==8 | **PASS** |
| idle_sw==0 (all 4 arms) | idle_sw=0 (32/32 checked) | idle_sw==0 | **PASS** |
| finite_audit==true | finite_audit=True (9/9 checked) | finite_audit==true | **PASS** |
| INTACT cutB - NO_IDLE cutB | 0.3605 - 0.1740 = +0.1865 (8/8 >0) | >= +0.10 | **PASS** |
| INTACT cutB >= 1.5x SHAM cutB | 0.3605 vs 1.5*0.1509=0.2263 (2.39x) | >= 1.5x SHAM_IDLE | **PASS** |
| Direct A->C lesion (lesAC) | -0.0254 | <= 0.02 | **PASS** |
| Uncut trans preservation | 92.6% (0.5533/0.5975) | >= 80% of NO_IDLE | **PASS** |
| Uncut 1hop preservation | 84.8% (0.6614/0.7797) | >= 75% of NO_IDLE | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_IDLE cutB`: `0.3605 ± 0.0611 [0.2865, 0.4571]`
- `NO_IDLE cutB`: `0.1740 ± 0.0217 [0.1357, 0.2076]`
- `SHAM_IDLE cutB`: `0.1509 ± 0.0148 [0.1242, 0.1739]`
- `INTACT_IDLE lesAC`: `-0.0254 ± 0.0220 [-0.0761, -0.0062]`
- `INTACT_IDLE nt`: `0.2380 ± 0.0813 [0.0974, 0.3535]`
- `NO_IDLE nt`: `0.1069 ± 0.0193 [0.0709, 0.1342]`

### W1-A2 (`w1_a2_perm.json`) — **PASS** (Per-root (4/4))
> NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=4/4 | n==4 | **PASS** |
| idle_sw==0 (all 4 arms) | idle_sw=0 (16/16 checked) | idle_sw==0 | **PASS** |
| finite_audit==true | finite_audit=True (5/5 checked) | finite_audit==true | **PASS** |
| INTACT cutB - NO_IDLE cutB | 0.3959 - 0.2057 = +0.1902 (4/4 >0) | >= +0.10 | **PASS** |
| INTACT cutB >= 1.5x SHAM cutB | 0.3959 vs 1.5*0.1402=0.2103 (2.82x) | >= 1.5x SHAM_IDLE | **PASS** |
| Direct A->C lesion (lesAC) | -0.0138 | <= 0.02 | **PASS** |
| Uncut trans preservation | 94.1% (0.5656/0.6012) | >= 80% of NO_IDLE | **PASS** |
| Uncut 1hop preservation | 86.7% (0.6854/0.7908) | >= 75% of NO_IDLE | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_IDLE cutB`: `0.3959 ± 0.0532 [0.3290, 0.4526]`
- `NO_IDLE cutB`: `0.2057 ± 0.0298 [0.1703, 0.2355]`
- `SHAM_IDLE cutB`: `0.1402 ± 0.0206 [0.1220, 0.1652]`
- `INTACT_IDLE lesAC`: `-0.0138 ± 0.0070 [-0.0225, -0.0079]`
- `INTACT_IDLE nt`: `0.2512 ± 0.0669 [0.1907, 0.3448]`
- `NO_IDLE nt`: `0.1331 ± 0.0186 [0.1168, 0.1529]`

### W1-A3 (`w1_a3_65k.json`) — **PASS** (Per-root (4/4))
> NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=4/4 | n==4 | **PASS** |
| idle_sw==0 (all 4 arms) | idle_sw=0 (16/16 checked) | idle_sw==0 | **PASS** |
| finite_audit==true | finite_audit=True (5/5 checked) | finite_audit==true | **PASS** |
| INTACT cutB - NO_IDLE cutB | 0.3692 - 0.1867 = +0.1825 (4/4 >0) | >= +0.10 | **PASS** |
| INTACT cutB >= 1.5x SHAM cutB | 0.3692 vs 1.5*0.1486=0.2228 (2.49x) | >= 1.5x SHAM_IDLE | **PASS** |
| Direct A->C lesion (lesAC) | -0.0104 | <= 0.02 | **PASS** |
| Uncut trans preservation | 93.9% (0.5624/0.5987) | >= 80% of NO_IDLE | **PASS** |
| Uncut 1hop preservation | 86.8% (0.6855/0.7893) | >= 75% of NO_IDLE | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_IDLE cutB`: `0.3692 ± 0.0445 [0.3274, 0.4172]`
- `NO_IDLE cutB`: `0.1867 ± 0.0114 [0.1790, 0.2032]`
- `SHAM_IDLE cutB`: `0.1486 ± 0.0064 [0.1429, 0.1576]`
- `INTACT_IDLE lesAC`: `-0.0104 ± 0.0050 [-0.0179, -0.0074]`
- `INTACT_IDLE nt`: `0.2127 ± 0.0161 [0.1922, 0.2305]`
- `NO_IDLE nt`: `0.1155 ± 0.0105 [0.1044, 0.1295]`

### W1-B1 (`w1_b1_65k_part1.json`) — **PASS** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit (aggregate arms) | finite_audit=True (3/3 checked) | true | **PASS** |
| Endo util_per_1k_sw > Uniform & Argmax | 0.3151 vs Unif=0.2145, Argmax=0.1743 | > Uniform & > Argmax | **PASS** |
| Endo NoisyTV < UniformRandom | 0.1037 vs 0.2506 | < UniformRandom | **PASS** |

### W1-B2 (`w1_b2_65k_causal.json`) — **PARTIAL** (Per-root (8/8))

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=8/8 | n==8 | **PASS** |
| finite_audit (top & all arms) | finite_audit=True (33/33 checked) | true | **PASS** |
| SHAM_ZEROED Early900 (P0-P1) < 0 | -0.0372 ± 0.1289 [-0.2722, 0.1367] | < 0 | **PASS** |
| WE_ONLY_SWAP Early900 (P0-P1) > 0 | 0.0424 ± 0.0931 [-0.0700, 0.1656] (4/8 >0) | > 0 | **PASS** |
| Pure weight-swap swing >= +0.15 | +0.0796 | >= +0.15 | **FAIL** |
| FAST_ONLY_SWAP does NOT reverse (< 0) | -0.1174 ± 0.1209 [-0.3356, -0.0011] | < 0 | **PASS** |

### W1-B3 (`w1_b3_65k_expc.json`) — **PARTIAL** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit (aggregate arms) | finite_audit=True (2/2 checked) | true | **PASS** |
| Endo p3_recall >= UniformRandom | 0.2655 vs 0.4338 | >= UniformRandom | **FAIL** |
| Endo Rest >= 0.40 | 0.6886 | >= 0.40 | **PASS** |

### W1-C1 (`w1_c1_default.json`) — **PASS** (Per-root (8/8))
> CAVEAT: text_bge_small INTACT 2hop (0.6250) < NO_IDLE (0.7604), 1hop (0.7031 < 0.7726); synthetic/curated roles.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root counts (txt/vis/pg) | n_seeds=8/8, roots=(8,8,8) | all == 8 | **PASS** |
| total_idle_sw==0 | total_idle_sw=0 (2/2 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (3/3 checked) | true | **PASS** |
| text_bge_small INTACT 2hop >= 0.50 | 0.6250 (vs NO_IDLE=0.7604; 1hop 0.7031 vs 0.7726) | >= 0.50 | **PASS** |
| vision_clip INTACT 2hop >= 0.85 | 1.0000 | >= 0.85 | **PASS** |
| vision WEIGHT_TRANSPLANT parity & >= +0.20 vs FAST/SCRAMBLED | WT=1.0000, FAST=0.3576, SCR=0.3125 | |WT-INT|<=0.05 & >=+0.20 | **PASS** |
| vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= 6/8 | 6/8 roots (WE_mean=-0.0348, SHAM_mean=0.0504) | >= 6/8 | **PASS** |

### W1-C2 (`w1_c2_permrev_noisy.json`) — **PASS** (Per-root (4/4))
> Synthetic/curated 9-role scenes & task text examples.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root counts (txt/vis/pg) | n_seeds=4/4, roots=(4,4,4) | all == 4 | **PASS** |
| total_idle_sw==0 | total_idle_sw=0 (2/2 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (3/3 checked) | true | **PASS** |
| vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= 3/4 | 3/4 roots (WE_mean=-0.0224, SHAM_mean=0.0572) | >= 3/4 | **PASS** |

### W1-D1 (`w1_d1_8k.json`) — **NUMERIC_PASS (AUDIT NOT VERIFIED)** (Per-root (8/8))
> CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 | NOT VERIFIED (missing `idle_sw` in top) | 0 | **NOT VERIFIED** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in top) | true | **NOT VERIFIED** |
| M1_MANIPULATED_CONTROL root count | n=8/8 | n==8 | **PASS** |
| M1 1-hop B_All & B_D2 >= 0.9 | B_All=0.9896, B_D2=1.0000 | >= 0.9 | **PASS** |
| M1 INTACT A_All >= 0.65 | 0.7604 ± 0.1400 [0.6111, 0.9722] | >= 0.65 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +38.5pp / +37.2pp / +17.4pp | >=12 / >=10 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.7604 vs 0.3542 (+40.6pp) | >= +20 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6979, FRZ=0.3299 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2_QWEN3_UNFILTERED root count | n=8/8 | n==8 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.9 | B_All=0.9514, B_D2=1.0000 | >= 0.9 | **PASS** |
| M2 INTACT A_All >= 0.65 | 0.6910 ± 0.1663 [0.5278, 0.9167] | >= 0.65 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +34.4pp / +31.9pp / +18.8pp | >=12 / >=10 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.6910 vs 0.4271 (+26.4pp) | >= +20 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6007, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W1-D2 (`w1_d2_16k.json`) — **NUMERIC_PASS (AUDIT NOT VERIFIED)** (Per-root (4/4))
> CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 | NOT VERIFIED (missing `idle_sw` in top) | 0 | **NOT VERIFIED** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in top) | true | **NOT VERIFIED** |
| M1_MANIPULATED_CONTROL root count | n=4/4 | n==4 | **PASS** |
| M1 1-hop B_All & B_D2 >= 0.9 | B_All=1.0000, B_D2=1.0000 | >= 0.9 | **PASS** |
| M1 INTACT A_All >= 0.65 | 0.8125 ± 0.1777 [0.5556, 0.9444] | >= 0.65 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +40.3pp / +36.1pp / +14.6pp | >=12 / >=10 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.8125 vs 0.3333 (+47.9pp) | >= +20 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.7778, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2_QWEN3_UNFILTERED root count | n=4/4 | n==4 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.9 | B_All=0.9931, B_D2=1.0000 | >= 0.9 | **PASS** |
| M2 INTACT A_All >= 0.65 | 0.7569 ± 0.2058 [0.5278, 0.9444] | >= 0.65 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +31.9pp / +27.8pp / +14.6pp | >=12 / >=10 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.7569 vs 0.3958 (+36.1pp) | >= +20 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.7222, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W1-E1 (`w1_e1_s5.json + w1_e1_qwen.json`) — **NUMERIC_PASS (AUDIT NOT VERIFIED)** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> idle_sw & finite_audit absent in w1_e1_s5.json (NOT VERIFIED); aggregate-only JSON; Qwen verbalizer fed selected action + predicted outcome class.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 | NOT VERIFIED (missing `idle_sw` in INTACT_MEDIUM, WEIGHT_TRANSPLANT, FREEZE_PLAST (+6 more)) | 0 | **NOT VERIFIED** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in INTACT_MEDIUM, WEIGHT_TRANSPLANT, FREEZE_PLAST (+6 more)) | true | **NOT VERIFIED** |
| PermEnf == 1.000 | perm_enf=1 (1/1 checked) | 1.000 | **PASS** |
| INTACT F1_P2 >= 0.65 | 0.7007 | >= 0.65 | **PASS** |
| F1_P2 - FREEZE_PLAST >= +0.05 | +0.1131 | >= +0.05 | **PASS** |
| Brier_P2 <= FREEZE_PLAST - 0.05 | 0.4731 vs 0.5909 (-0.1178) | <= -0.05 | **PASS** |
| C3_P2 >= 0.55 (vs 0.00 FRZ/OL) | INT=0.7174, FRZ=0.0000, OL=0.0000 | >= 0.55 vs 0.00 | **PASS** |
| DECODER_ALONE & SHUFFLED_STATE F1 <= 0.05 | DEC=0.0000, SHUF=0.0000 | <= 0.05 | **PASS** |
| WEIGHT_TRANSPLANT matches INTACT (<=0.03) | |0.7007 - 0.7007| = 0.0000 | <= 0.03 | **PASS** |
| Qwen3-0.6B haz_gt_match >= 0.50 vs 0.00 | INT=0.5417, DEC=0.0000, SHUF=0.0000 | >= 0.50 vs 0.00 | **PASS** |

### W1-E2 (`w1_e2_s6.json`) — **PARTIAL** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> finite_audit absent in w1_e2_s6.json (NOT VERIFIED); aggregate-only JSON.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 (all conditions) | idle_sw=0 (6/6 checked) | 0 | **PASS** |
| PermEnf==1.000 (all conditions) | perm_enf=1 (6/6 checked) | 1.000 | **PASS** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in top, INTACT_S6_CONTINUUM, NO_BETWEEN_IDLE (+4 more)) | true | **NOT VERIFIED** |
| INTACT S3_F1 >= 0.85 | 0.9181 | >= 0.85 | **PASS** |
| Beats NO_BETWEEN_IDLE (>=+0.03 F1 OR <=-0.05 Brier) | dF1=+0.0210, dBrier=-0.0058 | >=+0.03 F1 OR <=-0.05 Brier | **FAIL** |
| Beats Stateful-Episodic-kNN on S3_Brier & Q_Rout | Brier 0.1749 vs 0.2985; Q_Rout 1.0000 vs 0.0000 | lower Brier & higher Q_Rout | **PASS** |
| NO_PERSIST_RESET==0 & SHUFFLED_STATE==0 | NPR=0.0000, SHUF=0.0000 | 0.000 & 0.000 | **PASS** |

### W2-A1 (`w2_a1_multichain65k.json`) — **PARTIAL** (Per-root (8/8))
> Chains are nested within roots (24 within 8 / 12 within 4); NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=8/8 | n==8 | **PASS** |
| idle_sw==0 (all 4 arms) | idle_sw=0 (32/32 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (9/9 checked) | true | **PASS** |
| INTACT cutB_mean >= 0.1 | 0.1368 ± 0.0644 [0.0351, 0.2054] | >= 0.1 | **PASS** |
| INTACT >= 2.0x NO_IDLE & >= 1.8x SHAM_IDLE | 2.85x NO_IDLE, 2.42x SHAM_IDLE | >= 2.0x / >= 1.8x | **PASS** |
| lesAC_mean <= 0.02 | -0.0933 ± 0.0444 [-0.1495, -0.0412] | <= 0.02 | **PASS** |
| trans_intact >= 80% NO_IDLE | 85.4% | >= 80% | **PASS** |
| Individual chains positive >= 20/24 | 22/24 | >= 20/24 | **PASS** |
| nt_mean > NO_IDLE nt_mean | 0.0455 vs 0.0480 | > NO_IDLE nt | **FAIL** |
| 1hop >= 70% NO_IDLE | 75.6% | >= 70% | **PASS** |

### W2-A2 (`w2_a2_multichain65k_perm.json`) — **PASS** (Per-root (4/4))
> Chains are nested within roots (24 within 8 / 12 within 4); NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=4/4 | n==4 | **PASS** |
| idle_sw==0 (all 4 arms) | idle_sw=0 (16/16 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (5/5 checked) | true | **PASS** |
| INTACT cutB_mean >= 0.09 | 0.1274 ± 0.0602 [0.0614, 0.2051] | >= 0.09 | **PASS** |
| INTACT >= 1.8x NO_IDLE & >= 1.8x SHAM_IDLE | 2.66x NO_IDLE, 3.83x SHAM_IDLE | >= 1.8x / >= 1.8x | **PASS** |
| lesAC_mean <= 0.02 | -0.0939 ± 0.0407 [-0.1412, -0.0553] | <= 0.02 | **PASS** |
| trans_intact >= 80% NO_IDLE | 86.3% | >= 80% | **PASS** |
| Individual chains positive >= 10/12 | 10/12 | >= 10/12 | **PASS** |

### W2-B1 (`w2_b1_65k_part1.json`) — **PASS** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit (aggregate arms) | finite_audit=True (3/3 checked) | true | **PASS** |
| Endo util_per_1k_sw > Uniform & Argmax | 0.3053 vs Unif=0.1942, Argmax=0.1797 | > Uniform & > Argmax | **PASS** |
| Endo NoisyTV < UniformRandom | 0.2332 vs 0.2406 | < UniformRandom | **PASS** |
| Endo p1_recall >= UniformRandom | 0.5304 vs 0.3760 | >= UniformRandom | **PASS** |

### W2-B2 (`w2_b2_65k_causal.json`) — **PARTIAL** (Per-root (8/8))

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=8/8 | n==8 | **PASS** |
| finite_audit (top & all arms) | finite_audit=True (33/33 checked) | true | **PASS** |
| SHAM_ZEROED Early900 (P0-P1) < 0 | -0.1343 ± 0.1530 [-0.3400, 0.0667] | < 0 | **PASS** |
| WE_ONLY_SWAP Early900 (P0-P1) > 0 | -0.0310 ± 0.2405 [-0.4556, 0.2744] (4/8 >0) | > 0 | **FAIL** |
| Pure weight-swap swing >= +0.15 | +0.1033 | >= +0.15 | **FAIL** |
| FAST_ONLY_SWAP does NOT reverse (< 0) | -0.1056 ± 0.2458 [-0.3656, 0.3222] | < 0 | **PASS** |

### W2-B3 (`w2_b3_65k_expc.json`) — **PASS** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit (aggregate arms) | finite_audit=True (2/2 checked) | true | **PASS** |
| Endo p3_recall >= UniformRandom | 0.3641 vs 0.2577 | >= UniformRandom | **PASS** |
| Endo p3_recall >= +15% rel adv | +41.3% | >= +15% | **PASS** |
| P3 is #1 sensory port post-3200 & Rest >= 0.30 | P3=0.1779 (max_sens=0.1779), Rest=0.3620 | P3 #1 & Rest >= 0.30 | **PASS** |

### W2-C (`w2_c_late_naming.json`) — **PASS** (Per-root (8/8))
> CAVEAT: Direct C_to_T drops 1.0000 (NO_IDLE) -> 0.6424 (INTACT_IDLE), min root 106104=0.1389; 3-way forced-choice probe.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count | n=8/8 | n==8 | **PASS** |
| idle_sw==0 (summary & 8/8 roots) | sum=0; idle_sw=0 (8/8 checked) | 0 | **PASS** |
| finite_audit==true (summary & 8/8 roots) | finite_audit=True (9/9 checked) | true | **PASS** |
| INTACT Img_A'->Txt_C' >= 0.90 | 0.9931 ± 0.0129 [0.9722, 1.0000] | >= 0.90 | **PASS** |
| INTACT > NO_IDLE (>=+3pp) & > SHAM (>=+3pp) | +5.90pp vs NO (0.9340 ± 0.0711 [0.8056, 1.0000]), +5.90pp vs SHAM | >= +3 pp | **PASS** |
| WEIGHT_TRANSPLANT >= 0.90 & within 0.05 | 0.9931 ± 0.0129 [0.9722, 1.0000] | >= 0.90 & |diff|<=0.05 | **PASS** |
| NO_PRELING <=0.45, SCRAMBLED <=0.45, FAST <=0.50 (+40pp) | NP=0.3299, SCR=0.3333, FAST=0.3194 | <=0.45/0.45/0.50 & +40pp | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_IDLE A_to_T`: `0.9931 ± 0.0129 [0.9722, 1.0000]`
- `INTACT_IDLE C_to_T`: `0.6424 ± 0.2703 [0.1389, 0.9722]`

### W2-D (`w2_d_s4_65k.json`) — **PARTIAL** (Per-root (8/8))
> CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 | idle_sw=0 (1/1 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (1/1 checked) | true | **PASS** |
| M1_MANIPULATED_CONTROL root count | n=8/8 | n==8 | **PASS** |
| M1 1-hop B_All & B_D2 >= 0.95 | B_All=0.9965, B_D2=1.0000 | >= 0.95 | **PASS** |
| M1 INTACT A_All >= 0.7 | 0.7118 ± 0.1302 [0.5278, 0.8889] | >= 0.7 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +30.9pp / +28.5pp / +7.6pp | >=20 / >=15 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.7118 vs 0.3333 (+37.8pp) | >= +25 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6285, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2_QWEN3_UNFILTERED root count | n=8/8 | n==8 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.95 | B_All=0.9479, B_D2=1.0000 | >= 0.95 | **FAIL** |
| M2 INTACT A_All >= 0.7 | 0.7604 ± 0.1506 [0.5556, 0.9167] | >= 0.7 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +26.4pp / +20.8pp / +5.9pp | >=20 / >=15 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.7604 vs 0.3924 (+36.8pp) | >= +25 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6910, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W2-E (`w2_e_s6_text.json`) — **NUMERIC_PASS (AUDIT NOT VERIFIED)** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> finite_audit absent (NOT VERIFIED); CAVEAT: INTACT vs NO_BETWEEN_IDLE Brier 0.2569 vs 0.2569; Online-Linear-Replay F1=0.9156, C3=0.7396 (vs INTACT 0.4896).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 (all conditions) | idle_sw=0 (8/8 checked) | 0 | **PASS** |
| PermEnf==1.000 (all conditions) | perm_enf=1 (8/8 checked) | 1.000 | **PASS** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in top, INTACT_S6_TEXT, SHAM_BETWEEN_IDLE (+6 more)) | true | **NOT VERIFIED** |
| INTACT S3_F1>=0.80, S3_Brier<=0.30, Q_Rout>=0.75, Q_Haz<=0.05 | F1=0.8635, Brier=0.2569, QR=0.8333, QH=0.0035 | >=0.80, <=0.30, >=0.75, <=0.05 | **PASS** |
| INTACT C1_Ret>=0.90, C2_Rev>=0.80 | C1=1.0000, C2=0.9167 | >=0.90, >=0.80 | **PASS** |
| Beats kNN (Brier<=-0.10, Q_Rout>=+0.50) & OLR (Brier<=-0.10) | dBrier_kNN=-0.1822, dQR_kNN=+0.8333, dBrier_OLR=-0.2071 | <=-0.10, >=+0.50, <=-0.10 | **PASS** |
| NO_PERSIST==0, SHUFFLED<=0.05, FREEZE<=0.50 | NPR=0.0000, SHUF=0.0000, FRZ=0.4554 | 0, <=0.05, <=0.50 | **PASS** |

### W2-F (`w2_f_s6_cross_session.json + w2_f_qwen.json`) — **NUMERIC_PASS (AUDIT NOT VERIFIED)** (Aggregate-only (seeds=8; per_seed absent — per-root NOT VERIFIED))
> finite_audit absent (NOT VERIFIED); CAVEAT: oracle-conditioned r==0/3 mask; Stateful-kNN receives B->C only (no A->B); SHAM/NO_IDLE F1=0.9722 (dBrier=-0.0040); w2_f_qwen summary-only.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 (all conditions) | idle_sw=0 (7/7 checked) | 0 | **PASS** |
| PermEnf==1.000 (all conditions) | perm_enf=1 (7/7 checked) | 1.000 | **PASS** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in top, INTACT_S6_CONTINUUM, SHAM_BETWEEN_IDLE (+5 more)) | true | **NOT VERIFIED** |
| INTACT S3_F1>=0.90, A_F1>=0.85, S3_Brier<=0.15, Q_Rout>=0.95, FA_A2<=0.10, A3_Acq>=0.90 | F1=0.9722, A_F1=1.0000, Brier=0.0381, QR=1.0000, FA=0.0000, A3=1.0000 | all >=/<= floors | **PASS** |
| Beats kNN on A_F1 (>=+0.50) & S3_Brier (<=-0.30) | dA_F1=+0.9339, dBrier=-0.4661 | >=+0.50, <=-0.30 | **PASS** |
| NO_PERSIST==0, SHUFFLED==0, FREEZE A_F1<=0.10 | NPR=0.0000, SHUF=0.0000, FRZ_A=0.0000 | 0, 0, <=0.10 | **PASS** |
| Qwen3-0.6B haz_gt_match >= 0.70 vs SHUFFLED <= 0.05 | INT=0.9167, SHUF=0.0000 | >=0.70 vs <=0.05 | **PASS** |

### W2-G (`w2_g_unified_g2_16k.json`) — **PARTIAL** (Aggregate-only (per_seed absent — per-root NOT VERIFIED))
> HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); G2 remains OPEN.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| rest_sw==0 (all arms) | rest_sw=0 (5/5 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (1/1 checked) | true | **PASS** |
| INTACT_UNIFIED cutB >= +0.18 | -0.0794 | >= +0.18 | **FAIL** |
| Beats NO_IDLE(+0.15), SHAM(+0.08), UNIF(+0.20), ARGMAX(+0.15) | NO=+0.0554, SHAM=+0.2759, UNIF=-0.1012, ARGM=+0.0844 | exceed all 4 floors | **FAIL** |
| Direct A->C lesion lesAC <= 0.08 | -0.1255 | <= 0.08 | **PASS** |
| Uncut trans >= 90% NO_IDLE (or >= 0.25) | 0.0968 vs NO_IDLE=0.4949 | >= 90% or >= 0.25 | **FAIL** |

### W2-H (`w2_h_metal_262k.json`) — **PASS** (Per-root (4/4))
> NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0; Metal GPU backend.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all 4 arms) | INT=4/4, NO=4/4, SHAM=4/4, total_rows=16/16 | 4/4 per arm | **PASS** |
| idle_sw==0 (all 16 rows) | idle_sw=0 (16/16 checked) | 0 | **PASS** |
| finite_audit==true (all 16 rows) | finite_audit=True (16/16 checked) | true | **PASS** |
| INTACT cutB >= +0.25 (4/4 positive) | 0.3927 ± 0.0819 [0.3068, 0.4795] (4/4 >0) | >= +0.25 & 4/4 | **PASS** |
| INTACT >= 1.8x NO_IDLE & >= 2.0x SHAM_IDLE | 2.52x NO_IDLE, 3.75x SHAM_IDLE | >= 1.8x / >= 2.0x | **PASS** |
| Direct A->C lesion lesAC <= 0.02 | -0.0478 ± 0.0438 [-0.1132, -0.0206] | <= 0.02 | **PASS** |
| INTACT nt >= +0.10 (> NO_IDLE & > SHAM_IDLE) | 0.2196 ± 0.0862 [0.1178, 0.3232] vs NO=-0.0251, SHAM=-0.0298 | >=+0.10 & >NO & >SHAM | **PASS** |
| INTACT wF < SHAM_IDLE wF | 0.0048 vs 0.0072 | < SHAM_IDLE wF | **PASS** |
| Uncut trans >= 65% & 1hop >= 60% of NO_IDLE | trans=87.8%, 1hop=83.0% | >=65% / >=60% | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_IDLE cutB`: `0.3927 ± 0.0819 [0.3068, 0.4795]`
- `NO_IDLE cutB`: `0.1557 ± 0.0094 [0.1462, 0.1667]`
- `SHAM_IDLE cutB`: `0.1048 ± 0.0039 [0.1000, 0.1088]`
- `INTACT_IDLE lesAC`: `-0.0478 ± 0.0438 [-0.1132, -0.0206]`
- `INTACT_IDLE nt`: `0.2196 ± 0.0862 [0.1178, 0.3232]`

### W3-A (`w3_a_continuum1_8k.json`) — **PARTIAL** (Per-root (8/8))
> N=8192, wall=833.0s. GTA baseline: 1hop=0.9868, cutB=+0.0000, sil_rec=0.00.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=8/8, counts=[8] | all == 8 | **PASS** |
| idle_sw==0 | idle_sw=0 (81/81 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (81/81 checked) | true | **PASS** |
| Freeze commit_sha | b92dc7e | b92dc7e | **PASS** |
| Preservation: 1hop>=80% & C2T>=75% of NO_IDLE_LITERAL | 1hop=101.9%, C2T=101.6% | >=80% / >=75% | **PASS** |
| INTACT cutB >= +0.08 (>=2x NO_IDLE, >SHAM, >FRZ_SIL) | +0.0497 (7/8>0) vs NO=+0.0160, SH=+0.0147, FS=+0.0145 | >=0.08 & beats all 3 | **FAIL** |
| Direct A1->C1 lesion lesAC <= 0.03 | +0.0296 | <= 0.03 | **PASS** |
| Unsolicited silent rec >= 0.750 & WT >= 0.625 | INT=0.7500 (prec=0.4640), WT=0.8750 (prec=0.5115) | >=0.750 / >=0.625 | **FAIL** |
| ROUTINE_QUIET >= 0.875 | 1.0000 | >=0.875 | **PASS** |
| Negative/causal controls collapsed | NO=0.00, EL=0.00, SH=0.00, FA=0.00, SHUF=0.00 | NO=0, EL/SH<=floor, FA/SHUF<=floor | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT one_hop`: `0.5614 ± 0.0358 [0.5177, 0.6147]`
- `INTACT c_to_t`: `0.6892 ± 0.0736 [0.5663, 0.7550]`
- `INTACT cut_b`: `0.0497 ± 0.0599 [-0.0005, 0.1874]`
- `INTACT silent_rec`: `0.7500 ± 0.4629 [0.0000, 1.0000]`
- `WEIGHT_TRANSPLANT cut_b`: `0.1190 ± 0.1222 [0.0114, 0.3679]`

### W3-B (`w3_b_continuum1_cuda16k.json`) — **PARTIAL** (Per-root (8/8))
> N=16384, wall=902.8s.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=8/8, counts=[8] | all == 8 | **PASS** |
| idle_sw==0 | idle_sw=0 (81/81 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (81/81 checked) | true | **PASS** |
| Freeze commit_sha | b92dc7e | b92dc7e | **PASS** |
| Preservation: 1hop>=80% & C2T>=75% of NO_IDLE_LITERAL | 1hop=114.8%, C2T=112.0% | >=80% / >=75% | **PASS** |
| INTACT cutB >= +0.07 (>=2x NO_IDLE, >SHAM, >FRZ_SIL) | +0.0451 (8/8>0) vs NO=+0.0216, SH=+0.0614, FS=+0.0625 | >=0.07 & beats all 3 | **FAIL** |
| Direct A1->C1 lesion lesAC <= 0.03 | +0.0013 | <= 0.03 | **PASS** |
| Unsolicited silent rec >= 0.625 & WT >= 0.625 | INT=0.7500 (prec=0.4542), WT=0.8750 (prec=0.6324) | >=0.625 / >=0.625 | **PASS** |
| ROUTINE_QUIET >= 0.875 | 1.0000 | >=0.875 | **PASS** |
| Negative/causal controls collapsed | NO=0.00, EL=0.00, SH=0.00, FA=0.00, SHUF=0.00 | NO=0, EL/SH<=floor, FA/SHUF<=floor | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT one_hop`: `0.5605 ± 0.0608 [0.4688, 0.6445]`
- `INTACT c_to_t`: `0.6688 ± 0.0933 [0.5330, 0.7689]`
- `INTACT cut_b`: `0.0451 ± 0.0505 [0.0068, 0.1486]`
- `INTACT silent_rec`: `0.7500 ± 0.4629 [0.0000, 1.0000]`
- `WEIGHT_TRANSPLANT cut_b`: `0.0539 ± 0.0566 [0.0019, 0.1711]`

### W3-C (`w3_c_continuum1_cuda65k.json`) — **PARTIAL** (Per-root (4/4))
> N=65536, wall=1520.9s.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=4/4, counts=[4] | all == 4 | **PASS** |
| idle_sw==0 | idle_sw=0 (45/45 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (45/45 checked) | true | **PASS** |
| Freeze commit_sha | b92dc7e | b92dc7e | **PASS** |
| Preservation: 1hop>=80% & C2T>=75% of NO_IDLE_LITERAL | 1hop=135.6%, C2T=118.2% | >=80% / >=75% | **PASS** |
| INTACT cutB >= +0.07 (>=2x NO_IDLE, >SHAM, >FRZ_SIL) | +0.0146 (3/4>0) vs NO=+0.0129, SH=+0.0120, FS=+0.0135 | >=0.07 & beats all 3 | **FAIL** |
| Direct A1->C1 lesion lesAC <= 0.03 | -0.0014 | <= 0.03 | **PASS** |
| Unsolicited silent rec >= 0.750 & WT >= 0.625 | INT=0.5000 (prec=0.4167), WT=0.7500 (prec=0.6988) | >=0.750 / >=0.625 | **FAIL** |
| ROUTINE_QUIET >= 0.750 | 1.0000 | >=0.750 | **PASS** |
| Negative/causal controls collapsed | NO=0.00, EL=0.00, SH=0.00, FA=0.00, SHUF=0.00 | NO=0, EL/SH<=floor, FA/SHUF<=floor | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT one_hop`: `0.5828 ± 0.0403 [0.5540, 0.6410]`
- `INTACT c_to_t`: `0.7270 ± 0.0352 [0.6827, 0.7670]`
- `INTACT cut_b`: `0.0146 ± 0.0192 [-0.0084, 0.0374]`
- `INTACT silent_rec`: `0.5000 ± 0.5774 [0.0000, 1.0000]`
- `WEIGHT_TRANSPLANT cut_b`: `-0.0001 ± 0.0752 [-0.0858, 0.0911]`

### W3-D (`w3_d_continuum_alt_4k.json`) — **PARTIAL** (Per-root (8/8))
> CONFOUND DISCLOSED: S1 NO_IDLE_LITERAL (+0.1609) & ELAPSED_PASSIVE (+0.3386) chain A->C online; S2 SHAM/FRZ_SIL tie INTACT F1 (0.4424).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Freeze commit_sha | b92dc7e | b92dc7e | **PASS** |
| Root count (all arms) | min=8/8, counts=[8] | all == 8 | **PASS** |
| idle_sw==0 | NOT VERIFIED (missing `idle_sw` in Graph-Transition-Agent[106201], Graph-Transition-Agent[106202], Graph-Transition-Agent[106203] (+13 more)) | 0 | **NOT VERIFIED** |
| finite_audit==true | NOT VERIFIED (missing `finite_audit` in Graph-Transition-Agent[106201], Graph-Transition-Agent[106202], Graph-Transition-Agent[106203] (+13 more)) | true | **NOT VERIFIED** |
| Root count (all arms) | min=8/8, counts=[8] | all == 8 | **PASS** |
| idle_sw==0 | idle_sw=0 (72/72 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (72/72 checked) | true | **PASS** |
| S1 INTACT_ALT cutB >= +0.12 & >=2x SHAM & >UNIF/ARGM | +0.2035 (7/8>0) vs SH=+0.0075, UN=-0.0458, AR=-0.0096 | >=+0.12 & >=2x SHAM | **PASS** |
| S1 lesAC <= 0.04, WT >= +0.12, FRZ <= 0.02 | lesAC=+0.0155, WT=+0.2044, FRZ=+0.0000 | <=0.04, >=0.12, <=0.02 | **PASS** |
| S2 INTACT_ALT F1>=0.45, Q_Rout>=0.65, WT F1>=0.45 | F1=0.4424, Q_R=0.6406, WT_F1=0.3827 | >=0.45, >=0.65, >=0.45 | **FAIL** |
| S2 FRZ_ALL, SHUF_READ, SHUF_WTS <= 0.05 | FA=0.0000, SR=0.0000, SW=0.0000 | all <= 0.05 | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `S1 INTACT_ALT cut_b`: `0.2035 ± 0.1530 [-0.0357, 0.3843]`
- `S2 INTACT_ALT f1_hazard`: `0.4424 ± 0.3372 [0.0000, 0.8571]`

### W3-E (Persist) (`w3_e_continuum1_persist.json`) — **PASS** (Per-root (4/4 discovery 6001..6004))
> Epoch 2 discovery probe (6001..6004): bit-exact mid-silence checkpoint/resume.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=4/4, counts=[4] | all == 4 | **PASS** |
| idle_sw==0 | idle_sw=0 (30/30 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (30/30 checked) | true | **PASS** |
| BITEXACT_RESUME_600 max_abs_diff == 0.0 | 0.00e+00 | 0.0 | **PASS** |
| FULL_STATE & WEIGHT_ONLY resume sil_rec == 1.0 vs COLD == 0.0 | FS=1.00 (prec=0.83), WO=1.00, COLD=0.00 | 1.0 / 1.0 vs 0.0 | **PASS** |

### W3-F (Qwen Expr) (`w3_f_continuum1_qwen_expression.json`) — **PASS** (Aggregate + 12 samples (discovery 6001..6004; no per_seed))
> Model Qwen/Qwen3-0.6B; deterministic formatter (1.0000) vs Qwen3-0.6B (0.9375) on sampled silent realizations.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Read-only audit (sensory_writes==0, feedback==false) | sw=0, fb=False | 0 & false | **PASS** |
| INTACT det & Qwen fidelity >= 0.90 (gt_match >= 0.75) | det=1.0000, qwen=0.9375, gt=0.8125 | >=0.90 & >=0.75 | **PASS** |
| ROUTINE_QUIET & SHUFFLED_READOUT false_alarm == 0.0 | RQ_fa=0.0000, SHUF_fa=0.0000 | 0.0 & 0.0 | **PASS** |

### W3-G (C1 Lifelong) (`w3_g_continuum1_lifelong_disc.json`) — **PARTIAL** (Per-root (4/4 discovery 6001..6004))
> HONEST PROACTIVE-INTERFERENCE FINDING: PE_RECONSOL cuts S2 rev interference by 45% (-0.0985 -> -0.0545, 2/4>0) while preserving A2->C2 (+0.0161).

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=4/4, counts=[4] | all == 4 | **PASS** |
| idle_sw==0 | idle_sw=0 (40/40 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (40/40 checked) | true | **PASS** |
| S1 consolidation (PE_RECONSOL s1_cutb_old > 0 & rec == 1.0) | cutB=+0.1116, rec=1.00 | >0 & 1.0 | **PASS** |
| S2 revision (honest PI probe: PE_RECONSOL reduces interference vs LEAK0) | RECON s2_rev=-0.0545 vs LEAK0=-0.0985; a2c2=+0.0161 | report revision | **FAIL** |
| ROUTINE_QUIET==1.0 & SHUFFLED_READOUT==0.0 | RQ=1.00, SHUF=0.00 | 1.0 & 0.0 | **PASS** |

### W3-H (ALT Lifelong) (`w3_h_continuum_alt_lifelong_disc.json`) — **PASS** (Per-root (4/4 discovery 6001..6004))
> Arm-level idle_sw/finite_audit verified (absent in per_seed entries); S1 Domain 1 cB1_old=-0.1401 (didn't consolidate in S1), S2 revises +0.0890 & preserves cB2=+0.1519.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Root count (all arms) | min=4/4, counts=[4] | all == 4 | **PASS** |
| idle_sw==0 | idle_sw=0 (6/6 checked) | 0 | **PASS** |
| finite_audit==true | finite_audit=True (6/6 checked) | true | **PASS** |
| S2 revision cB1_new > cB1_old & sil_new >= 0.75 | cB1_new=+0.0890, cB1_old=-0.0294, sil_new=0.75 | > cB1_old & >=0.75 | **PASS** |
| S2 preservation cB2_s2 >= cB2_s1 (> 0) | cB2: +0.0923 -> +0.1519 | preserved > 0 | **PASS** |
| SHUFFLED_READOUT sil_new == 0.0 | 0.00 | 0.0 | **PASS** |

## 2b. Mandatory Methodological & Scientific Caveats (PI Review Reconciliation)

- **W2-C Direct `C_to_T` Drop:** `C_to_T` drops from `1.0000` (`NO_IDLE`) to `0.6424` (`INTACT_IDLE`), with root `106104` at `0.1389`; late-naming gain (`A_to_T` `0.9931` vs `0.9340`) exhibits a direct-association retention tradeoff. Probes use a 3-way forced-choice task over preselected target/distractor patterns.
- **W1-C1 `text_bge_small` Underperforms `NO_IDLE`:** `INTACT_IDLE` 2-hop `0.6250` < `NO_IDLE` `0.7604` (and 1-hop `0.7031` < `0.7726`); `W1-C1` numeric pass reflects meeting the `>=0.50` floor, not beating `NO_IDLE` on text.
- **W2-E `INTACT` vs `NO_BETWEEN_IDLE` & `Online-Linear-Replay`:** `INTACT_S6_TEXT` Brier `0.2569` vs `NO_BETWEEN_IDLE` `0.2569` (no Brier advantage; F1 `0.8635` vs `0.8614`); `Online-Linear-Replay` achieves higher `S3_F1` (`0.9156`) and higher `C3_Acq` (`0.7396` vs `0.4896`).
- **W2-F Oracle-Conditioned Mask & Unequal Baseline Disclosure:** Test evaluation applies an oracle-conditioned `r==0/3` mask on `B12` despite the `'unmasked'` spec title (diagnostic, not deployment); `test_pool` is reused across S2/S3; `Stateful-Episodic-kNN` receives `B->C` labels without `A->B` episodes in `run_s2` (unequal information disclosure); `SHAM_BETWEEN_IDLE` and `NO_BETWEEN_IDLE` match `INTACT` F1 (`0.9722`) with only a `-0.0040` Brier delta.
- **W1-A / W2-H `NO_IDLE` Control Semantics:** `NO_IDLE` executes `t_idle` simulation steps with `FREEZE_PLAST` and `enable_endo=0` (see `so06_cuda_thought_endo.cu` / `so06_metal_thought_endo.mm`), not literal 0 elapsed steps; `SHAM_IDLE` disables recurrent coupling and alters drive scale.
- **Telemetry Coverage Scope:** Base SO-06 telemetry captured `320` samples over `433.4 min` (`2026-12-07T09:48:53.556957+00:00` to `2026-12-07T17:02:15.181561+00:00`), which is partial relative to the full ~5h40m base campaign duration (plus any subsequent extension telemetry).

## 3. 3-Node Telemetry & Lease Ledger Summary

- **Telemetry Samples:** `320` (`2026-12-07T09:48:53.556957+00:00` to `2026-12-07T17:02:15.181561+00:00`, span `433.4 min`)
- **Lease Ledger Events:** `236`

| Node | Lease Duty Cycle | Mean / Peak Utilization | Thermals / Power / Load | Ledger Releases (OK/Total, Sec) |
| :--- | :---: | :--- | :--- | :--- |
| `m5_heavy` (M5 Pro) | 49.4% | `so06_cpu`: 302.2% / 1789.3% | `load1`: 4.92 / 20.13 | 32/33 (9816.4s) |
| `gamian_cuda` (RTX 4050) | 8.1% | `gpu_util`: 48.1% / 99.0%, VRAM peak 1393 MiB | Temp 58.2°C / 75.0°C, Power 44.1W / 82.5W | 45/50 (1639.0s) |
| `lenobox_cpu` (Ryzen 5 PRO) | 53.4% | `so06_cpu`: 294.7% / 1203.1% | `load1`: 11.10 / 77.07 | 31/32 (8856.4s) |
