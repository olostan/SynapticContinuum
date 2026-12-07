# SO-06 Programmatic Verification Tables & Telemetry Summary

- **Generated (UTC):** `2026-12-07T13:52:15Z`
- **Generator:** `so06_analyze.py` (reads raw sealed JSONs directly; no hardcoded numbers)
- **Freeze Integrity (`git diff c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1..HEAD`):** 77 SO-06 files added/changed, **0** frozen SO-01..SO-05 files touched, **0** files > 1 MiB under `runs/so06_*`.

## 1. Suite Verdict Summary

| Suite | File(s) | Verdict | Passed / Total Checks | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **W1-A1** | `w1_a1_16k.json` | **PASS** | 6/6 |  |
| **W1-A2** | `w1_a2_perm.json` | **PASS** | 6/6 |  |
| **W1-A3** | `w1_a3_65k.json` | **PASS** | 6/6 |  |
| **W1-B1** | `w1_b1_65k_part1.json` | **PASS** | 3/3 | No per_seed array in JSON (aggregated means only) |
| **W1-B2** | `w1_b2_65k_causal.json` | **PARTIAL** | 4/5 |  |
| **W1-B3** | `w1_b3_65k_expc.json` | **PARTIAL** | 2/3 | No per_seed array in JSON (aggregated means only) |
| **W1-C1** | `w1_c1_default.json` | **PASS** | 5/5 |  |
| **W1-C2** | `w1_c2_permrev_noisy.json` | **PASS** | 2/2 |  |
| **W1-D1** | `w1_d1_8k.json` | **PASS** | 10/10 |  |
| **W1-D2** | `w1_d2_16k.json` | **PASS** | 10/10 |  |
| **W1-E1** | `w1_e1_s5.json + w1_e1_qwen.json` | **PASS** | 8/8 | w1_e1_s5.json has aggregated means only (no per_seed) |
| **W1-E2** | `w1_e2_s6.json` | **PARTIAL** | 4/5 | w1_e2_s6.json has aggregated means only (no per_seed) |
| **W2-A1** | `w2_a1_multichain65k.json` | **PARTIAL** | 7/8 |  |
| **W2-A2** | `w2_a2_multichain65k_perm.json` | **PASS** | 6/6 |  |
| **W2-B1** | `w2_b1_65k_part1.json` | **PASS** | 4/4 | No per_seed array in JSON (aggregated means only) |
| **W2-B2** | `w2_b2_65k_causal.json` | **PARTIAL** | 3/5 |  |
| **W2-B3** | `w2_b3_65k_expc.json` | **PASS** | 4/4 | No per_seed array in JSON (aggregated means only) |
| **W2-C** | `w2_c_late_naming.json` | **PASS** | 5/5 |  |
| **W2-D** | `w2_d_s4_65k.json` | **PARTIAL** | 10/11 |  |
| **W2-E** | `w2_e_s6_text.json` | **PASS** | 5/5 | w2_e_s6_text.json has aggregated means only (no per_seed) |
| **W2-F** | `w2_f_s6_cross_session.json + w2_f_qwen.json` | **PASS** | 5/5 | w2_f_s6_cross_session.json has aggregated means only (no per_seed) |
| **W2-G** | `w2_g_unified_g2_16k.json` | **PARTIAL** | 2/5 | HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); aggregated means only |
| **W2-H** | `w2_h_metal_262k.json` | **PASS** | 7/7 |  |

## 2. Per-Suite Floor Verification Details

### W1-A1 (`w1_a1_16k.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw & finite_audit | idle_sw=0, finite=True, n=8/8 | idle_sw==0, finite==true | **PASS** |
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

### W1-A2 (`w1_a2_perm.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw & finite_audit | idle_sw=0, finite=True, n=4/4 | idle_sw==0, finite==true | **PASS** |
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

### W1-A3 (`w1_a3_65k.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw & finite_audit | idle_sw=0, finite=True, n=4/4 | idle_sw==0, finite==true | **PASS** |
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

### W1-B1 (`w1_b1_65k_part1.json`) — **PASS**
> No per_seed array in JSON (aggregated means only)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| Endo util_per_1k_sw > Uniform & Argmax | 0.3151 vs Unif=0.2145, Argmax=0.1743 | > Uniform & > Argmax | **PASS** |
| Endo NoisyTV < UniformRandom | 0.1037 vs 0.2506 | < UniformRandom | **PASS** |

### W1-B2 (`w1_b2_65k_causal.json`) — **PARTIAL**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| SHAM_ZEROED Early900 (P0-P1) < 0 | -0.0372 ± 0.1289 [-0.2722, 0.1367] | < 0 | **PASS** |
| WE_ONLY_SWAP Early900 (P0-P1) > 0 | 0.0424 ± 0.0931 [-0.0700, 0.1656] (4/8 >0) | > 0 | **PASS** |
| Pure weight-swap swing >= +0.15 | +0.0796 | >= +0.15 | **FAIL** |
| FAST_ONLY_SWAP does NOT reverse (< 0) | -0.1174 ± 0.1209 [-0.3356, -0.0011] | < 0 | **PASS** |

### W1-B3 (`w1_b3_65k_expc.json`) — **PARTIAL**
> No per_seed array in JSON (aggregated means only)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| Endo p3_recall >= UniformRandom | 0.2655 vs 0.4338 | >= UniformRandom | **FAIL** |
| Endo Rest >= 0.40 | 0.6886 | >= 0.40 | **PASS** |

### W1-C1 (`w1_c1_default.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| total_idle_sw==0 & finite_audit | idle_sw=(0,0), finite=True | 0 & true | **PASS** |
| text_bge_small INTACT 2hop >= 0.50 | 0.6250 | >= 0.50 | **PASS** |
| vision_clip INTACT 2hop >= 0.85 | 1.0000 | >= 0.85 | **PASS** |
| vision WEIGHT_TRANSPLANT parity & >= +0.20 vs FAST/SCRAMBLED | WT=1.0000, FAST=0.3576, SCR=0.3125 | |WT-INT|<=0.05 & >=+0.20 | **PASS** |
| vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= 6/8 | 6/8 roots (WE_mean=-0.0348, SHAM_mean=0.0504) | >= 6/8 | **PASS** |

### W1-C2 (`w1_c2_permrev_noisy.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| total_idle_sw==0 & finite_audit | idle_sw=(0,0), finite=True | 0 & true | **PASS** |
| vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= 3/4 | 3/4 roots (WE_mean=-0.0224, SHAM_mean=0.0572) | >= 3/4 | **PASS** |

### W1-D1 (`w1_d1_8k.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| M1 1-hop B_All & B_D2 >= 0.9 | B_All=0.9896, B_D2=1.0000 | >= 0.9 | **PASS** |
| M1 INTACT A_All >= 0.65 | 0.7604 ± 0.1400 [0.6111, 0.9722] | >= 0.65 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +38.5pp / +37.2pp / +17.4pp | >=12 / >=10 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.7604 vs 0.3542 (+40.6pp) | >= +20 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6979, FRZ=0.3299 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.9 | B_All=0.9514, B_D2=1.0000 | >= 0.9 | **PASS** |
| M2 INTACT A_All >= 0.65 | 0.6910 ± 0.1663 [0.5278, 0.9167] | >= 0.65 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +34.4pp / +31.9pp / +18.8pp | >=12 / >=10 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.6910 vs 0.4271 (+26.4pp) | >= +20 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6007, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W1-D2 (`w1_d2_16k.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| M1 1-hop B_All & B_D2 >= 0.9 | B_All=1.0000, B_D2=1.0000 | >= 0.9 | **PASS** |
| M1 INTACT A_All >= 0.65 | 0.8125 ± 0.1777 [0.5556, 0.9444] | >= 0.65 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +40.3pp / +36.1pp / +14.6pp | >=12 / >=10 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.8125 vs 0.3333 (+47.9pp) | >= +20 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.7778, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.9 | B_All=0.9931, B_D2=1.0000 | >= 0.9 | **PASS** |
| M2 INTACT A_All >= 0.65 | 0.7569 ± 0.2058 [0.5278, 0.9444] | >= 0.65 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +31.9pp / +27.8pp / +14.6pp | >=12 / >=10 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.7569 vs 0.3958 (+36.1pp) | >= +20 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.7222, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W1-E1 (`w1_e1_s5.json + w1_e1_qwen.json`) — **PASS**
> w1_e1_s5.json has aggregated means only (no per_seed)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| INTACT F1_P2 >= 0.65 | 0.7007 | >= 0.65 | **PASS** |
| F1_P2 - FREEZE_PLAST >= +0.05 | +0.1131 | >= +0.05 | **PASS** |
| Brier_P2 <= FREEZE_PLAST - 0.05 | 0.4731 vs 0.5909 (-0.1178) | <= -0.05 | **PASS** |
| C3_P2 >= 0.55 (vs 0.00 FRZ/OL) | INT=0.7174, FRZ=0.0000, OL=0.0000 | >= 0.55 vs 0.00 | **PASS** |
| DECODER_ALONE & SHUFFLED_STATE F1 <= 0.05 | DEC=0.0000, SHUF=0.0000 | <= 0.05 | **PASS** |
| WEIGHT_TRANSPLANT matches INTACT (<=0.03) | |0.7007 - 0.7007| = 0.0000 | <= 0.03 | **PASS** |
| PermEnf == 1.000 | 1.0000 | 1.000 | **PASS** |
| Qwen3-0.6B haz_gt_match >= 0.50 vs 0.00 | INT=0.5417, DEC=0.0000, SHUF=0.0000 | >= 0.50 vs 0.00 | **PASS** |

### W1-E2 (`w1_e2_s6.json`) — **PARTIAL**
> w1_e2_s6.json has aggregated means only (no per_seed)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 & PermEnf==1.000 | IdleSW=0, PermEnf=1 | 0 & 1.000 | **PASS** |
| INTACT S3_F1 >= 0.85 | 0.9181 | >= 0.85 | **PASS** |
| Beats NO_BETWEEN_IDLE (>=+0.03 F1 OR <=-0.05 Brier) | dF1=+0.0210, dBrier=-0.0058 | >=+0.03 F1 OR <=-0.05 Brier | **FAIL** |
| Beats Stateful-Episodic-kNN on S3_Brier & Q_Rout | Brier 0.1749 vs 0.2985; Q_Rout 1.0000 vs 0.0000 | lower Brier & higher Q_Rout | **PASS** |
| NO_PERSIST_RESET==0 & SHUFFLED_STATE==0 | NPR=0.0000, SHUF=0.0000 | 0.000 & 0.000 | **PASS** |

### W2-A1 (`w2_a1_multichain65k.json`) — **PARTIAL**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 & finite_audit | idle_sw=0, finite=True | 0 & true | **PASS** |
| INTACT cutB_mean >= 0.1 | 0.1368 ± 0.0644 [0.0351, 0.2054] | >= 0.1 | **PASS** |
| INTACT >= 2.0x NO_IDLE & >= 1.8x SHAM_IDLE | 2.85x NO_IDLE, 2.42x SHAM_IDLE | >= 2.0x / >= 1.8x | **PASS** |
| lesAC_mean <= 0.02 | -0.0933 ± 0.0444 [-0.1495, -0.0412] | <= 0.02 | **PASS** |
| trans_intact >= 80% NO_IDLE | 85.4% | >= 80% | **PASS** |
| Individual chains positive >= 20/24 | 22/24 | >= 20/24 | **PASS** |
| nt_mean > NO_IDLE nt_mean | 0.0455 vs 0.0480 | > NO_IDLE nt | **FAIL** |
| 1hop >= 70% NO_IDLE | 75.6% | >= 70% | **PASS** |

### W2-A2 (`w2_a2_multichain65k_perm.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 & finite_audit | idle_sw=0, finite=True | 0 & true | **PASS** |
| INTACT cutB_mean >= 0.09 | 0.1274 ± 0.0602 [0.0614, 0.2051] | >= 0.09 | **PASS** |
| INTACT >= 1.8x NO_IDLE & >= 1.8x SHAM_IDLE | 2.66x NO_IDLE, 3.83x SHAM_IDLE | >= 1.8x / >= 1.8x | **PASS** |
| lesAC_mean <= 0.02 | -0.0939 ± 0.0407 [-0.1412, -0.0553] | <= 0.02 | **PASS** |
| trans_intact >= 80% NO_IDLE | 86.3% | >= 80% | **PASS** |
| Individual chains positive >= 10/12 | 10/12 | >= 10/12 | **PASS** |

### W2-B1 (`w2_b1_65k_part1.json`) — **PASS**
> No per_seed array in JSON (aggregated means only)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| Endo util_per_1k_sw > Uniform & Argmax | 0.3053 vs Unif=0.1942, Argmax=0.1797 | > Uniform & > Argmax | **PASS** |
| Endo NoisyTV < UniformRandom | 0.2332 vs 0.2406 | < UniformRandom | **PASS** |
| Endo p1_recall >= UniformRandom | 0.5304 vs 0.3760 | >= UniformRandom | **PASS** |

### W2-B2 (`w2_b2_65k_causal.json`) — **PARTIAL**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| SHAM_ZEROED Early900 (P0-P1) < 0 | -0.1343 ± 0.1530 [-0.3400, 0.0667] | < 0 | **PASS** |
| WE_ONLY_SWAP Early900 (P0-P1) > 0 | -0.0310 ± 0.2405 [-0.4556, 0.2744] (4/8 >0) | > 0 | **FAIL** |
| Pure weight-swap swing >= +0.15 | +0.1033 | >= +0.15 | **FAIL** |
| FAST_ONLY_SWAP does NOT reverse (< 0) | -0.1056 ± 0.2458 [-0.3656, 0.3222] | < 0 | **PASS** |

### W2-B3 (`w2_b3_65k_expc.json`) — **PASS**
> No per_seed array in JSON (aggregated means only)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| finite_audit | True | true | **PASS** |
| Endo p3_recall >= UniformRandom | 0.3641 vs 0.2577 | >= UniformRandom | **PASS** |
| Endo p3_recall >= +15% rel adv | +41.3% | >= +15% | **PASS** |
| P3 is #1 sensory port post-3200 & Rest >= 0.30 | P3=0.1779 (max_sens=0.1779), Rest=0.3620 | P3 #1 & Rest >= 0.30 | **PASS** |

### W2-C (`w2_c_late_naming.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| total_idle_sw==0 & finite_audit (8/8) | idle_sw=0, finite=True, n=8 | 0 & true | **PASS** |
| INTACT Img_A'->Txt_C' >= 0.90 | 0.9931 ± 0.0129 [0.9722, 1.0000] | >= 0.90 | **PASS** |
| INTACT > NO_IDLE (>=+3pp) & > SHAM (>=+3pp) | +5.90pp vs NO (0.9340 ± 0.0711 [0.8056, 1.0000]), +5.90pp vs SHAM | >= +3 pp | **PASS** |
| WEIGHT_TRANSPLANT >= 0.90 & within 0.05 | 0.9931 ± 0.0129 [0.9722, 1.0000] | >= 0.90 & |diff|<=0.05 | **PASS** |
| NO_PRELING <=0.45, SCRAMBLED <=0.45, FAST <=0.50 (+40pp) | NP=0.3299, SCR=0.3333, FAST=0.3194 | <=0.45/0.45/0.50 & +40pp | **PASS** |

### W2-D (`w2_d_s4_65k.json`) — **PARTIAL**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 & finite_audit | idle_sw=0, finite=True | 0 & true | **PASS** |
| M1 1-hop B_All & B_D2 >= 0.95 | B_All=0.9965, B_D2=1.0000 | >= 0.95 | **PASS** |
| M1 INTACT A_All >= 0.7 | 0.7118 ± 0.1302 [0.5278, 0.8889] | >= 0.7 | **PASS** |
| M1 vs NO_IDLE / NOWAVE / SHAM | +30.9pp / +28.5pp / +7.6pp | >=20 / >=15 / >=3 pp | **PASS** |
| M1 vs best CL baseline | 0.7118 vs 0.3333 (+37.8pp) | >= +25 pp | **PASS** |
| M1 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6285, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |
| M2 1-hop B_All & B_D2 >= 0.95 | B_All=0.9479, B_D2=1.0000 | >= 0.95 | **FAIL** |
| M2 INTACT A_All >= 0.7 | 0.7604 ± 0.1506 [0.5556, 0.9167] | >= 0.7 | **PASS** |
| M2 vs NO_IDLE / NOWAVE / SHAM | +26.4pp / +20.8pp / +5.9pp | >=20 / >=15 / >=3 pp | **PASS** |
| M2 vs best CL baseline | 0.7604 vs 0.3924 (+36.8pp) | >= +25 pp | **PASS** |
| M2 WEIGHT_TRANSPLANT & FREEZE_PLAST | WT=0.6910, FRZ=0.3333 | WT>=0.60, FRZ<=0.40 | **PASS** |

### W2-E (`w2_e_s6_text.json`) — **PASS**
> w2_e_s6_text.json has aggregated means only (no per_seed)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 & PermEnf==1.000 | IdleSW=0, PermEnf=1 | 0 & 1.000 | **PASS** |
| INTACT S3_F1>=0.80, S3_Brier<=0.30, Q_Rout>=0.75, Q_Haz<=0.05 | F1=0.8635, Brier=0.2569, QR=0.8333, QH=0.0035 | >=0.80, <=0.30, >=0.75, <=0.05 | **PASS** |
| INTACT C1_Ret>=0.90, C2_Rev>=0.80 | C1=1.0000, C2=0.9167 | >=0.90, >=0.80 | **PASS** |
| Beats kNN (Brier<=-0.10, Q_Rout>=+0.50) & OLR (Brier<=-0.10) | dBrier_kNN=-0.1822, dQR_kNN=+0.8333, dBrier_OLR=-0.2071 | <=-0.10, >=+0.50, <=-0.10 | **PASS** |
| NO_PERSIST==0, SHUFFLED<=0.05, FREEZE<=0.50 | NPR=0.0000, SHUF=0.0000, FRZ=0.4554 | 0, <=0.05, <=0.50 | **PASS** |

### W2-F (`w2_f_s6_cross_session.json + w2_f_qwen.json`) — **PASS**
> w2_f_s6_cross_session.json has aggregated means only (no per_seed)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| IdleSW==0 & PermEnf==1.000 | IdleSW=0, PermEnf=1 | 0 & 1.000 | **PASS** |
| INTACT S3_F1>=0.90, A_F1>=0.85, S3_Brier<=0.15, Q_Rout>=0.95, FA_A2<=0.10, A3_Acq>=0.90 | F1=0.9722, A_F1=1.0000, Brier=0.0381, QR=1.0000, FA=0.0000, A3=1.0000 | all >=/<= floors | **PASS** |
| Beats kNN on A_F1 (>=+0.50) & S3_Brier (<=-0.30) | dA_F1=+0.9339, dBrier=-0.4661 | >=+0.50, <=-0.30 | **PASS** |
| NO_PERSIST==0, SHUFFLED==0, FREEZE A_F1<=0.10 | NPR=0.0000, SHUF=0.0000, FRZ_A=0.0000 | 0, 0, <=0.10 | **PASS** |
| Qwen3-0.6B haz_gt_match >= 0.70 vs SHUFFLED <= 0.05 | INT=0.9167, SHUF=0.0000 | >=0.70 vs <=0.05 | **PASS** |

### W2-G (`w2_g_unified_g2_16k.json`) — **PARTIAL**
> HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); aggregated means only

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| rest_sw==0 & finite_audit | rest_sw_all_zero=True, finite=True | 0 & true | **PASS** |
| INTACT_UNIFIED cutB >= +0.18 | -0.0794 | >= +0.18 | **FAIL** |
| Beats NO_IDLE(+0.15), SHAM(+0.08), UNIF(+0.20), ARGMAX(+0.15) | NO=+0.0554, SHAM=+0.2759, UNIF=-0.1012, ARGM=+0.0844 | exceed all 4 floors | **FAIL** |
| Direct A->C lesion lesAC <= 0.08 | -0.1255 | <= 0.08 | **PASS** |
| Uncut trans >= 90% NO_IDLE (or >= 0.25) | 0.0968 vs NO_IDLE=0.4949 | >= 90% or >= 0.25 | **FAIL** |

### W2-H (`w2_h_metal_262k.json`) — **PASS**

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| idle_sw==0 & finite_audit (4/4) | idle_sw=0, finite=True, n=4 | 0 & true & n=4 | **PASS** |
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

## 3. 3-Node Telemetry & Lease Ledger Summary

- **Telemetry Samples:** `211` (`2026-12-07T09:48:53.556957+00:00` to `2026-12-07T13:50:19.922215+00:00`, span `241.4 min`)
- **Lease Ledger Events:** `139`

| Node | Lease Duty Cycle | Mean / Peak Utilization | Thermals / Power / Load | Ledger Releases (OK/Total, Sec) |
| :--- | :---: | :--- | :--- | :--- |
| `m5_heavy` (M5 Pro) | 40.8% | `so06_cpu`: 190.2% / 1789.3% | `load1`: 4.16 / 20.13 | 17/18 (5667.6s) |
| `gamian_cuda` (RTX 4050) | 11.8% | `gpu_util`: 45.6% / 99.0%, VRAM peak 1393 MiB | Temp 58.3°C / 75.0°C, Power 44.7W / 82.5W | 30/34 (1532.7s) |
| `lenobox_cpu` (Ryzen 5 PRO) | 79.6% | `so06_cpu`: 334.4% / 1203.1% | `load1`: 15.77 / 77.07 | 14/15 (8744.5s) |
