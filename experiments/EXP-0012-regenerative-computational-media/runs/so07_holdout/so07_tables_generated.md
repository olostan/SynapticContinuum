# SO-07 Programmatic Verification Tables (HOLDOUT)

- **Generated (UTC):** `2026-12-07T23:44:04Z`
- **Generator:** `so07_analyze.py` (strictly fail-closed: zero silent defaults; absent fields marked `NOT VERIFIED`)
- **Freeze Integrity (`git diff 6591541472bd5110da6a97c9283ba452f7cc7c98..HEAD`):** 64 SO-07 files added/changed, **0** frozen SO-01..SO-06 files touched, **0** files > 1 MiB under `runs/so07_*`.

## 1. Suite Verdict Summary

| Suite | File(s) | Verdict | Passed / Total Checks | Root Proof | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **T1A-C1-8k** | `so07_c1_v2_holdout.json` | **PARTIAL** | 12/14 | Per-root (8/8) | wall=1782.72124s |
| **T1A-C1-16k** | `so07_c1_v2_cuda16k.json` | **PENDING** | 0/0 | MISSING |  |
| **T1B-ALT-4k-S1** | `so07_alt_v2_holdout.json` | **PARTIAL** | 4/6 | Per-root (8/8) | wall=621.95367s |
| **T1B-ALT-4k-S2** | `so07_alt_v2_holdout.json` | **NUMERIC_PASS (PROVENANCE_GAP)** | 6/7 | Per-root (8/8) | Q_Rout=0.4375 |
| **T1B-ALT-4k-S3** | `so07_alt_v2_holdout.json` | **PARTIAL** | 4/7 | Per-root (8/8) |  |
| **T1B-ALT-4k-S4** | `so07_alt_v2_holdout.json` | **PARTIAL** | 4/7 | Per-root (8/8) |  |
| **T2-LatentExpr-L0** | `so07_latent_express_l0.json` | **PARTIAL** | 6/8 | Per-root (8/8) | model=Qwen/Qwen3-0.6B, cond=post_prompt, adapter_params=130688, feat_dim=517, wall=824.19s |
| **T2-LatentExpr-L14** | `so07_latent_express_l14.json` | **PARTIAL** | 6/9 | Per-root (8/8) | model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=517, wall=633.14s |
| **T2-LatentExpr-L22** | `so07_latent_express_l22.json` | **PARTIAL** | 6/9 | Per-root (8/8) | model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=517, wall=532.58s |
| **T2-LE2-C1v2** | `so07_le2_c1_v2.json` | **NUMERIC_PASS (PROVENANCE_GAP)** | 7/8 | Per-root (8/8) | model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=136, wall=562.29s |
| **T2-LE2-ALTv2** | `so07_le2_alt_v2.json` | **PARTIAL** | 4/8 | Per-root (8/8) | model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=126528, feat_dim=32, wall=73.06s |
| **T3-MM1-HighSNR** | `so07_mm1_high_snr.json` | **NUMERIC_PASS (PROVENANCE_GAP)** | 3/4 | Per-root (8/8) | wall=328.6562s (Note: idle_sw in MM1/MM2 counts idle plasticity steps, NOT sensory writes; sensory writes during silence uncertified) |
| **T3-MM2-TextSNR** | `so07_mm2_text_snr.json` | **NUMERIC_PASS (PROVENANCE_GAP)** | 3/4 | Per-root (8/8) | wall=343.2661s (Note: idle_sw in MM1/MM2 counts idle plasticity steps, NOT sensory writes; sensory writes during silence uncertified) |
| **T4-DynInherit** | `so07_traj_inherit.json` | **PARTIAL** | 2/4 | Per-root (8/8) | HONEST NEGATIVE / NULL CONFIRMED: ORDERED_TEACHER_TRAJ <= SHUFFLED_TEACHER_TRAJ. |
| **T5-ModContext** | `so07_mod_context_holdout.json` | **PARTIAL** | 6/10 | Per-root (8/8) | wall=31.517259s |
| **T5-ModOja** | `so07_mod_oja_holdout.json` | **PARTIAL** | 8/10 | Per-root (8/8) | wall=36.181266s |
| **E3-CompMod** | `so07_e3_comp_mod_holdout.json` | **PASS (structural; see sci. scope)** | 5/5 | Per-root (8/8) | wall=46.382434s; 5/5 structural checks PASS (cued ctxB<0 on soft/leaky/hard; reversal<0 all laws) |
| **E3-ModContinuum** | `so07_e3_mod_continuum_holdout.json` | **SCIENTIFIC_NEGATIVE (AUDIT GAP)** | 4/8 | Per-root (8/8) | wall=363.782332s; scientific negative on all 4 frozen floors; idle_sw absent on regime/context arms; ckpt is in-memory copy |
| **E3-SilentExpr-HRep** | `so07_e3_silent_hrep_holdout.json` | **PARTIAL_EXECUTED_SUBSET (DIAGNOSTIC)** | 3/5 | Pooled within-corpus (C1 reused 107001..08; Mod fresh 107301..08) | Linear probe only (no LLM); Freeze #9 ModContinuum LLM plan unexecuted; prototype emission labels |
| **E3-SilentExpr-ALT** | `so07_e3_silent_alt_holdout.json` | **PARTIAL_EXECUTED_SUBSET (HONEST NEGATIVE)** | 4/5 | Per-root (8/8 fresh 107301..08) | layer=22, params=126528, fixed labels ch0=A1/ch1=A2/ch2=A3; ModContinuum LLM subset unexecuted |

## 2. Per-Suite Floor Verification Details

### T1A-C1-8k (`so07_c1_v2_holdout.json`) — **PARTIAL** (Per-root (8/8))
> wall=1782.72124s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 15 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (135/135 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (135/135 checked) | 0 | **PASS** |
| commit_sha | present (bfa6ce6) | valid git SHA | **PASS** |
| wall_s | wall_s present (1782.72124) | present | **PASS** |
| 1hop preservation >= 85% NO_IDLE | 97.4% (0.2434/0.2499) | >= 85% | **PASS** |
| Unmasked 2hop preservation >= 85% NO_IDLE | 100.6% (0.1041/0.1034) | >= 85% | **PASS** |
| INTACT cut_b > NO_IDLE & FREEZE_PLAST_SILENT | INT=+0.2042, NO=+0.1967, FS=+0.1967 | >0 & beats controls | **PASS** |
| New silent expression: INTACT > FREEZE_PLAST_SILENT | INT=0.3750 (prec=0.30729) vs FS=0.2500 | INT > FS | **PASS** |
| Lesion les_ac <= 0.03 | -0.0025 | <= 0.03 | **PASS** |
| ROUTINE_QUIET >= 0.875 | 0.7500 | >= 0.875 | **FAIL** |
| Seed D: INTACT prec > NO_HIST, LOCAL_FATIGUE, SHUFFLED_HIST | INT=0.3073 vs NH=0.17308, LF=0.14, SH=0.33625 | beats all 3 | **FAIL** |
| Reconsolidation PE_RECONSOL > NO_RECONSOL (s2_rev_cutb) | PE=-0.0478 vs NO=-0.3356 | PE > NO | **PASS** |
| Checkpoint/resume exact == true | True | true | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT one_hop`: `0.2434 ± 0.0791 [0.1358, 0.3291]`
- `INTACT two_hop`: `0.1041 ± 0.0964 [-0.0008, 0.2753]`
- `INTACT cut_b`: `0.2043 ± 0.1248 [0.0646, 0.3795]`
- `INTACT silent_rec`: `0.3750 ± 0.5175 [0.0000, 1.0000]`
- `INTACT silent_prec`: `0.3073 ± 0.4559 [0.0000, 1.0000]`

### T1A-C1-16k (`so07_c1_v2_cuda16k.json`) — **PENDING** (MISSING)


### T1B-ALT-4k-S1 (`so07_alt_v2_holdout.json`) — **PARTIAL** (Per-root (8/8))
> wall=621.95367s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 9 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (81/81 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (81/81 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (621.95367) | present | **PASS** |
| Suite 1 cutB >= +0.05 & > NO_IDLE/ELAPSED | INT=+0.0031, NO=-0.0010, EL=+0.0013 | >= +0.05 (predeclared falsifier) | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_ALT_V2 cut_b`: `0.0031 ± 0.0816 [-0.1066, 0.1281]`

### T1B-ALT-4k-S2 (`so07_alt_v2_holdout.json`) — **NUMERIC_PASS (PROVENANCE_GAP)** (Per-root (8/8))
> Q_Rout=0.4375

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 9 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (81/81 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (81/81 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (621.95367) | present | **PASS** |
| Suite 2 INTACT F1 >= 0.45 & > NO/FS/SHAM | INT=0.5929, NO=0.4489, FS=0.4343, SH=0.3622 | >=0.45 & beats controls | **PASS** |
| Suite 2 SHUFFLED & FRZ_ALL <= 0.05 | SR=0.0000, FA=0.0000 | both <= 0.05 | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_ALT_V2 f1_hazard`: `0.5929 ± 0.1370 [0.4210, 0.8000]`

### T1B-ALT-4k-S3 (`so07_alt_v2_holdout.json`) — **PARTIAL** (Per-root (8/8))

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 5 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (45/45 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (45/45 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (621.95367) | present | **PASS** |
| Suite 3 S1 cB1_old_s1 >= +0.08 | +0.0542 | >= +0.08 | **FAIL** |
| Suite 3 S2 cB1_new_s2 >= +0.15 & > NO/FS | INT=+0.0616 (old=-0.0127), NO=+0.1522, FS=+0.0775 | >= +0.15 & > NO/FS | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `INTACT_ALT_V2 cB1_new_s2`: `0.0616 ± 0.1552 [-0.0234, 0.4385]`

### T1B-ALT-4k-S4 (`so07_alt_v2_holdout.json`) — **PARTIAL** (Per-root (8/8))

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 5 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (45/45 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (45/45 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (621.95367) | present | **PASS** |
| Suite 4 PREDICTIVE_SR cutB>=0.46 & ret>=0.46 | cutB=0.3649, ret=0.3574 | >= 0.46 | **FAIL** |
| Suite 4 PREDICTIVE_SR beats RANDOM/SHUF (+0.04) & STATIC | SR=0.3649 vs RAND=0.4252, SHUF=0.4223, STAT=0.0000 | beats all | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `PREDICTIVE_SR cut_b`: `0.3648 ± 0.1738 [0.0915, 0.5361]`

### T2-LatentExpr-L0 (`so07_latent_express_l0.json`) — **PARTIAL** (Per-root (8/8))
> model=Qwen/Qwen3-0.6B, cond=post_prompt, adapter_params=130688, feat_dim=517, wall=824.19s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 1 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true (static/emitted flag in LE) | finite_audit=True (1/1 checked) | true | **PASS** |
| Read-only & zero-leak (architecture/static flags) | sw=0, fb=False, leak_audit=True | sw==0 & fb==false & leak_audit==true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ACQ_INTACT exact_acc >= 0.32 | 0.3510 (std=0.1620) | >= 0.32 | **PASS** |
| DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08 | DEC=0.0000, SHUF=0.0000 | <=0.02 & <=0.08 | **PASS** |
| QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05 | INT=0.7641, DEC=0.0000 | >=0.75 & <=0.05 | **PASS** |
| COUNTERFACTUAL_SWAP donor_target_acc >= 0.35 & residual <= 0.15 | donor_match=0.2326, res=0.0938 | >=0.35 & <=0.15 | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `ACQ_INTACT_SC_STATE exact_acc`: `0.3510 ± 0.1732 [0.1429, 0.6667]`
- `QUIET_INTACT_SC_STATE quiet_acc`: `0.7641 ± 0.0886 [0.6042, 0.9130]`
- `COUNTERFACTUAL_STATE_SWAP flip_to_swapped_exact_rate`: `0.2327 ± 0.1492 [0.0833, 0.5000]`

### T2-LatentExpr-L14 (`so07_latent_express_l14.json`) — **PARTIAL** (Per-root (8/8))
> model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=517, wall=633.14s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 1 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true (static/emitted flag in LE) | finite_audit=True (1/1 checked) | true | **PASS** |
| Read-only & zero-leak (architecture/static flags) | sw=0, fb=False, leak_audit=True | sw==0 & fb==false & leak_audit==true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ACQ_INTACT exact_acc >= 0.32 | 0.4031 (std=0.1785) | >= 0.32 | **PASS** |
| Depth gain over L0 >= +0.08 | 0.4031 - 0.3510 = +0.0521 | >= +0.08 | **FAIL** |
| DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08 | DEC=0.0000, SHUF=0.0479 | <=0.02 & <=0.08 | **PASS** |
| QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05 | INT=0.7813, DEC=0.0000 | >=0.75 & <=0.05 | **PASS** |
| COUNTERFACTUAL_SWAP donor_target_acc >= 0.35 & residual <= 0.15 | donor_match=0.2847, res=0.0799 | >=0.35 & <=0.15 | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `ACQ_INTACT_SC_STATE exact_acc`: `0.4031 ± 0.1909 [0.1429, 0.6667]`
- `QUIET_INTACT_SC_STATE quiet_acc`: `0.7813 ± 0.0873 [0.5833, 0.8696]`
- `COUNTERFACTUAL_STATE_SWAP flip_to_swapped_exact_rate`: `0.2847 ± 0.2323 [0.0000, 0.6667]`

### T2-LatentExpr-L22 (`so07_latent_express_l22.json`) — **PARTIAL** (Per-root (8/8))
> model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=517, wall=532.58s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 1 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true (static/emitted flag in LE) | finite_audit=True (1/1 checked) | true | **PASS** |
| Read-only & zero-leak (architecture/static flags) | sw=0, fb=False, leak_audit=True | sw==0 & fb==false & leak_audit==true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ACQ_INTACT exact_acc >= 0.32 | 0.4284 (std=0.1652) | >= 0.32 | **PASS** |
| Depth gain over L0 >= +0.08 | 0.4284 - 0.3510 = +0.0774 | >= +0.08 | **FAIL** |
| DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08 | DEC=0.0000, SHUF=0.0264 | <=0.02 & <=0.08 | **PASS** |
| QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05 | INT=0.8102, DEC=0.0000 | >=0.75 & <=0.05 | **PASS** |
| COUNTERFACTUAL_SWAP donor_target_acc >= 0.35 & residual <= 0.15 | donor_match=0.2986, res=0.0573 | >=0.35 & <=0.15 | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `ACQ_INTACT_SC_STATE exact_acc`: `0.4283 ± 0.1766 [0.1667, 0.7143]`
- `QUIET_INTACT_SC_STATE quiet_acc`: `0.8102 ± 0.0942 [0.6042, 0.9130]`
- `COUNTERFACTUAL_STATE_SWAP flip_to_swapped_exact_rate`: `0.2986 ± 0.2099 [0.0000, 0.5833]`

### T2-LE2-C1v2 (`so07_le2_c1_v2.json`) — **NUMERIC_PASS (PROVENANCE_GAP)** (Per-root (8/8))
> model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=130688, feat_dim=136, wall=562.29s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 1 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true (static/emitted flag in LE) | finite_audit=True (1/1 checked) | true | **PASS** |
| Read-only & zero-leak (architecture/static flags) | sw=0, fb=False, leak_audit=True | sw==0 & fb==false & leak_audit==true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ACQ_INTACT exact_acc >= 0.32 | 0.5591 (std=0.0828) | >= 0.32 | **PASS** |
| DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08 | DEC=0.0000, SHUF=0.0675 | <=0.02 & <=0.08 | **PASS** |
| QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05 | INT=0.8240, DEC=0.0000 | >=0.75 & <=0.05 | **PASS** |
| COUNTERFACTUAL_SWAP donor_target_acc >= 0.35 & residual <= 0.15 | donor_match=0.6312, res=0.1028 | >=0.35 & <=0.15 | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `ACQ_INTACT_SC_STATE exact_acc`: `0.5591 ± 0.0885 [0.4375, 0.6842]`
- `QUIET_INTACT_SC_STATE quiet_acc`: `0.8240 ± 0.1146 [0.6075, 0.9333]`
- `COUNTERFACTUAL_STATE_SWAP flip_to_swapped_exact_rate`: `0.6312 ± 0.0946 [0.4286, 0.7143]`

### T2-LE2-ALTv2 (`so07_le2_alt_v2.json`) — **PARTIAL** (Per-root (8/8))
> model=Qwen/Qwen3-0.6B, cond=mid_layer, adapter_params=126528, feat_dim=32, wall=73.06s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 1 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true (static/emitted flag in LE) | finite_audit=True (1/1 checked) | true | **PASS** |
| Read-only & zero-leak (architecture/static flags) | sw=0, fb=False, leak_audit=True | sw==0 & fb==false & leak_audit==true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ACQ_INTACT exact_acc >= 0.32 | 0.0000 (std=0.0000) | >= 0.32 | **FAIL** |
| DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08 | DEC=0.0000, SHUF=0.0000 | <=0.02 & <=0.08 | **PASS** |
| QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05 | INT=0.0833, DEC=0.0000 | >=0.75 & <=0.05 | **FAIL** |
| COUNTERFACTUAL_SWAP donor_target_acc >= 0.35 & residual <= 0.15 | donor_match=0.0000, res=0.0000 | >=0.35 & <=0.15 | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `ACQ_INTACT_SC_STATE exact_acc`: `0.0000 ± 0.0000 [0.0000, 0.0000]`
- `QUIET_INTACT_SC_STATE quiet_acc`: `0.0833 ± 0.2357 [0.0000, 0.6667]`
- `COUNTERFACTUAL_STATE_SWAP flip_to_swapped_exact_rate`: `0.0000 ± 0.0000 [0.0000, 0.0000]`

### T3-MM1-HighSNR (`so07_mm1_high_snr.json`) — **NUMERIC_PASS (PROVENANCE_GAP)** (Per-root (8/8))
> wall=328.6562s (Note: idle_sw in MM1/MM2 counts idle plasticity steps, NOT sensory writes; sensory writes during silence uncertified)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 6 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (49/49 checked) | true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=worktree; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| MM-1: C1_TORUS aud_only > 0.333 & vis_only > ALT_SPARSE & FREEZE | aud=0.4757, vis=0.4757 vs ALT=0.23263749999999997, FS=0.30899999999999994 | beats ALT & FS | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `C1_TORUS vis_only_acc`: `0.4757 ± 0.1264 [0.2778, 0.6111]`
- `C1_TORUS aud_only_acc`: `0.4757 ± 0.1683 [0.1944, 0.7222]`
- `C1_TORUS joint_acc`: `0.4062 ± 0.1506 [0.2222, 0.7222]`

### T3-MM2-TextSNR (`so07_mm2_text_snr.json`) — **NUMERIC_PASS (PROVENANCE_GAP)** (Per-root (8/8))
> wall=343.2661s (Note: idle_sw in MM1/MM2 counts idle plasticity steps, NOT sensory writes; sensory writes during silence uncertified)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 6 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (49/49 checked) | true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=worktree; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| MM-2: ALIGNED_CLIP_TEXT > INTACT (bge-small) aud_only | CLIP=0.5868 vs bge=0.3577 | CLIP > bge | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `ALIGNED_CLIP_TEXT aud_only_acc`: `0.5868 ± 0.2616 [0.2222, 0.9722]`
- `INTACT_bge aud_only_acc`: `0.3577 ± 0.1085 [0.2500, 0.5833]`

### T4-DynInherit (`so07_traj_inherit.json`) — **PARTIAL** (Per-root (8/8))
> HONEST NEGATIVE / NULL CONFIRMED: ORDERED_TEACHER_TRAJ <= SHUFFLED_TEACHER_TRAJ.

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 5 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (41/41 checked) | true | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=worktree; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| ORDERED > SHUFFLED (+0.02 margin) on novel relations | ORD=0.1458 vs SHUF=0.1667 (INNATE=0.14585) | ORD > SHUF + 0.02 (or honest NULL) | **FAIL** |

Dispersion (`mean ± std [min, max]`):
- `ORDERED novel_synth_acc`: `0.1458 ± 0.1391 [0.0000, 0.3333]`
- `SHUFFLED novel_synth_acc`: `0.1667 ± 0.0891 [0.0000, 0.3333]`

### T5-ModContext (`so07_mod_context_holdout.json`) — **PARTIAL** (Per-root (8/8))
> wall=31.517259s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107001..107008 (n=8, 6 arm(s)) | 107001..107008 | **PASS** |
| finite_audit==true | finite_audit=True (54/54 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (54/54 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (31.517259) | present | **PASS** |
| Part A: ctxA>=+0.05 & ctxB>=+0.05 | ctxA=+0.0100, ctxB=-0.1166 | both >= +0.05 | **FAIL** |
| Part A: CONTEXT_TRANSPLANT flip>=0.04 & diff<=0.015 | flip=-0.0090, diff=0.01229 (external uniform activity rescaling) | flip>=0.04 & diff<=0.015 | **FAIL** |
| Part B: s2_a2c2 >= +0.25 & > SCALAR+0.08 | DYN=0.4545 vs SCALAR=0.1583 | >=0.25 & >SCL+0.08 | **PASS** |
| Part B: s2_rev_cutb >= +0.02 (predeclared falsifier) | -0.0004 | >= +0.02 | **FAIL** |
| Part C: sat>=0.90, rest<=0.05, dorm>SCALAR | sat=1.0000, rest=0.0419, dorm=0.0032>0.0025 | pass all 3 | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `DYNAMIC ctxA_margin`: `0.0100 ± 0.2900 [-0.5230, 0.3422]`
- `DYNAMIC ctxB_margin`: `-0.1166 ± 0.2881 [-0.6496, 0.2791]`
- `DYNAMIC s2_a2c2`: `0.4545 ± 0.1562 [0.2139, 0.6862]`
- `DYNAMIC s2_rev_cutb`: `-0.0004 ± 0.0052 [-0.0047, 0.0117]`

### T5-ModOja (`so07_mod_oja_holdout.json`) — **PARTIAL** (Per-root (8/8))
> wall=36.181266s

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107101..107108 (n=8, 6 arm(s)) | 107101..107108 | **PASS** |
| finite_audit==true | finite_audit=True (54/54 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (54/54 checked) | 0 | **PASS** |
| commit_sha | PROVENANCE_GAP (commit_sha=unknown; manifest head_sha=967efcee72b3) | valid git SHA | **PROVENANCE_GAP** |
| wall_s | wall_s present (36.181266) | present | **PASS** |
| Part A: ctxA>=+0.05 & ctxB>=+0.05 | ctxA=+0.1960, ctxB=+0.0328 | both >= +0.05 | **FAIL** |
| Part A: CONTEXT_TRANSPLANT flip>=0.15 & diff<=0.005 | flip=+0.4948, diff=0.00009 (external uniform activity rescaling) | flip>=0.15 & diff<=0.005 | **PASS** |
| Part B: s2_a2c2 >= +0.30 & > SCALAR+0.10 | DYN=0.4038 vs SCALAR=0.1806 | >=0.30 & >SCL+0.10 | **PASS** |
| Part B: s2_rev_cutb > 0 & > SCALAR | DYN=+0.0026 vs SCALAR=-0.0062 | >0 & >SCALAR | **PASS** |
| Part C: sat>=0.90, rest<=0.05, dorm>SCALAR | sat=1.0000, rest=0.0275, dorm=0.0047>0.0025 | pass all 3 | **PASS** |

Dispersion (`mean ± std [min, max]`):
- `DYNAMIC ctxA_margin`: `0.1960 ± 0.4030 [-0.6659, 0.6053]`
- `DYNAMIC ctxB_margin`: `0.0328 ± 0.3798 [-0.4476, 0.6381]`
- `DYNAMIC s2_a2c2`: `0.4038 ± 0.2507 [0.0000, 0.6512]`
- `DYNAMIC s2_rev_cutb`: `0.0026 ± 0.0055 [-0.0021, 0.0151]`

### E3-CompMod (`so07_e3_comp_mod_holdout.json`) — **PASS (structural; see sci. scope)** (Per-root (8/8))
> wall=46.382434s; 5/5 structural checks PASS (cued ctxB<0 on soft/leaky/hard; reversal<0 all laws)

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107301..107308 (n=8, 18 arm(s)) | 107301..107308 | **PASS** |
| finite_audit==true | finite_audit=True (162/162 checked) | true | **PASS** |
| idle_sw==0 | idle_sw=0 (162/162 checked) | 0 | **PASS** |
| commit_sha | present (d6a3d943d5262721932ec66354d90b37730e6f02) | valid git SHA | **PASS** |
| wall_s | wall_s present (46.382434) | present | **PASS** |

### E3-ModContinuum (`so07_e3_mod_continuum_holdout.json`) — **SCIENTIFIC_NEGATIVE (AUDIT GAP)** (Per-root (8/8))
> wall=363.782332s; scientific negative on all 4 frozen floors; idle_sw absent on regime/context arms; ckpt is in-memory copy

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107301..107308 (n=8, 12 arm(s)) | 107301..107308 | **PASS** |
| finite_audit==true | finite_audit=True (108/108 checked) | true | **PASS** |
| idle_sw==0 | NOT VERIFIED (missing `idle_sw` in REGIME_MOD_INTACT, REGIME_MOD_INTACT[107301], REGIME_MOD_INTACT[107302] (+24 more)) | 0 | **NOT VERIFIED** |
| commit_sha | present (ccb777d6787bc889ee287526f1e7cc39415b1fa7) | valid git SHA | **PASS** |
| wall_s | wall_s present (363.782332) | present | **PASS** |
| Sci: INTACT cutB > 0 & > SCALAR | INT=-0.0437, SCL=-0.0341 | >0 & >SCALAR | **FAIL** |
| Sci: REGIME s2_rev_cutb > 0 & > SCALAR | INT=-0.0543, SCL=-0.0563 | >0 & >SCALAR | **FAIL** |
| Sci: COMP_CTX_TRANSPLANT flip_match > 0 | -0.0004 | > 0 | **FAIL** |

### E3-SilentExpr-HRep (`so07_e3_silent_hrep_holdout.json`) — **PARTIAL_EXECUTED_SUBSET (DIAGNOSTIC)** (Pooled within-corpus (C1 reused 107001..08; Mod fresh 107301..08))
> Linear probe only (no LLM); Freeze #9 ModContinuum LLM plan unexecuted; prototype emission labels

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| commit_sha | present (967efcee72b329cea0d49b18973c94ad23db7ed3) | valid git SHA | **PASS** |
| Scope: C1-v2 reused roots / Mod fresh roots | C1=107001..08 (reused, n_alert=47, n_quiet=40), Mod=107301..08 (fresh, n_alert=49, n_quiet=40) | explicitly disclosed | **PASS** |
| Within-corpus pooled LOO raw exact (diagnostic) | C1=N/A (21/47), Mod=0.4082 (20/49) | diagnostic only (not independent root holdout) | **PASS** |
| Zero-shot acq->sil A1C1 exact (linear) | C1=N/A (n=0), Mod=0.0 (n=1) | honest zero observed (not proof of impossibility) | **FAIL** |
| LLM runtime finite_audit | N/A (linear ridge probe only, no LLM executed) | N/A for linear probe | **NOT VERIFIED** |

### E3-SilentExpr-ALT (`so07_e3_silent_alt_holdout.json`) — **PARTIAL_EXECUTED_SUBSET (HONEST NEGATIVE)** (Per-root (8/8 fresh 107301..08))
> layer=22, params=126528, fixed labels ch0=A1/ch1=A2/ch2=A3; ModContinuum LLM subset unexecuted

| Check | Observed | Predeclared Floor | Status |
| :--- | :--- | :--- | :---: |
| Exact root IDs | exact 107301..107308 (n=8, 1 arm(s)) | 107301..107308 | **PASS** |
| commit_sha | present (967efcee72b329cea0d49b18973c94ad23db7ed3) | valid git SHA | **PASS** |
| Runtime torch.isfinite (non_finite==0) | non_finite=0 across 8 roots | 0 | **PASS** |
| layer_idx & adapter_params logged | layer_idx=22, params=126528 | present | **PASS** |
| ALT fixed-label LLM exact > 0 | L22=0.0000 vs FACTORED_LINEAR=0.4062 (32 hazard, 16 quiet) | > 0 (honest negative) | **FAIL** |

## 3. 3-Node Telemetry & Lease Ledger Summary

- **Telemetry Samples:** `278` (`2026-12-07T17:31:27.604101+00:00` to `2026-12-07T23:06:58.874283+00:00`, span `335.5 min`)
- **Lease Ledger Events:** `212`
