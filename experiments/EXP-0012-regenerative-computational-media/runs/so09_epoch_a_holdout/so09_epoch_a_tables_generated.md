# SO-09 Audited Results (`epoch_a`, roots `[109001, 109002, 109003, 109004, 109005, 109006, 109007, 109008]`)

- **Freeze SHA:** `c21f6cc90a04e7ead6e602edfe81338b4c621ecf`
- **CLIP SHA-256:** `b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`
- **World SHA-256 (`common` / `multimodal` / `live`):** `fdfc72270cc6...` / `94c893dc6b87...` / `5480c8d6543c...`
- **Audited Files:** `37` · **Resume Parity Checks (`0.0` diff):** `12` · **Status:** `PASS`

## 1. Common Serialized CLIP World — Retention, Reversal, Composition & Context

| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `u1v1_pre` | `u1v1_post` | `a2c2_pre` | `a2c2_post` | `2hop_1step` | `2hop_settled` | `ctx_min` | `w2_paired` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `COMPOSING_GRAPH_MEMORY` | +1.0001 | +0.9596 | 1.000 | +1.0101 | +0.9596 | +0.8630 | +0.8630 | +0.4173 | +0.4173 | -0.0951 | +0.4601 | +0.4540 | 1.000 |
| `RECENCY_PROTOTYPE_ONLY` | +0.6772 | +0.9161 | 1.000 | +1.0100 | +0.9649 | -0.7877 | -0.9879 | +0.1896 | -0.9331 | +0.8753 | +0.8753 | -0.1896 | 1.000 |
| `ADAPTIVE_LINEAR_W2` | +1.0064 | +0.8969 | 1.000 | +1.0076 | +0.9665 | +0.8651 | +0.8763 | -0.2349 | -0.2323 | -0.0210 | -0.0210 | +0.1554 | 1.000 |
| `ADAPTIVE_GRU` | +0.9974 | +0.8926 | 1.000 | +0.9974 | +0.9721 | +0.9769 | +0.8053 | +0.9664 | +0.8069 | -0.0237 | +0.5059 | +0.9889 | 1.000 |
| `DeltaModField/elapsed_passive (dmf_elapsed_passive)` | +0.3617 | +0.3969 | 1.000 | +0.3969 | +0.4044 | +0.2758 | +0.2527 | +0.2436 | +0.2050 | +0.0030 | +0.1844 | -0.0381 | 1.000 |
| `DeltaModField/fixed_replay (dmf_fixed_replay)` | +0.3480 | +0.3842 | 1.000 | +0.3801 | +0.3877 | +0.2792 | +0.2462 | +0.2453 | +0.1866 | -0.0005 | +0.1733 | -0.0384 | 1.000 |
| `DeltaModField/freeze_plast_silent (dmf_freeze_plast_silent)` | +0.3617 | +0.3969 | 1.000 | +0.3969 | +0.4044 | +0.2758 | +0.2527 | +0.2436 | +0.2050 | +0.0030 | +0.1844 | -0.0381 | 1.000 |
| `DeltaModField/intact (dmf_intact)` | +0.2774 | +0.3783 | 1.000 | +0.3903 | +0.4064 | +0.2290 | +0.1674 | -0.1772 | +0.0110 | +0.0241 | +0.0667 | +0.0009 | 1.000 |
| `DeltaModField/no_idle (dmf_no_idle)` | +0.3621 | +0.3963 | 1.000 | +0.3965 | +0.4044 | +0.2758 | +0.2532 | +0.2369 | +0.2055 | +0.0038 | +0.1839 | -0.0386 | 1.000 |
| `DeltaModField/no_mult_ctx (dmf_no_mult_ctx)` | +0.4137 | +0.4593 | 1.000 | +0.5132 | +0.4902 | +0.1588 | +0.1618 | -0.0036 | -0.0562 | +0.1366 | +0.2389 | -0.4170 | 1.000 |
| `DeltaModField/no_proto (dmf_no_proto)` | +0.2554 | +0.3754 | 0.875 | +0.3909 | +0.4064 | +0.2331 | +0.1848 | -0.0748 | +0.0343 | +0.0247 | +0.0587 | -0.0409 | 1.000 |
| `DeltaModField/readout_only_all (dmf_readout_only_all)` | +0.0000 | +0.0000 | 0.000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | -0.0390 | -0.0384 | +0.0000 | -0.1116 | +0.0000 | 0.000 |
| `DeltaModField/readout_only_w (dmf_readout_only_w)` | +0.0000 | +0.0000 | 0.000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | -0.0390 | -0.0384 | +0.0000 | -0.1116 | +0.0000 | 0.000 |
| `DeltaModField/shuffled_silent_state (dmf_shuffled_silent_state)` | +0.3244 | +0.3792 | 1.000 | +0.3846 | +0.3970 | +0.2452 | +0.1722 | +0.1395 | +0.0948 | -0.0167 | +0.0789 | -0.0586 | 1.000 |
| `DeltaModField/intact (dmf_test_resume)` | +0.2774 | +0.3783 | 1.000 | +0.3903 | +0.4064 | +0.2290 | +0.1674 | -0.1772 | +0.0110 | +0.0241 | +0.0667 | +0.0009 | 1.000 |
| `HopfieldFastWeightContinuum/elapsed_passive (hfc_elapsed_passive)` | +0.4546 | +0.4688 | 1.000 | +0.4581 | -0.0354 | +0.4082 | +0.3595 | +0.4187 | +0.4625 | -0.0017 | +0.4130 | +0.4425 | 1.000 |
| `HopfieldFastWeightContinuum/fixed_replay (hfc_fixed_replay)` | +0.4540 | +0.4686 | 1.000 | +0.4581 | -0.0354 | +0.4109 | +0.3592 | +0.4235 | +0.4623 | +0.0327 | +0.4189 | +0.4427 | 1.000 |
| `HopfieldFastWeightContinuum/freeze_plast_silent (hfc_freeze_plast_silent)` | +0.4546 | +0.4688 | 1.000 | +0.4581 | -0.0354 | +0.4082 | +0.3595 | +0.4187 | +0.4626 | -0.0017 | +0.4130 | +0.4426 | 1.000 |
| `HopfieldFastWeightContinuum/intact (hfc_intact)` | +0.4400 | +0.4700 | 1.000 | +0.4578 | -0.0354 | +0.3538 | +0.3618 | +0.3516 | +0.4582 | +0.0805 | +0.3473 | +0.4489 | 1.000 |
| `HopfieldFastWeightContinuum/no_idle (hfc_no_idle)` | +0.4546 | +0.4688 | 1.000 | +0.4581 | -0.0354 | +0.4082 | +0.3595 | +0.4187 | +0.4625 | -0.0017 | +0.4130 | +0.4424 | 1.000 |
| `HopfieldFastWeightContinuum/no_mult_ctx (hfc_no_mult_ctx)` | +0.4400 | +0.4897 | 1.000 | +0.4577 | -0.0354 | +0.3538 | +0.3641 | +0.3516 | +0.4531 | +0.0805 | +0.3473 | -0.4175 | 1.000 |
| `HopfieldFastWeightContinuum/no_proto (hfc_no_proto)` | +0.4411 | +0.4533 | 1.000 | +0.4570 | +0.0242 | +0.4184 | +0.3479 | +0.4002 | +0.3959 | +0.0331 | +0.3489 | +0.2926 | 1.000 |
| `HopfieldFastWeightContinuum/readout_only_all (hfc_readout_only_all)` | +0.0000 | +0.0000 | 0.000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0165 | -0.0024 | +0.0000 | +0.0202 | +0.0000 | 0.000 |
| `HopfieldFastWeightContinuum/readout_only_w (hfc_readout_only_w)` | +0.0000 | +0.0000 | 0.000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0165 | -0.0024 | +0.0000 | +0.0202 | +0.0000 | 0.000 |
| `HopfieldFastWeightContinuum/intact (hfc_sb_periodic_action)` | +0.4400 | +0.4700 | 1.000 | +0.4578 | -0.0354 | +0.3538 | +0.3618 | +0.3516 | +0.4582 | +0.0805 | +0.3473 | +0.4489 | 1.000 |
| `HopfieldFastWeightContinuum/intact (hfc_sb_pure_pe_no_lp)` | +0.4400 | +0.4700 | 1.000 | +0.4578 | -0.0354 | +0.3538 | +0.3618 | +0.3516 | +0.4582 | +0.0805 | +0.3473 | +0.4489 | 1.000 |
| `HopfieldFastWeightContinuum/intact (hfc_sb_random_action)` | +0.4400 | +0.4700 | 1.000 | +0.4578 | -0.0354 | +0.3538 | +0.3618 | +0.3516 | +0.4582 | +0.0805 | +0.3473 | +0.4489 | 1.000 |
| `HopfieldFastWeightContinuum/shuffled_silent_state (hfc_shuffled_silent_state)` | +0.4541 | +0.4695 | 1.000 | +0.4581 | -0.0354 | +0.4106 | +0.3597 | +0.4227 | +0.4623 | +0.0373 | +0.4183 | +0.4426 | 1.000 |
| `MetaPlasticMLP/intact (metaplastic_v2_nomlp_epoch_a)` | +0.2979 | +0.1938 | 1.000 | n/a | n/a | +0.2317 | +0.1766 | n/a | n/a | n/a | +0.2400 | -0.1632 | n/a |
| `MetaPlasticMLP/intact (metaplastic_v2_res_epoch_a)` | +0.3002 | +0.1966 | 1.000 | n/a | n/a | +0.2847 | +0.2208 | n/a | n/a | n/a | +0.2380 | -0.1605 | n/a |

## 2. Silent Endogenous Consolidation vs. 5 Mandatory Controls

| Substrate | `metric` | `intact` | `no_idle` | `elapsed_passive` | `freeze_plast_silent` | `shuffled_silent_state` | `fixed_replay` | `gain_vs_max_ctrl` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DeltaModField` | `2hop_1step` | +0.0241 | +0.0038 | +0.0030 | +0.0030 | -0.0167 | -0.0005 | +0.0203 |
| `HopfieldFastWeightContinuum` | `2hop_1step` | +0.0805 | -0.0017 | -0.0017 | -0.0017 | +0.0373 | +0.0327 | +0.0432 |

## 3. 3-Modality Asynchronous Perception & Cross-Modal Silent Bridging (Vision / Audio / Text)

| Candidate / Arm | `xmodal_2hop_1step` | `xmodal_2hop_settled` | `xmodal_u1v1_post` | `xmodal_paired_rev` | `xmodal_ctx_min` | `late_naming_1step` |
|---|---:|---:|---:|---:|---:|---:|
| `MultimodalHFC/elapsed_passive (mm_hfc_elapsed_passive)` | -0.0234 | +0.4024 | +0.4900 | 1.000 | +0.4366 | -0.0273 |
| `MultimodalHFC/fixed_replay (mm_hfc_fixed_replay)` | +0.0073 | +0.4037 | +0.4754 | 1.000 | +0.4343 | +0.0137 |
| `MultimodalHFC/freeze_plast_silent (mm_hfc_freeze_plast_silent)` | -0.0234 | +0.4024 | +0.4896 | 1.000 | +0.4367 | -0.0273 |
| `MultimodalHFC/intact (mm_hfc_intact)` | +0.2626 | +0.4000 | +0.4481 | 1.000 | +0.4351 | +0.1439 |
| `MultimodalHFC/no_idle (mm_hfc_no_idle)` | -0.0234 | +0.4024 | +0.4898 | 1.000 | +0.4368 | -0.0273 |
| `MultimodalHFC/no_mult_ctx (mm_hfc_no_mult_ctx)` | +0.2626 | +0.4000 | +0.4742 | 1.000 | -0.4202 | +0.1779 |
| `MultimodalHFC/no_proto (mm_hfc_no_proto)` | +0.0104 | +0.3269 | +0.4862 | 1.000 | +0.4495 | -0.0068 |
| `MultimodalHFC/shuffled_silent_state (mm_hfc_shuffled_silent_state)` | +0.0071 | +0.4043 | +0.4781 | 1.000 | +0.4361 | +0.0281 |
| `MODALITY_CONCAT_LINEAR` *(pooled JSONL)* | +0.0000 | +0.9989 | +1.0064 | 1.000 | n/a | n/a |
| `CROSSMODAL_GRAPH` *(pooled JSONL)* | +0.0000 | +0.9931 | +0.9954 | 1.000 | n/a | n/a |

## 4. Real-Substrate Continuous Education & Teacher Withdrawal (`teacher_calls_test == 0`)

| File | Arm | `curric_2hop` | `wrong_prior_corr` | `w2_paired_rev` | `w2_2hop_settled` | `w2_ctx_min` |
|---|---|---:|---:|---:|---:|---:|
| `real_education_epoch_a.json` | `FRESH_INIT_W2` | n/a | n/a | n/a | n/a | n/a |
| `real_education_epoch_a.json` | `EDU_TSCL` | +0.2331 | +0.3823 | n/a | +0.1174 | n/a |
| `real_education_epoch_a.json` | `TEACHER_FREE` | +0.2505 | +0.3688 | n/a | +0.0675 | n/a |
| `real_education_epoch_a.json` | `SHUFFLED_CURRICULUM` | +0.3226 | +0.3766 | n/a | +0.1235 | n/a |
| `real_education_epoch_a.json` | `SHUFFLED_FEEDBACK` | +0.2336 | +0.3823 | n/a | +0.1173 | n/a |
| `real_education_epoch_a.json` | `EQUAL_COMPUTE_NO_TEACHER` | +0.2354 | +0.3686 | n/a | +0.0713 | n/a |
| `real_education_epoch_a.json` | `TEACHER_ONLY` | +0.0527 | +0.0000 | n/a | -0.0922 | n/a |

## 5. Live Asynchronous Expression & Initiative

| File | Arm | `overall_acc` | `alert_acc` | `quiet_fa` | `b1_exact_flip` | `ctx_exact_flip` | `ticks_during_gen` | `bg_errs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `live_async_epoch_a.json` | `DECODER_ONLY` | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | n/a | 0 |
| `live_async_epoch_a.json` | `FACTORED_LINEAR` | 0.156 | 0.312 | 1.000 | n/a | n/a | n/a | 0 |
| `live_async_epoch_a.json` | `FORCED_READOUT` | 0.812 | 0.625 | 0.000 | 1.000 | 0.250 | n/a | 0 |
| `live_async_epoch_a.json` | `GATED_FACTORED_LINEAR` | 0.625 | 0.250 | 0.000 | 0.000 | 0.750 | n/a | 0 |
| `live_async_epoch_a.json` | `GATED_LIVE_ASYNC` | 0.688 | 0.375 | 0.000 | 0.000 | 0.250 | n/a | 0 |
| `live_async_epoch_a.json` | `SHUFFLED_STATE` | 0.125 | 0.062 | 0.812 | 0.000 | 0.000 | n/a | 0 |

## Audit Warnings

- dmf_elapsed_passive.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_fixed_replay.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_freeze_plast_silent.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_intact.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_no_idle.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_no_mult_ctx.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_no_proto.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_readout_only_all.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_readout_only_w.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_shuffled_silent_state.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- dmf_test_resume.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_elapsed_passive.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_fixed_replay.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_freeze_plast_silent.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_intact.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_no_idle.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_no_mult_ctx.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_no_proto.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_readout_only_all.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_readout_only_w.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_sb_periodic_action.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_sb_pure_pe_no_lp.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_sb_random_action.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- hfc_shuffled_silent_state.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- live_async_epoch_a.json: ckpt_sha256 absent (L22 adapter trained in-process on train_roots without .pt export)
- metaplastic_v2_nomlp_epoch_a.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- metaplastic_v2_res_epoch_a.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_baselines.json: JSONL pooled-only baseline output (no per_root)
- mm_hfc_elapsed_passive.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_fixed_replay.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_freeze_plast_silent.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_intact.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_no_idle.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_no_mult_ctx.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_no_proto.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- mm_hfc_shuffled_silent_state.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- real_education_epoch_a.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
