# SO-09 Audited Results (`epoch_b`, roots `[109101, 109102, 109103, 109104, 109105, 109106, 109107, 109108]`)

- **Freeze SHA:** `2190f5d62de6be8dc44d6433e3e3efe48a05d807`
- **CLIP SHA-256:** `b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`
- **World SHA-256 (`common` / `multimodal` / `live`):** `855ddaa244f3...` / `n/a...` / `be81d38ff5e2...`
- **Audited Files:** `15` · **Resume Parity Checks (`0.0` diff):** `8` · **Status:** `PASS`

## 1. Common Serialized CLIP World — Retention, Reversal, Composition & Context

| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `u1v1_pre` | `u1v1_post` | `a2c2_pre` | `a2c2_post` | `2hop_1step` | `2hop_settled` | `ctx_min` | `w2_paired` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `COMPOSING_GRAPH_MEMORY` | +0.9187 | +0.9492 | 1.000 | +0.9375 | +0.9492 | +0.8406 | +0.8406 | +0.3594 | +0.3594 | -0.0974 | +0.4373 | +0.3273 | 1.000 |
| `RECENCY_PROTOTYPE_ONLY` | +0.6852 | +0.9131 | 1.000 | +0.9903 | +0.9606 | -0.7807 | -0.9739 | +0.1817 | -0.9534 | +0.8710 | +0.8710 | -0.1817 | 1.000 |
| `ADAPTIVE_LINEAR_W2` | +0.9899 | +0.8886 | 1.000 | +0.9859 | +0.9633 | +0.8464 | +0.8403 | -0.2807 | -0.2836 | -0.0209 | -0.0209 | +0.1747 | 1.000 |
| `ADAPTIVE_GRU` | +0.9983 | +0.8971 | 1.000 | +0.9974 | +0.9935 | +0.9787 | +0.8887 | +0.9664 | +0.8039 | -0.0353 | +0.3859 | +1.0020 | 1.000 |
| `LifelongHFC/elapsed_passive (lifelong_elapsed_passive)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/fixed_64_cap (lifelong_fixed_64_cap)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/fixed_replay (lifelong_fixed_replay)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/freeze_plast_silent (lifelong_freeze_plast_silent)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/intact (lifelong_intact)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/no_idle (lifelong_no_idle)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/no_mult_ctx (lifelong_no_mult_ctx)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LifelongHFC/shuffled_silent_state (lifelong_shuffled_silent_state)` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `MetaPlasticMLP/intact (metaplastic_v3_nomlp_epoch_b)` | +0.3866 | +0.3693 | 1.000 | n/a | n/a | +0.3339 | +0.3006 | n/a | n/a | +0.0009 | +0.3554 | +0.2824 | n/a |
| `MetaPlasticMLP/intact (metaplastic_v3_noreplay_epoch_b)` | +0.3927 | +0.3744 | 1.000 | n/a | n/a | +0.3372 | +0.3070 | n/a | n/a | +0.0039 | +0.3652 | +0.3087 | n/a |
| `MetaPlasticMLP/intact (metaplastic_v3_res_epoch_b)` | +0.3927 | +0.3740 | 1.000 | n/a | n/a | +0.3335 | +0.2911 | n/a | n/a | +0.0036 | +0.3658 | +0.3083 | n/a |

## 2. Silent Endogenous Consolidation vs. 5 Mandatory Controls

| Substrate | `metric` | `intact` | `no_idle` | `elapsed_passive` | `freeze_plast_silent` | `shuffled_silent_state` | `fixed_replay` | `gain_vs_max_ctrl` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `LifelongHFC` | `s3_3hop_1step` | +0.0967 | +0.0051 | +0.0046 | +0.0041 | -0.0373 | -0.0308 | +0.0916 |

## 4. Real-Substrate Continuous Education & Teacher Withdrawal (`teacher_calls_test == 0`)

| File | Arm | `curric_2hop` | `wrong_prior_corr` | `w2_paired_rev` | `w2_2hop_settled` | `w2_ctx_min` |
|---|---|---:|---:|---:|---:|---:|
| `lifelong_education_epoch_b.json` | `FRESH_INIT_W2` | n/a | n/a | n/a | n/a | n/a |
| `lifelong_education_epoch_b.json` | `EDU_TSCL` | +0.1998 | +0.4295 | n/a | -0.0264 | n/a |
| `lifelong_education_epoch_b.json` | `TEACHER_FREE` | +0.1463 | +0.4121 | n/a | -0.0655 | n/a |
| `lifelong_education_epoch_b.json` | `SHUFFLED_CURRICULUM` | +0.2699 | +0.4252 | n/a | -0.1433 | n/a |
| `lifelong_education_epoch_b.json` | `SHUFFLED_FEEDBACK` | +0.1998 | +0.4293 | n/a | -0.0268 | n/a |
| `lifelong_education_epoch_b.json` | `EQUAL_COMPUTE_NO_TEACHER` | +0.1999 | +0.4132 | n/a | -0.0584 | n/a |
| `lifelong_education_epoch_b.json` | `TEACHER_ONLY` | +0.0531 | +0.0000 | n/a | -0.1056 | n/a |

## 5. Live Asynchronous Expression & Initiative

| File | Arm | `overall_acc` | `alert_acc` | `quiet_fa` | `b1_exact_flip` | `ctx_exact_flip` | `ticks_during_gen` | `bg_errs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unsolicited_live_epoch_b.json` | `DECODER_ONLY` | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | n/a | 0 |
| `unsolicited_live_epoch_b.json` | `GATED_FACTORED_LINEAR` | 0.545 | 0.000 | 0.000 | 0.000 | 0.000 | n/a | 0 |
| `unsolicited_live_epoch_b.json` | `PERIODIC_SPEECH` | 0.432 | 0.150 | 0.333 | n/a | n/a | n/a | 0 |
| `unsolicited_live_epoch_b.json` | `SHUFFLED_STATE` | 0.204 | 0.050 | 0.667 | 0.000 | 0.000 | n/a | 0 |
| `unsolicited_live_epoch_b.json` | `UNSOLICITED_GATED_HFC` | 0.614 | 0.150 | 0.000 | 0.000 | 0.000 | n/a | 0 |

## Audit Warnings

- lifelong_education_epoch_b.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_elapsed_passive.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_fixed_64_cap.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_fixed_replay.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_freeze_plast_silent.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_intact.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_no_idle.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_no_mult_ctx.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- lifelong_shuffled_silent_state.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- metaplastic_v3_nomlp_epoch_b.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- metaplastic_v3_noreplay_epoch_b.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- metaplastic_v3_res_epoch_b.json: commit_sha absent/UNSET (binary did not embed freeze SHA)
- unsolicited_live_epoch_b.json: used_clip omitted in so09_unsolicited_live_v1 (world_json_sha256 verified)
- unsolicited_live_epoch_b.json: ckpt_sha256 absent (L22 adapter trained in-process on train_roots without .pt export)
