# EXP-0012 SO-09 Epoch A Prospective Sealed Holdout Specification (`109001..109008`)

- **Date:** `2026-12-07` (`T0 + 36 min`)
- **Charter:** [`olostan/SynapticContinuum#62`](https://github.com/olostan/SynapticContinuum/issues/62) + Reproducibility Addendum `#7507322203`
- **Untouched Sealed Root Set (`n=8`):** `109001, 109002, 109003, 109004, 109005, 109006, 109007, 109008` (zero overlap with SO-01..SO-08 `107000..108999` or SO-09 discovery `19501..19599`).
- **Rule:** ZERO retuning of code, parameters, thresholds, or architectures after this prospective freeze commit is tagged. Any follow-up discoveries proceed into Epoch B on strictly disjoint roots (`109101..109108`).

---

## 1. Predeclared Hypotheses, Metrics & Falsifiers (Epoch A)

### Track A1 — Common Serialized CLIP World (`common_world_v1.json`, `109001..109008`)
- **Dataset Recipe:** `configs/datasets/ds_so09_epoch_a_common_world.yaml` (`clip_bin_sha256: b1c69e94...`, `used_clip: true`, `max_world1_world2_cosine <= 0.30`).
- **Candidates (Frozen):**
  1. `HFC` (`build/so09_hopfield_fastweight`, `configs/so09_frozen/hfc_evolved_theta.json`): 10 ablations (`intact`, `no_idle`, `elapsed_passive`, `freeze_plast_silent`, `shuffled_silent_state`, `fixed_replay`, `no_mult_ctx`, `no_proto`, `readout_only_w`, `readout_only_all`) + 3 sandbox controls (`random_action`, `periodic_action`, `pure_pe_no_lp`) + `--mode test_resume` (`resume_max_abs_diff == 0.0`).
  2. `DeltaModField` (`build/so09_delta_mod_field`, `configs/so09_frozen/dmf_evolved_theta.json`): 10 ablations + `--mode test_resume`.
  3. `MetaPlasticMLP` (`src/so09_meta_plastic_mlp.py`, zero-gradient eval of frozen Gamian CUDA checkpoints `v1_scratch`, `v2_residual`, `v2_no_mlp`).
  4. **Matched Non-Continuum Baselines (`src/so09_baselines.py`):** `COMPOSING_GRAPH_MEMORY`, `ADAPTIVE_LINEAR_W2`, `ADAPTIVE_GRU` (matched online W2 updates!), `RECENCY_PROTOTYPE_ONLY`.
- **Predeclared Success Floors & Falsifiers:**
  - **H-A1.1 (Simultaneous Reversal, Retention, Composition & Context):** `HFC` `intact` achieves `paired_pref_reversal >= 0.75`, `w2_paired_pref_reversal >= 0.75`, `untouched_1hop_post > 0`, `untouched_a2c2_post > 0`, `2hop_settled > 0`, `disc_ctx_min > 0` (with `intact > no_mult_ctx`), `is_finite_all == true`, `idle_sw_calls == 0`, `resume_max_abs_diff == 0.0`.
  - **H-A1.2 (Endogenous Silent Transitive Consolidation):** `HFC` `intact` achieves `2hop_1step > 0` and beats ALL 5 silent controls (`no_idle`, `elapsed_passive`, `freeze_plast_silent`, `shuffled_silent_state`, `fixed_replay`) AND all 4 non-continuum baselines on `2hop_1step`.
  - **H-A1.3 (Architectural Falsification):** Test whether `HFC` outperforms `DeltaModField`, whether `HFC` `no_proto` degrades `2hop_1step` (proving Modern Hopfield necessity), and whether `MetaPlasticMLP v2_residual` vs `v2_no_mlp` confirms the honest null on the 6-input local MLP residual.
  - **H-A1.4 (Sandbox Initiative):** `HFC` `intact` achieves higher hazard sensitivity / lower benign & quiet FA than `random_action`, `periodic_action`, and `pure_pe_no_lp` using purely internal signals (zero oracle metadata).

### Track A2 — True 3-Modality Asynchronous Perception & Silent Bridging (`109001..109008`)
- **Dataset Recipe:** `configs/datasets/ds_so09_epoch_a_multimodal.yaml` (Vision 512d `b1c69e94...`, Audio 64d `0570608a...`, Text 512d `985427a8...`, NO universal shared embedding space assumption).
- **Candidate & Controls:** `build/so09_multimodal_hfc` (3 independent ports `P_vis`, `P_aud`, `P_txt`; all 5 silent controls + `no_mult_ctx` + `no_proto` + `readout_only_w`) vs `MODALITY_CONCAT_LINEAR` & `CROSSMODAL_GRAPH`.
- **Predeclared Floors:** `xmodal_2hop_1step > 0` beating all 5 silent controls & both baselines; `late_naming_1step > 0` beating `no_idle`; `xmodal_ctx_min > 0` beating `no_mult_ctx`; `xmodal_paired_rev >= 0.75`.

### Track A3 — Real-Substrate Continuous Education & Teacher Withdrawal (`109001..109008`)
- **Dataset:** Committed verbatim `Qwen/Qwen3-0.6B` curriculum `configs/datasets/so09_llm_curriculum_episodes.json` (`sha256: 726dbc46...`) + `Epoch A` unseen W2 (`109001..109008`).
- **Harness:** `src/so09_real_education.py --hard-lifelong --n-edu-steps 160` directly on C++ `HFC` (`hfc_evolved_theta.json`) across 6 arms (`EDU_TSCL`, `TEACHER_FREE`, `SHUFFLED_CURRICULUM`, `SHUFFLED_FEEDBACK`, `EQUAL_COMPUTE_NO_TEACHER`, `TEACHER_ONLY`) + `fresh_init`, enforcing `teacher_calls_test == 0` & `optimizer_frozen_test == True`.
- **Predeclared Floors:** Test whether `EDU_TSCL` beats `TEACHER_FREE`, `EQUAL_COMPUTE_NO_TEACHER`, `SHUFFLED_CURRICULUM`, and `TEACHER_ONLY` on `curric_2hop` & `wrong_prior_corr` after withdrawal, and report `EDU_TSCL` vs `SHUFFLED_FEEDBACK` honestly.

### Track A4 — Live Asynchronous Expression on Common Grounded World (`109001..109004 -> 109005..109008`)
- **Dataset Recipe:** `configs/datasets/ds_so09_epoch_a_live_grounded.yaml` (disjoint unseen exemplars across train/test roots, `used_clip: true`).
- **Harness:** `src/so09_live_async.py` on C++ `HFC` (`hfc_evolved_theta.json`, `feat_dim=520`, train-only PCA-32 + 5-d telemetry `AbstentionGate`, `hardcoded_rest_guard: false`, `Qwen/Qwen3-0.6B` `float32` MPS `hf_sha: c1899de2...`).
- **Predeclared Floors:** `GATED_LIVE_ASYNC` achieves `quiet_fa_rate == 0.0` (zero `"Rest"` guard), `bg_tick_errors == []`, exact `mean_ticks_during_gen > 0`, `same_cue_x_ctxA_vs_ctxB > 0`, beating `DECODER_ONLY`, `SHUFFLED_STATE`, and compared fairly against BOTH raw `FACTORED_LINEAR` and `GATED_FACTORED_LINEAR` (same `AbstentionGate` + `tau`).

## 2. Fail-Closed Audit & Clean-Checkout Independent Reproduction
- Every Epoch A raw JSON under `runs/so09_epoch_a_holdout/` must pass `src/so09_analyze.py --epoch epoch_a` (`exact roots == 109001..109008`, `used_clip == true`, `is_finite_all == true`, `idle_sw_calls == 0`, matching `world_json_sha256` & `clip_bin_sha256`, `< 1 MiB`).
- After Epoch A completes, `skeptic` will run a clean `git archive` checkout on **Lenobox** into a fresh isolated directory to independently verify `SO09_REPRODUCE.md`.
