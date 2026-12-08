# EXP-0012 SO-09 Epoch B Prospective Sealed Holdout Specification (`109101..109108`)

- **Date:** `2026-12-07` (`T0 + 52 min`)
- **Charter:** [`olostan/SynapticContinuum#62`](https://github.com/olostan/SynapticContinuum/issues/62) + Reproducibility Addendum `#7507322203`
- **Strictly Disjoint Untouched Sealed Root Set (`n=8`):** `109101, 109102, 109103, 109104, 109105, 109106, 109107, 109108` (zero overlap with Epoch A `109001..109008`, SO-09 discovery `19501..19599`, or SO-01..SO-08 `107000..108999`).
- **Frozen Evidence Preserved Untouched:** `runs/so09_epoch_a_holdout/` (37 files, `54abdc20`) and all SO-01..SO-08 frozen artifacts (`0` bytes diff).
- **Rule:** ZERO retuning of code, parameters, thresholds, or architectures after this prospective freeze commit is tagged.

---

## 1. Predeclared Epoch B Frontiers, Metrics & Falsifiers (`109101..109108`)

### Track B1 — Multi-Session Lifelong Persistence, Dynamic Hopfield Growth & 3-Hop Multi-Sleep Consolidation (Gate G6 + G4 Saturation Fix)
- **Binary & World:** `build/so09_lifelong_hfc` (`configs/so09_frozen/hfc_evolved_theta.json`) on fresh Epoch B sealed world (`109101..109108`, recipe `configs/datasets/ds_so09_epoch_b_common_world.yaml`).
- **Protocol:** 5 sequential sessions with bit-exact disk checkpoint save/reload between sessions (`resume_max_abs_diff == 0.0`, `is_finite_all == true`, `idle_sw_calls == 0`), dynamic Hopfield slot growth (`M_MAX=256`) vs `FIXED_64_CAP`, `LIFELONG_LINEAR` & `LIFELONG_GRAPH` baselines, ALL 5 silent controls (`no_idle`, `elapsed_passive`, `freeze_plast_silent`, `shuffled_silent_state`, `fixed_replay`), and `no_mult_ctx`.
- **Predeclared Floors:**
  - **H-B1.1 (Multi-Sleep 3-Hop Consolidation):** `s2_2hop_1step > 0` AND **`s3_3hop_1step > 0` (`A1->D1` 1-step shortcut bridged across multiple silent sleep cycles)** beating ALL 5 silent controls (`no_idle`, `elapsed_passive`, `freeze_plast_silent`, `shuffled_silent_state`, `fixed_replay`)!
  - **H-B1.2 (Dormant Session-1 Revival & Multi-Session Retention):** `s5_dormant_revival > 0` from partial noisy cue (`0.7*cue + 0.3*noise`) beating `s5_false_memory_ctrl` by `>= +0.20`, while retaining `u1v1 > 0` & `u2v2 > 0`, `s4_rev2_post > 0`, and `s4_ctx_min > 0` (beating `no_mult_ctx`).
  - **H-B1.3 (Lifelong Education Saturation Fix):** Run `so09_real_education.py --hard-lifelong --n-edu-steps 160` using `build/so09_lifelong_hfc` (`M_MAX=256`) on `109101..109108`; test whether `EDU_TSCL` closes the Epoch A `fresh_init` gap on `w2_2hop_settled` & `w2_ctx_min` under `teacher_calls_test == 0`.

### Track B2 — Closed-Loop Active Embodied Exploration vs Passive Observation (Gate G2 / I12)
- **Harness:** `src/so09_active_world.py` (`t_total=180`, 10-tick `REST_CONSOLIDATE` bouts deducted from exact same `t_total=180` budget, dishabituation + epistemic staleness) on Epoch B sealed world (`109101..109108`).
- **Predeclared Floors:**
  - **H-B2.1 (Active > Passive & Noisy-TV Escape):** `ACTIVE_LP_HFC` achieves `learnable_margin > 0`, `shifted_margin > 0`, **`2hop_1step > 0` beating `PASSIVE_MATCHED_HFC`, `RANDOM_EXPLORER_HFC`, and `PURE_NOVELTY_NOISY_TV`**, while escaping the stochastic noisy-TV trap (`noisy_tv_frac < 0.15` vs `PURE_NOVELTY > 0.70`).
  - **H-B2.2 (Causal State-Swap Intervention):** `STATE_SWAP_LESION_HFC` flips chosen exploration action (`state_swap_flip >= 0.75`) when internal `(pe_fast, pe_slow, hab)` state is swapped mid-life.

### Track B3 — Truly Unsolicited Event-Driven Live Speech (Gate G5)
- **Harness:** `src/so09_unsolicited_live.py` on fresh Epoch B semantic-grounded world (`109101..109104 -> 109105..109108`, recipe `configs/datasets/ds_so09_epoch_b_live_grounded.yaml`, `hardcoded_rest_guard: false`, `tau=0.55`, `Qwen/Qwen3-0.6B` `float32` MPS).
- **Predeclared Floors:** `UNSOLICITED_GATED_HFC` achieves `quiet_fa_rate == 0.0`, `bg_tick_errors == []`, exact `mean_ticks_during_gen > 0`, and beats `GATED_FACTORED_LINEAR`, `PERIODIC_SPEECH`, `DECODER_ONLY`, and `SHUFFLED_STATE` on `overall_exact_acc` and `alert_exact_acc` during a continuous unscheduled background tick loop.

### Track B4 — `MetaPlasticV3` Differentiable Context + Replay Zero-Gradient Holdout (`109101..109108`)
- **Harness:** `src/so09_meta_plastic_mlp.py --mode eval` evaluating frozen Gamian CUDA checkpoints (`v3_context_replay`, `v3_no_mlp`, `v3_no_replay`) zero-gradient on `epoch_b_world/common_world_v1.json` (`109101..109108`).
- **Predeclared Floors:** Verify whether `v3_context_replay` reproduces `paired_rev >= 0.75`, `disc_ctx_min > 0`, `2hop_settled > 0`, `u1v1_post > 0` zero-gradient on unseen CLIP roots, and record exact delta vs `v3_no_mlp` & `v3_no_replay` honestly.
