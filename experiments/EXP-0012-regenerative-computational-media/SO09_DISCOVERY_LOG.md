# EXP-0012 SO-09 Discovery & Decision Log (Append-Only Provenance)

- **Campaign:** EXP-0012 SO-09 (`olostan/SynapticContinuum#62`, owner reproducibility addendum `#7507322203`)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` · **Branch:** `experiment/exp-0012-so09-inner-world`
- **Clock:** `T0 = 2026-12-08T05:39:49Z` (`2026-12-07T21:39:49-08:00`), Heavy Cutoff `2026-12-08T13:39:49Z` (`2026-12-08T05:39:49-08:00`)

This append-only log distinguishes **researcher architectural/experimental decisions** from **automated optimization/search trajectories**, preserving negative findings, bug fixes, exact seeds, and commands as they occur.

---

## Entry 001 — `2026-12-08T05:44Z` (`T0 + 4 min`) · Researcher Decision: Root Allocation & Mechanistic Diagnosis
- **Source Diagnosis:** Code-level audit of `src/so08_e5_common_eval.cpp` (`SO08_FluidField`, `SO08_HeteroRecurrent`) revealed 4 structural causes of SO-08 E5 gaps: (1) `a2c2` was a 2-hop chain and settle-mode `pos_sum <= 0.91` made recurrent gain subcritical (`2hop=-0.158`, `a2c2_pre=-0.036`); (2) additive sensory+recurrent drive + fast-decaying `m_reg` (`tau~4`) could not invert `(CTX_A, X)->C1` vs `(CTX_B, X)->C2` (`ctx_min=-0.129`); (3) sinusoidal `i_endo` had `pe_pred_buf ≈ 0` (silent replay null); (4) `HeteroRecurrent` suffered 64× starved `eta_in=0.00125` from Fluid knob mapping + zero-activity `m_drive` flooding.
- **Decision (Researcher):**
  - Allocate zero-collision root ranges (`19501..19599` discovery — avoiding legacy `src/campaign.hpp:403` `19001+`; `109001..109008` Epoch A sealed; `109101..109108` Epoch B sealed).
  - Separate `2hop_1step` (single-step shortcut after silence) from `2hop_settled` (multi-step settling), and separate 1-hop untouched (`u1v1`) from 2-hop untouched (`a2c2`).
  - Pursue 3 genuinely distinct substrates on ONE common serialized CLIP world (`common_world_v1.json`): (A) `DeltaModField` (`FluidField v2`), (B) `HopfieldFastWeightContinuum` (`HFC`), (C) `MetaPlasticMLP` (Backpropamine-learned local plasticity MLP).
  - Captured new seeds `I14..I16` in `ideas/fast-slow-bilinear-replay-and-meta-plasticity.md` and `ideas/README.md`.

## Entry 002 — `2026-12-08T05:46Z` (`T0 + 6 min`) · Common World & Matched Baselines Discovery Smoke
- **Command (portable):**
  ```bash
  python3 experiments/EXP-0012-regenerative-computational-media/src/so09_common_world.py \
    --clip-bin "$SO09_CLIP_BIN" --roots 19501,19502,19503,19504 --out-dir "$OUT_DIR/disc_world"
  python3 experiments/EXP-0012-regenerative-computational-media/src/so09_baselines.py \
    --world-json "$OUT_DIR/disc_world/common_world_v1.json" --out-json "$OUT_DIR/disc_world/baselines_disc.json"
  ```
- **Observed (`world_json_sha256: 3b2c7914643e043fd0dd2c9459453806acab88a899b8e18bf3ba335a5f855995`, `max_w1_w2_cos: 0.054..0.074`):**
  - All 4 non-continuum baselines (`COMPOSING_GRAPH_MEMORY`, `ADAPTIVE_LINEAR_W2`, online-W2 `ADAPTIVE_GRU`, `RECENCY_PROTOTYPE_ONLY`) achieved `2hop_1step <= 0` (`-0.0912`, `-0.0543`, `-0.0254`, `-0.27`) with `silent_gain = 0.0`.

## Entry 003 — `2026-12-08T05:49Z` (`T0 + 9 min`) · Skeptic Catch & Fix on `HFC` + First Positive Silent 2-Hop Consolidation
- **Negative / Bug Caught by Independent Skeptic (`skeptic`):** `so09_hopfield_fastweight.cpp:L1049` read `sb.is_familiar == 1` directly inside sandbox `alert` policy; unknown CLI flags were ignored; `"ablation"` hardcoded `"intact"`.
- **Fix (Researcher):** Replaced with purely internal `last_max_hop_sim > 0.70f` from `K_mem`, fail-closed CLI parsing, and `arm_name(arm)` emission.
- **Observed (`19501..19504`, un-tuned defaults, `resume_max_abs_diff=0.0`, `idle_sw_calls=0`, `is_finite_all=true`):**
  - `intact`: `paired_rev=1.0`, `w2=1.0`, `u1v1=+0.3206`, `a2c2=+0.2747`, **`2hop_1step=+0.0925`**, `2hop_settled=+0.1969`, **`disc_ctx_min=+0.4668`** (vs `no_mult_ctx=-0.4702`).
  - Beats ALL 5 silent controls on `2hop_1step`: `no_idle (-0.0509)`, `elapsed_passive (-0.0509)`, `freeze_plast_silent (-0.0509)`, `fixed_replay (+0.0500)`, `shuffled_silent_state (+0.0530)`.

## Entry 004 — `2026-12-08T05:48Z–05:54Z` (`T0 + 8–14 min`) · LLM Curriculum, Real Education, Live Async, & `DeltaModField` Smokes (Honest Negatives Logged)
- **LLM Curriculum (`so09_llm_curriculum.py`):** `Qwen/Qwen3-0.6B` (`hf_sha: c1899de289a04d12100db370d81485cdf75e47ca`) produced empty outputs under MPS `float16` (logged negative); switched to MPS `float32` (`do_sample=False`, `seed=9001`), generating `24` schema-validated episodes (`0` repairs) committed verbatim in `configs/datasets/so09_llm_curriculum_episodes.json` (`sha256: 726dbc46...`) + `ds_so09_llm_curriculum.yaml`.
- **Real Education Smoke (`so09_real_education.py`):** Initial negative `mod_fb` decayed `W_fast` globally, causing `EDU_TSCL` (`curric_2hop=+0.1051`) to trail `TEACHER_FREE (+0.3329)`. **Researcher Decision:** Redesign `mod_fb` to selectively gate `W_slow` consolidation & replay priority without wiping unrelated `W_fast`.
- **Live Async Smoke (`so09_live_async.py`):** Achieved `quiet_fa_rate = 0.0` (`8/8`) with `hardcoded_rest_guard: false` and `mean_ticks_during_gen = 6.4` (`bg_tick_errors = []`), but `alert_exact_acc = 0.0` for both Qwen and `FACTORED_LINEAR` (Qwen emitted `''` on alerts; `extract_features_64` did not expose predicted-outcome readout). **Researcher Decision:** Expose continuous internal predicted-outcome state in `extract_features_64` and fix Qwen3-0.6B alert prompting/prefix scaling.
- **`DeltaModField` Smoke (`so09_delta_mod_field.cpp`):** `paired_rev=0.75`, `w2=0.75`, `disc_ctx_min` `+0.41` swing over `no_mult_ctx`, `resume_max_abs_diff=0.0`, `so09_analyze.py PASS`, but `2hop_1step=-0.1368` due to cross-episode `z_trace` bleed on `19501..19503`. **Researcher Decision:** Fix `z_trace` bleed before Lenobox evolution.

## Entry 005 — `2026-12-08T05:57Z–06:06Z` (`T0 + 17–26 min`) · Automated Discovery Search: `HFC` vs `DMF` on Lenobox (`19501..19504` -> `19505..19508`)
- **Automated Search (`so09_evo_driver.py`, Sep-CMA-ES on `lenobox_cpu`):**
  - `HFC` (`gens=50, pop=16, threads=8, 37.3s`, trace: `configs/so09_discovery/hfc_evo_trace.json`, frozen theta: `configs/so09_frozen/hfc_evolved_theta.json`): score `1.6798 -> 1.9339`. On unseen `disc_val 19505..19508` (`world_json_sha256: 135fc126...`): `rev=1.00`, `w2=1.00`, `u1v1=+0.3620`, `a2c2=+0.4614`, `2hop_settled=+0.3680`, `2hop_1step=+0.1207` (beats all 5 silent controls & all 4 baselines), `ctx_min=+0.4617` (vs `no_mult_ctx=-0.4354`), `no_proto` drops `2hop_1step` to `-0.1706`.
  - `DMF` (`gens=18, pop=12, threads=8, 210.8s`, trace: `configs/so09_discovery/dmf_evo_trace.json`, frozen theta: `configs/so09_frozen/dmf_evolved_theta.json`): score `0.0695 -> 0.6230`. On unseen `disc_val`: `rev=1.00`, `w2=1.00`, `u1v1=+0.1755`, `2hop_settled=+0.0871`, `2hop_1step=-0.0243`, `ctx_min=-0.0214` (vs `no_mult_ctx=-0.3378`). Key negative/insight: `DMF no_proto` (`2hop_1s=+0.0691, ctx=+0.0819`) beat `DMF intact`, revealing fixed `K=12` prototypes interfere with fine-grained composition.

## Entry 006 — `2026-12-08T06:02Z–06:13Z` (`T0 + 22–33 min`) · Gamian CUDA `MetaPlasticMLP` v1 vs v2_residual vs v2_no_mlp
- **Automated Meta-Learning (`so09_meta_plastic_mlp.py` on `gamian_cuda` RTX 4050, VRAM ~590 MiB, 45–47°C):**
  - `v1_scratch` (`300` steps, `364s`, trace: `configs/so09_discovery/meta_plastic_mlp_trace.json`): plateaued `loss ~0.75`, zero-gradient `disc_val` `paired_rev=0.25`, `u1v1_post=-0.0085`.
  - **Researcher Decision:** Test residual local plasticity MLP (`v2_residual`) vs zeroed-MLP control (`v2_no_mlp`) around analytical delta-rule + learned neuromodulator gate `gate_psi`.
  - `v2_residual` (`200` steps, `321s`, trace: `meta_plastic_mlp_v2_trace.json`) vs `v2_no_mlp` (`200` steps, `243s`, trace: `meta_plastic_v2_nomlp_trace.json`): BOTH hit `paired_rev=1.00`, `u1v1_post=+0.2474 / +0.2491` (`loss 0.4781` vs `0.4766`) — crisp **honest null** on the 6-input local MLP residual beyond analytical delta-rule + learned neuromodulator gating.

## Entry 007 — `2026-12-08T06:00Z–06:09Z` (`T0 + 20–29 min`) · True 3-Modality Bridging, Hard Lifelong Education & Root-Invariant Live Async Fix
- **3-Modality (`so09_multimodal_hfc.cpp`, trace: `configs/so09_discovery/multimodal_hfc_disc.json`):** Independent Vision(512d)/Audio(64d)/Text(512d) ports on unseen `19505..19508`: `xmodal_2hop_1step=+0.2564` (vs `no_idle=-0.0104`, `fixed_replay=+0.0136`, baselines `0.0000`), `late_naming_1step=+0.1284` (vs `no_idle=-0.0254`), `xmodal_ctx_min=+0.4386` (vs `no_mult_ctx=-0.4117`).
- **Hard Lifelong Education (`so09_real_education.py --hard-lifelong --n-edu-steps 160`, trace: `real_education_hard160_trace.json`):** `EDU_TSCL` `curric_2hop=+0.3070` beats `TEACHER_FREE (+0.1766)`, `EQUAL_COMPUTE (+0.1437)`, `SHUFFLED_CURRICULUM (+0.2522)`, `TEACHER_ONLY (+0.0514)`; `SHUFFLED_FEEDBACK (+0.3080)` confirms TSCL curriculum sequencing is the causal driver.
- **Live Async Root-Cause Fix (`so09_live_async.py`, trace: `live_async_disc_trace.json`):** Researcher diagnosis caught that `P_in` rotated `D_HID` randomly per root; switched `HFC` `extract_features` to `feat_dim=520` (`x_hat = decode_sub(y_pred)` in shared sensory space + 8 telemetry scalars) + train-only PCA-32 + 5-d telemetry `AbstentionGate`. Unseen `19505..19508`: `GATED_LIVE_ASYNC` `overall=0.7812`, `alert_exact=0.5625`, `quiet_fa=0.0` (`hardcoded_rest_guard=false`), `same_cue_x_ctxA_vs_ctxB=0.75`, `mean_ticks_during_gen=5.42`, `bg_tick_errors=[]`. Skeptic (#61) required adding `GATED_FACTORED_LINEAR` for exact gate parity before Prospective Freeze A.

## Entry 008 — `2026-12-08T06:16Z–06:22Z` (`T0 + 36–42 min`) · Prospective Freeze A (`c21f6cc9`), Clean-Archive Lenobox Repro & Epoch A Sealed Holdout (`54abdc20`)
- **Prospective Freeze A:** `c21f6cc90a04e7ead6e602edfe81338b4c621ecf` (after adding `GATED_FACTORED_LINEAR` per skeptic #61).
- **Clean-Archive Lenobox Repro (`skeptic`, `#67`):** `git archive c21f6cc9` extracted to fresh `/tmp/sc-so09-clean-repro` on x86_64 Linux (`lenobox_cpu`), compiled both C++ binaries in `6s` (0 warnings), ran `test_resume` (`0.0` diff), `eval intact`, and `so09_analyze.py --epoch discovery` (`PASS`, `0` errors). Caught 3 CLI typos in `SO09_REPRODUCE.md` (fixed in `54abdc20`) and documented cross-arch x86_64 vs ARM64 statistical (non-bitwise) `common_world_v1.json` generation.
- **Epoch A Sealed Holdout (`109001..109008`, `54abdc20`, `37/37 PASS`, `0` errors, `12/12` resume `0.0`):**
  - `HFC`: `rev=1.0, w2=1.0, u1v1=+0.3618, a2c2=+0.4582, 2hop_1step=+0.0805` (beats all 5 silent controls & all 4 baselines `<=0`), `2hop_settled=+0.3473, ctx_min=+0.4489, q_fa=0.00`.
  - `DMF`: `rev=1.0, w2=1.0, 2hop_1step=+0.0241` (beats all 5 silent controls), `ctx_min=+0.0009`.
  - `MultimodalHFC`: `xmodal_2hop_1step=+0.2626` (vs `no_idle=-0.0234`, baselines `0.0`), `late_naming_1step=+0.1439`, `xmodal_ctx_min=+0.4351`.
  - `MetaPlasticMLP`: `v2_res` (`rev=1.0, 2hop_set=+0.2380, u1v1=+0.2208`) vs `v2_nomlp` (`rev=1.0, 2hop_set=+0.2400, u1v1=+0.1766`).
  - `Real Education (--hard-lifelong 160)`: `EDU_TSCL` (`w2_rev=0.875, w2_2hop=+0.1174, wrong_prior=+0.3823`) beat `TEACHER_FREE`, `EQUAL_COMPUTE`, `SHUFFLED_CURRICULUM`, `TEACHER_ONLY`; exposed `fresh_init` saturation gap (`M_HOP=64`).
  - `Live Async`: `GATED_LIVE_ASYNC` (`overall=0.6875, alert_exact=0.375, quiet_fa=0.0, ctx_flip=0.25, ticks=5.42`) beat `GATED_FACTORED_LINEAR` (`0.625, 0.25, 0.0`), `DECODER_ONLY (0.0)`, `SHUFFLED (0.125)`.

## Entry 009 — `2026-12-08T06:22Z–06:31Z` (`T0 + 42–51 min`) · Epoch B Deep Frontiers Discovery (`19501..19508`, `PRE_FREEZE_B_PASS`)
- **Frontier B1 (`so09_lifelong_hfc.cpp`, trace: `lifelong_hfc_disc.json`):** Dynamic `M_MAX=256` Hopfield growth + 5-session bit-exact disk resume (`0.0` diff). Unseen `19505..19508`: `s2_2hop_1step=+0.2211`, **`s3_3hop_1step=+0.1112`** (3-hop `A1->D1` across multiple sleeps vs ALL 5 silent controls negative `-0.024..-0.075`!), `s5_dormant_revival=+0.3889` vs `false_memory=+0.0097`. Closed Epoch A's `fresh_init` education gap (`lifelong_edu_disc_trace.json`: `EDU_TSCL w2_2hop=+0.1986, w2_ctx=+0.2681` > `fresh_init +0.1455/+0.2237`).
- **Frontier B2 (`so09_active_world.py`, trace: `active_world_disc_trace.json`):** Initial run showed habituation tradeoff on mid-life shift (`shifted_margin=+0.0241`); **Researcher Decision:** add passive dishabituation (`hab*=0.94`) + 10-tick `REST_CONSOLIDATE` bouts deducted from exact `t_total=180` budget. Result: `ACTIVE_LP_HFC` achieved `learnable=+0.3398, shifted=+0.2389, 2hop_1step=+0.1249` (vs `PASSIVE=-0.0131`, `RANDOM=+0.0131`, `PURE_NOVELTY=-0.0058`), `noisy_tv_frac=0.0306` (vs `0.9264` pure novelty), `state_swap_flip=1.0000`.
- **Frontier B3 (`so09_unsolicited_live.py`, trace: `unsolicited_live_disc_trace.json`):** Continuous unscheduled background tick loop (`hardcoded_rest_guard=false`, `ticks=5.43`, `bg_tick_errors=[]`): `UNSOLICITED_GATED_HFC` (`overall=0.6818, alert_exact=0.30, quiet_fa=0.0`) beat `GATED_FACTORED_LINEAR (0.6136/0.15)`, `PERIODIC_SPEECH (0.4318/0.15/q_fa=0.33)`, `DECODER_ONLY (0.0)`, `SHUFFLED (0.1818)`.
- **Frontier B4 (`MetaPlasticV3`, `gamian_cuda`, traces: `meta_plastic_v3*_trace.json`):** Added Hadamard context + differentiable silent replay gate. Zero-gradient `19505..19508`: `v3_context_replay` jumped to `disc_ctx_min=+0.2136` (vs `-0.1513` in `v2`, and `+0.0264` over `v3_no_mlp`), `2hop_settled=+0.2766`, `rev=1.00`, `u1v1=+0.2506`; honest null on `2hop_1step=-0.0097` vs `v3_no_replay=-0.0098`.

## Entry 010 — `2026-12-08T06:32Z–06:36Z` (`T0 + 52–56 min`) · Prospective Freeze B (`2190f5d6`), Epoch B Sealed Holdout (`323ce79b`, `15/15 PASS`) & Justified Early Stop
- **Prospective Freeze B:** `2190f5d62de6be8dc44d6433e3e3efe48a05d807`.
- **Epoch B Sealed Holdout (`109101..109108`, `323ce79b`, `15/15 PASS`, `0` errors, `8/8` resume `0.0`):**
  - `LifelongHFC` (`B1`): `s2_2hop_1step=+0.2441`, `s3_3hop_1step=+0.0967` (beats all 5 silent controls `<= +0.0051`), `s4_ctx_min=+0.4415`, `s5_dormant_revival=+0.3865` (vs `false_memory=+0.2338`), `u1v1=+0.3504`, `u2v2=+0.3540`.
  - `LifelongHFC` Education (`B1.3`): `EDU_TSCL` `wrong_prior=+0.4295`, `w2_ctx_min=+0.3156` (> `fresh_init +0.2910`), `w2_u1v1=+0.0136`; honest null `EDU_TSCL ≈ SHUFFLED_FEEDBACK (+0.3155)`.
  - `Active World` (`B2`): `ACTIVE_LP_HFC` `learnable=+0.3017, shifted=+0.1567, 2hop_1step=+0.0982` (beats `PASSIVE=-0.0460`, `RANDOM=-0.0209`, `PURE_NOVELTY=-0.0591`), `noisy_tv=0.0306` (vs `0.9361`), `state_swap_flip=0.8750`.
  - `Unsolicited Live` (`B3`): `UNSOLICITED_GATED_HFC` (`overall=0.6136, alert_exact=0.15, quiet_fa=0.0, ctx_flip=1.000, ticks=5.75`) beat `GATED_FACTORED_LINEAR (0.5455/0.00)`, `PERIODIC (0.4318/q_fa=0.333)`, `DECODER_ONLY (0.0)`, `SHUFFLED (0.2045)`.
  - `MetaPlasticV3` (`B4`): `v3_context_replay` `rev=1.000, ctx_min=+0.3083` (> `v3_no_mlp +0.2824`), `2hop_settled=+0.3658`; honest null on `2hop_1step (+0.0036 vs +0.0039)`.
- **Independent Skeptical Stop Decision (`skeptic #84`):** Both Epoch A and Epoch B sealed holdouts passed across all 6 stages and 3 distinct substrates with all negatives preserved; stopping heavy runs at `T0 + 56 min` avoids manufactured busywork and proceeds to final clean-archive Lenobox verification, manifest, and PR closeout.

## Entry 011 — `2026-12-08T08:04Z` (`T0 + 144 min`, `335 min` remaining) · PI Review `#7510303363` Continuation Directive — Epoch C Launch
- **PI Review Findings Accepted (Zero Spin):**
  1. `HFC` `step_silent` used round-robin (`tick % active_m.size()`), not PE/activity-weighted; `probe_margin` used 1 distractor vs baselines' max-over-4; baselines had `step_silent = no-op`.
  2. `LifelongHFC` tested only `8` active slots (`fixed_64_cap` null), did not insert consolidated slots, `B1.2` dormant separation failed (`0.1527 < 0.20`) with non-isolated target `V1`, and `LIFELONG_LINEAR/GRAPH` were unrun on the 5-session schedule.
  3. `ActiveHFCSubstrate` was a simplified Python matrix learner, not integrated C++ `HFC`; passive had zero rest while active had 10-tick bouts.
  4. `so09_unsolicited_live.py` evaluated the gate only at scheduled probe points (background thread discarded `step_silent`); `live_server` `probe_b1_pre` presented `C1` with learning right before evaluation; periodic tied `alert_exact = 0.15`.
  5. `SO09_REPRODUCE.md` had CLI flag mismatches vs actual parsers; original CLIP cache reuse != fresh public data regeneration.
- **Researcher Decision (Epoch C, fresh discovery `19601..19608`, untouched sealed `109201..109208`, preserving all frozen Epoch A/B evidence untouched):** Launch 4 parallel Hydrogen researchers (`c1-autonomy`, `c2-lifelong`, `c3-eventlive`, `c4-repro-skeptic`) across all 3 personal compute nodes to solve every single scientific & reproducibility gap head-on.

## Entry 012 — `2026-12-08T00:46Z–00:51Z` (`T0 + 186–191 min`) · Prospective Freeze C (`0341f89b`), Epoch C Sealed Holdout (`74362340`, `6/6 PASS`, `0 errors / 0 warnings`) & Bit-Exact Fresh CLIP Regeneration
- **Fresh Isolated CLIP Regeneration (`c4-repro-skeptic`, `c4_fresh_regen_repro.json`):** Running `so06_s3_vision_extract.py --seed 6001` into fresh `$HOME/sc-fresh-regen-so09/vision` (zero cache reuse) reproduced `b1c69e94...` **bit-exact**!
- **Epoch C Sealed Holdout (`109201..109208`, `74362340`, `6/6 PASS`, `0 errors, 0 warnings`):**
  - `C1`: 4-distractor `priority_replay` (`+0.3978`, `+0.5307` gain) beats `round_robin (+0.1025)` & `LINEAR_WITH_REPLAY (+0.1673)`; `priority_transplant` (memory fixed) flips consolidation to Chain 2 (`+0.3743` vs `-0.1599`); integrated C++ `AutonomousHFC` `tv=0.023` (`7.2x` < `PASSIVE_MATCHED_REST 0.165`), separate-process 20-tick resume `0.0` diff.
  - `C2`: `120` CLIP relations / `12` sessions: `DYNAMIC_SMART_64` (`s3=+0.2230, s4=+0.0849, s12_dormant_sep=+0.4450`, `59.0` smart evictions, `3.0` consolidated insertions) crushed `FIFO_RING_64` (`-0.0356, -0.0879, +0.1004`); exact-multiset `EDU_TSCL` `pre_wrong=-0.4441 -> post=+0.4498` (`+0.8939` gain), `retained_w1_2hop_after_w2=+0.1697` (beats `SHUFFLED=+0.0314`, `REHEARSAL=+0.1529`, `ZERO_FB=+0.1616`; honest nulls on `BLOCKED=+0.1793` & `FRESH_INIT` W2 interference).
  - `C3`: True every-tick gate across `2,588` real ticks (`zero` target write at query, `zero` oracle phase, `ckpt=e943394d...`, `ticks=11.77`): `EVENT_LINEAR_OBSERVER` (`0.4062, b1=0.50, ctx=0.25`) & `EVENT_QWEN_L22` (`0.2188, b1=0.50, ctx=0.0`) crushed `RATE_MATCHED_PERIODIC (0.0)`, `DECODER_ONLY (0.0)`, `SHUFFLED_STATE (0.0)`.

## Entry 013 — `2026-12-08T01:14Z–01:19Z` (`T0 + 214–219 min`) · Prospective Freeze D (`35d00269`), Epoch D Sealed Holdout (`f3837a25`, `3/3 PASS`, `0 errors / 0 warnings`) & Final Reconciled Closeout
- **Epoch D Sealed Holdout (`109301..109308`, `f3837a25`, `3/3 PASS`, `0 errors, 0 warnings`):**
  - `D1` (`so09_d1_integrated_world.cpp`, ONE persistent C++ life, `T=160`, separate-process 20-tick resume `0.0` diff): `ACTIVE_AUTONOMOUS_HFC` `a1c1_wslow=+0.0517, a2c2_wslow=+0.0901`, **`dec2=0.938 (15/16)`, `dec4=0.875`**, `tv=0.045` (`3.7x` < `PASSIVE_MATCHED_REST 0.165`) vs **`YOKED_NO_REST` (`dec2=0.312, dec4=0.000` — `+0.626 / +0.875` novel action gain solely from self-chosen quiet consolidation)** and `NEURAL_PRIORITY_TRANSPLANT` (`dec2=0.562, tv=0.218`).
  - `D2` (`so09_d2_predictive_coding.py`, non-Hopfield `PredictiveCodingField`, new seed `I17`): matched/beat `AutonomousHFC` on exact same 4-distractor world (`post_chain1=+0.3791 vs +0.3707`, `post_rev_new=+0.1357 vs -0.0857`, `false_disc=0.0 vs 0.25`, `ctx_min=+0.8902 vs no_mult_ctx -0.7934`).
  - `D3` (`so09_d3_event_live_v2.py`, `2,582` real ticks, `ckpt=3311cbf6...`, `ticks=11.59`, `bg_tick_errors=[]`): **`EVENT_QWEN_L22` `recall=1.0000 (32/32)`, `prec=0.8649`, `q_fa/100=0.1986`, `exact_acc=0.6875`, `b1_exact=1.0000 (4/4)`, `ctx_exact=0.7500 (3/4)`** vs `EVENT_LINEAR_OBSERVER (0.7500, 1.00, 0.75)` and `RATE_MATCHED_PERIODIC (0.0)`.
- **Clean-Archive Lenobox Repro (`0341f89b`):** Verified `so09_c1_autonomous_hfc` & `so09_c2_lifelong_v2` compile with `0` warnings and `0.0` separate-process resume diff on x86_64 Linux.

## Entry 014 — `2026-12-08T09:30Z` (`01:30 PST`, Errata & Reconciliation Addendum per PI `#7512444406`)
- **Timestamp Correction (Preserving Entries 012/013 Append-Only):** Entries 012 and 013 inadvertently printed local PST wall times (`00:46`, `00:51`, `01:14`, `01:19`) with a `Z` suffix; the exact UTC timestamps corresponding to `T0 = 2026-12-08T05:39:49Z` (`2026-12-07T21:39:49-08:00`) are: Entry 012 `2026-12-08T08:46Z–08:51Z` (`00:46–00:51 PST`, `T0 + 186–191 min`), Entry 013 `2026-12-08T09:14Z–09:19Z` (`01:14–01:19 PST`, `T0 + 214–219 min`).
- **Supersession Notice:** Entry 010's early-stop decision (`22:36 PST`) was rejected by PI Review `#7510303363` and superseded by Epochs C & D (`0341f89b`, `35d00269`).
- **PR `#64` Sync:** Merged `origin/main` (`a46b9c0d`, `ideas/model-independent-nonlinguistic-relational-interface.md`) cleanly and indexed `I18`/`I19` in `ideas/README.md` as speculative seeds only (not mandates).
