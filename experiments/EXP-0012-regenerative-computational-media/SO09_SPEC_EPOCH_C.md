# EXP-0012 SO-09 Epoch C Prospective Sealed Holdout Specification (`109201..109208`)

- **Date:** `2026-12-08` (`T0 + 185 min`, `~295 min` remaining under original `05:39:49 PST` cutoff)
- **Charter & PI Review:** [`#62`](https://github.com/olostan/SynapticContinuum/issues/62) · [`#62#issuecomment-7507322203`](https://github.com/olostan/SynapticContinuum/issues/62#issuecomment-7507322203) · [`#63#issuecomment-7510303363`](https://github.com/olostan/SynapticContinuum/pull/63#issuecomment-7510303363)
- **Strictly Disjoint Untouched Sealed Root Set (`n=8`):** `109201, 109202, 109203, 109204, 109205, 109206, 109207, 109208` (zero overlap with Epoch A `109001..109008`, Epoch B `109101..109108`, Discovery `19501..19608`, or SO-01..SO-08 `107000..108999`).
- **Frozen Evidence Preserved Untouched:** `runs/so09_epoch_a_holdout/` (`54abdc20`), `runs/so09_epoch_b_holdout/` (`323ce79b`), and all SO-01..SO-08 frozen artifacts (`0` bytes diff).
- **Zero-Exception Audit Rule:** Every Epoch C raw JSON under `runs/so09_epoch_c_holdout/` MUST pass `src/so09_analyze.py --epoch epoch_c --freeze-sha <E_C_FREEZE_SHA>` with **0 errors and 0 warnings** (`commit_sha`, `per_root`, `used_clip==true`, matching `clip_bin_sha256` & `world_json_sha256`, `is_finite_all==true`, `idle_sw_calls==0`, `ckpt_sha256` where applicable, full-state separate-OS-process `resume_max_abs_diff==0.0`).

---

## 1. Predeclared Epoch C Hypotheses, Metrics & Falsifiers (`109201..109208`)

### Track C1 — Equal-Opportunity 4-Distractor Silent Priority & Integrated C++ Autonomous Loop (`so09_c1_autonomous_hfc.cpp` + `so09_c1_replay_baselines.py`)
- **Common Metric & Compute Parity:** Exact same **4-distractor margin** (`cos(pred, tgt) - max(cos(pred, d1..d4))`) across C++ `AutonomousHFC` and all 3 compute-matched replay baselines (`GRAPH_WITH_REPLAY`, `LINEAR_WITH_REPLAY`, `HOPFIELD_ONLY_REPLAY`), with equal `12`-tick 2-hop learned-key offline updates.
- **Predeclared Floors:**
  - **H-C1.1 (Priority-Driven Consolidation > Round-Robin & Causal Transplant):** Under scarce `12`-tick silent budget across 4 competing chains, `priority_replay` achieves positive `post_c1` beating `round_robin`, `no_idle`, `poor_key_replay`, and `shuffled_state`, with `false_discovery_old <= 0.125`; **`priority_transplant`** (memory `W_fast/W_slow/K_mem/V_mem` fixed, Chain 1 priority -> Chain 2) causally flips consolidation to Chain 2 (`post_c2 > post_c1`).
  - **H-C1.2 (Integrated C++ Autonomous Loop vs Yoked & Passive-Matched-Rest):** Real C++ `AutonomousHFC` (no scripted warmup, no Python proxy) achieves lower `noisy_tv_frac` than `PASSIVE_MATCHED_REST` (with equal rest ticks) and beats `TABULAR_LP_POLICY_ONLY` on `a1c1_full`; `NEURAL_PRIORITY_TRANSPLANT` causally degrades `learn_frac` / raises `noisy_tv_frac`. Full-state separate-OS-process disk resume + 20-tick continuation = `0.0` diff.

### Track C2 — 120-Relation 12-Session Capacity Pressure, Isolated Dormant Recall & Exact-Multiset Education (`so09_c2_lifelong_v2.cpp` + `so09_c2_lifelong_baselines.py` + `so09_c2_education_v2.py`)
- **Predeclared Floors:**
  - **H-C2.1 (Real Slot Pressure `120 > 64` + Consolidated Insertion):** Under `120` CLIP-grounded relations over `12` sessions (with actual consolidated-slot insertion during silence & separate-OS-process 20-tick resume `0.0` diff), `DYNAMIC_SMART_64` beats `FIFO_RING_64` on `s3_2hop_1step`, `s4_3hop_1step`, and **`s12_dormant_separation >= +0.25`** (strictly unique Session-1 dormant targets, matched 4-distractors & untrained-cue false-memory controls), and is compared fairly against 12-session `LIFELONG_GRAPH_REPLAY` & `LIFELONG_LINEAR_REPLAY`.
  - **H-C2.2 (Exact-Multiset Real-Substrate Education Under Capacity Pressure):** On `DYNAMIC_SMART_64` (`24` offline `Qwen3-0.6B` episodes vs `160` deterministic scalar feedback events, `teacher_calls_test==0`, `optimizer_frozen_test==true`), `EDU_TSCL` demonstrates positive `pre_wrong_prior -> post_corrected` gain and is compared transparently against `EXACT_MULTISET_SHUFFLED_ORDER`, `EXACT_MULTISET_BLOCKED_ORDER`, `REHEARSAL_SCHEDULER`, `ZERO_FEEDBACK_TSCL`, and `FRESH_INIT` on `retained_w1_2hop_after_w2` & unseen W2 transfer (preserving any honest nulls).

### Track C3 — True Every-Tick Event-Driven Continuous-Stream Expression (`so09_c3_stream_server.cpp` + `so09_c3_true_event_live.py`)
- **Split:** `109201..109204` train -> `109205..109208` unseen test roots (`~2,500+` real ticks evaluated, ZERO target write at query, ZERO oracle phase exposed to runtime, `hardcoded_rest_guard: false`, disclosed `refractory_ticks=8`, saved `.pt` checkpoint + `ckpt_sha256`, `Qwen/Qwen3-0.6B` `float32` MPS `hf_sha=c1899de2...`).
- **Predeclared Floors:**
  - **H-C3.1 (Every-Tick Event Detection & Content Fidelity):** Both `EVENT_LINEAR_OBSERVER` and `EVENT_QWEN_L22` achieve `event_recall >= 0.70`, `event_precision >= 0.60`, `event_exact_acc >= 0.35`, `quiet_fa_per_100_ticks <= 1.0`, `mean_ticks_during_gen > 0`, `bg_tick_errors == []`, and decisively beat `RATE_MATCHED_PERIODIC`, `DECODER_ONLY`, and `SHUFFLED_STATE` on `event_exact_acc` and `same_cue_b1_exact_c1_to_c1new` / `same_cue_x_ctxA_vs_ctxB_exact`.
