# EXP-0012 SO-09 Epoch D Prospective Sealed Holdout Specification (`109301..109308`)

- **Date:** `2026-12-08` (`T0 + 214 min`, `~266 min` remaining under original `05:39:49 PST` cutoff)
- **Charter & PI Review:** [`#62`](https://github.com/olostan/SynapticContinuum/issues/62) · [`#62#issuecomment-7507322203`](https://github.com/olostan/SynapticContinuum/issues/62#issuecomment-7507322203) · [`#63#issuecomment-7510303363`](https://github.com/olostan/SynapticContinuum/pull/63#issuecomment-7510303363)
- **Strictly Disjoint Untouched Sealed Root Set (`n=8`):** `109301, 109302, 109303, 109304, 109305, 109306, 109307, 109308` (zero overlap with Epochs A/B/C `109001..109208`, Discovery `19501..19708`, or SO-01..SO-08 `107000..108999`).
- **Frozen Evidence Preserved Untouched:** `runs/so09_epoch_a_holdout/` (`54abdc20`), `runs/so09_epoch_b_holdout/` (`323ce79b`), `runs/so09_epoch_c_holdout/` (`74362340`), and all SO-01..SO-08 frozen artifacts (`0` bytes diff).
- **Zero-Exception Audit Rule:** Every Epoch D raw JSON under `runs/so09_epoch_d_holdout/` MUST pass `src/so09_analyze.py --epoch epoch_d --freeze-sha <E_D_FREEZE_SHA>` with **0 errors and 0 warnings**.

---

## 1. Predeclared Epoch D Hypotheses, Metrics & Falsifiers (`109301..109308`)

### Track D1 — Integrated Inner World: Self-Chosen Quiet Consolidation Driving Novel Future Action Decisions (`so09_d1_integrated_world.cpp`)
- **Predeclared Floors:**
  - **H-D1.1 (Quiet Consolidation -> Novel Future Decision):** In ONE single persistent C++ `AutonomousHFC` life (`T=160`, zero scripted warmup, zero host-supplied sleep phase, 4-distractor margin, separate-OS-process 20-tick resume `0.0` diff), `ACTIVE_AUTONOMOUS_HFC` achieves **`dec2 >= 0.625`** and **`dec4 >= 0.500`** on novel `A1` vs `A2` fast 1-step `W_slow` action decisions (NEVER paired with `C1_SAFE`/`C2_HAZARD` during training!), decisively beating **`YOKED_NO_REST`** (exact same observation sequence, no-plasticity rest) by `>= +0.35`, with lower `noisy_tv_frac` than `PASSIVE_MATCHED_REST`, and causal degradation under **`NEURAL_PRIORITY_TRANSPLANT`**. Report `LINEAR_WITH_REPLAY` and `GRAPH_WITH_REPLAY` honestly.

### Track D2 — Genuinely Distinct Alternative Architecture: `PredictiveCodingField` vs `AutonomousHFC` (`so09_d2_predictive_coding.py`)
- **Predeclared Floors:**
  - **H-D2.1 (Non-Hopfield Hierarchical Predictive Coding):** On the exact same 4-distractor Epoch D common world (`109301..109308`), `PredictiveCodingField` (`priority_replay`, zero Hopfield K/V slot bank) achieves positive `post_chain1_2hop_wslow > 0` (beating `no_idle`), positive `ctx_min > 0` (beating `no_mult_ctx`), `false_discovery_old <= 0.125`, and is compared head-to-head against `AutonomousHFC` (`priority_replay`) on every metric.

### Track D3 — Every-Tick Continuous-Stream `EVENT_QWEN_L22` v2 vs `EVENT_LINEAR_OBSERVER` (`so09_d3_event_live_v2.py`)
- **Split:** `109301..109304` train -> `109305..109308` unseen test roots (`~2,600` real ticks evaluated, ZERO target write at query, ZERO oracle phase on `step_tick`, `hardcoded_rest_guard: false`, disclosed `refractory_ticks=8`, disclosed out-of-fold `linear_prefix_bridge=true`, saved `.pt` ckpt + `ckpt_sha256`, `bg_tick_errors=[]`).
- **Predeclared Floors:**
  - **H-D3.1 (Every-Tick Recall, Precision & Content Fidelity):** Both `EVENT_QWEN_L22` and `EVENT_LINEAR_OBSERVER` achieve `event_recall >= 0.75`, `event_precision >= 0.70`, `quiet_fa_per_100_ticks <= 0.50`, `event_exact_acc >= 0.35`, `mean_ticks_during_gen > 0`, decisively crushing `RATE_MATCHED_PERIODIC`, `DECODER_ONLY`, and `SHUFFLED_STATE`; report `EVENT_QWEN_L22` vs `EVENT_LINEAR_OBSERVER` honestly (including `same_cue_b1_exact_c1_to_c1new` and `same_cue_x_ctxA_vs_ctxB_exact`).
