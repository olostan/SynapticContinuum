# EXP-0012 SO-12 Wave 8B — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `118151..118162` execution)
- **Source:** `src/so12_w8b_retinotopic_clip_scaled.cpp` (adds ONE local biological law to Wave 8A: Turrigiano L1 homeostatic synaptic scaling `sum_j w_dd[d,j] <= 0.45f`, guaranteeing spectral radius `< 1` for all `T -> infinity`)
- **Dataset:** Pinned CIFAR-100 CLIP ViT-B/32 (`pixel_single_zca.bin`, SHA-256 `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`, `480` photographs, `15` known / `5` stranger superclasses, strictly disjoint train vs test photos).
- **Sealed Seeds:** `118151..118162` (`n = 12`, `T = 50,000` uninterrupted ticks; split `118151..118154` on M5 Pro, `118155..118158` on Lenobox, `118159..118162` on Gamian).

## Scientific Questions & Falsifiers

1. **H8B.1 — Homeostatic L1 Synaptic Scaling Cures Wave 8A's `T = 50,000` Runaway Collapse:**
   - Wave 8A (`425d283`, `628ffdf`, `n=12`) prospectively falsified unnormalized `W_dd` at `T=50,000` (`MAC_F1 = 0.0083`, `STR_FP = 1.0000`, `QUIET = 0.346`).
   - **Prediction / Falsifier:** Adding local per-neuron L1 scaling (`sum_j w_dd[d,j] <= 0.45f`) lifts `RETINO_PC_SCALED_FULL` at `T=50,000` to `test_macro_f1 >= 0.52`, `stranger_fp <= 0.42` (matching/beating raw-512-d `KNN 0.4000`), `vis_reapp_acc >= 0.56`, `quiet >= 0.78`, `seize == 0.0`, and `ckpt_os_max_abs_diff == 0.0`.
2. **H8B.2 — Causal Necessity of Top-Down Predictive Feedback Under Scaled Recurrence:**
   - `RETINO_PC_SCALED_FULL` beats `RETINO_PC_SCALED_FF_ONLY` and `RETINO_PC_SCALED_SHAM_NOISE` on held-out `test_macro_f1`, `stranger_fp`, and `quiet`.
