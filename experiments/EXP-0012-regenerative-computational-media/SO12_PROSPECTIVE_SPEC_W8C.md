# EXP-0012 SO-12 Wave 8C — Prospective Pre-Run Specification (`T = 200,000` Real-CLIP Longitudinal Stress Test)

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `118181..118184` execution)
- **Source:** Frozen Wave 8B `src/so12_w8b_retinotopic_clip_scaled.cpp` (`15b2c62`, `--ticks 200000`, `N_sens = 512`, `N_deep = 384`, Turrigiano L1 homeostatic scaling `sum_j w_dd[d,j] <= 0.45f`).
- **Dataset:** Pinned CIFAR-100 CLIP ViT-B/32 (`pixel_single_zca.bin`, SHA-256 `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`).
- **Sealed Seeds:** `118181..118184` (`n = 4` on M5 Pro, `T = 200,000` uninterrupted ticks, midpoint OS-process bit-exact checkpoint at `t = 120,000`).

## Prediction & Falsifier
- **H8C.1:** `RETINO_PC_SCALED_FULL` sustains `test_macro_f1 >= 0.52`, `stranger_fp <= 0.40`, `quiet >= 0.78`, `seize == 0.0`, `ckpt_os_max_abs_diff == 0.0`, and `is_finite_all == true` over `T = 200,000` uninterrupted real-photograph ticks (4x Wave 8B), proving zero late-life spectral runaway!
