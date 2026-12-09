# EXP-0012 SO-12 Wave 4A — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117701..117708` execution)
- **Source:** `src/so12_w4a_clip_reciprocal.cpp` (built on frozen `src/sc12_w2_substrates.hpp` `PC_RECIPROCAL` `N=384, N_sens=256, d_in=512`)
- **Dataset:** Pinned CIFAR-100 CLIP ViT-B/32 (`pixel_single_zca.bin`, SHA-256 `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`, `480` photographs, `20` superclasses: `15` known / `5` stranger, strictly disjoint train vs test photos).
- **Sealed Seeds:** `117701..117708` (`n = 8`, `T = 50,000` uninterrupted ticks with irregular ~75% silence; split `117701..117704` on Gamian and `117705..117708` on Lenobox).

## Scientific Questions & Falsifiers

1. **H4A.1 — Real-Photo Visual Reappraisal (`vis_reapp_acc`, `vis_val_gap`):**
   - `PC_W4A_RECIPROCAL_FULL` acquires bonded visual pairs (`A_photo -> B_photo`, neutral) in Phase 1, then receives valence ONLY on `B_photo` in Phase 2 (never seeing `A`). Tested on **unseen held-out photographs of superclass `A`**.
   - **Prediction / Falsifier:** `PC_W4A_RECIPROCAL_FULL` exceeds `DENSE_W1_HEBBIAN` (~`0.50`), `PC_W4A_FEEDFORWARD_ONLY`, and `KNN_EPISODIC_CLIP` (`0.0`) on `vis_reapp_acc` and `vis_val_gap`, while preserving legitimate quiet rest (`quiet >= 0.70` vs `DENSE_W1_HEBBIAN < 0.10`), zero seizure (`seize == 0.0`), and bit-exact mid-life checkpointing (`ckpt == 0.0`).
2. **H4A.2 — Honest Representation Tradeoff on Continuous Real CLIP:**
   - Directly compares `PC_W4A_RECIPROCAL_FULL` open-set `test_macro_f1` and `stranger_fp` against `KNN_EPISODIC_CLIP` on raw 512-d CLIP embeddings, plus Same-Photo Two-Histories divergence (`rel_twin_div` vs `unrel_twin_div`), reporting any honest gap where static raw-512-d `KNN` outperforms sparse random-projection `PC_RECIPROCAL` on static classification while lacking endogenous reappraisal.
