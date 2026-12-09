# SO-12 Prospective Freeze Specification — Wave 2B (`PC_RECIPROCAL` vs `SPARSE_DG` vs `DENSE` + Baselines, `n=16`, `T=50k`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117501..117516` execution).
- **Wave 1 Preservation:** Zero edits to frozen Wave 1 (`db5f38c`, `a4d8e18`, `baf0f7b`).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_w2_substrates.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so12_w2_factorial_benchmark.cpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so12_w2_baselines.cpp`
- **Discovery Provenance (`217501..217508`, `21` factorial configs across M5/Lenobox/Gamian):**
  - Wave 2A falsified Wave 1's candidate diagnosis that dimension `N=144` or lack of dentate sparse expansion alone caused the interference wall: `SPARSE_DG_RECIPROCAL` and `DENSE_MATCHED` collapsed across `N=144..1024`, whereas **negative-feedback Predictive Coding (`PC_RECIPROCAL`)** broke the wall even at `N=144` (`L5E hm=0.7500` two-pool vs `0.3333` single-scale; `EP` lie corruption `0.7500 -> 0.1875`) and peaked at `N=384` (`M4 acc=0.9375, gap=+0.7362, spec=+0.5265, qt=1.0000, actD=4.48%`).
- **Sealed Disjoint Roots (`n=16` total, `T=50,000` 5-era horizon):**
  - M5 Pro (`libc++`): `117501..117508` (`n=8`) — `pc_N384_2P`, `pc_N384_1P`, `pc_N384_2P_FF`, `pc_N384_2P_SHAM`, `pc_N384_2P_FRZ`, `pc_N256_2P`, plus `so12_w2_baselines` (`117501..117516`, `n=16`)
  - Lenobox (`libstdc++`): `117509..117516` (`n=8`) — `pc_N384_2P`, `pc_N384_1P`, `pc_N384_2P_FF`, `pc_N384_2P_SHAM`, `pc_N384_2P_FRZ`, `sparse_dg_N384_2P`, `dense_N384_2P`
  - Gamian (`libstdc++`): `117501..117508` (`n=8`) — `sparse_dg_N384_2P`, `dense_N384_2P`, `pc_N144_2P`, `pc_N144_1P` (exact matched `N=144` Wave-1 comparison!)

## Prospective Hypotheses & Falsifiers (Evaluated on `117501..117516`, `T=50,000`)
1. **H-W2.1 (Negative-Feedback PC Breaks Wave 1's Interference Wall Across Architectures):** At matched `N=384`, `pc_N384_2P` achieves `M4 acc >= 0.80`, `spec >= +0.35`, `qt >= 0.95`, and `L5E hm >= 0.55` over `T=50,000` ticks, decisively beating `sparse_dg_N384_2P` and `dense_N384_2P` (`>= +0.25` on both `M4 acc` and `L5E hm`) as well as `STRONG_GRU` and `ONLINE_MLP_EWC` on `M4 acc`.
2. **H-W2.2 (Causal Reciprocal Feedback, Silent Plasticity & Two-Pool Protection):** `pc_N384_2P` beats `pc_N384_2P_SHAM` by `>= +0.40` on `M4 acc` (and `qt=1.0` vs `<0.3`), beats `pc_N384_2P_FF` and `pc_N384_2P_FRZ` on `M4 gap/spec`, and beats `pc_N384_1P` (and `pc_N144_2P` beats `pc_N144_1P`) by `>= +0.15` on `L5E hm` (reversing Wave 1's `SINGLE_SCALE > TWO_POOL` inversion!).
3. **H-W2.3 (Provisional Lie Disconfirmation & Exact-Yoke Seam Integrity):** `pc_N384_2P` / `pc_N256_2P` reduces `EPIST` misleading corruption by `>= 25 pp` (`mvC <= imC - 0.25`, `wM <= 0.15`), achieves `max_yoked_delivered_diff == 0`, `av_quiet >= 0.98`, `is_finite_all == true`, and `ckpt_os_max_abs_diff == 0.0` on all `16/16` roots. *Honest `R_comm` expectation:* High-`SPEC` 4-context `R_comm` (`>= 0.70`) remains an open test; if `cont_spec < 0.50` on `PC_RECIPROCAL`, record honestly and address directly in Wave 3.
