# SO-11 Prospective Freeze Specification — Thrust 7 (`so11_e7_qwen_latent_organ.cpp`, `I19`/`I24` Stage B)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116801..116816` execution).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so11_e7_qwen_extract.py`
  - `experiments/EXP-0012-regenerative-computational-media/src/so11_e7_qwen_latent_organ.cpp`
  - `experiments/EXP-0012-regenerative-computational-media/configs/datasets/ds_so11_e7_qwen06b_l14.yaml`
- **Pinned Local Model & Hidden-State Organ:** `Qwen/Qwen3-0.6B` (`local_files_only=True`, snapshot SHA `c1899de289a04d12100db370d81485cdf75e47ca`, Layer 14 of 28, `d=1024`, zero runtime text decoding). Extracted binary `qwen06b_l14_organ.bin` SHA-256 `a36565eb0a2581c83e4b2920bd7d7f721d0f1f63d18ebf7e01a56456c5016f8f` (fail-closed verified in C++).
- **Strict Concept-Pair Holdout Split:** Discovery (`216801..216804`, `n=4`) used concept pairs `0..7`; Sealed (`116801..116816`, `n=16`) uses **strictly disjoint held-out real semantic pairs `8..15`** (`--split sealed` or seed-determined sealed split in `so11_e7_qwen_latent_organ.cpp`).
- **Exact Frozen Command (M5 Pro `clang++`):**
  - Compile: `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e7_qwen_latent_organ.cpp -o build/so11_e7_qwen_latent_organ`
  - Sealed run (`n=16`, held-out pairs `8..15`):
    `./build/so11_e7_qwen_latent_organ --seed-start 116801 --n-roots 16 --out runs/so11_e7_holdout/e7_qwen06b_latent_organ_m5.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116801..116816`, `n=16`, Held-Out Real Pairs `8..15`)
1. **H-E7.1 (Real `Qwen3-0.6B` L14 Nonlinguistic Assimilation & Withdrawal Persistence vs Counterfactual Packet/Timing Controls):** `SC11_QWEN_RELIABLE` achieves `BR_ACC >= 0.70`, `PW_ACC >= 0.60` (after permanent `ORGAN_WITHDRAWAL`), `DORM_R >= 0.65`, `MOOD_S >= +0.06`, and `QT_AB >= 0.95`, beating `SC11_NO_ORGAN_NATIVE`, `SC11_PASSIVE_RANDOM_QWEN`, and `SC11_BLANK_PACKET_QWEN` by `>= +0.40` on `BR_ACC`.
2. **H-E7.2 (Causal Attribution to Continuum History, Not `Qwen3-0.6B`):** In `SC11_SAME_INPUT_DIFF_HISTORY` (identical `Qwen3-0.6B` L14 organ + identical sensory cue `X_A_ambig`, differing only in acquired twin history), `twin_hist_div >= 0.70` and `twin_val_diff >= +0.60`.
3. **H-E7.3 (Structural Corruption & Stale-Latency Rejection + Honest Plausible-Lie Limit):**
   - `SC11_SHUFFLED_ANCHORS_QWEN` drops `W_ORG <= 0.15` (vs `RELIABLE >= 0.35`) and adds `<= +0.05` corruption above `NO_ORGAN_NATIVE`.
   - `SC11_STALE_LATENCY_QWEN` (`Delta_t=25`) achieves `STL_RJ >= 0.90` and adds `<= +0.05` corruption above `NO_ORGAN_NATIVE`.
   - *Honest pre-declared epistemic limit:* `SC11_MISLEADING_QWEN` (plausible semantic decoy in `Qwen3-0.6B` space without external world disconfirmation) is expected to induce substantial corruption (`CORR >= 0.35`), honestly documenting that internal coherence alone cannot refute a plausible LLM lie without external disconfirmation.
4. **H-E7.4 (Numerical & OS-Process Checkpoint Integrity):** `is_finite_all = true` across all 8 arms x 16 roots and `ckpt_os = 16/16` (`0.0` max abs diff).
