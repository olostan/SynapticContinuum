# SO-11 Prospective Freeze Specification — Thrust 4v2 (`so11_e4v2_epistemic_organ.cpp`, `I24` Mechanistic Follow-Up)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116701..116716` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e4v2_epistemic_organ.cpp`
- **Relation to Preserved E4 (`77ce8a2`, `116401..116416`):** Preserves E4's honest prospective falsification (`H-E4.2`/`H-E4.3` FAIL) byte-for-byte. Tests our exact 3-part mechanistic diagnosis on **brand-new disjoint seeds**: (1) 24-anchor nonlinguistic `I19` channel (lifting cross-space cosine SNR), (2) persistent dendritic working-memory query buffer (`z_qbuf`, `tau ~ 12` ticks, spanning `Delta_t=3..6` latency while rejecting `Delta_t=25` stale replies), and (3) calibrated Schurger epistemic threshold + contiguous-stimulus transition guard.
- **Discovery Provenance:** Exploratory discovery on `216701..216704` (`n=4` M5 Pro; clean `-Wall -Wextra -Werror` on both M5 `clang++` and Lenobox `g++ 15.2.0`; `ckpt_os=4/4` `0.0` diff).
- **Sealed Disjoint Roots (`n=16` total):**
  - M5 Pro (`libc++`): `116701..116708` (`n=8`)
  - Lenobox (`libstdc++`): `116709..116716` (`n=8`)
- **Exact Frozen Commands:**
  - Compile (both M5 `clang++` and Lenobox `g++ 15.2.0`):
    `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e4v2_epistemic_organ.cpp -o build/so11_e4v2_epistemic_organ`
  - M5 Pro sealed run:
    `./build/so11_e4v2_epistemic_organ --seed-start 116701 --n-roots 8 --out runs/so11_e4v2_holdout/e4v2_epistemic_organ_m5.json`
  - Lenobox sealed run:
    `./build/so11_e4v2_epistemic_organ --seed-start 116709 --n-roots 8 --out runs/so11_e4v2_holdout/e4v2_epistemic_organ_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116701..116716`, `n=16`)
1. **H-E4v2.1 (Endogenous Selectivity & Reliable Firing):** `SC11_ENDOGENOUS_RELIABLE` achieves `Q_UNR > 2.5 * Q_RES`, `Q_N >= 1.0`, and `QT_AB >= 0.95`.
2. **H-E4v2.2 (Cross-Space Nonlinguistic Assimilation & Post-Withdrawal Persistence vs Matched Random):** `SC11_ENDOGENOUS_RELIABLE` achieves `BR_ACC >= 0.70`, `PW_ACC >= 0.70` (after permanent `ORGAN_WITHDRAWAL`), `VA_SGN >= +0.45`, `MOOD_S >= +0.08`, and `DORM_R >= 0.60`, beating BOTH `SC11_NO_ORGAN_NATIVE` (`BR_ACC <= 0.30`) AND matched-budget `SC11_PASSIVE_RANDOM_CONSULT` by `>= +0.30` on `BR_ACC`.
3. **H-E4v2.3 (Structural Corruption & Stale-Latency Rejection + Honest Plausible-Lie Limit):**
   - `SC11_SHUFFLED_ANCHORS` drops `W_ORG <= 0.15` (vs `RELIABLE >= 0.45`) with `CORR <= 0.05`.
   - `SC11_STALE_LATENCY_TEST` (`Delta_t=25`) achieves `STL_RJ >= 0.90` with `CORR <= 0.05`.
   - *Honest pre-declared epistemic limit:* Under `SC11_MISLEADING_ORGAN` (single-query plausible-decoy attractor without external world disconfirmation), partial trust/corruption (`CORR > 0`) is expected and monitored honestly against `SC11_MISLEADING_NO_TRUST_GATE` (`W_ORG ~ 0.88`).
4. **H-E4v2.4 (Numerical & Separate-OS-Process Checkpoint Integrity):** `is_finite_all = true` across all 7 arms x 16 roots and `ckpt_os = 8/8` (`0.0` max abs diff) on both M5 Pro and Lenobox.
