# SO-11 Prospective Freeze Specification — Thrust 4 (`so11_e4_endogenous_organ_consult.cpp`, `I24` Stage A)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116401..116416` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e4_endogenous_organ_consult.cpp`
- **Idea Provenance:** Owner seed [I24](../../ideas/endogenous-epistemic-organ-consultation.md) (2026-12-08) + [I18](../../ideas/learner-initiated-latent-dialogue.md) / [I19](../../ideas/model-independent-nonlinguistic-relational-interface.md). Discovery performed on `216401..216404` (`n=4`, M5 Pro, `ckpt_os=4/4` `0.0` diff, `is_finite_all=true`).
- **Sealed Disjoint Roots (`n=16` total):**
  - M5 Pro (`libc++`): `116401..116408` (`n=8`)
  - Lenobox (`libstdc++`): `116409..116416` (`n=8`)
- **Exact Frozen Commands:**
  - Compile (both M5 `clang++` and Lenobox `g++ 15.2.0`):
    `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e4_endogenous_organ_consult.cpp -o build/so11_e4_endogenous_organ_consult`
  - M5 Pro sealed run:
    `./build/so11_e4_endogenous_organ_consult --seed-start 116401 --n-roots 8 --out runs/so11_e4_holdout/e4_organ_consult_m5.json`
  - Lenobox sealed run:
    `./build/so11_e4_endogenous_organ_consult --seed-start 116409 --n-roots 8 --out runs/so11_e4_holdout/e4_organ_consult_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116401..116416`, `n=16`)
1. **H-E4.1 (Endogenous Uncertainty-Triggered Selectivity & Quiet Abstention):** `SC11_ENDOGENOUS_RELIABLE` queries unresolved `A/B` tension at a strictly higher rate than already-resolved `D/E` (`Q_UNR > 2.0 * Q_RES`) while abstaining on `QT_AB >= 0.95` of neutral quiet ticks.
2. **H-E4.2 (Nonlinguistic Cross-Space Assimilation & Post-Withdrawal Persistence vs Matched Random Consultation):** `SC11_ENDOGENOUS_RELIABLE` achieves `BR_ACC >= 0.60`, `PW_ACC >= 0.60` (after permanent `ORGAN_WITHDRAWAL`), and `VA_SGN >= +0.40`, beating BOTH `SC11_NO_ORGAN_NATIVE` (`BR_ACC <= 0.40`) AND matched-budget `SC11_PASSIVE_RANDOM_CONSULT` (`BR_ACC <= 0.40`) by `>= +0.25`, with positive silent mood shift (`MOOD_S > 0.05`) and dormant `C` revival (`DORM_R > NO_ORGAN_NATIVE`).
3. **H-E4.3 (Structural Corruption & Stale-Latency Rejection + Honest Single-Query Plausible-Lie Limit):**
   - `SC11_SHUFFLED_ANCHORS` drops organ trust `W_ORG <= 0.15` (vs `RELIABLE >= 0.35`) with `CORR <= 0.05`.
   - `SC11_STALE_LATENCY_TEST` (`Delta_t=25`) achieves `STL_RJ >= 0.90` and `CORR <= 0.05`.
   - *Honest pre-declared limit:* Under `SC11_MISLEADING_ORGAN` (single-query plausible decoy attractor without external disconfirmation), partial trust/corruption (`W_ORG ~ 0.20..0.35`, `CORR > 0`) is expected and monitored honestly against `SC11_MISLEADING_NO_TRUST_GATE` (`W_ORG ~ 0.88`).
4. **H-E4.4 (Numerical & Separate-OS-Process Checkpoint Integrity):** `is_finite_all = true` across all 7 arms x 16 roots and `ckpt_os = 8/8` (`0.0` max abs diff) on both M5 Pro and Lenobox.
