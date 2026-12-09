# SO-11 Prospective Freeze Specification — Thrust 1 (`so11_e1_endogenous_life.cpp`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116101..116116` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e1_endogenous_life.cpp`
- **Discovery Provenance:** Exploratory discovery & pre-freeze adversarial audit performed on `216101..216104` (`n=4`). All 3 audit blockers (`k`-WTA threshold parity, independent ground-truth `EM_PR` + symmetric baseline emit, `QT_AB` zero-masking) and baseline handicaps (`EXPLICIT_BAYES_FILTER`, `STRONG_GRU_POLICY`) were resolved prior to this freeze.
- **Sealed Disjoint Roots (`n=16` total):**
  - M5 Pro (`libc++`): `116101..116108` (`n=8`)
  - Lenobox (`libstdc++`): `116109..116116` (`n=8`)
- **Exact Frozen Commands:**
  - Compile (both M5 `clang++` and Lenobox `g++ 15.2.0`):
    `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e1_endogenous_life.cpp -o build/so11_e1_endogenous_life`
  - M5 Pro sealed run:
    `./build/so11_e1_endogenous_life --seed-start 116101 --n-roots 8 --out runs/so11_e1_holdout/e1_endogenous_life_m5.json`
  - Lenobox sealed run:
    `./build/so11_e1_endogenous_life --seed-start 116109 --n-roots 8 --out runs/so11_e1_holdout/e1_endogenous_life_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116101..116116`)
1. **H-E1.1 (Local E/I vs Global $k$-WTA Quiet Rest & Mood Polarity):** `SC11_ENDOGENOUS_EI` achieves `QT_AB >= 0.70` and positive silent mood separation `M_SEP > 0.0`, while `SC11_GLOBAL_KWTA` fails quiet rest (`QT_AB <= 0.15`) and/or shows inverted mood polarity (`M_SEP < 0`). *Falsifier:* `SC11_GLOBAL_KWTA` matches `SC11_ENDOGENOUS_EI` on `QT_AB` within `0.15` or `SC11_ENDOGENOUS_EI` fails `QT_AB >= 0.70`.
2. **H-E1.2 (Causal Necessity of Quiet STC & Causal Potency of Tonic Mood):**
   - `SC11_ENDOGENOUS_EI` achieves `TW_DV >= 0.75` and beats `SC11_NO_STC_SILENCE` by `>= +0.40` on `TW_DV` (with `M_SEP` collapsing near `0` under `NO_STC_SILENCE`).
   - `SC11_MOOD_TRANSPLANT` (swapping ONLY `mu_mood` before `A_ambig`, weights & input fixed) flips choice polarity on `>= 75%` of roots (`TX_FL >= 0.75`).
3. **H-E1.3 (Probe 1B Unrewarded Curiosity & Noisy-TV Rejection vs Reactive Baseline):** `SC11_ENDOGENOUS_EI` achieves `NSY_TV <= 0.10`, `SAT_AB >= 0.90`, and `SHF_D >= +0.15`, decisively beating `REACTIVE_MLP_NO_INNER` (`NSY_TV >= 0.50`, `SAT_AB <= 0.20`). *Honest parity expectation:* Fair `STRONG_GRU_POLICY` and `EXPLICIT_BAYES_FILTER` are expected to match or exceed `SC11_ENDOGENOUS_EI` on Probe 1A `TW_DV` and Probe 1B `SHF_R`/`NSY_TV`, while lacking endogenous tonic mood (`M_SEP = 0.0`, `TX_FL = 0.0`).
4. **H-E1.4 (Honest Pre-Declared Null on `EM_PR` & Exact OS Checkpointing):** Under independent ground-truth `EM_PR`, `SC11_ENDOGENOUS_EI` is expected to remain near `0.0` (honest falsification of unhabituated quiet emission without post-broadcast satiation). `is_finite_all = true` across all arms and `ckpt_os_max_abs_diff = 0.0` on all 8/8 roots per node.
