# SO-11 Prospective Freeze Specification — Thrust 5 (`so11_e5_competing_intentions.cpp`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116501..116516` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e5_competing_intentions.cpp`
- **Discovery Provenance:** Exploratory discovery on `216501..216504` (`n=4`, Lenobox `g++ 15.2.0` and M5 `clang++`, clean `-O3 -std=c++20 -Wall -Wextra -Werror -pthread`, `ckpt_os=4/4` `0.0` diff).
- **Sealed Disjoint Roots (`n=16` on Lenobox `g++ 15.2.0`):** `116501..116516`.
- **Exact Frozen Command (Lenobox `g++ 15.2.0`):**
  - Compile: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e5_competing_intentions.cpp -o build/so11_e5_competing_intentions`
  - Sealed run (`n=16`): `./build/so11_e5_competing_intentions --seed-start 116501 --n-roots 16 --out runs/so11_e5_holdout/e5_competing_intentions_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116501..116516`, `n=16`)
1. **H-E5.1 (Efference-Copy Broadcast Habituation Cures E1's Spam / `EM_PR=0.000` Null):** `SC11_COMPETING_FULL` achieves `EM_PR >= 0.20` under strict independent ground truth, beating `SC11_NO_EFFERENCE_HAB` on `EM_PR` (`>= +0.10`) while cutting total quiet emits by `>= 3x`, and beating `SC11_NO_SILENT_STC` and `SC11_GLOBAL_KWTA` (`EM_PR <= 0.05`). *Honest trade-off monitored:* record whether habituation lowers raw discovery recall `D_REC` relative to `NO_EFFERENCE_HAB`.
2. **H-E5.2 (Causal LC-NE Self-Interruption, Zero/Low False Interrupts & Resumption):** `SC11_COMPETING_FULL` achieves `SI_ACC >= 0.65`, `FI_RT <= 0.15`, `NET_I = SI_ACC - FI_RT >= 0.55`, and `RES_AC >= 0.60`, decisively beating `SC11_NO_NE_INTERRUPT` (`SI_ACC <= 0.15`), `REACTIVE_STICKY_POLICY` (`SI_ACC <= 0.15`), and `SC11_GLOBAL_KWTA` (`QT_AB <= 0.10`, `SI_ACC <= 0.45`). *Honest comparator expectation:* Fair symbolic `STRONG_PRIORITY_SCHEDULER` is expected to achieve `~1.000` on `EM_PR`/`SI_ACC`/`RES_AC` with `M_SEP = 0.000`.
3. **H-E5.3 (Quiet Rest, Endogenous Mood & Numerical/Checkpoint Integrity):** `SC11_COMPETING_FULL` maintains `QT_AB >= 0.65`, `M_SEP > 0.15` (vs `NO_SILENT_STC ~ 0.0`), `all_finite = true` across all 7 arms x 16 roots, and `ckpt_os = 16/16` (`0.0` max abs diff).
