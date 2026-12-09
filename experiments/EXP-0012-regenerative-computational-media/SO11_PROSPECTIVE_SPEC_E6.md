# SO-11 Prospective Freeze Specification — Thrust 6 (`so11_e6_communicative_region.cpp`, `I25`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116601..116616` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e6_communicative_region.cpp`
- **Idea & Literature Provenance:** Owner seed [I25](../../ideas/adaptive-communicative-region-and-babbling.md) (2026-12-08); Goldstein, King & West (2003, *PNAS*); Goldstein, Schwade & Bornstein (2009, *Child Dev.*); Venditti et al. (2023, *Adv. Child Dev. Behav.*); Ölveczky et al. (2005, *PLoS Biol.*). Discovery performed on `216601..216604` (`n=4` on M5 & Gamian, `ckpt_os=4/4` `0.0` diff, `is_finite_all=true`).
- **Sealed Disjoint Roots (`n=16` total):**
  - Gamian (`g++ 15.2.0`): `116601..116608` (`n=8`)
  - Lenobox (`g++ 15.2.0`): `116609..116616` (`n=8`)
- **Exact Frozen Commands (both Gamian and Lenobox `g++ 15.2.0`):**
  - Compile: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e6_communicative_region.cpp -o build/so11_e6_communicative_region`
  - Gamian sealed run: `./build/so11_e6_communicative_region --seed-start 116601 --n-roots 8 --out runs/so11_e6_holdout/e6_communicative_region_gamian.json`
  - Lenobox sealed run: `./build/so11_e6_communicative_region --seed-start 116609 --n-roots 8 --out runs/so11_e6_holdout/e6_communicative_region_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116601..116616`, `n=16`)
1. **H-E6.1 (Goldstein 2003 Contingent vs Yoked-Noncontingent Pre-Linguistic Shaping, Zero Speaking Reward):** `SC11_COMM_CONTINGENT` achieves 2-fold CV specificity `SPEC >= 0.60`, permutation-corrected mutual information `MI_B >= 0.75` bits, and novel-context communicative transfer `NOV_RT >= 0.08`, decisively beating `SC11_COMM_YOKED` (`SPEC <= 0.35`, `MI_B <= 0.15`, `NOV_RT <= 0.02`), `SC11_COMM_NO_SENSORY_LOOP` (`MI_B <= 0.15`, `NOV_RT <= 0.02`), `SC11_WHOLE_MIND_DECODER_CONTROL` (`MI_B <= 0.25`), and `RANDOM_BABBLE_BASELINE` (`MI_B <= 0.25`).
2. **H-E6.2 (Goldstein 2009 Still-Face Extinction Burst & Habituation):** When the partner abruptly goes silent (`T_sf=300`), `SC11_COMM_CONTINGENT` exhibits an extinction burst (`SF_E > LATE_R` and `SF_BST >= 1.25x`, with `SF_E >= 0.15`) followed by habituation (`SF_L <= SF_E`), whereas `SC11_COMM_YOKED` (`SF_E <= 0.03`), `SC11_COMM_UNRESPONSIVE` (`SF_E <= 0.03`), `SC11_COMM_AVERSIVE` (`SF_E <= 0.03`), and `SC11_WHOLE_MIND_DECODER_CONTROL` (`SF_BST <= 1.20x`) do not.
3. **H-E6.3 (History-Dependent Legitimate Silence vs Whole-Mind Decoder):** Under `UNRESPONSIVE` and `AVERSIVE` histories, the adaptive communicative region settles into legitimate silence (`NOV_RT <= 0.02`, `AV_QT >= 0.98`), beating `SC11_WHOLE_MIND_DECODER_CONTROL` (`AV_QT <= 0.97`) and `RANDOM_BABBLE_BASELINE` (`AV_QT <= 0.97`) which cannot suppress emission based on sensory consequences.
4. **H-E6.4 (Numerical & Separate-OS-Process Checkpoint Integrity):** `is_finite_all = true` across all 7 arms x 16 roots and `ckpt_os = 8/8` (`0.0` max abs diff mid Still-Face `t=1550`) on both Gamian and Lenobox.
