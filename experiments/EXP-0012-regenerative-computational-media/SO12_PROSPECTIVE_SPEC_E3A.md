# SO-12 Prospective Freeze Specification — Line 3A (`E3A`: Provisional Epistemic Consultation on Shared 12x12 Substrate)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117301..117316` execution).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_organ_interface.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_reciprocal_continuum.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so12_e3_epistemic_verify.cpp`
- **Discovery Provenance:** Exploratory runs strictly on `217301..217304` (`e3a_disc_v1..v15`). Discovery confirmed `100%` stale rejection (`STL_RJ=1.0000`), shuffled-anchor trust drop (`W_ORG0=0.1400`), `0.0` OS-ckpt parity, and `100%` endogenous `INSPECT` firing — while honestly revealing a 4-pair ReLU overlap interference ceiling (`BR_ACC ~ 0.44` vs `NO_ORGAN 0.44`) on the shared 12x12 `SC12_RECIPROCAL_CONTINUUM` sheet.
- **Sealed Disjoint Roots (`n=16` total):**
  - Lenobox (`libstdc++`): `117301..117308` (`n=8`)
  - Gamian (`libstdc++`): `117309..117316` (`n=8`)
- **Exact Frozen Commands:**
  - Compile: `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e3_epistemic_verify.cpp -o build/so12_e3_epistemic_verify`
  - Lenobox: `./build/so12_e3_epistemic_verify --seed-start 117301 --n-roots 8 --out runs/so12_e3_holdout/e3a_epistemic_lenobox.json`
  - Gamian: `./build/so12_e3_epistemic_verify --seed-start 117309 --n-roots 8 --out runs/so12_e3_holdout/e3a_epistemic_gamian.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `117301..117316`)
1. **H-E3A.1 (I26 Seam Hygiene: Stale Rejection, Shuffled-Anchor Rejection & OS-Ckpt Parity):** `SC12_STALE_LATENCY` achieves `stale_rej == 1.0000`; `SC12_SHUFFLED_ANCHORS` lowers `w_org_src0 <= 0.25`; `is_finite_all == true` and `ckpt_os_max_abs_diff == 0.0` across all `16/16` roots.
2. **H-E3A.2 (Provisional Lie Disconfirmation on Shared 12x12 Sheet — Pre-Declared Stress Test):** `SC12_PROVISIONAL_VERIFY_RELIABLE` and `SC12_PROVISIONAL_VERIFY_MISLEADING` are tested against `br_acc >= 0.75` and `corrupt_rate <= 0.20` (vs `SC12_IMMEDIATE_COMMIT_MISLEADING` `corrupt_rate >= 0.65`). *Falsifier (anticipated from discovery):* If 4-pair simultaneous storage in the shared 12x12 sheet caps `br_acc < 0.60` across both verified and unverified arms, record as an **honest prospective falsification** of multi-pair readout capacity on the shared 12x12 sheet (contrasted directly with `E3B`'s clean provisional lie-disconfirmation).
