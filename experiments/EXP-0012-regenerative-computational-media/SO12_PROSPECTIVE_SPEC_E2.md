# SO-12 Prospective Freeze Specification — Line 2 (`E2`: Reciprocal Inner-Life $\to$ Native $R_{\text{comm}}$ + Exact Yoked & I26 Expression Seam)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117201..117216` execution).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_organ_interface.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_reciprocal_continuum.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so12_e2_reciprocal_comm.cpp`
- **Discovery Provenance:** Exploratory runs strictly on `217201..217204` (`e2_disc_v1..v16`). Discovery revealed an honest **incompatibility/interference boundary**: when attached to the shared 12x12 `SC12_RECIPROCAL_CONTINUUM` sheet without SO-11 E6's dedicated context-separated affect law, `SC12_COMM_CONTINGENT` achieves exact delivered-multiset yoking (`diff=0`), aversive legitimate silence (`AV_QT=1.0000`), and `0.0` OS-ckpt parity, **but** fails to separate 4 overlapping contexts (`SPEC ~ 0.18–0.30, MI ~ 0.02 bits`). We prospectively freeze this exact integrated substrate to test both positive disposition properties AND rigorously document the negative transfer/integration boundary!
- **Sealed Disjoint Roots (`n=16` total):**
  - Lenobox (`libstdc++`): `117201..117208` (`n=8`)
  - Gamian (`libstdc++`): `117209..117216` (`n=8`)
- **Exact Frozen Commands:**
  - Compile: `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e2_reciprocal_comm.cpp -o build/so12_e2_reciprocal_comm`
  - Lenobox: `./build/so12_e2_reciprocal_comm --seed-start 117201 --n-roots 8 --out runs/so12_e2_holdout/e2_rcomm_lenobox.json`
  - Gamian: `./build/so12_e2_reciprocal_comm --seed-start 117209 --n-roots 8 --out runs/so12_e2_holdout/e2_rcomm_gamian.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `117201..117216`)
1. **H-E2.1 (Exact Delivered-Multiset Yoking & Bit-Exact OS Checkpointing):** `max_yoked_delivered_diff == 0` across all `16/16` roots (closing SO-11 E6's approximate-yoke caveat), `is_finite_all == true`, and `ckpt_os_max_abs_diff == 0.0` on all `16/16` roots.
2. **H-E2.2 (Learned Aversive Legitimate Silence Without Fixed Speaking Reward):** `SC12_COMM_AVERSIVE` achieves `av_quiet >= 0.98` (near-total voluntary suppression of emissions under aversive sensory return), decisively quieter than `SC12_COMM_CONTINGENT` (`av_quiet <= 0.92`, `nov_rt >= 0.08`).
3. **H-E2.3 (Contingent Repertoire Specificity & Still-Face Burst on Shared 12x12 Substrate — Pre-Declared Stress Test):** `SC12_COMM_CONTINGENT` is tested against `spec >= 0.60`, `mi_bits >= 0.50`, and `sf_burst >= 1.25x` vs `SC12_COMM_EXACT_YOKED` and `SC12_SHUFFLED_MATCHED_RATE`. *Falsifier (anticipated from discovery):* If `SC12_COMM_CONTINGENT` remains near chance (`spec < 0.40`, `mi_bits < 0.25`) on the shared 12x12 sheet, record as an **honest prospective falsification** demonstrating that naive sparse-RF attachment of $R_{\text{comm}}$ to an unseparated shared ReLU sheet does not reproduce SO-11 E6's single-sheet `SPEC=0.8207`.
