# SO-12 Prospective Freeze Specification — Line 1 (`E1`: Reciprocal Multi-Region Continuum + `T=50k` Endurance)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117101..117116` or `117151..117158` execution).
- **Source Files:**
  - `experiments/EXP-0012-regenerative-computational-media/src/sc12_reciprocal_continuum.hpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so12_e1_reciprocal_life.cpp`
- **Discovery Provenance:** Exploratory discovery & spectral-stability diagnosis performed strictly on `217101..217104` (`e1_disc_v1..v18`) and `217151..217152`.
- **Sealed Disjoint Roots:**
  - **Core Reciprocal Study (`n=16` total):**
    - M5 Pro (`libc++`, Apple clang 21): `117101..117108` (`n=8`)
    - Lenobox (`libstdc++`, g++ 15.2.0): `117109..117116` (`n=8`)
  - **Longitudinal `T=50,000`-Tick 5-Era Study (`n=8` total):**
    - Gamian (`libstdc++`, g++ 15.2.0): `117151..117158` (`n=8`, `T=50,000`, OS-ckpt at `t=25,000`)
- **Exact Frozen Commands:**
  - Compile (all nodes): `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so12_e1_reciprocal_life.cpp -o build/so12_e1_reciprocal_life`
  - M5 Pro: `./build/so12_e1_reciprocal_life --mode core --seed-start 117101 --n-roots 8 --out runs/so12_e1_holdout/e1_reciprocal_m5.json`
  - Lenobox: `./build/so12_e1_reciprocal_life --mode core --seed-start 117109 --n-roots 8 --out runs/so12_e1_holdout/e1_reciprocal_lenobox.json`
  - Gamian: `./build/so12_e1_reciprocal_life --mode long50k --ticks 50000 --seed-start 117151 --n-roots 8 --out runs/so12_e1_holdout/e1_long50k_gamian.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `117101..117116` & `117151..117158`)
1. **H-E1.1 (Reciprocal Coupling & Silent Plasticity Causal Necessity):** `SC12_RECIPROCAL_FULL` achieves `recip_val_gap >= +0.80` and `spec_gap >= +0.80` (`100%` specificity vs `Z_distractor`), beating `SC12_FEEDFORWARD_ONLY` ($W_{D\to S}=0$), `SC12_DECOUPLED_REGIONS`, `SC12_SHAM_NOISE_COUPLING`, and `SC12_FREEZE_SILENT_PLAST` by `>= +0.50` on `recip_val_gap` and `spec_gap`. *Falsifier:* Any of those 4 ablations matches `SC12_RECIPROCAL_FULL` within `0.50` or `SC12_RECIPROCAL_FULL` fails `spec_gap >= +0.80`.
2. **H-E1.2 (Local E/I Legitimate Silence, Mood Transplant & Noisy-TV Rejection):** `SC12_RECIPROCAL_FULL` achieves `quiet_rest_frac >= 0.85`, `mood_tx_flip >= 0.75`, `noisy_tv_frac <= 0.10`, and `satiation_abstain >= 0.90`, decisively beating `SC12_GLOBAL_KWTA` (`quiet_rest_frac <= 0.10`, `noisy_tv_frac >= 0.25`, `satiation_abstain <= 0.10`). *Honest baseline expectation:* `EXPLICIT_GRAPH_REPLAY` is expected to lead raw `recip_val_gap` (`~2.00`) while having `mood_tx_flip = 0.0`, and `STRONG_GRU_POLICY` is expected to trail on unprompted 2-hop silent reappraisal.
3. **H-E1.3 (Timing of Reciprocal Formation — Honest Diagnostic):** `SC12_INTERVENE_COLLISION` (clamping $D\to S = 0$ only during Phase 3 silence, not during Phase 2 inter-episode quiet gaps) tests whether reciprocal shortcuts form predominantly during Phase 3 vs. Phase 2 quiet gaps (pre-declared open diagnostic; parity with `SC12_RECIPROCAL_FULL` indicates Phase-2 quiet-gap formation, whereas drop indicates Phase-3 formation).
4. **H-E1.4 (`T=50,000` Longitudinal Bounded Stability & Bit-Exact OS Checkpointing):** On Gamian (`117151..117158`), `SC12_TWO_POOL_50K` maintains `seize_frac == 0.0`, `dead_frac == 0.0`, `is_finite_all == true`, and `ckpt_os_max_abs_diff == 0.0` across all `8/8` roots (and all `16/16` core roots). *Honest capacity check:* If 5-era `HM_ret_plast` remains low (`< 0.25`) under dense ReLU overlap in 144 units, preserve as an honest multi-era interference boundary rather than tuning post-freeze.
