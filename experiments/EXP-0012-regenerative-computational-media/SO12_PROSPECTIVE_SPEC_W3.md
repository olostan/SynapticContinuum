# EXP-0012 SO-12 Wave 3 — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117601..117658` execution)
- **Source:** `src/so12_w3_competing_inner_life.cpp` (built on frozen `src/sc12_w2_substrates.hpp` `PC_RECIPROCAL` `N=384`)
- **Sealed Seeds (disjoint from Wave 1 `117101..117408` and Wave 2B `117501..117516`):**
  - Mode A (`competing`) & Mode C (`rcomm4`): `117601..117616` (`n = 16` roots)
  - Mode B (`long200k`, `T = 200,000` uninterrupted ticks, 10 shifting eras = 20 orthogonal patterns): `117651..117658` (`n = 8` roots, split `117651..117654` on M5 Pro and `117655..117658` on Lenobox)

## Scientific Questions & Falsifiers

1. **H3.1 — Competing Concurrent Internal Processes & Silent-Convergence-Initiated `R_comm` (`competing`, `n=16`):**
   - While engaged in ongoing familiar `Stream 1 (+0.4)`, a brief neutral cue (`Cue_B`, `valence = 0.0`) triggers silent 2-hop propagation (`Cue_B -> Mid_B -> Threat_Y (-1.0)`) during 90 ticks of pure silence (ZERO sensory cue at interruption or emission time).
   - **Success / Falsification:** `PC_W3_FULL` achieves `SI_ACC >= 0.80`, `FI_RT <= 0.10` on matched neutral `Cue_N -> Mid_N -> Safe_Y`, `RES_AC >= 0.75`, `SIL_EM >= 0.75` with `SIL_FA <= 0.10`, `QT_AB >= 0.90`, `ckpt_os_max_abs_diff == 0.0`, AND causal dissociations:
     - `PC_W3_NO_NE_INTERRUPT`: `SI_ACC == 0.0` & `RES_AC == 0.0`,
     - `PC_W3_NO_EFFERENCE_HAB`: `SPAM` significantly higher than `PC_W3_FULL` (`>= 2x`),
     - `PC_W3_SHAM_NOISE`: `FI_RT` spikes & `QT_AB` collapses,
     - `PC_W3_ABLATE_RCOMM`: `SIL_EM == 0.0`.
2. **H3.2 — Local Mushroom-Spine Protection over `T = 200,000` Uninterrupted Ticks (`long200k`, `n=8`, 10 eras = 20 patterns):**
   - `PC_W3_MUSHROOM_PROTECTED_200K` (zero passive decay `mat_decay = 1.0` + local per-unit structural importance `imp_d` stabilizing `w_val_mat`, `w_sd_mat`, `w_ds_mat` on consolidated engram units) vs `PC_W2_PASSIVE_DECAY_200K` (`mat_decay = 0.99992`, no mushroom protection).
   - **Success / Falsification:** `PC_W3_MUSHROOM_PROTECTED_200K` exceeds `PC_W2_PASSIVE_DECAY_200K` on `HM_200k` and `E1_200k` across 10 eras (20 patterns), with `Seize == 0.0`, `ckpt_os_max_abs_diff == 0.0` at midpoint `t = 100,000`, and `is_finite_all == true`.
3. **H3.3 — Competitive Localized 4-Context `R_comm` on `PC_RECIPROCAL` (`rcomm4`, `n=16`):**
   - Solves Wave 2B's open 4-context `R_comm` specificity gap (`0.11..0.28`) on sparse `PC_RECIPROCAL (N=384)` using strictly local sparse receptive fields (`RF=192/384`), lateral competition, homeostatic L2 scaling, and developmental babbling maturation.
   - **Success / Falsification:** `PC_W3_RCOMM_CONTINGENT` exceeds `PC_W3_RCOMM_EXACT_YOKED` on both `SPEC` and `MI_BIT` with `max_yoked_delivered_diff == 0`, `STILL_FACE` `SF_BST > 1.05`, `AVERSIVE` `AV_QT >= 0.95`, and `ABLATE_IN` `AV_QT == 1.00`.
