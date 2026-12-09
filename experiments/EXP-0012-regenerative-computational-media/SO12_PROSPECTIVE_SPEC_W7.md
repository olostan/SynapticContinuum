# EXP-0012 SO-12 Wave 7 — Prospective Pre-Run Specification (`T = 500,000` Half-Million-Tick Stress Test)

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117681..117688` execution)
- **Source:** Frozen Wave 3 `src/so12_w3_competing_inner_life.cpp` (`--mode long200k --ticks 500000`, `PC_RECIPROCAL` `N=384`, 10 shifting eras = 20 orthogonal patterns at 50,000 ticks/era, prefix-matched checkpoints at `125k / 250k / 500k` + bit-exact OS-process checkpoint at midpoint `t = 250,000`!).
- **Sealed Seeds:** `117681..117688` (`n = 8` uninterrupted 500,000-tick lifetimes; split `117681..117684` on Lenobox and `117685..117688` on Gamian).

## Scientific Questions & Falsifiers

1. **H7.1 — Half-Million-Tick Uninterrupted Durability (`T = 500,000`):**
   - `PC_W3_MUSHROOM_PROTECTED_200K` (zero passive decay + local mushroom-spine structural protection `imp_d` on `w_val_mat`, `w_sd_mat`, `w_ds_mat`) maintains non-trivial 10-era harmonic mean retention (`hm_500k >= 0.55`), `seize == 0.0`, `dead <= 0.08`, `ckpt_os_max_abs_diff == 0.0` at `t = 250,000`, and `is_finite_all == true`, while `PC_W2_PASSIVE_DECAY_200K` collapses (`hm_500k <= 0.15`, `dead >= 0.25`).
