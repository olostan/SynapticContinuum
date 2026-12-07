# EXP-0012 SO-06 — Wave 2C Prospective Sealed Holdout Specification (`SO06_SPEC_W2C.md`)

- **Freeze Checkpoint:** Wave 2C Prospective Freeze (committed & pushed **before** running untouched holdout roots `106101..106108`).
- **Untouched Wave 2 Sealed Holdout Roots:** `106101..106108` (`n=8`).

---

## Suite W2-C — S3 "Experiences Precede Words" & "Late Language Attachment" (`so06_s3_late_naming.cpp`)
- **Backend:** `m5_heavy` (M5 Pro, `clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off`).
- **Protocol (`VISION.md` Commitments #1 & #6, `N=8192`, `CLIP ViT-B/32` separate `[img,0]/[0,txt]` channels, `n=8` untouched roots `106101..106108` -> `runs/so06_w2_holdout/w2_c_late_naming.json`):**
  - Phase 1: unlabeled visual chains (`Img_A -> Img_B -> Img_C`, zero text).
  - Phase 2: late text naming (`Txt_C`) paired ONLY with `Img_C`.
  - Phase 3: silent endogenous consolidation (`idle_sw == 0`) + held-out unseen visual `Img_A' -> Txt_C'` evaluation (`3-way chance = 0.333`).
- **Prospective Pass Floors:**
  1. `total_idle_sw == 0` and `finite_audit == true` on `8/8` roots.
  2. `INTACT_IDLE Img_A'->Txt_C' >= 0.90` AND `INTACT_IDLE > NO_IDLE` (`>= +3 pp`) AND `INTACT_IDLE > SHAM_IDLE` (`>= +3 pp`).
  3. `WEIGHT_TRANSPLANT >= 0.90` (within `<= 0.05` of `INTACT_IDLE`).
  4. `NO_PRELINGUISTIC <= 0.45`, `TEMPORALLY_SCRAMBLED <= 0.45`, `FAST_STATE_ONLY <= 0.50` (`INTACT_IDLE` exceeds each by `>= +40 pp`).

## Suite W2-E — S6 Domain #2: Real English Text Multi-Session Persistent Continuum (`so06_s6_text_domain.cpp`)
- **Backend:** `m5_heavy` (M5 Pro, `BAAI/bge-small-en-v1.5` 384-d ZCA text streams, `n=8` untouched roots `106101..106108` -> `runs/so06_w2_holdout/w2_e_s6_text.json`).
- **Protocol:** 3 sequential changing sessions with binary checkpoint save/reload to disk, mid-Session-3 interruption/recovery, silent between-session consolidation (`idle_sw == 0`), `PermissionGate`, vs `NO_BETWEEN_IDLE`, `SHAM_BETWEEN_IDLE`, `NO_PERSIST_RESET`, `FREEZE_PLAST`, `SHUFFLED_STATE`, `Stateful-Episodic-kNN`, `Online-Linear-Replay`.
- **Prospective Pass Floors:**
  1. `IdleSW == 0`, `PermEnf == 1.000` on `8/8` roots.
  2. `INTACT_S6_TEXT`: `S3_F1 >= 0.80`, `S3_Brier <= 0.30`, `Q_Rout >= 0.75`, `Q_Haz <= 0.05`, `C1_Ret >= 0.90`, `C2_Rev >= 0.80`.
  3. Beats `Stateful-Episodic-kNN` on `S3_Brier` (`<= -0.10`) and `Q_Rout` (`>= +0.50`); beats `Online-Linear-Replay` on `S3_Brier` (`<= -0.10`).
  4. `NO_PERSIST_RESET == 0.000`, `SHUFFLED_STATE <= 0.05`, `FREEZE_PLAST <= 0.50`.
