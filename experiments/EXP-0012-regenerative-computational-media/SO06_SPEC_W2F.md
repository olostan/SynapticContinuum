# EXP-0012 SO-06 — Wave 2F Prospective Sealed Holdout Specification (`SO06_SPEC_W2F.md`)

- **Freeze Checkpoint:** Wave 2F Prospective Freeze (committed & pushed before running untouched holdout roots `106101..106108`).
- **Source & Backend:** `src/so06_s6_multisession_v2.cpp` (unmasked cross-session 2-hop composition, `N=8192`, binary checkpoint save/reload across S1/S2/mid-S3, `PermissionGate`, `IdleSW == 0`) on **`lenobox_cpu`** (`n=8` untouched roots `106101..106108` -> `runs/so06_w2_holdout/w2_f_s6_cross_session.json`) + `Qwen/Qwen3-0.6B` expression audit (`106101..106104` -> `runs/so06_w2_holdout/w2_f_qwen.json`).
- **Prospective Pass Floors:**
  1. `IdleSW == 0`, `PermEnf == 1.000` on `8/8` roots.
  2. `INTACT_S6_CONTINUUM`: `S3_F1 >= 0.90`, `A_F1 (cross-session 2-hop) >= 0.85`, `S3_Brier <= 0.15`, `Q_Rout >= 0.95`, `FA_A2 <= 0.10`, `A3_Acq >= 0.90`.
  3. Beats `Stateful-Episodic-kNN (cap=64, k=5)` on `A_F1` by `>= +50 pp` and on `S3_Brier` by `<= -0.30`.
  4. `NO_PERSIST_RESET == 0.000`, `SHUFFLED_STATE == 0.000`, `FREEZE_PLAST A_F1 <= 0.10`.
  5. `Qwen/Qwen3-0.6B` expression fidelity (`106101..106104`): `INTACT haz_gt_match >= 0.70` vs `SHUFFLED_STATE <= 0.05`.
