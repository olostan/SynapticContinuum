# EXP-0012 SO-05 — Wave 2 Preregistered Addendum (`SO05_SPEC_W2.md`, Freeze Checkpoint #2)

- **Purpose:** Prospective validation of Wave 2A's strictly local, assembly-blind **Frey-Morris / Benna-Fusi Metaplastic Protection** (`SO05_2D_STP_v11`, `src/so05_bridge1_v11_metal.mm`: `w_max_hebb = 0.050`, `w_prot_th = 0.025`, `w_prot_leak = 0.02`, spatial `SHAM_IDLE` calibration `sigma=18.0, 1.65x amp`), motivated by Wave 1's diagnosis of idle `wAB` dilution on `ABC=0` roots.
- **Wave 1 Freeze (`d33a8af`) & Artifacts (`runs/so05_holdout/suite_*.json`):** Strictly preserved immutable (`0` bytes diff).
- **Fresh Untouched Wave 2 Sealed Holdout Root Seeds:** **`105101, 105102, 105103, 105104, 105105, 105106, 105107, 105108`** (strictly disjoint from discovery `4001..4004` and Wave 1 `105001..105008`).

## Predeclared Wave 2 Sub-Suites & Pass Floors (`src/so05_bridge1_v11_metal.mm`)

1. **Suite W2-A1 (`N=16,384`, `n=8` roots `105101..105108`, `T_idle=4000`, `B=4` batched + `--cpu-spotcheck` on `105101..105102`):**
   - `idle_sw == 0`, `nans == 0`, `ELAPSED_PASSIVE idle_mean_pa <= 0.001`, `NO_IDLE trans_cut_b <= 0.01` on `8/8`.
   - `SHAM_IDLE` `mean(sham_dose_ratio) in [0.85, 1.25]` and `mean(SHAM_IDLE trans_cut_b) <= 0.015`.
   - **Primary G2a/b Endpoint:** `INTACT_IDLE` `mean(trans_cut_b) >= +0.08`, positive `trans_cut_b` on `>= 6/8` roots, positive `nt_margin` on `>= 6/8` roots, beating `NO_IDLE`, `ELAPSED_PASSIVE`, `SHAM_IDLE`, `Explicit_2Hop`, and `Static_Hebbian`.
   - **CPU Spot-Check:** `|gpu_cutB - cpu_cutB| <= 0.02` on `105101..105102`.
2. **Suite W2-A2 (`N=16,384`, `n=4` roots `105101..105104`, `T_idle=4000`, `--nonadj-perm` `(7,2,5,0,4,8,1,6,3)` + `--cpu-spotcheck`):**
   - Same control invariants; `INTACT_IDLE` `mean(trans_cut_b) >= +0.04` and `>= 2/4` roots positive on both `cutB` and `nt_margin`.
3. **Suite W2-A3 (`N=65,536`, `n=4` roots `105101..105104`, `T_idle=4000`, `B=4` batched):**
   - Same control invariants; `INTACT_IDLE` `mean(trans_cut_b) >= +0.05` and `>= 3/4` roots positive on both `cutB` and `nt_margin`.
