# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Last Updated:** `2026-12-06T02:06:00-08:00`
- **Campaign Start:** `2026-12-06T00:03:10-08:00`
- **Soft Horizon / Hard Heavy-Execution Deadline:** `10h` (`2026-12-06T10:03:10-08:00`; +15m non-compute closeout cap `10:18:10-08:00`)
- **Elapsed / Remaining:** `~2h 03m` / `~7h 57m`
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`, Handoff `#issuecomment-7454057183`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`
- **Frozen Candidate SHA:** `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a` (Pre-Freeze Audit: **GO**, `8/8` tests PASS)
- **Research Branch / PR:** `experiment/exp-0012-so03-adaptive-computational-ecology` / `olostan/SynapticContinuum#49`

---

## Current Activity & Run State
- **Phase:** Phase 8 — Fresh Sealed Multi-Scale Holdouts (3 of 5 Suites COMPLETED, Suite D `holdout65k` actively running).
- **Active Run:** Suite D `holdout65k` (`N=65,536`, 4 fresh untouched roots `99501..99504`, `SetQ1/Q2`, `16` pairs `V_I..V_L`, `128` Track D trials/arm; `--max_wall 3600`, OS timeout `3660s`).
- **Queued Next:** Suite E `holdout256k` (`N=262,144`, 4 coupled groups, fresh roots `99601..99602`), then Post-Holdout Independent Audit (`diag-auditor`) and final report/manifest closeout.
- **Host Health & Resources:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM, `448 GiB` free disk), healthy, `0` swaps across all completed suites (`<= 284 MiB` peak RSS).

---

## Completed Fresh Sealed Holdout Suites (Frozen SHA `1b0f718c`)

### Suite A: `long50k` (`N=65,536`, `50,000` Uninterrupted Silent Steps, Fresh Roots `99501..99502`)
- **Resource:** `87.52 s` real, `174.2 MiB` peak RSS, `0` swaps, `0` NaNs, `sw_ok: true`.
- **`SO03_P1_ModSTP`:** `283` / `281` bounded events across 5×10k windows (`[52,57,58,58,58]` / `[52,57,57,57,58]`), **`0` latched**, **`100% b_rec`**, `H = 1.999`, `bgA/B = 0.63/0.60 (R <= 0.022)`, `age=50k` intact `mean_a = +0.249/+0.243 (acc = 0.688/0.625)`.
- **`SO03_P2_BGAdapt`:** `671` / `682` bounded events (`[93,144,144,145,145]` / `[104,144,145,145,144]`), **`0` latched**, **`100% b_rec`**, `H = 2.000`, `bgA/B = 0.80/0.79 (R <= 0.011)`.

### Suite B: `fluid_holdout` (`N=16,384`, Fresh Roots `99501..99504`, `V_I, V_J`, ZERO `A0..A3`/`B0..B3` IDs)
- **Resource:** `48.32 s` real, `82.3 MiB` peak RSS, `0` swaps.
- **`C2_v4_bore_inh`:** `Jaccard = 0.255`, `Oja_mB = 0.0437` vs `NoPlast = 0.0105` (**`4.16×`**), `tf(S/F) = 6.52×`, **`IntAcc = 1.000` (4/4)**, `CUT_BG_A = 0.0`, `CUT_A_TO_B = 0.00000`.
- **`TrackC_Hybrid_070 / 050`:** `AccB = 1.000` (4/4), `Oja_mB = 2.24× / 2.19×`, `tf(S/F) = 2,589× / 3,476×`, `TrackD INTACT = 0.750` vs `SHAM = 0.000`, `CUT_A_TO_B = 0.000` (honest caveat: `CutInter=0.625`, `Pas=1.000`).

### Suite C: `ablation65k` (`N=65,536`, Fresh Roots `99501..99504`, Causal Ablations)
- **Resource:** `773.56 s` (`12.9 min`) real, `283.6 MiB` peak RSS, `0` swaps, `sw_ok: true`, `shuf_dose_ok: true`.
- **Causal Proof of `x_stp` (`P1_MOD_STP`):** `P1_intact` (`Aged minA=-0.068, mnA=+0.315, acc=0.750`) collapses under `P1_no_stp` (`minA=-0.456 [-0.388], mnA=+0.182 [-0.133], acc=0.578 [-17.2%]`), proving `e_slow`-gated STP is the primary causal driver of arbitrary-phase responsiveness at `65k` (while `no_nov` lowers `mnA` to `+0.262`, and `no_bore` is secondary at `65k`: `+0.334`).
- **Causal Proof of `G4 U_B` + Honest Falsification of `bg_b_base` on `65k` Track D:**
  - `P2_intact`: **`G4 UA = +0.486, UB = +0.183`** (vs `cut=-0.031, pas=-0.010, shuf=+0.023`, `10.0×`), **but** `Track D intact = 0.141 < sham = 0.219`.
  - **`P2_no_bg_adapt`:** **`G4 UA = +0.486, UB = +0.187`** (vs `cut=-0.001, pas=-0.036, shuf=+0.080`, `10.0×`) **AND `Track D intact = 0.656`** (beating ALL 6 controls: `sham=0.531, cut_inter=0.469, passive=0.250, no_idle=0.422, open_loop=0.000, cut_a2b=0.000`)! Ablation revealed `bg_b_base` over-subtracted `ctx_sig` at `65k`, whereas `w_drive_gain=0.58` + extended window alone drives both `U_B` and `65k` closed-loop foraging!

---

## Last Safe Checkpoint & Resume Procedure
- **Frozen Candidate Commit:** `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a`
- **Resume Command:** Checkout `experiment/exp-0012-so03-adaptive-computational-ecology`, check `SO03_STATUS.md` and `runs/so03_holdout/`.
