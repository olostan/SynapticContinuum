# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & `SO04_SPEC.md`)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~135 min` (`2h 15m`) elapsed / `~225 min` (`3h 45m`) remaining (`Epoch 3: Checkpoint #1 Sealed Holdout Validation`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `1` active coordinated workload (`task-307`: `ablation65k s=99704` + `holdout65k 99701..99704`), peak RSS `308 MiB`, `0` swaps.

---

## 1. Completed Sealed Holdout Evidence (Freeze `7a943128`, Fresh Untouched Roots `99701..99704`)

1. **Suite B (`fluid_holdout`, `27.72s`, `76 MiB`, `4/4` fresh roots `99701..99704`) — CLAIM 5 FULL PASS:**
   - `SO04_Fluid_Unified` cleared **ALL 5 predeclared floors** (`fin=sw=dose=1` on `4/4`, `dose_ratio=0.9994..1.0017`):
     - Isolated `Pool_B` Oja gain (`>= 3.0×`): **`5.06×, 6.06×, 4.03×, 5.53×`** (mean **`5.17×`** vs `C2_v4 2.05×`).
     - Continuous 2500-step no-reset lifetime: **`latch=0, cutBG=0, maxDur=110–151, IntAcc_arb=1.000`** (`4/4`).
     - Selective emergent-assembly perturbation (`M=256`): **`-16.6%, -21.8%, -31.3%, -15.3%`** (mean **`-21.25%`**) vs Sham **`-4.95%`** (`16.30pp >= 15pp`).
     - Exact matched-dose `tf(S/F)` (`>= 5.0×`): **`92.7×, 63.7×, 356.8×, 69.2×`** (mean **`145.6×`** vs `C2_v4 1.56×`).
     - True endogenous Fluid G2 (`>= 0.25`, `>= 100×` collapse): **`ctxDiff = 0.387, 0.292, 0.572, 0.559`** (mean **`0.452`**) → `cutBGB = 0.00024–0.00109` (**`761×, 267×, 2,375×, 2,335×` collapse** vs `C2_v4 0.6–1.0×`!).
2. **Suite A (`long50k`, `215.47s`, `184 MiB`, `99701..99702`) — CLAIM 3 (50k) PASS:**
   - `SO04_DualComp_P2`: `sw_ok=true`, `723/746` events, `0` latches, `0` unrecovered, `100% b_rec`, AND **`aged50k = 0.8125 / 0.9375`** (mean **`0.8750`**, `mean_a = +0.412`, `phase_4of4 = 1/3`) — crushing `SO03_P2_BGAdapt` (`0.5313`, `+0.127`). `SO03_P1_ModSTP` remains a Pareto specialist on `50k H_trans` (`0.412–0.702`) and `aged50k minA (+0.511)`.
3. **Suite C (`ablation65k`, `99701..99703` complete; `99704` running now) — DOUBLE CAUSAL NECESSITY PROVEN:**
   - `DCP2_intact`: `Aged = 1.000 (min +0.164), 0.812, 0.938` (mean **`0.917`, `mnA = +0.426`**); `G2 = 0.510, 0.507, 0.510` (`8.3×–11.8×` cut collapse); `G4 UB = +0.332, +0.303, +0.113` (mean **`+0.249`**).
   - **`DCP2_no_dend`** collapses on `3/3` roots: `Aged acc 0.917 -> 0.500` (`mnA +0.426 -> +0.206`, `4of4 8 -> 0`)!
   - **`DCP2_no_vip`** collapses on `3/3` roots: `Aged mnA +0.426 -> +0.279` (`minA` crashes to `-0.337, -0.492, -0.491`)!
   - *Note:* `G4 UA` on `V_M, V_N` was `+0.179 / -0.172 / -0.084` while `G4 UB` was strongly positive (`+0.332 / +0.303 / +0.113`) — monitoring full 4-perm `holdout65k` (`Suite D`) closely to diagnose whether `V_M..V_P` reveals a `G4 UA` gap for Epoch 4!

---

## 2. Active & Remaining Validation Queue

- **Running now (`task-307`, ~45 min):** Suite C4 (`ablation65k s=99704`) + Suite D (`holdout65k 99701..99704`, 5 models).
- **Next (~13:15–13:55):** Suite E (`holdout65k_fulllaw`, `--full_law_iti 1`) + Suite F (`holdout256k`, `99801..99802`).
- **Epoch 4 (~14:00–15:40, ~100 min reserved):** Reassess Checkpoint #1 holdouts! If `holdout65k` reveals any remaining gap (e.g., `G4 UA` on Class-3 perms `V_M..V_P`, `Track D` cycling, or `SO04_F12_Quiet` 100% full-law G4), reopen discovery on exposed roots and validate Checkpoint #2 on fresh untouched roots `>= 99901`!
- **Last Safe Checkpoint:** Freeze `7a943128` (pushing Suites A, B, C1–3 now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
