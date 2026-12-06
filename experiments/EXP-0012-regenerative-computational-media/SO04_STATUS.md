# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Frozen Checkpoint #1 SHA:** `7a94312801e604016275dedf802e1b8f9f5c06b5` (`0` bytes diff on `src/` & `SO04_SPEC.md`)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~253 min` (`4h 13m`) elapsed / `~107 min` (`1h 47m`) remaining (`Epoch 3: Finalizing Suites E & F`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM); `1` active coordinated workload (`task-339`: Suite E `holdout65k_fulllaw` + Suite F `holdout256k`), peak RSS `308 MiB`, `0` swaps.

---

## 1. Completed Sealed Holdout Results (Freeze `7a943128`, Fresh Untouched Roots `99701..99704`)

### Suite D: `holdout65k` (`N=65,536`, `4` Fresh Roots `99701..99704`, `4` Disjoint Perms `V_M..V_P`)

| Model | `Aged (acc / mnA / minA / 4of4)` | `G2 (ctx / cut)` | `G4 UA (int / cut / pas / shf)` | `G4 UB (int / cut)` | `Track D (int / sham / diff)` |
|---|---|---|---|---|---|
| `M5_REF` | `0.5469 / +0.115 / -0.503 / 0/16` | `0.516 / 0.0015` | `+0.534 / -0.065 / -0.002 / +0.057` | `+0.027 / -0.036` | `0.477 / 0.633 (-0.156)` |
| `SO03_P1_ModSTP` | `0.7344 / +0.302 / -0.249 / 2/16` | `0.097 / 0.0012` | `-0.074 / -0.104 / -0.080 / -0.211` | `-0.092 / -0.064` | `NOT_EXECUTED` |
| `SO03_P2_BGAdapt` | `0.6406 / +0.236 / -0.454 / 2/16` | `0.102 / 0.0030` | `+0.266 / -0.047 / -0.073 / -0.125` | `+0.180 / -0.117` | `0.352 / 0.234 (+0.117)` |
| `P2_NO_BG_ADAPT` | `0.6406 / +0.236 / -0.454 / 2/16` | `0.515 / 0.0000` | `+0.266 / -0.047 / -0.073 / -0.125` | `-0.002 / -0.063` | `0.539 / 0.586 (-0.047)` |
| **`SO04_DualComp_P2`** | **`0.9219 / +0.394 / -0.122 / 11/16`** | **`0.510 / 0.0533`** | **`+0.276 / +0.194 / -0.098 / +0.011`** | **`+0.188 / +0.150`** | **`0.500 / 0.281 (+0.219)`** |

- **Unified Breakthrough:** `SO04_DualComp_P2` simultaneously beats ALL 4 baselines on `Aged_INTACT` (`0.922`, `+18.8pp` over `P1`), `G4 UB` (`+0.188`, #1 of all 5), and `Track D` yoked-sham contrast (`+0.219 >= +0.15`, #1 of all 5 while `M5` and `P2_no_bg` fall below sham!), beats `P1`/`P2`/`CUT`/`PAS`/`SHUF` on `G4 UA` (`+0.276`; honest scope note: above `+0.25` falsifier, below `+0.35` stretch floor), and achieves `5.0×` stronger endogenous G2 (`0.510`, matched-dose `tf=0.000/0.514, dr=1.0026`) than `SO03_P1`/`P2`.
- **Suite C (`ablation65k`, `4/4`):** Double causal necessity proven on `4/4` roots (`no_dend`: `0.938 -> 0.531`, `4of4 12 -> 0`; `no_vip`: `mnA +0.441 -> +0.287`).
- **Suite A (`long50k`, `2/2`):** `SO04_DualComp_P2` `0` latches, `100% b_rec`, `aged50k = 0.8750 (+0.412)` vs `SO03_P2` `0.5313 (+0.127)`.
- **Suite B (`fluid_holdout`, `4/4`):** **Claim 5 FULL PASS** (`Oja 5.17×`, `latch=0`, `IntAcc=1.000`, `Pert -21.25% vs -4.95%`, `tf=145.6×`, endogenous `Fluid G2=0.452`, `267×–2,375×` collapse).

---

## 2. Active & Remaining Schedule (`~1h 47m` remaining)

- **Running now (`task-339`, ~60 min -> ~15:25):** Suite E (`holdout65k_fulllaw`, `--full_law_iti 1`, `99701..99704`) + Suite F (`holdout256k`, `99801..99802`).
- **Closeout (`~15:25–16:14`, ~49 min):** Independent skeptical post-holdout audit (`fluid-analyst`), programmatic table/SHA256 manifest generation (`so04_analyze.py`), `SO04_REPORT.md`, `SO04_NAV_GRAPH.md`, `SO04_LEDGER.md`, final `SO04_STATUS.md`, and justified closeout review.
- **Last Safe Checkpoint:** Commit `ba9b1bc` (pushing complete 4-root `holdout65k` now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
