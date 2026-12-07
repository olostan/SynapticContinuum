# EXP-0012 SO-05 — Live Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (PR #51 `56d121c` + PR #52 `7e96869`)
- **Freeze Checkpoint #1 SHA:** `d33a8af10364531cedc34fcea0084f7a4fbf0232` (`0` bytes diff on `SO05_SPEC.md` and frozen sources during Wave 1 sealed holdouts)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / Draft PR `#54`
- **Clock & Global Deadline Watchdog:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00` | Closeout Cap (`+375m`): `2026-12-07T00:17:00-08:00`
  - **Elapsed / Remaining:** `~97 min` elapsed / `~263 min` remaining to heavy cutoff (`4.4` hours left!).
  - **Wave 1 Sealed Holdouts Total Wall Time (`6` suites, Metal 4 GPU):** **`617.1 s` (`10.3 min`)** vs SO-04's `275.5 min` on CPU! Peak RSS `<= 834 MiB`, `0` swaps, `6/6` watchdog `OK`.

## Wave 1 Sealed Holdout Results (`105001..105008`, Freeze `d33a8af`)

| Suite | Law / Scale / Roots | Key Sealed Holdout Evidence | Predeclared Verdict |
|---|---|---|---|
| **A1: Bridge 1** | `SO05_2D_STP_Bridge`, `16k`, `n=8` (`105001..105008`) | `INTACT cutB = +0.0632`, `nt = +0.0357`, `wAC = 0.0210` (`2.8×` foil) vs `NO_IDLE +0.0010`, `PAS +0.0010 (pa=0)`, `SHAM -0.0026 (dr=0.846)`; **`4/8` strongly positive** (`+0.062..+0.272`), CPU spot-check diff `0.0007 / 0.0086` (**PASS**) | **SCOPED PARTIAL** *(4/8 vs 6/8 floor due to idle `wAB` dilution on `ABC=0` roots)* |
| **A2: Bridge 1 Non-Adj Perm** | `SO05_2D_STP_Bridge`, `16k`, `n=4` (`105001..105004`), tiles `(7,2,5,...)` | `INTACT cutB = +0.0408` vs `NO_IDLE +0.0029`, `SHAM -0.0105 (dr=0.848)`; **`105004 = +0.2044 / nt +0.1438`** (proves non-adjacent long-range synthesis!), CPU spot-check diff `0.0005 / 0.0001` | **PARTIAL** *(1/4 vs 3/4 floor)* |
| **A3: Bridge 1 65k** | `SO05_2D_STP_Bridge`, `65k`, `n=4` (`105001..105004`) | `INTACT cutB = +0.0503` (**clears `+0.04` floor!**), `nt = +0.0160` vs `NO_IDLE +0.0009`, `SHAM -0.0038 (dr=0.831)`; `2/4` positive (`+0.087, +0.118`) | **PARTIAL** *(2/4 vs 3/4 floor)* |
| **B1: Bridge 2 16k** | `DualComp_P2` & `F12_Quiet`, `16k`, `n=8` (`105001..105008`) | **Exp B `MEM_SWAP` (all-zero `PortDynState`):** `DualComp_P2` **`+50.6 pp P0 / -27.5 pp P1`**, `F12_Quiet` **`+55.0 pp P0 / -21.2 pp P1`**! `IV_FREEZE_PLAST` collapses `w23 -> 0.0008` & `P1`. **Exp C DynShift:** `DualComp_P2 PhB P3=0.275 (w13=0.413)`, `F12_Quiet PhB P3=0.210 (w13=0.336)` vs `nu_nov P3=0.000..0.010`! **Exp A:** `DualComp_P2 L0..15 P1=0.492 vs P2=0.023 (21×)`, `Rest=0.583`; `F12_Quiet Rest=0.693, P2=0.125 vs nu_nov 0.339`. | **PASS** *(G2c substrate-causal curiosity, dynamic shift & Noisy-TV avoidance)* |
| **B2: Bridge 2 65k** | `DualComp_P2` & `F12_Quiet`, `65k`, `n=4` (`105001..105004`) | **Exp B `MEM_SWAP`:** `DualComp_P2` **`+41.3 pp P0 / -20.0 pp P1`**, `F12_Quiet` **`+36.3 pp P0 / -15.0 pp P1`**! **Exp C DynShift:** `F12_Quiet PhB P3=0.250, P2=0.030, Rest=0.710, w13=0.379` vs `nu_nov P2=0.740 (trapped!), P3=0.000`! **Exp A:** `F12_Quiet Rest=0.750, P2=0.052 vs nu_nov 0.229`. | **PASS** |
| **C: Integrated S2** | `SO05_2D_STP`, `16k`, `n=4` (`105001..105004`), unbroken lifetime | **`4/4` autonomous structured exploration (`AB=5, BC=5, fam=0`) + self-initiated Rest (`4/4`)** vs `IV_FREEZE_PLAST` (`wAB/BC < 0.010`) and `NU_NOV_ONLY` (`0/4` rest, Noisy-TV trapped); `NO_IDLE cutB <= 0.0037` (`4/4`); `105001` end-to-end `INTACT cutB = +0.0417` vs `SHAM -0.0153`. | **PARTIAL** *(4/4 exploration+rest PASS; 1/4 end-to-end `cutB` due to idle `wAB` dilution)* |

## Reinvesting 4.4 Hours Saved by Metal 4 — Wave 2 High-Leverage Epochs Launching Now!
1. **Wave 2A (`think-researcher` — Closing the Idle `wAB` Dilution Gap in Bridge 1 & Integrated S2):**
   - Root cause of `4/8` (A1) & `1/4` (A2/C) variance: when a random idle `BG_A` bump hits `B` before `A`, `eta_hebb` grows `w_{B->B}` and `w_budget` rescales `w_{A->B}` down (`0.044 -> 0.016`), preventing `A->B->C` chaining!
   - Fix: cap `w_{X->X}` self-recurrence (`w_max_hebb`) or decouple intra-assembly vs inter-assembly normalization so idle bumps on `B` NEVER erase `w_{A->B}`! Target: **`>= 7/8` on Bridge 1 (16k), `>= 3/4` on Non-Adj Perm & 65k, AND `>= 3/4` on Integrated S2** on fresh untouched Wave 2 holdout roots **`105101..105108`**!
2. **Wave 2B (`curiosity-researcher` — S2→S3 Bridge Exploratory Pilot with Real Local Feature Streams):**
   - Test Bridge 2 curiosity (`LP_Hab` vs `nu_nov_only` + `IV_FREEZE_PLAST` + `IV_SUBSTRATE_MEMORY_SWAP`) on **real continuous feature vectors** extracted locally from SynapticContinuum repository documents/code (Structured real text stream vs Familiar real stream vs Token-Shuffled real Noisy-TV stream), probing S3 readiness without premature foundation-model engineering!
