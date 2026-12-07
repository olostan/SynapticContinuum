# EXP-0012 SO-06 — Wave 2A Prospective Sealed Holdout Specification (CUDA `N=65,536` Frontier, `SO06_SPEC_W2_CUDA.md`)

- **Freeze Checkpoint:** Wave 2A Prospective Freeze (committed & pushed **before** executing any untouched Wave 2 holdout root `106101..106108`).
- **Untouched Wave 2 Sealed Holdout Roots:** `106101..106108` (disjoint from discovery `6001..6004` AND Wave 1 `106001..106008`).
- **Backend:** `gamian_cuda` (RTX 4050 `sm_89`, `--fmad=false`, `cudaDeviceScheduleBlockingSync`, `memcheck`/`initcheck` 0 errors, `finite_audit == true`).

---

## Suite W2-A — 3-Chain Simultaneous Multi-Concept Capacity at `N = 65,536` (`so06_cuda_multichain.cu`)
- **Law:** `SO06_Endo2Comp_MultiChain` (`eta_fast=1.60, ltd_rate=2.20`, 3 simultaneous `A_k->B_k->C_k` chains `{0,1,2},{3,4,5},{6,7,8}`, zero host bumps, `idle_sw == 0`).
- **Sub-suites:**
  - `W2-A1`: `N=65,536`, default layout, **`n=8` untouched roots (`106101..106108`)** -> `runs/so06_w2_holdout/w2_a1_multichain65k.json`.
  - `W2-A2`: `N=65,536`, spatially interleaved unseen permutation `{4,8,1,6,0,7,2,5,3}`, **`n=4` untouched roots (`106101..106104`)** -> `runs/so06_w2_holdout/w2_a2_multichain65k_perm.json`.
- **Prospective Pass Floors:**
  1. `idle_sw == 0` and `finite_audit == true` on 100% of roots.
  2. `W2-A1`: `INTACT_IDLE cutB_mean >= 0.10`, `>= 2.0x NO_IDLE`, `>= 1.8x SHAM_IDLE`; `lesAC_mean <= 0.02` (`>=90%` direct-edge elimination); `nt_mean > NO_IDLE nt_mean`; `trans_intact >= 80%` of `NO_IDLE`; `1hop >= 70%` of `NO_IDLE`; `>= 20/24` individual chains positive (`cutB_k > 0`).
  3. `W2-A2`: `INTACT_IDLE cutB_mean >= 0.09`, `>= 1.8x NO_IDLE`, `>= 1.8x SHAM_IDLE`; `lesAC_mean <= 0.02`; `trans_intact >= 80%`; `>= 10/12` individual chains positive.

## Suite W2-B — Unified Single-Parameter `Pool_G` v2 at `N = 65,536` (`so06_cuda_initiative_v2.cu`)
- **Law:** `SO06_EndoInit_PoolG_v2` (ONE single parameter vector `I_rest=0.22, w_hab=0.65, I_base=0.16, w_fat=0.32, eta_hab=0.009`, `sens_active`-gated, zero external EMA/LP/clock, zero port bias) evaluated across ALL THREE G2c predicates simultaneously!
- **Sub-suites (`N_pa = 65,536`, `256×256` torus):**
  - `W2-B1`: Part 1 (`T=4800`, 540-step P0 pre-exposure), **`n=8` untouched roots (`106101..106108`)** -> `runs/so06_w2_holdout/w2_b1_65k_part1.json`.
  - `W2-B2`: Sharpened Causal Attribution (`SHAM_ZEROED` vs `WE_ONLY_SWAP` vs `FAST_ONLY_SWAP` vs `FREEZE_PLAST`, `pre=720`), **`n=8` untouched roots (`106101..106108`)** -> `runs/so06_w2_holdout/w2_b2_65k_causal.json`.
  - `W2-B3`: `Exp C` Mid-Lifetime 4th Novel Port (`T=6400`, `P3` opens at `t=3200`), **`n=8` untouched roots (`106101..106108`)** -> `runs/so06_w2_holdout/w2_b3_65k_expc.json`.
- **Prospective Pass Floors (ALL THREE must pass on the SAME parameterization):**
  1. `W2-B1`: `Endo util_per_1k_sw > UniformRandom` AND `> ArgmaxNovelty`; `Endo p1_recall >= UniformRandom`; `Endo NoisyTV < UniformRandom`.
  2. `W2-B2`: `SHAM_ZEROED Early900 (P0-P1) < 0` AND `WE_ONLY_SWAP Early900 (P0-P1) > 0` with pure weight-swap swing `>= +15 pp`, while `FAST_ONLY_SWAP` does NOT reverse (`< 0`).
  3. `W2-B3`: `Endo p3_recall >= UniformRandom` (`>= +15%` relative advantage) AND `P3` is the #1 most-explored sensory port post-3200 (`Rest >= 0.30`).
