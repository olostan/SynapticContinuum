# EXP-0012 SO-06 — Wave 1 Prospective Sealed Holdout Specification (`SO06_SPEC_W1.md`)

- **Freeze Checkpoint:** Wave 1 Prospective Freeze (committed & pushed **before** executing any untouched holdout root `106001..106008`).
- **Base `main` SHA:** `c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1`
- **Global Heavy Cutoff:** `2026-12-07T16:14:36Z` (`08:14:36 PST`, `SO06_DEADLINE.json`)
- **Untouched Sealed Holdout Roots:** `106001..106008` (never run during discovery `6001..6004`).
- **Backend Non-Confounding Rule:** Every treatment and its matched controls/baselines execute on the **same backend and machine**.

---

## Suite W1-A — S2 / G2a-b: Endogenous Non-Destructive Thinking (`SO06_Endo2Comp`)
- **Source & Backend:** `src/so06_cuda_thought_endo.cu` (`Makefile.cuda`, `CUDA_ARCH=sm_89`, `--fmad=false`, `cudaDeviceScheduleBlockingSync`) on **`gamian_cuda`** (RTX 4050; `memcheck`/`initcheck` 0 errors, 1-step CPU parity `0`, 5-step `3.58e-7`).
- **Sub-suites:**
  - `W1-A1`: `N=16,384` (`128×128`), default layout, `t_idle=2000`, **`n=8` roots (`106001..106008`)**.
  - `W1-A2`: `N=16,384`, genuinely unseen arrangement permutation `{4,8,1,6,0,7,2,5,3}`, `t_idle=2000`, **`n=4` roots (`106001..106004`)**.
  - `W1-A3`: `N=65,536` (`256×256` torus), default layout, `t_idle=2000`, **`n=4` roots (`106001..106004`)**.
- **Prospective Pass Floors (mean across roots, per-root JSON saved):**
  1. `idle_sw == 0` (zero host bumps / zero sensory writes in idle) and `finite_audit == true` on 100% of roots.
  2. `INTACT_IDLE cutB - NO_IDLE cutB >= +0.10` AND `INTACT_IDLE cutB >= 1.5 * SHAM_IDLE cutB`.
  3. Direct `A→C` edge lesion eliminates `>= 90%` of `cutB` (`lesAC <= 0.02`).
  4. Non-destructive uncut recall preservation: `trans_intact >= 80%` of `NO_IDLE` AND `1hop >= 75%` of `NO_IDLE`.
- **Falsifier:** Any `idle_sw > 0`, NaN/Inf, `INTACT cutB <= SHAM cutB`, or uncut recall collapsing below 70%.

## Suite W1-B — S2 / G2c: Substrate-Embedded Initiative & Pure Weight-Swap Causality (`SO06_EndoInit_PoolG`)
- **Source & Backend:** `src/so06_cuda_initiative.cu` (`sm_89`, `--fmad=false`, `memcheck`/`initcheck` 0 errors, 1-step parity `0`) on **`gamian_cuda`** (RTX 4050).
- **Sub-suites (`N_pa = 65,536`, `256×256` torus, zero external EMA/LP/clock, zero port bias):**
  - `W1-B1`: Part 1 (`T=4800`, 540-step P0 pre-exposure, `Endo_Substrate` vs `UniformRandom` & `ArgmaxNovelty`), **`n=8` roots (`106001..106008`)**.
  - `W1-B2`: Sharpened Causal Attribution (`SHAM_ZEROED` vs `WE_ONLY_SWAP` vs `FAST_ONLY_SWAP` vs `FREEZE_PLAST`, `pre=720`, `sens_active`-gated), **`n=8` roots (`106001..106008`)**.
  - `W1-B3`: `Exp C` Mid-Lifetime 4th Novel Port (`T=6400`, `P3` opens at `t=3200`), **`n=4` roots (`106001..106004`)**.
- **Prospective Pass Floors:**
  1. `W1-B1`: `Endo_Substrate util_per_1k_sw > UniformRandom` AND `> ArgmaxNovelty`; `Endo NoisyTV < UniformRandom`; `finite_audit == true`.
  2. `W1-B2`: `SHAM_ZEROED` `Early900 (P0 - P1) < 0` AND `WE_ONLY_SWAP` sign-reverses `Early900 (P0 - P1) > 0` with pure weight-swap swing `>= +15 pp`, while `FAST_ONLY_SWAP` does NOT reverse (`Early900 (P0 - P1) < 0`).
  3. `W1-B3`: `Endo_Substrate p3_recall >= UniformRandom p3_recall` while maintaining `Rest >= 0.40`.

## Suite W1-C — S3 / G3: Real-World Perception Bridge (`SO06_S3_Perception`)
- **Source & Backend:** `src/so06_s3_holdout_runner.cpp` (`g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off`) on **`lenobox_cpu`** (Ryzen 5 PRO 12T, 28 GiB RAM).
- **Cached Frozen Encoders (outside repo, SHA-256 verified):** `BAAI/bge-small-en-v1.5` (384-d real English sentences) and `openai/clip-vit-base-patch32` (512-d Vision+Text, separate `[img,0]/[0,txt]` channels).
- **Sub-suites:**
  - `W1-C1`: Default cross-domain (`text_bge_small` + `vision_clip_crossmodal` + `vision_pool_g_bridge`), **`n=8` roots (`106001..106008`)**.
  - `W1-C2`: 2nd independent permutation + heavy test noise (`--perm-rev --test-noise 0.25`), **`n=4` roots (`106001..106004`)**.
- **Prospective Pass Floors:**
  1. `total_idle_sw == 0`, `finite_audit == true`.
  2. `W1-C1`: `text_bge_small` `INTACT_IDLE 2hop >= 0.50`, `vision_clip_crossmodal` `INTACT_IDLE 2hop >= 0.85` (beating encoder-only & 1-step baselines); `WEIGHT_TRANSPLANT` matches `INTACT_IDLE` within `<= 0.05` and exceeds `FAST_STATE_ONLY` & `TEMPORALLY_SCRAMBLED` by `>= +20 pp`.
  3. `W1-C1` & `W1-C2`: `vision_pool_g_bridge` `WE_ONLY_SWAP` sign-reverses (`< 0` vs `SHAM_ZEROED > 0`) on `>= 6/8` (`W1-C1`) and `>= 3/4` (`W1-C2`) roots.

## Suite W1-D — S4 / G4: Continuous Education, Teacher Withdrawal & Endogenous 2-Hop Bridging (`SO06_S4_Education`)
- **Source & Backend:** `src/so06_s4_multihop.cpp` on **`lenobox_cpu`** (Ryzen 5 PRO 12T).
- **Real Teacher Provenance:** Local frozen `Qwen/Qwen3-0.6B` (`hf_sha: c1899de289a04d12100db370d81485cdf75e47ca`, 108 train-only queries, `TQ_P2=0, TQ_P3=0`, `idle_sw=0`).
- **Sub-suites (BOTH `M1_MANIPULATED_CONTROL` and `M2_QWEN3_UNFILTERED`):**
  - `W1-D1`: `N_pa = 8,192` (`K_rec=384`), **`n=8` roots (`106001..106008`)**.
  - `W1-D2`: `N_pa = 16,384` (`K_rec=512`), **`n=4` roots (`106001..106004`)**.
- **Prospective Pass Floors (both M1 & M2):**
  1. 1-hop retention & revision: `B_All >= 0.90`, `B_D2 >= 0.90`.
  2. Endogenous 2-hop bridging: `INTACT_IDLE A_All >= 0.65`, beating `NO_IDLE` by `>= +12 pp`, `CONSOL_ONLY_NOWAVE` by `>= +10 pp`, `SHAM_IDLE` by `>= +3 pp`, and all continual-learning baselines (`Passive-kNN`, `Recency-kNN`, `Online-Linear/MLP`) by `>= +20 pp`.
  3. Durable storage: `WEIGHT_TRANSPLANT A_All >= 0.60`, while `FREEZE_PLAST` collapses (`A_All <= 0.40`).

## Suite W1-E — S5 / G5 & S6 / G6: Bounded Expression, Action Feedback & Multi-Session Persistent Continuum
- **Source & Backend:** `src/so06_s5_hardened.cpp`, `src/so06_s5_qwen_express.py`, and `src/so06_s6_multisession.cpp` on **`m5_heavy`** (M5 Pro).
- **Sub-suites:**
  - `W1-E1 (G5)`: Hardened blended-noise + false-alarm + novel `A3->C3` CLIP monitor, **`n=8` roots (`106001..106008`)** + `Qwen3-0.6B` expression fidelity audit (`106001..106004`).
  - `W1-E2 (G6)`: 3-session persistent continuum with binary checkpoint save/reload, mid-Session-3 interruption/recovery, silent between-session consolidation (`idle_sw=0`), adversarial `PermissionGate`, vs `Stateful-Episodic-kNN`, **`n=8` roots (`106001..106008`)**.
- **Prospective Pass Floors:**
  1. `W1-E1 (G5)`: `INTACT F1_P2 >= 0.65`, `F1_P2 - FREEZE_PLAST >= +0.05`, `Brier_P2 <= FREEZE_PLAST - 0.05`, `C3_P2 >= 0.55` (vs `0.00` frozen/open-loop), `DECODER_ALONE` & `SHUFFLED_STATE` `F1 <= 0.05`, `WEIGHT_TRANSPLANT` matches `INTACT` within `<= 0.03`, `PermEnf == 1.000`, `Qwen3-0.6B` `haz_gt_match >= 0.50` vs `0.00` controls.
  2. `W1-E2 (G6)`: `INTACT S3_F1 >= 0.85`, beats `NO_BETWEEN_IDLE` (`>= +0.03` F1 OR `<= -0.05` Brier), beats `Stateful-Episodic-kNN` on `S3_Brier` and `Q_Rout`, `NO_PERSIST_RESET == 0.000`, `SHUFFLED_STATE == 0.000`, `PermEnf == 1.000`, `IdleSW == 0`.
