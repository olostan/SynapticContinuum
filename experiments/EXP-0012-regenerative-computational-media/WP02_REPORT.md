# EXP-0012 WP02 — Preflight Report: Controlled Organization in a Warm Computational Medium

**Status:** `READY FOR CONTROLLED ORGANIZATION DESIGN REVIEW` (Bounded preflight complete; full WP02 adaptive campaign **NOT** yet launched)  
**Date:** 2026-12-05 · **Branch:** `experiment/exp-0012-wp02-controlled-organization` · **Base:** `1bf0084` (merged Wave 1 PR #39)  
**Authorized Preflight Budget:** 15 min wall · **Actual Preflight Wall Time:** **39.66 s** (4.4% of cap) · **Peak RSS:** **227.31 MiB** (vs. 40 GiB cap)

---

## 1. Executive Summary of WP02 Preflight Observations

1. **Persisted Wave 1 F6 Bytecode Loader Verified (`C0 Bank Loader`):**
   - Loaded exact 6-program bytecode from `runs/wave1_closeout/f6_frozen_bank.json` and verified exact `hash = 4840355618860697114` (`PASS`), strictly frozen (`F6a_FROZEN_MIX`, zero inner optimization on test graphs).
2. **Parallel External F6 Robust-Selectivity Search (`16k` discovery → 3 fresh `65k` held-out graphs):**
   - Optimizing `robust_margin = between_class - max(within_jitter, nuisance)` (persisted to `runs/wp02_preflight/f6_wp02_bank.json`) **doubled** held-out selectivity margin over Wave 1's bank (`+0.0113` vs. `+0.0057`), beat `C0_F6_HAND_BANK` by **12.5×** (`+0.0009`), and beat equal-work `F6_WP02_RAND_BEST` (`0.0000`) while maintaining sparse autonomous activity (`act = 0.321` vs. `0.675`).
3. **Deliberately Engineered Warm-Medium Positive Reference (`C1_REF_COUPLED`) & Controls (`16k → 64k → 256k → 1M`):**
   - **Warm background:** Sustained autonomous `bg = 0.449–0.456` across all scales (`16k` to `1,048,576` nodes) without external forcing.
   - **Frozen discovery-to-holdout 3-class accuracy:** `100.00%` across `16k`, `64k`, `256k_M8`, and `256k_M32` (`100%` dose-balanced), whereas `C1_REF_RAND_BRIDGE_64k` collapsed to chance (`33.33%`).
   - **Causal background coupling (`C1_REF_COUPLED` vs. `C1_REF_DECOUPLED`):** Same-lifetime history interaction in the warm background (`hist_bg = 0.0171` at `64k`, `0.0172` at `256k_M8`, `0.0171` at `1M`) dropped to **`0.0000`** when background bridges were severed.
   - **Predefined targeted motif lesion (`C1_REF_LESION_R0` vs. matched `C1_REF_LESION_R1`):** Lesioning `R0` reduced `hist_bg` by **2.4×** (`0.0171 → 0.0072`) and `p120` by **5.5×** (`0.0011 → 0.0002`), whereas matched control lesion `R1` preserved `hist_bg = 0.0169` and `p120 = 0.0011`.
   - **Module-size vs. module-count scaling (`256k_M8` vs. `256k_M32`):** Scaling module size (`M=8`) preserved `hist_bg = 0.0172` identically from `64k` to `1M`, while scaling module count (`M=32`) diluted `hist_bg` by `4×` (`0.0042`).
4. **Honest Preflight Gaps Identified for Full WP02 Adaptive Campaign:**
   - In `C1_REF_COUPLED`, the 4-dim aggregate baseline also hit `100%` (due to unequal `R0/R1/R2` response magnitudes) and `NUIS_IRREL` (`0.018–0.022` at `1M`) exceeded `btw` (`0.012`), yielding a negative margin (`-0.006` to `-0.094`).
   - `C3_RELAX` lost 3-class accuracy (`33.33%`) already at `rho = 0.25`, while single-mechanism `C2b_F3_PLUS_F2_TIME` reached `100%` held-out accuracy (`hist_bg = 0.0171`) and `C2a_F3_PLUS_F5_LOCAL` stayed at chance (`33.33%`).
   - Stage 1 of the proposed 45-min WP02 campaign will explicitly equalize `R0/R1/R2` occupancy (forcing `reg_acc - agg_acc >= +25 pp`) and suppress `NUIS_IRREL` (`margin >= +0.05`) before executing `C3` relaxation and scaled `F6` search.

---

## 2. Per-Arm Preflight Measurements (`runs/wp02_preflight/wp02_preflight.json`)

### 2A. `C0` & Parallel External `F6` Robust-Selectivity Search (`N = 65,536`, 3 Fresh Held-Out Graphs)

| Arm (`F6a_FROZEN_MIX`, zero reopt) | `pre_bg_act` | `between_dist` | `jitter_dist` | `nuisance_dist` | **`selectivity_margin`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C0_F6_WAVE1_BANK` (`hash=4840355618860697114`) | `0.675` | `0.0544` | `0.0461` | `0.0474` | `+0.0057` |
| `C0_F6_HAND_BANK` | `0.184` | `0.0226` | `0.0153` | `0.0217` | `+0.0009` |
| **`F6_WP02_EVO_FROZEN`** | **`0.321`** | **`0.0566`** | `0.0422` | `0.0453` | **`+0.0113`** |
| `F6_WP02_RAND_BEST` (equal-work random) | `0.399` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |

### 2B. `C1` Reference, Controls, `C2` Single-Mechanism & `C3` Relaxation Ladder (Held-Out Fresh Roots)

| Arm | $N$ ($M$) | `bg_act` | Frozen `reg / agg` Acc | `margin` | `p120` | `hist (all / bg)` | `bal` | Wall/root |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `C1_REF_COUPLED_16k` | 16k (8) | `0.456` | `100% / 100%` | `-0.1821` | `0.0012` | `0.0132 / 0.0175` | `4/4` | `0.13 s` |
| `C1_REF_COUPLED_64k` | 64k (8) | `0.452` | `100% / 100%` | `-0.0938` | `0.0011` | `0.0129 / 0.0171` | `4/4` | `0.24 s` |
| `C1_REF_COUPLED_256k_M8` | 256k (8) | `0.452` | `100% / 100%` | `-0.0084` | `0.0012` | `0.0130 / 0.0172` | `2/2` | `0.75 s` |
| `C1_REF_COUPLED_256k_M32` | 256k (32) | `0.452` | `100% / 100%` | `-0.0012` | `0.0003` | `0.0032 / 0.0042` | `2/2` | `0.65 s` |
| `C1_REF_DECOUPLED_64k` | 64k (8) | `0.452` | `100% / 100%` | `+0.0034` | `0.0000` | `0.0002 / 0.0000` | `4/4` | `0.24 s` |
| `C1_REF_RAND_BRIDGE_64k` | 64k (8) | `0.452` | `33.3% / 33.3%` | `0.0000` | `0.0000` | `0.0000 / 0.0000` | `4/4` | `0.28 s` |
| `C1_REF_LESION_R0_64k` | 64k (8) | `0.452` | `100% / 91.7%` | `-0.0117` | `0.0002` | `0.0054 / 0.0072` | `4/4` | `0.24 s` |
| `C1_REF_LESION_R1_64k` | 64k (8) | `0.452` | `100% / 100%` | `-0.0017` | `0.0011` | `0.0128 / 0.0169` | `4/4` | `0.24 s` |
| `C2a_F3_PLUS_F5_LOCAL` | 64k (8) | `0.452` | `33.3% / 33.3%` | `0.0000` | `0.0000` | `0.0000 / 0.0000` | `4/4` | `0.22 s` |
| `C2b_F3_PLUS_F2_TIME` | 64k (8) | `0.452` | `100% / 100%` | `-0.2413` | `0.0004` | `0.0129 / 0.0171` | `4/4` | `0.22 s` |
| `C3_RELAX_rho025` | 64k (8) | `0.524` | `33.3% / 33.3%` | `-0.0838` | `0.0020` | `0.0102 / 0.0052` | `4/4` | `0.28 s` |
| `C3_RELAX_rho050..100` | 64k (8) | `0.47–0.58` | `33.3% / 33.3%` | `~0.0000` | `~0.0000` | `~0.0001 / 0.0001` | `4/4` | `0.28 s` |
| `C1_REF_COUPLED_1M` (2 roots) | 1.05M (8) | `0.450` | — | `-0.0081` | — | `— / 0.0171` | `2/2` | `3.35 s` |

---

## 3. Checked-In Preflight Artifacts
- `runs/wp02_preflight/wp02_preflight.json` (`8.1 KiB`, SHA-256 `eaf0d1ff8c0e1c21ccedc0249ff9375345bf39fd6cbdf1a1c42724f3327368c8`)
- `runs/wp02_preflight/f6_wp02_bank.json` (`1.1 KiB`, SHA-256 `3453f0d1ff8add220deee9d5d2d0ccae2bf7130e082ca7d94b47e3d68975bd8d`)
