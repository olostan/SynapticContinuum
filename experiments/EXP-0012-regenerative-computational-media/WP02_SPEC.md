# EXP-0012 WP02 — Controlled Organization in a Warm Computational Medium (Design Specification)

**Status:** `READY FOR CONTROLLED ORGANIZATION DESIGN REVIEW` (WP02 design + working reference + bounded preflight complete; full WP02 adaptive campaign **NOT** yet launched)  
**Issue:** [olostan/SynapticContinuum#40](https://github.com/olostan/SynapticContinuum/issues/40) (builds on merged Wave 1 PR #39 at `1bf0084`)  
**Branch:** `experiment/exp-0012-wp02-controlled-organization`  
**Date:** 2026-12-05

---

## 1. Scientific Objective & Progressive Computational Autonomy

Demonstrate within **one continuously evolving lifetime** (no external runtime task, central scheduler, global reset, LLM, or periodic external forcing):
1. An **already-active autonomous background** (`pre_bg_act ~ 0.30–0.50`, `pre_bg_delta > 0.002`).
2. **Stimulus-selective local/regional organization** on **identical physical input ports `port_in`** across **3+ balanced, common-final-pulse cue classes** (`t_end = 8`), evaluated at common absolute times (`t_end + {30, 60, 120, 240}`) with strict `<= 5%` realized post-clamp dose balance.
3. **Causal interaction with the ongoing background:** identical later probe (`C1` at `t=60`) after different preceding histories (`C0` vs. `C2` at `t=0`) changes subsequent downstream/background dynamics, verified via background decoupling (`C1_REF_DECOUPLED`) and predefined targeted motif lesion vs. matched control lesion (`C1_REF_LESION_R0` vs. `C1_REF_LESION_R1`).
4. **Progressive relaxation (`C1 → C2 → C3`):** start with a clearly labeled, deliberately engineered modular positive reference (`C1`), test single-mechanism heterogeneous primitives (`C2a`, `C2b`), and gradually relax engineered scaffolding (`C3`, relaxation dose $\rho \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$) while running a parallel external **F6 robust-selectivity program-bank search**.

---

## 2. Three-Class Common-Final-Pulse Protocol (Zero Absolute-Time Confound)

All cue classes share the **exact same `port_in`** (`1/4` of sensory module `M0`) and **common final pulse time `t_end = 8`**, ensuring all branches (and `NO_CUE`) are compared at identical absolute times AND identical time since last pulse:
- `C0_FAST_COINC`: 2 equal-energy pulses at `t = 7, 8` ($\Delta t = 1$).
- `C1_MED_DELAY`: 2 equal-energy pulses at `t = 4, 8` ($\Delta t = 4$).
- `C2_LONG_DELAY`: 2 equal-energy pulses at `t = 0, 8` ($\Delta t = 8$).
- `C0_JITTER` (within-class timing jitter): pulses at `t = 6, 8` ($\Delta t = 2$).
- `NUIS_IRREL` (irrelevant same-energy nuisance): anti-correlated signed pulses (`+0.42` / `-0.42`) at `t = 4, 8`.
- `NO_CUE`: zero external input cloned from the exact same warmed checkpoint.

**Frozen Discovery-to-Holdout Invariant Decoder:**
- Extracts a 21-dim invariant regional feature vector across downstream modules `M1–M7` (strictly excluding sensory `M0` / `port_in`: `[mean_mag, act_frac, mean_m]` per module) alongside a 4-dim **aggregate-only baseline** (`[global_mean, global_act, global_std, global_m]`).
- Nearest-centroid 3-class decoder is fit **strictly on discovery roots (`seeds 2001..2003`)** and frozen before evaluating without refitting on **genuinely fresh unseen held-out roots (`seeds 50001..50004` / `50101..50103` / `50901..50902`, never reused from Wave 1)**.

---

## 3. Experimental Arms (`C0–C3` & Parallel `F6` Search)

- **`C0` (Baselines & Wave 1 Reproduction):** Exact Wave 1 F6 bank loaded from persisted bytecode (`runs/wave1_closeout/f6_frozen_bank.json`, verified `hash = 4840355618860697114`), `C0_F6_HAND_BANK`, equal-work `F6_WP02_RAND_BEST`, plus Wave 1 `F3/F5/F2` primitives.
- **`C1` (Deliberately Engineered Positive Reference & Causal Controls):**
  - `C1_REF_COUPLED`: 8-module sparse graph (`M0` multi-timescale sensory ring; `M1–M3` local coincidence + local recurrent maintenance + local inhibitory confinement; `M4–M7` `F3` subcritical Hopf warm background causally coupled via bidirectional modulatory bridges). Explicitly labeled as temporary engineered scaffolding — not claimed as discovery or learning.
  - `C1_REF_DECOUPLED`: severs `M1–M3 ↔ M4–M7` bridges (eliminates disconnected-carrier explanation).
  - `C1_REF_RAND_BRIDGE`: degree/weight-matched randomized inter-module bridges.
  - `C1_REF_LESION_R0` vs. `C1_REF_LESION_R1`: predefined targeted motif lesion vs. activity/count-matched control lesion.
- **`C2` (Single-Mechanism Heterogeneous Local Laws):** `C2a_F3_PLUS_F5_LOCAL` (`F3` warm bg + local bounded `F5` gain/recovery) and `C2b_F3_PLUS_F2_TIME` (`F3` warm bg + local `F2` coincidence), tested separately before combination.
- **`C3` (Progressive Relaxation Ladder, $\rho \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$):** Simultaneously relaxes role assignment ($\rho$ randomized), modular bridge placement ($\rho$ rewired), and coefficient uniformity ($\pm 30\% \cdot \rho$ local jitter).
- **`F6_WP02_EVO_FROZEN` (Parallel External F6 Search):** Optimizes **`robust_margin = min_between_class - max(within_jitter, nuisance)`** across multiple discovery graphs (`16k`), persists exact bytecode before testing strictly frozen (`F6a_FROZEN_MIX`) on fresh `64k–1M` held-out graphs against equal-work random search.

---

## 4. Proposed Adaptive WP02 Campaign Budget (Pending PI Review)

Based on measured WP02 preflight timings (`0.24 s/root` at `64k`, `0.70 s/root` at `256k`, `3.34 s/root` at `1M`; `39.66 s` total preflight):
- **Recommended WP02 Adaptive Campaign: `45 minutes` nominal (`60 minutes` hard cap, `B=1`, `<= 40 GiB` RSS):**
  - **Stage 1 (10 min, `16k–64k`):** Reference calibration (`C1` occupancy equalization so `reg_acc` beats `agg_acc` by `>= 25 pp`, and positive `selectivity_margin > +0.05` above `NUIS_IRREL`) + `C2a/C2b` single-mechanism screening across `T2/T3/T4`.
  - **Stage 2 (15 min, `16k–64k`):** Progressive relaxation (`C3`, $\rho \in [0, 1]$) adaptive parameter/law refinement + parallel `F6` external robust-selectivity bank evolution (`250` evolutionary vs. `250` equal-work random candidates, multi-graph training).
  - **Stage 3 (12 min, `256k` & protected `1M`):** Clean matched-degree/weight scale contrasts (`M=8` vs. `M=32` module-count scaling) + protected `1M` runs including nontrivial small-scale-inconclusive `C2/C3/F6` candidates.
  - **Stage 4 (8 min):** Frozen discovery-to-holdout validation on disjoint fresh roots (`60001+`, doubled horizon `2× T`), confusion matrices, targeted vs. matched lesions, and compact raw trajectory dumps.
