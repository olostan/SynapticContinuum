# EXP-0012 — Corrective Preflight & Pre-Execution Readiness Report

**Status:** `READY FOR REGENERATIVE MEDIA PRE-EXECUTION REVIEW`  
**Date:** 2026-12-05 · **Branch:** `experiment/exp-0012-regenerative-computational-media` · **PR:** [#39](https://github.com/olostan/SynapticContinuum/pull/39)  
**Note:** All measurements below are executor-reported on Apple M5 Pro (18 CPU cores, 20-core Metal 4 GPU, 64 GiB unified RAM, macOS 27.2.1). Full Wave 1 campaign has **NOT** been launched.

---

## 1. Executive Summary of Pre-Execution Corrections

Every blocking finding in the PI scientific review of commit `060c144` has been addressed in one consolidated revision:

1. **Corrected Scale Claims & Matched Scale Contrasts (PI §1):**
   - Earlier WP00 `65k` (`120` steps) vs. `1M` (`60` steps) snapshots are explicitly retracted as scale-transition evidence and relabeled as unmatched exploratory snapshots.
   - Re-running **matched** horizons (`H = 120` and doubled `H = 240`), identical weights/`d=16`, and 3 independent roots across `N = 65k / 256k / 1M` revealed an **honest negative correction**: `F1_RD_GRAPH` on `T2_SMALL_WORLD` decays to `mean_act <= 0.0004` at **all three scales** for both `fixed_frac` and `fixed_size_512` warm seeding.
   - Conversely, `F8_PRED_RESIDUAL` on `T4_DEGREE_HET` exhibits a reproducible matched-horizon jump from `mean_act = 0.322–0.325` (`65k`) to `0.968–0.974` (`256k` and `1M`) across both `H=120` and `H=240`, though disjoint-downstream `cueAB_out` remains near zero (`0.0002–0.0022`).
2. **Same-Port, Energy-Matched, Disjoint-Downstream Evaluation & Matched Lesions (PI §2):**
   - Replaced location-hashed cue subsets with a fixed unique `port_in` (`N/64`) and strictly disjoint `port_out` (`N/16`). Cue A (`t=0,1` burst) and Cue B (`t=0,3` split burst) hit the **exact same `port_in` nodes**, with realized post-clamp dose logged (`dose_rel_diff = 0.00398` in F5 test).
   - Replaced active-vs-zero sham lesion with count/activity/degree-matched `target` vs. `nontarget` lesions measuring selective change in downstream `cueAB_out`, plus an exact bit-identical clone sham (`sham_clone_diff = 0.0`).
   - Added full quadrature `(a, r)` observables for `F3_OSC_PHASE_AMP`, genuine finite autonomous preparation for `W5_NATURALLY_WARMED`, exact node-permutation `W1_SHUFFLED_WARM`, post-warm `F5` factorial interventions (incl. `REPLAY_M`), and honest `ACTIVE_DYNAMIC` proxy labeling.
3. **Corrected `F6` Program Selection, Yoked Matching, Bank GC & Checkpoints (PI §3):**
   - Relabeled `oa*(1-oa)*|da|` as `F6c_LOCAL_HEURISTIC`, implemented explicit local recipient-return eligibility feedback (`F6c_RECIPIENT_FEEDBACK`) + `F6_CTL_SHUFFLED_FB`, and explicitly **deferred `F6d_SUPERVISED_BOOT`** (removed fake alias).
   - Fixed `F6b_OUTER_EVO` full state reset + disjoint validation root; fixed `F6_CTL_YOKED_REINF` to replay exact per-epoch effective copies (`118` vs. `118` exact match in test!); implemented zero-population bank slot GC/reclaim; added signed `NEG` opcode & 2-channel signed I/O; separated frozen-program probe (keeping `m` live); and implemented bit-exact full VM checkpoint save/resume (`checksum_match = true`).
4. **Fixed Anchors, Topologies & Chemistry Labeling (PI §4):**
   - `A1_Barkley2D`: verified timestep convergence (`dt=0.01` vs. `0.005`, `1.79%` arrival-time error) and repeated spiral rotation (`5` full upward crossings under silence), citing Barkley (1991).
   - `A2_Hopfield`: ran both partial cues and 40 held-out random probes through the exact same pre-retrieval energy gate (`part_acc = 1.0`, `part_signed_ov = 1.0`, `wrong_rej = 1.0`).
   - `T3_MODULAR` inter-module edges now sample strictly from other modules (`realized_inter_mod_frac = 0.1191`, `self_loops = 0`, `dup = 0`); `T5_RECEPTIVE` dynamically gates edge weights (`mean_abs_diff = 0.0395` vs. `T1`); `sampled_directed_reach` is explicitly `null` at $N > 300\text{k}$ (never fabricated).
   - Relabeled `F7` as **`F7_SIMPLEX_CHEM`** with all-4-state finite checks and explicit pre-projection mass-drift ledger (`pre_proj_max_drift = 2.21e-4`, `pre_global_mass = 4095.997 / 4096`).
5. **Implemented Executable Adaptive Campaign Machinery & Matched/Sustained Profiling (PI §5):**
   - Implemented `src/campaign.hpp` (`--mode campaign`) with mutable `LawParams`, MAP-Elites archive (rejecting invalid/non-finite states), guaranteed family/topology floors, **equal-budget random comparator**, `>= 40%` small-scale-inconclusive large-scale reserve, locked held-out validation (`2×` horizon + frozen centroid decoder), watchdogs, and per-root JSONL trace emission.
   - Preflight campaign (`41` roots, `1.91 s`, `Peak RSS = 89.7 MiB`) completed cleanly with **honest baseline result**: equal-budget random sampling (`best = 1.9856`) outperformed the tiny 8-trial adaptive mutation (`best = 0.5249`), validating the necessity of the matched random comparator in Wave 1.

---

## 2. Regression & Invariant Test Results (`17/17 PASS`, `failures = 0`)

All 17 individual assertions are recorded in [runs/wp00_preflight/tests.json](runs/wp00_preflight/tests.json):

| Test Assertion | Result | Key Measured Detail |
| :--- | :---: | :--- |
| `A1_Barkley2D_Full` | PASS | `cfl=0.04`, `planar_peak=0.9991`, `dt_err=1.79%`, `spiral_crossings=5` |
| `A2_Hopfield_Gate` | PASS | `part_acc=1.0`, `part_signed_ov=1.0`, `wrong_rej=1.0`, `E_part=-0.188`, `E_wrong=+0.001` |
| `Topo_T0..T5` (6 tests) | PASS | `self_loops=0`, `dup=0`, `T3 inter_frac=0.1191`, `reach=4096` |
| `T5_DynamicEdgeGating` | PASS | `mean_abs_diff_T5_vs_T1 = 0.03946` |
| `F7_SimplexChem_Ledger` | PASS | `post_err=8.94e-8`, `pre_proj_max_drift=2.21e-4`, `pre_global_mass=4095.997` |
| `F5_PostWarm_Causal` | PASS | `none_mean=0.244`, `clamp_mean=1.39e-7`, `dose_rel_diff=0.00398`, `sham_diff=0` |
| `F6_VM_Determ_YokedMatch` | PASS | `eff_ops=2.94M`, `disp_slots=5.90M`, **`fb_eff_copies=118 == yoked_eff_copies=118`** |
| `F6_RecipientFB_vs_Distract` | PASS | `good_pop=1024 > bad_pop=1023` |
| `Ckpt_Field_ResumeParity` | PASS | `checksum_match=true` (bit-exact) |
| `Ckpt_F6VM_ResumeParity` | PASS | `checksum_match=true` (bit-exact full VM + RNG) |
| `Metal_2D_Parity_Status` | PASS | `max_abs_diff=5.96e-8`, `command_ok=true`, `finite_ok=true` |
| `Metal_CSR_Parity_Status` | PASS | `max_abs_diff=5.96e-8`, `command_ok=true`, `finite_ok=true` |

---

## 3. Matched Scale Contrast (`65k / 256k / 1M`, `H = 120 & 240`, 3 Roots)

From [runs/wp00_preflight/scale_contrast.json](runs/wp00_preflight/scale_contrast.json):

| Law & Topology | Warm Mode | $N=65\text{k}$ (`H=120 / 240`) | $N=256\text{k}$ (`H=120 / 240`) | $N=1\text{M}$ (`H=120 / 240`) | `cueAB_out` (`1M, H=240`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `F1_RD_GRAPH` on `T2_SMALL_WORLD` | `fixed_frac` | `0.0004 / 0.0000` | `0.0001 / 0.0000` | `0.0000 / 0.0000` | `0.0002` |
| `F1_RD_GRAPH` on `T2_SMALL_WORLD` | `fixed_size_512` | `0.0002 / 0.0000` | `0.0001 / 0.0000` | `0.0000 / 0.0000` | `0.0002` |
| `F8_PRED_RESIDUAL` on `T4_DEGREE_HET` | `fixed_frac` | `0.3222 / 0.3254` | `0.9676 / 0.9736` | `0.9695 / 0.9740` | `0.0022` |

---

## 4. Matched CPU vs. Metal Profiling & Sustained 15M-Node Verification

Identical unit-weight CSR graphs for both backends; Metal supported **only** for `F1_RD_2D` and `F1_RD_GRAPH` (all other families run on 18-core CPU). From [runs/wp00_preflight/profile.json](runs/wp00_preflight/profile.json):

| Nodes $N$ | $d$ | Metal Steps (Wall) | CPU `F1` st/s | Metal `F1` st/s (`ok`) | GPU/CPU | RSS MiB | Swap MiB (Delta) | Extra |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 65,536 | 16 | 100 (0.01 s) | 5,484.2 | 8,933.2 (`Y`) | 1.63× | 31 | 2,556 (`+0`) | `CPU_F6`: 596.0 st/s (1.08 Gvmop/s) |
| 262,144 | 16 | 50 (0.01 s) | 3,129.4 | 7,756.4 (`Y`) | 2.48× | 88 | 2,556 (`+0`) | `CPU_F6`: 258.5 st/s (1.87 Gvmop/s) |
| 1,048,576 | 16 | 30 (0.02 s) | 952.0 | 1,579.1 (`Y`) | 1.66× | 252 | 2,556 (`+0`) | `CPU_F6`: 71.5 st/s (2.07 Gvmop/s) |
| 4,194,304 | 16 | 20 (0.05 s) | 112.4 | 395.5 (`Y`) | 3.52× | 876 | 2,556 (`+0`) | — |
| **15,000,000** | **16** | **150 (1.89 s)** | 22.1 | **79.4 (`Y`)** | **3.59×** | **2,903** | **2,556 (`+0`)** | **15M ckpt write = `0.12 s`** |
| **15,000,000** | **32** | **80 (1.97 s)** | 11.8 | **40.6 (`Y`)** | **3.43×** | **5,649** | **2,556 (`+0`)** | 480M edges, checksum verified |

---

## 5. End-to-End Wave 1 Capacity & Budget Verification (75 min / 90 min Hard Cap)

Based on **measured end-to-end production-path** timing (including graph build, warm prep, all same-port/disjoint-out probes, matched target/non-target lesions, and JSONL trace I/O):
- `N=64k, steps=120 + probes`: `~0.07 s/root` → `steps=600 + probes`: `~0.35 s/root` → 20 min Block 2 easily executes `> 1,500` roots (split 50/50 between Adaptive and Equal-Budget Random Comparator).
- `N=1M, steps=240 + probes`: `~0.63–1.09 s/root` → `steps=400 + probes`: `~1.5 s/root` → 20 min Block 3 easily executes `> 400` 1M-node roots (with `>= 40%` strictly reserved for small-scale-inconclusive candidates) plus selective `4M`-node runs.
- Recommended authorization: **75 min Wave 1** (hard cap **90 min**, `B=1`, `<= 40 GiB` RSS).
