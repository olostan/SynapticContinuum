# EXP-0012 — Wave 1 Adaptive Substrate Discovery & Closeout Audit Report

**Status:** `READY TO MERGE` (Wave 1A + Wave 1B preserved intact; offline raw-trace audit + compact discriminating closeout follow-up complete; **NOT** merged; Wave 2 `15M`-node campaign pending separate authorization)  
**Date:** 2026-12-05 · **Branch:** `experiment/exp-0012-regenerative-computational-media` · **PR:** [#39](https://github.com/olostan/SynapticContinuum/pull/39)  
**Host:** Apple M5 Pro (18 CPU cores, 20-core Metal 4 GPU, 64 GiB unified RAM, macOS 27.2.1; all benchmark & simulation numbers are executor-reported)  
**Total Wall Time:** Wave 1A `327.70 s` + Wave 1B `320.64 s` (`10.81 min`, fixed schedule exhausted within 75 min nominal / 90 min hard cap) + Closeout Follow-Up `32.52 s` (within 10 min closeout budget). Peak RSS: `2.12 GiB`, `swap_delta = 0.0 MiB`.

---

## 1. Executive Summary & Corrected Claim Ledger

All Wave 1A (`552` roots, launch `557d047`) and Wave 1B (`552` roots, launch `a8e4867`) results are preserved intact and their complete raw per-root JSONL traces are now checked into the repository as compact gzipped files (`runs/wave1a/campaign_trace.jsonl.gz` `59 KiB`, `runs/wave1b/campaign_trace.jsonl.gz` `63 KiB`) alongside a reproducible offline audit script (`scripts/audit_wave1.py` → `runs/wave1_closeout/audit_summary.json`).

### Corrected Scientific Interpretation (Post-Closeout Audit & Discriminating Follow-Up)

| Phenomenon / Candidate | Audited Status | Quantitative Evidence | Honest Caveats & Mechanistic Explanation |
| :--- | :---: | :--- | :--- |
| **F6 Strictly Frozen Persisted Bank (`F6a_FROZEN_MIX`, NO reoptimization)** | **Verified Active-Dynamic Sensitivity (Chaotic / Non-Shift-Invariant)** | Dedicated discovery bank (`hash=4840355618860697114`, bytecode persisted in `runs/wave1_closeout/f6_frozen_bank.json`) tested strictly frozen on 4 fresh unseen roots (`77001–77004`) at `N=65k` (`H=500` & doubled `H=1000`) and 2 fresh unseen roots (`77101–77102`) at `N=1M` (`H=300`): `act = 0.676–0.679`, `bal=Y`, **`cueAB_l2(24) = 0.172–0.185`** vs. `F6_HAND_MOTIFS` (`0.053–0.060`, **3.1×**), `F6_PERTURBED_BANK` (`0.114–0.121`, **1.55×**), `F6_RANDOM_BANK` (`0.0001`). Aggregate `gmean_diff = 0.0014–0.0049` (fine-grained node-level divergence, not global mean shift). | **Crucial nuisance finding:** Shifted-interval nuisance `nuisAC(24) = 0.170–0.183 ≈ cueAB(24)` and `F6_SHUFFLED_WARM = 0.155–0.175`. Thus the frozen evolved bank is a **chaotic / high-sensitivity active-dynamic propagator** (high sensitivity to *any* timing/phase perturbation), **not** a shift-invariant temporal-interval classifier. Historical Wave 1A/1B B3/B4 F6 runs are relabeled **reoptimized** (not frozen-bank transfer). |
| **`F5_MODULATORY` (`fv=2`, `T1_RAND_REG`)** | **Mechanistically Explained: Global Bistable Latch (Reciprocal `a↔m` Gain Required)** | Exact Wave 1B manifest config on 3 fresh unseen roots (`88001–88003`, `N=65k`, equal time after last pulse `15..240`): `W2_DORMANT_ORG`, `W0_COLD`, and `W2_SHUFFLED_M` are **identical** (`act_A = 0.992, act_B = 0.000, cueAB = 0.9575, gmean_diff = 0.9473, nuisAC = 0.0000`). Causal interventions: `NONE` & `GAIN_ONLY` latch permanently (`t=15..240`), while `CUT_M_TO_A`, `CUT_A_TO_M`, and `CLAMP_M_ZERO` ignite transiently at `t=15` then extinguish (`act=0.000`) by `t=30..240`. | **Not dormant organization retrieval** (`W2` decayed during silent baseline; `W0_COLD` is identical). **99% explained by a global on/off saturation latch** (`gmean_diff = 0.9473` vs `cueAB = 0.9575`). Reciprocal `a↔m` positive gain feedback is causally necessary for latch persistence (`GAIN_ONLY` is sufficient). |
| **`F2_EXCITABLE_AUT` (`fv=3`, `T4_DEGREE_HET`)** | **Mechanistically Explained: Phase-Shifted Global Network Oscillation** | Exact Wave 1B manifest config on 3 fresh unseen roots (`88001–88003`, `N=65k`, `t_after=15..240`): `W0_COLD` and `W2_DORMANT` are identical; both Cue A and Cue B ignite a global oscillation (period ~`105–120` steps, `act = 0.05..0.76`) that stays phase-shifted (`t=30, 240: cueAB = 0.4353, gmean_diff = 0.2947, nuisAC = 0.0000`). Under active `W4_MULTI`, `nuisAC = 0.5257 ≈ cueAB = 0.5276`. | Useful controlled oscillatory primitive, not structured warm cognition. |
| **`F3_OSC_PHASE_AMP` (`fv=3`)** | **Activity Generator Only** | Wave 1B `fv=3` subcritical Hopf: `13/15 ACTIVE_DYNAMIC` (`act=0.176` at `1M`, `0.222–0.245` across B4 roots), tiny `cue = 0.0005`. | Possible warm activity carrier; no proven indefinite G1 or selective G2. |
| **B2 Adaptive vs. Matched-Root Random** | **Search-Policy Observation** | Wave 1B B2-only (`n=200` roots each): `B2_ADAPTIVE` (`51.2 s` wall, `196/200` eligible, `139/200` `ACTIVE_DYNAMIC`, `mean_score = 0.6696`) vs. `B2_RANDOM_MATCHED` (`37.4 s` wall, `166/200` eligible, `26/200` `ACTIVE_DYNAMIC`, `mean_score = 0.1784`). | Matched **root count** (not strictly equal wall-time/compute because `F6b` performs 3×24-step inner trials and degrees vary); both hit `max_score = 3.20`. |
| **Endogenous `F6c_RECIPIENT_FEEDBACK` & Matched Lesions** | **Negative / No Selective Effect Detected** | `F6c` (`mean_cue = 0.0057`, `n=3`) showed no observed advantage over `F6_CTL_YOKED` (`0.0062`), `F6_CTL_SHUFFLED_FB` (`0.0060`), or `F6a_FROZEN_MIX` (`0.0061`). Matched lesions showed **no selective effect detected** (not interpreted as distributed redundancy). | F6 lesion comparator fixed to deterministic lexicographic strict weak order in `src/f6_vm.hpp`. |
| **`F4`, `F7`, `F8`, G2–G4** | **Negative / Secondary / Unmet** | `F4` failed heldout (`0.0000`); `F7` negative (`27 SAT, 11 EXT`); `F8` secondary (`act=0.87, cue=0.035`). | **No evidence of durable adaptation, semantic computation, cross-root generalization, or complete G2–G4 phenotype.** |

---

## 2. Raw-Trace Evidence Audit & Discrepancy Reconciliation (`scripts/audit_wave1.py`)

Audited directly from the checked-in compressed raw traces (`runs/wave1a/campaign_trace.jsonl.gz` and `runs/wave1b/campaign_trace.jsonl.gz`; full output in `runs/wave1_closeout/audit_summary.json`):

1. **B3 Preassigned Reserve vs. Summary Post-Eval Counter Discrepancy Reconciled:**
   - In `campaign.hpp`, `eval_entry` overwrote `e.small_scale_inconclusive` with the post-eval classification *before* incrementing `b3_inconcl_exec`, causing `campaign_summary.json` to report `18/20` (Wave 1A) and `17/20` (Wave 1B).
   - Direct trace audit on the preassigned block tags (`B3_*_INCONCLUSIVE_RESERVE`) confirms the true preassigned reserve allocation was **exactly `12/20` (`60% >= 40%` floor) in BOTH Wave 1A and Wave 1B**.
2. **Scale, Weight & Horizon Clarifications:**
   - **B4 validation scales:** Wave 1A B4 validated `{32k: 9, 65k: 9, 1M: 6}`; Wave 1B B4 validated `{32k: 9, 65k: 15}` (all 8 Wave 1B manifest finalists had `from_b3_large = false` and validated at `32k/65k`, **not** `1M`). Wave 1B `1M` results were single exploratory B3 runs, not 3-root replicated holdouts.
   - **4M runs:** All `B3_4M_*` runs used `unit_weights = true` and **half horizon (`150` steps, NOT `300` steps)** — explicitly not a clean fixed-horizon size comparison against `1M`.
   - **Probe horizons:** `F6` historical probes ran `24` steps vs. `30` steps for continuous families (now explicitly separated; closeout follow-up uses equal time after last pulse `15/24/48` for `F6` and `15/30/60/120/240` for `F5/F2`).
   - **Repeated B4 seed IDs:** Wave 1A and Wave 1B reused the same `90001+` B4 seed schedule after revision, so Wave 1B B4 is relabeled **exploratory replication**, while the closeout follow-up used genuinely fresh unseen roots (`77001–77004`, `77101–77102`, `88001–88003`).
   - **Resume semantics:** `--resume` skips already-emitted trace rows without rebuilding in-memory archive state (marked as restart-only, not deterministic mid-campaign archive recovery). Neither Wave 1A nor Wave 1B used `--resume`; both ran uninterrupted to completion.
   - **Dose-balance denominators:** Wave 1A had `51/552` dose-unbalanced runs (`501` eligible); Wave 1B had `60/552` dose-unbalanced runs (`492` eligible). All reported eligible cue means in `audit_summary.json` use eligible denominators only.

---

## 3. Closeout Discriminating Follow-Up Tables (`runs/wave1_closeout/followup_results.json`)

### 3A. Pristine Frozen F6 Program-Bank Validation (`F6a_FROZEN_MIX`, `hash=4840355618860697114`, `T4_DEGREE_HET`, `d=8`, Equal Time After Last Pulse)

| Scale & Horizon (Fresh Roots) | Arm (`F6a_FROZEN_MIX`, zero reopt) | `act` | `bal` | `cueAB(15)` | `cueAB(24)` | `cueAB(48)` | Shifted Nuisance `nuisAC(24)` | Aggregate `gmean(24)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N=65k, H=500` (`4` roots mean) | **`F6_FROZEN_EVOLVED`** | `0.678` | `4/4` | `0.1811` | **`0.1778`** | `0.1742` | `0.1759` | `0.0026` |
| `N=65k, H=500` (`4` roots mean) | `F6_HAND_MOTIFS` | `0.190` | `4/4` | `0.0577` | `0.0571` | `0.0556` | `0.0529` | `0.0005` |
| `N=65k, H=500` (`4` roots mean) | `F6_PERTURBED_BANK` (1-mut) | `0.646` | `4/4` | `0.1162` | `0.1163` | `0.1149` | `0.1153` | `0.0015` |
| `N=65k, H=500` (`4` roots mean) | `F6_RANDOM_BANK` | `0.501` | `4/4` | `0.0001` | `0.0001` | `0.0000` | `0.0000` | `0.0000` |
| `N=65k, H=500` (`4` roots mean) | `F6_SHUFFLED_WARM` | `0.678` | `4/4` | `0.1744` | `0.1648` | `0.1671` | `0.1630` | `0.0011` |
| `N=65k, H=1000` (`2` roots mean) | **`F6_FROZEN_EVOLVED`** | `0.677` | `2/2` | `0.1787` | **`0.1785`** | `0.1797` | `0.1756` | `0.0023` |
| `N=1M, H=300` (`2` roots mean) | **`F6_FROZEN_EVOLVED`** | `0.676` | `2/2` | `0.1783` | **`0.1767`** | `0.1738` | `0.1736` | `0.0017` |
| `N=1M, H=300` (`2` roots mean) | `F6_HAND_MOTIFS` | `0.190` | `2/2` | `0.0577` | `0.0559` | `0.0560` | `0.0527` | `0.0002` |

### 3B. `F5 fv=2` & `F2 fv=3` Frozen Manifest Trajectories (`N=65k`, Fresh Roots `88001–88003`, Equal Time After Last Pulse)

| Condition | `t=15` (`act 0/A/B`, `cueAB`, `gmean`) | `t=30` (`act 0/A/B`, `cueAB`, `gmean`) | `t=240` (`act 0/A/B`, `cueAB`, `gmean`) | `nuisAC(30)` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `F5_fv2_W2_NONE` | `0/0.991/0`, `0.9485`, `0.9394` | `0/0.992/0`, `0.9573`, `0.9473` | `0/0.992/0`, `0.9575`, `0.9473` | `0.0000` | Global bistable on/off latch |
| `F5_fv2_W0_COLD` | `0/0.991/0`, `0.9485`, `0.9394` | `0/0.992/0`, `0.9573`, `0.9473` | `0/0.992/0`, `0.9575`, `0.9473` | `0.0000` | Identical to `W2` (no dormant memory) |
| `F5_fv2_W2_SHUFFLED_M` | `0/0.991/0`, `0.9485`, `0.9394` | `0/0.992/0`, `0.9573`, `0.9473` | `0/0.992/0`, `0.9575`, `0.9473` | `0.0000` | Identical to `W2` |
| `F5_fv2_GAIN_ONLY` | `0/0.989/0`, `0.9450`, `0.9322` | `0/0.991/0`, `0.9460`, `0.9326` | `0/0.991/0`, `0.9460`, `0.9327` | `0.0000` | Gain modulation alone is sufficient |
| `F5_fv2_CUT_M_TO_A` / `CLAMP_M_ZERO` | `0/0.979/0`, `0.7687`, `0.7237` | `0/0.000/0`, `0.0012`, `0.0010` | `0/0.000/0`, `0.0000`, `0.0000` | `0.0000` | Transient only; fails to latch |
| `F5_fv2_CUT_A_TO_M` | `0/0.956/0`, `0.5528`, `0.4917` | `0/0.000/0`, `0.0000`, `0.0000` | `0/0.000/0`, `0.0000`, `0.0000` | `0.0000` | Reciprocal `a→m` necessary for latch |
| `F2_fv3_W0_COLD` / `W2_DORMANT` | `0/0.607/0.404`, `0.4297`, `0.2280` | `0/0.760/0.094`, `0.4353`, `0.2947` | `0/0.760/0.094`, `0.4353`, `0.2945` | `0.0000` | Phase-shifted global oscillation |
| `F2_fv3_W4_MULTI` | `0.10/0.10/0.74`, `0.5276`, `0.3262` | `0.36/0.35/0.60`, `0.4595`, `0.0034` | `0.36/0.35/0.60`, `0.4595`, `0.0034` | `0.4605` | Phase shift of oscillating background |

---

## 4. Checked-In Artifact Manifest (All Small-Git Compliant, `<= 65 KiB`)

| Artifact | Size | SHA-256 |
| :--- | ---: | :--- |
| `runs/wave1a/campaign_trace.jsonl.gz` | 59 KiB | `d77765f277fd47bb303d45376b9347bab45ac0abb36638c2960dc79541544a6e` |
| `runs/wave1b/campaign_trace.jsonl.gz` | 63 KiB | `0fb3bc057a4dc839371e6dca3df6ce638d94da35281f6614e798ea4f4ad532e0` |
| `runs/wave1_closeout/audit_summary.json` | 10 KiB | `2b735848e5ddc385a6793eb55991a82e6bc6c0ffbb749b8e76ca65817de5db91` |
| `runs/wave1_closeout/f6_frozen_bank.json` | 1.6 KiB | `87d281416c00d0a1749ae3740bd869fe881e4a185a2652dd12c470d5cc9ff69b` |
| `runs/wave1_closeout/followup_results.json` | 58 KiB | `4e6d0448fe3f9b6e3194cfdf6896df8423667faac3c92d3c9eb603cd2f2c001d` |
| `runs/wave1_closeout/tests.json` | 2.1 KiB | `74f86801102a52f53ef0cf5670d2911449bd499698c9760fdab9a7a7916cb96b` |

---

## 5. Next Scientific Direction (Post-Merge)
1. **Shift-invariant selectivity in frozen `F6` banks:** Optimize outer-loop program evolution explicitly for `cueAB_out - nuisAC_out` (suppressing chaotic timing/phase sensitivity while preserving active background + stimulus-specific downstream patterns).
2. **Controlled mechanism composition:** Pair `F3 fv=3` sparse warm activity carrier or `F6` active dynamics with `F5`/`F2` controlled receptive/regenerative primitives one change at a time, before re-testing endogenous predictive-error local credit (`F6c`) or protected `15M`-node exploration.
