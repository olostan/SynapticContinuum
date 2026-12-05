# EXP-0012 — Wave 1 Adaptive Substrate Discovery Scientific Report

**Status:** `READY FOR SCIENTIFIC REVIEW` (Wave 1A + Wave 1B complete; **NOT** merged; Wave 2 `15M`-node campaign pending separate authorization)  
**Date:** 2026-12-05 · **Branch:** `experiment/exp-0012-regenerative-computational-media` · **PR:** [#39](https://github.com/olostan/SynapticContinuum/pull/39)  
**Authorized Budget:** 75 min nominal / 90 min hard cap · **Actual Total Wave 1 Wall Time:** **10.81 min** (`327.70 s` Wave 1A + `320.64 s` Wave 1B) · **Peak RSS:** **2.12 GiB** (vs. 40 GiB cap) · **Swap Delta:** **0.0 MiB**

---

## 1. Executive Verdict & Scientific Claim Ledger

Across **1,104 executed roots** (`552` Wave 1A from commit `557d047` + `552` Wave 1B after versioned structural revision `v4 / fv=3` at commit `a8e4867`), spanning all **9 law families (`F0–F8`)**, **6 topologies (`T0–T5`)**, degrees `{8, 16, 32}`, warm initial conditions (`W0–W5`), scales **`32k → 64k → 1M → 4M`**, and **48 locked held-out validation runs (`2×` horizon)**, all pre-execution release checks passed (`17/17 PASS`, zero invalid/NaN archive entries, strict `<= 5%` realized-dose balance gating).

| Claim / Phenomenon | Status | Quantitative Evidence (Wave 1A + 1B, Executor-Reported) | Explicit Caveats / Non-Claims |
| :--- | :---: | :--- | :--- |
| **Adaptive search beats equal-budget random comparator** | **Observed (B2-only)** | Wave 1B `B2_ADAPTIVE` (`n=200`, `51.2 s`): `139/200` `ACTIVE_DYNAMIC`, **`mean_score = 0.6696`**, `best_cue = 0.9702` vs. `B2_RANDOM_MATCHED` (`n=200`, `37.4 s`): `26/200` `ACTIVE_DYNAMIC`, `mean_score = 0.1784` (**3.75×** mean score ratio), `best_cue = 0.5930`. | Screening proxy score; does not by itself prove learning or cognition. |
| **Outer-loop program evolution (`F6b_OUTER_EVO`) outperforms random & frozen banks** | **Observed (B1–B4)** | `F6b_OUTER_EVO` (`n=120`): `119/120` `ACTIVE_DYNAMIC`, **`mean_cue = 0.0506`**, `best_cue = 0.0998` (**84×** `F6_CTL_RANDOM_BANK` `0.0006`; **8.3×** `F6a_FROZEN_MIX` `0.0061`). Scales to **`1M` nodes** (`act=0.759`, `bal=True`, `cue=0.0958`) and reproduces across 3 B4 held-out roots (`cue=0.0938–0.1049`). | Matched causal lesion (`les = -0.0023/0.0020`, `-0.0020/-0.0034`, `0.0007/-0.0038`) showed **no localized selective degradation** (propagation is distributed/redundant). |
| **Endogenous local recipient-feedback (`F6c`) outperforms yoked/shuffled/frozen controls** | **Negative (Null)** | `F6c_RECIPIENT_FEEDBACK` (`mean_cue = 0.0057`) ≈ `F6_CTL_YOKED_REINF` (`0.0062`) ≈ `F6_CTL_SHUFFLED_FB` (`0.0060`) ≈ `F6a_FROZEN_MIX` (`0.0061`). | Gain in `F6` came from outer-loop bank evolution (`F6b`), **not** endogenous local credit assignment. |
| **Dormant temporal pulse-code ignition (`F5 fv=2`, `F2 fv=3`)** | **Observed (B1–B4)** | Quiet under silence (`act=0.000`), selectively ignited by dose-balanced (`bal=True`) contiguous vs. split same-port pulses: `F5_MODULATORY fv=2` (`T1_RAND_REG`, `W2`): **`cue = 0.9602` at `1M`**, **`0.9544–0.9577`** across 3 B4 roots; `F2_EXCITABLE_AUT fv=3` (`T4_DEGREE_HET`): **`0.4197` at `1M`**, **`0.3899–0.4538`** across 3 B4 roots. | Dormant threshold ignition (no active background dynamics, so active-node lesion is `NA`). `within_root_sep_proxy` is within-root only, not cross-root generalization. |
| **Subcritical Hopf sparse oscillation (`F3 fv=3`)** | **Partial (G1 pass / G2 fail)** | Wave 1B `fv=3` lifted `F3` from `0/36` to **`13/15 ACTIVE_DYNAMIC`** (`act=0.176` at `1M`, `0.222–0.245` across 3 B4 roots). | Downstream cue separation remained near zero (`cue = 0.0005`). |
| **Simplex-projected chemistry (`F7_SIMPLEX_CHEM`)** | **Negative (Null)** | Even with Wave 1B Michaelis–Menten `fv=3`, `F7` remained bimodal (`27 SATURATION`, `11 EXTINCTION`, `cue = 0.0000`, mostly dose-unbalanced). | Ruled out in current 4-species parameter range without richer spatial/inhibitory coupling. |
| **Protected B3 large-scale inconclusive reserve (`1M` & `4M`)** | **Executed (Right-Censored Null)** | `12/20` (Wave 1A) and `12/20` (Wave 1B) nontrivial inconclusive reserve roots ran at `1M` & `4M` across `F1–F8` (excluding `F0`). All remained `EXTINCTION` at `300` steps. | Right-censored at `T=300` steps; does not rule out transitions at longer horizons or alternative warm seeding. |

---

## 2. Adaptive Structural Revision Impact (Wave 1A `v3` → Wave 1B `v4 / fv=3`)

Between Wave 1A (`557d047`) and Wave 1B (`a8e4867`), intermediate analysis of the 552 Wave 1A roots identified high sparse-graph extinction/saturation in `F1, F2, F3, F7` and missing matched-lesion instrumentation in `F6`. We introduced versioned structural formula variant `fv=3` (and F6 matched lesions), verified `17/17 PASS`, and executed Wave 1B:

| Family | Wave 1A (`v3`, `n=528` disc) | Wave 1B (`v4 / fv=3`, `n=528` disc) | Observed Structural Revision Effect |
| :--- | :--- | :--- | :--- |
| `F0_DIFFUSE` | `best_cue=0.0003` (`40 EXT, 2 DORM`) | `best_cue=0.0002` (`30 EXT, 1 DORM`) | Passive negative control behaved as expected. |
| `F1_RD_GRAPH` | `best_cue=0.0126` (`0 ACT_DYN`) | **`best_cue=0.3726` (`2 ACT_DYN`)** | Graph-excitable revision unlocked active dynamics & 30× higher cue separation. |
| `F2_EXCITABLE_AUT` | `best_cue=0.0000` (`43/43 EXT`) | **`best_cue=0.4789` (`1M: 0.4197`)** | Degree-scaled coincidence gate broke 100% extinction; reached B4 finalist. |
| `F3_OSC_PHASE_AMP` | `0/36 ACT_DYN` (`11 NOISE, 10 SAT`) | **`14/46 ACT_DYN` (`13/15` in `fv=3`)** | Subcritical Hopf bistability produced clean sparse `0.18–0.24` active regime at `65k` & `1M`. |
| `F4_RECEPTIVE_ATTR` | `best_cue=0.2495` | **`best_cue=0.5930`** (`best_sc=3.200`) | Strong dormant awakening in discovery; B4 finalist underperformed (`0.0000`) on unseen `T4` seed. |
| `F5_MODULATORY` | `best_cue=0.9700` (`fv=2`) | **`best_cue=0.9702` (`1M: 0.9602`)** | Divisive inhibition (`fv=2`) reproducibly discriminated same-port temporal pulses. |
| `F6_PROGRAM_VM` | `151/190 ACT_DYN`, `best_cue=0.1087` | **`143/182 ACT_DYN`, `best_cue=0.0998`** | Sustained across `65k` & `1M`; Wave 1B added matched causal lesion telemetry. |
| `F7_SIMPLEX_CHEM` | `25 SAT, 13 EXT`, `cue=0.0004` | `27 SAT, 11 EXT`, `cue=0.0000` | Negative result: Michaelis–Menten `fv=3` still collapsed to saturation/extinction. |
| `F8_PRED_RESIDUAL` | `19 ACT_DYN`, `best_cue=0.0091` | `16 ACT_DYN`, **`best_cue=0.0482`** | Sustained `ACTIVE_DYNAMIC` on `T0_LATTICE_2D` (`act=0.87`, `cue=0.033–0.038` in B4). |

---

## 3. Wave 1B Locked Holdout Validation (`B4_LOCKED_HOLDOUT`, 3 Disjoint Roots × `2×` Horizon)

| Finalist Family | Topology & Warm Init | Val $N$ | `fv` | Regime | Active Frac | Dose Bal | `cueAB_out` (3 roots) | Matched Lesion Signed Loss (`T / NT`) |
| :--- | :--- | ---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`F5_MODULATORY`** | `T1_RAND_REG` / `W2_DORMANT` | 32,768 | 2 | `EXTINCTION` (dormant) | `0.000` | `True` | **`0.9544, 0.9554, 0.9577`** | `NA` (dormant baseline) |
| **`F2_EXCITABLE_AUT`** | `T4_DEGREE_HET` / `W0_COLD` | 65,536 | 3 | `EXTINCTION` (dormant) | `0.000` | `True` | **`0.3899, 0.4383, 0.4538`** | `NA` (dormant baseline) |
| **`F6_PROGRAM_VM`** | `T4_DEGREE_HET` / `W4_MULTI` | 65,536 | 0 | **`ACTIVE_DYNAMIC`** | `0.755–0.761` | `True` | **`0.0938, 0.0967, 0.1049`** | `-0.0023/0.0020`, `-0.0020/-0.0034`, `0.0007/-0.0038` |
| **`F8_PRED_RESIDUAL`** | `T0_LATTICE_2D` / `W2_DORMANT` | 65,536 | 2 | **`ACTIVE_DYNAMIC`** | `0.866–0.871` | `True` | `0.0333, 0.0353, 0.0380` | `-0.0042/-0.0056`, `0.0001/-0.0002`, `0.0008/-0.0012` |
| **`F3_OSC_PHASE_AMP`** | `T0_LATTICE_2D` / `W1_SHUFFLED` | 65,536 | 3 | **`ACTIVE_DYNAMIC`** | `0.222–0.245` | `True` | `0.0005, 0.0005, 0.0005` | `0.0000/0.0000` |
| `F1_RD_GRAPH` | `T2_SMALL_WORLD` / `W2_DORMANT` | 65,536 | 2 | `EXTINCTION` | `0.000` | `True` | `0.0046, 0.0046, 0.0046` | `NA` |
| `F4_RECEPTIVE_ATTR` | `T4_DEGREE_HET` / `W2_DORMANT` | 32,768 | 0 | `EXTINCTION` | `0.000` | `True` | `0.0000, 0.0000, 0.0000` | `NA` |
| `F7_SIMPLEX_CHEM` | `T5_RECEPTIVE` / `W1_SHUFFLED` | 32,768 | 1 | `EXTINCTION` | `0.000` | `False` | `0.0000, 0.0000, 0.0000` | `NA` |

---

## 4. Artifact & Provenance Manifest

| Artifact | Location | Status | SHA-256 |
| :--- | :--- | :--- | :--- |
| Wave 1A summary & B4 manifest | `runs/wave1a/{campaign_summary,b4_frozen_manifest}.json` | Checked in | Committed at `a8e4867` |
| Wave 1B tests (`17/17 PASS`) | `runs/wave1b_tests.json` | Checked in | Committed at `a8e4867` |
| Wave 1B summary | `runs/wave1b/campaign_summary.json` | Checked in | `7178e550558c28963e294d2c7c4f15e74fc95e800e6d4d34129bcd422a8d58be` |
| Wave 1B B4 frozen manifest | `runs/wave1b/b4_frozen_manifest.json` | Checked in | `13aab668d6b745291711dc56524e5a55fc0138539dee4f16ac6887310e7a12df` |
| Wave 1A raw 552-root JSONL | `/tmp/sc_artifacts/EXP-0012/wave1a_20261205/campaign_trace.jsonl` | Local external | `68c405282a514484d4f413cad90e0738a91641ab03cfb87559e9429244add9b8` |
| Wave 1B raw 552-root JSONL | `/tmp/sc_artifacts/EXP-0012/wave1b_20261205/campaign_trace.jsonl` | Local external | `907574977b8d37863078e70934e9337de311ec5cbfcd7d2338acd8472800a27b` |

---

## 5. Next Smallest Discriminating Experiments (Post-Wave 1 Recommendations)

1. **Cross-Root Frozen Decoder & Spatial/Modular Localization on `F6b_OUTER_EVO` + `F5 fv=2` + `F2 fv=3`:** Wave 1 established strong dose-balanced disjoint-downstream separation (`0.095–0.960`), but matched lesions on `F6` showed distributed redundancy rather than localized causal bottlenecks. Testing modular graphs (`T3_MODULAR`) with bridge lesions and cross-root invariant feature decoders will directly test G2/G3 selective routing.
2. **Endogenous Credit Assignment Upgrade for `F6c`:** Since `F6b_OUTER_EVO` achieved `84×` over random bank while `F6c_RECIPIENT_FEEDBACK` tied `YOKED`/`SHUFFLED`, the next `F6c` step should test **multi-step predictive-error recipient feedback** (rewarding senders whose messages reduce recipient surprise on recurring temporal motifs) rather than instantaneous sign-alignment heuristics.
3. **Optional Wave 2 Ultra-Scale (`15M` nodes, separate owner release):** Run exploratory `15M`-node lifetimes (`d=16/32`) for the four preserved regime archetypes (`F5 fv=2`, `F2 fv=3`, `F6b_OUTER_EVO`, `F3 fv=3`) plus small-scale-inconclusive representatives.
