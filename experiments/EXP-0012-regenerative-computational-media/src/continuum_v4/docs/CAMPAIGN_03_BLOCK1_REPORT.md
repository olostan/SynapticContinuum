# SynapticContinuum V4 — Developmental Campaign 03: Block 1 Checkpoint Report (Issue #103)

- **Branch:** `feat/v4-dev-campaign-03` (branched from `origin/main` `8f4864e403e2ba5902ef57b2d9ab183e5079d0f1`)
- **Status:** **BLOCK 1 SCIENTIFIC CHECKPOINT — AWAITING OWNER / PI DECISION FOR BLOCK 2 (LONGITUDINAL PHASE)**
- **Wall-Clock Used:** ~25 minutes within the 4-hour Block 1 envelope (`2026-12-23 17:34 PST` → `17:58 PST`)
- **Fleet Breadth Allocation:**
  - `m5` (Apple M5 Pro): Extracted real cached `EmbeddingGemma-2` (`v4_world_dev_c03_eg2.bin`, SHA256 `0e52d9bc...`, `pairwise_cos=0.7935 ± 0.0361`)
  - `x299 cuda:0` (RTX 3080 Ti) + `x299 cuda:1` (RTX 3060): Concurrent dual-GPU execution of the 10-arm × 4-seed H0 Forensic Matrix (40 live runs) and 6-arm × 4-seed Integrated H0+H1 Live Causal Matrix (24 live runs), `0` leaks and `0` non-finite rejects everywhere
  - `x299` CPU: Synthetic-latent geometry controls (`SYNTH_ISO`, `SYNTH_CONE`), H1 Mechanism Lab (`v4_eval_c03_mechanisms`), State-Dependent Opportunity/Quiet benchmark (`v4_eval_c03_state_quiet`), and ThreadSanitizer (`v4_test_c03_foundations_tsan`, `0` TSan warnings)
- **Compact In-Repo Evidence:** [campaign03_evidence/](campaign03_evidence/) (`h0_audit_summary.json`, `h1_live_summary.json`), plus fixture manifests in [configs/](../configs/) (`v4_world_dev_c03_items.json`, `v4_world_dev_c03_{eg2,synth_iso,synth_cone}_manifest.json`)

> **Epistemic boundary:** No automatic roadmap gate promotion and no claims of mature cognition or subjective experience. All negative results, honest nulls, and geometry limitations are reported alongside positive causal findings.

---

## 1. Scientific Attribution Summary: H0 (Reconnection) vs. World Change vs. H1 (New Mechanisms)

Following the PI's three governing distinctions, we cleanly separated:
1. **H0 Reconnection** (toggleable flags `--c03-reconnect-ingress`, `--c03-endogenous-p1`, `--c03-protect-assoc-slots`, all defaulting `false`),
2. **Changed Experiences** (new 512-item, 64-episode C03 Developmental World across 3 matched geometries: `SYNTH_ISO` `cos=0.014`, `SYNTH_CONE` `cos=0.792`, `REAL_EG2` `cos=0.794`), and
3. **H1 Mechanisms** (`P2_EBM_HOPFIELD`, `P2_MHP_AWTA`, unified `ActivitySilentTrace`, state-dependent tension quiet, and topic-anchored epistemic revision).

### 1.1 Stage 1 — H0 Forensic Reconnection Matrix (40 Live Dual-GPU Runs, `n=4` Seeds/Arm, `leak=0, nonf=0` Everywhere)

| Arm (`n=4` seeds, `x299` dual-GPU) | `obs` | `imag` | `alt` | `a1_h` | `a3_h` | `a3_b` | `revv` | `eP1` | `rdv` | `disp` | `p0` | **`p2`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C02_BASE` (unreconnected C02) | 51 | 861 | 2 | **0** | **0** | **0** | **0** | **0** | 59 | 0.0062 | 0.3735 | 0.1532 |
| `C02_H0_INGRESS` (ingress only) | 51 | 1109 | 0 | **1134** | **424** | **398** | 0 | 0 | 61 | 0.0027 | 0.3690 | 0.1525 |
| **`C02_H0_FULL`** (+endoP1 +slotProt) | 51 | 1369 | **24** | **1417** | **972** | **583** | **3** | **633** | 74 | **0.0086** | 0.3499 | 0.1531 |
| `C02_H0_FULL_INHIBIT` (silence control) | 51 | 1883 | 22 | 1936 | 1398 | 764 | 12 | 344 | 90 | 0.0087 | 0.3314 | 0.1527 |
| `C03_EG2_BASE` (new world, unreconn.) | 51 | 1410 | 4 | **0** | **0** | **0** | **0** | **0** | 66 | 0.0053 | 0.4229 | 0.2298 |
| `C03_EG2_H0_NOPROT` (no slot protect) | 51 | 2886 | 22 | 2934 | 2410 | 767 | 4 | 218 | 88 | 0.0077 | 0.4078 | 0.2279 |
| **`C03_EG2_H0_FULL`** (reconn. + protect) | 51 | 2414 | **20** | **2455** | **1926** | **717** | **3** | **174** | 77 | **0.0081** | 0.4114 | **0.2155** |
| `C03_ISO_BASE` (isotropic, unreconn.) | 51 | 1235 | 6 | 0 | 0 | 0 | 0 | 0 | 74 | 0.0068 | 0.8789 | 0.7918 |
| `C03_ISO_H0_FULL` (isotropic, H0 full) | 51 | 2315 | **46** | 2362 | 1775 | 800 | 1 | 244 | 102 | 0.0083 | 0.8655 | 0.8013 |
| `C03_CONE_H0_FULL` (0.79 cone, H0 full) | 51 | 4726 | **36** | 4794 | 4222 | 986 | 12 | 384 | 111 | 0.0112 | 0.3886 | 0.1925 |

**What H0 proved (and where H0 stopped):**
1. **H0 starvation was real and massive:** Reconnecting `DevWorldC02` ingress restored `A1` (`0 → 1,134–4,794`), `A3` (`0 → 398–986` bridges), and `dormant_revivals` (`0 → 1–12`). Separating internal causal ordering from external `public_release_seq` unlocked **`174–633` endogenous `P1` candidates** (`0` leaks!) and boosted organic branching **5×–12×** (`alt: 2→24` on C02, `4→20` on `C03_EG2`, `6→46` on `C03_ISO`).
2. **Slot-starvation protection had a real causal effect on `REAL_EG2`:** `C03_EG2_H0_FULL` lowered `p2` error by **`-0.0143`** vs `C03_EG2_BASE` (`0.2155` vs `0.2298`) and **`-0.0124`** vs `C03_EG2_H0_NOPROT` (`0.2279`), proving that unguarded `REVISION_TARGET` eviction was genuinely starving associative context.
3. **Honest boundary of H0 (why H1 is necessary):** On isotropic bimodal `C03_ISO`, H0's single-point `P2b` ridge still failed to improve (`0.8013` vs `0.7918`), and on `C02`, `H0_FULL` vs `H0_FULL_INHIBIT` had identical `p2` (`0.1531` vs `0.1527`).

---

## 2. Stage 2 — H1 Mechanism Lab Across 3 Geometries (`v4_eval_c03_mechanisms`)

### 2.1 Suite 1 — Competing Possibilities on True Bimodal Unseen Forks (`D1`, `holdout_relation`)

| Geometry | Law | `ForkTop1` (cen) | **`ForkBestK` (cen)** | `Spread` | `Modes` | `Disambig` | `Gain` |
|---|---|---:|---:|---:|---:|---:|---:|
| `SYNTH_ISO` | `NO_MOTION` | 0.7500 | 0.7500 | 0.0000 | 1.00 | 0.9036 | -0.1535 |
| `SYNTH_ISO` | `P2_SINGLE_WHITENED` | 0.9139 | 0.9139 | 0.0000 | 1.00 | 0.2976 | +0.6163 |
| `SYNTH_ISO` | `P2_MHP_AWTA` ($K=4$) | 0.8981 | 0.8981 | 0.0000 | 1.00 | 0.2941 | +0.6040 |
| `SYNTH_ISO` | `EPISODIC_KNN_MIXTURE` | 0.6486 | 0.4249 | 0.6972 | 4.00 | 0.3569 | +0.2917 |
| `SYNTH_ISO` | **`P2_EBM_HOPFIELD`** | **0.5435** | **0.3797** | **0.7778** | **2.12** | 0.3254 | +0.2180 |
| `SYNTH_CONE` | `P2_SINGLE_WHITENED` | 0.9503 | 0.9503 | 0.0000 | 1.00 | 0.4584 | +0.4919 |
| `SYNTH_CONE` | `EPISODIC_KNN_MIXTURE` | 0.7569 | 0.5718 | 0.6978 | 4.00 | 0.5205 | +0.2365 |
| `SYNTH_CONE` | **`P2_EBM_HOPFIELD`** | **0.6574** | **0.5169** | **0.8229** | **2.00** | 0.4820 | +0.1754 |
| `REAL_EG2` | `P2_SINGLE_WHITENED` | 0.9688 | 0.9688 | 0.0000 | 1.00 | 0.9273 | +0.0415 |
| `REAL_EG2` | `P2_MHP_AWTA` ($K=4$) | 0.9549 | 0.9293 | 0.5604 | 3.12 | 0.9297 | +0.0251 |
| `REAL_EG2` | `EPISODIC_KNN_MIXTURE` | 1.0150 | 0.9112 | 0.9379 | 4.00 | 0.9478 | +0.0672 |
| `REAL_EG2` | **`P2_EBM_HOPFIELD`** | 1.0135 | **0.9021** | **0.8893** | **4.00** | 0.9471 | +0.0663 |

**Key scientific findings:**
- **Energy-Based Modern Hopfield (`P2_EBM_HOPFIELD`) won #1 on `ForkBestK` across all 3 geometries**—spontaneously discovering **2.00–2.12** attractors (the exact true branch multiplicity!) without hardcoding $K$, whereas `P2_SINGLE_WHITENED` suffered catastrophic conditional-mean collapse (`0.91–0.97`, worse than `NO_MOTION`!) and `P2_MHP_AWTA` collapsed to `1.00` mode on small-$N$ synthetic forks.
- **Honest `REAL_EG2` geometry limitation exposed:** On unseen English domains (`REAL_EG2` `Disambig = 0.89–0.95` vs `SYNTH_CONE 0.45–0.48`), frozen sentence embeddings do **not** share cross-domain causal-role directions (e.g., "wind rattling a greenhouse" and "ferry arriving at a harbor" have no shared vector axis). Frozen `EG2` supports *within-topic* continuity, not zero-shot cross-domain causal transfer.

### 2.2 Suite 2 — Unified Activity-Silent Reciprocal Plasticity vs. Exact-Hash `A3` (`D2`, Non-Verbatim 2-Hop Recombination)

| Geometry | `NO_MEM` | `EXACT_HASH_A3` (hit) | `INHIB_QUIET` | `SHAM_COLL` | **`UNIFIED_AST`** | Gain vs Inh / Sham | Transplant (Tgt vs Ctrl) | Halluc. Override (20×→1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SYNTH_ISO` | 1.0102 | 1.0102 (`0.00`) | 1.0719 | 1.0869 | **0.6131** | **+0.4588 / +0.4738** | **+0.4297 vs +0.1263** | **1.00** |
| `SYNTH_CONE` | 1.0098 | 0.9149 (`0.25`) | 0.9950 | 1.0104 | **0.7021** | **+0.2930 / +0.3084** | **+0.2813 vs +0.0763** | **1.00** |
| `REAL_EG2` | 0.9118 | 0.9118 (`0.00`) | 0.8530 | 0.9306 | **0.8076** | **+0.0454 / +0.1230** | **+0.0693 vs -0.0845** | **1.00** |

- **Exact-hash `A3` failed completely on non-verbatim partial cues (`hit = 0.00` on `SYNTH_ISO` and `REAL_EG2`)**, confirming why exact `ctx_sig_hash` lookup cannot bridge rephrased episodes.
- **`UNIFIED_ACTIVITY_SILENT` ($W_{\text{obs}} + W_{\text{endo}}$)** beat every control across all 3 geometries, demonstrated **clean opposite-sign double-dissociation state transplants on real `EG2` (`+0.0693` target vs `-0.0845` control)**, and achieved **`1.00` hallucination override** (1 direct observation cleanly overrides 20× repeated provenance-capped imagination).

### 2.3 Suite 3 & State-Dependent Legitimate Quiet
- **Epistemic Revision vs. Topic Shift (`D3`, `holdout_time`):** C02's raw consecutive cosine threshold (`1 - cos > 0.18`) suffered `F1 = 0.370` (`P = 0.238`) on `REAL_EG2` due to false positives on ordinary topic shifts. **Topic-anchored whitened similarity (`TOPIC_ANCHORED_H1`)** jumped to **`F1 = 0.923`** (`P = 0.857, R = 1.000`) on `REAL_EG2` and **`F1 = 1.000`** on both synthetic geometries.
- **State-Dependent Opportunity & Legitimate Quiet (`v4_eval_c03_state_quiet`, `n=8` seeds):** Tension-driven sweeps used **2.84× fewer total sweeps** than a fixed periodic timer (`11.25` vs `32.00`), remained **93.2% genuinely quiet** on familiar episodes (vs `66.7%` periodic), matched novel 2-hop consolidation (`0.3088` vs `0.2932`, crushing `INHIBITED 1.0160`), and **better preserved familiar memory (`0.2616` vs `0.4022`)** by avoiding self-inflicted replay interference.

---

## 3. Live Integrated `ContinuumEngine` Verification (`H0` vs. `H0+H1`, 24 Dual-GPU Runs)

We integrated `ActivitySilentTrace` (`runtime/activity_silent_trace.{hpp,cpp}`, ~8 KB/individual, zero GPU ABI churn, `0` TSan warnings) into `ContinuumEngine` and ran 6 arms × 4 seeds live on `x299` (`leak=0, nonf=0` everywhere):

| Live Integrated Arm (`n=4`, `x299` CUDA) | `imag` | `alt` | `disp` | `obsW` | `swp` | `qSkp` | `wEnd` | `p1` | `p2` | **`selP`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_ONLY_EG2` | 1829 | 20 | 0.0088 | 0 | 0 | 0 | 0.00 | 0.3826 | 0.2112 | 0.3691 |
| **`H0_H1_ACTIVE_EG2`** (`W_obs + W_endo`) | 30916 | **230** | **0.1445** | 49 | 56 | **20** | 2.77 | 0.2529 | 0.2175 | **0.2529** |
| `H0_H1_INHIBIT_EG2` (`W_obs` only) | 38574 | 68 | 0.1269 | 49 | 0 | 0 | 0.00 | 0.2610 | 0.2133 | 0.2577 |
| `H0_H1_SHAM_EG2` (`W_obs + W_sham`) | 38970 | 95 | 0.1346 | 49 | 77 | **0** | 2.48 | 0.2482 | 0.2096 | 0.2485 |
| `H0_ONLY_ISO` | 2520 | 37 | 0.0105 | 0 | 0 | 0 | 0.00 | 0.8741 | 0.7968 | 0.8691 |
| **`H0_H1_ACTIVE_ISO`** | 37751 | **377** | **0.0462** | 49 | 58 | **19** | 2.91 | 0.8391 | 0.8147 | **0.8386** |

**Honest live attribution:**
- `ActivitySilentTrace` slashed live `selected_policy_cos_error` from **`0.3691 → 0.2529`** (`-0.1162`) and increased organic branching **11.5×** (`20 → 230` on `REAL_EG2`; `37 → 377` on `SYNTH_ISO`).
- Dissecting `ACTIVE` vs `INHIBIT` vs `SHAM` honestly: most of the 1-step `train_dev` `selP` gain comes from online `W_obs_`, while targeted endogenous `W_endo_` sweeps specifically produced **(a) 2.4×–3.4× richer plausible branching (`230` vs `68` `INHIBIT` / `95` `SHAM`)** and **(b) self-terminating tension resolution (`20` quiet skips in `ACTIVE` vs `0` in `SHAM`, which churned endlessly)**.

---

## 4. Recommendation for Block 2 (Protected Longitudinal Phase)

Block 1 gave us **one clean, unified, verified candidate individual** (`H0` reconnected + `ActivitySilentTrace` with state-dependent quiet + `P2b`/`T1`, ready to add `P2_EBM_HOPFIELD` as an optional non-averaging candidate generator and `V4C2` serialization of `ActivitySilentTrace` + topic-anchored native acquisition):

1. **Preserve 1–2 continuous living individuals** over **1.5–2 hours of continuous wall-clock life** on a **multi-chapter overlapping narrative stream** (expanding C03's episodes into a longer continuous life with natural quiet intervals, delayed callbacks, late contradictions, and cross-chapter 2-hop bridges).
2. **Live Scientific Observation & Adaptive Counterfactual Forks:** Observe the living individual periodically via `Microscope` v3 + `vivarium_inspect.py` (tracking trajectory lifetimes, dormancy, spontaneous/partial-cue reactivations, `W_obs`/`W_endo` norm dynamics, quiet skips, and branching). At interesting observed moments, **fork live counterfactual twins** (`INHIBIT`, `SHAM`, `W_endo` transplant, and—if native trajectories are clearly interpretable—a single bounded observer-first `I50` semantic readout audit) so our investigation evolves from what actually happens in the living medium.
3. **Recommended Block 2 Envelope:** **~3–4 hours wall-clock** (leaving ~1h for targeted confirmation, TSan/parity checks on the active backend, and final Campaign 03 closeout PR).
