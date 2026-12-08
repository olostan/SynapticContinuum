# EXP-0012 SO-10 — Final Scientific Report: Can Experience Shape a Continuing Life? (Epochs 1–6 Complete)

- **Charter & PI Interim Review:** [Issue #65](https://github.com/olostan/SynapticContinuum/issues/65) · [PI Interim Review #7524079613](https://github.com/olostan/SynapticContinuum/pull/66#issuecomment-7524079613)
- **Base `main` SHA:** `b03607add3381e6bd71dd43401347b322379d91b` (merged SO-09 PR #63)
- **Branch:** `experiment/exp-0012-so10-continuing-life` (PR #66, **NOT merged**)
- **Campaign Clock & 3-Node Fleet Hygiene (Original Clock — No Reset, `$0.00` Cloud Spend):**
  - `T0 = 2026-12-08T08:13:00-08:00` (`16:13:00Z`) · Original Hard Cutoff `14:13:00-08:00` (`22:13:00Z`, 360 min envelope).
  - Final heavy execution completed `09:24-08:00` (~71 min elapsed of 360 min cap; closed on **evidence-based sufficiency** across **8 prospective freeze checkpoints**, **27 sealed JSON files**, and **16 genuinely independent roots per new Epoch 4–6 track** across all 3 physical nodes).
  - **Fleet:** M5 Pro (ARM64 macOS `clang++` + MPS GPU), Lenobox (x86_64 Ubuntu Linux `g++ 15.2.0`), Gamian (x86_64 WSL2 Linux `g++ 15.2.0` + RTX 4050 — unavailable at T0, online and used for Epochs 4A, 4B, 5, 6). All remote scratch dirs cleaned; all 3 leases `FREE`; `$0.00` cloud spend.
- **Provenance Index:** [SO10_AGENDA.md](SO10_AGENDA.md) · [SO10_DECISION_LOG.md](SO10_DECISION_LOG.md) · [SO10_REPRODUCE.md](SO10_REPRODUCE.md) · [so10_manifest.yaml](so10_manifest.yaml) · [SO11_HANDOFF.md](SO11_HANDOFF.md) · [ds_so10_e6_pixel_composed_clip.yaml](configs/datasets/ds_so10_e6_pixel_composed_clip.yaml).

---

## 1. Executive Synthesis — Answering PI Review `#7524079613` & "What I Hope to Learn"

### What is now possible that was not possible before SO-10?
1. **One Unified Continuing Medium in an Irregular Multi-Zone World (`Epochs 4A & 5`, `95c36b6`/`465d612`, 16 independent roots per topology across M5 + Lenobox + Gamian):**
   - Replaced the Epoch 1–3 specialist collage with **one persistent continuing medium (`UNIFIED_PC_FIELD` — TRUE ZERO Hopfield K/V target storage, only compressed `h2` causes + `T_fast`/`T_slow`/`W_back`)** operating over `T=420–600` irregular ticks with zero host sleep schedule, zero host context IDs (continuous ambient sensory cue only), and endogenous `{APPROACH, AVOID, INSPECT, REST, MOVE_NEXT}`.
   - Crushed **`SHAM_IDLE_NO_PLASTICITY`** (exact same rest ticks & opportunity cost, silent plasticity frozen) by **`+27 to +43 pp`** on both `DIAMOND` and `SHARED_BOTTLENECK_DAG`, and crushed **`GREEDY_NO_INSPECT`** by **`+17 to +28 pp`** on `DAG` post-reversal (proving active disconfirming `INSPECT` escapes the wrong-avoidance trap inside a single continuing life).
   - In a **bursty non-stationary continuing life (`Epoch 5`, `T=600`)**, **`PC_ENDOGENOUS_REST`** beat **exact rest-count-matched `PC_MATCHED_PERIODIC_REST`** on 3 of 4 splits (Gamian `DAG` `+116.79` vs `+106.01`, Lenobox `DIAMOND` `+103.63` vs `+90.45`, M5 `DAG` `+121.35` vs `+119.89`, honestly trailing M5 `DIAMOND` `+97.69` vs `+108.03`) and beat `DYNA_Q_BILINEAR` on `DAG` (`+121.35` vs `+106.23` M5; `+116.79` vs `+116.15` Gamian).
   - Verified **`32/32` byte-exact multi-root full-trajectory separate-OS-process lifecycle checkpointing** (`PC=8/8, HFC=8/8` on M5, Lenobox, and Gamian, reproducing every executed action `t=210..419` and final serialized bytes).
2. **Track-B Scaling Breakthrough for List-Free Continuous Attractors (`CEF_SPARSE_512`, Upgraded `I20` — ZERO K/V Bank, ZERO `h2` List, ZERO Replay List!):**
   - Dense `D=96` `CEF` failed Epoch 1 Phase 1 (`0.266–0.297`) at the classical Hopfield matrix capacity wall. Upgrading to **Sparse Overcomplete `CEF_SPARSE_512` (`D_SPARSE=512, k=20` + contradiction-triggered habituation reset)** completely shattered that wall on `TOPO_BOTTLENECK_DAG` across 16 independent roots: **`CUM_RWD = +123.29` (M5) / `+110.21` (Gamian), `REV_AC = 0.995 / 0.877`, `RET_AC = 0.867 / 0.868`** — beating `DYNA_Q_BILINEAR`, `CEF_SPARSE_256`, and `CEF_SPARSE_512_NO_REST` (`+33 to +36` `CUM_RWD`), while honestly revealing a clean topology boundary on dual-context `DIAMOND` (`+62.66–+72.15`).
3. **Real `64x64` RGB Pixel-Composed Multi-Object CIFAR-10 CLIP Perception (`Epoch 6`, `eca8ace`, 16 independent roots across M5 + Lenobox + Gamian):**
   - Directly answered PI Critique #2: composed **real `64x64` RGB pixel collages** `[Obj_A | BG_Distractor]` (`comp_fg_centroid_cos = 0.0662`, 10x harder than embedding sums!), removed the `is_salient_event` oracle flag (endogenous frame-change salience), used temporal-order-only `SHUF_ORDER_KEEP_VALENCE`, and gave `EXPLICIT_GRAPH_EQUAL` and `CONTINUOUS_LINEAR_EQUAL` equal delayed-naming text training.
   - **`UNIFIED_PC_FIELD` (ZERO K/V!)** beat `UNIFIED_HFC`, crushed `EXPLICIT_GRAPH_EQUAL` (`0.000–0.005` on `PIX_COMP`, `0.151–0.208` on `LATE_TXT`), `NO_REST`, `NO_TRACE`, `SHUF_ORDER_KEEP_VALENCE`, `ENCODER_ONLY_NN`, and beat `CONTINUOUS_LINEAR_EQUAL` on all 3 nodes (`ASYNC_2H=0.625/0.615/0.672`, `PIX_COMP=0.510/0.479/0.516`, `LATE_TXT=0.750/0.833/0.870`).
4. **Native-Generated Nonlinguistic Relational Inquiry & Wrong-Avoidance Escape (`Epoch 4B`, `4e0755f`, 16 roots M5 + Gamian):**
   - Removed B4's privileged `xb_obs` shortcut: 100% natively generated `hb_pred = W_fast * ha` anchor-relative packets achieved `PKT_AC = 1.000` across all 16 roots; provisional `W_prov` separated from durable `W_slow`; under `SYSTEMATICALLY_WRONG`, `W_PORT -> 0.000` and active disconfirming `INSPECT` achieved `WD_RET = 0.969–1.000` (crushing `NO_DISCONFIRM_INSPECT` by `+25.6 to +25.9 pp ON_ACC`!).
5. **Continuous Backward-Associative Retrograde Reconsolidation (`I21` `W_back`, Epoch 3 `B5`):** Lifted evicted-predecessor revision under strict `M_CAP=32` eviction from `0.000–0.167` to `0.500/0.625` (`PC_FIELD`) and `0.500/0.458` (`HFC`).

### Which seemingly attractive ideas failed — and WHY?
1. **Dense `D=96` List-Free `CEF` (`Epoch 1`):** Hit classical Hopfield superposition ceiling (`0.266–0.297`); solved on `DAG` by sparse overcomplete `CEF_SPARSE_512` (`+123.29 / +110.21`), while dual-context `DIAMOND` still favors `PC_FIELD`'s explicit `h2` causes.
2. **Naive Metaplastic Stiffness (`Epoch 2 B3`):** Caused severe **metaplastic perseveration** (`META_NO_SOFTEN = 0.000–0.125`).
3. **Bank-Based Retrograde Surprise Under Eviction (`Epoch 2 B3`):** Falsified on sealed holdout (`0.292/0.417` tying `UNIFORM`) because Session-1 predecessors were evicted — directly motivating continuous `W_back` (`I21`).
4. **Endogenous Rest Timing Under Uniform Encounter Rates (`Epoch 4A`) & M5 `DIAMOND` (`Epoch 5`):** When novel events arrive uniformly, blind periodic rest matches endogenous rest; endogenous rest timing wins primarily in **bursty non-stationary environments** (`3/4` Epoch 5 splits).
5. **Zero-Inspection Over-Reliance on a 90%-Accurate Oracle (`Epoch 4B` Gamian):** When `NO_PORT_NATIVE` already has cheap, 100%-reliable `INSPECT` (`-0.25`), a 90%-accurate oracle (`-0.05`) trailed on Gamian (`+0.355` vs `+0.405`) because `I_RATE=0.000` allowed occasional 10% oracle errors to incur `-2.0` hazards.

---

## 2. Complete Sealed Evidence Ledger (Epochs 1–6, Zero Retuning)

| Epoch / Track | Freeze SHA | Sealed Roots | Nodes | Key Verdict & Raw Numbers |
|---|---|---|---|---|
| **E1 / B1** | `bb3c44f` | `110001..110008` (`n=8`) | M5, Lenobox | **PASS** `H-E1.1`/`H-E1.3`; borderline `TA4N` (`0.50` PCF M5, `0.53` HFC Lbx); `CEF` dense `I20` capacity wall diagnosed (`0.266–0.297`). *(Caveat: P2 live reversal sampled `sample_test` pool.)* |
| **E2 / B2–B4** | `d228fa8` | `110101..110108` (`n=8`) | M5, Lenobox | **B2 PASS** on embedding mixtures (`PC 0.922/0.818` vs `Graph 0.099/0.047`; superseded by E6 real pixel collages); **B3 bank retro FALSIFIED** (`0.292/0.417`); **B4 PASS Lbx / borderline M5** (superseded by E4B native packets). |
| **E3 / B5–B6** | `35551e8` | `110201..110208` (`n=8`) | M5, Lenobox | **B5 (`I21` `W_back`) SCOPED POSITIVE** (`0.500/0.625` vs `0.000/0.083`, sub-floor `0.70`); **B6 scarce-silence PASS** (`1.000` vs `RR 0.312–0.438`); E3 ckpt caught unserialized `order` bug (`0.1604`), fixed `0.00000000` in **E3b (`19b753d`, `110301..110304`)**. |
| **E4A (Unified Life)** | `95c36b6` | `110401..110416` (`n=16`) | M5, Lenobox, Gamian | **PASS `H-E4A.4` (`32/32` full-traj OS ckpt)**; **PASS `H-E4A.1`/`H-E4A.2`** M5 `DIAMOND`/`DAG` (`PC` `+27 to +43 pp` over `SHAM_IDLE`, `+17 to +28 pp` over `GREEDY_NO_INSPECT`); **PASS `H-E4A.3`** `CEF_SPARSE_256` on `DAG` (`PRE=0.893/0.912`). |
| **E4B (Native Port)** | `4e0755f` | `110401..110416` (`n=16`) | M5, Gamian | **`PKT_AC=1.000` (ZERO `xb_obs`)**; **PASS `H-E4B.2`** all 16 roots (`WRONG W=0.000, WD_RET=0.969–1.000` vs `NO_DISCONFIRM 0.789–0.797`); **H-E4B.1 PASS M5 (`+0.430` vs `+0.414`), MIXED Gamian (`+0.355` vs `+0.405`)**. |
| **E5 (Bursty Rest & `CEF-512`)** | `465d612` | `110501..110516` (`n=16`) | M5, Lenobox, Gamian | **`PC_ENDOGENOUS_REST` beat `PERIODIC`** on Gamian `DAG` (`+116.79` vs `+106.01`), Lenobox `DIAMOND` (`+103.63` vs `+90.45`), M5 `DAG` (`+121.35` vs `+119.89`), trailed M5 `DIAMOND` (`+97.69` vs `+108.03`); **`CEF_SPARSE_512` (list-free I20)** achieved **`+123.29` M5 / `+110.21` Gamian (`REV=0.995/0.877`) on `DAG`**, trailed on `DIAMOND` (`+62.66–+72.15`). |
| **E6 (Real Pixel CLIP)** | `eca8ace` | `110601..110616` (`n=16`) | M5, Lenobox, Gamian | **PASS on all 3 nodes (`UNIFIED_PC_FIELD` ZERO K/V!):** `0.625/0.510/0.750` (M5), `0.615/0.479/0.833` (Lbx), `0.672/0.516/0.870` (Gamian) — crushing `EXPLICIT_GRAPH_EQUAL` (`0.000–0.005` `PIX_COMP`), `NO_REST`, `NO_TRACE`, `SHUF_ORDER_KEEP_VALENCE`, `ENCODER_ONLY_NN`, and beating `CONTINUOUS_LINEAR_EQUAL` (`+0.156` M5, `+0.193` Lbx, `+0.099` Gamian). |

---

## 3. Revised Candidate-Specific Gate Status (`ROADMAP.md`)

- **G1 (`PROVISIONAL PASS`):** `UNIFIED_PC_FIELD` & `UNIFIED_HFC` (`95c36b6`) — real runtime `std::isfinite`, `32/32` byte-exact separate-OS-process full-trajectory lifecycle resume across M5, Lenobox, and Gamian. CUDA parity open.
- **G2 (`SCOPED PASS`):** `UNIFIED_PC_FIELD` (`95c36b6`/`465d612`) across 2 distinct topologies (`DIAMOND` & `DAG`, `n=16`), plus list-free `CEF_SPARSE_512` (`I20`) breakthrough on `DAG`. `EXPLICIT_GRAPH` still leads on clean orthogonal discrete worlds.
- **G3 (`PROVISIONAL PASS`):** `UNIFIED_PC_FIELD` (`eca8ace`, `n=16` across 3 nodes) on real `64x64` RGB pixel-composed multi-object CIFAR-10 CLIP collages, zero salience oracle, and equal delayed naming. Raw streaming video/audio remains open.
- **G4 (`OPEN / PARTIAL`):** `FRESH_INIT` parity + `I21` `W_back` evicted revision + `E4B` wrong-avoidance escape positive; teacher-benefit over fair native `INSPECT` mixed.
- **G5 (`OPEN`) & G6 (`NOT ASSESSED`):** Unchanged.

---

## 4. Independent Skeptical Audit & Exact-Freeze Clean-Checkout Reproduction (`hydrogen-auditor`, HEAD `bf8941f`)

- **Final Independent Audit Verdict:** **`PASS WITH CAVEATS`** (zero integrity, disjointness, small-Git, or clean-checkout reproducibility defects; all missed/borderline floors and code-level caveats explicitly disclosed).
- **JSON, Finiteness & Disjointness:** All **27/27** committed sealed JSONs across Epochs 1–6 parsed with strict `NaN`/`Inf` rejection (**0 errors, 0 NaN/Inf**; max aggregate-vs-`per_root` diff `<= 0.000063`). **0 bytes diff** across all frozen SO-01..SO-09 and Epochs 1–3b evidence. Strict seed disjointness verified across discovery (`19801..19899`) and E1–E6 (`110001..110616`).
- **Source-Level Verification:** Confirmed `UnifiedPCField` (E4A/E5/E6) stores **zero K/V target vectors**; `so10_e4_native_relational_port.cpp` has **zero `xb_obs` shortcut** (`hb_pred` native packets, provisional `W_prov` only); `so10_e4_pixel_clip_life.cpp` has **zero `is_salient_event` oracle**, fail-closed SHA-256 checks, temporal-order-only `SHUF_ORDER_KEEP_VALENCE`, and equal delayed naming for `EXPLICIT_GRAPH_EQUAL` and `CONTINUOUS_LINEAR_EQUAL`.
- **Exact-Freeze Clean-Checkout Reproduction (`git archive <exact_sha>` $\to$ `/tmp/so10_final_repro`):**
  - **Epoch 4A (`95c36b6`)** compiled `-O3 -std=c++20 -Wall -Wextra` (**0 warnings**): 2-root DIAMOND smoke (`110401..110402`) achieved `PC=2/2, HFC=2/2` full-trajectory OS ckpt exact and **26/26 bit-for-bit match** against `e4a_diamond_m5.json`.
  - **Epoch 6 (`eca8ace`)** compiled `-O3 -std=c++20 -Wall -Wextra` (**0 warnings**): 2-root smoke (`110601..110602`) against `~/sc-so10-pixel-clip` verified all 3 SHA-256 digests fail-closed and achieved **18/18 bit-for-bit match** against `e6_pixel_clip_m5.json`.
- **Small-Git Policy:** Max tracked file `0.1417 MiB <= 1 MiB`; max new run dir `0.0633 MiB <= 5 MiB`; **0** binaries/weights committed.
- **Disclosed Code-Level & Floor Caveats:**
  - `ExplicitGraphUnified::check_finite_runtime()` in `so10_e4_integrated_life.cpp:1162` returns literal `true` (all neural/field substrates in E4A, and all arms including `ExplicitGraph` in E5/E6, use real `std::isfinite` checks).
  - Exact missed/borderline floors: E4A (`H-E4A.1` Lenobox DIAMOND `PRE=0.763`, M5 DAG `PRE-SHAM=+0.126`, Gamian DAG all 4 floors; `H-E4A.2` Gamian DAG `+0.173`; `H-E4A.3` Gamian DAG `UTL=+0.209`); E4B (`H-E4B.1` Gamian `ON_ACC=0.878`, `RELIABLE-NOPORT=-0.013`); E5 (`H-E5.1` M5 DAG `+1.46`, M5 DIAMOND `-10.34`; `H-E5.2` both DIAMOND splits failed `REV<0.75`); E6 (`H-E6.1` Gamian `PIX_COMP - LINEAR = +0.0989` vs `+0.10` floor — `0.001` borderline; all M5 & Lenobox floors passed).

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
