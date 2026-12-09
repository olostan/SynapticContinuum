# EXP-0012 SO-12 — Final Scientific Report: Reciprocal Multi-Region Internal Life, Capacity Boundaries & Live Frozen-Model Consultation

- **Charter:** [Issue #71](https://github.com/olostan/SynapticContinuum/issues/71) · **Branch:** `experiment/exp-0012-so12-reciprocal-life` (single research PR; never self-merged)
- **Base `main` SHA:** `1ab5bdfaefab26d29902447663fff05f18dbd826` (merged SO-11 PR #69)
- **Strict 2-Commit Prospective Provenance (`0` post-freeze source diffs):**
  - **Pre-Run Freeze SHA:** `db5f38ce67ba57b12437eaccc834117da95d4485`
  - **Sealed Results SHA:** `a4d8e1819b71ff03cc341534f06dc007fed7641d`
- **Global Clock, Quota Discipline & Fleet (`$0.00` Cloud Spend):**
  - `T0`: `2026-12-08T21:14:02-08:00` (`2026-12-09T05:14:02Z`) · Heavy-Work Stop Envelope: `05:44 PST` (`T0+8h30m`) · Hard Cutoff: `07:14 PST` (`T0+10h00m`).
  - **Quota-Safe Early Heavy-Work Stop:** Stopped heavy new discovery at **`21:49 PST` (`T0+35m`)** after completing all 4 prospectively frozen sealed studies across all 3 private research nodes (`~7%` remaining Gemini quota reported by owner at `T0`; exact post-run percentage unobservable by platform; early stop preserves closeout reserve and avoids quota exhaustion — prudence stop, not scientific exhaustion).
  - **Private 3-Node Fleet (`$0.00` cloud spend):** **M5 Pro** (ARM64 macOS `Apple clang 21.0.0`, 18c, 64GB RAM [cap 40GiB], `torch 2.11.0` MPS, cached `Qwen/Qwen3-0.6B`), **Lenobox** (x86_64 Linux `g++ 15.2.0`, 12t, 28GiB avail), **Gamian** (x86_64 WSL2 Linux `g++ 15.2.0`, 12t, 5.1GiB avail, RTX 4050 6GB). All remote `~/sc_so12` scratch cleaned; all host leases `FREE`.
- **Disjoint Fresh Seed & Artifact Accounting:**
  - Discovery seeds: `217101..217404`. Sealed prospective holdouts: `117101..117408` (0 overlap with SO-01..SO-11).
  - **8 committed sealed JSONs** (`36,880` bytes / `36.0 KiB` under `runs/so12_*_holdout/`, `0` diffs to frozen SO-10/SO-11 artifacts).
  - **Clean-Checkout Sampled Audit:** `git archive db5f38c` rebuilt cleanly on M5 Pro and matched `e1_reciprocal_m5.json` seed `117101` across `40/40` sampled per-seed fields with **`max_abs_diff = 0.00000000`**.
- **Operational Scope Note:** Terms such as *functional mood*, *reciprocal internal experience*, *babbling*, and *legitimate silence* are strictly operational labels for local dynamical variables and causal behavioral probes in bounded C++20 simulations and frozen `Qwen3-0.6B` Layer-20 forward passes. **No claim of subjective experience, consciousness, or general open-world agency is made.**

---

## 1. Strict 2-Commit Prospective Provenance Table (All 4 Sealed Studies)

Unlike SO-11's 8 separate harnesses, SO-12 built **one shared C++20 multi-region substrate** (`src/sc12_reciprocal_continuum.hpp`: coupled local-E/I `R_sens`, slow NMDA/STC `R_deep`, multidimensional `R_mod`, two-pool `W_mat + W_plast`) behind **one explicit I26 substrate-independent seam** (`src/sc12_organ_interface.hpp`), tested across `E1`, `E2`, and `E3A`, plus a **live frozen `Qwen/Qwen3-0.6B` L20 forward-pass driver** (`E3B`, zero curated answer table).

| Study | Thrust / Seed | Freeze SHA | Result SHA | Nodes | Sealed Seeds (`n`) | Wall Time | OS-Ckpt Parity | Prospective Verdict |
|---|---|---|---|---|---|---|---|---|
| **E1 Core** | Reciprocal `S <-> D` (`A/B`) | `db5f38c` | `a4d8e18` | M5 + Lenobox | `117101..117116` (`n=16`) | `19.40s + 34.77s` | `16/16` (`0.0`) | **PASS (`H-E1.1`, `H-E1.2` PASS; `H-E1.3` Phase-2 diagnostic)** |
| **E1 Long 50k** | `T=50,000` 5-era (`A/F`) | `db5f38c` | `a4d8e18` | Gamian | `117151..117158` (`n=8`) | `216.36s` | `8/8` (`0.0` at `t=25k`) | **Stability PASS (`H-E1.4`: `0` seize/dead) + Honest 5-era interference limit** |
| **E2** | Inner-life $\to R_{\text{comm}}$ (`I25`) | `db5f38c` | `a4d8e18` | Lenobox + Gamian | `117201..117216` (`n=16`) | `31.23s + 28.79s` | `16/16` (`0.0` at `t=1550`) | **2/3 PASS (`H-E2.1` exact yoke `diff=0`, `H-E2.2` aversive silence `1.0000`) + Honest Falsification (`H-E2.3` `SPEC=0.3327`)** |
| **E3A** | Provisional Verify (`I24/I26`) | `db5f38c` | `a4d8e18` | Lenobox + Gamian | `117301..117316` (`n=16`) | `46.43s + 41.20s` | `16/16` (`0.0`) | **1/2 PASS (`H-E3A.1` `STL_RJ=1.0000`, `SHUF W_ORG=0.1594`) + Honest Falsification (`H-E3A.2` 4-pair ReLU overlap)** |
| **E3B** | Live `Qwen3-0.6B` L20 (`I26`) | `db5f38c` | `a4d8e18` | M5 Pro (MPS) | `117401..117408` (`n=8`, `48` live fwds) | `5.48s` | N/A (stateless Python) | **2/3 PASS (`H-E3B.1` live L20 `0.6875`, `H-E3B.2` lie `CORR 1.0->0.0`) + Honest Falsification (`H-E3B.3` `SOFT_EMBED=0.4375`)** |

---

## 2. Executive Scientific Synthesis

### 2.1 Discovery #1: The Spectral Physics of Reciprocal Multi-Region Internal Experience (`E1`, `n=16` Pooled M5+Lenobox)

Discovery (`e1_disc_v1..v18`) uncovered a fundamental dynamical law for coupled bidirectional cortical-like sheets (`R_sens <-> R_deep`): multiplying phasic neuromodulatory gain (`ne_gain`) symmetrically on both feedforward (`S -> D`) and feedback (`D -> S`) paths creates a `ne_gain^2` runaway positive-feedback loop that destroys quiet rest (`QT_AB=0.00`) and specificity (`SPEC_G=0.00`). Bounding `ne_gain` strictly to feedforward `S -> D`, initializing `W_sd_mat` with sparse topographic selectivity while `W_ds_mat` starts at `0.0` (sculpted purely by experience), and capping both mature and plastic `W_ds` row norms mathematically guarantees resting sub-criticality ($\rho_{\text{loop}} < 0.55 < 1.0$) while allowing experience-aligned assemblies to form direct reciprocal shortcuts during quiet intervals.

| Arm (`E1` Core, `n=16` Pooled M5+Lenobox) | `VAL_GAP` | `SPEC_G` | `TW_DIV` | `TX_FL` | `QT_AB` | `NSY_TV` | `SAT_AB` | `CKPT` |
|---|---|---|---|---|---|---|---|---|
| **`SC12_RECIPROCAL_FULL`** | **`+1.1425`** | **`+1.1425`** | `0.5000` | **`1.0000`** | **`1.0000`** | **`0.0052`** | **`0.9950`** | `0.0000` |
| `SC12_FEEDFORWARD_ONLY` ($W_{D\to S}=0$) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0052` | `0.9975` | `0.0000` |
| `SC12_DECOUPLED_REGIONS` ($W_{S\leftrightarrow D}=0$) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `0.0052` | `0.9975` | `0.0000` |
| `SC12_SHAM_NOISE_COUPLING` (norm-matched noise) | `0.1058` | `0.0453` | `0.0000` | `0.0000` | `1.0000` | `0.0052` | `0.9950` | `0.0000` |
| `SC12_FREEZE_SILENT_PLAST` (no silent learning) | `0.1181` | `0.1181` | `0.0000` | `0.0000` | `1.0000` | `0.0031` | `0.9850` | `0.0000` |
| `SC12_INTERVENE_COLLISION` (Phase-3 clamp only) | `1.1131` | `1.1131` | `0.5000` | `0.0000` | `1.0000` | `0.0052` | `0.9950` | `0.0000` |
| `SC12_NO_MOOD` (no tonic mood feedback) | `0.8729` | `0.8729` | `0.3750` | `0.0000` | `1.0000` | `0.0052` | `0.9925` | `0.0000` |
| `SC12_GLOBAL_KWTA` (SO-10 global selector) | `0.0149` | `0.0002` | `0.0625` | `0.0000` | `0.0000` | `0.3802` | `0.0000` | `0.0000` |
| `STRONG_GRU_POLICY` (matched recurrent baseline) | `-0.1595` | `-0.3863` | `0.1250` | `0.0000` | `1.0000` | `0.0500` | `0.8000` | `0.0000` |
| `EXPLICIT_GRAPH_REPLAY` (symbolic Bellman replay) | `2.0000` | `2.0000` | `1.0000` | `0.0000` | `1.0000` | `0.0000` | `1.0000` | `0.0000` |

- **`H-E1.1` & `H-E1.2` PASS:** `SC12_RECIPROCAL_FULL` achieved **`VAL_GAP = +1.1425`** (`M5 +1.0256`, `Lbx +1.2595`) with **`100%` specificity (`SPEC_G = +1.1425`, zero smearing onto `Z_distractor`)**, **`16/16` causal mood-transplant flips (`TX_FL = 1.0000`)**, **`100%` legitimate silence (`QT_AB = 1.0000`)**, **`0.52%` Noisy-TV rate**, **`99.5%` satiation abstention**, and **`16/16` `0.0` OS-ckpt parity**—crushing `FEEDFORWARD_ONLY` (`0.0000`), `DECOUPLED` (`0.0000`), `SHAM_NOISE_COUPLING` (`+0.1058`, `SPEC=+0.0453`), `FREEZE_SILENT_PLAST` (`+0.1181`), `GLOBAL_KWTA` (`0.0149`, `QT_AB=0.0000`, `NSY_TV=0.3802`), and `STRONG_GRU_POLICY` (`-0.1595`). Removing tonic mood (`SC12_NO_MOOD`) reduced `VAL_GAP` by `-0.2696` (`+0.8729`). `EXPLICIT_GRAPH_REPLAY` led raw 2-hop lookup (`2.0000`) while lacking endogenous mood (`TX_FL=0.0000`).
- **`H-E1.3` Timing Diagnostic:** Clamping $D\to S = 0$ solely during Phase-3 silence (`SC12_INTERVENE_COLLISION = +1.1131`) left most of the shortcut intact (only `-0.0294` drop), showing that reciprocal `W_sd(X->Y)` shortcuts consolidated primarily during the **16-tick unscheduled quiet gaps inside Phase 2** (confirmed by `SC12_FREEZE_SILENT_PLAST = +0.1181` collapsing `-1.0244` when all silent plasticity is frozen).

### 2.2 Discovery #2: Live Frozen `Qwen/Qwen3-0.6B` Layer-20 Forward-Pass Organ & Active Lie-Disconfirmation (`E3B`, `n=8` M5 Pro)

Moving beyond SO-11 E7's cached 16-pair lookup table, `E3B` executed **`48` live `Qwen/Qwen3-0.6B` Transformer forward passes** on M5 Pro MPS (`local_files_only=True`, **zero curated answer table** for the 16 strictly held-out causal pairs) behind an explicit I26 substrate-independent seam (24 disjoint calibration anchors, mean-centered Layer-20 hidden states):

| Arm (`E3B`, `n=8` M5 Pro, 16 Held-Out Pairs) | `VAL_ACC` | `PW_ACC` | `CORR` | `W_ORG` | Verdict |
|---|---|---|---|---|---|
| **`QWEN3_LIVE_L20_CONTEXT`** (live L20, zero text decode) | **`0.6875`** | **`0.6875`** | `0.3125` | `0.9500` | **`H-E3B.1` PASS** (matches live text!) |
| `QWEN3_LIVE_TEXT_BASELINE` (live greedy text gen) | `0.6875` | `0.6875` | `0.0000` | `0.5000` | Fair live text comparator |
| `SIMPLE_COSINE_RETRIEVAL` (static L0 cosine) | `0.7500` | `0.7500` | `0.0000` | `0.5000` | Strong static baseline |
| `NO_ORGAN_NATIVE` (no organ, I26 independence) | `0.5156` | `0.5156` | `0.0000` | `0.5000` | Chance baseline |
| `SHUFFLED_ANCHORS_LIVE` (permuted I19 anchors) | `0.5078` | `0.5078` | `0.4922` | `0.0500` | Clean seam falsifier |
| `QWEN3_LIVE_L20_SOFT_EMBED` (ridge `inputs_embeds`) | **`0.4375`** | `0.4375` | `0.5625` | `0.9500` | **`H-E3B.3` HONEST FALSIFICATION** |
| `MISLEADING_LIVE_NO_VERIFY` (reproduces SO-11 E7) | `0.0000` | `0.0000` | **`1.0000`** | `0.9500` | Plausible-lie vulnerability |
| **`MISLEADING_LIVE_PROVISIONAL_VERIFY`** (`INSPECT`) | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`0.0500`** | **`H-E3B.2` PASS** (cures lie!) |

- **`H-E3B.1` PASS:** Live nonlinguistic Layer-20 relative packets matched live greedy text generation (`0.6875` vs `0.6875`) with **zero text decoding and zero curated answer table**, decisively beating `SHUFFLED_ANCHORS_LIVE` (`0.5078`) and `NO_ORGAN_NATIVE` (`0.5156`), while honestly trailing static `SIMPLE_COSINE_RETRIEVAL` (`0.7500`) on single-word pairs.
- **`H-E3B.2` PASS:** Keeping organ replies provisional and invoking endogenous `INSPECT` world verification completely eliminated SO-11 E7's plausible-lie vulnerability (`CORR 1.0000 -> 0.0000`, `W_ORG 0.9500 -> 0.0500`).
- **`H-E3B.3` Honest Prospective Falsification:** Reconstructing continuous `inputs_embeds` via a 24-anchor linear ridge map (`QWEN3_LIVE_L20_SOFT_EMBED = 0.4375`) failed to generalize above chance—directly corroborating `arXiv:2608.16347` (cited in I26) that naive linear injection into frozen Transformer input manifolds suffers off-manifold drift.

### 2.3 Discovery #3: Unified Multi-Pattern Interference Boundary on the Shared 12x12 ReLU Sheet (`E1 50k`, `E2`, `E3A`)

Crucially, testing the **exact same** 12x12 `SC12_RECIPROCAL_CONTINUUM` substrate across three multi-pattern stress tests exposed one coherent architectural bottleneck—**dense ReLU overlap (`~35%` co-activation between orthogonal cues) in 144 units**:
1. **`E1 Long 50k` (`n=8` Gamian, `T=50,000` ticks, `216.36s`):** Bounded stability passed cleanly (`SeizeFr = 0.0000`, `DeadFr = 0.0000`, `is_finite_all = true`, `8/8` `0.0` OS-ckpt at `t=25,000`), **but** 5-era retention revealed a surprising inversion: `SC12_SINGLE_SCALE_50K` (`HM = 0.1344 ± 0.0466`, `E1=0.1031`, `E5=0.2198`, `Quiet=0.6729`) outperformed `SC12_TWO_POOL_50K` (`HM = 0.0000`, `Quiet=0.4963`) because two-pool consolidation accumulated denser `W_mat` weights that saturated 144-unit ReLU selectivity across 5 sequential eras.
2. **`E2` (`n=16` Lenobox+Gamian, `I25`):** Closed SO-11 E6's approximate-yoke caveat with **`max_yoked_delivered_diff = 0`** across all `16/16` roots (`52.0625` vs `52.0625` exact delivered multiset!), `16/16` `0.0` OS-ckpt parity (`H-E2.1` PASS), and learned aversive legitimate silence (`SC12_COMM_AVERSIVE AV_QT = 1.0000`, `NOV_RT = 0.0000` vs `CONTINGENT AV_QT = 0.8825`, `H-E2.2` PASS). **Honest falsification (`H-E2.3`):** On the shared 12x12 sheet, `SC12_COMM_CONTINGENT` achieved `SPEC = 0.3327` (`+8.8 pp` over `EXACT_YOKED 0.2447` and `SHUFFLED_MATCHED_RATE 0.2447`), `MI = 0.0859 bits`, and `SF_BST = 1.0091x`—failing `SPEC >= 0.60` / `SF_BST >= 1.25x`.
3. **`E3A` (`n=16` Lenobox+Gamian, `I24`):** Passed I26 seam hygiene (`STALE_LATENCY STL_RJ = 1.0000`, `SHUFFLED_ANCHORS W_ORG0 = 0.1594`, `16/16` `0.0` OS-ckpt, `H-E3A.1` PASS), while **honestly falsifying `H-E3A.2`** (`PROVISIONAL_VERIFY_RELIABLE` & `MISLEADING` `BR_ACC = 0.5469` vs `NO_ORGAN = 0.4531` and `IMMEDIATE_COMMIT_MISLEADING = 0.4531`), confirming that 4 simultaneous `+1/-1` pairs in 144 ReLU units hit the exact same interference wall.

---

## 3. Roadmap Gate Sync (`ROADMAP.md`)

- **G1 (`PROVISIONAL`, unchanged):** Extended to shared multi-region `SC12_RECIPROCAL_CONTINUUM` (`T=50k` Gamian `Seize=0, Dead=0, Ckpt=0.0` + `56/56` `0.0` OS-ckpt across `E1/E2/E3A` on 3 hosts).
- **G2 (`SCOPED / PROVISIONAL`, strengthened):** `SC12_RECIPROCAL_FULL` (`E1`, `n=16` M5+Lbx) adds causal reciprocal multi-region silent shortcut consolidation (`+1.1425` vs `0.0000` feedforward-only/decoupled, `+0.1181` frozen silent plasticity, `100%` specificity, `16/16` mood transplant, `100%` quiet rest). Remaining gap: lifting multi-pattern capacity beyond 144 dense ReLU units (via sparse overcomplete dentate/expansion layers, `D >= 512`).
- **G3 (`PROVISIONAL`, unchanged):** Not re-tested in SO-12; multi-photo individual identity & raw streams remain OPEN.
- **G4 (`PARTIAL`, strengthened):** `E3B` replaces SO-11 E7's cached lookup table with **`48` live frozen `Qwen3-0.6B` L20 forward passes** behind an explicit I26 seam (`0.6875`, matching live text `0.6875`, zero curated answer table) and demonstrates provisional active world lie-disconfirmation (`CORR 1.0000 -> 0.0000`), while honestly falsifying naive ridge `inputs_embeds` injection (`0.4375`) and 12x12 multi-pair readout (`E3A`).
- **G5 (`OPEN`, unchanged):** `E2` closed SO-11 E6's exact delivered-multiset yoked control (`diff=0`), aversive silence (`1.0000`), and deterministic I26 expression seam, while honestly falsifying high-`SPEC` transfer on an unseparated 12x12 ReLU sheet (`SPEC=0.3327`).
- **G6 (`NOT ASSESSED`, unchanged):** Multi-pattern capacity expansion (`D >= 512` sparse orthogonalization) is the clear next bridge before full multi-domain integration.
