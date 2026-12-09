# EXP-0012 SO-12 — Scientific Agenda & Decision DAG: Reciprocal Internal Life

- **Charter:** [Issue #71](https://github.com/olostan/SynapticContinuum/issues/71)
- **Base `main` SHA:** `1ab5bdfaefab26d29902447663fff05f18dbd826` (merged SO-11 PR #69)
- **Feature Branch:** `experiment/exp-0012-so12-reciprocal-life` (single PR; never self-merged)
- **Global Clock (Fixed at Launch, Never Reset):**
  - `T0`: `2026-12-08T21:14:02-08:00` (`2026-12-09T05:14:02Z`)
  - **Heavy-Work Stop Cutoff (`T0 + 8h30m`):** `2026-12-09T05:44:02-08:00` (`2026-12-09T13:44:02Z`) — or earlier if scientifically complete or quota reserve reached
  - **Hard Cutoff (`T0 + 10h00m`):** `2026-12-09T07:14:02-08:00` (`2026-12-09T15:14:02Z`)
- **Quota & Fleet Envelope (`$0.00` Cloud Spend):**
  - **Coordinator Quota:** ~7% Gemini quota remaining at launch (owner report; exact live telemetry unobservable). Target: spend <=4–5 percentage points, preserve ~2 points for audit/synthesis/closeout. Zero unnecessary subagents; maximize autonomous local C++20 / Python compute across the 3-node fleet with sparse scientific decision checkpoints.
  - **Private 3-Node Fleet (verified at `T0`):**
    - **M5 Pro** (local ARM64 macOS, `Apple clang 21.0.0`, 18 cores, 64GB RAM [cap 40GiB], `torch 2.11.0`, cached `Qwen/Qwen3-0.6B`)
    - **Lenobox** (x86_64 Linux, `g++ 15.2.0`, 12 threads, 28GiB available RAM)
    - **Gamian** (x86_64 WSL2 Linux, `g++ 15.2.0`, 12 threads, 5.1GiB available RAM, RTX 4050 6GB VRAM [reserve >=1GiB])
- **Disjoint Fresh Seed Allocation (0 overlap with SO-01..SO-11):**
  - **Discovery / Exploratory:** `217001..217999`
  - **Sealed Prospective Holdouts:** `117001..117999` (strictly AFTER a separate prospective freeze commit).

---

## 1. Central Scientific Question

> **Can one continuing adaptive medium (`SC12_RECIPROCAL_CONTINUUM`) develop several concurrent, interacting internal processes across coupled regions, such that their reciprocal interactions become new internal experiences, reshape the medium's own weights and functional mood during unscheduled silence, and sometimes drive self-initiated exploration, active world verification, epistemic consultation, or prelinguistic communication — while remaining legitimately quiet when nothing warrants action?**

---

## 2. Shared Substrate & Decision DAG (3 Connected Lines)

All 3 lines share **one named C++20 multi-region substrate** (`src/sc12_reciprocal_continuum.hpp`: coupled local-E/I `R_sens`, slow NMDA/STC `R_deep`, multidimensional `R_mod`, two-pool protected plasticity `W_mat + W_plast`, optional localized plastic `R_comm`, provisional dendritic buffer `z_prov`) + **one explicit I26 substrate-independent seam** (`src/sc12_organ_interface.hpp`).

| Line | Backreference to Prior Failures/Gaps | Discriminator & Controls | Fleet Allocation | Success / Falsifier | Next Decision |
|---|---|---|---|---|---|
| **L1 (`E1`): Reciprocal Multi-Region Continuum & Longitudinal Stability** | SO-11 `E1/E5/E2` were single-sheet isolated harnesses; never tested whether two *concurrent* internal processes in coupled regions become new experiences for each other. | **Causal:** `RECIPROCAL_FULL` vs `FEEDFORWARD_ONLY` ($W_{D\to S}=0$), `DECOUPLED` ($W_{S\leftrightarrow D}=0$), `SHAM_NOISE_COUPLING`, `INTERVENE_COLLISION_WINDOW`, `FREEZE_SILENT_PLAST`, `GLOBAL_KWTA`, `STRONG_GRU_POLICY`, `EXPLICIT_GRAPH_REPLAY`. **Plus** `T=50k` 5-era stability & OS-ckpt `0.0`. | M5 (`117101..117108`), Lenobox (`117109..117116`), Gamian (`T=50k` `117151..117158`) | Reciprocal convergence beats `FEEDFORWARD_ONLY`, `DECOUPLED`, `SHAM_NOISE`, `INTERVENE_COLLISION` by `>= +0.30` with `QT_AB >= 0.70`, `NSY_TV <= 0.10`, `0.0` OS-ckpt. *Falsifier:* `FEEDFORWARD_ONLY` or `SHAM_NOISE` matches `RECIPROCAL_FULL`, or `T=50k` seizes/dies. | If L1 passes -> proceed to L2 & L3 on same substrate. If L1 fails -> diagnose reciprocal coupling law before proceeding. |
| **L2 (`E2`): Inner-Life $\to$ Native $R_{\text{comm}}$ + Exact Yoked & Bounded Expression Seam (`I25`)** | SO-11 `E6` used single static `S_ctx`, *approximate* yoked control (`tr_n=0` in Phase 3), and no bounded external expression adapter. | Same `SC12_RECIPROCAL_CONTINUUM` + localized plastic `R_comm` (`RF_FAN_IN=32` from `R_sens`/`R_deep`, zero whole-mind readout, zero fixed speaking reward). **Fixes:** (1) silent cross-region convergence initiates unprompted emission; (2) **exact delivered-multiset** `EXACT_YOKED` verified in JSON (`delivered_cnt_diff=0`); (3) rate-matched `SHUFFLED_PACKET_MATCHED_RATE`; (4) bounded deterministic I26 expression adapter (`0%` degradation with non-$R_{\text{comm}}$ zeroed; causal drop under `ABLATE_RCOMM_INPUT`). | Lenobox (`117201..117208`), Gamian (`117209..117216`) | Contingent `SPEC >= 0.70`, `MI >= 0.80` bits beating `EXACT_YOKED`, `SHUFFLED_MATCHED_RATE`, `WHOLE_MIND_DECODER`; Still-Face burst `>= 1.25x` with post-burst decline; `AVERSIVE` `QT >= 0.90`; silent-convergence unprompted emit beats `DECOUPLED`/`NO_SILENT_PLAST`. | If L2 passes -> advances `I25` toward Stage-B bounded expression (keeping `G5` honestly scoped). |
| **L3 (`E3A`/`E3B`): Active World Lie-Disconfirmation & Live Frozen `Qwen3-0.6B` Organ (`I24`/`I26`)** | SO-11 `E7` used a cached 16-pair lookup table (no live forward pass) and suffered **`MISLEADING_QWEN CORR=0.8125`** (13/16 roots corrupted). | **`E3A` (C++20, $n=16$):** Provisional organ buffer `z_prov` + endogenous `INSPECT` world-verification vs `IMMEDIATE_COMMIT_NO_VERIFY`, `MISLEADING_ORGAN`, `CONFLICTING_DUAL_ORGANS`, `NO_ORGAN`, `PASSIVE_RANDOM`, `SHUFFLED`, `STALE`. **`E3B` (M5 Pro live `Qwen3-0.6B` L14 forward pass via I26 IPC driver, NO curated answer table for held-out concepts):** Compare live L14 nonlinguistic organ vs `TEXT_PROMPT_BASELINE`, `SIMPLE_COSINE_RETRIEVAL`, `NO_ORGAN`, `SHUFFLED`, `MISLEADING`. | `E3A`: Lenobox (`117301..117308`) + Gamian (`117309..117316`). `E3B`: M5 Pro (`117401..117408`) | `E3A`: `MISLEADING` corruption drops from `>= 0.65` (`IMMEDIATE_COMMIT`) to `<= 0.20` (`PROVISIONAL_VERIFY`) while preserving `RELIABLE` `BR_ACC >= 0.75` & `PW_ACC >= 0.70`. `E3B`: Honest quantitative comparison of live `Qwen3-0.6B` L14 forward pass vs text & retrieval (positive OR honest negative!). | Synthesize all 3 lines, run clean-checkout audit, closeout PR. |

---

## 3. Living Idea Commons Accounting (`ideas/README.md`)

- **Selected for active SO-12 investigation:** `I22` (local E/I itinerancy, mood, LC-NE, efference habituation), `I23` (protected two-pool `W_mat + W_plast` + STC — without mandatory neurogenesis given SO-11 `H-E2.2` falsification), `I24`/`I18`/`I19` (epistemic consultation + provisional lie disconfirmation + live frozen-model probe), `I25` (native $R_{\text{comm}}$ coupled to reciprocal multi-region inner life + exact yoke + bounded expression seam), and **`I26`** (newly captured in `ideas/substrate-independent-organ-interface.md` as binding invariant + deferred automatic-calibration seed).
- **Deferred (preserved intact):** Automatic active calibration / multi-model swap (`I26` deferred per owner pragmatic refinement), multi-photo individual identity & raw audio/video (`I08`/`G3` — deferred to preserve depth on reciprocal multi-region life), adult neurogenesis (`I23` — deferred after `H-E2.2` showed two-pool protection carried the gain).
- **Roadmap Gate Alignment (`ROADMAP.md`):** Primarily advances **G1/G2** (one shared persistent multi-region substrate with causal reciprocal dynamics and `T=50k` stability), **G4** (provisional belief + active lie disconfirmation + live frozen-model probe), and **G5** (prelinguistic $R_{\text{comm}}$ driven by silent multi-region convergence + exact yoked control + bounded deterministic expression seam; `G5` remains honestly `OPEN` unless real-domain interaction criteria are met; `G6` remains `NOT ASSESSED` until genuine multi-domain integration).
