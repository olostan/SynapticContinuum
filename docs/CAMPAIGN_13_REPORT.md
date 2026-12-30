# SynapticContinuum — Campaign 13 Report
## *The Continuity of Understanding: Discovering, Auditing, and Hardening `Continuum-F` (A Fibered Epistemic-Dynamical Medium)*

**Branch:** `feat/c13-continuity-of-understanding` (branched from verified `main` commit `1784285887d623757abbdfdcc93055c5b6b5ba0b`)  
**Archival Anchor of Initial Research Prototype:** `archive/c13-initial-research-04b1a2f` (`04b1a2f`, preserving original `0f47ff4` / `04b1a2f` history and all legacy JSON evidence unmodified)  
**Campaign Start:** `2026-12-30T04:41:36-08:00`  
**Investigators & Provenance:** Valentyn (Project Owner & Research Collaborator), ChatGPT (Principal Research Investigator), Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Hardware Fleet Used:** `x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB `sm_120`, 32 MiB L2), `x299` `gpu0` (NVIDIA RTX 3080 Ti 12 GiB `sm_86`), `x299` CPU (Phase 1 multi-substrate head-to-head).  
**Governance & Epistemic Calibration:** `v4/` and all historical Campaign 01–12 artifacts remain **100% untouched** (`git diff main -- v4/` empty). **No self-merge to `main` and no promotion of `Continuum-F` to accepted V5.**

> [!IMPORTANT]
> **Historical Prototype Evidence vs. Post-Review Hardened Runtime (v2):**
> All quantitative benchmark JSONs in [`docs/campaign13_evidence/`](campaign13_evidence/) were produced by the **initial experimental prototype (`archive/c13-initial-research-04b1a2f`)** and are preserved unmodified as historical evidence. Following independent PI source-code review of `04b1a2f`, the `c13/` runtime was hardened to **v2** (strict 2-phase barrier-separated staging for all cross-unit-visible fields, lossless deduplicated union event queue, fail-closed slot capacity, config-verified `"CF01" v2` checkpointing, full 27-buffer byte-exact `memcmp` diff, and full-buffer `all_finite` checks), verified by [`cf_test_integrity`](../c13/runtime/cf_test_integrity.cpp) (`13/13 PASS`, including separate-OS-process mid-queue cold-restart). Legacy JSON numbers are **not** claimed to have been re-executed on the hardened v2 runtime; targeted re-benchmarking requires separate owner authorization.

---

## 1. Executive Summary & Architectural Discovery

Campaign 13 challenged both V4's accumulating subsystem complexity and the prior Candidate V5 algebraic-relational proposal (Waves A–I), asking whether a **small, coherent collection of generative mathematical principles** can support holding grounded contradictions (rather than averaging them away), endogenous cross-experience bridging, path-composition discrepancy handling, and self-modifying significance metrics — without V4's subsystem sprawl or artificial clocks.

Rather than porting V4 or mechanically assembling Waves A–I, we compared four substrates in Phase 1 (`MoRNN` comparator, `V5_ALG` forcing $E \to 0$, `P_DYN` raw-surprise splitting, and **`Continuum-F`: Fibered Epistemic-Dynamical Medium**) and built a modular GPU-native experimental medium under [`c13/`](../c13/) (`core/`, `worlds/`, `observatory/`, `runtime/`, `Makefile`).

### The Four Principles of `Continuum-F` (Calibrated Formulation)
1. **Local Affine-SLR Charts with Norm-Bounded Temporal State:** Each unit $k \in \{1,\dots,K\}$ holds a factored Scalar-plus-Low-Rank operator $U_k = s_k I_D + L_k R_k^\top$ (`D=64, R=8`, 4-iteration approximate spectral cap heuristic), affine offset $b_k$, manifold center $c_k$, saturating temporal state $h_k(t+1) = \phi(U_k h_k(t) + \Delta x_t)$ (bounding $\|h_k\| < R_{\max} = 4.0$ under finite arithmetic; not a full ISS stability proof), continuous non-frozen stiffness $\kappa_k \in [0, 0.92]$, and immutable provenance (`grounded ∈ {0, 1}`, never flipped in silence).
2. **Dual-Response Obstruction Law (Reconcile vs. Hold Contradiction):** Discrepancies are not blindly forced to zero:
   - *Soft / underdetermined bridges* ($\kappa < 0.70$) relax along path-composition residuals.
   - *Grounded, directionally coherent contradictions* — distinguished from isotropic white noise and rank-$R$ learning transients via a **sign-aligned residual coherence heuristic** $C_k = \|\omega_k\| / \text{rms}_e$ (not a formal Oja PCA theorem) — **bifurcate into competing twin fibers** without overwriting either grounded chart, raising local **epistemic doubt** $d_k$, exposing an offline-extractable distinguishing direction ($\Delta_{\text{info}} = \text{unit}(y_{\text{twin1}} - y_{\text{twin2}})$), and training a shared-state logistic temporal context gate $g(h_t) = \tanh(\langle w_{\text{gate}}, h_t \rangle)$.
   - *Hard incompatible bridge triangles* (stiff bridges $\kappa \ge 0.70$ with persistent path-composition residual $\Omega = C_{23} C_{12} - C_{13} \neq 0$) raise explicit local **epistemic doubt** rather than corrupting stiff bridges.
3. **Self-Modifying Developmental Geometry (Acquired-Lens Metric & Parallel Transport):**
   - Contradiction axes warp the local relevance metric $M_k = (1 - 0.65 w) I + 4.5 w \, q q^\top$. New regions inherit the global strongest active lens at birth (`0.45×`, global birth inheritance), while local 2-hop endogenous transport along resolved bridges applies geometric transport (`0.92×`, $q_{\text{dst}} = \text{unit}(C q_{\text{src}})$).
   - Basis-invariant spectral-dynamical signatures (`sig[8]`) drive 2-hop spectral-resonance rewiring, spawning **orthonormalized partial-isometry bridges** ($C = L R^\top$; `orthonormalize_cols` yields unit singular values on full-rank columns up to numerical tolerance, zeroing rank-deficient columns) during closed silence.
4. **Two-Phase Barrier-Separated Event-Driven GPU Physics & Passive Physical Time (Hardened v2):**
   - Phase 1 (`k_endo_event_step`) reads only committed buffers and stages all cross-unit-visible writes (`s, L, R_mat, lens_q, lens_w, kappa, doubt, tension, nbr4, nbr9`, and new bridge spawns via decoupled `spawn_claimed` CAS) into `*_next` / `spawn_*` buffers; Phase 2 (`k_commit_active_only` + `k_commit_spawns`) publishes them strictly after the Phase-1 kernel barrier.
   - `observe()` appends directly into `q_curr` via `in_curr_q` CAS (lossless deduplicated union across consecutive observations), and `step_endogenous()` swaps `(q_curr ↔ q_next, in_curr_q ↔ in_next_q)` in $O(1)$ with `q_next_len = 0` invariant at every boundary.
   - Slot allocation is **fail-closed slot allocation** when no `ROLE_FREE` slot exists (incrementing `capacity_exhausted_events`, preventing silent aliasing; on new-region arrival at full capacity, the sensory path falls back to updating the nearest existing chart rather than rejecting new experiences). Passive physical time (`<= 1 Hz`) relaxes `trace_err` only and never modifies event queues.

---

## 2. Historical Initial-Prototype Evidence (`archive/c13-initial-research-04b1a2f`)

> [!NOTE]
> All numbers in §2.1–§2.4 are preserved verbatim from the initial prototype (`04b1a2f`, prior to v2 hardening). Metrics labeled **oracle branch-coverage MSE** select the closest fiber/expert using target $y$ (measuring multi-hypothesis representation coverage, not single-point prospective prediction; necessary on un-cued bimodal contradictions to separate holding both branches from destructive averaging). `MoRNN64` is a **same-slot-count affine SLR mixture comparator** (unused `h`, no recurrence, `new_region_dist2 = 10` vs. `22`, distinct learning rule) — not a matched-capacity recurrent/SSM baseline.

### 2.1 Phase 1 — Four-Substrate Comparison (`D=16, K=32, n=16` seeds, `04b1a2f`)
Evidence: [`phase1_substrate_comparison.json`](campaign13_evidence/phase1_substrate_comparison.json)

| Substrate | `E1_Ret` (cov.) | `ContraBoth` (cov.) | `DoubtΔ` | `InfoAln` | `Retro (B→A)` | `E4_Meta` (cov.) | `FlatFP` | `TV_FP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MoRNN_BASELINE` (affine mix) | `0.05571` | `0.05617` | `+0.0000` | `0.0000` | `0.081 → 0.081` | `0.02743` | `0.000` | `0.000` |
| `V5_ALG_RECONCILE` | `0.05075` | `0.05306` | `+0.0000` | `0.0000` | `0.081 → 0.000` | `0.03027` | `0.000` | `0.000` |
| `P_DYN_PREDICTIVE` | `0.07519` | `0.01502` | `+0.0000` | `0.9422` | `0.081 → 0.081` | `0.02386` | **`1.000`** | **`1.000`** |
| **`CONTINUUM_F_FIBERED`** | **`0.05064`** | **`0.01609`** | **`+0.5844`** | **`0.6854`** | **`0.081 → 0.000`** | **`0.01608`** | **`0.000`** | **`0.000`** |

### 2.2 Suite A — 5-Phenomenon Living Benchmark (`gpu1` RTX 5060 Ti, `K=1,024, D=64, R=8, n=8` seeds, `04b1a2f`)
Evidence: [`c13_suite_a_final_gpu1.json`](campaign13_evidence/c13_suite_a_final_gpu1.json)

| Phenomenon (Scoped Description) | Metric | `Continuum-F` (`n=8`) | Comparator / Null | Status |
|---|---|---:|---:|---|
| **1. Cross-Experience Bridge (Closed Silence)** | Best qualifying bridge `BrErr` vs `C=I` (pre-sil `1.0` = no bridge) | **`1.0000 → 0.1447`** *(reported stdout range `0.090–0.190`)* | `IncompatNull` bridges = `0` (`0/8`) | `reproduced` (prototype) |
| **2. Contradiction Preservation & Doubt** | Oracle branch-cov `ContraBoth` / `Doubt` / `InfoAln` | **`0.00270`** / **`0.712 vs 0.000`** / **`0.9994`** | Affine-mix comparator: `0.01537` (`5.68×`) | `reproduced` (prototype) |
| **3. First-Step Conditional Prequential Gate** | Post-split 1st-step gate `Acc` / `Doubt` (alternating cue) | **`0.906 → 0.992`** / **`0.654 → 0.510`** | Zero spatial margin in `x_t` (not variable-delay C12 replication) | `partial` (scoped) |
| **4. Offline Discriminative-Projection Probe** | 1D noisy-sensor disambig `Err` / `Align` (harness at `c3`) | **`0.0000`** / **`0.9994`** | Random dir: `0.2949` / `0.1492` | `reproduced` (offline) |
| **5. Injected-Triangle Path-Composition Repair** | Synthetic soft bridge `C12` MSE (injected ckpt, 0 input) | **`0.0312 → 0.0002`** (`156×`) | Track-A kernel check (not organic autobiographical episode) | `reproduced` (Track-A) |
| **6. Injected-Triangle Hard Path Residual** | Stiff incompatible triangle `Doubt` (0 input) | **`0.000 → 0.950`** | Path-composition residual (not demonstrated $H^1$ cohomology) | `reproduced` (Track-A) |
| **7. Era-4 Acquired-Lens Oracle Coverage** | Nuisance-masked `E4` oracle branch-cov MSE | **`0.00138`** (`NO_SIL = 0.00132`) | Affine-mix comparator: `0.00762` (`5.52×`) | `reproduced` (lens metric) |
| **8. Prototype Nulls & Settled Ckpt (14-buf)** | `ckpt_mm` / `+1h` adv-time wake / Null FP | **`0`** / **`0`** / **`0/8` `FLAT`, `0/8` `NOISY_TV`** | Settled-state 14-float check (superseded by v2 §2.5) | `reproduced` (prototype) |

### 2.3 Combined Silence-Treatment Lens Transport & 16-Era `K=4,096` Trajectory (`gpu1`, `04b1a2f`)
Evidence: [`c13_long_life_v3_k4096_gpu1.json`](campaign13_evidence/c13_long_life_v3_k4096_gpu1.json)
- **Combined Silence+Passive-Time Treatment Contrast (`Q1 ⊥ Q2`, `n=4` seeds):** The `WITH_SILENCE` arm ran both endogenous rounds and passive trace-time advancement while `NO_SILENCE` ran neither. Combined treatment produced **`17.3×` higher `Q2-LensAlign`** (`0.708` vs `0.041`) and a **modest `-6.3%` Era-C oracle branch-coverage MSE difference** (`0.00932` vs `0.00995`). Isolating the lens-specific causal mechanism and exact axis transfer remains future work.
- **16-Era Trajectory (`K=4,096`, `19.5 s` wall):** `emp = 16`, `twin = 4` (on the 4 contradictory eras, `0` false splits), `inter = 28`, Era-0 oracle branch-coverage `0.00600 → 0.00600`, all-16-era mean `0.00300` vs affine-mix comparator `0.00611` (`2.04×`), distant Era-2 contradiction coverage `0.00219` vs `0.01446` (`6.61×`), settled Era 7→15 14-float diff `0`, and `0` wakeups across synthetic `+24h` passive-time advancement.

### 2.4 Suite B — Historical Adversarial Stress, `20×` Cadence & `K=16,384` Scale (`gpu0`, `04b1a2f`)
Evidence: [`c13_suite_b_v3_adversarial_gpu0.json`](campaign13_evidence/c13_suite_b_v3_adversarial_gpu0.json)
- **Strongly Nonlinear Coupled Manifold (`1.2 tanh(A dx) + 0.35 dx_0 dx_1 v_nl`):** `CF_MSE = 0.00953` vs affine-mix comparator `0.02732` (`2.87×`), `spurious_twins = 0`.
- **Historical Capacity Overflow (`24` eras into `K=16`, pre-hardening eviction):** `E1` degraded `0.00267 → 0.03168` (archived as historical run; v2 now fails closed on capacity exhaustion without aliasing).
- **`20×` Passive Cadence (`1 Hz` vs `0.05 Hz`):** `max_diff = 1.937e-07`, `wakeups = (0, 0)`.
- **`K=16,384` Scale (`gpu0`):** `784.7 ms` total wall time (400 global-scan observations + 300 endogenous rounds), **`99.99%` of candidate endogenous unit dispatches not visited** (not total FLOPs, since sensory scan is global); prototype check verified `s` and `L[0]` on finally-`ROLE_FREE` slots (`0` corrupted).

### 2.5 Hardened v2 Correctness & Integrity Regression Verification (`cf_test_integrity`, `gpu1`)
Executed after implementing all PI correctness fixes (zero legacy JSONs modified):
- **`20 PASS, 0 FAIL`** ([`c13/runtime/cf_test_integrity.cpp`](../c13/runtime/cf_test_integrity.cpp)):
  - `T1a–T1c`: Lossless deduplicated union queue across batched `observe()` calls and interleaved `step_endogenous()` + `observe()` (zero lost events, zero duplicates, exact `in_curr_q` bitmap).
  - `T2a–T2b`: Fail-closed slot allocation (`K = 4`, 8 distinct regions → `capacity_exhausted_events > 0`, zero self-aliasing, valid `twin_idx`/`rel_src`/`rel_dst`, all 18 float buffers finite).
  - `T3a–T3e`: **Separate-OS-process mid-queue (`q_curr_len > 0`) cold-restart continuation** (`child_resume` loaded `"CF01" v2` checkpoint with live pending work, ran identical interleaved observations + endogenous rounds + passive time) → **`0` byte mismatches (`memcmp`) across ALL 27 consequential device buffers + `MediumConfig` + exact `q_curr_prefix` + host counters.**
  - `T4a–T4c`: Fail-closed `"CF01" v2` rejection on tested structural/config checks (mismatched `MediumConfig`, truncated checkpoint, trailing bytes).
  - `T5a–T5g`: **Deterministic overlapping-queue staged-spawn publication** (two mature compatible empirical charts with a `ROLE_FREE` neighbor already present in `q_curr` during the spawn round) → verifies `ROLE_INTERTWINER` publication with exact endpoints & source `nbr9`, pending next event in `q_curr`, clean `spawn_claimed == 0` / `dirty == DIRTY_NONE` / `q_next_len == 0`, and `0` byte mismatches across post-spawn checkpoint continuation.

---

## 3. Honest Limitations, Open Frontier & Scientific Recommendation

1. **Modest Functional Lens-Transport Gain (`-6.3%`):** Closed silence + passive time produced a `17.3×` subspace alignment jump (`Q2-LensAlign: 0.708 vs 0.041`), but exact axis transfer remains limited by centralizer ambiguity (`BrTens = 0.309`).
2. **Capacity Exhaustion (Fail-Closed in v2):** Full structural slot recycling / local redundancy-weighted compression when `N_eras > K` remains an open Campaign 14 task.
3. **Global Sensory Scan & Real-World Organ Streams:** `k_sensory_step` currently scans active charts globally (limiting `K = 10^5+` scaling), and all Campaign 13 worlds were synthetic 16D/64D continuous manifolds rather than real vision/language organ streams (`D=256+`).
4. **Recommendation:** **Continue developing hardened `Continuum-F` (v2) as an experimental next-generation candidate alongside V4 (not accepted V5).** Next steps (subject to owner authorization): targeted regression on hardened v2, real-world organ grounding (`D=64/256`), true matched recurrent/SSM baselines, warp-parallel local sensory routing, and redundancy-preserving compression.

---

## 4. Reproducibility Manifest

- **Branch:** `feat/c13-continuity-of-understanding` from `main` (`1784285887d623757abbdfdcc93055c5b6b5ba0b`)
- **Archival Prototype Tag:** `archive/c13-initial-research-04b1a2f`
- **Modular Source (`c13/`, zero edits to `v4/`):**
  - Core: [`c13/core/cf_types.hpp`](../c13/core/cf_types.hpp), [`c13/core/cf_math.cuh`](../c13/core/cf_math.cuh), [`c13/core/cf_kernels.cu`](../c13/core/cf_kernels.cu), [`c13/core/cf_medium.hpp`](../c13/core/cf_medium.hpp)
  - Worlds & Observatory: [`c13/worlds/cf_world_gen.hpp`](../c13/worlds/cf_world_gen.hpp), [`c13/observatory/cf_observatory.hpp`](../c13/observatory/cf_observatory.hpp)
  - Integrity & Runners: [`c13/runtime/cf_test_integrity.cpp`](../c13/runtime/cf_test_integrity.cpp), [`c13/runtime/cf_live_run.cpp`](../c13/runtime/cf_live_run.cpp), [`c13/runtime/cf_causal_suite.cpp`](../c13/runtime/cf_causal_suite.cpp), [`c13/runtime/cf_adversarial_scale.cpp`](../c13/runtime/cf_adversarial_scale.cpp), [`c13/runtime/cf_long_life.cpp`](../c13/runtime/cf_long_life.cpp), [`c13/labs/phase1_substrate_comparison.cpp`](../c13/labs/phase1_substrate_comparison.cpp)
- **Build & Integrity Verification Commands:**
  - `export PATH="/usr/local/cuda/bin:$PATH" && make -f c13/Makefile -j4`
  - `/tmp/c13_build/cf_test_integrity --gpu 1`

---

## 5. Critical Scientific Audit (PI Closeout Review Calibration)

1. **Bounded episodes vs. sustained independent development:** All GPU runs were short wall-clock executions (`0.9 s` – `19.5 s`); `+1h` / `+24h` quiet tests advanced `observe_physical_time()` synthetically in tight loops and verify non-triggering (`wakeups = 0`), not multi-day real-time development. Reaching `q_curr_len == 0` reflects scheduler settlement under current local rules, not proof that all local mathematical defects are exhausted.
2. **Constructed local laws vs. emergent interactions:** `cf_kernels.cu` explicitly defines 4 unit roles, sign-aligned coherence bifurcation, logistic `gate_w · h` gating, `sig_dist2 < 0.08` bridge spawning, `kappa < 0.70` vs `>= 0.70` path-composition branching, and `0.92×` vs `0.45×` lens transport priorities. Unlabeled domain separation, 64D distinguishing-axis recovery, Stiefel bridge convergence, and subspace lens transport arise from their interaction.
3. **World & harness assumptions:** `observe(x, y)` receives raw 64D vectors only, but worlds use well-separated era centers (`new_region_dist2 = 22.0`), exact shared low-rank rotational spectra, and clean rank-1 bimodal contradictions. `test_holonomy_silence()` injects 3 charts + 3 bridges via synthetic checkpoint (Track-A kernel check); `test_emergent_inquiry()` is an offline harness probe at `c3` (now fail-closed on absent pair); `test_hidden_context_gate()` scores first post-cue step after split with alternating cues.
4. **Lens-transport causality:** Suite A Era 4 reflects the acquired-lens metric (with global birth inheritance in `NO_SIL`), not a silence effect. `run_parallel_transport_causal()` contrasts combined endogenous rounds + passive trace time against neither (`17.3×` subspace alignment, `-6.3%` oracle branch-coverage MSE).
5. **Formal vs. empirical vs. open guarantees (Hardened v2):**
   - *By construction (v2):* Phase-1 read / Phase-2 commit separation (zero cross-unit read-write races; CAS tie-break on contending `spawn_claimed` documented), lossless deduplicated `q_curr`/`in_curr_q` union queue, fail-closed slot capacity, saturating state norm bound (`||h|| < R_max`), passive-time non-triggering, and `grounded` provenance hygiene.
   - *Empirically supported (prototype `04b1a2f` in synthetic 16D/64D worlds):* sign-aligned coherence separation, bridge convergence, 1st-step hidden-context gating, `20×` cadence invariance, and sparse endogenous dispatch; `orthonormalize_cols` yields unit singular values on full-rank columns up to numerical tolerance, and `slr_spectral_cap` is a 4-iteration heuristic.
   - *Open hypotheses:* Real-world `D=256+` organ streams, matched recurrent/SSM baselines, organic 3-bridge holonomy, multi-branch contradictions, structural slot recycling, and multi-day open-ended viability.
6. **Checkpoint continuity (Hardened v2):** `"CF01" v2` persists and verifies `MediumConfig`, all 27 device buffers, exact `q_curr_prefix`, `capacity_exhausted_events`, and all 4 host counters, checking flush/close/rename and failing closed on tested structural/config checks (config mismatch, truncation, trailing bytes, invalid `qlen`/uniqueness/indices — not arbitrary same-size bit corruption without a checksum). Verified across separate OS processes at a live mid-queue boundary (`q_curr_len > 0`) and immediately post-spawn with `0` byte mismatches (`memcmp`) across all 27 buffers (`cf_test_integrity` `T3a–T3e`, `T5e–T5g`).
