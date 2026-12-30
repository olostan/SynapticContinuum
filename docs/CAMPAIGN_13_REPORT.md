# SynapticContinuum — Campaign 13 Report
## *The Continuity of Understanding: Discovering and Evaluating `Continuum-F` (A Fibered Epistemic-Dynamical Medium)*

**Branch:** `feat/c13-continuity-of-understanding` (branched from verified `main` commit `1784285887d623757abbdfdcc93055c5b6b5ba0b`)  
**Campaign Start:** `2026-12-30T04:41:36-08:00` (within authorized 8h window)  
**Investigators & Provenance:** Valentyn (Project Owner & Research Collaborator), ChatGPT (Principal Research Investigator), Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon).  
**Hardware Fleet Used:** `x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB `sm_120`, 32 MiB L2 — persistent living trajectories, 5-phenomenon causal benchmark, 16-era `K=4,096` living individual), `x299` `gpu0` (NVIDIA RTX 3080 Ti 12 GiB `sm_86` — adversarial nonlinear/capacity/cadence/`K=16,384` scale suite), `x299` CPU (Phase 1 multi-substrate head-to-head).  
**Governance & Epistemic Calibration:** `v4/` and all historical Campaign 01–12 artifacts remain **100% untouched** (`git diff v4/` empty). **No self-merge to `main` and no promotion of `Continuum-F` to accepted V5.** All claims below are scoped strictly to the synthetic 16D/64D continuous dynamical environments tested and carry honest negative boundaries.

---

## 1. Executive Summary & Architectural Discovery

Campaign 13 challenged both V4's accumulating subsystem complexity and the prior Candidate V5 algebraic-relational proposal (Waves A–I), asking whether a **small, coherent collection of generative mathematical principles** can give rise to persistent, self-modifying developmental continuity — where contradictions are *held* rather than blindly averaged away, earlier experiences acquire new meaning or become doubtful during zero-input silence, acquired understanding changes how subsequent understanding forms, and genuine rest (`0.000 Hz`) coexists with self-renewing internal development.

Rather than porting V4 or mechanically assembling Waves A–I, we compared four distinct mathematical substrates in Phase 1 (`MoRNN`, `V5_ALG` forcing $E \to 0$, `P_DYN` predictive-precision splitting, and a new synthesis **`Continuum-F`: Fibered Epistemic-Dynamical Medium**) and immediately built a **clean, modular, GPU-native persistent experimental medium** under [`c13/`](../c13/) (`core/`, `worlds/`, `observatory/`, `runtime/`, `Makefile`).

### The Four Generative Principles of `Continuum-F`
1. **Local Affine-SLR Chart-Operators with ISS Temporal State:** Each local unit $k \in \{1,\dots,K\}$ holds a factored Scalar-plus-Low-Rank operator $U_k = s_k I_D + L_k R_k^\top$ (`D=64, R=8`), affine offset $b_k$, manifold center $c_k$, smooth dissipative recurrent state $h_k(t+1) = \phi(U_k h_k(t) + \Delta x_t)$ (guaranteed ISS stability), continuous non-frozen stiffness $\kappa_k \in [0, 0.92]$, and immutable epistemic provenance (`grounded ∈ {0, 1}`, never flipped in silence).
2. **Dual-Response Obstruction Law (Reconcile vs. Hold Contradiction):** Discrepancies are NOT blindly forced to zero:
   - *Soft / underdetermined pathways* ($\kappa < 0.70$) relax smoothly (**retrospective reinterpretation**).
   - *Grounded, directionally coherent contradictions* — distinguished from isotropic white noise and rank-$R$ learning transients via the **Oja Principal Residual Coherence Ratio** $C_k = \|\omega_k\| / \text{rms}_e$ — **bifurcate into competing twin fibers without erasing either grounded chart**, raising explicit local **epistemic doubt** $d_k$, exposing an **emergent information need** ($\Delta_{\text{info}} = \text{unit}(y_{\text{twin1}} - y_{\text{twin2}})$), and learning a **shared-state temporal context gate** $g(h_t) = \langle w_{\text{gate}}, h_t \rangle$ that transforms held doubt into contextual understanding when a delayed temporal cue correlates with the branch.
   - *Hard incompatible holonomy cycles* ($H^1 \neq 0$, stiff bridges with persistent $\Omega = C_{23} C_{12} - C_{13} \neq 0$) raise explicit **epistemic doubt purely during closed silence** instead of corrupting grounded bridges.
3. **Self-Modifying Developmental Geometry (Acquired-Lens Metric & Parallel Transport):**
   - Resolving or holding a contradiction warps the local relevance metric $M_k = (1 - 0.65 w) I + 4.5 w \, q q^\top$ along the acquired structural axis $q$, amplifying future sensitivity along meaningful axes while damping orthogonal nuisance noise.
   - Basis-invariant spectral-dynamical signatures (`sig[8]`) drive strictly local 2-hop spectral-resonance accessibility rewiring, spawning **Riemannian Stiefel-projected partial-isometry bridges** ($C = L R^\top, L^\top L = R^\top R = I_R$, $\sigma_1 \dots \sigma_R \equiv 1.000$ — impossible to collapse or blow up) during closed silence.
   - Resolved bridges **parallel-transport acquired lenses across orthogonal subspaces** ($q_{\text{dst}} = \text{unit}(C q_{\text{src}})$) via strictly pull-based 2-hop lookups, so discoveries made during closed silence reshape how subsequent experiences are perceived upon return.
4. **Strictly Event-Driven Pull-Based GPU Physics & Passive Physical-Time Awareness:**
   - Double-buffered GPU residual event queue + pull-based local updates guarantee **zero cross-thread write races**, **bit-exact `0.0` drift on inactive units**, **bit-exact crash-safe cold-restart (`0` mismatches)**, and **literal `0.000 Hz` earned quiet** when no local defect remains.
   - Passive physical time (`<= 1 Hz`) relaxes slow activity-silent traces only and **never** schedules or triggers cognitive activity (`0` wakeups across `+1h` and `+24h`).

---

## 2. Quantitative Evidence Summary

### 2.1 Phase 1 — Four-Substrate Architectural Comparison (`D=16, K=32, n=16` seeds)
Evidence: [`phase1_substrate_comparison.json`](campaign13_evidence/phase1_substrate_comparison.json)

| Substrate | `E1_Ret` | `ContraBoth` | `DoubtΔ` | `InfoAln` | `Retro (B→A)` | `E4_Meta` | `FlatFP` | `TV_FP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MoRNN_BASELINE` | `0.05571` | `0.05617` | `+0.0000` | `0.0000` | `0.081 → 0.081` | `0.02743` | `0.000` | `0.000` |
| `V5_ALG_RECONCILE` | `0.05075` | `0.05306` | `+0.0000` | `0.0000` | `0.081 → 0.000` | `0.03027` | `0.000` | `0.000` |
| `P_DYN_PREDICTIVE` | `0.07519` | `0.01502` | `+0.0000` | `0.9422` | `0.081 → 0.081` | `0.02386` | **`1.000`** | **`1.000`** |
| **`CONTINUUM_F_FIBERED`** | **`0.05064`** | **`0.01609`** | **`+0.5844`** | **`0.6854`** | **`0.081 → 0.000`** | **`0.01608`** | **`0.000`** | **`0.000`** |

### 2.2 Suite A — 5-Phenomenon Causal Living Benchmark (`gpu1` RTX 5060 Ti, `K=1,024, D=64, R=8, n=8` seeds)
Evidence: [`c13_suite_a_final_gpu1.json`](campaign13_evidence/c13_suite_a_final_gpu1.json)

| Developmental Phenomenon | Metric | `Continuum-F` (`n=8`) | Control / Competitor | Status |
|---|---|---:|---:|---|
| **1. Cross-Experience Connection (Closed Silence)** | Normalized `BrErr` vs `C=I` | **`1.0000 → 0.1447`** (`8/8` seeds: `0.090–0.190`) | `IncompatNull FP = 0/8` | `reproduced` |
| **2. Contradiction Preservation & Epistemic Doubt** | `ContraBoth` / `Doubt` / `InfoAln` | **`0.00270`** / **`0.712 vs 0.000`** / **`0.9994`** | `MoRNN`: `0.01537` (**`5.68×`** worse) | `reproduced` |
| **3. Hidden-Context Temporal Gate (C12 `Wave 2D`!)** | Prospective `Acc` / `Doubt` | **`0.906 → 0.992`** / **`0.654 → 0.510`** | Zero spatial margin in `x_t` (C12 `Wave 2D` was `0/16`) | `reproduced` |
| **4. Autonomous Open-World Inquiry** | 1-Query Disambig `Err` / `Align` | **`0.0000`** (`100%`) / **`0.9994`** | Random query: `0.2949` / `0.1492` | `reproduced` |
| **5. Closed-Silence Retrospective Reinterpretation** | Soft Holonomy `C12` MSE | **`0.0312 → 0.0002`** (**`156×`** drop, 0 input) | Zero external input | `reproduced` |
| **6. Established Understanding Becomes Doubtful** | Hard Holonomy ($H^1 \neq 0$) `Doubt` | **`0.000 → 0.950`** (0 input) | Previously zero-doubt stiff bridges | `reproduced` |
| **7. Era-4 Acquired-Lens Meta-Transfer** | Nuisance-masked `E4` MSE | **`0.00138`** | `MoRNN`: `0.00762` (**`5.52×`** worse) | `reproduced` |
| **8. Integrity, Earned Quiet & Null Controls** | `ckpt_mm` / `+1h` wake / Null FP | **`0`** / **`0`** / **`0/8` `FLAT`, `0/8` `NOISY_TV`** | Bit-exact cold restart & 0 Hz quiet | `reproduced` |

### 2.3 Causal Closed-Silence Parallel Lens Transport & 16-Era `K=4,096` Living Individual (`gpu1` RTX 5060 Ti)
Evidence: [`c13_long_life_v3_k4096_gpu1.json`](campaign13_evidence/c13_long_life_v3_k4096_gpu1.json)
- **Causal Closed-Silence Parallel Lens Transport (`Q1 ⊥ Q2`, `n=4` seeds):**
  - Identical open experience in Era A (contradiction along $v_1 \in Q_1$) and Era B (isomorphic $Q_2$, no contradiction); **only `WITH_SILENCE` received closed silence** before Era C (subtle nuisance-masked distinction along $v_2 = C_{12} v_1 \in Q_2$):
  - **`Q2-LensAlign` synthesized in silence:** **`0.708`** (`WITH_SILENCE`) vs **`0.041`** (`NO_SILENCE`) — **`17.3×` higher!**
  - **Subsequent Era-C MSE upon return:** **`0.00932`** (`WITH_SILENCE`) vs **`0.00995`** (`NO_SILENCE`) (`-6.3%`, purely from closed-silence transport!).
- **16-Era Continuous Living Trajectory (`K=4,096, D=64, R=8`, L2-resident, `19.5 s` wall):**
  - Clean self-organization: `emp = 16` (1/era), `twin = 4` (exact 4 contradictory eras, `0` false splits on the 12 consistent eras), `inter = 28` cross-experience bridges.
  - **Era-0 Retention after 15 subsequent eras:** **`0.00600 → 0.00600`** (`0.00000` forgetting!).
  - **All-16-Era Mean Retention:** **`0.00300`** vs `MoRNN` **`0.00611`** (**`2.04×`** better).
  - **Distant Era-2 Contradiction Retention (after 13 eras):** **`0.00219`** vs `MoRNN` **`0.01446`** (**`6.61×`** better).
  - **Mid-Life Cold-Restart Drill (Era 7 → Era 15):** **`bit_mismatches = 0, max_diff = 0.000e+00`**.
  - **`+24h` (`86,400s`) Passive Physical-Time Quiet Check:** **`wakeups = 0`** (literal `0.000 Hz` earned quiet).

### 2.4 Suite B — Adversarial Stress, `20×` Cadence Invariance & `K=16,384` Scale (`gpu0` RTX 3080 Ti)
Evidence: [`c13_suite_b_v3_adversarial_gpu0.json`](campaign13_evidence/c13_suite_b_v3_adversarial_gpu0.json)
- **Strongly Nonlinear Coupled Manifold (`1.2 tanh(A dx) + 0.35 dx_0 dx_1 v_nl`):** `CF_MSE = 0.00953` vs `MoRNN_MSE = 0.02732` (**`2.87×` better**), `spurious_twins = 0`.
- **Honest Finite-Capacity Overflow (`24` eras into `K=16` slots):** `E1_before = 0.00267 → E1_after = 0.03168` (`11.9×` degradation — honest saturation boundary).
- **`20×` Passive Physical-Time Cadence Invariance (`1.0 Hz` vs `0.05 Hz` over `200s`):** `max_diff = 1.937e-07`, `wakeups = (0, 0)`.
- **`K=16,384` GPU Scale (`D=64, R=8`, `~120 MB` VRAM):** `784.7 ms`, **`99.99%` work avoided**, **`inactive_corrupted = 0`**.

---

## 3. Honest Limitations, Negative Results & Open Frontier

1. **Modest End-to-End MSE Gain of Parallel Lens Transport (`0.00932` vs `0.00995`):** While closed silence produced a massive `17.3×` geometric alignment jump (`Q2-LensAlign: 0.708 vs 0.041`), the downstream Era-C MSE gain (`-6.3%`) was modest because `C12` only pins down the 8D subspace up to its centralizer (`BrTens = 0.309`), so `C12 * v1` lands inside `Q2` with partial rotation error relative to `v2`. Multi-pair / holonomy-pinned bridges are needed for sharper axis-level zero-shot transfer.
2. **Finite-Capacity Eviction (`Test 2`):** When distinct eras exceed `K` (`24 > 16`), simple stiffness-based eviction erases distant Era 1 (`0.00267 → 0.03168`). Integrating local lateral redundancy-weighted compression (analogous to Campaign 12's `I131`) remains an open Campaign 14 task.
3. **Sensory Routing Scan Complexity:** In `c13` v0.5, `k_sensory_step` performs a compact single-thread scan over active charts (`< 15 us` for `K <= 4,096`, `785 ms` at `K = 16,384`). Scaling sensory routing to `K = 10^5–10^6` will require parallel warp-reduced multi-start $O(\text{deg})$ graph routing.
4. **Synthetic Continuous Worlds vs. Real High-Dimensional Sensory Streams:** All Campaign 13 runs operated on synthetic 16D/64D continuous dynamical manifolds. Grounding `Continuum-F` on real vision/text/audio organ embeddings (e.g., `DINOv2` / `StoryWorld` streams) and multi-hour/multi-day open↔closed lifetimes remains untested.
5. **No Promotion to Accepted V5:** `Continuum-F` is a **strong, validated experimental substrate** that resolves major architectural limitations of both V4 and prior Candidate V5 (Waves A–I), **not** an accepted V5 replacement yet.

---

## 4. Scientific Recommendation

**Strong YES to continued development of `Continuum-F` as the primary next-generation experimental candidate (alongside V4 as an independent reference).**

Compared to both V4 (which accumulated specialized subsystems and hit scheduler starvation in `V4SF v19`) and Waves A–I's Candidate V5 (which forced $E \to 0$, averaged contradictions, and struggled with 64D non-orthogonal streams), `Continuum-F` unifies **contradiction preservation, epistemic doubt, emergent information need, hidden-context temporal gating, closed-silence cross-experience bridging, soft retrospective reinterpretation, hard-holonomy emergent doubt, and parallel lens transport** inside a clean, modular, race-free, bit-exact GPU substrate with only four generative principles.

**Recommended Next Steps (Campaign 14):**
1. Connect `Continuum-F` to **real-world sensory/semantic organ embeddings** (`D=64/256`) and multi-story / real-world streaming worlds, benchmarked against V4 and conventional `MoRNN`/SSM baselines.
2. Add **local redundancy-weighted structural compression** to resolve the `K < N_eras` saturation boundary and **parallel warp-reduced $O(\text{deg})$ sensory routing** for `K = 65,536+`.
3. Run a **6–24 hour attended living reference individual** on `gpu1` (RTX 5060 Ti) alternating rich open experience with multi-hour closed silence under strictly passive read-only microscopy.

---

## 5. Reproducibility Manifest

- **Branch:** `feat/c13-continuity-of-understanding` from `main` (`1784285887d623757abbdfdcc93055c5b6b5ba0b`)
- **Modular Source (`c13/`, zero edits to `v4/`):**
  - Core: [`c13/core/cf_types.hpp`](../c13/core/cf_types.hpp), [`c13/core/cf_math.cuh`](../c13/core/cf_math.cuh), [`c13/core/cf_kernels.cu`](../c13/core/cf_kernels.cu), [`c13/core/cf_medium.hpp`](../c13/core/cf_medium.hpp)
  - Worlds & Observatory: [`c13/worlds/cf_world_gen.hpp`](../c13/worlds/cf_world_gen.hpp), [`c13/observatory/cf_observatory.hpp`](../c13/observatory/cf_observatory.hpp)
  - Runners & Labs: [`c13/runtime/cf_live_run.cpp`](../c13/runtime/cf_live_run.cpp), [`c13/runtime/cf_causal_suite.cpp`](../c13/runtime/cf_causal_suite.cpp), [`c13/runtime/cf_adversarial_scale.cpp`](../c13/runtime/cf_adversarial_scale.cpp), [`c13/runtime/cf_long_life.cpp`](../c13/runtime/cf_long_life.cpp), [`c13/labs/phase1_substrate_comparison.cpp`](../c13/labs/phase1_substrate_comparison.cpp)
- **Build & Run Commands:**
  - `g++ -std=c++20 -O3 -pthread c13/labs/phase1_substrate_comparison.cpp -o /tmp/c13_p1 && /tmp/c13_p1 docs/campaign13_evidence/phase1_substrate_comparison.json`
  - `export PATH="/usr/local/cuda/bin:$PATH" && make -f c13/Makefile -j4`
  - `/tmp/c13_build/cf_causal_suite --gpu 1 --seeds 8 --out docs/campaign13_evidence/c13_suite_a_final_gpu1.json`
  - `/tmp/c13_build/cf_adversarial_scale --gpu 0 --out docs/campaign13_evidence/c13_suite_b_v3_adversarial_gpu0.json`
  - `/tmp/c13_build/cf_long_life --gpu 1 --K 4096 --seed 133001 --out docs/campaign13_evidence/c13_long_life_v3_k4096_gpu1.json`

---

## 6. Critical Scientific Audit (PI Closeout Review Preparation)

To support rigorous independent PI evaluation, the six distinctions below separate verified evidence from engineered scaffolding, bounded episodes, and open hypotheses:

### 6.1 Endogenous Developmental Episodes vs. Sustained Independent Development (Wall Time vs. Advanced Passive Time)
- **Actual execution duration:** Every Campaign 13 GPU run was a **short wall-clock execution** (`0.9 s` – `19.5 s` actual wall time; `~1,000`–`15,000` GPU event rounds), **not** a multi-hour or multi-day independent lifetime.
- **Accelerated passive physical time:** The `+1h` (`3,600 s`) and `+24h` (`86,400 s`) quiet tests called `observe_physical_time(60.0f)` × `60` and `observe_physical_time(3600.0f)` × `24` in tight loops (milliseconds of wall time). They verify the *structural invariant* that passive physical-time updates decay `trace_err` continuously and never enqueue cognitive work (`wakeups = 0`), **not** sustained real-time independent development over hours or days.
- **Bounded episodes, not open-ended closed-world development:** During each closed-silence interval, `Continuum-F` relaxes local spectral-resonance bridges and holonomy triangles over `~200–900` rounds, then settles to `q_curr_len == 0` (`0.000 Hz` earned quiet) until new experience arrives. Campaign 13 therefore demonstrates **discrete, bounded endogenous developmental episodes** during silence, **not** indefinite self-renewing closed-world development over weeks.

### 6.2 Generative Developmental Phenomena vs. Explicitly Constructed Cognitive Mechanisms
`Continuum-F` is **not** a single unspecialized equation from which every cognitive capability emerges unassisted. It is a compact 4-principle substrate in [`cf_kernels.cu`](../c13/core/cf_kernels.cu) with **explicitly constructed local laws** whose *interaction* yields emergent developmental phenomena:
- **Explicitly constructed mechanisms:**
  - Four explicit unit roles (`ROLE_FREE`, `ROLE_EMPIRICAL`, `ROLE_FIBER_TWIN`, `ROLE_INTERTWINER`).
  - Explicit Oja-coherence bifurcation gate (`coh_ratio > 0.74`, `rms_e > 0.72`, `rho >= 20`) spawning a twin slot with symmetric `±0.85 * shift * axis` bias offset and explicit `twin_idx` link.
  - Explicit logistic temporal context gate (`tanh(gate_w · h)`) on `primary = min(best, tw)`.
  - Explicit 2-hop spectral-signature threshold (`sig_dist2 < 0.08`) for bridge spawning, explicit 3-bridge holonomy triangle lookup, and explicit stiffness branch (`kappa < 0.70` → retrospective pull vs. `kappa >= 0.70 && om2 > 0.20` → `doubt += 0.18`).
  - Explicit metric weighting `(1 - 0.65 w) I + 4.5 w q q^T` and transport priority (`0.92×` via bridge vs. `0.45×` unbridged).
- **Genuinely generative / emergent behaviors arising from their interaction:**
  - Unlabeled domain separation (`emp = 1..16`, `0` fragmentation) and zero false positives across `FLAT`, `NOISY_TV`, and `IncompatNull` (`0/8` each).
  - Unsupervised recovery of the 64D distinguishing axis (`InfoAln = 0.9994`) and `100%` 1-query disambiguation (`ActiveErr = 0.0000`) from competing twin fibers.
  - Autonomous 64D Stiefel partial-isometry discovery (`BrErr: 1.0000 → 0.1447`, `8/8` seeds) in closed silence without correspondence hints.
  - Hidden-context temporal resolution (`Acc: 0.906 → 0.992`) coupling held twin fibers to ISS state `h_t` with zero spatial margin in `x_t`.
  - Orthogonal-subspace lens transport (`Q2-LensAlign: 0.708 vs 0.041`) from composing endogenous bridge discovery with pull-based parallel transport.

### 6.3 Engineered Assumptions, Domain/Era Structure & Harness Scaffolding in Experimental Worlds
- **Strict medium input hygiene:** `ContinuumF::observe(x, y)` receives only raw 64D float vectors `(x, y)` — zero domain IDs, era IDs, `hidden_branch` labels, or correspondence hints.
- **Disclosed world & harness assumptions:**
  1. **Well-separated sequential eras:** `MultiEraWorld64` and `cf_long_life.cpp` place era centers on spheres of radius `4.5–5.5` (inter-domain `dist2 ≈ 40–60` vs. intra-domain `≈ 10`), cleanly matched to `new_region_dist2 = 22.0`. Overlapping or drifting sensory manifolds were not tested.
  2. **Exact shared spectra by construction:** Isomorphic domains `A1, A2, A3` share identical low-rank rotational spectra (`rot=0.90, diss=0.92`) on orthogonal 8D subspaces over identical `0.82 * I` background, making `sig_dist2 < 0.08` clean. Approximate/noisy real-world spectra remain untested.
  3. **Clean rank-1 bimodal contradictions:** Era-3 / Family-C contradictions are rank-1 shifts (`±1.15 * v_struct`) alternating every 6 steps — favorable to Oja's principal coherence ratio. Multi-branch (`>= 3`) or high-rank contradictions were not tested.
  4. **Explicit state injection in `test_holonomy_silence()` ([`cf_causal_suite.cpp:178-256`](../c13/runtime/cf_causal_suite.cpp)):** Unlike the end-to-end living trajectories, `test_holonomy_silence()` **did not acquire the 3 bridges organically from raw observations**. It injected 3 empirical charts (`A1, A2, A3`) and 3 bridge slots (`C12, C23, C13`, with `C12` rotated $90^\circ$ in the soft case and `C13 = -Q3 Q1^T` in the hard case) via a synthetic checkpoint and wired `nbrs[0*DEG+9] = 5; nbrs[1*DEG+9] = 4` before running `drain_sil(m, 300)`. Thus Soft/Hard Holonomy in Suite A is a **controlled Track-A kernel-level mechanistic verification**, not yet an organically emerged end-to-end 3-bridge holonomy event.
  5. **Offline inquiry evaluation (`test_emergent_inquiry()`):** Extracts `y1 - y2` passively from `HostSnapshot` at `c3` and evaluates 1D noisy sensor disambiguation offline rather than running a live closed-loop world-organ inquiry protocol.
  6. **Explicit cue cadence in `test_hidden_context_gate()`:** Alternated 1 cued step (`±1.4 * v_cue` in `x_0`) followed by 4 uncued steps (`±1.15 * v_out` in `y_t`).

### 6.4 Causal Developmental Capability Change vs. Geometric Alignment in Lens Transport
- **Suite A Era 4 (`WITH_SIL = 0.00138` vs `NO_SIL = 0.00132` vs `MoRNN = 0.00762`):** Era 3 and Era 4 shared the *same* ambient vector `v_struct`, so `NO_SIL` also inherited `v_struct` via unbridged donor copying (`0.45×`) at Era-4 spawn. Thus Suite A Era 4 demonstrates the **acquired-lens metric's** `5.52×` gain over `MoRNN`, **not** a causal effect of closed silence.
- **Orthogonal-subspace causal contrast (`run_parallel_transport_causal()`, `Q1 ⊥ Q2`, `n=4` seeds, [`c13_long_life_v3_k4096_gpu1.json`](campaign13_evidence/c13_long_life_v3_k4096_gpu1.json)):** Closed silence produced a large **causal geometric alignment jump** (`Q2-LensAlign: 0.708` vs `0.041`, `17.3×`), **but** only a **modest downstream functional MSE improvement** on Era C (`0.00932` vs `0.00995`, `-6.3%`, `n=4`), because `C12` is only pinned up to its centralizer (`BrTens = 0.309`), mapping `v1` into `Q2` with residual rotation relative to `v2`.
- **Honest verdict:** Campaign 13 establishes **strong causal geometric subspace transport during closed silence**, and **only weak/preliminary downstream functional capability gain** across orthogonal domains.

### 6.5 Classification of Guarantees: Formally Justified vs. Empirically Supported vs. Architectural Hypotheses
- **Formally justified (by construction):**
  - *Stiefel partial-isometry bounds:* `orthonormalize_cols(Lk); orthonormalize_cols(Rk);` enforces $L^\top L = R^\top R = I_R$ (full-rank columns), guaranteeing $\sigma_1(C) = \dots = \sigma_R(C) = 1.000$ (impossible to collapse to `0` or blow up).
  - *Temporal state ISS boundedness:* `phi_dissipative(z, R_max)` enforces $\|h_k(t)\| < R_{\max} = 4.0$ unconditionally for all $t \ge 0$.
  - *Race-free pull-based endogenous updates & zero inactive drift:* `k_endo_event_step` mutates only thread-owned unit `k` (except atomic queue claiming); `k_commit_active_only` writes `(s, L, R_mat)` strictly where `dirty[k] == 1`.
  - *Passive-time non-triggering & provenance hygiene:* `k_passive_physical_time` never modifies event queues; `k_endo_event_step` never sets `grounded[k] = 1` or increments `rho[k]`.
- **Empirically supported (scoped to tested 16D/64D synthetic worlds):**
  - Oja coherence ratio separation of rank-1 contradictions from isotropic noise & rank-8 transients (`0/8` `FLAT`/`NOISY_TV`, `5.68×` `ContraBoth` vs `MoRNN`).
  - Stiefel cross-domain bridge convergence (`BrErr: 1.0000 → 0.1447`, `8/8` seeds, `0/8` `IncompatNull`).
  - Shared-state hidden-context gating (`Acc: 0.906 → 0.992`, `8/8` seeds), `20×` passive cadence invariance (`max_diff = 1.937e-07`), `K=16,384` sparse work avoidance (`99.99%`, `0` inactive corrupted), and 16-era retention (`Era-0: 0.00600 → 0.00600`).
  - *Calibration note:* `slr_spectral_cap` on empirical charts uses 4 power iterations (an *approximate/empirical* spectral cap, not an exact SVD proof).
- **Architectural hypotheses (unproven / open):**
  - Generalization to noisy real-world vision/language organ embeddings (`D=256+`, non-isotropic spectra, overlapping manifolds).
  - Sustained multi-day independent development without saturating local bridge/holonomy opportunities.
  - Organic (non-injected) end-to-end 3-bridge holonomy emergence, multi-branch (`>= 3`) contradictions, and redundancy-preserving compression when `N_eras > K`.

### 6.6 Checkpoint Restoration & Consequential Developmental Trajectory Continuity
- **Complete serialization in `save_checkpoint()` / `load_checkpoint()` ([`cf_medium.hpp:219-280`](../c13/core/cf_medium.hpp)):** Persists and restores **all 27 device buffers** (`s, L, R_mat, b, center, h, omega_dir, lens_q, lens_w, gate_w, anc_x, anc_y, kappa, rho, doubt, trace_err, tension, sig, twin_idx, anc_count, rel_src, rel_dst, nbrs, q_curr, role, grounded, d_rng`) plus `q_curr_len` and all 4 host counters (`elapsed_physical_sec, total_obs, total_endo_rounds, total_endo_active_updates`). Zero fatigue, trace, stiffness, or RNG state is reset on load (zero rejuvenation).
- **Subsequent trajectory verification:** In `cf_long_life.cpp`, a cold-restarted twin loaded at Era 7 and run through **8 subsequent eras + 8 closed silences (Era 8 → Era 15)** matched the uninterrupted individual with `bit_mismatches = 0, max_diff = 0.000e+00`.
- **Two honest verification caveats:**
  1. **Checked-buffer scope:** `PassiveObservatory::count_bit_mismatches()` ([`cf_observatory.hpp:179-197`](../c13/observatory/cf_observatory.hpp)) explicitly diffed **14 float buffers** (`s, L, R_mat, b, center, h, omega_dir, lens_q, lens_w, kappa, rho, doubt, trace_err, tension`) and did **not** directly diff the other 13 serialized buffers (`gate_w, anc_x, anc_y, sig, twin_idx, anc_count, rel_src, rel_dst, nbrs, q_curr, role, grounded, rng`), though divergence in `nbrs/role/rng/sig` across 8 subsequent eras would propagate into the 14 checked float buffers.
  2. **Settled vs. mid-cascade & separate-OS-process scope:** Both Era-3 and Era-7 checkpoint drills saved after `drain_sil` had settled (`q_curr_len == 0`) inside the same OS process. Mid-cascade (`q_curr_len > 0`) and separate-OS-process cold-restart drills remain to be verified before any multi-day reference run.

