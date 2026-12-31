# Campaign 15 — Scientific Decision Journal (*The Origin of Curiosity*)

**Branch:** `feat/c15-origin-of-curiosity` (from verified `main` `51ef3d69e0c641dd08158e329a6687c4eb77a303`)  
**Role:** Neon (Autonomous Scientific Co-Investigator & Research Architect)

---

### D001 — Falsification-First Phase 1 Before CUDA Implementation
- **Decision:** Before building `c15/`, run three 10-second Track-A math falsification labs in parallel across `m5` (Labs A, C) and `x299` CPU (Lab B) targeting the three hardest PI calibrations from Pre-C15 (`P3` `NONLINEAR_DET` 0/16 blind spot, `D=256` multi-era trunk drift, and `P2` `3.2×` retention trade-off + Calibration 3 curved $SO(3)$ manifolds).
- **Evidence & Outcome:** All three labs exposed immediate, non-obvious mathematical failures that would have silently poisoned a premature CUDA implementation!

### D002 — Lab A Pivot: Top-PC Projected Spatial Smoothness $R^2$ (Covariate-Free)
- **What Failed (v1):** Computing leave-one-out spatial smoothness $R^2$ over all $D=16$ residual dimensions diluted a 1D nonlinear curvature signal across 15 isotropic noise dimensions (`NONLINEAR_CURV 1/32`, `spR2 = +0.11`).
- **Pivot (v2):** Project residuals onto the first-half top residual PC $u$ *before* computing held-out leave-one-out $k$-NN spatial $R^2$ (with strict temporal gap $|j - t| > 3$ so temporal hysteresis cannot masquerade as spatial smoothness).
- **Result:** Opened a `+0.40` to `+0.68` `spR2` separation (`NONLINEAR +0.20` vs `FLAT -0.20`, `SHEET -0.24`, `HYST -0.48`), reaching `83/128 (64.8%)` with **zero supplied path covariates**. Preserved the honest geometric caveat that linear maps in $D=16$ can interpolate 8 discrete spatial clusters.

### D003 — Lab B Pivot: Falsification of Spatial-Only Trunk Routing $\to$ Causal Bayesian Posterior + Covariant Regional Mitosis
- **What Failed (v1):** Spawning regional trunks by spatial distance on real `D=256` multi-era prose (`CONJ -> LIN -> HSTA -> HSTB -> SHUF`) **failed** (`Era-1 drift = +0.1222`, worse than `GlobalTrunk +0.0844` and `Flat +0.0580`), because `CONJ`, `LIN`, and `SHUF` share the *exact same* input embedding space (`X`), causing new era trunks to hijack Era-1 spatial queries!
- **Pivot (v2 $\to$ v3):** Replaced spatial-only trunk selection with a strictly causal, target-blind **Bayesian streaming log-posterior** $P(p \mid z_{\le t})$ over regional trunks + **Covariant Regional Mitosis** (when a mature stiffened trunk faces sustained dynamical mismatch, clone its shared weights into a fresh plastic trunk while keeping the parent trunk frozen!).
- **Result:** Cut Era-1 zero-replay forgetting drift by **`10.8×` vs. `GlobalTrunk`** (`+0.0059` vs `+0.0636`) and `9.8×` vs. `Flat` (`+0.0580`) on real `D=256` multi-era prose!

### D004 — Lab C Pivot: Support-Gated Exact-Lagrange Affine Synthesis Beats Always-On Affine & Naive Sequential Jacobians
- **Evidence:** Fixed `P2`'s Lagrange regularization bug (`A[M, M] = 0.0`) and gated affine synthesis by empirical chart support radius `r2_ema`. Result: **`1.00×` exact Early-Pair Retention** across all 3 regimes (curing `AlwaysAff`'s `3.02×` degradation on curved $SO(3)$!) while retaining **`104×` (R1), `101×` (R2), and `2.81×` (R3)** zero-shot MSE gain over `SW_CF`. Naive off-manifold Jacobian multiplication (`GatedSeq`) blew up (`0.56–0.71`) and was rejected.

### D005 — Frame-Transported Fiber Operators (`eval_unit_op_frame`) & `__noinline__`
- **What Failed (First GPU Integrity Run):** `T4` recorded `comp = 0` AND `nvcc` took 5m34s due to deep recursive inlining. Root mathematical cause: evaluating chart $A$'s operator at distant chart $D$'s anchor $x_D$ via $c_A + U_A(x_D - c_A)$ pulled $x_D$ halfway back toward $c_A$!
- **Mathematical Fix:** Implemented **parallel-transported fiber action** $\mathcal{T}_{m \to k}(x) = c_k + b_m + U_m(x - c_k)$ (zero pull toward $c_m$!), added `__noinline__` (cutting compile time from 5m34s to **17s**), inherited parent trunk members on mitosis, and allowed iterative Stage-2 refinement guarded by a heuristic cumulative search-count-dependent acceptance threshold (`eval_tests[k]`, not formal sequential alpha-spending).
- **Result:** `cf2_test_integrity` immediately passed **`16/16`** including bit-exact mid-cascade separate-OS-process `"CF02"` cold-restart and organic Stage-1 $\to$ Stage-2 generative unlock in pure silence!

### D006 — Breaking the `L = R = 0` SLR Saddle Point & Geometric Inquiry Alignment
- **Diagnosis from First Exp 1–3 Run:**
  1. Initializing `L = 0, R = 0` in `update_slr` created an exact zero-gradient saddle point (`0 * 0 = 0`), blocking rank-8 linear operator learning! Fixed with deterministic small orthogonal symmetry-breaking seeds (`0.025f`).
  2. Inquiry response assimilation initially used raw slot sign rather than geometric direction alignment `<query_dir, b_primary - b_twin>` and lacked a credibility-weighted provisional prior in `forecast_from_snapshot_ro`. Fixed both $\implies$ `NATIVE_INQUIRY` dropped prospective HiddenSheet MSE **`4.73×`** vs `NO_INQUIRY` (and **`5.79×`** vs the randomized-response `RANDOM_INQUIRY` control, which delivered arbitrary `±1` responses rather than random question selection under a truthful service).
- **Honest Negative Preserved:** Even after breaking the `L = R = 0` saddle point, Regime 1B (`R_B o R_A` non-additive rotation) stayed `0/16` because 60 online SGD steps of rank-8 SLR in $D=64$ did not converge the 8-plane skew-symmetric rotation blocks accurately enough. Preserved honestly as a clear next-campaign target (local RLS / Cayley parameterization).

### D007 — Unified Spatial + Bayesian Trunk Routing & `CF2-Curio-01` Ch07 Fragment Shadowing Discovery
- **Observation:** On `CF2-Curio-01`'s first live run, restricting `forecast_from_snapshot_ro` strictly to `best_p` caused distant charts (`D`, `E`, `F`) to be hidden whenever `tr_log_post` shifted to another trunk. Unifying spatial distance + `-0.12 * tr_log_post` immediately stabilized zero-shot `F` (`0.00029 -> 0.00038`) and Stage-2 `E` (`0.00013`) through all 10 chapters and the mid-life OS-process restart, while exposing a clean remaining issue: `D`'s 4-obs pre-mitosis fragment (`k=3`) shadowed its mature `explained_by` chart (`k=4`) in Ch07. Documented honestly in the report for Campaign 16.

---

### Phase II — Challenging Our Own Architecture & Discovering the Subspace Ossification Paradox

### D008 — Archiving Milestone 1 & Stepping Back from Engineered Mechanisms
- **Trigger:** Owner challenge pointing out that `CF2-Curio-01` had only 5 endogenous rounds, 2 discoveries, unresolved open inquiries, and Ch07 `D` degradation — asking whether we were accumulating engineered subsystems rather than discovering a unified generative law.
- **Action:** Tagged Milestone 1 immutably as `archive/c15-milestone1-7b672a8` and initiated a clean unified mathematical redesign (`c15/unified/`, `Continuum-G`) around ONE principle: **Entangled Generator Factorization ($\mathcal{G}$) $\implies$ Retrospective Residual-Modulo-$\mathcal{G}$ Projection $\implies$ Origin of Curiosity**.

### D009 — Entangled Factorization (Zero Isolated Primitives) & Exact Local Ridge for Non-Commutative $SO(3)$
- **Discovery (Lab D & Exp B/C):** Unsupervised difference-clustering (`c_j - c_i ≈ c_q - c_p` and `b_j - b_i ≈ b_q - b_p`) extracted reusable generators from 100% entangled pairs (`5,983.9×` zero-shot gain, `16/16` seeds). Replacing online SLR SGD with exact local ridge + strict out-of-sample split-half CV (after catching an initial in-sample overfitting bug where `U_D` was fit on all 14 anchors before scoring the second half!) cured Milestone 1's `0/16` rotation failure (`12/16` order-sensitive `R_B o R_A`, `4/16` Stage-2 `R_C o (R_B o R_A)` vs `0/16` `NO_GEN_REUSE`).

### D010 — THE SUBSPACE OSSIFICATION PARADOX & Sparse-OMP Hypothesis (Exp A, Lab F, & `Curio-G-01` Ch14 Fork)
- **Theoretical Insight:** Asking *"when does accumulated understanding become a constraint on future development?"* revealed a sharp geometric phase transition: projecting memories modulo the **global span** of all acquired generators (`Proj_{span(G)}`) works early in life (`16/16` at `|G|=3`), but once **subspace rank reaches $D$** (not merely dictionary cardinality), `span(G)` saturates $\mathbb{R}^D$ and **permanently blinds the individual (`0/16` at rank $D=32$)**.
- **Promising Contextual-Explanation Hypothesis:** **Sparse-OMP Local-Explanation Projection** (`s <= 4` active atoms explaining `>= 16%` remaining variance per memory) sustained **`16/16` (`100%`) exposure** in our tested overcomplete synthetic dictionary (`|G|=40 > D=32`) with `0/96` null FPs, held up to `cos(v_exc, G_0) = 0.85` and coherence `0.92`, exposed **buried nonlinear curvature** in standalone Lab F (`spR2: -1.108 -> +0.962`, `16/16`; not yet wired into `cg_medium.hpp`, which implements bimodality-only twin/inquiry and skips already-twinned charts at `cg_medium.hpp:513`), and was reproduced inside the controlled `Curio-G-01` `Ch14` live fork (`SparseOMP` exposed `M_late` while matched-prefix `GlobalSpan` sibling ossified at `|G|=39 > D=32`).

### D011 — PI Scientific Closeout Calibration & Engineering Audit
- **Accepted Scientific Calibrations (Explicitly Preserved in Report §4, §7 & §8):**
  1. `Curio-G-01`'s `510.1 s` lifetime executed `8` endogenous rounds (finite multi-wave cascades, not sustained autonomous development).
  2. The `32` adult generators in `Ch09–Ch11` were harness-registered (`register_diff_generator`) as a controlled overcomplete-dictionary intervention, not organic lifelong acquisition.
  3. Zero-degradation retention (`0.00000` drift) holds for `Ent` and `SO3`, whereas `M_child` deteriorated (`0.01901 -> 0.07381`) as provisional `src_claim_sign` decayed/cleared without a learned contextual gate (and recovery depends on whether the sheet is identifiable from supplied history).
  4. `Continuum-G` is a CPU-resident prototype with CUDA-assisted scoring, $O(M^4)$ quartic difference search, a `765`-line `cg_medium.hpp`, and a permissive `"CG01"` loader (`cg_medium.hpp:722–761`, no bounds/EOF validation or atomic publication; `cg_test_integrity.cpp:15–26` checks occupied structs/selected fields on a single-chart pending-work fixture rather than full-byte mid-compositional cascade parity). Campaign 16 must inherit hardened fail-closed checkpoint contracts (`CF02`-style validation).
  5. Phase I Exp 3 `RANDOM_INQUIRY` is a randomized-response control (`±1` to existing native request), not random question selection under the same truthful service; Phase I Exp 2 `GlobalTrunk_Single` led immediate held-out error on all 5 eras while regional specialization improved final Era-1 absolute retention (confounded by cold-posterior return vs. current-context tail).
  6. Both `CF²` and `G` use a heuristic cumulative search-count-dependent acceptance threshold (not formal sequential alpha-spending or multiplicity control; split-half anchor comparison is not fresh prospective confirmation; `grounded` marks provenance, not statistical validity).
  7. Lab E's real `D=256` prose spectrum motivates low-rank generators but does not prove integrated real-world developmental competence; Lab F's curvature diagnostic is standalone and not yet in `cg_medium.hpp`.
- **Closeout Engineering Action:** Added Phase II targets cleanly to `c15/Makefile` without altering any raw archived evidence or Milestone 1 (`archive/c15-milestone1-7b672a8`), and authored independent Campaign 16 scientific assessment in [`docs/CAMPAIGN_16_ASSESSMENT.md`](CAMPAIGN_16_ASSESSMENT.md).

