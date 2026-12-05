# EXP-0012 — Regenerative Computational Media: Broad Substrate Discovery (WP00 Design Specification)

**Status:** `READY FOR REGENERATIVE MEDIA DESIGN REVIEW` (WP00 Design + Executable Feasibility Scout complete; full adaptive campaign **NOT** yet launched)  
**Issue:** [olostan/SynapticContinuum#38](https://github.com/olostan/SynapticContinuum/issues/38) (Revision 2 — supersedes the narrow 2D-first proposal)  
**Branch:** `experiment/exp-0012-regenerative-computational-media` (branched from `origin/main` at `03a3b58`)  
**Date:** 2026-12-05

---

## 1. Scientific Objective & Non-Claims

Discover multiple materially distinct computational substrates capable of:
1. **Maintaining structured, information-bearing activity** in an already warm environment without continuous external forcing (distinguishing active propagation from useful dormancy, saturation, and noise).
2. **Reacting selectively to new external activations** (distinguishing balanced, energy-matched cue identities after stimulus removal, verified by local causal lesion vs. sham-lesion contrasts — not merely decoder accuracy).
3. **Retaining, awakening, and reconstructing internal organization** (coexisting structures, partial-cue awakening of dormant structure, and reproducible interactions).

**Explicit non-claims & scope discipline:**
- No LLM inference, language, semantic ontology, household agent, or knowledge transfer in this phase.
- No requirement for a 2D spatial grid, biological neuron model, global clock, scalar reward, or single winning architecture.
- Ongoing activity, dormant receptive structure, selective signal transformation, modulation, durable adaptation, and cognition are **distinct phenomena**; none implies the next.
- Directly addresses EXP-0008/0009 failure modes: bounded excitatory loop lock-in (`SEPRS-core`), weight-decay collapse and plastic≈frozen parity (`HPF-AE-v3`), ambient energy swamping causal harvest (`C³-local`), and zero quiet-cell fraction / uniform saturation (`C³-F WP-02`).

---

## 2. Three-Level Separation of Mechanism & Search

1. **Outer Scientific Optimizer (between runs):** Scores completed lifetimes on multi-objective phenotype descriptors (MAP-Elites / Pareto archive) and mutates formulas, coefficients, topologies, warm-state recipes, or program banks *between* runs. Explicitly labeled as intentional algorithm search, not emergent cognition.
2. **Immutable Inner Meta-Laws (inside a run):** Fixed local equations or bounded VM semantics govern activation, recovery, modulation, latent state, and (in `F6c`) local program copy/mutation. No hidden global resets, target injections, or global thought schedulers.
3. **Supervised Evolutionary Bootstrap (`F6d`, optional arm):** If an external regional observer guides selection/copy during a bootstrap phase, it is labeled separately as supervised evolutionary bootstrap, frozen, and evaluated autonomously. Strictly separated from endogenous local reinforcement (`F6c`).

---

## 3. Verified Reference Anchors (Correctness Fixtures, Not Architectural Gates)

| Anchor | Mathematical Definition | Exact Verification Criteria | Role |
| :--- | :--- | :--- | :--- |
| **A1 — Barkley 2D Excitable Medium** | $\partial_t u = \frac{1}{\varepsilon} u(1-u)(u - \frac{v+b}{a}) + D \nabla^2 u$, $\partial_t v = u - v$; $a=0.75, b=0.06, \varepsilon=0.02, D=1.0, \Delta x=0.5, \Delta t=0.01$ ($\text{CFL}=0.04 < 0.25$) | Planar pulse arrives across silent no-flux domain ($\text{peak} > 0.70$); rotating spiral persists autonomously under $I_{\text{ext}}=0$ ($0.05 < \text{active} < 0.85$, $\Delta u > 0.002$) | Verifies numerical PDE integration & regenerative reentry fixture |
| **A2 — Hopfield Associative Completion** | $N=256$, $P=12$ bipolar patterns ($\alpha=0.047$), $W_{ij}=\frac{1}{N}\sum_\mu \xi_i^\mu \xi_j^\mu$, $W_{ii}=0$, async deterministic sweeps | 40%-masked partial cue recovers $\ge 0.95$ overlap ($E < -0.35$); unseeded random probe rejected ($\max\text{overlap} < 0.30$, $E > -0.15$) | Verifies associative completion & wrong-cue rejection fixture |

Neither anchor is expected to perform the other's function or to gate non-2D / scale-dependent candidates.

---

## 4. Topology Axis (`T0–T5`)

Geometric proximity is **not** assumed to equal conceptual proximity. Every graph instance logs $N$, $|E|$, mean/p50/p95/max degree, sampled clustering coefficient, WCC size, sampled mean shortest path, build wall time, and CSR memory bytes.

| Code | Topology Family | Definition & Controls |
| :--- | :--- | :--- |
| `T0_LATTICE_2D` | 2D Periodic Lattice | Spatial reference only (4-neighbor von Neumann or 8-neighbor Moore; implicit neighbor indexing on GPU/CPU). |
| `T1_RAND_REG` | Sparse Directed Random-Regular | Uniform bounded in-degree $d \in \{8,16,32,64\}$; low clustering, short path. Serves as matched-degree random null for `T2` and `T3`. |
| `T2_SMALL_WORLD` | Watts–Strogatz Directed Small-World | Local ring neighborhood $\pm d/2$ with nonlocal rewiring probability $p \in \{0.05, 0.15, 0.30\}$; paired against `T1_RAND_REG` matched-degree null. |
| `T3_MODULAR` | Clustered / Hierarchical Modular | $M$ modules with dense intra-module connectivity ($1 - p_{\text{inter}}$) and sparse inter-module bridges ($p_{\text{inter}} \in \{0.05, 0.12, 0.25\}$). Separates *more modules* vs. *larger modules* when scaling $N$. |
| `T4_DEGREE_HET` | Bounded Degree-Heterogeneous | Truncated Pareto degree sequence ($\alpha=2.2$, capped at $k_{\max}=128$, rescaled to mean $d$) + configuration-model matched degree-sequence null. |
| `T5_RECEPTIVE` | Dynamic Receptive / Content-Gated | Bounded indexed candidate pool ($C$ candidates/node); effective connectivity dynamically gated by receptor–ligand match (separating physical candidate wiring from dynamic receptive routing; no $O(N^2)$ broadcast). |

---

## 5. Broad Candidate Law Portfolio (`F0–F8`)

Nine materially distinct computational physics families (exceeding the $\ge 6$ requirement, including two independent first-principles proposals `F7` and `F8` designed specifically to avoid EXP-0008/0009 saturation):

| Family | Core Mechanism & State Variables | Primary Scientific Role |
| :--- | :--- | :--- |
| **F0 (`F0_DIFFUSE`)** | Linear dissipative transport: $a_i' = (1-\lambda)a_i + \kappa(\bar{a}_{\mathcal{N}(i)} - a_i)$ | Passive diffusion & extinction negative control. |
| **F1 (`F1_RD_GRAPH`, `F1_RD_2D`)** | Fast autocatalytic excitation $u$ + slow inhibitory recovery $v$ over arbitrary directed CSR graph Laplacian or 2D lattice | Graph-generalized regenerative waves & reentrant cycles. |
| **F2 (`F2_EXCITABLE_AUT`)** | Graded/discrete excitable automaton with coincidence gate ($\ge k$ active neighbors + net signed drive) and refractory countdown $r$ | Event/coincidence-driven pulse propagation; supports active-frontier scheduling. |
| **F3 (`F3_OSC_PHASE_AMP`)** | Coupled nonlinear Stuart–Landau oscillators: $\dot{z}_i = (\mu + i\omega_i - |z_i|^2)z_i + K\sum w_{ij}(z_j - z_i)e^{-i\alpha}$ with heterogeneous $\omega_i$ | Metastable phase–amplitude clusters & phase-coded cue selectivity without global lock. |
| **F4 (`F4_RECEPTIVE_ATTR`)** | 4-channel state $c_i \in [0,1]^4$, dormant receptive template $\text{tpl}_i$, sensitivity $q_i$, divisive lateral competition | Dormant organization (`W2`, $a \approx 0$) awakened selectively by matching partial cues. |
| **F5 (`F5_MODULATORY`)** | Two-pathway $(a_i, r_i, m_i)$ where propagating $m_i$ alters gain, threshold, and retention. Mandatory factorial controls: `CUT_M_TO_A`, `CUT_A_TO_M`, `CLAMP_M_ZERO`, `SHUFFLE_M`, `GAIN_ONLY` | Isolates causal contribution of spatially coherent modulation vs. gain-only or shuffled marginals. |
| **F6 (`F6_PROGRAM_VM`)** | BFF/C³-inspired immutable bounded register VM ($L=12$ instructions, 8 registers, strict fuel cap, $[-4,4]$ clamping, interned program bank $\le 64$). Arms: `F6a_FROZEN_MIX`, `F6b_OUTER_EVO`, `F6c_LOCAL_REINF`, `F6d_SUPERVISED_BOOT`, plus `NO_COPY`, `UNCOND_COPY`, `YOKED_REINF`, `RANDOM_BANK` | Program-mediated propagation & reinforcement selecting for non-saturated local return transformation, not copy-rate alone. Tracks program hashes, lineage, effective ops, NOP fraction, top-share monopolization. |
| **F7 (`F7_CONSERVATIVE_CHEM`)** *(Independent Proposal 1)* | 4-species mass-conserving autocatalytic reaction–transport ($X_0$ substrate, $X_1$ catalyst, $X_2$ waste, $X_3$ structural buffer; $\sum_s X_{i,s} = 1$ invariant to $\sim 10^{-7}$) | Prevents EXP-0008/0009 saturation runaway by **physical conservation law** rather than ad-hoc clamping. |
| **F8 (`F8_PRED_RESIDUAL`)** *(Independent Proposal 2)* | Local predictor $\hat{a}_i$ driven by slow latent state $z_i$; emits precision-gated prediction residual $e_i$ only when $|d_i - \hat{a}_i| > \tau$ | Naturally yields sparse bursts & useful dormancy (`quiet_frac > 0.5`), directly addressing EXP-0009 uniform-activity saturation. |

---

## 6. Warm Initial Conditions (`W0–W5`) & Cloned Checkpoint Contrasts

Within the same `(Law, Topology, Scale)`:
- `W0_COLD`: Zero/rest baseline.
- `W1_NOISE_MATCHED`: Activity/energy-matched unstructured random noise (and spatial/phase shuffle controls).
- `W2_DORMANT_ORG`: Zero/low $a$, retained dormant structure ($q$, templates, excitability islands).
- `W3_SINGLE_REGEN`: Single localized wave packet + asymmetric refractory wake.
- `W4_MULTI_INTERACT`: Multiple (4) distinct active packets + wakes.
- `W5_NATURALLY_WARMED`: State reached after finite autonomous preparation, then **cloned into bit-identical checkpoints** for:
  - No-cue continuation (`st_nocue`),
  - Energy-matched cue A vs. cue B (`st_cueA`, `st_cueB`, interleaved hashed node subsets — no contiguous location shortcuts),
  - Energy-matched irrelevant/orthogonal cue,
  - Local causal lesion (top-active subset) vs. sham lesion (matched-count quiet subset).

---

## 7. Phenotype Descriptors, Objective Gates (`G0–G4`), and Archive

Evaluated externally by a scientific observer (never accessible to inner runtime):
- **G0 (Numerics & Regime Classification):** `NaN/Inf = 0`, bounded state/resource, classified into `{DORMANT, EXTINCTION, FIXED_POINT, OSCILLATOR, PROPAGATING_STRUCTURED, SATURATION, NOISE, LONG_TRANSIENT, NUMERIC_FAIL}`.
- **G1 (Regenerative Persistence):** Autonomous persistence under $I_{\text{ext}}=0$ over many intrinsic periods/graph diameters, verified via horizon-doubling and causal interruption.
- **G2 (Selective Information-Bearing Dynamics):** Post-stimulus cue separation (`cue_sep_l2`, frozen linear/centroid decoder fit strictly on discovery split), lingering-amplitude control, and local causal lesion $\gg$ sham lesion (`lesion_delta_l2 / sham_delta_l2`).
- **G3 (Coexistence, Awakening & Interaction):** Coexisting patterns remain separable; partial cue awakens dormant `W2` (`dormancy_awaken`); interacting packets yield reproducible downstream differences.
- **G4 (Generalization & Scale):** Unseen independent root seeds, phases, cue subsets, topology instances, and independent scaling of $(N, T)$.
- **Quality-Diversity Archive:** 4D MAP-Elites / Pareto archive over `(active_sparsity, persistence_ratio, cue_selectivity_causal, compute_cost)` so distinct viable regimes (e.g., quiet dormant-receptive vs. active propagating vs. phase-oscillatory) are preserved rather than collapsed into one scalar score.

---

## 8. Proposed Adaptive, Scale-Stratified Campaign Plan (Pending Review)

Informed directly by WP00 empirical profiling on Apple M5 Pro (18 CPU cores, 20-core Metal 4 GPU, 64 GB unified RAM; hard resident memory cap **40 GiB**, zero swap):

### Recommended Wave 1 Adaptive Campaign: **75 Minutes Wall Time** (Hard Cap: 90 min)
1. **Budget Floors (Guaranteed Minimums — No Premature Convergence):**
   - **Block 1 — Broad Screening (`N = 16k–64k`, `d = 16/32`, 20 min):** Every family (`F0–F8`) × 5 non-2D topologies (`T1–T5`) + `T0` reference × 4 warm inits (`W1–W4`), 4 independent root seeds/cell, 500–1,000 steps. Includes an **equal-budget random parameter/program sampling baseline** (15% of Block 1).
   - **Block 2 — Main Medium-Scale Discovery (`N = 64k–256k`, `d = 16/32/64`, 20 min):** Top-diverse MAP-Elites cells + mutated law/DSL/program-bank variants (e.g., `F7` bifurcation bracket $k_1 \in [1.1, 2.0]$, `F6` richer inhibitory/phase-reset motifs, `F5` factorial suites, `F4` multi-pattern `W2` awakening), 6 independent root seeds/cell, 1,000–2,000 steps.
   - **Block 3 — Protected Large-Scale Exploration (`N = 1M–4M`, `d = 16/32`, 20 min):** Explicitly reserves **>= 40% of Block 3 for candidates that were weak, dormant, or inconclusive at $N \le 64\text{k}$** (validated by our WP00 finding that `F1_RD_GRAPH` on `T2_SMALL_WORLD` transitions from `DORMANT` at `64k` to `PROPAGATING_STRUCTURED` at `1M`!). Uses Metal GPU for regular/CSR continuous kernels (`2–14×` speedup) and 18-core CPU for branchy `F6` VM kernels (`~1.16 Gvmop/s`).
   - **Block 4 — Adaptive Structural Revision & Locked Held-Out Validation (15 min):** Freeze versioned candidate laws/program banks discovered in Blocks 1–3; evaluate on strictly disjoint **held-out root seeds, unseen topology instances, unseen cue subsets, and doubled horizons** (`2× T`) with full lesion/sham & shuffle controls.
2. **Optional Wave 2 — Protected Ultra-Scale Campaign (Separate Owner Authorization Required):**
   - `N = 15,000,000` nodes (`d=16`, `240M` edges, `3.54 GiB` RSS, `69.8 step/s` Metal; or `d=32`, `480M` edges, `6.22 GiB` RSS, `34.9 step/s` Metal) for 3–5 frozen Wave 1 finalists (10,000-step lifetimes = ~2.4–4.8 min/root). Explicitly distinguishes **15M-node spatial/graph scale** from **15M interaction exposure** (already reached in `< 1s` at `N=256k`).
3. **Operational Safeguards:**
   - Single heavy job (`B=1`), hard RSS watchdog (`40 GiB`), wall-clock watchdog, atomic transactional checkpoints every 250 steps written outside repo (`$SC_ARTIFACT_ROOT/EXP-0012/<run-id>/`), compact JSON/CSV summaries (`< 1 MiB`) committed to `runs/`.
   - No early termination on temporary inactivity (only certified absorbing state or resource cap); right-censored reporting with Clopper–Pearson / Kaplan–Meier bounds across independent roots.
