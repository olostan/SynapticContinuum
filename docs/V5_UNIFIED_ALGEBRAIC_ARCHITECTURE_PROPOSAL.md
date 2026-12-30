# SynapticContinuum — Toward a Unified Developmental Architecture (V5 Scientific & Architectural Proposal)

**Status:** Exploratory Scientific & Architectural Proposal (`proposed` — **revised & calibrated by [`Exp B1–B6` Falsification Report](V5_FOUNDATIONAL_FALSIFICATION_REPORT.md)**; NOT an approved V5 implementation charter, NOT a roadmap gate promotion, and NOT an authorization for week-long hardware runs).  
**Branch:** `feat/v4-c12-self-renewing` (preserving V4 `feat/v4-dev-campaign-12` at `e581632` and `main` completely untouched).  
**Date:** 2026-12-29  
**Evidence Basis:** Historical SO-01–SO-19 experiments (`experiments/EXP-0001..0012`), V4 Campaigns 01–12 (`docs/CAMPAIGN_05..12_REPORT.md`, `docs/CAMPAIGN_12_ARCHITECTURAL_DIAGNOSIS.md`), exploratory algebraic experiments `A1–A14`, and foundational falsification suite `B1–B6` (`research/algebraic_medium/`).

> [!IMPORTANT]
> **Post-Falsification Calibrations (`Exp B1–B6`, see [`V5_FOUNDATIONAL_FALSIFICATION_REPORT.md`](V5_FOUNDATIONAL_FALSIFICATION_REPORT.md)):**
> 1. **§2.2 Symmetric decaying trace orthogonalization ($C_\perp$) is `REFUTED` (`Exp B1`):** Produced `74%` slow limit-cycle revisits, earlier stagnation (`lastT=918` vs `1193`), and `100%` contradiction suppression — **abandoned** as a developmental engine.
> 2. **§2.1/§2.4 Non-strict $\sigma_{\max}(U) \le 1.00$ is `REFUTED` (`Exp B2`):** Temporal recurrence blows up linearly at $\rho=1.00$ (`max||h||=2000`) and coupled 3-way waves fail to damp (`vel=2.490`). **Revised invariant:** strict spectral contraction $\sigma_{\max}(U) \le \rho < 1$.
> 3. **§2.1 Fixed-rank SLR single-unit collapse is `REFUTED` at depth `1..5` (`Exp B3`):** `SLR_r8` accumulates `84.95%` error on 5 skew rotations. **Revised design:** keep deep compositions **distributed across local SLR factor chains** (`DIST_SLR_CHAIN_r8`), collapsing only overlapping subspaces.
> 4. **§4 `Exp A14` microbenchmark is `CALIBRATED` by `Exp B4` (`gpu0`):** Complete-runtime exact SLR (`U+T+staging+nbrs+16×16 Gram+2-phase commit`, all buffers finite, `0` inactive bytes corrupted) runs at **`749.83 us/wave` (`1,334 waves/s`, `530.3 MB` fp32)** for `D=64, K=65,536, 5%` active and **`3,079.92 us/wave` (`325 waves/s`, `2,104.7 MB` fp32)** for `D=256, K=65,536, 5%` active (`6.7–7.2×` slower than A14's heuristic kernel).
> 5. **Global softmax sensory competition fails at $K=128$ (`Exp B5`):** Must be strictly local / sparse top-$m$ ($O(1)$-invariant in $K$).
> 6. **Undirected $U_i U_j$ composition still exhausts even with unblocked enduring basis wiring (`Exp B6`):** Sustained closed-world development requires **structurally directed local tensions** (intertwiners, factorizations/compressions, commutators, counterfactual disambiguation), not undirected products.

---

## Executive Summary

Across twelve V4 campaigns and fourteen first-principles algebraic experiments (`A1–A14`), a central structural truth has emerged: **V4 did not fail because its individual mechanisms were poorly tuned; it reached an architectural ceiling because it separated state, transformation, modulation, memory, and scheduling into distinct subsystems glued together by a finite-opportunity stepper.** When artificial heartbeats and reopening caps were removed in `V4SF v19` (`C12-REF-V19`, 2h closed on `gpu1`), the live individual executed literally `0` sweeps across `7,200` seconds — exposing scheduler/eligibility starvation rather than genuine developmental exhaustion.

Conversely, exploratory experiments `A1–A14` revealed that a **single unified algebraic primitive** — local operators $U_k(t) \in \mathcal{A}$ acting simultaneously as states, transformations, modulators, and interaction mediators — can natively exhibit unlabeled domain specialization (`A2–A3`), cross-domain analogy & conjugacy (`A1, A4`), centralizer equivalence-class uncertainty & active inquiry (`A5`), non-orthogonal projective subspace gating (`A6`), 3-way independently mediated composition (`A8, A10`), local union-compression curing fragmentation-amplification (`A10, A12v2`), continuous persistence modulation (`A12, A12v2`), bit-exact GPU-native event-driven sparsity (`A11v2`), and scalable factored `64D`/`256D` execution (`A14`).

Yet `Exp A13` (`3,000` closed steps, `K=48`) exposed the **exact remaining barrier to week-long developmental viability**: even with continuous persistence and baton-passing turnover, **91% of distinct algebraic classes appeared in Epoch 1 (`15.1` of `16.7`)**, followed by `1,183` memoryless dissolutions and only sparse tail novelty (`E2..E6 = [0.9, 0.2, 0.2, 0.2, 0.1]`), with `0/16` seeds hitting the Order-3 target. Diagnosis of A13 reveals three self-imposed architectural walls:
1. Durable operators were frozen during silence (`eff_eta = 0`), preventing closed-world discoveries from reshaping enduring organization.
2. Transient persistence was capped below the durable threshold (`0.68 < 0.70`), preventing internally validated abstractions from becoming durable stepping stones.
3. Dissolved transient units were memorylessly randomized, erasing all trace of prior exploration and causing repetitive re-derivation of shallow products.

This proposal argues for a **next-generation unified developmental medium (candidate V5)** built around **three tightly coupled mathematical foundations** rather than an accumulation of compensatory V4 mechanisms:
1. **Factored Reflexive Algebra ($\mathcal{A}_{D,r}$):** Every unit is a **Scalar-plus-Low-Rank (SLR)** operator $U_k = s_k I + L_k R_k^\top \in \mathbb{R}^{D \times D}$ ($D \in \{64, 256\}$, $r = 8$) under exact spectral/contractive bounds — unifying state, transformation, projective gating, and 3-way mediation at `16×` lower memory and `64×–512×` lower composition cost than dense $D \times D$ matrices.
2. **Interaction-Induced Trace & Metric Plasticity:** Instead of separate habituation, fatigue, excitability, persistence, and reinforcement subsystems, every unit carries a single slow **activity-silent trace operator** $T_k(t) \in \mathcal{A}_{D,r}$ ($\tau_T \dot{T}_k = p_k U_k - T_k$) and continuous **inertial stiffness** $\kappa_k(t) \in [0, 1]$. Orthogonalizing local driving forces against $T_k$ unifies habituation, fatigue, selective novelty sensitivity, and passive time-recovery; endogenous epistemic coherence (compression, conjugacy resolution, counterfactual disambiguation) continuously elevates $\kappa_k$ *during silence* so transient discoveries genuinely reorganize enduring structure without catastrophic erasure.
3. **Device-Resident GPU-Native Event Physics:** Bounded degree-$m$ local neighborhoods (`m = 4..8`), two-phase active-only scatter commits (bit-exact preservation of inactive units), and device-side `atomicCAS`/`atomicAdd` event queues — separating passive physical-time awareness (`<= 1 Hz`) from hardware-speed endogenous cascades, with measured `gpu0` capacity to host **`K = 65,536` to `1,000,000` units at `D = 64..256, r = 8`** on our existing local hardware (`RTX 3080 Ti 12 GiB` / `RTX 5060 Ti 16 GiB`).

---

## 1. Reconsidering V1–V4 & A1–A14 as a Whole

### 1.1 What V4 Actually Proved — and Where Its Architecture Broke Down

Across SO-01–SO-19 and V4 Campaigns 01–12, the project established real, durable scientific assets that must **not** be lost:
- **Epistemic hygiene (`PR #91`, `I50`, `C05–C12`):** Strict separation of observed world evidence (`is_observed = 1`) from endogenous hypotheses (`is_observed = 0`), prospective commitment receipts, fallible replaceable organs, and read-only observer APIs (`--probe-readonly`, `I122`).
- **GPU-native SoA & locality discipline (`SO-19`, `V4 Baseline`):** Producer-owned SoA slabs, batch-level read leases, and sparse active updates (`7,700×` vs dense in `SO-19`).
- **Genuine developmental phenomena:** Non-cloning catalytic coupling (`I120`), associative competition (`I121`), redundancy-aware retention (`I131v2`), activity-silent traces (`SO-16`, `A1–A3`), and the crucial negative result of `C12-REF-V19` (`sw = 0` over 2h closed once heartbeats were removed).

However, V4 also exposed **four structural assumptions that should be abandoned** rather than patched:

| Inherited V4 Assumption | Observed Failure Mode | V5 Architectural Replacement |
|---|---|---|
| **Fixed separation of states (`256D` vectors), predictors (ridge maps), and modulators (`SignificanceField`, `ReflectiveInterestField`, `I120..I128`)** | Every new capability (analogy, reflection, tension, retention, catalysis) required a new dedicated subsystem, parameter table, and cross-module bridge; mechanisms fought over fixed slots and scheduler priority. | **Single algebraic primitive $U_k \in \mathcal{A}_{D,r}$:** state, transformation, projective gate, and interaction mediator are functional roles of the *same* local object. |
| **Global / pool-level tick scheduler (`has_lawful_internal_work()`, 1-draw-per-tick stepper, periodic metabolic heartbeats)** | Removing artificial heartbeats caused immediate scheduler starvation (`C12-REF-V19`: `0` sweeps in `7,200s`), while keeping heartbeats coupled developmental physics to wall-clock cadence (`Wave 6C`). | **Local residual-triggered event physics (`A11v2`):** computation occurs strictly when local state/coherence mismatch exceeds threshold; physical time (`<= 1 Hz` passive) modulates slow decay/recovery constants, never scheduling work. |
| **Fixed-order / fixed-slot categorical memory (`RelChangeNode[32]`, `V4SF` bank, separate proposal vs durable pools)** | Fixed buffers saturated (`UNCONDITIONAL_DURABLE` in `A10`/`A13`: `47.5/48` slots flooded, `E2..E6 = 0.0`); depth-decay caps (`0.85^depth`) imposed artificial recursion limits. | **Continuous inertial stiffness $\kappa_k(t) \in [0, 1]$ + depth-unbounded epistemic fidelity $v_k$:** transient thoughts and enduring organization occupy one continuum with continuous consolidation and dissolution. |
| **Vector-difference "relations" (`proto_j - proto_k`, scalar novelty/tension counters)** | Slot-order differences measured geometric contrast rather than directed functional transformations (`CURRENT_STATE.md §4.2`); scalar novelty counters rewarded chatter/gliders (`C12` `I126`). | **Directed non-commuting operators & equivalence classes (`A1, A5, A6`):** relations are transformations $U_a U_b \neq U_b U_a$, analogies are intertwiners $C U_a \approx U_b C$, and ambiguity is a literal equivalence class $C \cdot \text{Cent}(A) / \{\pm I\}$. |

### 1.2 Functional Capabilities Mapped to Unified Primitives (Not a Mechanical 1:1 Port)

Rather than porting V4 subsystems, we classify the underlying **functional properties** by whether they emerge natively from the algebraic medium, require a distinct mathematical ingredient, or remain open:

| Functional Property | Status in Unified Algebraic Medium | Mathematical Realization |
|---|---|---|
| **Experience acquisition & unlabeled domain separation** | **Native** (`reproduced`, `A2–A3, A6, A10`) | Competitive responsibility $w_k(x, y) \propto \exp(-\beta \|y - U_k x\|^2)$ on local neighborhoods; winner-take-all OOF epistemic gain elevates $\kappa_k \to 1$. |
| **Overlapping contexts & subspace gating** | **Native** (`reproduced`, `A6, A10`) | Non-orthogonal / idempotent projective operators ($P^2 = P$, $\sigma \in \{0, 1\}$) under exact soft spectral cap ($\sigma_{\max} \le 1$) naturally gate subspaces without a separate attention/gate module (`18×` lower MSE than `ORTH_ONLY` in `A6`). |
| **Analogy, structural transfer & higher-order composition** | **Native** (`reproduced`, `A1, A4, A5, A10, A12v2`) | Order-free local composition $U_a U_b$ and 3-way independently mediated composition $U_a U_c U_b$, plus intertwiner/conjugacy operators $C U_a \approx U_b C$. |
| **Ambiguity, counterfactuals & native inquiry** | **Native** (`partial`, `A5`) | Non-trivial centralizer equivalence classes $C \cdot \text{Cent}(A)/\{\pm I\}$ hold multiple admissible transformations simultaneously; max-disagreement across the ensemble identifies the most informative next observation (`A5`) — *extending this to autonomous organ-request triggers remains to be integrated*. |
| **Compression & anti-fragmentation** | **Native** (`reproduced`, `A10, A12v2`) | Strictly local neighbor union-consolidation (`U_p, U_nb -> U_comp` accepted iff held-out residual $\le 1.25\times$ separate), curing `A8`'s Fragmentation-Amplification Cascade (`FLAT_SINGLE FP: 0.625 -> 0.000` with zero global loops in `A12v2`). |
| **Habituation, fatigue, persistence, excitability & metaplasticity** | **Requires unifying principle** (`proposed`, §2.2) | Single slow activity-silent trace operator $T_k(t) \in \mathcal{A}_{D,r}$ + orthogonalized driving force $C_\perp$ + continuous inertial stiffness $\kappa_k(t)$ — **replaces 6 ad-hoc V4/A13 mechanisms with one dynamical pair**. |
| **Temporality & non-Markovian sequence dynamics** | **Requires distinct ingredient** (`proposed`, §2.4) | Static pairwise transitions $(x_t, x_{t+1})$ do not by themselves capture multi-step temporal order or delayed dependencies. Requires **recurrent state-operator coupling** ($h_{t+1} = U_{k(t)} h_t + B x_t$ where $h_t$ lives in the same $\mathbb{R}^D$ space!) and **multi-timescale trace spectra** ($\tau_T$ spanning seconds to days). |
| **Epistemic provenance & world/self boundary** | **Requires invariant contract** (`reproduced` in V4, must be preserved) | Algebraic dynamics alone cannot distinguish external observation from internal derivation. Every unit carries minimal immutable provenance metadata `(source_mask, empirical_oof_gain, epistemic_validity)` so internal synthesis never impersonates observed world truth. |

---

## 2. The Mathematical Core of the Unified Algebraic Medium

### 2.1 Representation: Factored Scalar-plus-Low-Rank (SLR) Algebra $\mathcal{A}_{D,r}$

A dense $D \times D$ matrix is tractable at $D = 6$ (`36` floats) or $D = 8$ (`64` floats), but collapses at V4's experiential dimensions ($D = 64$: `4,096` floats / `16 KB`; $D = 256$: `65,536` floats / `256 KB`, $O(D^3) = 1.68\times 10^7$ FLOPs per multiply).

We propose representing every algebraic unit $k$ in $\mathbb{R}^D$ ($D \in \{64, 256\}$) as a **Scalar-plus-Low-Rank (SLR)** operator of rank $r \ll D$ (typically $r = 8$):
$$U_k = s_k I_D + L_k R_k^\top, \qquad s_k \in [-1, 1], \quad L_k, R_k \in \mathbb{R}^{D \times r}$$

**Why SLR is mathematically superior to pure low-rank ($L R^\top$) or block-diagonal alone:**
1. **Expressive completeness for local transformations:**
   - **Full-rank orthogonal subspace rotations & Householder reflections** ($s_k = 1$, $L_k R_k^\top = Q_r (\Omega_r - I_r) Q_r^\top$): acts as an exact isometry on the entire $D$-dimensional space while rotating an $r$-dimensional active subspace! (Pure low-rank $L R^\top$ cannot even represent the identity $I_D$ or a full-rank rotation!)
   - **Rank-$r$ projective gates** ($s_k = 0$, $L_k = R_k = Q_r \Rightarrow P_r^2 = P_r$): exact subspace selection (`A6`).
   - **Complement / inhibitory projectors** ($s_k = 1$, $L_k = -Q_r, R_k = Q_r \Rightarrow I_D - P_r$): exact subspace suppression!
   - **Contractive dampeners** ($s_k \in (0, 1)$): guaranteed passive stability (`A11v2`).
2. **Exact algebraic closure up to $2r \to r$ SVD re-compression:**
   The product of two SLR operators is:
   $$U_a U_b = (s_a s_b) I_D + \begin{bmatrix} L_a & L_b \end{bmatrix} \begin{pmatrix} s_b I_r & R_a^\top L_b \\ 0 & s_a I_r \end{pmatrix} \begin{bmatrix} R_a^\top \\ R_b^\top \end{bmatrix}$$
   The overlap core $C_{ab} = R_a^\top L_b$ is strictly **$r \times r$ ($8 \times 8$)** — independent of $D$! Re-compressing the rank-$2r$ product back to rank $r$ requires only thin QR + a tiny $16 \times 16$ SVD in $O(D r^2 + r^3)$ instead of $O(D^3)$ (**`64×` cheaper at $D=64$, `512×` cheaper at $D=256$**).
3. **Exact spectral norm stability in $O(D r^2 + r^3)$:**
   Because $U_k$ differs from $s_k I_D$ only on $\text{span}(L_k, R_k)$ (dimension $\le 2r$), its exact largest singular value $\sigma_{\max}(U_k)$ is determined by a **$2r \times 2r$ ($16 \times 16$) reduced matrix**, avoiding $D \times D$ Jacobi sweeps while preserving `A6`/`A8`'s exact soft spectral cap ($\sigma_{\max} \le 1$).

*(Honest mathematical limit of SLR: a single rank-$r$ SLR unit cannot represent a dense Haar-random orthogonal matrix acting simultaneously across all $D=256$ coordinates; full-space mixing requires composing multiple SLR units across a local neighborhood — which is actually a feature for compositional locality, just as Givens/Householder factors generate $O(D)$!)*

### 2.2 The Unifying Dynamical Principle: Interaction-Induced Trace & Metric Plasticity

To resolve `Exp A13`'s three structural walls (frozen durables in silence, capped transient persistence, and memoryless random resets) **without** adding separate habituation, fatigue, or curiosity modules, each unit $k$ carries:
- Its active algebraic operator $U_k(t) \in \mathcal{A}_{D,r}$,
- A single **slow activity-silent trace operator** $T_k(t) \in \mathcal{A}_{D,r}$ (same SLR representation!),
- A continuous **inertial stiffness** $\kappa_k(t) \in [0, 1]$ (replacing the binary durable/transient split), and
- A continuous **activation / persistence amplitude** $p_k(t) \in [0, 1]$.

These co-evolve under **four tightly coupled local equations** on bounded neighborhood $\mathcal{N}(k)$ (`deg = 4..8`):

1. **Activity-Silent Trace Dynamics (Memory of Recent Interactions):**
   $$\tau_T(k) \frac{d T_k}{d t} = p_k(t) U_k(t) - T_k(t)$$
   where $\tau_T(k)$ is heterogeneous across units (spanning seconds to hours of real physical time via passive `<= 1 Hz` clock ticks). When a transient thought fades ($p_k \to 0$), $T_k$ retains its slow activity-silent imprint — **zero memoryless random reset**.

2. **Trace-Orthogonalized Local Driving Force (Unifying Habituation, Fatigue, Selective Novelty & Passive Recovery):**
   For any candidate local composition $C \in \{U_a U_b, U_a U_c U_b : a, b, c \in \mathcal{N}(k)\}$ (or world prediction residual), its effective driving force at unit $k$ is projected **orthogonally to $k$'s own trace $T_k$**:
   $$C_\perp(k) = C - \frac{\langle C, T_k \rangle_F}{\|T_k\|_F^2 + \epsilon} T_k$$
   Look at what emerges automatically from this **single projection**:
   - **Habituation & Refractory Fatigue:** Re-deriving a recently held operator ($C \parallel T_k$) yields $C_\perp \approx 0$ — the unit cannot get stuck recycling `A * B`.
   - **Selective Sensitivity to Genuine Novelty:** An unexplored direction ($C \perp T_k$) experiences full driving force $C_\perp = C$ even while $k$ is habituated to previous products.
   - **Passive Physical-Time Recovery:** During quiet rest ($p_k \approx 0$), $T_k(t) \to 0$ passively with elapsed real time, restoring full excitability without any clock ever instructing the unit to act.
   - **Honest Closure on Finite Worlds:** If every local composition lies in the span of existing durable units (e.g., `FLAT_SINGLE`), no candidate has residual energy above threshold; $C_\perp \to 0$ and the medium settles to **genuine quiet**.

3. **Continuous Inertial Stiffness & Endogenous Consolidation (Transient Thinking Transforming Enduring Organization):**
   Unit $k$'s update susceptibility is $\eta_{\text{eff}}(k) = \eta_0 (1 - \kappa_k(t)) + \eta_{\min} \kappa_k(t)$ (with $\eta_{\min} \ll \eta_0$, small but **non-zero**, so enduring units can slowly co-adapt to newly discovered abstractions without catastrophic forgetting!).
   Crucially, **$\kappa_k(t)$ is NOT capped below durable during silence**. It rises continuously via **three local coherence pathways** (generalizing Frey & Morris synaptic tagging and capture):
   - **Empirical compression gain** (during open experience): explaining held-out world transitions not already covered by neighbors (`A10/A12`).
   - **Endogenous structural compression** (during closed silence!): if transient unit $U_k$ compresses two enduring neighbors ($U_a, U_b$) or resolves an active cross-unit **intertwiner / conjugacy residual** ($\|U_k U_a - U_b U_k\|_F \ll \|U_a - U_b\|_F$), $\kappa_k$ rises smoothly into the enduring regime — allowing **closed-world discoveries to become permanent stepping stones for higher-order waves**!
   - **Reciprocal catalytic baton-passing** (`A12v2`): while a low-inertia neighbor actively converges onto a product involving $U_k$, $p_k$ is locally sustained (working memory), then released once handoff completes.

4. **Reciprocal Metric Warping (Interactions Changing the Laws of Subsequent Interactions):**
   Because $T_k$ and $U_k$ live in the same SLR algebra, the symmetric subspace projector of a neighborhood's consolidated units ($M_{\mathcal{N}} = I + \alpha \sum_{j \in \mathcal{N}} \kappa_j U_j U_j^\top$, spectrally capped) acts as an **evolving local interaction metric** $U_a M_{\mathcal{N}} U_b$ — generalizing `Exp A7`'s self-modifying interaction law without a dedicated external parameter! Acquired organization literally warps which subspaces couple strongly in future interactions.

### 2.3 Epistemic Provenance & Defeasibility Contract

To preserve V4's hard-won epistemic hygiene inside a unified algebra:
- Every unit carries a compact 3-field provenance header (never part of the algebraic matrix $U_k$, strictly read/updated by local grounding rules):
  - `emp_gain` $\in [0, 1]$: held-out empirical variance explained on actual world observations (zero for purely endogenous units until empirically confirmed).
  - `v_epist` $\in [0, 1]$: depth-unbounded fidelity validity (`min(parent_v) * (1 - alg_err)`, `A12`), tracking algebraic precision without penalizing depth.
  - `is_world_grounded` $\in \{0, 1\}$: distinguishes direct empirical laws from internally synthesized hypotheses/counterfactuals.
- **Anti-hallucination invariant:** Endogenous consolidation during silence can elevate $\kappa_k$ (making an internal abstraction/intertwiner durable and reusable as a hypothesis), **but can NEVER set `is_world_grounded = 1`** without prospective empirical confirmation (`I50`).

### 2.4 Temporality & Multi-Step Dynamics (What Static Pairwise Maps Miss)

`A1–A13` operated on instantaneous transitions $(x, y = A x)$. A week-long individual experiencing continuous worlds needs **temporal statefulness**:
- In $\mathcal{A}_{D,r}$, temporal state is simply a **local circulating state vector** $h_k(t) \in \mathbb{R}^D$ updated by the same SLR operators: $h_k(t+1) = U_k h_k(t) + x_{\text{local}}(t)$.
- Because $\sigma_{\max}(U_k) \le 1$, $h_k(t)$ is **input-to-state stable (ISS)** — it can never explode over weeks of continuous operation!
- Orthogonal SLR operators ($s_k = 1$) preserve temporal memory over long horizons (analogous to unitary/orthogonal RNNs & HiPPO/S4 state-space models), while projective SLR operators ($s_k = 0$) selectively reset/gate context subspaces, and contractive operators ($s_k < 1$) implement natural exponential forgetting!

---

## 3. Developmental Viability Over Weeks & Months

### 3.1 Taxonomy of Stagnation & Failure Classes

Across V4 Campaigns 01–12 and `A1–A13`, we observed **seven distinct failure classes** that must be diagnosed separately rather than lumped into "low activity":

| Failure Class | Empirical Signature (Observed In) | Root Cause | Structural Remedy in V5 |
|---|---|---|---|
| **1. Scheduler / Eligibility Starvation** | `sw = 0` despite untapped archive (`C12-REF-V19`) | Global stepper / finite reopening cap blocks access to live opportunities. | Device-native residual event queue (`A11v2`); zero global steppers or reopening caps. |
| **2. Capacity Flooding Freeze** | `dur -> K`, `E2..E6 = 0.0` (`A10`, `A13` `UNCONDITIONAL_DURABLE`) | Unconditional durable admission fills all slots with shallow Wave-2 products. | Continuous inertia $\kappa_k(t)$ + selective endogenous/empirical consolidation + transient dissolution. |
| **3. Re-Exploration Drag (Memoryless Cycling)** | High dissolutions (`1,183`), `91%` novelty in `E1`, heavy-tailed decay (`A13`) | Random reset on dissolution erases exploration history; durables frozen in silence. | Activity-silent trace orthogonalization ($C_\perp$ against $T_k$) + non-zero closed-world consolidation of compressions/intertwiners. |
| **4. Fragmentation-Amplification Cascade** | 1 law splits into `2.08` fragments amplified to `5.25–10.0` units (`A8`, `A10`) | Reflexive composition multiplies partial-subspace fragments faster than merging. | Strictly local union-consolidation compression + durable 1-hop rewiring (`A12v2`: `FLAT_SINGLE FP = 0.000`). |
| **5. Sterile Recurrence / Gliders** | High sweep/event rate, periodic RQA (`DET -> 1`), zero functional gain (`C12` `I126`, `A11v2` unstable $U=I$ wave) | Undamped limit cycles or Jacobian $> 1$ local instability. | Exact spectral cap $\sigma_{\max} \le 1$, contractive passive damping, and trace orthogonalization ($C_\perp \to 0$ on repeating cycles). |
| **6. Catastrophic History Erasure** | Distant-era retention collapses under ongoing activity (`C12` `Wave 6D`) | High uniform plasticity overwrites old anchors to make room for new chatter. | Continuous inertial protection ($\eta_{\min} \ll \eta_0$ for high-$\kappa_k$ units) + local union-compression preserving held-out coverage. |
| **7. Numerical Collapse / Vanishing Rank** | Rank `3.00 -> 1.36` on non-commuting projectors `(P1*P2)^5` (`A6`) | Repeated non-commuting projections contract singular values toward 0. | Explicit `mat_norm` / rank floor on candidate admission + SLR scalar-identity component ($s_k I$) preserving full-rank background! |

### 3.2 Distinguishing Viable Quiet from Failure (Strictly Observer-Only Diagnostics)

We must never equate "low compute" with success, nor "high activity" with development. An **observer-only** diagnostic suite (strictly zero feedback into the individual, generalizing `I122` and `v4_rqa_viability.py`) distinguishes five states:
1. **Viable Active Development:** Non-zero native event cascades producing (a) new distinct algebraic classes (`|cos| < 0.85`), (b) rising or sustained held-out functional transfer on independent read-only probes, and (c) preserved distant-era retention.
2. **Viable Quiet (Earned Closure):** Event rate $\to 0$, **AND** offline read-only audit confirms that no local neighbor pair/triple in the current graph has an unrepresented high-coherence compression, conjugacy, or predictive gain above threshold (e.g., `FINITE_ABELIAN_FLAT` after discovering $A$).
3. **Inaccessible Opportunities (Hidden Starvation):** Event rate $\to 0$, **BUT** offline read-only audit detects unexploited high-gain local compositions or unmerged fragments blocked by graph topology or stiffness thresholds — **triggers architectural diagnosis, NEVER external stimulation!**
4. **Sterile Recurrence / Chatter:** Sustained event rate $> 0$, **BUT** `new_distinct_classes / events -> 0` and RQA determinism `DET -> 1` with zero functional probe improvement.
5. **Developmental Exhaustion / Collapse:** Persistent zero functional progress across prolonged open or closed horizons with either rank collapse or distant-era retention loss.

### 3.3 Why a Week-Long Lifetime Can Remain Viable (And Its Honest Mathematical Bounds)

Can a **strictly closed** finite-memory system develop *indefinitely* forever? **Honest mathematical answer: No — a finite-state system in a finite precision space is ultimately bounded by Poincaré recurrence / finite covering number.**
However, there is a vast chasm between exhausting in **10 seconds** (`A13` Epoch 1) and sustaining meaningful endogenous reorganization across **days to weeks**:
- With `K = 65,536` SLR units in `D = 256, r = 8` and heterogeneous trace timescales $\tau_T \in [10\text{ s}, 24\text{ h}]$, a non-abelian experiential history (e.g., hundreds of multi-modal/multi-domain operators acquired during open interaction) spans an astronomically large compositional and relational space (intertwiners, cross-domain analogies, subspace factorizations, counterfactual equivalence classes, and hierarchical compressions).
- **What actually sustains multi-day closed development** is **recursive basis transformation**: when Wave $n$ discovers a cross-domain intertwiner $C$ or higher-order compression $U^*$ and elevates its inertia $\kappa \to 1$ during silence, $U^*$ enters the enduring neighborhood and **changes the set of locally accessible Wave $n+1$ compositions** — rather than exhausting a static Wave-1 generator set.
- **Empirical time-to-stagnation ($\tau_{\text{stag}}$):** We should explicitly measure and report $\tau_{\text{stag}}$ (time until rolling new-class discovery and functional probe improvement fall below threshold) as a function of $(K, D, r, \text{world richness}, \tau_T)$ on progressive timescales (`minutes -> hours -> 24h`) **before** authorizing any 7-day run.

---

## 4. Computational & Memory Scaling Architecture (64D / 256D to $10^6$ Units)

### 4.1 Measured Hardware Grounding (`Exp A11v2` & `Exp A14` on `x299` RTX 3080 Ti)

All scaling estimates below are anchored directly to **measured CUDA runs** on our local `x299` `cuda:0` (RTX 3080 Ti, `11.65 GiB` VRAM, `6 MiB` L2, `80` SMs), alongside `SO-19` and `C07` measurements on `cuda:1` (RTX 5060 Ti, `15.53 GiB` VRAM, `32 MiB` L2, `180 W`):

| Experiment / Kernel (Measured on `gpu0` RTX 3080 Ti) | Shape | Active Units | State VRAM (fp32) | Measured Kernel Time | Throughput | Notes |
|---|---|---:|---:|---:|---:|---|
| **`Exp A11v2`** (Native event queue + 2-phase bit-exact commit, 3-way $U_a U_c U_b$) | `K=4,096, d=8` (dense) | `12 -> 27 -> 0` (native) | `1.1 MB` | **`22.27 us/round`** (`1.38 ms` / 62 rounds) | `44.9k rounds/s` | `99.47%` work avoided; **`0` inactive bytes corrupted** |
| **`Exp A14`** (Factored SLR $s I + L R^\top$ composition) | `K=4,096, D=64, r=8` | `4,096` (`100%`) / `204` (`5%`) | `16.0 MB` | `87.39 us` / **`7.88 us`** | `11.4k` / **`126.9k steps/s`** | `finite=true`; `4×` smaller than dense `64×64` |
| **`Exp A14`** (Factored SLR) | `K=16,384, D=64, r=8` | `16,384` (`100%`) / `819` (`5%`) | `64.1 MB` | `339.45 us` / **`34.01 us`** | `2.9k` / **`29.4k steps/s`** | `finite=true` |
| **`Exp A14`** (Factored SLR) | `K=65,536, D=64, r=8` | `65,536` (`100%`) / `3,276` (`5%`) | **`256.2 MB`** | `1,251 us` / **`104.76 us`** | `799` / **`9,546 steps/s`** | `finite=true` |
| **`Exp A14`** (Factored SLR) | `K=16,384, D=256, r=8` | `16,384` (`100%`) / `819` (`5%`) | `256.1 MB` | `1,674 us` / **`160.47 us`** | `597` / **`6,232 steps/s`** | `16×` smaller than dense `256×256` (`4.0 GiB`) |
| **`Exp A14`** (Factored SLR) | `K=65,536, D=256, r=8` | `65,536` (`100%`) / `3,276` (`5%`) | **`1,024.2 MB`** | `6,324 us` / **`460.98 us`** | `158` / **`2,169 steps/s`** | Fits easily on RTX 3080 Ti & 5060 Ti (`16×` vs `16 GiB` dense!) |

**Honest End-to-End Derating (`3×–6×`):** `Exp A14` measures the core SLR composition kernel only. A full end-to-end V5 event wave adds: (1) 2-phase active-only commit + device event queue (`~15–20 us` floor from `A11v2`), (2) exact $2r \times 2r$ spectral cap / QR-SVD rank re-compression on active units, (3) slow trace $T_k$ update + orthogonalization, and (4) local OOF/compression verification on newly converged candidates. Applying a conservative **`5×` end-to-end derating** to `A14`'s `5%`-active numbers still yields:
- **`K = 65,536, D = 64, r = 8` (`5%` active = `3,276` units):** `~525 us/wave` $\approx$ **`~1,900` full end-to-end event waves/sec**.
- **`K = 65,536, D = 256, r = 8` (`5%` active = `3,276` units):** `~2.3 ms/wave` $\approx$ **`~430` full end-to-end event waves/sec**.

### 4.2 Population, Memory & Hardware Budget Table (`K = 10^3` to `10^6`)

Each V5 SLR unit stores: active operator $U_k$ (`1 + 2Dr` values), activity-silent trace $T_k$ (`1 + 2Dr` values), `deg=8` neighbor indices (`32 B`), scalars `(p_k, kappa_k, v_epist, eta_k, tau_T, provenance)` (`32 B`). Total per unit:
- **`D = 64, r = 8`:** `8.26 KB` (fp32) / **`4.16 KB`** (fp16/bf16 operators + fp32 scalars).
- **`D = 256, r = 8`:** `32.83 KB` (fp32) / **`16.45 KB`** (fp16/bf16 operators + fp32 scalars).

| Regime | Population $K$ | Dim / Rank | Precision | Total Device VRAM ($U_k + T_k$ + graph) | Concurrent Active (`1–5%`) | Est. End-to-End Wave Rate (RTX 3080 Ti / 5060 Ti) | Target Local Host |
|---|---:|---|---|---:|---:|---|---|
| **Math Lab** | `1,024` | `D=64, r=8` | fp32 | `8.5 MB` | `10–50` | `>20,000 waves/s` (CPU/Metal competitive) | **M5 Pro** (CPU / Metal) |
| **Reference Candidate (64D)** | `65,536` | `D=64, r=8` | fp32 | **`541 MB`** | `650–3,276` | **`~1,900–6,000 waves/s`** | **RTX 5060 Ti** (`180 W`, `32 MiB` L2!) |
| **Reference Candidate (256D)** | `65,536` | `D=256, r=8` | fp16+fp32 | **`1.08 GiB`** | `650–3,276` | **`~430–1,800 waves/s`** | **RTX 5060 Ti** or **RTX 3080 Ti** |
| **Large Individual (256D)** | `262,144` | `D=256, r=8` | fp16+fp32 | **`4.31 GiB`** | `2,600–13,100` | **`~110–450 waves/s`** | **RTX 5060 Ti 16 GiB** (`15.53 GiB` usable) |
| **Million-Unit Horizon** | `1,048,576` | `D=64, r=8` | fp16+fp32 | **`4.36 GiB`** | `10k–52k` | **`~120–500 waves/s`** | **RTX 5060 Ti 16 GiB** (single GPU!) |
| **Million-Unit 256D** | `1,048,576` | `D=256, r=8` | fp16+fp32 | **`17.25 GiB`** | `10k–52k` | Requires dual-GPU or M5 Pro 64 GiB unified | **M5 Pro 64 GiB** (Metal) or `x299` 2-GPU |

### 4.3 What Would a 7-Day Physical Lifetime Cost?

- **Compute & Energy (`RTX 5060 Ti` `180 W` cap on `x299`):**
  - At `K = 65,536, D = 256, r = 8` (`1.08 GiB` VRAM), with sparse native activity (`0.1%–5%` active during bursts, `0%` during viable quiet), average GPU power is roughly **`35–90 W`** (system total `~100–180 W`), or **`~17–30 kWh` over 7 days** (`604,800` seconds).
  - If the individual averages even `50` endogenous waves/sec during active bursts (`10%` duty cycle), it executes **`~3 × 10^6` native local developmental waves** over 7 days — **without** any external clock forcing work!
- **Bounded Memory & Disk Telemetry Over 7 Days:**
  - **Device VRAM is strictly O(K) constant** — it does NOT grow with elapsed time! Experience accumulates by **transforming and compressing** into enduring SLR operators (`kappa_k -> 1`) and local union-consolidation (`A10/A12v2`), while unused transient thoughts dissolve into activity-silent traces $T_k$ and free their slots.
  - **Checkpoints & Telemetry:** One full checkpoint of `K = 65,536, D = 256, r = 8` (fp16) is `~1.08 GiB` raw (`~500–700 MB` zstd/gzip). Saving rolling checkpoints every 6 hours (`28` checkpoints over 7 days, keeping e.g. `8` milestone snapshots) costs `~4–6 GiB` disk; compressed RAM-first telemetry (`SO-19` `vivarium_v2` rate of `~33 MB/h`) costs `~5.5 GiB` over 7 days.
- **Scalability Invariants Preserved:**
  - Strictly $O(1)$ bounded local neighborhoods (`deg = 4..8`), zero global cognitive synchronization, 100% device-resident state, bit-exact inactive preservation (`A11v2`), and passive physical-time awareness `<= 1 Hz`.

---

## 5. The Living Reference Individual & Passive Observatory Protocol

### 5.1 Strict Separation of Closed Life vs. Autonomously Open Life

We must maintain **two non-overlapping scientific regimes** for any long-lived reference individual:
1. **Closed Reference Life:** After a defined, logged childhood experiential curriculum, all external sensory streams are sealed. Physical time passes passively (`<= 1 Hz` clock scalar only). Any continued structural development, retrospective reinterpretation, or quiet closure is 100% endogenous.
2. **Autonomously Open Reference Life:** Available world/organ channels exist passively, **but never push unrequested stimuli to rescue stagnation**. The individual may initiate native inquiry **only** when its own internal equivalence-class disagreement (`A5`) or epistemic tension crosses a local initiative threshold — and every organ interaction is logged with full provenance (`I50`).

### 5.2 Passive Observatory & Zero-Mutation Developmental Probes

The Vivarium observatory **never** stimulates, resets, or adjusts developmental laws:
- **Zero-Mutation Read-Only Probes (`--probe-readonly`, `Wave 7B`):** Periodically snapshot device state (or fork an isolated read-only copy on a separate stream/host) to run an **independent functional probe battery** without mutating a single bit of the living individual:
  1. *Distant-Era Retention Probe:* Does the individual still predict childhood Era-1/Era-2 transformations without catastrophic erasure?
  2. *Unseen Compositional & Intertwiner Probe:* Can the individual autonomously deploy (1-cue, zero-oracle) on held-out Order-2/Order-3 and cross-domain transfer tasks?
  3. *Equivalence-Class Calibration Probe:* Does internal counterfactual variance correlate with true epistemic uncertainty?
  4. *Hidden-Opportunity Audit (Offline Only):* Are there unexploited local compressions/compositions in the frozen snapshot? (Distinguishes **Viable Quiet** from **Inaccessible Opportunities**!)
- **Crash-Safe Checkpoint Continuity Without Rejuvenation:**
  - Every checkpoint persists the **complete dynamical state**: `(U_k, T_k, p_k, kappa_k, v_epist, emp_gain, is_world_grounded, nbrs, rng_state, elapsed_physical_time)`.
  - Restarting after a power/hardware interruption restores exact `T_k` and `kappa_k` — **explicitly forbidding** trace resets or persistence boosts that would artificially rejuvenate a stagnating individual.
- **Explicit Termination Criteria (Non-Rescuing):**
  - Terminate and preserve full forensic evidence if: (a) numerical NaN/Inf or rank collapse occurs; (b) distant-era retention drops below sealed floor; (c) sterile recurrence (`DET > 0.98`, `0` new distinct classes across `N` consecutive windows); or (d) prolonged stagnation with offline audit confirming inaccessible opportunities or exhaustion.

### 5.3 Progressive Validation Ladder (Before Any Week-Long Run)

Accelerated mathematical experiments are **never** equated to elapsed physical lifetimes. Progression requires clearing four sequential gates:
1. **Stage 0 — Mathematical Falsification Labs (M5 Pro, seconds–minutes):** Falsify the unified trace-orthogonalization + closed-world consolidation law (§2.2) on `K=48..256, D=6..64` against `NON_ABELIAN_RICH`, `FINITE_ABELIAN_FLAT`, and `NOISY_TV_NULL` (must eliminate A13's 91%-in-E1 cliff AND achieve closed-world enduring consolidation without corrupting null controls).
2. **Stage 1 — End-to-End SLR + Native Event Integration (`gpu0`, 10–30 minutes):** Integrate factored `D=64/256, r=8` SLR operators with `A11v2`'s bit-exact native event queue and exact $2r \times 2r$ spectral cap; verify cadence invariance (`1.0 Hz` vs `0.05 Hz` passive clock) and crash-restart equivalence (bit-identical trajectory across restart!).
3. **Stage 2 — Medium-Horizon Stress Runs (`gpu1` RTX 5060 Ti, 4h → 24h):** Run `K=16,384..65,536` under both Closed and Autonomously Open conditions; measure empirical $\tau_{\text{stag}}$, distant-era retention, and read-only functional probe growth.
4. **Stage 3 — Authorized 7-Day Living Reference Individual (Owner Authorization Required):** Only after Stages 0–2 demonstrate reproducible multi-hour closed & open viability without artificial activity or history erasure.

---

## 6. Honest Open Questions, Fundamental Risks & Immediate Falsification Agenda

Applying the Reviewer Challenge (*"Critique this proposal as if its preferred implementation were wrong"*):

1. **Risk 1 — Does Trace Orthogonalization ($C_\perp$) Actually Climb Into Meaningful Depth, or Drift Into Unstructured Noise?**
   - *Falsifier:* Orthogonalizing against $T_k$ prevents re-deriving `A * B`, but could push free units toward arbitrary high-order products with shrinking norm/rank (`A6` non-commuting projector decay) or algebraic clutter that has zero functional utility.
   - *Smallest test:* **Stage-0 Falsification Lab (`A15_UNIFIED_TRACE`)** comparing `TRACE_ORTH_ENDO_CONSOL` vs `A13_BASE` on `NON_ABELIAN_RICH` (measuring **functional** unseen Order-3/Order-4 autonomous deployment MSE + cross-domain intertwiner discovery, NOT just raw distinct class count!), `FINITE_ABELIAN_FLAT`, and `NOISY_TV_NULL`.
2. **Risk 2 — Can Closed-World Endogenous Consolidation Separate Genuine Compression/Intertwiners From Self-Reinforcing Echo Chambers?**
   - *Falsifier:* Allowing $\kappa_k$ to cross into the enduring regime during silence risks creating an internal echo chamber that overwrites empirical childhood laws (`Wave 6D` retention loss).
   - *Guardrail to test:* Require endogenous consolidation to strictly preserve held-out consistency on existing `is_world_grounded = 1` neighbors (zero degradation of grounded neighbors' outputs) AND keep `is_world_grounded = 0` until prospectively confirmed by world evidence.
3. **Risk 3 — Is SLR Rank $r = 8$ Expressive Enough for Real 256D Sensory/Semantic Manifolds?**
   - *Falsifier:* Real vision/language embeddings (`DINOv2`, `BGE`, V4 StoryWorlds) may have intrinsic transformation rank $> 8$.
   - *Smallest test:* Test `SLR(D=64/256, r=4, 8, 16)` against V4's actual adaptive SVD ridge baselines and conventional recurrent/state-space baselines (GRU / diagonal SSM) on real V4 `StoryWorld` / `Imagenette` trajectories — **allowing simpler baselines to win if SLR does not demonstrate a genuine compositional or lifelong retention advantage**.
4. **Risk 4 — Graph Topology & Long-Range Discovery at $K = 65,536$:**
   - *Falsifier:* With strictly local `deg = 4..8` and 1-hop rewiring, two complementary enduring laws learned on opposite sides of a 65k-unit graph may never meet in a week!
   - *Architectural question:* Does a **small-world / hierarchical multi-scale neighborhood** (e.g., 4 local spatial neighbors + 2 slow-rewiring activity-correlated associative neighbors + 2 broad-scale structural neighbors, still $O(1)$ degree = 8!) solve long-range discovery without introducing global synchronization?

---

## Summary of Recommended Next Step (Awaiting Owner Direction)

Do **not** commit to a full V5 implementation or authorize a week-long run yet. The highest-leverage scientific next step is **Stage 0**: run a focused, falsifiable mathematical lab testing the **Unified Activity-Silent Trace + Endogenous Consolidation Law (§2.2)** and **Factored SLR Functional Accuracy at `D=64/256`** against honest baselines (including conventional recurrent/SSM competitors and strict null controls), to verify whether this single dynamical principle genuinely breaks A13's 91%-in-Epoch-1 wall before any V5 runtime engineering begins.
