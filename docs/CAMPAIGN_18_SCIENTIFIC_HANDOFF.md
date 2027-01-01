# Campaign 18 Scientific Handoff
## *Toward an Endogenously Developing, Imaginative, and Epistemically Disciplined Computational Individual*

**Prepared by:** Neon (Autonomous Scientific Co-Investigator, Antigravity / Gemini Neon) in collaboration with Valentyn (Project Owner & Research Collaborator)  
**Source Branch:** `research/pre-c18-foundational-dynamics` (branched from verified `main` `47b0d09`; strictly isolated from `feat/c17-questioning-individual` / PR #140)  
**Preserved Milestones:** `archive/pre-c18-milestone1-80ee6c2` (Wave 1), `archive/pre-c18-milestone2-cd7a66d` (Wave 2), and Wave 3 commits on this branch.  
**Status:** Pre-Campaign-18 Foundational Synthesis — **Campaign 18 is NOT launched, V5 is NOT promoted, and no roadmap gates are altered.**

---

## 1. Executive Summary: The Core Breakthrough & Why This Handoff Exists

Across Campaigns 13–17, SynapticContinuum achieved remarkable local mathematical clarity — culminating in `Continuum-Q` (`c17/`, PR #140), which demonstrated exact LOO $R^2$ gating, Debiased-OMP ossification immunity, dual Woodbury fibers, Rashomon multi-hypothesis tracking, and a 4.75-hour supervised lifetime (`CH-Life-02`). Yet a blunt audit of `CH-Life-01` and `CH-Life-02` exposed a recurring structural ceiling: **our living individuals remained largely reactive.** Without externally supplied prediction errors or host-orchestrated memory enqueues, internal activity decayed to inert storage, and the system could never invent a novel *"What if $A \to D$?"* hypothesis that had not already existed as an acquired peer operator.

This pre-Campaign-18 foundational investigation (`Exp F1–F7`, `Exp G1–G4`, `Exp H1–H2`; 100% CPU-executed, `0` GPU minutes) challenged `Continuum-Q` from first principles across three successive waves of hypothesis generation, falsification, and generalization. It establishes:

1. **Generation must be separated from validation via epistemic provenance $\pi \in [0, 1]$, not by suppressing imagination.** Conflating the two either blocks novel possibilities (`C17 Peer = 0/24`) or causes catastrophic corruption of grounded belief when a speculative analogy is wrong (`FactorGraph +0.8043`, `NeuralWM +1.2786`).
2. **Acquired transformations must be first-class dynamical objects**, capable of acting on other transformations, composing on unseen overlapping activation shapes, and resonating blindly with distant grounded memories during genuine closed silence — with **zero host `enqueue`**, **zero grounded corruption**, and **earned 0 Hz quiet** on unstructured noise.
3. **Discrete trajectory frames (Frenet-Serret) are a stepping stone, not the final law.** They fail under nonuniform $\Delta t$, overlapping multi-timescale activation shapes, and partial masking. **Continuous-Time Subspace-Localized Compositional ODE Generators (`CT-Field`)** overcome all three while coexisting with **Ambient Grounded Fibers ($\mathcal{B}$)** in one provenance-modulated medium.

---

## 2. Complete Mathematical Evolution Across Waves 1, 2, and 3

Our mathematical hypotheses evolved through three explicit falsification-driven waves rather than sticking to our first proposal.

### Wave 1: Dual-Space Coupled Operator Field ($\mathcal{B} \leftrightarrow \mathcal{S}$) — `Exp F1–F7`
*Milestone tag: `archive/pre-c18-milestone1-80ee6c2` | Code: [`research/pre_c18/`](../research/pre_c18/)*

- **Initial Hypothesis:** Separate **Grounded Belief $\mathcal{B}$** (`grounded = 1`, immutable to speculation, updated only by prospective evidence) from a **Provisional Speculative Field $\mathcal{S}$** (`grounded = 0`, energy-bounded, decaying). When experience shifts a grounded operator $\tau_{m_0} \to \tau_{m_0}'$, emit a **Dual-Action Operator Perturbation** $(\Delta \tau_{\text{add}} = \tau' - \tau,\; R_{\text{mul}} = \tau' \tau^+)$ into operator space. Every structured memory $m$ (`LOO R^2 > 0.25`) receives continuous coupled activation:
  $$e_m(t+1) = \max\!\big(0,\; \alpha e_m(t) + \beta \sum_p C(\tau_m, \Delta \tau_p)\,a_p(t) - \gamma r_m(t)\big).$$
  Crossing threshold wakes $m$ intrinsically (zero host `enqueue`) and constructs novel hypotheses $\tilde{\tau}_m^{(\text{add})} = \tau_m + \Delta \tau_{\text{add}}$ and $\tilde{\tau}_m^{(\text{mul})} = R_{\text{mul}}\tau_m$ in $\mathcal{S}$.
- **What Wave 1 Proved:**
  - Solved both the `C17 Peer` paralysis (`0/24` wake) and the `FactorGraph`/`NeuralWM` corruption catastrophe (`+0.8043`/`+1.2786` $\to$ `0.000000`) (`Exp F1`).
  - Enabled **zero-error speculation** and **2-hop Speculative-to-Speculative (S2S) chaining** (`24/24`, `cos = 0.9903` vs `0/24` without S2S) (`Exp F2`).
  - Proved an **algebraic boundary** (`Exp F4`): additive shifts fail on rotations (`0.296` vs `0.704`), multiplicative fails on additive (`0.471` vs `1.000`), requiring dual actions.
  - Achieved **end-to-end autonomous operation** from noisy raw $(x, y)$ (`Exp F7`): `24/24` intrinsic wake, `574.9×` additive / `2.4×` rotational novel $A \to D$ MSE reduction, `0.000000` $\mathcal{B}$ corruption, `0/24` orthogonal and `NoisyTV` FPs.
- **Why Wave 1 Was Still Incomplete:**
  - It operated only on discrete linear input-output matrix maps $(x \mapsto y)$, not on continuously evolving multidimensional activation shapes or trajectories.
  - On real stationary `D=256` prose (`Exp F3`, `Exp F5`), unrelated narratives shared no linear cross-story shift (`0/4` improved; abstention was correct).

### Wave 2: Coordinate-Free Intrinsic Flow-Shape Medium ($\mathcal{V}$-Field) — `Exp G1–G4`
*Milestone tag: `archive/pre-c18-milestone2-cd7a66d` | Code: [`research/pre_c18/wave2_flows/`](../research/pre_c18/wave2_flows/)*

- **Generalization:** Following Valentyn's trajectory-shape intuition (*acquiring the shape of `1,2,3,4` and applying it to `11,12,13` to imagine `14` — generalized to high-dimensional curved trajectories*), we replaced fixed-coordinate maps with **coordinate-free local Frenet-Serret flow generators** $(\hat{e}_1 = \text{velocity},\; \hat{e}_2 = \text{curvature},\; \hat{e}_3 = \text{torsion})$ and collapsed the two physical compartments into **one unified medium** where every state packet carries $(z, \pi, e)$:
  - Grounded experience carries $\pi = 1$ (immutable in silence).
  - Speculative rollouts carry decaying provenance $\pi_{t+1} = \lambda_{\text{prov}}\pi_t < 1$.
- **What Wave 2 Proved:**
  - Transferred linear progressions, curved arcs, expanding spirals (`0.00000` MSE, `24/24` autonomous prefix-fit selection, `0/24` `NoisyTV` FP vs `MLP` exploding to `15.2–16.3`) (`Exp G1`), and noisy 3D helices (`5.7×` over Persistence) (`Exp G4`) to completely unseen regions and planes of $\mathbb{R}^{24}$.
  - Achieved **closed-silence 2-flow speculative chaining and unexpected resonance** with distant grounded memories (`24/24` vs `0/24` single-flow and `0/24` random walk; `24/24` even under non-exhaustive `12/576` affinity-guided rollouts; `0/24` distractor FP; `0.000000` grounded corruption) (`Exp G2`, `Exp G4`).
  - **Crucial Confound Catch (`Exp G3` $\to$ `G3b`):** On real `D=256` prose, `SHUF`'s apparent drop was regression-to-the-mean (`Mean3`). Against `Mean3`, 2-param `FrenetFlow` still beat `Mean3` on `3/4` structured prose streams and beat `GlobalMean` on `HSTA`, **but `GlobalMean` beat pure coordinate-free `FrenetFlow` on `CONJ`, `LIN`, and `HSTB`** — proving that ambient position fibers ($\mathcal{B}$) cannot be discarded!
- **Why Wave 2 Was Still Incomplete:**
  - Frenet-Serret models a **single 1D point trajectory at uniform discrete $\Delta t$**. Real distributed activation shapes contain **multiple overlapping patterns at different timescales, nonuniform $\Delta t$, partial masking, and nonlinear coupling**.

### Wave 3: Continuous-Time Subspace-Localized Compositional ODE Generators (`CT-Field`) — `Exp H1–H2`
*Code: [`research/pre_c18/wave3_shapes/`](../research/pre_c18/wave3_shapes/)*

- **Falsification & Breakthrough:** We deliberately stress-tested discrete Frenet against `Persistence`, `GlobalDMD`, and a new **Continuous-Time Subspace-Localized Compositional ODE Generator (`CT-Field`)**:
  $$\dot{z}(t) = \sum_{k=1}^{K} g_k(z)\,\mathcal{L}_k(z), \qquad \mathcal{L}_k(z) = U_k \big(A_k (U_k^\top z) + b_k\big), \qquad z(t+\Delta t) = \text{RK2}(z(t), \Delta t).$$
  Each generator $k$ acts selectively on its learned local subspace $U_k \subset \mathbb{R}^D$, integrates continuously over arbitrary $\Delta t$, and composes additively in tangent space when multiple patterns overlap simultaneously.
- **What Wave 3 Proved:**
  - **Frenet broke as predicted** under nonuniform $\Delta t$ (`0.1115`), unseen overlapping superpositions $A+B$ (`0.0917`), and 35% partial masking + noise (`0.4544`).
  - **`CT_LocalField` dominated all complex distributed-shape regimes (`Exp H1`):**
    - `R2` Unseen Overlap $A+B$: **`0.0280`** (**`3.3×`** vs Frenet `0.0917`, **`6.1×`** vs GlobalDMD `0.1698`).
    - `R3` 35% Partial Mask + Noise: **`0.0850`** (**`5.3×`** vs Frenet `0.4544`, **`3.5×`** vs GlobalDMD `0.3013`).
    - `R4` Nonlinear Tanh-Coupled Oscillator: **`0.0193`** (vs Frenet `0.0264`, Persistence `0.0341`, while `GlobalDMD` blew up to `0.1137`).
    - `R5` NoisyTV False Resonance: **`0/24`** (earned quiet).
  - **Honest Competitive Boundary (`R1`):** On a single clean pattern with nonuniform $\Delta t$, simpler **`GlobalDMD` (`0.0236`) slightly edged `CT_LocalField` (`0.0303`)** due to lower estimation variance.
  - **Blind Closed-Silence Bridge Discovery (`Exp H2`):** Across **50 unlabeled grounded memories** (48 distractors + 1 hidden compositional bridge, ZERO target direction, 12 rollouts), **`InteractingCT_12` discovered the hidden bridge `24/24`** (vs `SingleGen = 0/24`, `Random_15 = 2/24`) with **`0/24` distractor FPs** and **`0.000000` grounded corruption**.

---

## 3. Master Evidence Summary, Negative Results, & Strongest Counterarguments

All raw JSON outputs live in [`docs/pre_c18_evidence/`](pre_c18_evidence/).

| Wave & Exp | Core Finding | Honest Negative / Boundary |
|---|---|---|
| W1 `F1` | `Dual-Space` `163×` vs `C17 Peer`, `0.0000` $\mathcal{B}$ corrupt vs `FactorGraph`/`NeuralWM` (`+0.80`/`+1.28`) | Unregularized train-$R^2$ gave `2/24` `NoisyTV` FP (cured to `0/24` via LOO $R^2$ in `F7`) |
| W1 `F2` | Zero-error 2-hop S2S chaining (`24/24`, `cos 0.9903`) vs `0/24` without S2S | Clean additive operator manifold only |
| W1 `F3`, `F5` | Stationary real `D=256` prose (`CONJ/LIN/HSTA/HSTB`) | **Honest Falsification:** `0/4` improved; unrelated prose has no shared linear shift; abstention is right |
| W1 `F4`, `F7` | Autonomous end-to-end Dual-Action (`574.9×` add, `2.4×` rot), `0/24` orth & `NoisyTV` FP | Rank-limited rotational identifiability on $\text{Im}(W_1)$ (`0.4896` floor) |
| W1 `F6` | Significance-coupled bounded $\mathcal{S}$ (`1.000` recall vs `0.000` MagnitudeNovelty) | Stylized 20-candidate pool |
| W2 `G1`, `G4` | Coordinate-free `0.00000` MSE on unseen arcs/spirals; `5.7×` noisy 3D helix; `24/24` `12/576` guided silence | Discrete Frenet fails under nonuniform $\Delta t$, overlaps, and masking (shown in `H1`) |
| W2 `G3`, `G3b` | `FrenetFlow` beats `Mean3` on `3/4` structured prose streams & `GlobalMean` on `HSTA` | **Confound caught:** `SHUF` drop was regression-to-mean; `GlobalMean` beats pure Frenet on `CONJ/LIN/HSTB` |
| W3 `H1` | `CT_LocalField` beats Frenet & `GlobalDMD` by `3.3×–6.1×` on unseen overlap, partial mask, & tanh coupling; `0/24` `NoisyTV` FP | **Honest baseline win:** `GlobalDMD` (`0.0236`) slightly beat `CT_LocalField` (`0.0303`) on single-pattern `R1` |
| W3 `H2` | Blind 50-memory closed-silence bridge discovery: **`24/24`** vs `0/24` single-gen, `2/24` random; `0/24` FP; `0.000000` corrupt | Synthetic 24D subspace structure; high-$D$ real multimodal subspace discovery remains unverified |

### Strongest Adversarial Counterarguments (Must Be Confronted in Campaign 18)
1. **"Is `CT-Field` just a synthetic subspace demo?"** — Fair challenge. In `Exp H1–H2`, subspaces $U_k$ were learned from clean/noisy 24D trajectories with clean block/subspace separation. On real `D=256` continuous embeddings (prose, audio, video), subspaces overlap non-orthogonally and drift slowly. Campaign 18 **must** test online subspace discovery (e.g., incremental Oja/SVD or sparse subspace clustering) on real non-synthetic streams early — not after building a 5,000-line engine.
2. **"Could a simpler online Koopman/DMD or gated linear RNN match `CT-Field`?"** — `Exp H1` already proved `GlobalDMD` wins on single-pattern `R1` (`0.0236` vs `0.0303`). A **Block/Mixture-of-DMD** or **Fast-Weight Gated RNN with Provenance-Isolated Shadow Rollouts** is a genuinely strong competitor and MUST remain an honest baseline in Campaign 18.
3. **"Does blind resonance scale beyond 50 memories to $K=1024+$ without combinatorial blowup or false positives?"** — Open Track-B question. At $K=1024$, random high-dimensional cosine collisions increase unless resonance thresholds scale with effective dimension and require **multi-step trajectory coherence** (not single-point proximity).
4. **"Where does genuine *self-renewing questioning* come from?"** — `Exp H2` showed that resolving/chaining two generators can expose a distant grounded memory $M_{\text{bridge}}$, which *creates a new discrepancy/question* between the imagined path and $M_{\text{bridge}}$'s actual behavior. However, we have NOT yet demonstrated a sustained **multi-cycle chain** ($Q_1 \xrightarrow{\text{resolve}} \text{new } \mathcal{L} \xrightarrow{\text{silence}} Q_2 \xrightarrow{\text{resolve}} Q_3$) in a living long-horizon individual.

---

## 4. Reconciling `V4` and `C15–C17`: Why We Split the Brain in Half

| Property | `V4` (Campaigns 01–07) | `C15–C17` (`Continuum-Q`) | Integrated C18 Target (`CT-Field` + $\mathcal{B}$) |
|---|---|---|---|
| **Endogenous Activity** | Coupled `SignificanceField`, Kuramoto CTC, cross-trajectory collisions, `ReflectiveInterestField` | Passive database at 0 Hz unless host calls `observe()` or `enqueue` | **Coupled continuous-time ODE dynamics** in state & operator space; zero host `enqueue`; earned 0 Hz quiet |
| **Epistemic Discipline** | Fragile; speculative activity easily bled into durable weights; hard to ablate | Rigorous: Dual Woodbury fibers, exact LOO $R^2$, Debiased-OMP, immutable `anc_occ`, Rashomon sets | **Preserved verbatim in $\mathcal{B}$ ($\pi = 1$)**, strictly insulated from $\pi < 1$ speculation |
| **Generativity** | Rich emergent oscillations, but could not isolate/transfer clean algebraic or geometric transformations | Could only retrieve or compose already-acquired peer charts; zero novel $A \to D$ | **First-class continuous-time local generators $\mathcal{L}_k$** composing across unseen overlaps & silent rollouts |
| **Engineering Complexity** | Complexity trap (~dozens of interacting scalar fields & heuristics) | Clean, modular, GPU-native VRAM-resident kernels | **Clean, minimal VRAM-resident equations** (no V4 heuristic sprawl) |

**Key Lesson:** Do **not** port V4's sprawling subsystems back into C18, and do **not** keep bolting reactive hooks onto `c17/`. Restore *V4's one essential missing property* — **continuously coupled, significance-modulated endogenous dynamics** — directly inside a mathematically clean, provenance-gated **Ambient Fiber ($\mathcal{B}$) + Local Generator (`CT-Field`)** medium.

---

## 5. Operational Taxonomy: Prediction, Imagination, Speculation, Questioning, & Grounded Understanding

Campaign 18 must keep these five phenomena **mathematically distinct** within ONE unified medium $(z, \pi, e)$:

1. **Grounded Understanding ($\pi = 1$):**
   - Acquired ambient fibers ($\mathcal{B}$, Dual Woodbury + LOO $R^2$ + immutable `anc_occ`) and validated continuous-time generators $\mathcal{L}_k$ whose predictions have survived prospective empirical testing.
   - **Invariant:** Never mutated by $\pi < 1$ internal rollouts.
2. **Prediction ($\pi = 1 \to \text{prospective test}$):**
   - Forward integration of *validated* local fibers/generators on an active grounded context to forecast an imminent external observation. Prediction is only one narrow manifestation of the generative medium.
3. **Imagination ($\pi < 1$, unconstrained constructive rollout):**
   - Applying acquired transformation generators $\mathcal{L}_k$ (or their compositions $\sum_k g_k \mathcal{L}_k$) to novel activation configurations, unseen overlaps, or shifted regions — **even with zero prediction error and zero contradiction** — generating activation shapes that have never been observed.
4. **Speculation ($\pi < 1$, candidate hypothesis with bounded energy $e$):**
   - An imagined configuration or transformation $\tilde{\mathcal{L}}$ retained provisionally in bounded energetic workspace because it carries **experiential relevance** (subspace affinity, leverage, or unexpected resonance with another grounded memory). Speculation may be wrong most of the time; negative-direction suppression damps refuted directions without harming $\mathcal{B}$.
5. **Questioning (epistemic tension between $\pi < 1$ resonance and $\pi = 1$ grounding):**
   - Emerges when an internal speculative trajectory or operator perturbation **resonates with a distant grounded memory** or creates a **competing explanation** whose divergence has consequential leverage.
   - Resolution can occur **internally** (retrospective re-evaluation against existing `anc_occ` anchors or associative synthesis) OR **externally** (prospective observation / targeted inquiry). Resolving a question updates $\mathcal{B}$ and emits a new perturbation, potentially opening **previously inaccessible questions**.

---

## 6. Alternative Architectural Formulations Still Worth Investigating

Campaign 18 should treat `CT-Field + B` as its **leading hypothesis**, not dogma. Four competitive alternatives deserve head-to-head Track-A tests early in Campaign 18:

1. **Mixture-of-Koopman / Block-DMD with Provenance-Isolated Shadow Rollouts:** Directly inspired by `GlobalDMD`'s win on `Exp H1 R1` (`0.0236` vs `0.0303`). Uses lifted observables $\phi(z)$ with block-sparse linear generators; simpler than nonlinear ODEs and may excel on smooth periodic/quasi-periodic multimodal streams.
2. **Locally Nonlinear Neural-ODE / Low-Rank Residual Generators:** Replaces affine $\mathcal{L}_k(z) = U_k(A_k U_k^\top z + b_k)$ with a tiny 2-layer local residual vector field on $U_k$ for strongly nonlinear regimes beyond `R4`'s weak tanh coupling. Risk: higher overfitting and weaker interpretability/LOO calibration.
3. **Factor-Graph / Energy-Based Associative Memory with Detached Speculative Shadow Copy:** Gives a Factor Graph an explicit read-only shadow buffer ($\pi < 1$) to test whether `Exp F1`'s `+0.8043` corruption disappears and whether belief propagation can match `CT-Field` on compositional resonance.
4. **Hybrid Ambient-Intrinsic Gauge Connection (Fiber Bundle Dynamics):** Unifies $\mathcal{B}$ and $\mathcal{L}_k$ formally as a **connection on a fiber bundle** — ambient base points live in $\mathcal{B}$ while local parallel transport / curvature flows live in the tangent fibers — potentially eliminating any ad-hoc boundary between ambient fibers and local generators.

---

## 7. Independent Recommendation for Campaign 18

### Architectural Core (Clean, Modular, GPU-Native — Zero V4 Sprawl)
Build Campaign 18 as a clean successor module (e.g., `c18/`, preserving `c17/` intact) around **three minimal, VRAM-resident primitives**:
1. **Grounded Ambient Manifold ($\mathcal{B}$, $\pi = 1$):** Carry forward `c17/`'s hardened Dual Woodbury fibers, exact LOO $R^2$, Debiased-OMP, immutable `anc_occ`, and Rashomon peer charts (plus the `active_ids` fix from `c17/`).
2. **Continuous-Time Subspace-Localized Compositional Generators (`CT-Field`, $\mathcal{L}_k$):** Online acquisition of low-rank subspace generators $(U_k, A_k, b_k)$ from temporal activation trajectories, integrated via RK2 over arbitrary $\Delta t$, composable in tangent space on overlapping shapes, and capable of emitting operator-space perturbations $\Delta \mathcal{L}$ when updated.
3. **Provenance- & Significance-Modulated Unified Dynamics $(z, \pi, e)$:**
   - **No host `enqueue`:** Updates in $\mathcal{B}$ or $\mathcal{L}_k$ inject energy $e$ via intrinsic subspace coupling $C(\mathcal{L}_m, \Delta \mathcal{L})$.
   - **Closed-silence imagination & blind resonance:** Bounded speculative rollouts ($\pi < 1$) compose active generators and detect unexpected multi-step resonance with distant grounded memories, generating endogenous questions and persistent evolving interests (from the geometry of unresolved resonant tensions — not hardcoded interest slots).
   - **Earned quiet:** Passive energy decay + LOO $R^2$ gating + negative-direction suppression drive unstructured `NoisyTV` inputs and refuted analogies to 0 Hz with zero $\mathcal{B}$ corruption.

### Recommended Staged Verification Order for Campaign 18
1. **Stage 1 (Track-A Falsification on Real & Synthetic Streams):** Test online subspace discovery + `CT-Field` against **Block-DMD** and **Shadow-FactorGraph** on BOTH synthetic distributed-shape benchmarks AND real non-stationary multimodal/prose streams (explicitly checking `GlobalMean` and `Mean3` controls from `Exp G3b`).
2. **Stage 2 (Self-Renewing Question Chain):** Demonstrate a genuine multi-cycle endogenous chain ($Q_1 \to \text{internal/external resolution} \to \text{new } \mathcal{L} \to \text{closed-silence resonance} \to Q_2$ that was previously inaccessible) with zero host orchestration.
3. **Stage 3 (Supervised Living Individual — Continuity Audit First):** Before starting a fresh individual, evaluate whether `CH-Life-01` or `CH-Life-02`'s grounded fibers ($\mathcal{B}$) can be migrated cleanly into the C18 medium so developmental history is preserved rather than discarded. Only after Stage 1–2 pass should a 4–6h supervised GPU lifetime be proposed for owner authorization.

---

## 8. File Index & Reproducibility Map

- **Foundational Investigation Report:** [`docs/PRE_C18_FOUNDATIONAL_INVESTIGATION.md`](PRE_C18_FOUNDATIONAL_INVESTIGATION.md)
- **Wave 1 Code (`Exp F1–F7`):** [`research/pre_c18/`](../research/pre_c18/)
- **Wave 2 Code (`Exp G1–G4`):** [`research/pre_c18/wave2_flows/`](../research/pre_c18/wave2_flows/)
- **Wave 3 Code (`Exp H1–H2`):** [`research/pre_c18/wave3_shapes/`](../research/pre_c18/wave3_shapes/)
- **All Raw JSON Evidence (`14` files):** [`docs/pre_c18_evidence/`](pre_c18_evidence/)
- **Preserved C17 Closeout (untouched, separate PR):** Branch `feat/c17-questioning-individual` / PR #140 (`archive/c17-initial-tip-18ead22`).
