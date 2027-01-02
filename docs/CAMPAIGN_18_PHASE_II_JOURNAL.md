# Campaign 18 — Phase II: The Generative Continuum
## Chronological Scientific Decision Journal & Autonomous Self-Reports

**Charter:** [GitHub Issue #143](https://github.com/olostan/SynapticContinuum/issues/143)  
**Branch:** `feat/c18-phase-ii-generative-continuum` (branched cleanly from verified merged `origin/main` commit `a9ce4234bd9ae3a4bb19bc31d42f790f7092da70`)  
**Launch Time:** `2027-01-01 20:47 PST` (Authorized window: up to `10.0 h` elapsed; `x299 gpu0` max `4.0 h`, `x299 gpu1` max `6.0 h`)  
**Investigator:** Autonomous Scientific Co-Investigator (Antigravity / Gemini Neon), with independent mathematical challenge via Hydrogen workers.  
**Governance:** Strictly isolated under `c18_p2/`, `docs/CAMPAIGN_18_PHASE_II_JOURNAL.md`, and `docs/campaign18_p2_evidence/`. Zero modifications to `v4/`, `c13/`, `c15/`, `c16/`, `c17/`, `c18/`, `research/pre_c18/`, prior reports, evidence, checkpoints, or tags. No self-merge, no V5 promotion, no roadmap gate changes.

---

## Entry 000 — Initial Scientific Assessment & Research Self-Report (`T+0.0h`)

### 1. Inventory of Prior Evidence, Constraints, & Local `.materials`
- **Verified `origin/main`:** `a9ce4234bd9ae3a4bb19bc31d42f790f7092da70` (matches charter).
- **Local `.materials` Inventory:** Recursively searched `/home/olostan/code/SynapticContinuum` and parent workspace roots (`/home/olostan/code`, `/home/olostan`, `/mnt/work`): **0 local `.materials` files present**. No private handoff documents or credentials exist in the workspace.
- **Reviewed Prior Reports & Reviews:**
  - [`docs/CAMPAIGN_18_REPORT.md`](CAMPAIGN_18_REPORT.md) and PR #142 PI reviews (`PRR_kwDOVUSs0M8AAAABiJ8PPA` & final archival review `6a0ed63`).
  - [`docs/PRE_C18_FOUNDATIONAL_INVESTIGATION.md`](PRE_C18_FOUNDATIONAL_INVESTIGATION.md) and [`docs/CAMPAIGN_18_SCIENTIFIC_HANDOFF.md`](CAMPAIGN_18_SCIENTIFIC_HANDOFF.md).
  - [`docs/CAMPAIGN_17_DECISION_JOURNAL.md`](CAMPAIGN_17_DECISION_JOURNAL.md), [`CURRENT_STATE.md`](../CURRENT_STATE.md), [`RESEARCH_FLEET.md`](../RESEARCH_FLEET.md).
- **Calibrated Phase I Baseline:**
  - Phase I demonstrated conditional underdetermined-direction selective capture (`5.0×` in `Exp 2`, `90.9–92.0×` in novel-locale forks) and suppression (`0/16` Ident/NoisyTV FP), plus conditional Lie/holonomy probes (`C18-A v2`, `C18-G`) and `C18-C` multi-chart prose switching.
  - **Core Phase I Failures (Untreated):**
    1. `Imagina-01` (4.5h) was **input-conditioned, not self-renewing**: `96/97` openings and `61/61` superpositions occurred by `677.76 s`; `0` openings/captures/endo rounds across all `645` zero-observation silent cycles; `0` confirmations/revocations/reverse renewals; `7` charts still tense at exit.
    2. Candidates were grounded-peer rank-1 extrapolations ($H_a = W + \delta_a u^\top$) along **one** direction $u$, NOT resident imagined configurations acting as **operands** for further construction.
    3. `Exp 2` / fork ablations (`NO_INTERACT`, `NO_RESONANCE`) confounded composition with disagreement gating and slot capacity (`24` vs `32`).
    4. `Lab C18-E` used oracle `U[2]` + extra capacity + real answers; `C18-B v2` used simulator truth basis `V[1],V[2]` and offline top-$k$; `C18-G` used prepaired noisy maps and host-prescribed loop defect.

### 2. Root Diagnosis: Why Previous Architectures Remained Reactive & Non-Generative
The fundamental bottleneck is **architectural and mathematical**, not a missing hyperparameter:
1. **Imaginations were dead leaves, not operands:** Representing a possibility as a rank-1 perturbation attached to a chart prevents $h_1 = T_1(x)$ from entering the same constructive medium $\mathcal{X}$ as grounded configurations $x$, where another transformation $T_2$ can act on $h_1$ to yield $h_2 = T_2(h_1)$, or where $h_1$ can interact with an old memory $x_{\text{old}}$.
2. **Transformations were inert table entries, not first-class transferable/revisable objects:** Charts stored local input-output fits $W_k$, not reusable transformations $T_j$ that can be applied outside their experienced support $D_{T_j}$ and refined into **new transformations** $T'_j = T_j + \Delta T$ when an imagined consequence meets disconfirming or distinguishing experience (forming a richer native ontology rather than just adding edges).
3. **Exhaustive/queue-driven sweeps instead of an implicit propensity-driven opportunity space:** A finite queue over grounded pairs exhausts in minutes. An open-ended generative medium needs an **implicit representation** (local propensities $\lambda_{ij}(t)$ / resumable continuations) modulated by developmental history $M_t$, where **local satisficing** yields earned quiet ($\Lambda \to 0$) while preserving intact capability to resume upon endogenous resonance or pertinent new experience.

### 3. Competing Mathematical Hypotheses (Including Non-Charter Alternatives)
- **H1 (Unified Operand-Transformation Reaction Continuum — *Compositional Coalgebra*):** Grounded and imagined activation configurations coexist in $\mathcal{X}$ with immutable provenance tags; acquired transformations $\{T_j\}$ live in $\mathcal{T}$ (learned local nonlinear/affine operators with support statistics, NOT hand-coded). Gillespie/propensity-governed local reactions $\lambda_{ij}(t) = \Phi(z_i, T_j, M_t, \mathcal{H}_t)$ construct $h = T_j(z_i)$ (allowing $z_i$ itself to be imagined!) and operator refinements $T^* = T + \Delta T$ from observed discrepancies. Local satiation drops $\lambda_{ij} \to 0$ without deleting the continuation.
- **H2 (Modulated Continuous Energy/Flow Field — *No Explicit Discrete $(z_i, T_j)$ Pairs*):** Competing alternative where the medium is a continuous potential/flow field warped by modulatory state $M_t$, generating diverse speculative configurations via damped stochastic flow without discrete operator-operand pairing. Tests whether explicit compositional operators are actually necessary or if a continuous modulated field suffices.
- **H3 (Residual-Coupled Associative Memory / Koopman Subspace Lifting — *Non-Charter Simpler Competitor*):** A simpler associative/Koopman predictor with a detached shadow buffer and top-$k$ beam selection. Tests whether our developmental claims collapse to ordinary linear extrapolation, replay, or beam search at matched compute and retention capacity.

### 4. Critical Material Confounds to Guard Against From Day 1
- **No oracle leakage:** Evaluator never supplies ground-truth relations, chart IDs, basis vectors, or target candidates to the learner.
- **Strictly matched capacity & compute controls:** Isolate imagination-as-operand (`Ctrl_NoOperand` with identical slot count and total candidate budget), isolate history-sensitive modulation (`Ctrl_FrozenMod` / `Ctrl_ShuffledMod` with identical exposure), and isolate provenance protection (`Ctrl_Destructive` in a genuinely *mutable* medium, never read-only tautological subtraction).
- **Alias & sign-flip hygiene:** Explicitly distinguish genuinely novel configurations from near-duplicates or sign-flipped aliases.
- **Real-world grounding control:** Test acquired cross-context transformations on cached `D=256` real prose streams against `GlobalMean`, `Mean3`, `DualRidge`, and `MultiChartShadow`.

### 5. Fleet & Resource Availability (Verified `2027-01-01 20:47 PST`)
- **`m5` (`192.168.86.31`, Apple M5 Pro 18c `arm64`, load 1.59):** Online, ready for Track A CPU discovery.
- **`lenobox` (Ryzen 5 PRO 12t `x86_64`, load 0.02):** Online, ready for Track A CPU discovery.
- **`x299` (local i9-10920X 24t, 53 GiB free RAM, 687 GiB free `/mnt/work`):** Online, ready for Track A CPU discovery + real-prose tests.
- **`x299` GPUs (`rlease` at `/home/olostan/.local/bin/rlease`):** `rlease status` reports `gpu0` (RTX 3080 Ti) `free`, `gpu1` (RTX 5060 Ti) `free`. **Important caveat observed:** `nvidia-smi` currently reports `Failed to initialize NVML: Driver/library version mismatch (NVML library version: 620.70; kernel NVRM 620.70.06)`. We will NOT touch system packages or bypass anything; we start on CPU (0 GPU minutes) as mandated by the charter, and will test actual CUDA runtime availability via a brief `rlease`-leased probe only when a mechanism earns GPU investigation. If CUDA runtime is blocked by the host driver/library mismatch, we will report it transparently and pivot to CPU/Metal on the fleet.

### 6. Wave 1 Resource Allocation & First Chosen Direction (Track A, CPU-Only, `0` GPU min)
Why this direction first: Before building a large runtime, we must **falsify or establish the three core primitives** that Phase I lacked — (1) imagination-as-operand + native transformation specialization, (2) propensity-driven implicit space with local satisficing quiet & resumption + history-sensitive modulation, and (3) mutable provenance/bidirectional revision + real-prose transfer:
- **`m5` (`Lab P2-A`):** Native operator acquisition, out-of-domain transfer, **depth-2 imagination-as-operand** ($h_1 = T_1(x) \to h_2 = T_2(h_1)$), and **operator specialization + retrospective reinterpretation** ($T'_1 = T_1 + \Delta T$) vs strictly matched `Ctrl_NoOperand`, `Ctrl_GroundedOnly`, `Ctrl_RandomWalk`, and `Ctrl_LinearExtrap`.
- **`lenobox` (`Lab P2-B`):** Competing implicit-space laws (`Propensity_Satisfice` vs `Modulated_Flow` vs `Ctrl_TopK_Beam` vs `Ctrl_NoveltyOnly` vs `Ctrl_FrozenMod`/`Ctrl_ShuffledMod`) testing local satisficing quiet, endogenous/pertinent resumption, delayed-significance retention, and history-dependent divergence under identical present input.
- **`x299` CPU (`Lab P2-C`):** Mutable provenance integrity, wrong-imagination utility + bidirectional belief revision ($A \to B \to A/C$ without erasing ground truth), AND real `D=256` prose cross-context operator transfer test.
- **Hydrogen Mathematical Challenger (Subagent):** Independent adversarial critique of H1/H2/H3 and design of competing mathematical laws / stronger falsifiers.

Proceeding autonomously to build and execute Wave 1.

---

## Entry 001 — Wave 1 Results, Hydrogen Mathematical Challenge, & Wave 2 Redesign (`T+0.2h`)

### 1. Wave 1 Raw Evidence (`0` GPU min; `m5` + `lenobox` + `x299` CPU)
- **Lab P2-A (`m5`, `n=32, D=24`, [lab_p2a_operand_lineage.json](campaign18_p2_evidence/lab_p2a_operand_lineage.json)) — HONEST FAILURE & MATHEMATICAL CATCH:**
  - `acquired_valid_ops = 1.78`, **`noisy_tv_fp = 30/32`**, `depth2_lineage_hits = 0/32`, `Full_Operand == Ctrl_NoOperand == 0.33670` (while true non-commuting world had `Ctrl_ParallelAdd* = 0.12222`, `Ctrl_OrderSwap* = 0.12222`).
  - Retrospective reinterpretation still dropped `OldMem err` `2.48125 -> 0.05364` (`0.00000` payload drift).
  - **Root Diagnosis:** Computing LOO $R^2$ on displacement $d = y - x$ yields a **tautological $R^2 \approx 0.50$ on pure white-noise `NoisyTV`** because $\operatorname{Var}(y - x) = 2\sigma^2$ while $\hat{d} = -x$ leaves residual $y$ of variance $\sigma^2$! Furthermore, farthest-first seeding on $x$ let high-norm `NoisyTV` points contaminate structured operator clusters.
- **Lab P2-B (`lenobox`, `n=32, D=16`, [lab_p2b_propensity_quiet.json](campaign18_p2_evidence/lab_p2b_propensity_quiet.json)) — STYLIZED POSITIVE (NEEDS NATIVE VECTOR UPGRADE):**
  - `Propensity+Diversity`: `32/32` quiet (mean `13.1` steps), `0` work during 50 quiet ticks, `0.0` NoisyTV steps (vs `38.5` `NoveltyOnly`), `32/32` irrelevant stayed quiet, `32/32` pertinent resumed, `32/32` endogenous cross-region wake, **`28/32` delayed-significance retention** (vs `0/32` `TopK_Beam` and `0/32` `ModulatedFlow`), and `0.7836` history-dependent TV divergence vs `0.2188` frozen (`0.8898` utility vs `0.4492` shuffled).
  - **Self-Challenge:** P2-B used supplied scalar proxies for `coherence`, `pert_residual`, and `endo_resonance` — must be upgraded to native vector-space epistemic-vs-aleatoric signals in Wave 2.
- **Lab P2-C (`x299` CPU, `n=32` + Real `D=256` Prose, [lab_p2c_provenance_and_prose.json](campaign18_p2_evidence/lab_p2c_provenance_and_prose.json)):**
  - *Part 1 (Mutable Provenance):* Wrong imagination (`32/32` verified wrong) captured `3.0/3` rare events (`CF-MSE 0.00005` vs `0.14062` `PassiveFIFO`, `2,812×`). Bidirectional $A \to B \to A$: `Overlay 32/32` (`0.00000` drift) vs `Destructive 0/32` (`3.24773` drift, `0.16021` old recall MSE).
  - *Part 2 (Real `D=256` Prose — HONEST NULL):* `SelfRidge` beat `GlobalMean` and `Mean3` on `4/4` structured streams (`CONJ 0.00129 vs 0.00155`, `LIN 0.00085 vs 0.00104`, `HSTA 0.00058 vs 0.00095`, `HSTB 0.00085 vs 0.00135`; `SHUF 0.00157 vs 0.00156`). Naive ambient `CrossTransport` matched `GlobalMean` (`0.00154`, `0.00105`, `0.00095`, `0.00134`) and hurt when blended — confirming off-manifold shrinkage across orthogonal story subspaces.

### 2. Independent Mathematical Challenge (Hydrogen Worker `448a3a13`)
The Hydrogen challenger identified three decisive mathematical issues and proposed two alternative formulations:
1. **Off-Manifold Shrinkage & Affine Closure Risk:** Standard ridge erases $h_1$ components in $\ker(\Sigma_2)$; pure affine composition $T_2(T_1(x))$ collapses to $\operatorname{Aff}(\mathbb{R}^D)$.
2. **Competing Formulation A1 (Single-Space Nonlinear Bilinear Tensor Algebra, $\tau, z \in \mathbb{R}^D$):** $T_\tau(z) = z + \sum_{k=1}^K \tanh((P_k \tau)^\top z)(R_k \tau)$ — states and transformations live in the **exact same $\mathbb{R}^D$** ($O(D)$ storage, rank up to $K$, natively nonlinear & non-commutative, enabling meta-operations $T_{\tau_{\text{meta}}}(\tau_1)$).
3. **Competing Formulation A2 (Intrinsic Low-Rank Lie-Fiber Transport):** Preserves $z_\perp = (I - U_j U_j^\top)(z - \mu_j)$ exactly.
4. **Formulations B1/B2 (Oracle-Free Epistemic-vs-Aleatoric & SPRT Stopping):** Split-sample epistemic disagreement $\hat{\sigma}^2_{\text{epi}} \to 0$ on `NoisyTV` even when total residual $\hat{\sigma}^2_{\text{tot}}$ stays high; pertinence-gated refractory trace $dR_{ij}/dt = -\gamma_{\text{pert}}\|U_j^\top \Delta\text{struct}_t\|_F R_{ij}$ resists high-norm orthogonal distractors while waking on tiny-amplitude pertinent cues.

### 3. Wave 2 Plan (All 3 CPU Hosts in Parallel, `0` GPU min)
- **`Lab P2-A2` (`m5`):** Fix LOO $R^2$ denominator to $\operatorname{Var}(y)$ + robust outlier-trimmed operator acquisition; pit **`ResidualAffine`** vs **Challenger A1 (`SingleSpace_Bilinear` $\tau, z \in \mathbb{R}^D$)** on a **genuinely nonlinear, non-commuting** world with `Ctrl_NoOperand`, `Ctrl_ParallelAdd`, `Ctrl_OrderSwap`, AND **third-operator generalization** $T_3(T'_1(x_{\text{test}}))$!
- **`Lab P2-B2` (`lenobox`):** Full native vector-space **4-Phase Trap** (equal-variance `NoisyTV`, `500` silent cycles, high-norm orthogonal distractor burst, tiny-amplitude pertinent cue $\|\delta\| \ll \sigma_{\text{NoisyTV}}$) testing Challenger **B1 (Split-Sample Epistemic + Pertinence-Gated Refractory)** and **B2 (SPRT Compression-Gain)** vs `Ctrl_NoveltyOnly`, `Ctrl_TopK_Beam` (FLOP-matched), and `Ctrl_ShuffledMod`.
- **`Lab P2-C2` (`x299` CPU):** (1) 100× Evidence-Flooding attack + `Ctrl_RandomPerturb` + `Ctrl_EpisodicSwitch`; (2) **Subspace-Aligned Transport ($P T P^\top$)** on real `D=256` prose with the strict Anti-Regression-to-Mean gate (`SHUF` + `Ctrl_PermutedOp`).

---

## Entry 002 — Wave 2 & Wave 3 Results: Local-Neighborhood Split-Half Consensus & 4-Phase Adversarial Trap (`T+0.4h`)

### 1. Wave 2 & 3 Raw Evidence (`0` GPU min; `m5`, `lenobox`, `x299` CPU)
- **Lab P2-B2 (`lenobox`, `n=32, D=16`, [lab_p2b2_native_4phase_trap.json](campaign18_p2_evidence/lab_p2b2_native_4phase_trap.json)) — DECISIVE NATIVE VECTOR WIN:**
  - Zero supplied scalars; 100% native vector computation (Challenger Formulation B1).
  - Native Split-Sample $R^2$: `Structured = +0.9760` vs `NoisyTV = -0.1048` (`sig_tot = 0.1547`, `sig_epi = 0.0211`).
  - Phase 2 (`500` silent cycles): **`32/32` earned quiet**, **`0` post-quiet work**, **`0` NoisyTV fires** (vs `100/100` `NoveltyOnly`).
  - Phase 3 (`||distractor|| = 5.0` orthogonal burst): **B1 stayed quiet `32/32`** vs `32/32` false wakes for `NoveltyOnly`.
  - Phase 4 (`||cue|| = 0.15` tiny pertinent cue, `33×` smaller than distractor): **B1 woke target `R0` `32/32`** while **other `R1/R2` stayed quiet `32/32`**.
- **Lab P2-C2 (`x299` CPU, `n=32` + Real `D=256` Prose, [lab_p2c2_flood_and_aligned_prose.json](campaign18_p2_evidence/lab_p2c2_flood_and_aligned_prose.json)):**
  - *Part 1 (100× Flood & `Ctrl_RandomPerturb`):* Under 100× deceptive flooding in a shared mutable buffer, `Provenance_Overlay` held `0.00004` drift (`0.00044` old recall MSE, matching `Ctrl_EpisodicSwitch`), vs `0.28345` drift (`0.26292` recall MSE) for `Unprotected`. `WrongImag` (`0.00005` CF-MSE) beat matched-norm `Ctrl_RandomPerturb` (`0.09354`, `1,870×`).
  - *Part 2 (Real `D=256` Prose `AlignedTransport` — HONEST NULL):* Even with top-8 PCA alignment, `AlignedTransport` matched `Ctrl_PermutedOp` and `GlobalMean` across all 5 streams (`CONJ 0.00154`, `LIN 0.00104`, `HSTA 0.00102`, `HSTB 0.00133`, `SHUF 0.00161`), while `SelfPCA8` beat `GlobalMean` on `4/4` structured streams and NOT `SHUF`. Preserved as an honest negative for cross-story linear operator transfer on short frozen prose streams.
- **Lab P2-A2 -> P2-A3 (`m5`, `n=32, D=24`, [lab_p2a2](campaign18_p2_evidence/lab_p2a2_nonlinear_operand.json), [lab_p2a3](campaign18_p2_evidence/lab_p2a3_subspace_vs_bilinear.json)) — DIAGNOSIS & BREAKTHROUGH:**
  - *P2-A2 Diagnosis:* Clamping `1 - h_ii` at `0.15` in `D=24, n≈25` overfit `NoisyTV` (`41/32` FP), and farthest-first k-means++ seeded clusters on high-norm `NoisyTV` outliers.
  - *P2-A3 Fix (Local-Neighborhood Split-Half Consensus + Adaptive-Subspace Residual Operator):*
    - **Exact unsupervised discovery (ZERO labels, ZERO chart IDs, ZERO fixed `K`):** `3.00000` acquired valid ops (target `3`) with **`0/32` NoisyTV FP**!
    - **Unseen nonlinear non-commuting $h_2 = T_2(T_1(x_{\text{bird}}))$ MSE:** `SubspaceLin_D2 (A2) = 0.07337` vs `Ctrl_NoOperand = 0.15998` (`2.18×`), `Ctrl_ParallelAdd* = 0.24081` (`3.28×`), `Ctrl_OrderSwap* = 0.24081` (`3.28×`), `Ctrl_LinearExtrap = 0.36523` (`4.98×`).
    - *Honest comparison:* Single-space `Bilinear_A1_D2` scored `0.55317` (`0/32` hits) due to `24`-DOF capacity bottleneck vs rank-10 rotated operators; `SubspaceOp` (Challenger A2, preserving $z_\perp$) decisively won.
    - **Third-Operator Generalization ($T_3(T'_1(x_{\text{heldout}}))$):** `0.17494 -> 0.05175` (`3.38×`), proving $T_1$ itself was genuinely specialized into a reusable transformation $T'_1 = T_1 + \Delta T$.
    - **Retrospective Reinterpretation of Immutable Old Memory:** `0.09229 -> 0.00030` (`307×`).

### 2. Next Scientific Step: Synthesis of `Continuum-G` (Integrated Generative Continuum)
Rather than accumulating more isolated labs, we now synthesize all verified primitives into **one clean, modular, inspectable substrate** (`c18_p2/core/continuum_g.hpp`) with:
1. Unified configuration medium (immutable grounded payloads + mutable interpretation overlay + imagined configurations as first-class operands + exact causal lineage log + alias/sign-flip deduplication).
2. Adaptive-rank (96% local variance) Subspace Residual Operators acquired organically via Local-Neighborhood Split-Half Consensus + non-destructive operator specialization ($T' = T + \Delta T$).
3. Propensity-driven Gillespie reaction dynamics with epistemic-vs-aleatoric gating, pertinence-gated refractory trace (earned 0-work quiet + selective wakeup), diversity-preserving retention, and history-dependent modulation $M_t$.
4. Parallel/GPU scaling evaluation (checking `x299` CUDA runtime status under `rlease` first).

---

## Entry 003 — Integrated `Continuum-G v2` (Post-Audit Hardened) & Dual-GPU `sm_86`/`sm_120` Parallel Scaling (`T+0.8h`)

### 1. Independent Adversarial Code Audit (Hydrogen Worker `180f45ce`) & Resolution
Before finalizing `Continuum-G`, an independent Hydrogen auditor inspected every line of `c18_p2/core/continuum_g.hpp` and `c18_p2/apps/cg_integrated_study.cpp` and caught **7 real issues**, all immediately fixed in `Continuum-G v2`:
1. **`Ctrl_NoOperand` budget mismatch:** Implemented matched-budget grounded-only exploration so `Full` and `Ctrl_NoOperand` fire the **exact same reaction count** (`9.00000 == 9.00000`).
2. **`Ctrl_OrderSwap* == Ctrl_ParallelAdd*`:** Added bidirectional coupling `8..11 -> 0..3` in `L1` so `T1(T2(x)) != T2(T1(x))` AND `T1(T2(x)) != h2_par` (`0.24792` vs `0.22606`).
3. **Stage 1 `noisy_fp` tautology:** Permuted ground-truth `stream_src` with `perm` and audited every acquired operator's actual claimed indices (`True NoisyTV FP = 0/32`).
4. **Stage 3 positive cue & selective node wakeup:** Added Stage 3b (`||TinyCue|| = 0.20`, `25×` smaller than distractor `5.0`) and restricted wakeup to nodes aligned with the cue's operator subspace (`3a = 32/32` quiet, `3b = 32/32` woke).
5. **Stage 4 `x_heldout` quiet start, `delta` rank, D2 retention, conservative `split_r2_y`:** Set `x_heldout` `init_tension = 0.0` (truly quiet until Stage 4), decoupled `retention_priority` from `tension`, set `spec.split_r2_y = min(base, delta)`, and gave `dive_x` 48 samples. `Unseen T3(T1'(x_heldout))` dropped `0.23541 -> 0.04472` (`5.26×`), `OldMem Reinterpret` dropped `0.10156 -> 0.00009` (`1,128×`, `0.00000` drift).
6. **Stage 5 experience-acquired twins & full `state_hash()`:** Twins now acquire `mod_weight` organically via `observe_modulatory_experience()` (`TV = 0.40625` vs `0.00000` frozen); `state_hash()` covers pool, overlays, refractory, tension, and operators (`32/32` bit-exact).
7. **CV/deploy rank parity & signed cosine deduplication:** Enforced identical `max_r` across CV halves and final fit, switched to Cholesky SPD inversion + 2-pass MGS, and replaced `abs_cos` with signed cosine so antiparallel vectors are not conflated as aliases.

### 2. GPU Parallel Self-Challenge & Compiler-Hoisting Bug Diagnosis (`x299 gpu0` + `gpu1`, `< 2 min` total leased)
- **Diagnostic catch:** Initial `-O3` CUDA kernel hung while `-O1 -G` under `compute-sanitizer --tool memcheck` passed with `0` memory errors. Root cause: `nvcc -O3` hoisted `int n_cfg = cfg_cnt[b]` out of the `for (step)` loop for threads `1..63`, causing warp divergence across `__syncthreads()`.
- **Fix & Optimization:** Broadcast `n_cfg` via `__shared__ int s_ncfg`, parallelized Gumbel-Max propensity evaluation across all 64 threads (1 thread per config slot!), and replaced shared reductions with `__shfl_down_sync` warp reductions.
- **Measured Results (`D=64, M=16, >65K` implicit D2 space, bit-exact `sm_86` ↔ `sm_120` match):**
  - **RTX 5060 Ti (`sm_120`, 32 MiB L2, 180W):** `B=1` `3.233 ms` → `B=256` **`4.480 ms` (`28.57M` ind-ticks/s, `1.43×` faster than RTX 3080 Ti's `6.414 ms` at half TDP due to L2 residency)**.
  - **Causal `B=64` Study:** Unseen `D=64` $h_2 = T_1(T_0(x_0))$: **`0.00129` vs `0.01081` `Ctrl_NoOperand` (`8.38×`)**; Epoch 2 `||Distractor||=5.0` **`64/64` quiet**; Epoch 3 `||TinyCue||=0.15` **`64/64` woke**; Large-Space Twins **`TV = 0.9019`** (`FamA` share: `Twin A = 0.923` vs `Twin B = 0.023` vs `Frozen = 0.247`).
- All GPU leases cleanly released (`rlease status`: `gpu0 free, gpu1 free`). Proceeding to final calibrated report and PR.

---

## Entry 004 — Wave 4 & Wave 5: Solving the Open Problems & Falsified Solutions (`T+1.1h`)

Rather than leaving open problems and Wave 1–3 falsifications merely documented, we attacked all five directly across the fleet:

1. **Solved Falsified Real `D=256` Prose Transfer (`Lab P2-F`, `x299` CPU, [lab_p2f_prose_solutions.json](campaign18_p2_evidence/lab_p2f_prose_solutions.json)):**
   - Ambient & PCA8-index cross-story transfer failed because unrelated stories occupy orthogonal subspaces.
   - **Solution — Coordinate-Free Intrinsic Dynamical Law Transfer ($\alpha$ learned on donor story only, zero target Y-transitions used):** Beat `GlobalMean` and `Mean3` on **`3/4` structured stories (`CONJ -9.96%`, `HSTB -8.63%`, `HSTA -2.38%`; `LIN +1.14%`)** while **passing the strict Anti-Regression-to-Mean Gate on `SHUF` (`+4.27%` worse)**. On `INTERLEAVED_4STORY`, `SingleSubspaceOp` (`0.00150`) beat `GlobalMean` (`0.00199`, `-24.6%`), while unsupervised multi-op discovery on short 48-step prose still merges into 1 op (honest limit preserved).
2. **Solved Depth-3 Recursive Imagination, Multi-Delta Chains, & Zero-Shot Meta-Transport (`Lab P2-D`, `m5`, [lab_p2d_meta_and_depth3.json](campaign18_p2_evidence/lab_p2d_meta_and_depth3.json)):**
   - **Depth-3 ($h_3 = T_3(T_2(T_1(x)))$, matched budget):** **`0.05365`** vs `Ctrl_Depth2Only = 0.11568` (`2.16×`) and `Ctrl_Depth1Only = 0.21755` (`4.05×`).
   - **Multi-Delta Recursive Specialization ($T \to T' \to T''$, non-destructive):** `T_orig = 0.00007`, `T' = 0.00079`, `T'' = 0.05149 -> 0.00086` (`59.9×` drop, all 3 versions coexist!).
   - **Meta-Transformation (Zero-Shot Transport of $\Delta T_1$ from $T_1$ onto $T_2 \to T^*_2$):** First attempt failed (`0.298 vs 0.230`) due to `mu_src` offset leak; transporting the **centered Jacobian action + intrinsic shift** immediately cut MSE **`0.11391 -> 0.07107` (`-37.6%` zero-shot)** vs matched-count `Ctrl_RandomDelta(8) = 0.24216` (`3.41×` worse).
3. **Solved Closed-Loop Endogenous Disagreement → Native Inquiry → Cascading Lineage Revision (`Lab P2-E`, `lenobox`, [lab_p2e_closed_loop_inquiry.json](campaign18_p2_evidence/lab_p2e_closed_loop_inquiry.json)):**
   - Native question originated `32/32` on Ambiguous (`0/32` Identifiable FP, `0/32` NoisyTV FP), captured rare disambiguating events `32/32`, refuted wrong lineage `32/32`, and **automatically invalidated & revised dependent downstream $h_2$ `32/32` (`MSE 2.78641 -> 0.00000` vs `Passive = 2.78641`)**.
4. **Solved End-to-End Online Acquired GPU Forks (`cg_gpu_e2e_online.cu`, `x299 gpu1` RTX 5060 Ti, [cg_gpu_e2e_online.json](campaign18_p2_evidence/cg_gpu_e2e_online.json)):**
   - ZERO pre-loaded operators: `3.00` ops/root acquired organically from raw noisy streams + `32/32` online specializations, uploaded to VRAM, running single-warp (`32`-thread, zero-`__syncthreads`) Gillespie kernels in **`1.925 ms`** total GPU active time!
   - Matched-prefix GPU causal forks (`B=32`): `Full_Operand` achieved **`h2 = 0.00181`** vs `Ctrl_NoOperand = 0.17675` (**`97.7×`**), `E1_quiet = 191.0/200`, `E3_resumed_reacts = 23.0`, and **`h3_after_spec = 0.05200`** vs `Ctrl_NoSpecialize = 0.24099` (`4.63×`, `0.0` resumed reactions).

---

## Entry 005 — Wave 6: Unified `Continuum-G v3` 7-Epoch Continuous Life & Independent Hydrogen Audit (`T+1.3h`)

To close the single-runtime unification gap, we synthesized **`Continuum-G v3`** (`c18_p2/core/continuum_g_v3.hpp` + `c18_p2/apps/cg_v3_unified_life.cpp`) running ALL 7 developmental epochs in ONE continuous individual across `n=32` rotated $\mathbb{R}^{24}$ worlds.

- **Independent Hydrogen Adversarial Audit (`b14f1035`):** Caught 4 concrete flaws in the initial v3 draft: (1) Epoch 4 used ground-truth op probes instead of native disagreement detection + streamed rare-event assimilation; (2) Epoch 7 used an in-memory C++ copy instead of real `serialize`/`deserialize`; (3) Epoch 5 woke untouched old ops on `x_heldout`, causing eviction of `T1'(x_heldout)` (`0.05563` MSE); (4) Epoch 2 had 3 grounded nodes in `cg` vs 1 in `fk_d2`/`fk_d1`.
- **All 4 Audit Findings Resolved & Re-Verified ([cg_v3_unified_life.json](campaign18_p2_evidence/cg_v3_unified_life.json), `2.11 s`, `0` warnings):**
  - **Epoch 1:** `Ops = 3.00000`, `True NoisyTV FP = 0/32`.
  - **Epoch 2 (Matched Budget `19.9375 == 19.9375 == 19.9375`, symmetric pools):** `Earned Quiet = 32/32` (`0` post-quiet work); **`h2 = 0.00086`** vs `NoOp = 0.09494` (`110.4×`), `ParAdd* = 0.08951`, `Swap* = 0.09997`; **`h3 = 0.01990`** vs `D2Only = 0.08059` (`4.05×`), `D1Only = 0.17452` (`8.77×`).
  - **Epoch 3:** `Dist(5.0)` quiet `32/32` | `TinyCue(0.20)` woke `32/32`.
  - **Epoch 4 (100% native disagreement + 120-event rare-arrival stream + 50× flood):** `Q = 32/32`, `Refuted = 32/32`, `Cascaded = 32/32`, **Downstream $h_2$ MSE `0.41306 -> 0.10686` (`3.87×`)**; 50× flood drift `Protected = 0.00000` vs `Destructive = 5.42748`.
  - **Epoch 5 (2-level $T \to T' \to T''$, retrospective reinterpretation, selective endogenous wakeup):** `Gen-2 T'' = 32/32` (coexisting `T = 0.00008`, `T' = 0.00080`, `T'' = 0.00073`); `OldMem 0.06316 -> 0.00008` (`0.00000` drift); **`Endo Resumed = 32/32`, `2ndQuiet = 32/32`**, quiet `x_heldout -> T1'(x_h)` **`0.26115 -> 0.00121` (`215.8×`!)**.
  - **Epoch 6:** Experience-acquired Twins `TV = 0.43750` vs `0.00000` frozen.
  - **Epoch 7:** Real stream `serialize()` → `deserialize()` into brand-new instance → **`32/32` exact full-state FNV-1a hash parity** across Epochs 5–6!


---

## Entry 006 — Continuation Charter: Archive, P0 Integrity Hardening, & Wave 7 Breadth Labs (`T+1.5h`)

After reviewing the PI Scientific Review of PR #144 (`pullrequestreview-6588518960`), the PI Continuation Charter (`issuecomment-8300632086`), and the Owner Vivarium Clarification (`issuecomment-8300839481`):
1. **Immutable Archive:** Pushed tag `archive/c18-p2-wave1-6-9e744fc` at `9e744fc02055e3ed3d8e1d7d566f90d7df8babf1` before making any edits.
2. **All 3 P0 Defects Fixed & Tested (`cg_test_p0_integrity.cpp`, `4/4 PASS`):** Safe in-flight parent snapshot + unified `evict_one_if_full` (`T1`), 5-state `EpistemicStatusV3` non-propagation (`T2`), exact IEEE-754 bit-level `state_hash()` (`T3`), and `CGV3_V2` fail-closed `deserialize()` rejecting `8/8` corruptions (`T4`).
3. **Wave 7 Breadth-First Labs (0 GPU min):**
   - `Lab P2-G` (`m5`, Frontier A): Compact resumable continuations beat byte-matched `FlatPool` `7.10×` after 500-item flush and `7.24×` on generator-upgraded `T3(T2(T1'))` without starving new discoveries like `PinnedPool`.
   - `Lab P2-H` (`lenobox`, Frontiers C & D): Emergent moving-centroid `RendezvousField` + reciprocal content-dependent modulation $M_t$ (`0/32` self-confirm leaks).
   - `Lab P2-I` (`x299` CPU, Frontiers B & E): Zero-phase-controller generic `observe(x, y)`. First draft failed (`Auto-Spec = 0/32`) because a naive modulo-18 tail slice mixed `NoisyTV` outliers; replacing with outlier-proof local k-NN (`k=28`) immediately reached `Auto-Spec = 1.000`, `FalseWake = 0/32`, `Quiet1/2 = 32/32`.

---

## Entry 007 — Wave 8: Unified `Continuum-G v4`, Live `v3 -> v4` Migration, Nonlinear Domain, Scaling, & Hydrogen Audit (`6e79ae3a`) (`T+1.9h`)

1. **Synthesized `Continuum-G v4`** (`c18_p2/core/continuum_g_v4.hpp`) unifying compact continuations, emergent rendezvous, reciprocal modulation $M_t$, generic `observe(x, y)`, prospective self-selection, and explicit non-destructive `migrate_from_v3()`.
2. **Real Scientific Bug Caught During Wave 8B (`v3 -> v4` Migration):** First migration run hit `FalseWake = 32/32` because `v3` damped refractory as `exp(-2.2*r)` while `v4` used `exp(-1.0*r)` with a different propensity multiplier. Adding explicit refractory unit conversion + quiet-preservation clamping in `migrate_from_v3()` dropped `FalseWake` from `32/32` to **`0/32`** while preserving `32/32` exact rollback and `8.66×` prospective `v4` gain on upgraded depth-3 continuations (`0.01724` vs `Control_v3 0.14927`).
3. **Independent Hydrogen Adversarial Audit (`6e79ae3a`):** Caught 3 real P0 bugs (oracle `u0/u1/w_routine` leak in `Lab P2-H`, iterator invalidation UB in `try_specialize()` over `recipes`, incomplete `v4::state_hash()`) and 5 P1 bugs (self-echo via evicted intermediate parents, `migrate_from_v3` over-capacity & quietness guarantee, dead `mod_captured_buf`, unmatched capture count in `Lab P2-H`, FIFO wipeout in `RendezvousField`).
4. **All P0/P1 Audit Findings Resolved & Re-Verified:**
   - Zero-oracle online `Lab P2-H` with strictly matched `K=4` captures & `||M||=1.0`: **`Full 0.00028`** vs **`Ctrl_ShuffledContent* 0.05902` (`210.8×`)** vs `Frozen/NoRDV 0.27132` (`969×`).
   - Wave 8A (`cg_v4_integrated_study.json`): Prospective self-selection `0.00006` vs `NN 0.02929` (`488×`); post-200-flush D3 `0.01834` vs `FlatPool 0.34960` (`19.06×`); nonlinear (`tanh`/`sin`) 1-step `0.00177` & 2-step `0.04729` vs `NN 0.05814` (honest curvature limit).
   - Wave 8C (`lenobox` single-individual scaling): Tier 3 (`32 ops, 128 imag, 256 rec, 128 rdv`) uses **`242.1 KB` RAM**, **`3,476` useful constructions/s**, **`14.9 µs/observe`**, **`4.10 µs/dormant check`**.
5. **Drafted Persistent Evolvable Vivarium & 7-Day Proposal** at [CAMPAIGN_18_SEVEN_DAY_PROPOSAL.md](CAMPAIGN_18_SEVEN_DAY_PROPOSAL.md) (proposal only; awaiting owner approval).


---

## Entry 008 — Wave 9: Closing the Zero-Seed Integrated Imaginative Feedback Loop (`Continuum-G v5`) & Hydrogen Audit (`878e1a81`) (`T+2.3h`)

After [PI Review 6588685734](https://github.com/olostan/SynapticContinuum/pull/144#pullrequestreview-6588685734) proved that `v4` had `0/32` nonempty pools and `0` cross-lineage hits when given only ordinary `observe(x, y)` without harness `add_grounded()`, and [Issue #143 comment 8301133667](https://github.com/olostan/SynapticContinuum/issues/143#issuecomment-8301133667) deferred the 7-day vivarium launch in favor of closing integrated imagination first:
1. **Invented `Continuum-G v5`** (`c18_p2/core/continuum_g_v5.hpp`): zero-seed native grounding (crystallized law prototypes + cross-operator boundary states, bounded `max_grounded_slots=16`), persistent multi-hop `op_chain` & `lineage_root_id`, live-vs-retained rendezvous, integrated inquiry resolution + cascading revision, causal online $M_t$-gated capture, complete IEEE-754 `state_hash()`, and fail-closed `CGV5_V1` `serialize()`/`deserialize()`.
2. **Independent Hydrogen Adversarial Audit (`878e1a81`):** Caught 3 P0 issues (refuted-recipe resurrection leak, `deserialize()` missing exact vector-length/invariant checks, and inference-time `mod_bonus` vs structural specialization confound) and 4 P1 issues (missing `InquiryRecordV5` hash fields, NoisyTV inquiry false-resolution risk, RNG desync in `shuffle_mod_control`, shallow `T4` test). All resolved and verified (`cg_test_v5_integrity`: `5/5 PASS`, `0` warnings).
3. **Post-Audit Wave 9A (`cg_v5_zero_seed_loop.json`, `n=32`, PI seeds `190000..190031`, ZERO `add_grounded()`):**
   - `NonEmpty = 32/32`, `PosProp = 32/32`, `Quiet1 = 32/32`, `Reactions = 243.28`, `FalseWake+Op on 60x NoisyTV = 0/32`.
   - Integrated circuit firing in the SAME individual: `CrossHits = 94.75`, `Inquiries Opened = 32.00`, `Resolved = 2.78`, `Cascades = 1.69`, `ModUpdates = 94.75`, `Epistemic Leaks = 0`.
   - Causal online capture: **`Full = 3.53`** vs **`Shuffled = 0.16` (`22.6×`)**.
   - 2-step prospective self-selection: **`Full = 0.04490`** vs `Full(noModInf)/NoMod/NoImag = 0.06362` (**paired delta `+0.01872 ± 0.01081`, 95% CI `> 0`**) vs `Shuf = 0.05067`.


---

## Entry 009 — Wave 10: Epistemic Humility, Contextual Evidence, Online SourceModel, & Honest Matched-Threshold Structural Learning (`Continuum-G v6`) (`T+2.6h`)

Following PI Review `6588754516` and Valentyn's foundational principle that no external source holds absolute epistemic authority:
1. **Invented `Continuum-G v6`** (`c18_p2/core/continuum_g_v6.hpp`): separated immutable provenance (`PROV_RAW_RECEIVED`, `PROV_DERIVED_PROTOTYPE`, `PROV_IMAGINED_DERIVATION`) from revisable continuous belief log-odds, added per-endpoint contextual inquiry gates `(context_x_a, context_x_b)`, convergent geometric anti-echo (`pow(0.45, n)`), online prospective `SourceModel` reliability learning inside `observe()`, protected suppressed inquiry endpoints, and complete `CGV6_V1` serialization/hashing (including `rdv`, `unexplained_buf`, `mod_captured_buf`, all 13 counters, `rng` AND `shuffle_rng`).
2. **Self-Challenge + Independent Hydrogen Audit (`8065f50b`):** Caught and falsified an apparent `3.25×` structural learning win from our first Wave 10A run — caused by multi-vector `max` saturation (`65` vectors `> 0.22`), asymmetric `k=12` vs `k=28` thresholds, and `0.04` vs `0.08` capture gates — plus 5 P0 and 4 P1 code/test issues (mocked `BinaryOracle`, manual `SourceModel`, incomplete `CGV6_V1` IO). All resolved and verified under **`-fsanitize=address,undefined` (`4/4 PASS`)**.
3. **Final Zero-Rigging Wave 10A Results (`cg_v6_epistemic_structural_study.json`, `n=32`):**
   - **Demonstrated:** `0/640` lookalike false updates; online `SourceModel` `w_deceptive = 0.333` vs `w_independent = 0.667` (ZERO manual updates); `32/32` reversible recovery from 50× correlated spam vs `0/32` executed `BinaryOracle`; `5.78×` higher rank-1 capture precision (`54.2%` vs `9.4%` `Ctrl_ShuffledMod`); `25/32` asynchronous nonlinear `F1'` acquisition (`0.01852` vs `StatActive 0.05109` vs `Id 0.13397`).
   - **Honest Negative Preserved:** At strictly matched `best_e >= 0.04` & `k = 16`, unmodulated local k-NN (`NoMod / NoImag / Shuf / Full`) achieved identical `0.01852` structural `F1'` MSE, showing that rank-1 `M_vec` (`5.7%` recall) does not yet beat a 180-item novelty buffer on `6%`-frequency regimes.


---

## Entry 010 — Wave 11: Cumulative Integration (`Continuum-G v7`) & PSD Conflict Tensor $Q_t$ on Overlapping-Input Nonlinear Regimes (`T+4.8h`)

Following PI Review `6589151532`:
1. **Synthesized `Continuum-G v7`** (`c18_p2/core/continuum_g_v7.hpp`) restoring all cumulative capabilities (retrospective overlay, selective wakeup, compact continuation `materialize_recipe()` + generator-upgrade reopening, online `SourceModel` integrated into structural fitting, 3-level-safe lineage propagation & reopening, Trap A AND-context gate, Trap B content-based Sybil deduplication, populated `CGV7_V1` forward-fork checkpointing) AND replacing rank-1 $M_t$ with the **coordinate-covariant PSD conflict tensor $Q_t$** + branch-level lineage IDs.
2. **Diagnostic Discovery:** First Wave 11A run had `Q_t EffRank = 0.47` because `acquire_base_operators_from_buf()`'s `0.08` inlier claim threshold let `F1` swallow `F2`/`F3` samples. Tightening inlier claim to `0.018` + enabling lifelong base-op discovery + scale-invariant $s_Q(r) = (r^\top Q_t r)/(\text{tr}(Q_t)\|r\|^2)$ immediately lifted organic `Q_t EffRank` to `2.69`.
3. **Independent Hydrogen Audit (`19f65423`):** Caught 4 P0s (`update_source_reliability` dead code, `Ctrl_ReservoirStat` admission/`.back()` bug, 3-level/descendant bypass in `set_node_belief`, `nl==0` UB in `deserialize()`) and 4 P1s (double-buffering, `acq_thresh` asymmetry, Phase A stopping asymmetry, Trap A single-context falsification). All resolved and verified under ASan+UBSan (`5/5 PASS`).
4. **Final Zero-Asymmetry Wave 11A (`cg_v7_unified_psd_study.json`, `n=32`, Equal Memory `212`, Overlapping Input $x$, `use_mod = false`):**
   - **Regime A (`6%`):** `Full_v7_PSD` Precision/Recall `(78.1%, 38.3%)` vs spectrum-matched `ShufQ (14.0%, 12.5%)`; True `F1'` Acquired `6/32` vs `0/32` across all 4 controls; PURE Structural MSE **`0.05847`** vs strongest control `0.07204` (`-18.8%`).
   - **Regime B (`2.5%`):** `Full_v7_PSD` Precision/Recall `(87.5%, 39.7%)` vs `ShufQ (5.3%, 7.7%)`; True `F1'` Acquired `4/32` vs `0/32` across all 4 controls; PURE Structural MSE **`0.06265`** vs strongest control `0.07151` (`-12.4%`).
