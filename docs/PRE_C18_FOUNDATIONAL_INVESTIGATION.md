# Pre-Campaign-18 Foundational Investigation
## *Protected Speculative Construction, Intrinsic Trajectory Dynamics, & Locally Composable Continuous-Time Generators (Calibrated Closeout)*

**Branch:** `research/pre-c18-foundational-dynamics` (strictly isolated from `feat/c17-questioning-individual` / PR #140; branched from verified `main` `47b0d09`)  
**Investigators:** Valentyn (Project Owner & Research Collaborator); Neon (Autonomous Scientific Co-Investigator, Antigravity / Gemini Neon).  
**Preserved Immutable Milestones:**
- Wave 1 (`Exp F1–F7`): `archive/pre-c18-milestone1-80ee6c2` (`80ee6c2`)
- Wave 2 (`Exp G1–G4`): `archive/pre-c18-milestone2-cd7a66d` (`cd7a66d`)
- Wave 3 (`Exp H1–H2` initial commit): `archive/pre-c18-milestone3-2a0f98b` (`2a0f98b`)

**Resources Used:** CPU-only across `m5` (18c), `lenobox` (12c), and `x299` CPU (`0` GPU minutes used; zero modifications to `v4/`, `c13/`, `c15/`, `c16/`, `c17/`, or archived checkpoints). All original `.cpp` sources and raw `.json` evidence files are preserved unchanged; this document reflects the **PI closeout documentation and provenance calibration** (`PRR_kwDOVUSs0M8AAAABiEBQPw`).

---

## 1. Diagnosis: Why Living Individuals Remained Largely Reactive Across C13–C17

Across Campaigns 13–17, we built increasingly sharp local mathematical laws — yet both `CH-Life-01` and `CH-Life-02` (4.75h, `0` live Rashomon openings under original strided indexing) remained **largely reactive**. Challenging `Continuum-Q` (`c17/`) exposed three structural limitations:

1. **Separation of Coupled Dynamics (`V4`) from Operator Geometry (`C15–C17`):**
   - `V4` explored coupled endogenous dynamics (`SignificanceField`, Kuramoto CTC, cross-trajectory collisions, `ReflectiveInterestField`), but accumulated severe architectural complexity without clean operator/counterfactual geometry.
   - `C15–C17` achieved modular GPU-native operator/fiber prototypes, but operated as passive chart tables sitting at 0 Hz unless `observe()` or the host harness explicitly enqueued work. Moreover, while `C17` structurally copied trunks/gates/twins/generators from `C16`, its prediction/update path did not functionally preserve those capabilities (see calibrated C17 report).
2. **Premature Conflation of Hypothesis Generation with Validation:**
   - Demanding retrospective fit validation *before* a candidate hypothesis may exist prevents the system from entertaining novel *"What if $A \to D$?"* possibilities that cannot be verified on past data.
   - Conversely, propagating speculative updates destructively into shared parameters corrupts grounded beliefs whenever a speculative analogy is false.
3. **Transformations as Inert Table Entries Rather Than First-Class Dynamical Objects:**
   - Sensory states $(x, y)$ lived in $\mathbb{R}^D$, while acquired operators lived in an inert lookup table that could neither propagate perturbations to related contexts nor compose into novel activation trajectories.

---

## 2. Wave 1 — Dual-Space Operator Field Pilots (`Exp F1`–`Exp F7`)

*Preserved at `archive/pre-c18-milestone1-80ee6c2` | Sources: [`research/pre_c18/`](../research/pre_c18/) | Raw JSON: [`docs/pre_c18_evidence/`](pre_c18_evidence/)*

### Implemented Mechanism vs. Conceptual Proposal
- **Proposed Principle:** Separate grounded belief ($\mathcal{B}$) from a bounded, decaying speculative workspace ($\mathcal{S}$) where experienced operator shifts $(\Delta \tau_{\text{add}} = \tau' - \tau,\; R_{\text{mul}} = \tau'\tau^+)$ couple to related structured memories via intrinsic subspace overlap $C(\tau_m, \Delta \tau)$ to generate novel candidates $\tilde{\tau}_m^{(\text{add})} = \tau_m + \Delta \tau_{\text{add}}$ and $\tilde{\tau}_m^{(\text{mul})} = R_{\text{mul}}\tau_m$.
- **What Was Actually Implemented in Wave 1 Fixtures:** Controlled CPU pilots on prespecified batches (`F1`, `F2`, `F4`, `F6`, `F7`) and cached stationary prose streams (`F3`, `F5`), using read-only/separate arrays for grounded baselines and fixed sweep loops (`40` sweeps in `F7`).

### Wave 1 Empirical Record & Calibrated Limitations

| Exp & Host | What Was Actually Tested | Observed Raw Metrics | Critical Scope, Confounds, & Invalidated Metrics |
|---|---|---|---|
| **Exp F1** (`m5`, `n=24`, [JSON](pre_c18_evidence/exp_f1_competing_principles.json)) | Novel $A \to D$ candidate comparison: `C17 Peer`, `RandSpec`, `Dual-Space`, `FactorGraph`, `NeuralWM` | `C17 Peer`: `0/24` wake, `MSE 0.8001`. `RandSpec`: `0.8957`. `Dual-Space`: `24/24` wake, `cos=0.999`, `MSE=0.0049`, `0/24` orth FP, `2/24` `NoisyTV` FP (train-$R^2$). `FactorGraph`/`NeuralWM` destructive update: `+0.8043` / `+1.2786` corruption. | **Invalidated metric:** `Dual-Space`'s `0.0000` grounded corruption (`exp_f1_competing_principles.cpp` ~line 338) subtracts the same evaluation from itself (tautologically zero; isolation by construction, not an empirical state-integrity test). **Comparator confound:** `FactorGraph` and `NeuralWM` used direct destructive updates rather than shadow/reversible buffers; C18 must test shadow/reversible competitors fairly. |
| **Exp F2** (`lenobox`, `n=24`, [JSON](pre_c18_evidence/exp_f2_zero_error_speculation.json)) | Candidate availability under zero prediction error (1-hop & 2-hop additive differences) | Best-of-set cosine vs constructed targets: 1-hop `0.9940` (`24/24` vs Rand `0.6261`); 2-hop `0.9903` (`24/24`) vs `0/24` without 2-hop & Rand `0.4966`. | **Scope:** Selects an externally specified base chart, enumerates pairwise differences and 2-hop candidates, and scores best-of-set cosine against constructed targets. Demonstrates **candidate availability**, NOT relevance-guided selection or native question generation. Grounded array is read-only by construction; false-candidate fraction (`>75%`) reflects the constructed harness pool. |
| **Exp F3** (`x299`, [JSON](pre_c18_evidence/exp_f3_real_prose_shifts.json)) | Additive temporal operator shifts (`tau_mid - tau_early`) on 5 cached `D=256` prose streams | **Null/Negative:** `0/4` structured prose streams improved (`CONJ 0.2934 vs 0.2933`, `HSTB 0.1860 vs 0.1855`). | Shows naive additive temporal-window shifts did not improve held-out prediction on these stationary prose streams. Does **not** prove no transferable dynamics exist in real language. |
| **Exp F4** (`m5`, `n=24`, [JSON](pre_c18_evidence/exp_f4_dynamical_field.json)) | Fixed-horizon (`T=120`) coupled sweep, 85% false-candidate storm, & Additive vs Multiplicative algebraic boundary | Part A: `24/24` $M_1, M_2$ wake (`cos=1.000`), `0/24` orth FP, `24/24` decay to quiet. Part B: `0.175` repeat rate, `24/24` damped quiet. Part C: Add fails on rotations (`0.296` vs Mul `0.704`); Mul fails on additive (`0.471` vs Add `1.000`). | Part A used oracle $B_{\text{ops}}$; grounded state is isolated by construction; Part B's 85% false-candidate ratio is harness-supplied. Part C cleanly illustrates why additive-only or multiplicative-only actions are algebraically incomplete. |
| **Exp F5** (`x299`, [JSON](pre_c18_evidence/exp_f5_prose_uncertainty_spec.json)) | Uncertainty-gated cross-story blending on cached `D=256` prose (`n_init=24`) | **Null/Negative:** `4/4` structured streams (`CONJ`, `LIN`, `HSTA`, `HSTB`) selected `NONE` (`Delta = +0.0000`); only `SHUF` improved `-0.0086` via mean shrinkage. | Honest null for cross-story linear blending on these streams; does **not** prove unrelated prose subspaces are disjoint in general. |
| **Exp F6** (`lenobox`, `n=24`, [JSON](pre_c18_evidence/exp_f6_dynamic_significance.json)) | Bounded candidate ranking (`B_spec = 4/20` slots) across supplied clusters | Recall of target cluster: `Uniform 0.250`, `MagnitudeNovelty 0.000`, `SignificanceCoupled 1.000`, `24/24` cluster flip. | **Scope:** Supplies coherence/leverage/interest clusters directly and scores using them — a **ranking fixture**, NOT organically acquired interests. |
| **Exp F7** (`m5`, `n=24`, [JSON](pre_c18_evidence/exp_f7_end_to_end_autonomous_field.json)) | Batch-fitted Dual-Action field across 40 fixed host-wide sweeps with supplied pulse | **W1 Add:** `24/24` wake, `0.7893 -> 0.0014`. **W2 Rot:** `24/24` wake, `1.1553 -> 0.4896` (rank-limited on $\text{Im}(W_1)$). **W3 False Analogy:** `0/24` prospective false adopt. **W4 Quiet:** `0/24` orth FP, `0/24` `NoisyTV` FP (via conditional LOO $R^2$). | **Invalidated metric:** Grounded corruption (`0.000000`, `exp_f7_end_to_end_autonomous_field.cpp` ~line 296) literally subtracts the same evaluation from itself — tautologically zero, NOT empirical state-integrity verification (distinguish from the separate `0/24` prospective false-adoption check). **Scope:** Fits prespecified batches and runs 40 fixed host-wide sweeps with a supplied pulse and a single supplied probe selecting a candidate; avoids explicit destination `enqueue`, but is NOT a self-scheduling persistent field, native inquiry, or proof of recursively created opportunities. |

---

## 3. Wave 2 — Intrinsic Trajectory-Shape Pilots (`Exp G1`–`Exp G4`)

*Preserved at `archive/pre-c18-milestone2-cd7a66d` | Sources: [`research/pre_c18/wave2_flows/`](../research/pre_c18/wave2_flows/)*

### Implemented Mechanism vs. Conceptual Proposal
- **Proposed Principle:** Acquire trajectory-shape generators in a local orthonormal frame $(\hat{e}_1, \hat{e}_2, \hat{e}_3)$ (Frenet-Serret-like) to extrapolate patterns (e.g., `1,2,3,4 -> 11,12,13 -> 14`, arcs, spirals, helices) into unseen regions within one medium where observed states and speculative rollouts carry distinct provenance.
- **Important Calibrations:** A discrete rank-limited Frenet-like frame has geometric degeneracies (zero velocity/curvature) and is equivariant under rigid transformations in the tested curve class, **not** universally coordinate-free. In `G2`/`G4`, operators/flows and resonant paths were preconstructed/planted rather than organically acquired.

### Wave 2 Empirical Record & Calibrated Limitations

| Exp & Host | What Was Actually Tested | Observed Raw Metrics | Critical Scope & Confounds |
|---|---|---|---|
| **Exp G1** (`m5`, `n=24`, [JSON](pre_c18_evidence/exp_g1_flow_shape_medium.json)) | Prefix extrapolation on presegmented linear, circular arc, & spiral curves in unseen regions/planes of $\mathbb{R}^{24}$ | `VField`: `0.00000` 2-step MSE across the 3 prescribed geometries, `24/24` prefix-fit match, `0/24` `NoisyTV` FP vs `MLP` (`15.2–16.3`) and `Pers` (`0.067–0.113`). | Supports intrinsic prefix extrapolation on clean prescribed constant-similarity curves from presegmented examples. Does **not** establish arbitrary distributed shapes, organic flow segmentation, or general nonlinear continuous-time closure. |
| **Exp G2** (`lenobox`, `n=24`, [JSON](pre_c18_evidence/exp_g2_silence_resonance.json)) | 2-flow rollout chaining over 6 preconstructed flows toward a planted distant memory $M_{\text{distant}}$ | `UnifiedFlowChain`: `24/24` hit vs `0/24` 1-flow & `0/24` random walk; `0/24` false hits on 10 distractors; grounded array unwritten (`0.000000`). | Preconstructed flows and planted path in a small 36-pair pool; grounded array is read-only by construction. Not an organically acquired imagination engine. |
| **Exp G3 & G3b** (`x299`, [G3](pre_c18_evidence/exp_g3_prose_flow_check.json), [G3b](pre_c18_evidence/exp_g3b_prose_mean_control.json)) | Local trajectory extrapolation vs `Mean3` and `GlobalMean` controls on cached `D=256` prose | **Confound caught:** `G3`'s drop on `SHUF` (`0.782 -> 0.512`) was regression-to-mean (`Mean3 = 0.505`). Against `Mean3`, 2-param `FrenetFlow` beat `Mean3` on `3/4` structured streams (`LIN 0.340 vs 0.399`, `HSTA 0.229 vs 0.277`, `HSTB 0.395 vs 0.426`) and beat `GlobalMean` on `1/4` (`HSTA 0.229 vs 0.246`), while `GlobalMean` beat `FrenetFlow` on `CONJ`, `LIN`, `HSTB`. | Valuable mean-control diagnostic showing ambient position baselines remain strong on stationary prose. Does **not** imply real-stream reflective speculation or broad real-world grounding. |
| **Exp G4** (`m5`, `n=24`, [JSON](pre_c18_evidence/exp_g4_helix_and_guided_silence.json)) | Noisy 3D helix (`sigma=0.04`) extrapolation + affinity-guided 12/576 rollout selection on preconstructed flows | Noisy 3D helix: `Pers 0.0801`, `Frenet2D 0.0191`, `Frenet3D_Torsion 0.0140`. Guided `12/576`: `AffinityGuided_12 = 24/24` vs `Uniform_12 = 0/24` (`0/24` distractor FP). | Preconstructed flows and planted resonant path; illustrates support-guided pruning over exhaustive enumeration, not organic acquisition. |

---

## 4. Wave 3 — Conditional Distributed-Shape Composition & Blind Retrieval Pilots (`Exp H1`–`Exp H2`)

*Preserved at `archive/pre-c18-milestone3-2a0f98b` | Sources: [`research/pre_c18/wave3_shapes/`](../research/pre_c18/wave3_shapes/)*

Wave 3 tested where discrete fixed-step Frenet breaks and piloted locally supported continuous-time generators integrated with RK2. **Critical distinction between what was implemented vs. proposed:**

- **What `exp_h1_distributed_shapes_stress.cpp` Actually Implemented:**
  - Fits dense affine rate matrices with **binary coordinate-axis masks** learned from velocity energy, using **separately supplied** `ZA`, `ZB`, and `ZNL` training trajectories on **disjoint fixed coordinate blocks** (`0..5`, `6..11`, etc.).
  - It does **NOT** learn a generic orthonormal subspace $U_k$, does **NOT** discover factors in entangled mixtures, and does **NOT** establish equivariance under dense rotations.
  - The nonlinear regime (`R4`) fits an **affine approximation** on the nonlinear trajectory — NOT a learned nonlinear generator.
  - Composition in `R2` is **prefix-gated addition on disjoint coordinate support**, NOT genuine nonorthogonal interaction with interference.
  - In `R3`, dimensions `6..15` (`10/24 ≈ 41.7%`) are masked out and error is scored **only on dimensions `0..5`** — NOT "35% arbitrary partial observation" and NOT reconstruction of missing components.
  - **Comparator Confounds:** `GlobalDMD` concatenates separate trajectories into one sequence before fitting, introducing spurious cross-boundary derivative samples. The fixed-coefficient `Frenet2D` comparator ignores `dt` and is not a freshly optimized continuous-time/geometric baseline.
- **What `exp_h2_blind_resonance_50mems.cpp` Actually Implemented:**
  - Uses **12 hand-constructed** `LocalCT` generators (not acquired), an externally chosen `mems[0]` with active coordinate blocks `0` and `1`, and a planted `mems[1]` generated by `gens[0] + gens[2]` at `dt = 1.2` plus noise.
  - Top-4 energy overlap necessarily includes both planted generators, then enumerates all `6` pairs × `2` durations (`12` rollouts) including the exact planted pair and duration; the `Random_15` comparator uses a different search space/time policy.
  - The ranker receives **no target direction input** (a genuine positive property), but the experiment is **conditional support-guided retrieval on a deliberately realizable geometry** — NOT spontaneous initiation, learned generator discovery, scalable local resonance (it performs a full scan of all 49 memories per rollout), or an epistemically meaningful question. The grounded memory array is never written (zero corruption by construction), and random isotropic distractors are easy nulls.

### Wave 3 Empirical Record (Historical Raw Values Preserved, Strictly Qualified)

| Exp & Host | Observed Raw Metrics (Preserved Unchanged) | Calibrated Interpretation |
|---|---|---|
| **Exp H1** (`m5`, `n=24`, `D=24`, [JSON](pre_c18_evidence/exp_h1_distributed_shapes_stress.json)) | `R1` Nonuniform $\Delta t$: `Pers 0.1670`, `Frenet2D 0.1115`, `GlobalDMD 0.0236`, `CT_Local 0.0303`. `R2` Disjoint Overlap $A+B$: `Pers 0.2269`, `Frenet2D 0.0917`, `GlobalDMD 0.1698`, `CT_Local 0.0280`. `R3` Masked dims `6..15` (`10/24`), scored on `0..5`: `Pers 1.0947`, `Frenet2D 0.4544`, `GlobalDMD 0.3013`, `CT_Local 0.0850`. `R4` Nonlinear Tanh (affine approx): `Pers 0.0341`, `Frenet2D 0.0264`, `GlobalDMD 0.1137`, `CT_Local 0.0193`. `R5` NoisyTV FP: `0/24`. | **Conditional composition pilot only.** Superiority ratios are confounded by `GlobalDMD`'s cross-boundary concatenation and `Frenet2D`'s fixed-step assumption; **do not infer a decisive DMD falsification** (and note `GlobalDMD` still beat `CT_Local` on `R1`: `0.0236` vs `0.0303`). C18 must benchmark properly pooled within-episode transitions, matched capacity/regularization, Block/Mixture-DMD, and rotated/entangled overlapping supports with interference. |
| **Exp H2** (`lenobox`, `n=24`, `D=24`, [JSON](pre_c18_evidence/exp_h2_blind_resonance_50mems.json)) | `SingleGen = 0/24`, `Random_15 = 2/24`, `InteractingCT_12 = 24/24`, `distractor_fp_48 = 0`, `grounded_corruption = 0`. | **Conditional support-guided retrieval** on hand-constructed generators and planted realizable geometry (no target direction supplied to ranker). Grounded corruption is zero by construction (array never written). Future controls require near-miss reachable distractors, false analogies, fair matched-budget priors, and prospective consequences. |

---

## 5. Reproducibility: Exact Compile/Run Commands & Data Provenance

All 14 experiments are standalone C++17 CPU programs requiring only standard `<cmath>`, `<vector>`, `<random>`, `<fstream>`, `<algorithm>` (zero GPU or external library dependencies). From repository root:

```bash
# Wave 1 (m5 / lenobox / x299 CPU)
g++ -O2 -std=c++17 research/pre_c18/exp_f1_competing_principles.cpp -o /tmp/exp_f1 && /tmp/exp_f1 docs/pre_c18_evidence/exp_f1_competing_principles.json
g++ -O2 -std=c++17 research/pre_c18/exp_f2_zero_error_speculation.cpp -o /tmp/exp_f2 && /tmp/exp_f2 docs/pre_c18_evidence/exp_f2_zero_error_speculation.json
g++ -O2 -std=c++17 research/pre_c18/exp_f3_real_prose_shifts.cpp -o /tmp/exp_f3 && /tmp/exp_f3 docs/pre_c18_evidence/exp_f3_real_prose_shifts.json
g++ -O2 -std=c++17 research/pre_c18/exp_f4_dynamical_field.cpp -o /tmp/exp_f4 && /tmp/exp_f4 docs/pre_c18_evidence/exp_f4_dynamical_field.json
g++ -O2 -std=c++17 research/pre_c18/exp_f5_prose_uncertainty_spec.cpp -o /tmp/exp_f5 && /tmp/exp_f5 docs/pre_c18_evidence/exp_f5_prose_uncertainty_spec.json
g++ -O2 -std=c++17 research/pre_c18/exp_f6_dynamic_significance.cpp -o /tmp/exp_f6 && /tmp/exp_f6 docs/pre_c18_evidence/exp_f6_dynamic_significance.json
g++ -O2 -std=c++17 research/pre_c18/exp_f7_end_to_end_autonomous_field.cpp -o /tmp/exp_f7 && /tmp/exp_f7 docs/pre_c18_evidence/exp_f7_end_to_end_autonomous_field.json

# Wave 2 (m5 / lenobox / x299 CPU)
g++ -O2 -std=c++17 research/pre_c18/wave2_flows/exp_g1_flow_shape_medium.cpp -o /tmp/exp_g1 && /tmp/exp_g1 docs/pre_c18_evidence/exp_g1_flow_shape_medium.json
g++ -O2 -std=c++17 research/pre_c18/wave2_flows/exp_g2_silence_resonance.cpp -o /tmp/exp_g2 && /tmp/exp_g2 docs/pre_c18_evidence/exp_g2_silence_resonance.json
g++ -O2 -std=c++17 research/pre_c18/wave2_flows/exp_g3_prose_flow_check.cpp -o /tmp/exp_g3 && /tmp/exp_g3 docs/pre_c18_evidence/exp_g3_prose_flow_check.json
g++ -O2 -std=c++17 research/pre_c18/wave2_flows/exp_g3b_prose_mean_control.cpp -o /tmp/exp_g3b && /tmp/exp_g3b docs/pre_c18_evidence/exp_g3b_prose_mean_control.json
g++ -O2 -std=c++17 research/pre_c18/wave2_flows/exp_g4_helix_and_guided_silence.cpp -o /tmp/exp_g4 && /tmp/exp_g4 docs/pre_c18_evidence/exp_g4_helix_and_guided_silence.json

# Wave 3 (m5 / lenobox CPU)
g++ -O2 -std=c++17 research/pre_c18/wave3_shapes/exp_h1_distributed_shapes_stress.cpp -o /tmp/exp_h1 && /tmp/exp_h1 docs/pre_c18_evidence/exp_h1_distributed_shapes_stress.json
g++ -O2 -std=c++17 research/pre_c18/wave3_shapes/exp_h2_blind_resonance_50mems.cpp -o /tmp/exp_h2 && /tmp/exp_h2 docs/pre_c18_evidence/exp_h2_blind_resonance_50mems.json
```

### Real Prose Binary Data Provenance (`Exp F3`, `F5`, `G3`, `G3b` on `x299`)
Cached `D=256` `float32` embedding streams from prior Campaigns 09–10 (`llama.cpp` cached prose worlds on `/mnt/work/v4_scratch/`):

| Stream File | SHA-256 |
|---|---|
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin` | `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153` |
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin` | `fdd89e30cd86b6d43301ff837bd63b9da5056dab93a43154016d8b165722e88f` |
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin` | `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153` |
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin` | `129993d465126c47cd5e750cc942e65cb1f7df441fdff4ebbe514331b9cfa1f9` |
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin` | `176e63c3421f6441d5bafb7f80ce3aa8487976e3e3b25f4e3521a9717d3e3153` |
| `/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin` | `a7566a0ff660dbfb019cd8ae0a579064dc16bb209cf51e256f1ba0f80f9b0140` |
| `/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin` | `30cb5588ef880baa6cec865c99469e652fbf51735f840fd6121e1313344f0a49` |
| `/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin` | `811d5639ec2858cc4dedb89a2ed57aea5c1c1b47bea2cd58ff2367afd30b4c4f` |
| `/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin` | `6edf39fb74f19f1cea690d5aa64900d8586b5ec0b901bdb2b2fb01f8c8e8b54f` |
| `/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin` | `4c88f51a4732842214db749b59b52eb4671fd4ebc0532839c6dc79e902ed5a8b` |

*(Note: `conj_prev.bin`, `lin_prev.bin`, and `shuf_prev.bin` share the identical base-context hash `176e63c3...`, as constructed in Campaign 09.)*

---

## 6. Durable Scientific Handoff

For the complete, calibrated **Campaign 18 Scientific Handoff** — including the distinction between implemented pilots and proposed principles, honest counterarguments, `V4` $\leftrightarrow$ `C15–C17` heritage calibration, operational taxonomy of prediction/imagination/speculation/questioning/understanding, competitive alternatives, and Campaign 18 research priorities — see [`docs/CAMPAIGN_18_SCIENTIFIC_HANDOFF.md`](CAMPAIGN_18_SCIENTIFIC_HANDOFF.md).
