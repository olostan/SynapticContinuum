# EXP-0010 WP04-KC — Knowledge Compilation into Native SynapticContinuum Computational Structures (Design & Bounded Preflight)

**Status:** `READY FOR WP04-KC DESIGN REVIEW` (Design, manifest, runnable scaffold, `9/9` WP04-KC + `5/5` WP03-A1 = `14/14` unit tests passing, and bounded `40.38 s` discovery-only preflight complete; full pilot **NOT yet executed**, awaiting PI scientific review and owner compute release; existing cached models preserved, zero downloads/deletions; Track B agenda preserved independently).  
**Branch:** `experiment/exp-0010-wp04-kc` (branched cleanly from merged `main@af214c8`).  
**Teacher (Compile-Time Only):** Cached `mlx-community/Qwen3.5-27B-4bit` (`45797d2985a12c55e6473686e9ea91b95e959553`) via replaceable `TeacherAdapter` (`src/wp04_kc_evidence.py`). **Zero runtime teacher dependence** (certified in isolated subprocess blocking `mlx`/`mlx_lm`/`torch`/`transformers`/`huggingface_hub`).  
**Proposed Pilot Budget:** **`<= 60 min` compute / `<= 90 min` wall** on Apple M5 Pro 64 GB, single heavy workload (profiled projection: **`50.86 min` compute** = `2.22 min` teacher extraction + `48.64 min` multi-arm/multi-seed compilation; peak Metal **`14.57 GB`** during compile-time extraction only, `< 0.5 GB` during compilation & runtime).

---

## 1. Central Scientific Question & Shift from WP03-A1

WP03-A1 (PR #32, merged at `af214c8`) established a clean mixed/negative result for **single-layer sparse export** from `Qwen3.5-27B-4bit`: sparse `L=47` heads achieved selective $F$-over-$M$ shift (`+1.43`) but failed `>= 25 pp` transfer (`2.8%`), while `16D` residual patches hit `26.7%–50.0%` at the cost of failing `<= 5 pp` specificity (`12.5–18.8 pp`).

**WP04-KC pivots from isolating detachable pretrained layers to Knowledge Compilation:**
> **Central Question:** Can distributed learned conditional and causal relationships from a pretrained model be *compiled* into a **native SynapticContinuum computational structure**—preserving non-layered, asynchronous, indirect receptive dynamics, heterogeneous timescales, and teacher-free local adaptation—without preserving the teacher's architecture or requiring the teacher at runtime?

We explicitly reject novelty-by-terminology: behavioral distillation (`A2`) is a first-class baseline and possible tool. WP04-KC tests whether **internal multi-layer trajectory geometry** (`A3`) and **counterfactual / intervention-contrast consistency** (`A4`, `A5`) provide measurable gains in compositional generalization, counterfactual fidelity, persistence across idle intervals, or teacher-free local rule revision beyond matched-budget scratch (`A1`), behavior-only distillation (`A2`), geometry/marginal-preserving shuffled teacher evidence (`A6`), and a parameter-matched conventional synchronous GRU (`A7`). A negative or mixed outcome is a first-class scientific result.

---

## 2. Independent Exploration of Alternative Native Substrates & Compilation Algorithms

Rather than locking into conventional layered neural networks, fixed low-rank operators, or linguistic concept nodes, we evaluated **four genuinely distinct native substrate families**:

| Candidate Substrate | Core Computational Organization | Vision Alignment | Primary Risk / Limitation | Pilot Role |
|---|---|---|---|---|
| **S1 — Asynchronous Receptive Field (`ARF`)** | $N$ autonomous units with heterogeneous fast/slow timescales $(\tau_a, \tau_r)$, local modulator $m_i$, thresholded sparse emission into a signal medium, bounded top-$K$ ligand-receptor matching $(q_j, s_i)$, local mutable rules $\theta_i$, and unit-local three-factor eligibility adaptation. | Native non-layered, indirect reception (no explicit node addressing / dense broadcast), genuine idle quiescence, heterogeneous time, local plasticity. | Non-differentiable discrete top-$K$ / threshold routing makes naive backprop mismatched. | **Selected primary pilot target** (solves discrete mismatch via derivative-free compilation directly on exact `ARF`). |
| **S2 — Dynamic Associative Patchwork (`DAP`)** | Overlapping local modern-Hopfield / energy-attractor patches with asymmetric temporal transitions and heterogeneous leak rates. | Strong dormant cue reactivation and attractor completion. | Standard Hopfield updates are synchronous global dot-products; local rule reversal risks catastrophic interference across shared attractors. | Deferred alternative if `ARF` fails idle persistence. |
| **S3 — Stochastic Micro-Process Ecology (`MPE`)** | Copycat/Chemical-Reaction-Network-like discrete/continuous rewrite rules firing asynchronously via event-queue priority/salience budgets. | Naturally event-driven, non-layered, and composable. | Pure symbolic patterns risk hand-coded task leakage; continuous-signature reaction rules converge mathematically to sparse-firing `ARF`. | Sparse thresholded packet emission & bounded energy/activity absorbed into **S1 (`ARF`)**. |
| **S4 — Heterogeneous-Timescale State-Space Micro-Units (`HSM`)** | Continuous-time coupled micro-oscillators / diagonal SSM units with phase-amplitude gating. | Clean continuous-time math and multi-timescale integration. | Structurally close to conventional SSMs/CTMs with fixed dense coupling matrices rather than indirect receptive interactions. | Represented conceptually by conventional recurrent competitor **`A7` (`GRU`)**. |

### Compilation Strategies (Offline Compiler vs. Native Runtime)

We enforce a hard architectural boundary between **external offline compilation** (compile-time ONLY; reads ONLY the frozen portable `EvidenceBundle`, NEVER calls the teacher) and **native runtime execution & adaptation** (teacher-free, backprop-free, unit-local dynamics only):

1. **C1 — Behavior-Only Distillation (`A2`):** Fits `ARF` initial parameters to teacher soft predictive distributions $H(p_{\text{teacher}}, p_{\text{ARF}})$ on `compile_train`.
2. **C2 — Coordinate-Free Internal Trajectory Alignment (`A3`):** Adds centered linear CKA alignment $1 - \text{CKA}(H_{\text{ARF}}, H_{\text{teacher}})$ between the `ARF` final field-state relational Gram matrix and the teacher's compressed multi-layer depth-quantile trajectory. **No layer-to-layer weight copying, no Qwen layer coordinates, no rank-16 mandate.**
3. **C3 — Causal / Counterfactual Intervention-Consistency Compilation (`A4`, `A5`):** Over minimal counterfactual pairs $(a, b)$ differing in exactly one causal factor ($C$, $R$, or $P$), constrains both the `ARF` output counterfactual shift $(p_{\text{ARF}}(b) - p_{\text{ARF}}(a))$ to match $\Delta p_{\text{teacher}}(a, b)$ AND the relative `ARF` field-state sensitivity $\|h_{\text{ARF}}(b) - h_{\text{ARF}}(a)\|$ to match the teacher's internal counterfactual shift magnitude $\|\Delta h_{\text{teacher}}(a, b)\|$.
4. **Why Derivative-Free Antithetic ES (`src/wp04_kc_compiler.py`)?** Because `ARF` uses discrete firing thresholds and bounded top-$K$ receptive matching, optimizing a smoothed differentiable surrogate would create a compile-vs-runtime mismatch. Antithetic Evolution Strategies with Adam updates optimizes the **exact, unsmoothed `ARF` physics** directly (`0.264 ms` per episode evaluation in pure NumPy).

---

## 3. Native Substrate Specification: Asynchronous Receptive Field (`ARF`)

Implemented in [src/wp04_kc_substrate.py](src/wp04_kc_substrate.py) (`ARFConfig`, `AsynchronousReceptiveField`). Zero layers, zero fixed edges, zero concept/word nodes, zero answer-label receptors:

- **Physical Ownership (Unit $i \in \{0,\dots,N-1\}$):**
  - States: active $a_i \in [-4, 4]^d$, residual trace $r_i \in [-4, 4]^d$, local modulator $m_i \in [-1, 1]^2$, local eligibility $z_i \in [-4, 4]^d$.
  - Mutable parameters (all clipped to $[-3, 3]$, thresholds $\vartheta_i \in [0.05, 2.5]$): heterogeneous timescales $\tau_{a,i} \in [0.8, 3.0]$, $\tau_{r,i} \in [1.5, 24.0]$ ticks; sensory drive $U^{\text{sens}}_i \in \mathbb{R}^{d \times d_{\text{obs}}}$; local rule $(W_i \in \mathbb{R}^{d \times d}, b_i \in \mathbb{R}^d)$; receptor descriptor $q_i \in \mathbb{R}^{d_s}$; emission signature $s_i \in \mathbb{R}^{d_s}$; modulation rule $M_i \in \mathbb{R}^{2 \times 3}$; shared readout weight $V^{\text{out}}_i \in \mathbb{R}^{C \times d}$.
- **Causal Tick Dynamics:**
  1. *Thresholded sparse emission:* Unit $i$ emits packet $(\hat{s}_i, p_i = \tanh(W_i a_i + b_i))$ into medium $\mathcal{P}_t$ iff $\|a_i\|_2 + 0.5\|U^{\text{sens}}_i o_t\|_2 > \vartheta_i \exp(-0.5 m_{i,0})$. During idle ticks with weak input, units can go **quiescent** (zero emissions) while $r_i$ retains slow state.
  2. *Bounded indirect top-$K$ receptive match ($K=4 \ll N$, no self-reception):* Receiver $j$ computes $\kappa_{j,i} = \max(0, \hat{q}_j^\top \hat{s}_i - 0.05)$ over $i \in \mathcal{P}_t \setminus \{j\}$, retains at most top-$K$ packets, normalizes by $\max(1, \sum \kappa_{j,i})$, and computes $u^{\text{rec}}_j = \sum \tilde{\kappa}_{j,i} p_i$.
  3. *Heterogeneous-timescale update:*
     $$a_j(t+1) = \text{clip}\!\big(\lambda_{a,j} a_j(t) + (1-\lambda_{a,j})(1+0.4 m_{j,0})\tanh(W_j(a_j + u^{\text{rec}}_j + 0.5 r_j) + U^{\text{sens}}_j o_t + b_j)\big)$$
     $$r_j(t+1) = \text{clip}\!\big(\lambda_{r,j} r_j(t) + (1-\lambda_{r,j}) a_j(t+1)\big)$$
     $$m_j(t+1) = \text{clip}\!\big(\lambda_m m_j(t) + (1-\lambda_m)\tanh(M_j[\|a_j(t+1)\|_2, \|u^{\text{rec}}_j\|_2, \|a_j(t+1)-r_j(t)\|_2])\big)$$
     $$z_j(t+1) = \text{clip}\!\big(\lambda_z z_j(t) + (1-\lambda_z)(a_j(t+1) + 0.5 r_j(t+1))\big)$$
- **Teacher-Free Local Runtime Adaptation (`local_adapt_step`):** Upon receiving environment outcome discrepancy $\delta = y_{\text{env}} - \hat{p}$, unit $j$ updates **only its own local** $V^{\text{out}}_j$ and $b_j$ using its own eligibility $z_j$ gated by $\sigma(m_{j,1})$ — **zero backprop, zero cross-unit gradient chain, zero teacher.**
- **Compact Portable Artifact (`sc_compiled_artifact_v1`):** `arf_weights.npz` + `artifact_manifest.json` with SHA-256 tamper verification (`17.8 KB` for `N=16, d=8`; `~26 KB` for `N=24, d=8`).

---

## 4. Task Family: Hidden-Mechanism Causal Relay (`HMCR`)

Implemented in [src/wp04_kc_task.py](src/wp04_kc_task.py) (`dataset_sha256 = 5b9e06d0c17dfa7d...`):

- **Temporal Partial-Observation Structure:**
  - `t=0`: ambient context $C \in \{0:\text{standard}, 1:\text{stressed}\}$ (never repeated).
  - `t=1`: subsystem $D \in \{0:\text{mechanical}, 1:\text{optical}\}$ and coupler $R \in \{0:\text{transmit}, 1:\text{invert}, 2:\text{block}\}$ (never repeated).
  - `t=2..2+idle-1`: idle/background ticks ($\Delta_{\text{idle}} \in \{0, 2, 4\}$ in compile/dev/ID; **unseen $\Delta_{\text{idle}} = 8$ in OOD**) containing only low-amplitude nuisance.
  - `t=2+idle`: exogenous trigger pulse $P \in \{0:\text{HIGH}, 1:\text{LOW}\}$.
  - `t=3+idle`: query for 4-way receiver outcome $Y \in \{\text{HIGH}, \text{LOW}, \text{SILENT}, \text{DEFLECTED}\}$.
- **Exact Nonlinear Composition & Balance:** All 24 $(D,C,R,P)$ states yield **exact 25%/25%/25%/25% class balance** (`6` per class). `TRAIN_COMBINATIONS` (`16` states: `4` per class) and held-out `OOD_COMBINATIONS` (`8` states: `2` per class) are strictly disjoint while preserving full marginal coverage.
- **Disjoint Scenario Families (20 total):** `compile_train` (`8` families = `128` eps), `dev_val` (`4` families = `96` eps), `holdout_id` (`4` families = `64` eps), `holdout_comp_ood` (`4` families = `96` eps, unseen combinations + unseen `idle=8`), `holdout_reversal` (`4` families = `96` eps).
- **Local Environmental Rule Reversal:** Flips ONLY $(D=0, C=0, R=0)$ (`2/24` states) from pass-through to `SILENT`; all other `22/24` states (including all of $D=1$) remain 100% invariant.
- **Generic Sensory Encoding vs. Teacher Prompt:** All native & baseline arms receive the exact same `16D` orthogonal-matrix-mixed sensory stream $o_{0:T}$ (no named coordinate slots, no oracle labels). The offline teacher receives an information-equivalent natural-language timed log formatted via `chat_nothink` (zero hidden state, zero future observations).

---

## 5. Model-Independent Offline Evidence Contract & Model-Switching Path

Implemented in [src/wp04_kc_evidence.py](src/wp04_kc_evidence.py) (`kc_evidence_bundle_v1`):

- **Strict Epistemic Separation:** Every tensor is tagged as `observed_environment_offline_eval_only` (`oracle_y`), `teacher_behavioral_association` (`teacher_probs`, `teacher_logits`, `teacher_entropy`, `teacher_correct`, `restricted_mass`, `global_top1_matches`), `teacher_internal_trajectory_compile_only_pca` (`internal_traj`), or `observational_counterfactual_contrast` (`cf_delta_probs`, `cf_delta_traj`).
- **Model-Agnostic Slicing & Compile-Only Compression:** Captures final-token `resid_post` at 4 normalized depth quantiles `(0.25, 0.50, 0.75, 0.90)` (resolving to layers `[16, 32, 47, 57]` on 64L `Qwen3.5-27B-4bit`, and automatically adapting to any other depth). Orthonormal PCA (`proj_dim=16` per slice) is fit **strictly on `compile_train`** with zero holdout leakage and records exact reconstruction `rel_l2` error (`0.1298` in preflight).
- **Compact Storage & Model-Switching Path:** Preflight bundle (`56` eps) is **`26.6 KB`**; pilot bundle (`224` compile+dev eps) projects to **`~110 KB`**. Swapping to a future model (e.g., cached `Qwen3.5-9B-MLX-4bit`, `Qwen3-0.6B`, or future `Qwen4` / non-Qwen) requires implementing only the 2-method `TeacherAdapter` protocol to regenerate `kc_evidence_bundle_v1`; compiler and runtime remain 100% untouched.

---

## 6. Baseline Matrix, Preregistered Metrics, Thresholds & Stop Criteria

| Arm | Teacher Used? | Compile Objective (matched capacity, exposure, search budget) | Scientific Role |
|---|---|---|---|
| **`A0_analytic_oracle_fsm`** | No | Exact inverse-orthogonal FSM | Task triviality / ceiling reference (`100%` verified). |
| **`A1_native_scratch`** | No | `ARF` + environment oracle CE on `compile_train` | Primary no-teacher native baseline. |
| **`A2_distill_behavior`** | Offline bundle | `ARF` + teacher behavioral CE only | Standard behavioral distillation baseline. |
| **`A3_compile_trajectory`** | Offline bundle | `A2` + coordinate-free internal trajectory CKA | Ablation: value of passive internal trajectories. |
| **`A4_compile_causal_only`** | Offline bundle | `A2` + counterfactual shift & sensitivity consistency | Ablation: value of counterfactual contrasts alone. |
| **`A5_compile_full`** | Offline bundle | `A2` + internal trajectory CKA + counterfactual consistency | Primary Knowledge Compilation candidate. |
| **`A6_shuffled_teacher_control`** | Offline shuffled | `A5` objective on marginal- & geometry-preserving shuffled bundle | Negative control against regularization / noise artifacts. |
| **`A7_conventional_gru_baseline`** | No | Parameter-matched synchronous `GRU` (`H=32`, `4,836` params) + oracle CE | Conventional recurrent competitor. |

- **Capacity Grid (frozen before holdout):** Primary `ARF` (`N=16, d=8`, `4,116` params, closely matched to `GRU H=32` `4,836` params); optional secondary capacity check `N=24, d=8` (`6,172` params) if within budget.
- **Seeds & Statistics:** `5` independent compiler root seeds per arm; family-level clustered bootstrap 95% CIs across disjoint scenario families; paired differences (`A5 - A1`, `A5 - A2`, `A5 - A6`, `A5 - A7`).
- **Primary Metrics:** `holdout_comp_ood` accuracy & Brier/NLL, `holdout_id` accuracy, counterfactual exact-flip rate, `idle=8` persistence accuracy & idle quiescence fraction, online teacher-free local reversal gain & unaffected retention drop (`<= 5 pp`), and actual compute/memory/artifact bytes.
- **Preregistered Practical Thresholds & Stop Criteria (Stage Gate before any 6–8h Scale-Up):**
  - **Teacher Competence Gate (dev):** `>= 80%` accuracy and `>= 0.95` `global_top1_match_rate` (already cleared in discovery preflight at `87.5%` and `1.000`).
  - **Pilot Positive Signal Gate (to propose 6–8h scaling):** `A5_compile_full` must beat BOTH `A1_native_scratch` and `A6_shuffled_teacher_control` by `>= +5.0 pp` on `holdout_comp_ood` OR counterfactual exact-flip rate (95% CI excluding 0), maintain `unaffected_retention_drop <= 5.0 pp` under teacher-free online reversal, AND pass isolated teacher-free runtime certification.
  - **Stop / Negative Outcome Rule:** If `A5` fails to outperform `A1`/`A6` or provides no advantage over `A2_distill_behavior` despite extra compilation cost, report the negative/mixed finding honestly and **do not** scale to an overnight campaign.

---

## 7. Bounded Discovery-Only Preflight Results (`40.38 s`, Holdout Untouched)

Recorded in [results/wp04_kc_preflight_summary.json](results/wp04_kc_preflight_summary.json) (zero holdout access; `14/14` unit tests passing):

- **Teacher Discovery Competence (`56` forwards on `compile_train[:32]` + `dev_val[:24]`):**
  - `compile_disc_acc = 84.38% (27/32)`, `dev_disc_acc = 87.50% (21/24)` — genuinely non-trivial, fallible teacher (far above `25%` chance, below `100%` ceiling).
  - `global_top1_match_rate = 1.000`, `mean_restricted_mass = 0.999`, `mean_fwd_ms = 585.5 ms`, `peak_metal_gb = 14.565 GB` (`Qwen3.5-27B-4bit`, `B=1`).
  - *(Note: an initial raw-prompt test caught `global_top1_match_rate = 0.0` / `mass = 0.152`; switching `MLXTeacherAdapter` to `format_chat_prompt` (`chat_nothink`) with bare `A/B/C/D` tokens resolved it cleanly to `1.000` / `0.999`.)*
- **Evidence Bundle (`kc_evidence_bundle_v1`):** `26,606 bytes` (`26.0 KB`), `34` minimal counterfactual pairs, compile-only PCA `recon_rel_l2 = 0.12981`.
- **Teacher-Free Subprocess Runtime Certification (`src/wp04_kc_runtime_verify.py`):**
  - `teacher_free_certified = true` with `["mlx", "mlx_lm", "torch", "transformers", "huggingface_hub"]` blocked via `sys.meta_path`.
  - Portable artifact `sc_compiled_artifact_v1`: `17,758 bytes` (`17.3 KB`), `determinism_max_abs_diff = 0.0`, `max_state_abs = 0.679`, `local_adapt_update_norm = 0.0342`.
- **Audited Pilot Budget Projection (`<= 60 min` compute / `<= 90 min` wall):**
  - Teacher extraction (`224` forwards on `compile_train` + `dev_val`, strict `B=1`): **`2.22 min`**.
  - Unoptimized scalar baseline (`P0`): `48.64 min` (`50.86 min` total).
  - **Optimized execution (profiled in [results/wp04_kc_perf_profile.json](results/wp04_kc_perf_profile.json), `21.61 s`, zero holdout access):**
    - **`P1` Vectorized batch episodes (`run_episodes_batch`, 1 CPU worker):** **`7.96x` speedup** (`36.58 ms -> 4.60 ms` / 128 eps; exact parity: `probs_max_abs_diff = 5.96e-8`, `states_max_abs_diff = 1.49e-7`, `idle_emissions_diff = 0.0`). Projects **`6.96 min`** for 30 jobs × 120 gens.
    - **`P2` Vectorized + Parallel ES Candidates (`8` CPU workers, 1-thread BLAS pinning):** **`28.06x` speedup**, **bit-exact** `0.0` param diff vs `P1`. Projects **`1.94 min`**.
    - **`P3` Vectorized + Parallel Independent `(arm, seed)` Jobs (`10` CPU workers, 1-thread BLAS pinning):** **`61.15x` speedup**, **bit-exact** `0.0` param diff vs `P1`, zero per-generation IPC overhead, zero model duplication. Projects **`0.89 min` (`53 s`)** for 30 jobs × 120 gens (`~3.1 min` total pilot including teacher extraction!).
    - **`P4` Compile-Time-Only MLX / Metal GPU Batched Population (`(P, B, N, d)` via `mx.compile` in [src/wp04_kc_mlx_accel.py](src/wp04_kc_mlx_accel.py)):** **`100.59x` speedup** (`0.909 s/gen -> 0.0090 s/gen`, `0.213 GB` peak Metal, single-pass `init_loss_diff = 7.88e-6`; 15-gen discrete-threshold trajectory `best_loss_diff = 0.00147`). Projects **`0.54 min` (`32 s`)** for 30 jobs × 120 gens (`~2.8 min` total pilot!). Strictly compile-time only; runtime remains 100% pure-NumPy and MLX-free.
    - **Teacher Batching Check (`Qwen3.5-27B-4bit`, `B=1` vs equal-length `B=2`):** Equal-length `B=2` yields only `1.09x` speedup (`561.4 -> 514.5 ms/ep`) across `12` distinct prompt lengths while introducing `0.125` logit / `1.0` `resid_post` 4-bit GEMM-vs-GEMV discrepancy and `+0.26 GB` Metal. **Decision: keep strict `B=1`** for teacher extraction (`2.22 min` total).
  - **Recommended Pilot Execution Mode:** **`P3` (`10` CPU workers, bit-exact `0.0` parity, `~3.1 min` total)** for exact deterministic reproducibility, with **`P4` (MLX/Metal GPU, `100.6x` speedup)** available for higher-budget search (`300–500` generations, `N=16/24` capacity grid, and `25%/50%/100%` data-efficiency curve — all fitting comfortably under `10–15 min` total!).

---

## 8. Proposed Implementation Plan & Risks

1. **After PI Design Approval (Separate Pilot Execution Commit):**
   - Implement `src/wp04_kc_run.py` (orchestrates frozen `compile_train` + `dev_val` evidence extraction, 5-seed compilation across `A1`–`A7`, `A0` reference, teacher-free holdout & online reversal evaluation, per-episode raw JSONL logging to `~/c3f_artifacts/exp0010_wp04_kc/<run_id>/`, and compact summary JSON).
   - Implement `src/wp04_kc_audit.py` (independent offline audit of raw JSONL rows, family-clustered bootstrap CIs, paired arm contrasts, and teacher-free subprocess verification of every saved pilot artifact).
2. **Key Risks & Mitigations:**
   - *ES convergence ceiling in `120` generations on `4,116` params:* Preflight smoke already dropped `A1` loss `1.39 -> 1.14` (`68.8%` train acc) in just `12` generations (`1.3 s`); `120` generations (`10x`) with `pop=24` (`2x`) is well-calibrated, and `dev_val` selection is frozen before holdout.
   - *Teacher imperfection (`~86%` competence):* Intentional and scientifically valuable — tests whether compiled `ARF` inherits useful relational structure without blindly freezing teacher errors, and whether teacher-free local adaptation corrects errors/reversals.
   - *Provenance housekeeping included in this PR:* Corrected `configs/wp03_a1_manifest.yaml` `sha256_v2_launch` typo to `d8c4f8afbb12544e7de897578e048efe8592badbe5838a5e4f95de9400508225` per PR #32 closeout review.

---

## 9. Open Questions for PI Design Review

1. **Teacher supervision purity on `A2`–`A5`:** In the current design, `A2`–`A5` compile **strictly from teacher evidence** (`p_teacher`, `internal_traj`, `cf_delta`) with zero oracle labels during compilation, while `A1` uses environment oracle labels (matched episode count & search budget). Since `Qwen3.5-27B` is ~86% accurate (not 100%), should we keep `A2`–`A5` strictly teacher-only (purest test of knowledge compilation from a fallible teacher), or also include a low-label hybrid condition (e.g., 25% oracle + teacher)?
2. **Data-efficiency curve within the `60 min` cap:** Our projected `50.86 min` covers `100%` compile exposure (`128` eps) across `6` ARF arms $\times$ `5` seeds. Should we reduce `generations` from `120` to `90` (`~36 min`) so we can also include a `25%` (`32` eps) low-data-efficiency slice within the same `<= 60 min` pilot budget?
