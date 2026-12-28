# I76–I79 — Active Functional Geometry: Bilinear Domain-Coupled Operators, Acquired Functional Coordinates $\Phi(x)$, the Operator-Affordance Commutator $\mathbf{J}$, and Meta-$\Phi$ Self-Referential Unlock

**Date:** 2026-12-27 (Campaign 09, [Issue #122](https://github.com/olostan/SynapticContinuum/issues/122), branch `feat/v4-dev-campaign-09`)  
**Status:** `I76–I78` **integrated in live `V4SF v12 + V2C9`** (`--c09-func-geom`, `34/34` ASan+UBSan PASS, 24h `864k`-tick stability & `0` null-world FP); `I79` (**Meta-$\Phi$**) under controlled Track A evaluation.  
**Roadmap Alignment:** Advances **G2** (useful endogenous development) and **G4** (revisable experience-grounded organization). No claim of subjective experience, consciousness, or automatic gate promotion.

---

## 1. Scientific Diagnosis of Post-C08 Bottlenecks

Forensic inspection of `V4SF v11` (`cc37856`) and direct spectral measurements on real storyworld embeddings (`c08_clean_multistory`, `storyworld_c05`, `storyworld_c06`) revealed two structural barriers explaining why C08's rich silence counters (`104` durable slots, `8` chains, `126` meta-ops) produced near-null live forecast lift on unseen `storyworld_c05`:

1. **Write-Only Silence Museum:** `op_nodes[6]`, `durable_bank[128]`, `asm_subspaces[12]`, and `mitosis_axes[6]` were never read by `query_interpretation`, `eval_basis_ops_locked`, or `update_assemblies_locked`. The sole foreground bridge was a single Frobenius-capped `256×64` linear matrix (`W_endo_256`), which smeared 100+ silent associations and caused negative transfer on unseen worlds.
2. **Constant-Shift vs. State-Dependent Dynamics:** On real within-episode story transitions, constant additive shifts ($x \mapsto x + u$, C08 `OpNode`) had near-zero holdout cosine (`0.024–0.057`) and actively *hurt* cross-corpus transfer (`dcos1 = -0.151` in 256D / `-0.156` in 64D). After orthogonalizing out trivial spherical mean-reversion ($-x_t$), **state-dependent tangential transitions** ($x_t \mapsto \Delta_t^\perp$) jumped **~10×** (`0.220–0.264`), and rank-6 tangential subspaces transferred **`4.99×`** above random across completely disjoint storyworlds (`c08_clean_multistory → storyworld_c05`).

---

## 2. Core Mathematical Mechanisms

### I76 — Bilinear Domain-Coupled Operators & Acquired Functional Coordinates $\Phi(x)$
From observed transitions $\{(x_i, \Delta_i)\}_{i=1}^N$ (`is_observed == 1`), compute tangential shifts $\Delta_i^\perp = \text{unit}(\Delta_i - \langle \Delta_i, x_i \rangle x_i)$ and empirical cross-covariance $C = \frac{1}{N} \sum_{i=1}^N \Delta_i^\perp x_i^\top \in \mathbb{R}^{D \times D}$.
- **Exact Finite-Sample Ginibre Null Gate:** For independent isotropic unit vectors in $\mathbb{R}^D$, the entries of $C$ have variance $\frac{1}{N D^2}$, giving the Ginibre spectral edge $\sigma_{\text{null}}(N, D) = \frac{2}{\sqrt{N D}}$ (empirically verified to 3 decimals: `0.01318` theoretical vs `0.0135 ± 0.0003` measured at `N=360, D=64`). Gating singular pairs $(u_m, v_m, \sigma_m)$ at $\sigma_m \ge 1.28 \cdot \sigma_{\text{null}}$ with empirical support $\ge 3$ yields **`0` false positives across 864,000 isotropic null-world ticks**.
- **Growing Functional Coordinate Space ("The Operator Lens"):** Each matured operator $(u_m, v_m)$ (`is_observed == 0`) grows the individual's nonlinguistic coordinate space $\Phi(x) \in \mathbb{R}^{2M}$ (`0D` at birth):
  $$\Phi(x) = \big[\,\langle v_1, x \rangle, \langle u_1, x \rangle, \dots, \langle v_M, x \rangle, \langle u_M, x \rangle\,\big]$$
  - **Functional perception:** `update_assemblies_locked` blends raw sensory cosine with $\cos(\Phi(x), \Phi(\text{proto}_k))$, separating superficially identical cues (`raw_cos = 0.84`) with opposite causal affordances.
  - **Foreground inference & interference-free online adaptation:** `eval_basis_ops_locked` reads both the bilinear prior (weighted by fast online-adapted `phi_w[m]`, which attenuates mismatched prior operators automatically on unfamiliar worlds) and sparse content-addressed `durable_bank[128]`.

### I77 — Gauge-Invariant Operator-Affordance Commutator $\mathbf{J}$
During silence, compute the $O(M^2)$ precondition-effect interaction matrix:
$$J_{m, n} = \langle v_n, u_m \rangle$$
- **Sign-Gauge Invariance:** Under SVD sign flips $(u_m, v_m) \to (-u_m, -v_m)$, the composed 2-hop operator $A_n A_m = (u_n v_n^\top)(u_m v_m^\top) = J_{m,n} u_n v_m^\top$ is strictly invariant. Gating on $|J_{m,n}| \ge \tau_J$ discovers unobserved 2-hop/3-hop causal chains without symbols or brute-force search, and supports exact surgical ablation (`ablate_bilinear_op`).

### I78 — Asynchronous Local-Rest Heterogeneous Regions & Dual-Gated Merge
Removing bank-global `m_sat` naps lets each region run independent local FitzHugh-Nagumo rest/wake dynamics, coupled by **refractory-damped** cross-region wake pulses (`asm_wake_cooldown`, preventing wake storms: `0.000` runaway vs `34.4%` without refractory) and **dual-gated redundant-region merge** (requiring both high prototype cosine `>= 0.88` and low per-region `asm_theta_reg` TV distance `<= 0.12`).

### I79 — Meta-$\Phi$: Self-Referential Second-Order Operators on Acquired Functional Coordinates
Once Stage 1 silence compresses causal structure into a compact $2M$-dimensional space $\Phi^{(1)}(x)$, pairwise interactions $\Phi^{(1)}(x) \otimes \Phi^{(1)}(x)$ occupy only $O(M^2)$ dimensions (avoiding raw $O(D^2)$ curse of dimensionality). Applying the identical Ginibre-gated cross-covariance SVD between Gen-1 residuals and $\Phi^{(1)} \otimes \Phi^{(1)}$ unlocks nonlinear conjunctive laws that are mathematically inaccessible before Stage 1 develops $\Phi^{(1)}$.

---

## 3. Falsifiers & Honest Boundaries
- **Null-world falsifier:** Any spurious operator, commutator link, or merge in isotropic Gaussian noise (`864k` ticks) falsifies the gating law.
- **Reverse-direction real-corpus boundary (Wave 1B):** A small, narrow 2-story source (`storyworld_c05`, 65 transitions) does *not* generalize to a diverse 4-story target (`c08_clean_multistory`, `64D dcos1 +0.0489 vs +0.0492` sham); online `phi_w` gating is required so mismatched priors attenuate rather than causing negative transfer.
- **Honest baseline parity (Wave 1A/1B):** Dense online ridge matches or leads raw full-space adaptation when $N > D$ on stationary targets; Active Functional Geometry's causal advantage lies in low-shot cross-world transfer (`WB_5shot +0.959 vs +0.828`), unobserved multi-hop commutator reachability, surgical ablability (`AblDrop=0.960, T3Keep=1.000`), and functional separation of sensory-confused cues (`0.875 vs 0.628`).
