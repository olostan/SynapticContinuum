# EXP-0009 (C³-F) — WP-01 Developmental Knowledge Inheritance Pilot Design (K2 Priority)

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN`  
**Execution Schedule:** **Strictly independent & non-concurrent** with the 6–8 h Metal BFF/F3 campaign (estimated **2.5–3.5 h** standalone MLX/CPU slot; zero model downloads required).  
**Hypothesis Tested:** **H6** (LLM-derived compact relational operators provide a transferable inductive bias beyond capacity/spectrum/data-matched controls and can be revised by contradictory experience after teacher removal).

---

## 1. Motivation & Lessons from EXP-0007

In [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md), raw residual-stream linear projections from `Qwen/Qwen3-0.6B` scored `0.400 ± 0.021` on unseen entities, **failing to beat factor-preserving random `R3_factor_random` (`0.531`)** and trailing oracle-attribute `R0_scratch_attr` (`0.911`). Larger cached models (`Qwen3.5-27B-4bit` at `0.617` and `Qwen3.6-35B-A3B-4bit` at `0.759`) improved over `0.6B`, but static high-dimensional embeddings could not compose reliably across steps (`H4` frozen-block recurrence collapsed by $k=2..4$, and `S2_associative` reset every episode rather than durably revising priors).

**WP-01 Priority Choice — K2 (Compact Executable Transformations):**
Instead of borrowing static high-dimensional residual vectors (`K1`) or running a live LLM advisor, K2 extracts **compact directional state-transition operators** in a shared $d=16$ activation basis (`ACT_BOUND = 4.0f`, rank $r=4$, matching F3's `PROJ_LR` ABI):
$$y = \text{clip}\!\Big(x + \alpha \cdot \text{clip}\big(U(V^\top x) + b,\,-2,\,2\big),\,-4,\,4\Big) \quad \text{or gated:} \quad y = \text{clip}\!\Big(x + \sigma(g^\top x)\odot U(V^\top x),\,-4,\,4\Big)$$
where $U, V \in \mathbb{R}^{16 \times 4}$, $b, g \in \mathbb{R}^{16}$, and $\|U V^\top\|_2 \le 1.0$.

- **Scoped K1/K3 in WP-01:**
  - **K1 (Relational Geometry):** Used *only* to fit the frozen orthonormal alignment projection $P_{\text{align}} \in \mathbb{R}^{16 \times d_{\text{model}}}$ on `Train` and as a static single-step probe baseline.
  - **K3 (Contextual Modulation):** Scoped *only* to the optional scalar/vector context gate $\sigma(g^\top x)$ (e.g., anchored vs movable object context) in standalone validation; dynamic K3 feedback into F3 rhythms/plasticity is deferred to WP-04/WP-06.

### Honest Mechanistic vs. Surrogate Distinction ([DECISIONS.md](DECISIONS.md) D7)

> [!IMPORTANT]
> **Challenge to `INHERITANCE.md`:** True mechanistic Linear Relation Decoding (Hernandez et al. 2023, arXiv:2308.09124) computes affine operators from model Jacobians $\partial h_{\text{out}} / \partial h_{\text{in}}$ at causally patched layers. On 4-bit quantized MLX models (`Qwen3.5-27B-4bit`), `AffineQuantized` weights produce piecewise-constant/staircased autograd derivatives. Therefore:
> 1. Our primary `Qwen3.5-27B-4bit` pilot is **explicitly labeled a behavior-distilled surrogate (`K2-distill`)** paired with **finite-difference directional LRE (`K2-FD-LRE`)**.
> 2. We run a **true Jacobian `K2-LRE` vs `K2-distill` ablation** on cached `bf16` `Qwen/Qwen3-0.6B` to test whether mechanistic Jacobians match or beat distilled operators under causal activation patching. We will **never** claim mechanistic weight extraction unless `K2-LRE` passes causal patching.

---

## 2. Compact Grounded Relational World (Independent Truth Oracle)

- **Environment:** Deterministic 2D $5 \times 5$ physical grid-world oracle. **Zero linguistic tokens inside the student/substrate:** all observations are fixed sensory vectors $s_t \in [-4, 4]^{16}$ encoding agent/object relative offsets, contact flags, local barrier mask, and continuous material/inertia cues.
- **5 Core Directional Relational Operators ($M \le 8$ bank):**
  1. `PUSH_MOVABLE`: impulse $(\Delta x, \Delta y)$ displaces adjacent movable object if target cell is empty.
  2. `BLOCKED_BY_BARRIER`: impulse against wall/barrier yields zero displacement + contact signal.
  3. `FIXED_VS_MOVABLE`: anchored/heavy object (`movable=0`) blocks like a barrier; light/free object (`movable=1`) yields.
  4. `BEFORE_AFTER_CONSEQUENCE`: 2–3 step composition (push movable block aside $\to$ enter vacated cell / activate pad).
  5. `DIRECTIONAL_SWAP`: antisymmetry under $+x \leftrightarrow -x$ and agent/object role swap.
- **Few-Shot Regime & Frozen SHA-256 Splits (Preventing `C_scratch` Saturation):**
  - On abundant training data, `C_scratch` easily hits $>95\%$ on 5-relation toy physics, leaving zero headroom to test inherited priors. We enforce a **few-shot + novel-material regime**:
  - `Train`: $N_{\text{train}} \in \{16, 32\}$ transitions on seen entity/material set $E_{\text{train}}$ (e.g., `wood block`, `stone wall`, `foam cube`).
  - `Val`: 64 transitions on $E_{\text{train}}$ (used *only* for layer $L^*$ and hyperparameter selection).
  - `Test-Novel-Entities`: $\ge 20$ disjoint scenarios with **unseen entity/material vocabulary** $E_{\text{test}}$ (e.g., `iron anvil`, `balsa crate`, `brick pillar`, `hanging curtain`) where movability/blocking is implied by qualitative description to the teacher at extraction time, never seen in `Train`.
  - `Test-Role-Swap & Composition`: unseen pusher/pushed swaps and 2–3 step compositions.
- **Counterfactual World (Post-Teacher Durable Correction Test):**
  - Teacher is **completely disconnected** (`teacher_absent = true`, zero LLM/MLX calls).
  - Flip world physics: previously movable objects are bolted (`movable = 0`) or barrier permeability reverses.
  - Evaluate: (a) initial $t=0$ prior bias (proves inherited prior is active), (b) online local adaptation curve over $T$ grounded episodes, and (c) **durable retention** across a 200-step interference gap with no recent counterfactual cues (fixing EXP-0007's non-durable episode-reset limitation).

---

## 3. Pinned Local Models, Extraction & F3/F2 Handoff ABI

### 3.1 Pinned Local Models (Verified in `~/.cache/huggingface/hub` — ZERO Downloads)

| Role | Model ID (Cached Locally) | Precision / Arch | Hidden / Layers | License | Est. Peak RAM |
|---|---|---|---|---|---:|
| **Primary K2** | `mlx-community/Qwen3.5-27B-4bit` | 4-bit MLX / Hybrid | 5120 / 64 | Apache-2.0 | ~15–16 GiB |
| **bf16 LRE Contrast** | `Qwen/Qwen3-0.6B` | bf16 / Dense | 1024 / 28 | Apache-2.0 | ~1.3 GiB |
| *(Optional Reserve)* | `mlx-community/Qwen3.6-35B-A3B-4bit` | 4-bit MLX / MoE | 2048 / 40 | Qwen | ~19 GiB |

### 3.2 Extraction & Alignment Protocol (Zero Held-Out Leakage)
1. **Strict Prompt Boundary:** Teacher prompts contain *only* qualitative description of current state $s_t$ and action $a_t$ — **never** $s_{t+1}$, ground-truth physics flags, or held-out test outcomes.
2. **Layer Selection ($L^*$):** Sweep $\{0.50, 0.65, 0.75, 0.85\} \times N_{\text{layers}}$ (`{32, 42, 48, 54}` for 27B; `{14, 18, 21, 24}` for 0.6B) on `Train`/`Val` only; freeze $L^*$ before touching `Test`.
3. **Basis Alignment ($d_{\text{model}} \to d=16$):** Fit orthonormal $P_{\text{align}} \in \mathbb{R}^{16 \times d_{\text{model}}}$ via PLS/PCA on `Train` $\Delta h^{(L^*)}$ only; freeze $P_{\text{align}}$ and record its SHA-256.
4. **Compact Operator Bank Format (FP16 Binary ABI — 336 B/op):**
   - Per operator ($M=8$ slots = **2,688 B / 2.625 KiB** total): `U` ($16 \times 4$ FP16 = 128 B) + `V` ($16 \times 4$ FP16 = 128 B) + `b` (16 FP16 = 32 B) + `g` (16 FP16 = 32 B) + `meta` (`op_id`, `scale`, `spectral_norm`, `provenance_hash` = 16 B).
5. **F3 Handoff ABI (Equal Rights, Zero Immortal Oracle):**
   - Inherited bank loads into `buf_coeff_bank` (or mutable per-lineage copy) and is seeded into a minority fraction ($p_{\text{seed}} \in \{0.05, 0.15\}$) of F3 cells.
   - Inherited cells pay **identical** `PROJ_LR`/`WRITE_BLOCK4` resource costs, undergo **identical** mutation rate $\mu$ on slots and parameters, and face **identical** overwrite/turnover rules. Zero runtime calls to MLX, LLM, or tokenizers.

---

## 4. Matched Controls (7 Mandatory Comparators)

All 7 controls share identical frozen `Train`/`Val`/`Test` SHA-256 splits, sensory encoding $s_t \in \mathbb{R}^{16}$, parameter budget ($d=16, r=4, M=8$), and evaluation compute:

1. `C_rand_unstruct`: Gaussian $U, V, b$ matched in parameter count.
2. `C_rand_spec`: Random orthogonal $U, V$ with **exact singular values $\Sigma_m$**, Frobenius norm, and bias norm matched to K2.
3. `C_perm_align`: Exact K2 $(U_m, V_m, b_m)$ matrices with randomly permuted $d=16$ coordinate/operator correspondence (preserves all numerical spectra while destroying semantic alignment).
4. `C_scratch`: $(U_m, V_m, b_m)$ fitted directly on `Train` ($N_{\text{train}} \le 32$) world transitions with zero LLM teacher.
5. `C_handcrafted`: Minimal analytical physics operator in $\mathbb{R}^{16}$ (interpretability reference).
6. `C_frozen_k2`: K2 seeded with $\mu_{\text{op}} = 0$ (tests necessity of mutability for counterfactual correction).
7. `C_teacher_upper`: Offline `Qwen3.5-27B-4bit` queried directly on `Test` prompts with matched input information (diagnostic ceiling only).

---

## 5. Standalone Pre-Integration Statistical Gate & Budget

- **Pre-Integration Gate (Must Pass Before Spending Metal GPU Hours on F3+K2 Integration):**
  1. Standalone K2 in $\mathbb{R}^{16}$ (teacher absent) must outperform `C_perm_align`, `C_rand_spec`, and `C_scratch` on `Test-Novel-Entities` at **$p < 0.05$** (paired Wilcoxon across $\ge 20$ disjoint-vocabulary scenarios AND $\ge 6$ independent extraction/alignment seeds).
  2. Mutable K2 must outperform `C_frozen_k2` ($p < 0.05$) on **post-gap durable counterfactual retention** after teacher removal.
  - *If K2 fails this gate:* log the negative result honestly (no silent retuning on `Test`), and keep WP-02/WP-03 spontaneous F1/F2/F3 evolution unaffected.
- **Estimated Independent Wall Budget (~2.5–3.5 h total, non-concurrent with Metal BFF/F3):**
  - World oracle, frozen splits & `C_scratch`/`C_handcrafted`: ~15 min
  - `Qwen/Qwen3-0.6B` bf16 `K2-LRE` vs `K2-distill` ablation: ~20 min
  - `Qwen3.5-27B-4bit` extraction, alignment & `C_teacher_upper`: ~60–90 min
  - Standalone `Test` + counterfactual correction + CPU-F3 integration smoke (6 seeds): ~45 min
