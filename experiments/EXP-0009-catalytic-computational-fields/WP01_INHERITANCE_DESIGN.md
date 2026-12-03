# EXP-0009 (C³-F) — WP-01 Developmental Knowledge Inheritance Pilot Design (K2 Priority)

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 2 — Addressing PI Review R5)`  
**Execution Schedule:** **Strictly independent & non-concurrent** with the GPU BFF/F3 campaign. Proposed as the **immediate independent next slot** (~2.5–3.5 h total including standalone implementation/report, or separate owner authorization; zero model downloads required).  
**Hypothesis Tested:** **H6** (LLM-derived compact relational operators provide a transferable inductive bias beyond capacity-, spectrum-, and observation-matched controls, and can be durably revised by contradictory experience after teacher removal).

---

## 1. Motivation, Narrowed Scope & Honest Surrogate vs. Mechanistic Classification

In [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md), static high-dimensional residual-stream projections failed to beat factor-preserving random controls (`0.400` vs `0.531` on `Qwen3-0.6B`), `H4` frozen-block recurrence collapsed by $k=2..4$, and `S2_associative` reset every episode.

**WP-01 Standalone Scope (Narrowed per R5):** Focus strictly on **2 well-defined physical relations** (`PUSH_MOVABLE` and `FIXED_VS_MOVABLE` + their counterfactual flip) in a deterministic 2D $5 \times 5$ physics oracle before attempting multi-step compositions or role swaps (deferred to WP-04).

**Quantized Jacobian Clarification (R5 Fixed):**
- In 4-bit MLX `AffineQuantized` models (`Qwen3.5-27B-4bit`), weights are quantized/fixed, so the linear layers remain **linear in continuous hidden activations $h$** (piecewise-smooth except at nonlinearities/routing). Autograd support through quantized matmuls is an implementation limitation, **not** a mathematical impossibility of derivatives with respect to $h$.
- Therefore, we cleanly distinguish three extraction methods (perturbing **hidden activation $h$**, never weights):
  1. **`K2-LRE-autograd`** (on `bf16` `Qwen/Qwen3-0.6B`): exact Jacobian $\partial h_{\text{out}} / \partial h_{\text{in}}$ at causally patched layer $L^*$.
  2. **`K2-FD-LRE`** (on both `0.6B` and `27B-4bit`): directional finite differences $\frac{f(h + \epsilon u) - f(h - \epsilon u)}{2\epsilon}$ in continuous activation space $h$ (validated against `K2-LRE-autograd` on `bf16` `0.6B` first!).
  3. **`K2-distill`** (on both `0.6B` and `27B-4bit`): behavior-distilled low-rank operator fitted to teacher transition outputs on `Train`.
- Causal activation patching verifies whether extracted operators reflect internal model computation (necessity/sufficiency) vs pure input-output surrogate fitting.

---

## 2. Symmetric Representation & Identifiability (R5 Major Fix)

> [!IMPORTANT]
> **Eliminating the Observation-Asymmetry Confound (R5):** Rev 1 gave the teacher qualitative unseen material descriptions while giving the student fixed sensory vectors — creating an unidentifiable semantic side-channel. Rev 2 enforces **100% identical input $x = E(s, a) \in \mathbb{R}^{16}$ and target $y = E(s') \in \mathbb{R}^{16}$ across ALL arms** (`K2`, `C_bridge_only`, `C_scratch`, `C_perm_align`, `C_rand_spec`, `C_handcrafted`).

### 2.1 Shared 16D State-Action Representation ($x = E(s,a)$, $y = E(s')$)
- `x[0..7]` (8D): normalized physical geometry `[agent_x, agent_y, obj_x, obj_y, dx, dy, contact, barrier]` $\in [-1, 1]$ (**zero** ground-truth `movable` flag!).
- `x[8..15]` (8D): entity/material descriptor $e(\text{material}) \in [-1, 1]^8$, shared identically across all arms.
- `y[0..15]`: next physical state `s'[0..7]` concatenated with `x[8..15]`; evaluation scores exact next-position/contact accuracy in **world coordinates** (decoded directly from `y[0..7]`).

### 2.2 Two Symmetric Sub-Arms (Separating Relational Transfer from Encoder Side-Channel)
1. **Sub-Arm S1 (Shared Frozen Entity Encoder $E_{\text{ent}}$):** `x[8..15]` is a `Train`-only orthonormal PCA projection of the teacher's *entity-only* hidden state $h^{(L^*)}(\text{material})$ (prompt contains **only** the object/material name — zero action, zero physics, zero outcome; `Test` materials are never seen during PCA fitting). Because **`C_bridge_only`** (same $E_{\text{ent}}$ + scratch low-rank operator fitted on `Train` transitions) and `C_scratch` receive the **exact same `x[0..15]`**, any `K2 > C_bridge_only` gain cleanly isolates **relational operator transfer** from entity-encoder geometry, while `K2 > C_perm_align` (randomly permuted `x[8..15]`) isolates **semantic alignment**.
2. **Sub-Arm S2 (Teacher-Free Noisy Physical Cues):** `x[8..15]` is a fixed random orthogonal projection of noisy physical cues ($r \approx 0.7$ with movability, zero LLM), testing scratch and counterfactual adaptation without any LLM encoder.

### 2.3 Frozen Splits (Zero Test Leakage)
- `Train`: `32` transitions on seen material set $E_{\text{train}}$ (matched across all arms; no artificial scarcity engineered to force a teacher win — if `C_scratch` or `C_handcrafted` wins, report that honestly!).
- `Val`: `64` transitions on $E_{\text{train}}$ (layer $L^*$ and hyperparameter selection only).
- `Test-Novel-Entities`: `20` disjoint scenarios with unseen material vocabulary $E_{\text{test}}$ (frozen SHA-256 before fitting; teacher diagnostic evaluated only after freeze).

---

## 3. Single Unified K2 / F3 ABI & Pinned Local Cache Snapshots

### 3.1 Pinned Local Models (Verified in `~/.cache/huggingface/hub` — ZERO Downloads)

| Role | Model ID | Pinned Snapshot Hash | Arch / Quant | Hidden / Layers | License | Est. Peak RAM |
|---|---|---|---|---|---|---:|
| **Primary** | `mlx-community/Qwen3.5-27B-4bit` | `45797d2985a12c55e6473686e9ea91b95e959553` | `qwen3_5` / 4-bit affine (`g=64`) | `5120` / `64` | Apache-2.0 | ~15–16 GiB |
| **bf16 LRE Contrast** | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | `qwen3` / `bf16` | `1024` / `28` | Apache-2.0 | ~1.3 GiB |

### 3.2 Unified Shared ABI (1:1 Compatible with F3 `PROJ_LR` — Gated Variant Dropped from WP-01)
$$y = \mathrm{clip}\!\Big(x + \alpha_+ \cdot U(V^\top x) + b,\; -4.0,\; +4.0\Big), \qquad U, V \in \mathbb{R}^{16\times 4},\; b \in \mathbb{R}^{16},\; \|U V^\top\|_2 \le 0.5$$
- **Fitting Objective:** Minimize $\frac{1}{N}\sum \|y_{\text{pred}} - y_{\text{target}}\|_2^2 + \lambda(\|U\|_F^2 + \|V\|_F^2)$ on `Train` (or projected SVD rank-4 of directional Jacobian for LRE), followed by spectral normalization $\|U V^\top\|_2 \le 0.5$.
- **Exact Binary ABI (`304 B/op` = `2,432 B` / `2.375 KiB` for 8 ops):** `U` (`64 half` = 128 B) + `V` (`64 half` = 128 B) + `b` (`16 half` = 32 B) + `meta` (`op_id`, `scale`, `spectral_norm`, `provenance_hash` = 16 B).
- **Future Minority Seeding (No Global Immortal Oracle):** When integrated into F3 in WP-06, seeded cells ($p_{\text{seed}} \in \{0.05, 0.15\}$) receive **per-cell mutable copies** (or distinct lineage-owned bank slots) rather than a global read-only bank accessible to all cells at the same index, paying identical `PROJ_LR`/`WRITE_BLOCK4` costs and undergoing identical mutation/overwrite rules.

---

## 4. Concrete Teacher-Free Durable Counterfactual Correction Protocol (R5 Fixed)

This standalone pilot explicitly tests **transferable operator + local correction feasibility** (separate from F3 mutation-only evolution, which is tested later in WP-06):

- **Teacher Disconnected:** `teacher_absent = true` (zero LLM/MLX calls).
- **Explicit Local Online Update Law (Straight-Through Delta Rule on $(U, V, b)$):**
  On each grounded transition $(x_t, x_{t+1}^{\text{obs}})$, with prediction $\hat{y}_t$, squared error $\mathcal{L}_t = \frac{1}{2}\|\hat{y}_t - x_{t+1}^{\text{obs}}\|_2^2$, error $e_t = \hat{y}_t - x_{t+1}^{\text{obs}}$ (grad-clipped to $\|g\|_2 \le 1.0$, $\eta = 0.05$):
  $$\Delta b = -\eta e_t, \qquad \Delta U = -\eta\, e_t (V^\top x_t)^\top, \qquad \Delta V = -\eta\, x_t (U^\top e_t)^\top$$
- **3-Phase Durable Retention & Interference Protocol (Matched Compute Across `K2`, `C_frozen_k2` ($\eta=0$), and `C_scratch` ($\eta=0.05$)):**
  1. **Phase A (Counterfactual Exposure):** $T = 100$ grounded episodes where previously movable class $M$ is bolted (`movable = 0`). Record $t=0$ prior bias and online error curve.
  2. **Phase B (Activation Reset + Distractor Gap):** Hard-reset all transient activations $a \leftarrow 0$, run $T_{\text{gap}} = 50$ non-counterfactual distractor episodes on unflipped class $B$, then perform a **second hard activation reset** $a \leftarrow 0$ (eliminating residual activation memory!).
  3. **Phase C (Post-Gap Held-Out Probes):** Evaluate durable retention on held-out counterfactual class $M$ **AND** retention of unflipped prior class $B$ (measuring catastrophic forgetting).

---

## 5. Matched Controls & Hierarchical Evaluation (No $6 \times 20 = 120$ Conflation)

- **8 Matched Comparators:** `C_rand_unstruct`, `C_rand_spec` (exact singular values & norms matched), `C_perm_align` (permuted `x[8..15]` correspondence), `C_bridge_only` (same $E_{\text{ent}}$ + scratch operator), `C_scratch` (identical data & $\eta=0.05$), `C_handcrafted` (exact analytical physics baseline — allowed to win!), `C_frozen_k2` ($\eta=0$), and `C_teacher_upper` (offline diagnostic ceiling).
- **Hierarchical Aggregation (R5 Fixed):** Run $N = 6$ independent extraction/alignment seeds; for each seed, average world-coordinate accuracy and MSE across the $20$ held-out disjoint-vocabulary scenarios. Report **seed-level ($N=6$) paired effect sizes ($\Delta$), bootstrap 95% CIs, and per-scenario distributions** (never treating $6 \times 20$ as $n=120$ independent samples, and never requiring multiple arbitrary $p < 0.05$ gates as the sole pass criterion).
- **Integration Readiness Criteria (WP-06 Handoff):** Ready for F3 seeding if K2 shows positive, consistent world-coordinate transfer over `C_perm_align` and `C_rand_spec` (quantifying honestly whether it beats `C_bridge_only` and `C_scratch`) AND demonstrates durable post-reset counterfactual adaptation over `C_frozen_k2` without catastrophic forgetting on class $B$. A negative result informs revised extraction without blocking F1/F3.
