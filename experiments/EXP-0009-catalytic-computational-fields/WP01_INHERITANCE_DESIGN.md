# EXP-0009 (C³-F) — WP-01 Developmental Knowledge Inheritance Pilot Design (`K2-distill` Priority)

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 3 — Closing K2 Transfer Bridge After Second PI Review)`  
**Execution Schedule:** **Explicit owner-authorized independent non-concurrent slot** (`2.5–3.5 h` bounded narrow pilot, including source/cache feasibility check and report; can execute before or after Track B, never concurrent with heavy GPU runs, never indefinitely postponed). Zero model downloads required.  
**Hypothesis Tested:** **H6** (LLM-distilled compact relational operators provide a transferable inductive bias beyond capacity-, spectrum-, and observation-matched controls, and support durable teacher-free parameter correction under counterfactual physics).

---

## 1. Focused Scope: `K2-distill` Priority (Mechanistic LRE Deferred to WP-04b)

> [!IMPORTANT]
> **R5 / Second PI Review Resolution:** Entity-only PCA ($d_{\text{model}} \to 8$) does not bridge a teacher's hidden transition Jacobian ($d_{\text{model}} \times d_{\text{model}}$) into the 16D physical+entity coordinate space without an explicit learned intervention/readout bridge $(J, K)$. Rather than shipping an unbridged LRE claim or a sprawling extraction sweep, **WP-01 focuses cleanly on behavior distillation (`K2-distill`)** and **explicitly defers mechanistic LRE / FD-LRE to follow-up WP-04b** (keeping mechanistic extraction claims strictly distinct from behavioral surrogate distillation).

- **Narrow Standalone Domain (2 Mixed Physical Relations, Single Shared Operator):** Deterministic 2D $5 \times 5$ grid-world (`x, y ∈ {0..4}`) mixing `PUSH_MOVABLE` and `FIXED_VS_MOVABLE` scenarios. **One single shared rank-4 operator** handles all scenarios (zero oracle relation/movability selector!).
- **Scenario Generator & Splits (Frozen SHA-256 Before Fitting):**
  - Balanced 50/50 movable vs anchored objects across randomized valid `(agent, obj, action)` placements where agent attempts to step into `obj` or into an empty/barrier cell.
  - `E_train` (8 seen materials: 4 movable e.g. `cardboard box, wooden crate, foam block, plastic bin`; 4 fixed e.g. `stone pillar, concrete wall, steel post, brick column`).
  - `E_test` (8 strictly disjoint unseen materials: 4 movable e.g. `balsa crate, wicker basket, rubber ball, aluminum cart`; 4 fixed e.g. `iron anvil, granite statue, marble plinth, bolted safe`).
  - `Train`: `32` grounded true transitions on `E_train` (4 per material).
  - `D_prompt` (Distillation Prompt Set, `Train`-only!): `256` synthetic observable `(state, action, material_name)` prompts using **only `E_train` + auxiliary known materials strictly disjoint from `E_test`** — zero ground-truth next states supplied to the teacher!
  - `Val`: `64` grounded transitions on `E_train` (hyperparameter/layer selection only).
  - `Test-Novel-Entities`: `20` disjoint scenarios on unseen `E_test` (frozen; teacher queried on `Test` only as a post-freeze diagnostic upper bound, never for fitting or extraction).

---

## 2. Exact Shared 16D Representation, Distillation Transfer Mechanism & Parser

### 2.1 Exact 16D State-Action Vector $x = E(s, a)$ & Target $y = E(s')$ (Identical Across All S1 Arms)
- `x[0..7]` (8D normalized physical state + action):
  `[agent_x / 4.0, agent_y / 4.0, obj_x / 4.0, obj_y / 4.0, act_dx, act_dy, contact_01, barrier_01]` $\in [-1, 1]$, where `(act_dx, act_dy) ∈ {(-1,0), (1,0), (0,-1), (0,1)}` is the action vector (**zero** ground-truth `movable` flag!).
- `x[8..15]` (8D entity/material embedding $e(\text{material}) \in [-1, 1]^8$):
  - **Primary Sub-Arm S1 (Shared Frozen Entity Encoder $E_{\text{ent}}$):** Frozen `Train`-only orthonormal PCA (8D, standardized to unit variance per axis, clipped `[-1, 1]`) of the teacher's *entity-only* hidden state $h^{(L^*)}(\text{material})$ (prompt contains **only** the material name, zero physics/action/outcome). Every S1 comparator (`K2-distill`, `C_scratch_S1`, `C_scratch_matched_N`, `C_perm_align`, `C_rand_spec`) receives the **exact same `x[0..15]`**.
  - **Non-LLM Sub-Arm S2 (No Material Names, No Privileged Teacher):** `x[8..15]` is a fixed random orthogonal projection of noisy physical cues ($r \approx 0.7$ with movability). Strictly restricted to non-LLM scratch/correction controls (zero LLM teacher).
- `y[0..15] = [agent_x'/4, agent_y'/4, obj_x'/4, obj_y'/4, act_dx, act_dy, contact', barrier', x[8..15]]` (action channels `4..5` and material descriptor `8..15` carried unchanged).
- **World-Coordinate Decoding & Scoring:** Round `4.0 * y_hat[0..3]` to nearest grid integer in `{0..4}`; score exact next `(agent_x', agent_y', obj_x', obj_y')` match accuracy and coordinate MSE in world coordinates.

### 2.2 Exact `K2-distill` Transfer Pipeline (Zero Ambiguity)
1. **Pinned Local Models (Verified in `~/.cache/huggingface/hub` — ZERO Downloads):**
   - Feasibility / Fast Contrast: `Qwen/Qwen3-0.6B` (`bf16`, snapshot `c1899de289a04d12100db370d81485cdf75e47ca`, Apache-2.0, ~1.3 GiB RAM).
   - Primary (if cache & 2.5–3.5 h slot budget permits after `0.6B` smoke): `mlx-community/Qwen3.5-27B-4bit` (snapshot `45797d2985a12c55e6473686e9ea91b95e959553`, Apache-2.0, ~16 GiB RAM).
2. **Deterministic Prompt & Strict Output Parser (`D_prompt`, `Train`-only):**
   - Fixed prompt template supplies exact integer `(agent_x, agent_y)`, `(obj_x, obj_y)`, `material_name`, `barrier` cells, and `(act_dx, act_dy)`, requesting strict JSON `{"agent_x": int, "agent_y": int, "obj_x": int, "obj_y": int}`.
   - Fixed regex/JSON parser validates integer bounds `{0..4}`; unparseable outputs are logged (`parse_fail_rate`) and dropped (never retried with ground truth).
   - Parsed predictions convert deterministically to target vectors $\tilde{y}_{\text{teacher}} = E(\hat{s}'_{\text{teacher}}, a, \text{material}) \in \mathbb{R}^{16}$.
3. **Unified K2 / F3 `PROJ_LR` Operator Fitting (Fixed $\alpha = 1.0$, Exact 1:1 ABI):**
   $$y = \mathrm{clip}\!\Big(x + U(V^\top x) + b,\; -4.0,\; +4.0\Big), \qquad U, V \in \mathbb{R}^{16\times 4},\; b \in \mathbb{R}^{16},\; \|U V^\top\|_2 \le 0.5$$
   - Fit $(U, V, b)$ via Adam (`lr=1e-2`, `weight_decay=1e-4`, `500` steps, early stopping on `Val`) minimizing $\frac{1}{N}\sum \|y_{\text{pred}} - \tilde{y}_{\text{teacher}}\|_2^2$ on `D_prompt` + `Train`, projecting spectral norm $\|U V^\top\|_2 \le 0.5$ after each step (`fac = sqrt(0.5 / sigma_max)` when `sigma_max > 0.5`) and after FP16 binary ABI (`304 B/op`) load.
   - **What is transferred:** Teacher's world-prior predictions across `D_prompt` distill into compact $(U, V, b)$ operating on `E_ent`. Comparing `K2-distill` against `C_scratch_S1` (`N=32` true transitions) AND `C_scratch_matched_N` (true transitions on `D_prompt` + `Train`) cleanly separates **teacher world-prior knowledge** from **distillation sample volume** and **encoder `E_ent` geometry**.

---

## 3. Matched Comparators (Identical S1 Inputs, Zero Hidden Oracle)

1. **`K2-distill`**: Fitted on teacher-predicted `D_prompt` + `Train`.
2. **`C_scratch_S1`** *(merged prior identical `C_bridge_only` & `C_scratch`)*: Identical rank-4 operator on identical S1 `x[0..15]`, fitted only on the `N=32` grounded `Train` transitions (zero teacher predictions).
3. **`C_scratch_matched_N`**: Identical operator fitted on ground-truth oracle labels for `D_prompt` + `Train` (distillation-volume upper control).
4. **`C_perm_align`**: Exact `K2-distill` operator with randomly permuted `x[8..15]` input columns of `V` while keeping evaluation inputs `x` identical.
5. **`C_rand_spec`**: Random orthogonal $(U, V)$ with exact singular values $\Sigma$ and $\|b\|_2$ matched to `K2-distill`.
6. **`C_phys_nonoracle`**: Simple deterministic physics baseline using **only** observable `x[0..7]` (assumes all non-barrier objects are movable — allowed to win if material priors add no value!).
7. **`C_oracle_privileged`** *(explicitly labeled privileged)*: Exact analytical physics with access to true hidden `movable` flag (ceiling reference only).
8. **`C_teacher_upper`**: Offline teacher queried directly on frozen `Test` prompts (post-freeze diagnostic ceiling only).

---

## 4. Teacher-Free Durable Parameter Correction Protocol (Exact Update Math)

*Honest framing (PI Review #2):* Because the standalone rank-4 map is stateless (activation reset is trivially memory-free), this protocol measures **durable parameter correction** of $(U, V, b)$ under counterfactual physics (NOT emergent recurrent activation memory).

- **Exact Simultaneous Pre-Update Delta Rule (`teacher_absent = true`, fixed $\alpha = 1$, $\eta = 0.05$):**
  On each grounded transition $(x_t, y_t^{\text{obs}})$ (where $y_t^{\text{obs}} = E(s'_{t})$ preserves `x_t[8..15]`), let $\hat{y}_t = \mathrm{clip}(x_t + U_t(V_t^\top x_t) + b_t, -4, 4)$, $e_t = \hat{y}_t - y_t^{\text{obs}}$:
  $$g_b = e_t, \qquad g_U = e_t (V_t^\top x_t)^\top, \qquad g_V = x_t (U_t^\top e_t)^\top$$
  Apply **joint L2 gradient clipping** $\|(g_U, g_V, g_b)\|_2 \le 1.0$, update $(U_{t+1}, V_{t+1}, b_{t+1}) = (U_t, V_t, b_t) - \eta\,(g_U, g_V, g_b)$ simultaneously from pre-update $(U_t, V_t)$, then re-project spectral norm $\|U_{t+1} V_{t+1}^\top\|_2 \le 0.5$.
- **3-Phase Protocol (`K2-distill`, `C_frozen_k2` ($\eta=0$), `C_scratch_S1` ($\eta=0.05$)):**
  1. **Phase A:** $T = 100$ randomly sampled counterfactual episodes (movable class $M$ bolted `movable=0`).
  2. **Phase B:** $T_{\text{gap}} = 50$ distractor episodes on unflipped class $B$ (parameter interference test).
  3. **Phase C (Frozen Evaluation — zero parameter updates during eval):** Evaluate post-gap held-out counterfactual class $M$ accuracy AND unflipped class $B$ retention accuracy.

---

## 5. Hierarchical Descriptive Evaluation & Integration Readiness

- **Hierarchical Aggregation:** Run $N = 6$ independent extraction/fitting seeds; average world-coordinate accuracy and MSE across the $20$ held-out disjoint scenarios per seed. Report **descriptive seed-level ($N=6$) paired effect sizes ($\Delta$), bootstrap 95% CIs, and per-scenario distributions** (no conflated $n=120$; no mandatory $p < 0.05$ gate).
- **Honest Readiness Classification (for future WP-06 F3 seeding):**
  - *Inherited Relational Transfer Ready:* `K2-distill` beats `C_scratch_S1`, `C_perm_align`, and `C_rand_spec` by a meaningful world-coordinate margin ($\Delta \ge +10\%$ exact next-state accuracy) AND demonstrates durable post-gap parameter correction over `C_frozen_k2` without catastrophic forgetting on class $B$.
  - *Structured Initialization Only (No Transfer Advantage):* Beats `C_rand_spec`/`C_perm_align` but does NOT beat `C_scratch_S1` — label honestly and allow only explicitly exploratory seeding.
  - *Negative Transfer:* Log honestly to guide revised WP-04b extraction without blocking F1/F3.
