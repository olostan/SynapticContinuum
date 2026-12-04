# EXP-0010 WP01-A — Design & Bounded A0 Instrumentation Verification

**Status:** `READY FOR WP01-A DESIGN REVIEW` (A0 instrumentation implemented and verified across all 3 cached local models in `10.9 s`; full A1 discovery/confirmation campaign **NOT yet executed**, awaiting PI scientific review and owner compute release).  
**Branch:** `experiment/exp-0010-wp01-a` (branched from `main@5124dd9` post-EXP-0009 PR #28 merge; EXP-0010 charter cherry-picked cleanly from `03509a6` with zero edits to historical evidence).  
**Scope:** `A0_instrumentation` + `A1_causal_mechanism` only (no A2 standalone runtime, no A3/A4, no Track B).

---

## 1. Scientific Questions & Critical Challenges to Prior Assumptions

WP01-A tests **Hypothesis A1**: *Does a pretrained LLM implement a causally localized, context-dependent computational mechanism for a physical affordance relation—distinct from merely linearly decodable information or static word-embedding lookup—and what is its empirical causal dimensionality?*

Four deliberate departures from EXP-0009 K2-distill:
1. **Isolate causal relation computation from gridworld coordinate math & JSON formatting.** EXP-0009 K2-distill bundled 2D grid arithmetic, material affordance, and strict JSON output; `Qwen3-0.6B` scored near chance (`45.0%`) and `Qwen3.5-27B` scored `65.0%`, making negative transfer uninterpretable. Here we isolate a single **context-dependent physical push affordance** relation with clean single-token forced-choice logits (`move` vs `stay`).
2. **Defeat static word-embedding / bag-of-words shortcuts by construction.** Every prompt places **two** entities in context (one movable, one fixed, 50/50 order-balanced, zero giveaway adjectives like *"heavy"* or *"light"*). The model cannot answer from bag-of-words or entity-embedding similarity; it must bind which entity is pushed (`target_swap`) and integrate whether a contextual constraint overrides intrinsic movability (`constraint_flip`).
3. **Do NOT lock to 16D rank-4.** Instead of assuming a fixed 16D/rank-4 operator representation, A1 empirically sweeps causal subspace rank $k \in \{1, 2, 4, 8, 16, 32, \text{full}\}$ on `dev` (from discovery-only contrastive SVD) and compares **linear-probe directions** against **probe-orthogonal causal components** and **local layer-update approximations** (low-rank affine vs gated/bilinear diagnostics) to let data dictate WP03-A's representation.
4. **Exploit architecture diversity on hand (Pure Transformer vs Hybrid GatedDeltaNet + Full Attention).** Comparing `Qwen3-0.6B` (28 full-attention layers) against `Qwen3.5-9B-MLX-4bit` (24 `GatedDeltaNet` linear-attention + 8 full-attention layers, 3:1 ratio) and conditionally `Qwen3.5-27B-4bit` (48 linear + 16 full) directly tests whether causal entity-role binding and contextual override concentrate in **full-attention layers**, **recurrent/SSM-like linear-attention layers**, or **MLP layers**.

---

## 2. Host, Model Inventory & Bounded A0 Verification Results

Verified locally on Apple M5 Pro (`18` CPU cores, `20` GPU cores, `64 GiB` unified memory, macOS 27.2, Python `3.11.15`, `mlx_lm 0.32.2`, `transformers 5.21.0`, `numpy 2.4.6`; **zero downloads**, strictly serial execution). Full machine-readable record in [results/a0_verification_summary.json](results/a0_verification_summary.json).

| Model Alias (Cached Snapshot) | Architecture (`L`, `D`, Layer Types) | Quant | Load / Fwd (`B=1`) | Peak Metal | Full-Seq No-Op Parity | Repeat Parity | `B=1` vs `B=2` Drift | Final-Layer Patch Err | Rank-1 Subspace Err | 4-Pair Discovery Sanity (`ts`, `cf`, mass) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3_0.6b` (`c1899de289a0`) | Pure Qwen3 (`28L`, `1024D`, 28 full) | BF16 | `0.40s` / `10.4 ms` | `1.40 GB` | **`0.00e+00`** | **`0.00e+00`** | `3.12e-02` | **`0.00e+00`** | **`0.00e+00`** | `4/8` (`ts=2/4, cf=2/4`, mass `0.997`) |
| `qwen3_5_9b_4bit` (`938d8919941c`) | Hybrid Qwen3.5 (`32L`, `4096D`, 24 lin + 8 full) | 4-bit | `1.05s` / `87.4 ms` | `5.50 GB` | **`0.00e+00`** | **`0.00e+00`** | `3.12e-01` | **`0.00e+00`** | **`0.00e+00`** | `7/8` (`ts=3/4, cf=4/4`, mass `0.918`) |
| `qwen3_5_27b_4bit` (`45797d2985a1`) | Hybrid Qwen3.5 (`64L`, `5120D`, 48 lin + 16 full) | 4-bit | `3.0s` / `282.1 ms` | `15.56 GB` | **`0.00e+00`** | **`0.00e+00`** | `6.09e-01` | **`0.00e+00`** | **`0.00e+00`** | `8/8` (`ts=4/4, cf=4/4`, mass `0.989`) |

### Key A0 Empirical Findings (Already Inform Design Decisions)
1. **Bit-exact non-invasive instrumentation (`0.00e+00`):** `src/mlx_hooks.py` runs the exact native `mlx_lm` layer sequence (including `GatedDeltaNet` + `create_ssm_mask` on `is_linear` layers and gated SDPA + `create_attention_mask` on full-attention layers) without monkey-patching weights or module methods.
2. **Why `batch_size=1` is locked:** `mlx_lm`'s `create_attention_mask` and `create_ssm_mask` do not apply padding masks when `cache=None`, AND even on equal-length batches, BF16 GEMV (`B=1`) vs GEMM (`B=2`) tiling causes `0.03–0.61` logit drift. At `B=1`, repeatability is bit-exact (`0.00e+00`) and latency is only `10.4 ms` (`0.6B`), `87.4 ms` (`9B`), and `282.1 ms` (`27B`).
3. **Prompt format & tokenization catches resolved in A0:**
   - Raw completion yielded low target mass (`0.19` on `9B`); switching to `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` raised target mass to `0.92–0.997` on single tokens `'move'` / `'stay'` across all three models.
   - Initial wording (*"Both objects sit freely on a smooth floor"*) physically contradicted a fixed stone pillar; replacing with unambiguous *"Nothing blocks the space behind them"* and *"The {target} is bolted tightly to the floor"* (zero giveaway adjectives, 50/50 balanced option order `"move or stay"` vs `"stay or move"`) cleanly resolved the confound (`9B`: `7/8`, `27B`: `8/8` on 4 discovery pairs).
   - Initial unrelated control list had 11 multi-token words; replaced all with verified single-token words across all 3 tokenizers (`0` multi-token warnings).

---

## 3. Experimental Design for Stage A1 (Frozen Upon Design Approval)

### 3.1 Primary Relation Family & Strictly Disjoint Splits (`src/dataset_push_affordance.py`)
- **Two minimal-pair factors** within the single push-affordance family:
  1. `target_swap`: Same two entities in context, unobstructed space; swaps which entity is pushed (`movable` -> `move`, `fixed` -> `stay`). Tests **entity-role binding + intrinsic affordance retrieval**.
  2. `constraint_flip`: Same two entities in context, same pushed movable entity; flips unobstructed (`move`) vs bolted/wedged/welded (`stay`). Tests **contextual constraint override**.
- **Compositional holdout (`confirmation` only):** Asymmetric constraints with explicit negation (*"The {fix_obj} is bolted down, whereas the {mov_obj} is not bolted and has open space behind it"* vs vice versa) on unseen entities and unseen template.
- **Strict disjointness (unit-tested in `tests/test_wp01_a.py`):**
  - `discovery`: 8 movable + 8 fixed entities, 4 templates -> `64 target_swap + 64 constraint_flip = 128 pairs` (`256` prompts).
  - `dev`: 4 disjoint movable + 4 disjoint fixed entities, 2 disjoint templates -> `32 target_swap + 32 constraint_flip = 64 pairs` (`128` prompts).
  - `confirmation` (FROZEN, touched ONCE after locking sites/ranks): 6 disjoint movable + 6 disjoint fixed entities, 3 disjoint templates + 1 compositional template -> `48 target_swap + 48 constraint_flip + 24 compositional = 120 pairs` (`240` prompts).
  - `unrelated_specificity`: 32 binary factual/comparison prompts outside physical pushing (all verified single-token answers).

### 3.2 Stage A1-Discovery & Dev Selection (No Confirmation Access)
For each model (`qwen3_0.6b`, `qwen3_5_9b_4bit`, and conditionally `qwen3_5_27b_4bit`):
1. **Teacher competence audit** on `discovery` and `dev` separately for `target_swap` and `constraint_flip`: accuracy, mean logit diff $\text{LD}(x) = \ell(\text{move}) - \ell(\text{stay})$, mean target mass $P(\text{move}) + P(\text{stay})$, and chance (`50%`).
   - **Predeclared competence gate:** `dev` accuracy `>= 80%` and mean target mass `>= 0.70`. Models below gate (likely `qwen3_0.6b`) are reported honestly as low-competence comparators without conditioning confirmation on teacher success.
2. **Decodable vs Causal Dissociation Sweep** across all layers $\ell \in \{0, \dots, L-1\}$ and sublayers (`resid_post`, `attn_out`, `mlp_out`) at aligned token positions (`final_decision_pos = -1`, plus `target_entity_end_pos` and `constraint_clause_end_pos` for `resid_post`):
   - **Decodable score:** L2-regularized linear probe trained strictly on `discovery`, evaluated on `dev` (accuracy & AUROC).
   - **Causal score (activation patching):** On `dev` minimal pairs, patch `donor -> base` in both directions (`stay -> move` and `move -> stay`), measuring:
     - Normalized logit-diff recovery: $R = (\text{LD}_{\text{patched}} - \text{LD}_{\text{base}}) / (\text{LD}_{\text{donor}} - \text{LD}_{\text{base}})$ (computed over pairs with $|\text{LD}_{\text{donor}} - \text{LD}_{\text{base}}| > 0.5$ to avoid division by near-zero noise, while also reporting raw $\Delta \text{LD}$ and unconditional decision flip rate over ALL pairs!).
     - Decision flip rate: fraction of pairs where $\text{sign}(\text{LD})$ flips to match the donor.
   - **Explicit dissociation diagnostic:** Compare peak-probe layers vs peak-causal layers, and test **probe-direction ablation** (ablate the 1D linear probe direction at the top causal site: does causal patching still succeed via orthogonal components, or is the probe direction causally sufficient?).
   - **Hybrid layer-type comparison (`Qwen3.5`):** Quantify causal patching recovery in `full_attention` layers (layers `3, 7, 11, ...`) vs `linear_attention` (GatedDeltaNet) layers vs `mlp_out`.
3. **Empirical Subspace Rank & Compact Operator Diagnostic (on `discovery` -> `dev`)**:
   - At the top localized causal site(s) selected on `dev`, compute orthonormal contrastive SVD basis $U_k \in \mathbb{R}^{D \times k}$ strictly from `discovery` pair deltas, and sweep $k \in \{1, 2, 4, 8, 16, 32, \text{full}\}$ on `dev` (plus dose-response $\alpha \in \{-1, 0, 0.5, 1, 2\}$).
   - Fit a lightweight local layer-update diagnostic on `discovery` (`resid_pre -> attn_out/mlp_out` restricted to the localized causal subspace) comparing rank-$r$ affine vs gated/bilinear residuals on `dev` — purely as an A1 measurement to inform whether WP03-A (A2) needs nonlinear/gated operators or higher rank than 16D/rank-4.

### 3.3 Stage A1-Confirmation (Locked Parameters, Single Pass on Held-Out Split)
Lock `(layer_idx, site, pos, selected_rank_k)` per factor from `dev`, freeze code/config, and evaluate ONCE on `confirmation` (`120` pairs) + `unrelated_specificity` (`32` prompts) with **all 7 required controls**:
1. `noop_hook`: bit-exact parity (`0.00e+00`) verified in the same run.
2. `teacher_competence`: unmodified held-out accuracy, logit diff, target mass, chance `50%`.
3. `matched_minimal_pairs`: full-vector and locked rank-$k$ donor patching (both directions), plus **zero/mean ablation** and **corrupt-then-restore** rescue.
4. `random_norm_site`: (a) random vector matched to the exact L2 norm of the intervention delta at the locked site; (b) donor patch at a predeclared random non-selected layer/site.
5. `shuffled_donor`: (a) cross-pair mismatched donor (wrong pair, opposite label) and (b) same-label different-entity donor (tests whether patching transfers a generic output-token bias vs entity/context-specific computation).
6. `unrelated_behavior`: apply the exact same rank-$k$ / directional intervention vector at the locked site during the 32 `unrelated_specificity` prompts; measure accuracy drop, logit-diff shift, and probability shift toward `move`/`stay`.
7. `heldout_confirmation`: paired cluster bootstrap 95% CIs (`2,000` resamples clustered by `(movable_entity, fixed_entity)` pair) across `target_swap`, `constraint_flip`, and `compositional`.

**Predeclared practical effect criteria (not pass/fail of the project, but gate for claiming a localized causal mechanism):**
- Held-out normalized causal recovery `>= 0.30` AND decision flip rate exceeding `random_norm_site` and `shuffled_donor` by `>= +0.25` (95% cluster-bootstrap CI excluding 0), AND `unrelated_behavior` accuracy drop `<= 0.05` and target-token (`move`/`stay`) probability shift `<= 0.05`.

---

## 4. Compute Budget & Execution Plan (Within Proposed 2h Wall / 90m Compute Cap)

Based on exact measured A0 timings (`B=1`, M5 Pro, serial execution):
- **`qwen3_0.6b`** (`10.4 ms/fwd`): full A1 (discovery + dev layer/site sweep + rank sweep + confirmation + controls $\approx 15,000$ fwds) $\approx \mathbf{3\text{–}4\text{ min}}$.
- **`qwen3_5_9b_4bit`** (`87.4 ms/fwd`):
  - Discovery + dev competence & single-pass activation capture (`384` fwds): `~0.6 min`.
  - Dev layer/site patching sweep (`32` layers $\times$ `3` sites $\times$ `64` pairs $\times$ `2` dirs $\approx 12,288$ fwds, or staged: `resid_post` across all 32 layers + `attn_out`/`mlp_out` across all 32 layers on a 32-pair dev subset, then top-6 layers on full 64-pair dev): `~18–22 min`.
  - Subspace rank sweep + dose-response + local update diagnostic on `dev`: `~4 min`.
  - Locked `confirmation` (`120` pairs $\times$ 8 conditions) + `unrelated_specificity` (`32` prompts): `~5 min`.
  - **Subtotal `9B`: `~30–35 min`.**
- **`qwen3_5_27b_4bit`** (`282.1 ms/fwd`, conditional escalation if `9B` finishes cleanly inside budget):
  - Competence + full-layer `resid_post` localization on `32`-pair `dev` subset (`64` layers $\times$ `32` pairs $\times$ `2` dirs $\approx 4,096$ fwds $\approx 19\text{ min}$) + top-layer sublayer/rank/confirmation (`~10 min`): **Subtotal `27B`: `~30 min`.**
- **Total planned compute:** `~65–70 min` (well inside `<= 90 min` compute / `<= 120 min` wall cap, leaving `~30 min` for analysis & report).

---

## 5. Alternatives Considered & Unresolved Questions for PI Review

1. **Single-token forced choice (`move`/`stay`) vs multi-token / free-form readout:** We chose single-token forced choice because it gives clean, continuous logit differences and avoids generation-length confounds. *Question for PI:* Is single-token `move`/`stay` sufficient for WP01-A, or should we also include a small greedy multi-token generation spot-check on `confirmation` to verify no post-first-token divergence?
2. **Staged vs exhaustive sublayer sweep on `9B` / `27B`:** On `9B`, sweeping all `32` layers $\times$ `3` sites on all `64` dev pairs takes `~18 min`; on `27B` (`64` layers), sweeping all `64` layers for `resid_post` on a `32`-pair balanced `dev` subset (`16 ts + 16 cf`) takes `~19 min`, then zooming into top-8 layers for `attn_out`/`mlp_out`. *Question for PI:* Should we run `27B` within the same 90m slot if `9B` already passes the competence gate cleanly, or reserve `27B` only if `9B` is ambiguous/weak (keeping WP01-A even tighter at `~40 min`)?
3. **Same-label donor vs cross-pair opposite-label donor in `shuffled_donor`:** At `final_decision_pos = -1`, late-layer patching may transfer the *decision* (`move` vs `stay`) regardless of entity identity, whereas mid-layer patching at `target_entity_end_pos` or `constraint_clause_end_pos` tests upstream **entity-role / constraint computation** before the decision head. Including **both** positions (`-1` and `target_entity_end_pos` / `constraint_clause_end_pos`) and **both** shuffled-donor variants directly separates "late output-decision steering" from "mid-network relational computation"! *Question for PI:* Do you endorse requiring positive causal specificity at an **upstream position or mid-network site** (before the final decision readout) as a distinct diagnostic alongside final-position patching?
4. **4-bit quantization caveat on `9B` / `27B`:** Both `Qwen3.5-9B` and `Qwen3.5-27B` in local cache are 4-bit MLX quantized, whereas `Qwen3-0.6B` is BF16. Any null or noisy fine-grained Jacobian finding on `9B`/`27B` must disclose 4-bit quantization as a potential confound (not claim absence in full precision).
