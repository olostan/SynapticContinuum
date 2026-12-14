# SO-17 Track 2A Prospective Spec: Prompt-Free Non-Unary Random-Pair `q_rel` Consultation

- **Stage / Gate:** Discovery Diagnostic (`226301..226304` on M5 Pro `Qwen3-0.6B`; candidate scale-up to `x299` `Qwen3-4B` + `SmolLM2-1.7B` ONLY if smoke passes non-triviality gate).
- **Predecessor Evidence & Diagnosed Confounds (SO-16 `W2B`, `W3B`, `W5A`):**
  1. **Oracle Opposite-Class `build_pairs` Sampling:** `so16_w2b` and `so16_w5a` exclusively sampled `(LARGE_HUGE, TINY_SMALL)` or `(LIVING, NON-LIVING)` pairs, guaranteeing zero same-class or same-tier pairs. Every relational label reduced to a **unary difference** $\text{sign}(f(X) - f(Y))$.
  2. **`X - Y` Unary Ridge Baseline:** Because the task was unary-separable, a trivial linear ridge vector on `X_dino - Y_dino` achieved `0.8539` AUROC on `R1_PHYSICAL_SIZE` (`n_sup=4`) in `w5a_taskcond_tokenfree_qwen3_4b_x299.json`, *beating* `Qwen3-4B` `tc_L75 = 0.8130` (`H-W5A.2 = false`). Meanwhile `SCRAMBLED_UPPER` scored `0.8354` on `R2_LIVING_VS_OBJECT` (higher than unscrambled `tc_L75 = 0.7984`), proving linear residual difference leakage survived upper-layer scrambling.
  3. **English Textual Task Prompts:** `W5A` relied on human-authored English prompts (`"Is X physically larger than Y? Answer:"`) rather than a native-originated continuous query `q_rel`.
  4. **`2560 x 2560` Primal Ridge Bottleneck:** `fit_ridge_vec` solved $O(d^3)$ primal systems in `2560D` for `n=4..160` samples, stalling `W5A` to `969 s` on `x299` due to CPU OpenBLAS contention.

## 1. Mathematical & Experimental Design

### 1.1 Dual `n x n` Woodbury Ridge Fix
For $X \in \mathbb{R}^{n \times d}$ with $n \ll d$, replace primal $(X^T X + \lambda I_d)^{-1} X^T Y$ with exact dual Woodbury form:
$$W = X^T (X X^T + \lambda I_n)^{-1} Y$$
Complexity drops from $O(d^3)$ to $O(n^3 + n^2 d)$ (`< 0.2 ms` per solve), eliminating the `W5A` OpenBLAS bottleneck.

### 1.2 Unconfounded Random-Pair Split & Strictly Non-Unary Relations
- **Dataset:** Real CIFAR-100 `DINOv2-ViT-S/14` (`384D`, `2400` images, `100` fine classes across `20` coarse superclasses) from `/tmp/sc16_cifar100_3organs.bin`.
- **Zero-Leakage Class Split:** Within each of the `20` superclasses (`5` fine classes each), assign `3` fine classes to `cal_cls` (`60` classes) and `2` fine classes to strictly unseen `ho_cls` (`40` classes, `2` unseen fine classes per superclass).
- **Single-Concept Bridge (`W_bridge`):** Trained *only* on `60` single-concept class means `X_cal` -> `"Concept: {name}"` hidden states at `l_mid = max(1, int(0.125 * n_layers))` via dual `60 x 60` ridge. Zero relational labels.
- **Strictly Non-Unary Random-Pair Relations** (`n_sup=48` train pairs from `cal_cls`, `n_te=120` unseen-class test pairs from `ho_cls`):
  1. **`R1_LIVING_XNOR`:** $\mathbb{I}[\text{living}(X) == \text{living}(Y)]$ — balanced random pairs across `cal_cls` / `ho_cls`. Both `UNARY_X_MINUS_Y_RIDGE` and `STATIC_COSINE` are mathematically near `0.50` because `(bear, rose)` are visually dissimilar yet both living.
  2. **`R2_SAME_SUPERCLASS`:** $\mathbb{I}[\text{coarse}(X) == \text{coarse}(Y) \land \text{fine}(X) \ne \text{fine}(Y)]$ — cross-fine taxonomic equivalence on unseen classes. `UNARY_X_MINUS_Y_RIDGE` is near `0.50`; `RAW_DINO_MLP` & `STATIC_COSINE` provide strong visual-similarity baselines.
  3. **`R3_ASYM_ANIMAL_XNOR_MANMADE`:** $\mathbb{I}[\text{animal}(X) == \text{manmade}(Y)]$ — asymmetric non-unary cross-property equivalence (`(lion, chair)=1`, `(oak tree, shark)=1`, `(oak tree, chair)=0`, `(chair, oak tree)=1`).

### 1.3 Prompt-Free Continuous Query Consultation (`PROMPTFREE_QREL`)
- **Fixed Carrier (Zero Task Words):** `"Q X Y R"` (identical across all relations).
- At `layers[l_mid]`, inject continuous `q_rel` at `Q`, `p_X` at `X`, `p_Y` at `Y`.
- Read continuous $h_{L_{75}}(R)$ (`l_75 = int(0.75 * n_layers)`) with zero token decoding.
- `q_rel` (`d_model`-dim, L2-regularized) is optimized on `n_sup` training pairs via short frozen-LLM gradient steps (`AdamW`, `6` steps), then `h_{L75}(R)` is mean-centered and read out with dual `n x n` Woodbury ridge.

### 1.4 Baselines & Falsification Controls
1. `UNARY_X_MINUS_Y_RIDGE` (sanity check: must sit near `0.50` on all 3 relations).
2. `STATIC_COSINE` (`cos(X_dino, Y_dino)`).
3. `RAW_DINO_MLP` (2-layer ReLU MLP on `[X, Y, X*Y, |X-Y|]` trained on the exact same `n_sup` pairs — strong native non-linear comparator!).
4. `Q_ZERO_SHAM` (identical `"Q X Y R"` pass + dual ridge readout with `q_rel = 0`).
5. `SCRAMBLED_UPPER` (identical `q_rel, p_X, p_Y` with upper layers `l_mid+1..l_75` permuted).
6. `TEXT_PROMPT_ORACLE` (English relation prompt upper bound).

## 2. Prospective Hypotheses & Pruning Rule
- **H-T2A.1 (Non-Unarity Verified):** `UNARY_X_MINUS_Y_RIDGE` AUROC $\in [0.42, 0.58]$ across all 3 relations.
- **H-T2A.2 (Prompt-Free `q_rel` Steering):** `PROMPTFREE_QREL` beats BOTH `Q_ZERO_SHAM` ($\ge +0.05$) and `SCRAMBLED_UPPER` ($\ge +0.05$) on unseen `ho_cls` pairs.
- **H-T2A.3 (Value Over Native Non-Linear Baseline):** `PROMPTFREE_QREL` matches or exceeds `RAW_DINO_MLP` on abstract semantic equivalence (`R1_LIVING_XNOR` / `R3_ASYM`) under scarce `n_sup=48`.
- **Early-Prune Decision Rule:** If on `Qwen3-0.6B` smoke (`n=4`) `PROMPTFREE_QREL` fails `H-T2A.2` OR gets beaten decisively (`> 0.08` AUROC) by `RAW_DINO_MLP` across all relations, diagnose whether failure is model-scale (`0.6B` insufficient semantic reasoning vs `4B`) or fundamental prompt-free `q_rel` non-identifiability before allocating `x299` `Qwen3-4B` GPU compute.
