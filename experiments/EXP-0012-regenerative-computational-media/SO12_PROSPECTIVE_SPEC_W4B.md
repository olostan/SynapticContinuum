# EXP-0012 SO-12 Wave 4B — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117801..117816` execution)
- **Source:** `src/so12_w4b_compositional_qwen_organ.py`
- **Model & Hardware:** Live local `Qwen/Qwen3-0.6B` (`float32` on M5 Pro MPS, Layer 24 contextual hidden states, `enable_thinking=False` chat template, `48` live forward passes, zero curated answer table).
- **Sealed Seeds:** `117801..117816` (`n = 16` independent random train/test pair splits, `12` train-anchor pairs / `12` strictly held-out test pairs = `24` held-out compositional scenarios per root).

## Scientific Questions & Falsifiers

1. **H4B.1 — Compositional / Negation Advantage Over Static Cosine Retrieval:**
   - Wave 1 `E3B` honestly showed static `SIMPLE_COSINE_RETRIEVAL` (`0.7500`) beat live `Qwen3-0.6B` (`0.6875`) on single-word associative pairs. On 24 compositional/negation/temporal-order minimal pairs sharing identical content words in opposite causal polarities:
   - **Prediction / Falsifier:** `static_cosine_acc` drops near chance (`<= 0.58`), while live `Qwen3-0.6B` L24 (`qwen3_hidden_mlp_acc` and `qwen3_hidden_ridge_acc`) achieves `>= 0.72` (beating `static_cosine_acc`, `shuffled_anchor_acc`, and `no_organ_native_acc` by `>= +0.20`).
2. **H4B.2 — Nonlinear MLP Ingress vs Linear Ridge:**
   - Tests whether a small 2-layer nonlinear MLP adapter inside the isolated I26 driver (`qwen3_hidden_mlp_acc`) improves over linear ridge (`qwen3_hidden_ridge_acc`) and zero-shot text logits (`qwen3_text_baseline_acc`) on held-out compositional pairs.
3. **H4B.3 — Epistemic Verification & Post-Withdrawal Native Autonomy:**
   - Under an adversarial inverted live `Qwen3-0.6B` organ, provisional verification (`misleading_ver_corr`) significantly suppresses native corruption relative to immediate unverified commit (`misleading_imm_corr`) while slashing organ trust (`misleading_ver_w_org <= 0.15`).
   - After disconnecting the Qwen organ completely (`NoOpEpistemicOrgan`), consolidated native weights retain `post_withdrawal_native_acc >= 0.75` autonomously.
