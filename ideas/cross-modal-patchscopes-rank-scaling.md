# I45 — Cross-Modal Mid-Layer Patchscopes & Rank-Sufficiency Scaling Law for Frozen Knowledge Organs

- **Provenance / Date:** 2026-12-13, SO-15 Wave 2B → Wave 2E (Neon, derived from Ghandeharioun et al. 2024 *Patchscopes* and Wave 2B's discovery that rank-6 linear continuous patching into `Qwen3-4B` beats genuine upper-layer scrambling yet trails a matched vision-only adapter).
- **Status / Scope:** **Tested in SO-15 Wave 2B (`C = 6` Imagenette, `n = 16` x299 dual-GPU, `10,304` live fwds/model) & Wave 2E (`C = 10 -> 40 -> 80` CIFAR-100, x299 dual-GPU).**
- **Related Seeds:** `I26` (substrate-independent organ interfaces), `I35` (multi-slot latent organ interfaces), `I39` (epistemic saccades), `I43` (endogenous cross-organ alignment).

---

## 1. Scientific Insight: The Rank-Starvation Bottleneck in Continuous Organ Bridging

In SO-15 Wave 2B, we implemented **true Patchscopes-style continuous `L_mid` residual patching** from self-supervised `DINOv2-ViT-S/14` (`384D`) directly into the `"X"` placeholder token of neutral carrier prompts inside frozen `Qwen/Qwen3-4B` (`L=9/36`, `d=2560`) and `SmolLM2-1.7B-Instruct` (`L=6/24`) with **zero entity name strings**. On 4 strictly unseen Imagenette classes:
- `PATCHSCOPES_LIVE_LMID` beat **genuine per-layer upper-transformer scrambling** on `Qwen3-4B` (`AUROC 0.5837 vs 0.4843`, `+0.0994 AUROC`), proving real upper-layer semantic computation was engaged.
- **However**, `ADAPTER_ONLY_MATCHED` (`0.6227`) beat `PATCHSCOPES_LIVE_LMID` (`0.5837`) on `Qwen3-4B` and crushed `SmolLM2-1.7B` (`0.5028`).

**Mathematical Diagnosis (`I45`):** A linear bridge $W: \mathbb{R}^{d_{\text{vis}}} \to \mathbb{R}^{d_{\text{LLM}}}$ calibrated on only $C$ anchor classes has rank at most $\min(d_{\text{vis}}, C - 1)$. At $C = 6$, the projected image vector is trapped inside a 5D simplex of the `2560D` LLM residual stream and cannot land on an unseen 7th concept's true semantic neighborhood. Crucially, unlike a property-supervised adapter (which can only predict properties it was explicitly trained on), a sufficiently high-rank concept-aligned Patchscopes bridge ($C \gg 10$) receives **zero property labels** and can answer **arbitrary novel physical-property queries** via the frozen LLM's upper layers.

## 2. Sealed Evidence (SO-15 Wave 2E, `f16a301`, `n = 8` x299 Dual-GPU, CIFAR-100 `DINOv2 -> L_mid`)

**`H-W2E.1` STRONGLY PASSED (Rank-Sufficiency Scaling Law Confirmed):**
- **`Qwen/Qwen3-4B` (`L=9/36`, `cuda:0` RTX 3080 Ti, ZERO entity text, ZERO property labels during bridge training, evaluated on `20` strictly unseen visual classes):**
  - `C = 10`: `LIVE_AUC = 0.7884` vs `SCRAM_AUC = 0.4314` (`+0.3571`) vs property-supervised `ADAPT_AUC = 0.7814` (`+0.0070`)
  - `C = 40`: `LIVE_AUC = 0.9056` vs `SCRAM_AUC = 0.4234` (`+0.4822`) vs `ADAPT_AUC = 0.9221` (`-0.0165`)
  - **`C = 80`: `LIVE_AUC = 0.9482` vs `SCRAM_AUC = 0.4088` (`+0.5394` AUROC!!)** vs `ADAPT_AUC = 0.9585` (`-0.0102`)
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct` (`L=6/24`, `cuda:1` RTX 3060):** Monotonic scaling `0.6694 (C=10) -> 0.7262 (C=40) -> 0.7555 (C=80)` (`+0.2378` over genuine upper-layer scrambling `0.5177`), honestly trailing property-supervised `ADAPT_AUC (0.9585)` on the smaller 1.7B model.
- **Architectural Implication for `I26`:** Resolves SO-14's `L0` continuous ingress bottleneck: high-rank (`C = 80`) continuous Patchscopes `L_mid` residual patching from a self-supervised vision organ (`DINOv2`) into frozen text-only LLMs unlocks near-oracle zero-property-label AUROC on unseen visual categories, while low-rank (`C = 6`) bridges remain rank-starved (`0.5837`).
- **Wave 3C Depth & Linearity Window (`cf19c1b`, `n = 8` x299 Dual-GPU):** Comparing Linear Ridge vs 2-Layer MLP across `{12.5%, 25%, 50%}` depth against exact 100-class `TEXT_ORACLE_UPPER_BOUND` (`Qwen3-4B = 0.9946`, `SmolLM2-1.7B = 0.8130`) proved: (1) **Linear Ridge beats 2-Layer MLP** on both models (`0.9631 vs 0.9150` on `Qwen3-4B`; `0.8249 vs 0.7731` on `SmolLM2-1.7B`), recovering **`93.6%` of `Qwen3-4B`'s text oracle (`12.5%` depth)** and **`101.0%` of `SmolLM2-1.7B`'s text oracle (`25%` depth)**; and (2) **patching at `50%` depth collapses to chance on both models (`0.4742 / 0.4395`)**, identifying a sharp **`12.5%–25%` early-layer linear injection window**.
