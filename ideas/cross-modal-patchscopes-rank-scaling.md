# I45 — Cross-Modal Early-Layer Patchscopes & Anchor-Coverage Hypothesis for Frozen Knowledge Organs

- **Provenance / Date:** 2026-12-13, SO-15 Wave 2B → Wave 2E → Wave 3C (Neon, derived from Ghandeharioun et al. 2024 *Patchscopes*; PI-reconciled closeout).
- **Status / Scope:** **Scoped Diagnostic Positive (SO-15 Wave 2B `n = 16`, Wave 2E `n = 8` [amended import-relocation freeze `f16a301 -> debcb6a`], Wave 3C `n = 8`, x299 dual-GPU).** Uses concept-name/class-supervised paired bridge calibration (`T_cal = anchors_all[y_cal]`, zero *property* labels) and textual Yes/No carrier prompts; NOT unsupervised calibration, NOT token-free latent dialogue, and NOT a universal scaling law.
- **Related Seeds:** `I26` (substrate-independent organ interfaces), `I35` (multi-slot latent organ interfaces), `I39` (epistemic saccades), `I43` (endogenous cross-organ alignment), [experiential-anchor-organ-commissioning.md](experiential-anchor-organ-commissioning.md).

---

## 1. Scientific Insight: The Rank-Starvation Bottleneck in Continuous Organ Bridging

In SO-15 Wave 2B, we implemented **true Patchscopes-style continuous `L_mid` residual patching** from self-supervised `DINOv2-ViT-S/14` (`384D`) directly into the `"X"` placeholder token of neutral carrier prompts inside frozen `Qwen/Qwen3-4B` (`L=9/36`, `d=2560`) and `SmolLM2-1.7B-Instruct` (`L=6/24`) with **zero entity name strings**. On 4 strictly unseen Imagenette classes:
- `PATCHSCOPES_LIVE_LMID` beat **genuine per-layer upper-transformer scrambling** on `Qwen3-4B` (`AUROC 0.5837 vs 0.4843`, `+0.0994 AUROC`), proving real upper-layer semantic computation was engaged.
- **However**, `ADAPTER_ONLY_MATCHED` (`0.6227`) beat `PATCHSCOPES_LIVE_LMID` (`0.5837`) on `Qwen3-4B` and crushed `SmolLM2-1.7B` (`0.5028`).

**Mathematical Diagnosis (`I45`):** A linear bridge $W: \mathbb{R}^{d_{\text{vis}}} \to \mathbb{R}^{d_{\text{LLM}}}$ calibrated on only $C$ anchor classes has rank at most $\min(d_{\text{vis}}, C - 1)$. At $C = 6$, the projected image vector is trapped inside a 5D simplex of the `2560D` LLM residual stream and cannot land on an unseen 7th concept's true semantic neighborhood. Crucially, unlike a property-supervised adapter (which can only predict properties it was explicitly trained on), a sufficiently high-rank concept-aligned Patchscopes bridge ($C \gg 10$) receives **zero property labels** and can answer **arbitrary novel physical-property queries** via the frozen LLM's upper layers.

## 2. PI-Reconciled Sealed Evidence (SO-15 Waves 2E & 3C, `n = 8` x299 Dual-GPU, CIFAR-100 `DINOv2 -> L_mid`)

- **Wave 2E (`f16a301 -> debcb6a`, amended 2-line import relocation prior to sealed run, `C = 10/40/80 -> 20` held-out CIFAR-100 classes, `n = 8`):**
  - `Qwen/Qwen3-4B` (`L = 9/36`): `0.7884 (C=10) -> 0.9056 (C=40) -> 0.948237 (C=80)` AUROC vs per-layer residual activation coordinate permutation (`0.408794`) and property-supervised ridge (`0.958455`).
  - `SmolLM2-1.7B-Instruct` (`L = 6/24`): `0.6694 (C=10) -> 0.7262 (C=40) -> 0.7555 (C=80)` AUROC vs activation permutation (`0.5177`).
  - *Scope:* `C = 6` Imagenette (Wave 2B) and `C = 10..80` CIFAR-100 (Wave 2E) are distinct tasks/datasets (not one universal curve); class count, sample count, and semantic coverage are confounded and singular spectrum was not isolated. Held-out classes are excluded from bridge calibration, not necessarily LLM pretraining; targets are coarse deterministic taxonomy.
- **Wave 3C (`cf19c1b -> 248e4b6`, `C = 80 -> 20` CIFAR-100, `n = 8`, all depths with root SDs):**
  - `Qwen3-4B` (held-out 20-class text ref `0.994983`, global 100-class `0.994626`): `12.5% (L=4)` Lin `0.963116 ± 0.0194` (`93.56%` above-chance fraction of held-out text ref) / MLP `0.914993 ± 0.0283` / Scrm `0.478686`; `25% (L=9)` Lin `0.955106 ± 0.0154` (`91.94%`) / MLP `0.916950 ± 0.0206` / Scrm `0.377737`; `50% (L=18)` Lin `0.474194 ± 0.0529` / MLP `0.504849 ± 0.0589` / Scrm `0.475644`.
  - `SmolLM2-1.7B` (held-out 20-class text ref `0.821615`, global 100-class `0.813015`): `12.5% (L=3)` Lin `0.820540 ± 0.0341` (`99.67%`) / MLP `0.783191 ± 0.0411` / Scrm `0.513111`; `25% (L=6)` Lin `0.824944 ± 0.0256` (`101.04%`, within sampled uncertainty of `0.821615`) / MLP `0.773112 ± 0.0223` / Scrm `0.522158`; `50% (L=12)` Lin `0.439516 ± 0.0465` / MLP `0.451916 ± 0.0393` / Scrm `0.449557`.
  - *Scope:* Depth collapse at `50%` is observed on the tested models, hooks, and textual prompts (no mechanistic proof of attention commitment). Future controls: concept-supervised adapter/retrieval with identical supervision and text-anchor oracle.
