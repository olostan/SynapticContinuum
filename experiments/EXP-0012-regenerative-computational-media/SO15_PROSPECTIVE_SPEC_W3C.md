# SO-15 Prospective Specification — Wave 3C: Diagnosing `SmolLM2-1.7B` vs `Qwen3-4B` Patchscopes Gap (Exact Text-Oracle Ceiling, Depth Sweep `12.5% / 25% / 50%`, & Linear vs 2-Layer MLP Bridge, x299 Dual-GPU)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave3c_patchscopes_depth_mlp_x299.py`
- **Target Host & Concurrent Dual-GPU Allocation (x299):**
  - `cuda:0` (RTX 3080 Ti 12 GiB): `Qwen/Qwen3-4B`
  - `cuda:1` (RTX 3060 12 GiB): `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- **Seed Band:** `n = 8` independent class-split roots (`123001..123008`, `C = 80 -> 20` unseen CIFAR-100 classes, ZERO entity text, ZERO property labels).
- **Output Artifacts:**
  - `runs/so15_sealed/wave3c_patchscopes_diag_qwen3_4b_x299.json`
  - `runs/so15_sealed/wave3c_patchscopes_diag_smollm2_1p7b_x299.json`

## 1. Scientific Questions & Prospective Hypotheses
1. **`H-W3C.1` (Separating Model Semantic Ceiling from Bridge Bottleneck):** Measure exact 100-class `TEXT_ORACLE_UPPER_BOUND` AUROC for both models and compute `%Oracle` recovered above chance by Linear vs 2-Layer MLP Patchscopes bridges across `L ∈ {12.5%, 25%, 50%}`.
2. **`H-W3C.2` (Can Depth Selection or MLP Bridge Unlock `SmolLM2-1.7B`?):** Test whether optimal depth or a 2-layer regularized MLP bridge lifts `SmolLM2-1.7B` above Wave 2E's `0.7555` AUROC (`>= 0.80` or `>= 70%` of its own text-oracle ceiling), or whether `SmolLM2-1.7B`'s gap is strictly bounded by its own weaker text-oracle semantic ceiling.
