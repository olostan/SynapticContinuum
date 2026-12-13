# SO-15 Prospective Specification — Wave 2E: Cross-Modal Patchscopes Rank-Scaling Law (`C = 10 -> 40 -> 80` Calibration Concepts → 20 Unseen Visual Classes on CIFAR-100, x299 Dual-GPU)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave2e_patchscopes_rank_scaling.py`
- **Target Host & Concurrent Dual-GPU Allocation (x299):**
  - `cuda:0` (RTX 3080 Ti 12 GiB): `Qwen/Qwen3-4B` (`L=9/36`, `bf16`, `local_files_only=True`)
  - `cuda:1` (RTX 3060 12 GiB): `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`L=6/24`, `bf16`, `local_files_only=True`)
- **Input Organ:** Self-Supervised `DINOv2-ViT-S/14` (`384D`) on real `CIFAR-100` images (`8` images/class × `100` classes). Patchscopes bridge trained strictly on `C ∈ {10, 40, 80}` concept-name anchors (**ZERO property labels!**), evaluated on `20` strictly unseen visual classes across 4 latent physical properties (`is_living`, `is_animal`, `is_manmade`, `is_vehicle`), ZERO entity text at test.
- **Seed Band:** `n = 8` independent class-split roots (`122951..122958`) × `3` calibration scales `C ∈ {10, 40, 80}`.
- **Output Artifacts:**
  - `runs/so15_sealed/wave2e_patchscopes_scaling_qwen3_4b_x299.json`
  - `runs/so15_sealed/wave2e_patchscopes_scaling_smollm2_1p7b_x299.json`

## 1. Scientific Questions & Prospective Hypotheses
1. **`H-W2E.1` (Monotonic Cross-Modal Rank-Scaling Gain):**
   - On `Qwen3-4B`, `PATCHSCOPES_LIVE_LMID` `AUROC` increases monotonically with calibration concept count `C` (`AUROC(C=80) > AUROC(C=40) > AUROC(C=10)`), achieving `AUROC(C=80) >= 0.70` and beating `GENUINE_SCRAMBLED_UPPER` by `>= +0.18` `AUROC` — despite receiving **ZERO property labels during bridge training**!
2. **`H-W2E.2` (Honest Comparison Against Property-Supervised `ADAPTER_ONLY_MATCHED`):**
   - Report honestly whether zero-property-label `PATCHSCOPES_LIVE_LMID` at `C = 80` closes the gap to (or beats) property-supervised `ADAPTER_ONLY_MATCHED` on `Qwen3-4B` and `SmolLM2-1.7B`.
