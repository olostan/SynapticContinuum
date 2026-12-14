# SO-15 Prospective Specification — Wave 2B: TRUE Patchscopes Continuous `L_mid` Vision-to-LLM Patching on Real Unseen `Imagenette2-160` Photographs (x299 Dual-GPU)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave2b_patchscopes_lmid_x299.py`
- **Target Host & Concurrent Dual-GPU Allocation (x299):**
  - `cuda:0` (RTX 3080 Ti 12 GiB): `Qwen/Qwen3-4B` (`L=9/36`, `bf16`, `local_files_only=True`)
  - `cuda:1` (RTX 3060 12 GiB): `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`L=6/24`, `bf16`, `local_files_only=True`)
- **Input Organ:** Self-Supervised `DINOv2-ViT-S/14` (`384D`) on real `Imagenette2-160` photographs; **ZERO entity name strings** ever enter the LLM prompt (neutral carrier `"Concept: X. Question: ..."`). Bridge trained strictly on 6 Calibration classes; evaluated strictly on **4 UNSEEN held-out classes** (`80` held-out photos × `4` properties per root).
- **Seed Band:** `n = 16` independent class-split roots (`122701..122716`, disjoint from discovery `222701..222708`).
- **Metrics (Class-Imbalance-Proof):** Macro-Balanced Accuracy (`BalAcc`, chance `0.5000`) and Exact Mann-Whitney `AUROC` (chance `0.5000`).
- **Output Artifacts:**
  - `runs/so15_sealed/wave2b_patchscopes_qwen3_4b_x299.json`
  - `runs/so15_sealed/wave2b_patchscopes_smollm2_1p7b_x299.json`

## 1. Scientific Questions & Prospective Hypotheses
1. **`H-W2B.1` (Causal Necessity of Intact Upper-Layer Transformer Computation):**
   - `PATCHSCOPES_LIVE_LMID` exceeds `GENUINE_SCRAMBLED_UPPER` (every upper layer `L_mid+1..L_last` output permuted) and `UNPATCHED_CARRIER_CTRL` (`0.5000`) by `>= +0.10` `AUROC` on `Qwen3-4B`.
2. **`H-W2B.2` (Honest Cross-Modal Bridge vs Matched Vision-Only Adapter on Unseen Classes):**
   - Test whether `PATCHSCOPES_LIVE_LMID` beats `ADAPTER_ONLY_MATCHED` (linear ridge directly from `DINOv2 -> 4` properties trained on the same 6 calibration classes, zero LLM) on `AUROC` and `BalAcc` across `Qwen3-4B` and `SmolLM2-1.7B`. **Report honestly if `ADAPTER_ONLY_MATCHED` matches or beats linear Patchscopes `L_mid` patching on 6-class calibration** (quantitatively mapping the exact cross-modal generalization boundary!).
