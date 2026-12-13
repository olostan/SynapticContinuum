# SO-15 Prospective Specification — Wave 2A: Non-Co-Trained Lifelong Organ Replacement (`DINOv2-ViT-S/14` SSL → `ResNet18` CNN), Degrading-Anchor Handoff & Cross-Organ Synergy vs Moschella Relative Representations

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave2a_noncotrained_organ_swap.py`
- **Target Host & Seed Band:** Apple M5 Pro (`MPS` extraction + NumPy online continuum), `n = 16` independent roots (`122601..122616`, disjoint from discovery `222601..222608`).
- **Output Artifact:** `runs/so15_sealed/wave2a_noncotrained_organ_swap_m5pro.json`

## 1. Scientific Questions & Prospective Hypotheses
1. **`H-W2A.1` (Strictly Single-Pass Online Non-Co-Trained Swap Without Stored Anchors):**
   - Across genuinely non-co-trained organs (`DINOv2-ViT-S/14` 384D self-supervised LVD-142M → `ResNet18` 512D supervised CNN) in strictly 1 online pass (zero stored anchors, zero coexistence labels), `I43` achieves `>= 0.85` zero-shot held-out accuracy (`>= 0.55` under 25% asynchronous frame jitter), crushing `COLD_SWAP` and `SHUFFLED_COEXIST` (`< 0.15`). Report honestly against charitable mean-centered Moschella et al. (ICLR 2023) Relative Representations (`K = 256`).
2. **`H-W2A.2` (Degrading-Anchor Handoff — `I43 + I42` vs Naive `I43` & Centered Moschella RelReps):**
   - When Organ A progressively degrades during coexistence, `CONSISTENCY_GATED I43 + I42` achieves `>= 0.70`, beating `NAIVE_I43` (`< 0.30`) by `>= +0.40` and beating centered Moschella Relative Representations under matched anchor degradation.
3. **`H-W2A.3` (Emergent Context-Dependent Cross-Organ Synergy):**
   - Under complementary domain corruption (`DINOv2` corrupted on Domain 0, `ResNet18` on Domain 1), `I42_COEXIST_SYNERGY` achieves `>= 0.90`, beating BOTH `DINO_ONLY` and `RES_ONLY` (`< 0.60`) by `>= +0.30`.
