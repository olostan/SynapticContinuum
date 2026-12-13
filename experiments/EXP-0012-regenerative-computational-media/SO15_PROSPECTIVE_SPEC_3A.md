# SO-15 Prospective Specification — Track 3A: `S^3 × K=2` & `T^2 × K=2` Hybrid Phase Manifolds, Cooperative Binding & Equal-Byte Bilinear Comparator (Metal GPU Microscopic Check)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION (Capped microscopic check `<= 10%` campaign compute budget)
- **Implementation:** `src/so15_track3a_hybrid_s3_k2_metal.mm`
- **Target Host & Seed Band:** Apple M5 Pro Metal GPU (`N = 512, M = 4`), `n = 16` independent roots (`122401..122416`, disjoint from discovery `222401..222408`).
- **Output Artifact:** `runs/so15_sealed/track3a_hybrid_s3_k2_metal_m5pro.json`

## 1. Prospective Hypotheses
1. **`H-3A.1` (`d` vs `K` Hybrid Non-Crowding + Hub Recall):** Under simultaneous `M = 4` co-activation from random phase initialization, `S1_K2_BASELINE` suffers crowding collapse (`MaxBleed > 0.35`), whereas `S3_K2_HYBRID` and `T2_K2_HYBRID` hold `MaxBleed < 0.10` (`>= 5×` reduction vs `S1_K2`) while improving `HubRec` over single-compartment `S3_K1_BASELINE` (`HubRec(S3_K2) > HubRec(S3_K1)`).
2. **`H-3A.2` (Learned Cooperative Phase Binding & Asynchronous Arrival):** `S3_K2_HYBRID` and `T2_K2_HYBRID` achieve selective cooperative binding (`CoopBind >= 0.50`) and survive asynchronous overlapping arrival (`AsyncBnd >= 0.60`), beating equal-byte `REAL_BILINEAR_EQUAL_BYTE` (`CoopBind = 0.00`). Report honestly if `REAL_BILINEAR_EQUAL_BYTE` leads on raw `HubRec`.
