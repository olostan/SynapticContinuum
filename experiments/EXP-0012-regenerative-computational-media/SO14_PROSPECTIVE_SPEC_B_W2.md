# EXP-0012 SO-14 — Wave 2 Prospective Specification: Track B (Mid-Layer Semantic Residual Injection, Depth-Alignment Sweep & Prefix-Preserved RoPE-Matched KV Injection, I26)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120701..120708` (`n = 8` independent roots per model family, `--sensory-mode lmid`, executed **sequentially** on x299: `Qwen/Qwen3-4B` on `cuda:0` then `HuggingFaceTB/SmolLM2-1.7B-Instruct` on `cuda:1` to respect x299's dual-GPU backward-pass power envelope).
- **Discovery Seeds Used:** `220701..220704` (`n = 4`, x299). Frozen Wave 1 files (`880236e`) remain 100% untouched.
- **Frozen Implementation File:** `src/so14_track_b_w2_midlayer_organ.py` (uses frozen `configs/datasets/so14_track_b_relations_v1.json`, `C=28` vs strictly entity-disjoint `U=12`, 360 disjoint background concepts).

## 1. Scientific Questions
1. **Does moving from `L0` to intermediate semantic layer `L45%` (`L16/36` Qwen3-4B, `L11/24` SmolLM2-1.7B) escape Wave 1's cross-family `L0` alignment wall (`cos_U = 0.355–0.442`) and improve live continuous ingress?**
2. **Does `MID_LAYER_RESIDUAL_INJECT` causally rely on pretrained upper-half transformer computation (`SCRAMBLED_UPPER` & `SHUFFLED_QUERY` controls)?**
3. **Does mid-layer residual injection or prefix-preserved RoPE-matched all-layer KV injection beat non-LLM attribution controls (`ADAPTER_ONLY_NO_LLM`, `STATIC_RETRIEVAL_k1/k3`) on strictly entity-disjoint `U=12`, OR does the factorized 1-slot ceiling (`SAME_FAMILY_LMID_ORACLE`, `SAME_FAMILY_ROPE_KV_ORACLE`) cap continuous ingress below `TEXT_PROMPT_REFERENCE (0.6667)`?**

## 2. Preregistered Hypotheses & Falsifiers (`n = 8` per Model Family)
- **`H-B2.1` (Escaping the `L0` Wall & Causal Upper-Half Reliance):** Across both families, centered cross-family alignment `cos_cen_U` increases with depth (`L_mid > L4`), `MID_LAYER_RESIDUAL_INJECT` beats Wave 1 `L0` `LIVE_FROZEN_ADAPTER_BRIDGE` (`>= +0.10` in both families), and beats both `SCRAMBLED_UPPER_RESIDUAL_INJECT` and `SHUFFLED_QUERY_RESIDUAL_INJECT` by `>= +0.15`.
- **`H-B2.2` (Strict Non-LLM Superiority — Primary Falsifier):** At least one continuous-ingress arm (`MID_LAYER_RESIDUAL_INJECT`, `MID_LAYER_SOFT_ANCHOR_QFORMER`, `ROPE_KV_BRIDGE`, or `ROPE_KV_SOFT_ANCHOR`) exceeds **both** `ADAPTER_ONLY_NO_LLM` and `STATIC_RETRIEVAL_k1/k3` by `>= +0.08` on `U=12` in at least one model family. **If not met, declare a clean prospective falsification** of factorized 1-slot mid-layer/RoPE-KV continuous ingress exceeding matched non-LLM baselines on this seam.
- **`H-B2.3` (Factorized 1-Slot Ceiling Diagnosis):** Record exact `depth_sweep`, `SAME_FAMILY_LMID_ORACLE`, and `SAME_FAMILY_ROPE_KV_ORACLE` vs `TEXT_PROMPT_REFERENCE (0.6667)` to quantify the exact ceiling imposed by single-slot entity compression and missing cross-entity attention.
