# SO-15 Prospective Specification — Track 2: Live Frozen-LLM Organ Predictive Dialogue with Latent Information Asymmetry & Domain-Shifted Epistemic Conflict

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_track2_live_llm_dialogue.py`
- **Target Host & Dual-GPU Concurrent Allocation (x299):**
  - `cuda:0` (RTX 3080 Ti 12 GiB): `Qwen/Qwen3-4B` (`bf16`, `local_files_only=True`)
  - `cuda:1` (RTX 3060 12 GiB): `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`bf16`, `local_files_only=True`)
- **Seed Band:** `n = 16` independent roots (`122301..122316`, disjoint from discovery `222301..222308`).
- **Output Artifacts:**
  - `runs/so15_sealed/track2_live_llm_qwen3_4b_x299.json`
  - `runs/so15_sealed/track2_live_llm_smollm2_1p7b_x299.json`

## 1. Scientific Questions & Prospective Hypotheses

1. **`H-2.1` (Genuine Latent Information Asymmetry & Post-Withdrawal Live-LLM Transfer):**
   - On 6 strictly zero-feedback held-out entities in the Truthful domain (`U_T_unseen`), `NO_ORGAN_WORLD_ONLY` remains near chance (`<= 0.55`), whereas `LIVE_LLM_EPISTEMIC_I42` (evaluated strictly **post-withdrawal**, zero LLM calls at test) achieves `PW_U_T >= 0.70` on `Qwen3-4B` and `>= 0.60` on `SmolLM2-1.7B`, exceeding `NO_ORGAN_WORLD_ONLY`, `ADAPTER_ONLY_MATCHED`, and `SCRAMBLED_LLM_UPPER` (entity-shuffled organ control) across both model families.
2. **`H-2.2` (Domain-Specific Epistemic Skepticism Without Generic Distrust):**
   - On 6 strictly zero-feedback held-out entities in the Conflict domain (`U_C_unseen`, anomalous physical regime contradicting LLM priors), `LIVE_LLM_UNIFORM_TRUST` gets poisoned below chance (`PW_U_C < 0.40`), whereas `LIVE_LLM_EPISTEMIC_I42` learns domain-specific trust (`TrustT >= 0.90`, `TrustC <= 0.10`), preserves `PW_U_C >= 0.45` (`>= +0.12` over `UNIFORM_TRUST` on both families), and beats `NO_ORGAN_WORLD_ONLY`, `ADAPTER_ONLY_MATCHED`, and `LIVE_LLM_UNIFORM_TRUST` on combined `PW_ALL` while matching `ONLINE_BAYESIAN_TRUST_ARBITER` within `0.02`.

## 2. Falsifiers
- Falsified if `NO_ORGAN_WORLD_ONLY` exceeds `0.60` on `PW_U_T` (no genuine latent information asymmetry).
- Falsified if `LIVE_LLM_EPISTEMIC_I42` fails to beat `LIVE_LLM_UNIFORM_TRUST` on `PW_ALL` by `>= +0.08` across both open-weight LLM families, or collapses into generic distrust (`TrustT < 0.80`).
