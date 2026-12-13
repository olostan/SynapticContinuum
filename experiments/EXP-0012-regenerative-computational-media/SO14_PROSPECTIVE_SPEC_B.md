# EXP-0012 SO-14 — Prospective Specification: Track B (Live Frozen-Model Continuous-Ingress / Hidden-State-Egress Pilot & Causal Degradation Ladder, I26/I18/I19/I24)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120301..120308` (`n = 8` independent roots per model family across x299 dual GPUs in parallel).
- **Discovery Seeds Used:** `220301..220304` (`n = 4`, x299 dual GPUs). Zero sealed roots evaluated before freeze.
- **Frozen Implementation & Dataset Files:**
  - `configs/datasets/so14_track_b_relations_v1.json` (40 pairwise causal-interaction scenarios: `C = 28` calibration vs `U = 12` strictly entity-disjoint unseen families, 4 balanced XOR functional outcome classes, 360 disjoint background concepts)
  - `src/so14_track_b_live_organ.py`
- **Dual-GPU Cross-Family Replication (x299, `local_files_only=True`, `bf16`):**
  - `cuda:0` (RTX 3080 Ti 12 GiB): `Qwen/Qwen3-4B` (`L83% = L30/36`, `d=2560`, sensory encoder = cross-family `SmolLM2-1.7B` L0)
  - `cuda:1` (RTX 3060 12 GiB): `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`L83% = L20/24`, `d=2048`, sensory encoder = cross-family `Qwen3-4B` L0)
- **Target Roadmap Gate:** `G4` standalone seam feasibility (I26). Not integrated into SC14 unless live continuous-ingress feasibility is established.

## 1. Attribution Arms & Causal Degradation Ladder
1. **Causal Degradation Ladder (Deterministic Model-Level Diagnostic):**
   - `TEXT_PROMPT_REFERENCE` (`L83%` ridge probe `C->U` + zero-shot logits)
   - `TRUE_L0_CARRIER` (`input_ids=None`, oracle mean-pooled L0 + continuous task carrier)
   - `TRUE_L0_BARE` (`input_ids=None`, no carrier)
   - `BRIDGE_8K_CARRIER` (`8,000` shared disjoint background vocabulary L0→L0 ridge bridge + continuous carrier)
2. **Per-Root Live Attribution Matrix (`n = 8`, seeds `120301..120308`):**
   - `LIVE_FROZEN_ADAPTER_BRIDGE` & `LIVE_FROZEN_ADAPTER_C_ONLY` (`input_ids=None`, frozen LLM, intermediate `L83%` readout, zero `lm_head`)
   - `SCRAMBLED_LLM_BRIDGE` & `SCRAMBLED_LLM_C_ONLY` (layer-wise permuted LLM weights, exact norms & adapter capacity)
   - `ADAPTER_ONLY_NO_LLM` & `ADAPTER_ONLY_BRIDGED` (parameter-matched MLP bypassing the transformer)
   - `SHUFFLED_QUERY_BRIDGE` & `CONSTANT_QUERY_BRIDGE` (causal sensitivity to native query content)
   - `STATIC_RETRIEVAL` (`k=1, k=3` cosine retrieval in `q_nat` / bridged space)
3. **Single-Exposure Post-Withdrawal & Misleading-Organ Verification:**
   - `POST_WITHDRAWAL_NO_ORGAN` (chance baseline)
   - `POST_WITHDRAWAL_TEXT_REF_ORGAN` (accurate organ reference)
   - `POST_WITHDRAWAL_LIVE_BRIDGE_ORGAN` (live continuous-ingress organ)
   - `MISLEADING_PROVISIONAL_VERIFY` vs `MISLEADING_UNVERIFIED_COMMIT`

## 2. Preregistered Hypotheses & Falsifiers (`n = 8` per Model Family)
- **`H-B1` (Strict Live Continuous-Ingress Feasibility — Primary Falsifier):** `LIVE_FROZEN_ADAPTER_BRIDGE` (or `C_ONLY`) exceeds **both** `ADAPTER_ONLY_NO_LLM` and `SCRAMBLED_LLM_BRIDGE` by `>= +0.10` accuracy on unseen `U` in at least one model family. **If not met, declare a clean prospective falsification** of few-shot cross-family L0 `inputs_embeds` continuous ingress.
- **`H-B2` (Causal Degradation Ladder Replication):** Across both `Qwen3-4B` and `SmolLM2-1.7B`, `TEXT_PROMPT_REFERENCE (L83% probe) >= 0.58` while collapsing multi-subword tokens (`TRUE_L0_CARRIER`), removing framing (`TRUE_L0_BARE`), and crossing model families (`BRIDGE_8K_CARRIER`, unseen cosine `< 0.50`) monotonically degrade unseen `U` accuracy.
- **`H-B3` (Post-Withdrawal Retention & Defeasibility):** `POST_WITHDRAWAL_TEXT_REF_ORGAN` beats `POST_WITHDRAWAL_NO_ORGAN` by `>= +0.25` after organ withdrawal (`organ = None`), and `MISLEADING_PROVISIONAL_VERIFY` prevents poisoning (`>= +0.15` above `MISLEADING_UNVERIFIED_COMMIT` with `final_trust <= 0.10`).
