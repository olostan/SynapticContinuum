# I35 — Multi-Slot & Trajectory-Preserving Latent Organ Interfaces

- **Date:** 2026-12-13
- **Provenance:** Derived during EXP-0012 SO-14 (Track B Waves 1–2 falsification of 1-slot `L0` and factorized `L_mid`/`RoPE-KV` ingress + PI intermediate feedback on information compression vs alignment).
- **Status / Scope:** Active diagnostic hypothesis for SO-14 Track B Wave 3 (fast oracle information-loss decomposition on x299) and SO-15.
- **Related Seeds:** [I18](learner-initiated-latent-dialogue.md), [I19](model-independent-nonlinguistic-relational-interface.md), [I26](substrate-independent-organ-interface.md).

---

## 1. Scientific Diagnosis from SO-14 Track B Waves 1–2

Across `Qwen/Qwen3-4B` and `HuggingFaceTB/SmolLM2-1.7B-Instruct`, SO-14 Track B established:
1. **Wave 1 (`L0` `inputs_embeds`):** Failed to beat `ADAPTER_ONLY` and `STATIC_RETRIEVAL` (`0.396/0.313` vs `0.406/0.375` & `0.521/0.396`) due to razor-sharp, non-isometric `L0` token manifolds (`cos_U = 0.355–0.442` even with 8,000 disjoint shared words).
2. **Wave 2 (`L_mid` residual & Prefix-Preserved RoPE-Matched KV):** Cross-family centered semantic alignment improved monotonically with depth (`L4 0.284 -> L24 0.527`), and `MID_LAYER_RESIDUAL_INJECT` jumped `+15..+23 pp` over `L0` with strong `SCRAMBLED_UPPER` causal reliance — **yet even same-family oracle 1-slot RoPE-KV injection capped out at `0.500 / 0.417` vs `0.667` for full text prompts**.

## 2. Core Hypothesis: Information Compression & Missing Cross-Entity Interaction

Before investing in expensive adapter training, isolate **where information is lost** using fast forward-only (`no_grad`) oracle + adapter-only diagnostics:
1. **Multi-Slot Entity Compression (`M = 1` vs `M = 2, 4, 8` continuous slots):** Collapsing a multi-subword entity or native temporal trajectory into a single vector destroys compositional structure. Does preserving `M` continuous slots recover the `0.500 -> 0.667` gap?
2. **Pre-Suffix Cross-Entity Contextual Interaction:** Encoding `entity_a` and `entity_b` independently (factorized KV/residual slots) prevents `entity_b` from attending to `entity_a` in lower layers before the relational suffix arrives. Does **jointly contextualized multi-slot injection** recover `TEXT_PROMPT_REFERENCE (0.667)`?
3. **Multi-Layer Residual Trajectory Injection (`L_start..L_end`):** Injecting across a band of intermediate layers (rather than overwriting a single layer after suffix placeholder contamination) avoids early-layer placeholder bleed.

## 3. Falsifier
If **neither** multi-slot preservation (`M > 1`) nor pre-suffix joint cross-entity KV contextualization recovers `TEXT_PROMPT_REFERENCE (0.667)` under same-family oracle conditions, then the bottleneck lies in discrete lexical/positional tokenization circuitry rather than 1-slot compression; conversely, whichever rung recovers `>= 0.667` defines the exact minimal interface geometry worth training in SO-15.


## Native path-history extension (2026-12-13)
See [activation-carried predictive history and temporal attention organs](activation-carried-predictive-history.md): slots can represent selected native activation trajectories with relative timing and provenance, mapped by replaceable adapters into compatible transformer attention memory during decode. Native history is not a model-specific KV cache. Compare equal-capacity snapshot and shuffled history; preserve independent grounding and causal attribution.
