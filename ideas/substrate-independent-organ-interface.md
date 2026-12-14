# Substrate-Independent Organ Interfaces & Architecture-Aware Drivers (I26)

- **Provenance:** Owner architectural clarification & research seed (2026-12-08, [Issue #70](https://github.com/olostan/SynapticContinuum/issues/70), including the 2026-12-08 pragmatic first-iterations refinement).
- **Status:** **Binding architectural invariant** (substrate independence) + **deferred research seed** (automatic active calibration & heterogeneous model swap). **Not** experimental evidence and **not** a new roadmap gate.
- **Related seeds:** [I18](learner-initiated-latent-dialogue.md), [I19](model-independent-nonlinguistic-relational-interface.md), [I24](endogenous-epistemic-organ-consultation.md), [I25](adaptive-communicative-region-and-babbling.md).

---

## 1. Binding Architectural Invariant: Substrate Independence

SynapticContinuum is **not** an extension of an LLM, Transformer, attention mechanism, or any other pretrained model architecture. Merging SO-11 research evidence (`E7`) does not adopt the architecture of its external models.

1. **Independent native substrate:** Native representations, activity, temporal evolution, modulation, memory, and initiative must remain independently defined and functional with **zero external organs attached**.
2. **Replaceable external organs:** External models (LLMs, vision encoders, audio models, tools) are replaceable organs, never substrates or teachers of the native update law. No permanent native representation may be tied to a particular model's coordinates, tokenizer, hidden dimension, layer index, attention pattern, KV cache, logits, embeddings, or copied weights.
3. **Isolated adapter boundary:** Temporary model-specific tensors, taps, anchors, and learned calibration parameters live strictly inside an isolated external driver/adapter behind an abstract asynchronous `OrganInterface` seam. Native code sees only native-compatible regional/temporal/anchor-relative packets.
4. **No forced native remapping on organ removal/replacement:** Disconnecting or replacing an organ must not require rewriting native memory or changing the native dynamical law; loss of specialized external capability is expected and distinct from loss of autonomous life.

---

## 2. Pragmatic First-Iteration Rule (2026-12-08 Owner Refinement)

Automatic calibration, capability discovery, systematic layer search, general adapter infrastructure, and heterogeneous model swaps are **deferred research opportunities, not prerequisites for current organ experiments**:

- Initially use a known local frozen model and hand-selected layer/tap, pooling, fixed anchors, simple ingress/egress mapping, and a model-specific driver.
- Keep all model-specific assumptions strictly inside the adapter; version adapter/model hashes separately; preserve no-organ operation.
- Do not spend scarce research compute building general calibration infrastructure detached from native science.
- Disclose static/curated interfaces explicitly; do not claim automatic alignment or uncurated model discovery from a curated lookup table.

---

## 3. Deferred Research Seed & First Falsifiable Question (When Authorized)

- **Long-term inspiration:** Commission an unfamiliar frozen model through paired grounded experience (active calibration via ingress/egress maps, relative anchors, causal perturbation checks) so bidirectional native consultation elicits genuinely new model computation rather than curated lookup tables.
- **First falsifiable question:** Can a frozen local model behind a model-family driver respond to native-originated patterns with genuinely new useful evidence (not a supplied answer table), while independent native histories remain causally responsible for inquiry, learning, and expression—compared fairly against text prompts, simple retrieval, random/frozen adapters, shuffled/stale/misleading controls, and organ removal?
- **Primary references (from Issue #70):** BLIP-2 (Li et al. ICML 2023), Prefix-Tuning (Li & Liang ACL 2021), Relative Representations (Moschella et al. ICLR 2023), Latent Space Translation (NeurIPS 2023), CKA (Kornblith et al. ICML 2019), Interlat (ACL 2026), Architecture-Dependent Causal Transfer (arXiv:2608.16347, preliminary).


## SO12 evidence update (PI closeout)
W4B is supervised contextual hidden-state egress, W6 is a real but synchronous cached-feature IPC bridge indexed by host scenario ID; native packets do not drive a new model forward, and truth labels are supplied by the host. Native taught-cue retention without further calls is encouraging, not demonstrated native-conditioned semantic transfer. Full I26 interface independence and genuine native-originated inquiry remain research targets; automatic adaptation deferred. See SO12_REPORT.md final reconciliation.


## 2026-12-13 — Live organ feasibility as a parallel research track (SO14)
Owner requests broad exploration, not a campaign locked to temporal validity. Revisit the actual bidirectional adapter seam independently of the primary native organism. SO13 W3/W4 adds exploratory teacher-forced geometry and offline transductive initialization; neither is a live native-conditioned adapter. W3 scalar transfer failed; W4 useful scoped outcome-held-out prior is not unseen-query generalization. The next useful discriminator is whether native-originated continuous input really changes a fresh frozen-model forward pass in a grounded, useful way, and whether the returned relational packet supports native learning after withdrawal.

Candidate pilot: fixed family-specific driver, small learned linear/MLP map to input embeddings or soft prefix, selected hidden-state/relative-anchor readout; distinguish strict token-free runtime from disclosed text-mediated reference. Train adapter on disjoint calibration examples, freeze before unseen relational-family tests. Compare text reference, ordinary retrieval/graph, teacher-only, constant/shuffled/mismatched query, random/frozen adapter, response discard and native no-organ. Inspect causal sensitivity to native query content, held-out utility, leakage, latency/stale handling and retention after withdrawal. A driver that manufactures the question or answers via a learned lookup fails the attribution test. Do not require automatic calibration, model swapping or integration into SC13 before a useful seam is shown; cross-family replication on separate GPUs is welcome when feasible. No semantic truth claim for model geometry. Separate direct model forward effects, adapter capacity and durable native assimilation. Research alternatives and negative results remain valuable. See I18/I19/I24/I25 and SO13_REPORT. No additional budget beyond the authorized campaign.

## SO-14 Track B Sealed Evidence Update (2026-12-13, `880236e`, `n=8` x299 `Qwen3-4B` & `SmolLM2-1.7B-Instruct`)
- **Clean Cross-Family Falsification (`H-B1`):** Few-shot (`C=28`, strictly entity-disjoint `U=12`) cross-family `L0` `inputs_embeds` continuous ingress (`input_ids=None`, intermediate `L83%` readout) **failed to beat** `ADAPTER_ONLY_NO_LLM` (`0.4062` / `0.3750`) and `STATIC_RETRIEVAL_k1` (`0.5208` / `0.3958`) across both `Qwen/Qwen3-4B` (`LIVE_BRIDGE=0.3958`, `C_ONLY=0.2917`) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`LIVE_BRIDGE=0.3125`, `C_ONLY=0.3021`, trailed `SCRAMBLED_LLM=0.3438`).
- **4-Rung Causal Degradation Ladder (`H-B2` PASS):** `TEXT_PROMPT_REFERENCE (L83% ridge) = 0.6667` (both families) $\to$ `TRUE_L0_CARRIER = 0.5000 / 0.5833` (multi-subword collapse `-8.3..-16.7 pp`) $\to$ `TRUE_L0_BARE = 0.3333 / 0.3333` (loss of task-eliciting carrier framing `-16.7..-25.0 pp`) $\to$ `BRIDGE_8K_CARRIER = 0.4167 / 0.0833` (even 8,000 disjoint shared vocab words plateau at `cos_U = 0.442 / 0.355`). Frozen LLM `L0` token manifolds are too sharp and non-isometric across families for linear continuous ingress; future live-organ research should investigate mid-layer cross-attention / Q-Former or discrete-anchor routing rather than L0 `inputs_embeds`.
- **Post-Withdrawal & Defeasibility (`H-B3`):** Single-exposure post-withdrawal Hebbian retention reached `0.6667 / 0.6687` with accurate `TEXT_REF` vs `0.2500` `NO_ORGAN`, while provisional verification slashed trust to `0.050–0.095` on weak/misleading organs (preventing below-chance poisoning `0.2500 vs 0.0833` on `Qwen3-4B`). See `SO14_REPORT.md`.


## Owner clarification — lifelong sensory organ plurality and turnover (2026-12-13)
Normal perception is through activations, not raw images/video/waveforms/tokens or generated textual descriptions. A vision/VL organ (e.g. Qwen-VL or alternative) receives physical recordings and exposes selected intermediate activations, potentially patch/region grids, temporal sequences and multiple layers; avoid assuming one pooled embedding or neuron index is a stable semantic identifier. Models may coexist, appear, be removed, upgraded or replaced throughout a single lifetime. Drivers isolate modality, architecture, tensor dimensions, sampling cadence, model/layer versions and calibration; native substrate retains its own dynamics, histories and learned associations. Receptive adaptation and changed perceptual competence are expected; forced core rewrites, checkpoint resets and memory migration are not. Candidate mechanisms include overlapping grounded calibration observations, relative anchors, learned native receptive projections and cross-organ predictive discrepancies; no canonical coordinate space or automatic equivalence assumed. Missing organ != negative sensory evidence. Distinguish continuity during disconnection from transfer to novel organs; measure independent retained competence, cross-view/organ transfer, calibration cost, interference and misleading alignment. Use same-model sham replacement, random mappings, independent matched sensory evidence, no-organ and old/new overlap controls if appropriate. This is a vision constraint and research vector, not a mandate to implement hot swapping or automatic calibration in SO15. Existing fixed model-specific drivers remain acceptable scientific scaffolding. Raw media comparators may be useful externally; native ingestion of raw media is not the intended route.


## Experiential commissioning seed (owner, 2026-12-13)
See [experiential anchors and replaceable-organ commissioning](experiential-anchor-organ-commissioning.md) for reusable known multimodal stimuli, paired activation geometry, calibration adapters, held-out verification and preservation of genuinely new sensory capabilities. No automatic commissioning mandate.


## Developmental use after commissioning (2026-12-13)
[Developmental organ use and expressive self-supervision](developmental-organ-use-and-expressive-self-supervision.md) distinguishes initial coordinate calibration from lifelong learned use of an organ. Transformer-specific prefixes, residuals and compatible K/V interfaces belong in replaceable adapters; native histories and learned expressive capabilities persist. Explore predictive consequences and sensory return without treating self-generated language as external truth.
