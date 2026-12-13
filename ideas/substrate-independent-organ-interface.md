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
