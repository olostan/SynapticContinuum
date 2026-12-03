# EXP-0007 — Semantic Inheritance and Experience-Corrected Latent Dynamics

**Status:** PREREGISTERED DESIGN — NOT EXECUTED. This document authorizes a bounded local research campaign only when the user explicitly delegates `PROMPT.md` to an execution agent. No result exists yet.

**Rationale:** [VISION](../../VISION.md) · [THEORY §5a](../../THEORY.md#5a-semantic-inheritance-knowing-is-not-feeling-new-candidate-hypothesis-2026-10-30) · [ATLAS Q17–22/E15/E17](../../ATLAS.md) · [EXPERIMENTATION](../../EXPERIMENTATION.md). Related earlier ideas: [pretrained retrofit](../../ideas/pretrained-retrofit.md), [E001](../E001-frozen-block-loops.md), [E003](../E003-feedback-adapters.md). Neither old proposal is implicitly approved or executed. PR #16 reserves EXP-0006; do not modify it.

## 0. What is and is not being investigated

**Central question:** Can structure in a frozen pretrained open-weight model seed useful, *fallible* internal associations in a tiny persistent learner, such that the learner independently revises those associations from environmental evidence, reuses them under partial cues, and causally changes later prediction or learning after the teacher is absent?

Do not conflate:
- knowledge encoded by pretrained model weights;
- language-generated claims from the model;
- embeddings/hidden states projected from pretrained weights;
- student learned experience;
- a causally influential persistent student state;
- language-interpretability of student state.

The investigation is **not** a test of general intelligence, consciousness, emotions, continuous neural firing, the intrinsic novelty of recurrence, or superiority to strong ordinary RNNs. All successes must be phrased in terms of the actual measured mechanisms.

**Two experimental arms, one prioritized campaign:**
1. **Main / confirmatory-capable:** frozen pretrained representational inheritance + a small independently trainable recurrent/associative student, with a controlled reversible-world task. This is the main experiment; run it first.
2. **Optional feasibility screen (exploratory only):** direct recurrent reuse of one or several blocks of the *same* pretrained causal language model under zero/limited adaptation. Measure stability, information retention and numerical/semantic drift; do **not** claim cognition or label this an E001 replication unless reproducing E001's full controls. Skip if budget or support would compromise arm 1.

## 1. Primary hypotheses and disconfirmations

H1 **transfer**: Under the same training data and small-student capacity, intact pretrained feature structure yields faster or better held-out relational *generalization* than randomly initialized, shuffled-alignment and lexical controls when the environment initially resembles the semantic priors. Failure: no advantage once conventional feature-retrieval baselines and information access are matched.

H2 **correction**: When the environment causally contradicts inherited associations, the student updates its predictions in the correct direction from real observations and retains the correction without consulting the pretrained model again. Failure: anchoring persists, changes reflect only last-event shortcuts, or a plain learner matches/exceeds it using fewer resources.

H3 **persistent reciprocal influence**: On matched subsequent observations, an earlier recovered association influences later prediction/retrieval or learning **through persistent student state**. Intervene by replacing/zeroing relevant state before a second ambiguous cue; downstream differences must exceed sham/random-control effects. Failure: difference vanishes under matched explicit event history or is completely reproduced by a basic memory-plus-feedback or GRU control. Causal state dependence does **not** establish cognitive meaning.

H4 **representation versus machinery (exploratory only)**: Frozen pretrained Transformer components may preserve task-relevant structure under limited feedback iteration. Failure: collapse, drift, reduced transfer, numerical instability or greater compute without held-out value. Negative evidence is as valuable as positive.

## 2. Experimental world: tiny, partial, changing, independently scored

A procedural laboratory world of entities, surfaces, attributes, interactions and delayed consequences. It must generate evidence without querying the LLM for labels. The learner is not given privileged world state, outcome equations, object names, teacher answers or correct conclusions.

**Core event vocabulary (sensor codes deliberately arbitrary):**
- `see(actor_code, location_code, cue_bits, t)`
- `observe_transition(actor_code, surface_code, outcome_code, t)`
- `probe_partial(actor_code, cue_bits_subset, context_code, t)`
- Optional `inspect` action obtains additional observable evidence at a declared cost; no invented evidence.
Codes must be randomized per world/seed, not stable English identifiers. World generator maintains a separate hidden causal rule oracle. Student is exposed to *learned* continuous features or coded observations, and teacher feature extraction receives only safe, explicitly allowed descriptions. No oracle target or held-out answers inside prompts.

**Two task families (keep separate to prevent confounding):**
- **T1 semantic transfer / compositional generalization:** Familiar roles and relations (support, slipping, jumping, holding, falling) described to a pretrained frozen encoder, with held-out combinations of *entities × contexts × relation templates*. Students observe events and predict a delayed categorical outcome. Evaluate unfamiliar combinations not memorized text templates. Include *lexical distractors* and symmetric/reversed relations ("A supports B" ≠ "B supports A") and analogous non-English or nonce-alias tokens where viable.
- **T2 counter-prior correction / reactivation:** Some worlds deliberately invert or modify a familiar rule (for example, a specified abstract material floats or falls contrary to ordinary expectations). Collect partial observations, allow a bounded number of interventions or world transitions, then provide an ambiguous cue after a silence/distractor period. Evaluate whether belief adapts to local evidence and the revised relation is retrieved later. To distinguish memory from clock shortcuts, match elapsed time and observation schedule across baselines, with `no extra silent steps` control.

**Critical separation:** If descriptions handed to the pretrained encoder directly state a test consequence or rule inversion, the experiment is invalid: that gives away the answer. Model may know ordinary-world priors but not the *world-specific* flipped causal assignment or held-out target. Where word semantics make outcomes trivial ("glass shatters"), avoid claiming discovery; compare whether prior features improve sample efficiency and whether local counterevidence reverses them.

**Stimulus construction protocol:**
1. Create a small publicly inspectable library of semantic *relation templates* and entity descriptions with deterministic paraphrase families. Use human-authored canonical source templates; optional LLM-authored alternatives are an **exploratory source condition**, not test labels.
2. Generate world rules using a distinct seeded process; record ground-truth rules in oracle-only files *outside student-accessible data*. Map observable entity codes to descriptions using a train-time lookup with explicit data-access policy.
3. Define splits by entity/relation composition, world rule family, paraphrase family and alternate-world flip assignments—**not random row split alone**. Hash split metadata and verify no exact world/episode or paraphrase-family leakage. Hardest held-out set must never be used for adaptive tuning.
4. At least one negative-control world should map concepts to arbitrary rules independent of natural-world semantics, so pretrained priors cannot systematically help.

## 3. Pretrained source and extraction contract

**Proposed primary source**: `Qwen/Qwen3-0.6B` (causal LM, open weights). Exact revision, license, tokenizer, backend, dtype and architecture must be discovered/pinned before extraction; a model is not valid merely because it is in cache. Verify model card and current license before downloads or public dissemination. A smaller already-cached model is an allowed **documented exploratory fallback**, not silent replacement of the primary predeclared model.

**Optional representational control:** `Qwen/Qwen3-Embedding-0.6B` provides a specialized retrieval embedding baseline (not direct proof that causal-LM hidden states support relations). If used, pin separately and count its extra data/inference cost.

For causal-LM features select **before looking at held-out results**:
- token embedding / pooled initial representation;
- pooled contextual residual states at early, middle and final layer indices chosen by fractions of depth (e.g. 25%, 50%, 90%; exact integer indices and pooling documented);
- two pooling policies max: last nonpadding token; mean of valid tokens (where causal masking and padding semantics allow it). Choose primary by validation only and report all probes, not "winner" on held-out.
- retain representation dimensionality and exact prompt formatting, tensor shape, attention masks, BOS/EOS effects, RoPE/position setting, normalization and pre/post-final-norm status; detect NaN, infinities, zero vectors, repetitive representation collapse.

**Feature extraction is frozen and offline** for the main study: model is never invoked inside the student learning loop or at evaluation. In this experiment "using weights" means **fixed features computed by an existing trained network**. Do not assert that the small student directly inherits the transformer's full weight-space dynamical competence. Candidate direction L4 is reserved for exploratory H4.

Use one carefully audited implementation path: validated `mlx-lm` on Apple Silicon if it supports exact intermediate extraction, otherwise `transformers` with MPS for an appropriately small model; do not use private APIs without documenting version and a reference to their definitions. Before measurements compare at least one hidden-state layer against an independent standard-forward result or shape/norm invariant. Never silently return logits, language generations, or a model-provided explanatory answer as "latent semantics."

Avoid downloading larger checkpoints for alleged performance; use the smallest credible frozen model and a clear licensing check.

## 4. Main experimental comparison: full factorial where affordable

All arms share **identical student-visible episodes, sensor/event timestamps, training budget and held-out partitions**. The feature extractor's input policy is fixed by condition. The oracle's world-specific rules are never present in model features.

**Input/representation conditions (R):**
- R0: scratch learnable representation of observable codes only, no pretrained information.
- R1: frozen pretrained causal-LM features with intact code→description mapping.
- R2: same pretrained feature vectors, but **random permutation of code-to-feature assignments** across entities/relations within each split/world (matching distribution and dimensionality); keep a consistent permutation during each episode to avoid synthetic noise advantage.
- R3: random but dimension/scale/norm matched frozen vectors, optional random projection of R1.
- R4 (optional): specialized frozen embedding model, matched accounting.

**Learner/state conditions (S):**
- S0: nearest-neighbor/associative lookup over the same observations and features, **plus a fair context-conditioned retrieval baseline**.
- S1: small time-aware GRU or SSM, with capacity and update access comparable to proposed state; it is a credible main-line competitor.
- S2: small persistent associative/recurrent dynamics using sparse or dense learned couplings, multi-timescale traces only if motivated, and a trainable (not hardcoded semantic) modulator/retrieval gate. Specify exact mathematical update and ensure same observable training signals as S1.
- S3 (ablation): S2 without reciprocal update, with retrieval result only inserted at readout; optionally S2 with learned modulation disabled but matched parameter budget.

**Minimum tractable screening grid:** R0/R1/R2/R3 × S0/S1/S2 on screening seeds. The large full R×S grid is optional; expand only preregistered comparisons once feasibility is established. Do not introduce dozens of architectural changes after inspecting test performance. Report non-paired dimension and runtime costs openly.

S2's representation is not required to maintain an explicit CAT or FALL neuron. Do not hand-program world concepts or cross-links using oracle labels. If using `learned priority` or `modulator`, it must learn through provided training experience, not a hardwired hazard keyword.

## 5. Training and evaluation

**Predeclared primary outcomes:**
- T1 held-out relational generalization: balanced categorical accuracy + cross-entropy, across held-out compositions and paraphrases.
- T2 counter-prior adaptation: per-episode predictive NLL / Brier score and number of post-contradiction observations needed to cross a fixed belief-confidence threshold (0.6; report unreachable). Include prior-biased first prediction and independent held-out later prediction, not just final score.
- T2 delayed retrieval: accuracy and calibration on a partial-cue probe after distractors, plus false-retrieval rate on ambiguous/nonmatching cues.
- H3 intervention: paired change in **later** predictions, retrieval decisions, or incremental learning after ablation/transplant of earlier retrieved-state or modulatory variables, controlling for event log and observation schedule. Measure both beneficial and harmful changes.

**Secondary:** sample efficiency curves, teacher-disconnection equivalence, resource use, cache/extraction time, training memory, inference wall time, total active updates, latent rank/norm variance, changes in retrieval distribution, semantically decoded probes (explicitly *diagnostic only*). No unsupported claims about subjective "feeling."

**Seeds:** screening [11,23,37]; confirmatory [11,23,37,41,53]. Training/validation/test seeds are independent RNG streams. Report paired per-seed differences, central tendency and dispersion, plus uncertainty intervals when sample count permits; small n is exploratory and should not yield exaggerated statistical confidence.

**Budget/feasibility default (adjust only pre-run or log amendment):**
- At most 1 model-extraction process or 1 training process at a time on this Mac; no overlapping heavy runs.
- Target process peak resident/unified-memory pressure below **24 GiB**, with a hard abort on swap escalation or observed pressure that threatens system responsiveness. Memory budget is a *process goal*, not a guarantee of OS unified-memory allocation semantics.
- Screening time <= 120 minutes overall, individual cell <= 15 minutes; confirmatory budget <= 240 additional minutes only after screening gates. One optional H4 feasibility probe <= 45 minutes, no training.
- Predeclare max episodes/steps after tiny smoke measurements within the listed time/memory limits, in `configs/locked_plan.yaml`. Do not change after seeing held-out scores.
- Local checkpoints, weights, raw datasets and tensor dumps outside Git following root policy.

**Leakage safeguards:** no using held-out labels or world-rule generator state as features, no encoding exact outcome through metadata, no teacher read of answer labels, no concept synonym leakage across train/test when claiming extrapolation, no changing test splits as "fixes". Code tests must intentionally detect broken masking and split collisions.

**Teacher disconnection:** freeze extracted features before training; at evaluation there should be zero pretrained model calls by construction. Record model invocation audit. If a permanently connected hybrid is studied, it is a *separate* exploratory condition and must be reported as such.

## 6. Causal interventions to preregister

- I0 sham: copy/restore hidden state or retrieval queue identically.
- I1 retrieval replacement: after first cue, replace retrieved content with a matched-norm unrelated retrieved episode; leave subsequent observations fixed.
- I2 modulator ablation: zero/freeze m while preserving other state where mathematically possible; compare parameter-/compute-matched S3.
- I3 history transplant: swap delayed residual state between paired episodes that have the same final sensor observation and timestamp schedule but different prior experiences.
- I4 teacher prior inversion: flip code→feature mapping or use misleading compatible semantic descriptions *before* experience; after contrary observations ask whether the student updates and learns without external teacher consultation.
- I5 feedback off: disable update from retrieved content into m/next retrieval but still allow a one-time passive readout.

Each intervention needs a semantic definition that leaves evaluation valid, a matched sham, repeated seed pairs, and a **predicted direction of effect** before execution. State perturbation alone isn't enough; require downstream outcome measurement. An unsuccessful intervention is reported, not hidden or redefined.

## 7. Decision matrix and next questions

| Finding | Legitimate interpretation | Next action |
| --- | --- | --- |
| Frozen features outperform scratch and shuffled on held-out transfer | Pretrained semantic features contain useful inductive bias for this benchmark | Test transfer under swapped/different worlds and stronger retrieval controls |
| Benefit disappears under shuffled code assignments | Evidence that consistent semantic alignment matters | Verify no lexical label shortcut / teacher world-truth leakage |
| Student corrects inherited false beliefs | Experience can revise these particular priors | Test whether revision is retained after delays and on novel compositions |
| GRU or contextual retrieval matches S2 | Complex dynamics not necessary here | Prefer simpler mechanism; don't invent a "cognition" interpretation |
| S2's retrieval-state ablation changes later prediction | Specific causal influence on subsequent computation | Separate genuine memory utility from trivial perturbation and fixed feedback |
| Frozen transformer recurrence collapses (H4) | These blocks don't support this reuse configuration | Prioritize representation bridge instead of naive block looping |
| All arms perform similarly or at chance | Task or embeddings may not expose a signal; no inheritance effect demonstrated | Audit input informativeness, oracle and representation geometry; report null |

No single result warrants scaling to a large "mind"; a strong negative result can eliminate unpromising integration routes. Even clear transfer to a small GRU is worthwhile: it shows borrowed representation structure can support experience-dependent student learning without continually invoking the foundation model.

## 8. Optional exploratory H4 — pretrained block recurrence (separate outputs)

If main results and resource budget permit, conduct an **inference-only** feasibility check with the *same* causal model and a tiny number of preselected held-out-safe text probes. Start with original forward hidden states, then reapply a compatible block/substack with fixed damping under controlled RoPE/mask/cache conditions. Compare [E001](../E001-frozen-block-loops.md) and do not overwrite it. Iterations [0,1,2,4,8,16,32] (64 only if stable and cheap); all layers frozen; no intermediate vocabulary tokens appended. Controls include identity/no-op iteration and random comparable transform, not just "more steps".

Record norm drift, cosine similarity, singular/rank diagnostics, NaN/collapse, probe/readout changes, compute cost and any incompatibility. **Never call this validated reasoning** without a separate preregistered task and matched compute. If architecture doesn't permit isolated block reuse without breaking masks/positions, state NOT RUN with reason.

## 9. Deliverables, review and governance

Required in `experiments/EXP-0007-semantic-inheritance/`:
- `src/`, `tests/`, `configs/locked_plan.yaml` plus pinned dependency versions/commands.
- `REPORT.md` with executive verdict separated into H1–H4, each PASS/NOT SUPPORTED/INCONCLUSIVE/NOT RUN with actual evidence; no subjective cognition language.
- `runs/<run-id>/metrics.json` compact per-seed/split/method measures, statistical method and machine metadata.
- `AMENDMENTS.md` for design deviation, never overwrite this SPEC after measurements.
- Independent audit instructions and reproducer command(s); an unmerged PR with code, controls and findings.
- No model weights, large tensors/data, private information, dataset artifacts, credentials or huge logs in Git.

The execution agent may autonomously implement and run within the declared limits, design tests and select architecture details without owner involvement **as long as** no measurement-defining assumption changes. It may record exploratory variants, but *confirmatory* comparisons must follow the locked pre-result plan. A principal reviewer must inspect the PR before any merge or broad claims.

**Status:** DESIGN ONLY; all hypotheses untested here.
