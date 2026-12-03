# EXP-0006 — Research handoff after EXP-0007 (2026-12-03)

**Status: DESIGN REFINEMENT / NOT EXECUTED.** EXP-0007 was merged to `main` in `581d556065a005b46bb40bc6688bce92359f35b1`; its numerical results were not independently reproduced in this handoff. This document informs design and the next approval gate; it does not supersede EXP-0006's preregistration or authorize implementation.

## 1. What we learned, and what we did not

[EXP-0007 REPORT](../EXP-0007-semantic-inheritance/REPORT.md) and [SPEC](../EXP-0007-semantic-inheritance/SPEC.md) examined frozen MLX features from Qwen3 0.6B, exploratory 9B / 27B dense and 35B-A3B MoE representations, tiny short-episode learners, and controlled retrieval feedback.

**Supported/observed, within those exact tasks:**
- Raw frozen causal-LM residual features did **not** establish a generalization or sample-efficiency advantage over strong structured factors: on the H5 unseen-entity split, exact numerical world-oracle factors yielded ~0.911 balanced accuracy for the GRU, compared with ~0.401 using 0.6B Qwen features. This is not equal-information evidence: oracle numerical factors were privileged/exact, whereas Qwen input used qualitative text.
- Qwen 27B dense representations were a viable, memory-compatible exploratory MLX source (reported peak ~14.6 GiB); 35B-A3B MoE source also worked, but source/quantization/feature dimensionality and trainable parameter confounds prohibit model-family ranking.
- The proposed associative learner could update its within-trial output after observed contrary outcomes, and had some short-term interference resistance. All learners degraded badly at large distraction lengths; simple lookup on short trials remained a strong baseline.
- After a correctly aligned surgical intervention on retrieved content, a transient downstream effect remained at k=1–2, reducing to ~4% prediction flips at the final short probe. This demonstrates causal sensitivity of subsequent computations, not enduring memory.
- Repeated frozen middle-layer Transformer application without learned adaptation drifted/collapsed on a limited exploratory probe after the complete one-pass forward-reference was repaired.

**Not demonstrated / explicitly NOT RUN:**
- A *pre-existing* useful natural semantic prior that the student subsequently revises from experience. The Phase 2 student initial `p(natural_outcome)` was around 0.08 in that counterprior setup.
- A continuously operating learner whose **parameters and plastic state evolve chronologically** over 1k–10k+ observations, or whose knowledge is retained across multiple environmental episodes and world-rule changes.
- Stateful interruption/restoration with optimizer, plasticity and RNG; long-lived self-generated internal processing; transfer of semantic benefit across unequal information channels; enduring benefit of sophisticated recurrence over strong RNN/retrieval baselines.
- Any consciousness, subjective feeling, unique biological mechanism or general cognition claim.

## 2. One decisive EXP-0006 question

**Can a compact student undergoing a continuous, nonstationary sequence of partially observed events accumulate, revise and retain useful relational knowledge in its persistent adaptive state and/or parameters, without restarting or consulting an LLM, beyond what a same-information GRU/SSM and bounded explicit memory can achieve?**

The **experimental unit is one complete chronological learner lifetime**, with predeclared checkpoints, not a collection of short reset episodes joined into a longer batch.

The key controlled distinction is between:
1. Fast working activation (h): transient, possibly reset.
2. Slow neural state (m): persisted through activity/observation gaps.
3. Adaptive synaptic parameters/plastic weights/eligibility (p,W): incrementally changed by observed evidence, independently checkpointed.
4. Explicit episodic store: bounded, capacity/bytes/eviction/retrieval cost reported; non-neural memory is a serious alternative.

A stable self-reinforcing activation pattern **without beneficial generalization** is not success.

## 3. Recommended phase gates — update the EXP-0006 plan before coding

**Gate 0 — World + baselines correctness.** Preserve independent oracle and occlusion rules in [WORLD.md](WORLD.md). Hand-check minimal containment, role direction, delayed movement and rule-shift examples; prove world-truth fields do not enter sensor stream. Run strong memoryless, state-tracker, GRU/SSM and bounded episodic-memory baselines. No pretrained model, no teacher, no internal idle evolution yet. Define stream resets/clock semantics and deterministic checkpoints. If even the GRU cannot learn simple hidden-container motion with adequate observations, audit the world before changing neural dynamics.

**Gate 1 — Online plasticity and nonstationarity (FIRST SCIENTIFIC MILESTONE).** Maintain ONE learner instance throughout a chronological, independent, seeded stream. Suggested screen: 1k observations learn world-rule A; 1k introduce contradictory rule B; 5k interference and mixed situations; 3k novel transfer/return to A/B. These are *provisional* scales to lock after smoke/feasibility, not prescribed performance goals. Update weights/plastic state on allowed feedback events, record each update, and probe old/new rules without altering state. Include controlled frozen-parameters, reset-fast-only, reset-slow, reset-plasticity, full-reset, rehearsal/replay and same-compute GRU/SSM comparisons. Distinguish online adaptation from within-episode label copying.

**Gate 2 — Causally meaningful retrieval/modulation.** Only if Gate 1 shows useful learning and retention. Manipulate fast/slow/plastic state at a well-defined time boundary, continue through fixed later observations, check downstream predictions and learning across multiple offsets. Sham, state-transplant, feedback-off, time-only/no-op, replay and matched-compute alternatives. An intervention with only immediate output effects is not enough. A mechanism no better than GRU or bounded replay should be reported as unnecessary.

**Gate 3 — Silent autonomous evolution.** Only if an explicit hypothesis requires computation during no-input time. Separate elapsed physical time from number of internal updates, compute used, and external world changes; include freeze, deterministic decay, random/noise, equal-compute replay, time-aware GRU/SSM and event-only controls. Do not force an always-active network to claim continuous thought.

**Gate 4 — Optional semantic inheritance / sparse LLM teacher.** Postpone until the recipient genuinely learns from experience without the teacher. Prior EXP-0007 raw Qwen features did not automatically help: if tested again, compare a learned low-rank/contrastive semantic bridge, exact observable-factor controls and matched student capacity. Teacher feedback (from local oMLX/Qwen or Ollama) must be optional, structured, budgeted, oracle-independent and later withdrawn for held-out tests. Neither a Qwen API call nor a language decoder is the student.

**Do not run every gate simultaneously.** Each gate has explicit null interpretation, fast pilot, statistical plan, and owner/reviewer decision point before major scale. This experiment remains a design, NOT a result.

## 4. Practical setup, resource and reproducibility

- **Primary capable execution host, subject to actual detection:** MacBook Pro M5 Pro ~64 GB, MLX/Metal; oMLX has cached Qwen weights if later source/teacher conditions are required. Do not let the inference server compete with heavy training. Start with a tiny CPU/NumPy correctness reference, then validate MLX numerics and training under the same seed/split before accelerator optimization. Linux Ryzen 5650GE/16 GB remains an optional small reference and must not be presumed upgraded.
- One heavy test/training process at a time; monitor actual unified-memory pressure and swap; avoid unnecessary model downloads. The ongoing experiment does not need a 27B model or a large foundation model for Gate 1.
- All baseline learners receive identical observable evidence and feedback opportunities. Never supply deterministic world-oracle latent attributes to only one model and call the comparison matched.
- Treat interruption correctly: same state/weights/optimizer/RNG checkpoint with deterministic resumed run vs uninterrupted run; differentiate pause of simulator clock from hidden world movement, and a reset of fast state from reset of learned parameters.
- Maintain versioned lifetime streams, disjoint *causal* train/validation/held-out templates, seeds and hashes. Save small per-checkpoint metrics and state fingerprints; large weights/datasets/caches stay outside Git.
- Independent review must verify one complete trajectory and causal ablation before any claim of durable experience-based adaptation. Report negative evidence. Keep the old EXP-0006 SPEC/WORLD and its hypotheses as design precedent; amend dated files explicitly.

## 5. Specific decision to obtain before implementation

After EXP-0006 branch synchronization, **review and freeze the EXP-0006 Gate 0/Gate 1 design**: actual world observations, learning signal, exact online optimizer/state lifecycle, baselines, reset controls, and first longitudinal split. Update [SPEC.md](SPEC.md), [WORKPACKAGES.md](WORKPACKAGES.md) and [manifest.yaml](manifest.yaml) as a forward-looking **design revision**, not fabricated results. No experiment started by merging this proposal.

The recommended initial autonomous execution handoff (after approval) is Gate 0 world correctness followed by the smallest paired Gate 1 lifetime pilot; teacher, silent autonomous computation, and pretrained semantic bridge are deferred until a real result motivates them.
