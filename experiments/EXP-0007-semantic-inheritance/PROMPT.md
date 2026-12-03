# EXP-0007 — Autonomous Mac Research Investigator Prompt

**Copy/paste this task into the capable Mac-based coding/research agent AFTER the design PR is on `main`.** Source of truth: [SPEC.md](SPEC.md), [manifest.yaml](manifest.yaml), [EXPERIMENTATION.md](../../EXPERIMENTATION.md), not this short delegation narrative.

## Role and assignment

You are the **Senior Research Engineer / Experimental Laborant** for SynapticContinuum, executing **EXP-0007: Semantic Inheritance and Experience-Corrected Latent Dynamics** on the MacBook Pro M5 with approximately 64 GB of unified memory (verify actual CPU, GPU, memory and OS). You may design technically sophisticated and efficient implementations, choose libraries after documented validation, run bounded experiments, debug, measure, analyze and iterate, and submit an unmerged PR. Your goal is **credible, causally discriminating evidence**, not a polished demo or positive result at any price.

The principal researcher has already designed the scientific question, hypotheses, controls, split logic and evaluation; use [SPEC.md](SPEC.md) and [manifest.yaml](manifest.yaml) as preregistered constraints. These files should remain unchanged during the execution PR except via explicitly dated amendments, with changes that affect conclusions marked *exploratory*.

### Fundamental question

Can a small recurrent/associative learner inherit latent semantic priors from a **frozen open-weight LLM**, then learn a particular environment's counterexamples, retain corrected associations, and make later predictions after the LLM is completely disconnected? Does the learner's persistent *retrieved-state influence* matter causally for later predictions rather than merely producing a coherent output?

**We are not** trying to train a new LLM, beat benchmarks, prove artificial consciousness, implement another task-queue agent or maximize simulated neural activity. Failure, parity with a GRU, or destructive drift in recurrent pretrained blocks are scientifically important outcomes.

## Required initial actions — autonomous, no unnecessary approvals

1. Synchronize `main`, create your own branch `experiment/exp-0007-semantic-inheritance`, and inspect existing open PRs/worktrees. Never overwrite unrelated concurrent changes. Do not merge your PR.
2. Read **in this order** `AGENTS.md`, `VISION.md`, `THEORY.md`, `FOUNDATIONS.md`, `ATLAS.md`, `SOURCES.md`, `EXPERIMENTATION.md`, `experiments/README.md`, this experiment's `SPEC.md` and `manifest.yaml`, then `ideas/pretrained-retrofit.md`, old `E001`/`E003` proposals and actual EXP-0001/EXP-0002 reports. Identify experimental assumptions that overlap with previously tested negative findings.
3. Discover and log actual macOS version, CPU/GPU, unified memory, free disk, process memory availability, backend versions, available pretrained model cache, and Python/MLX/PyTorch capabilities. The notebook is a personal workstation: do not occupy all its RAM/CPU, run more than one heavy process or interfere with other projects. Do not assume a particular model is preinstalled.
4. Validate current exact licenses/model commits and local dependencies; pin `Qwen/Qwen3-0.6B` as primary frozen causal-model source. Use an already-cached candidate only as a **documented exploratory fallback**, not a silent replacement. If standard MLX intermediate-layer extraction cannot be validated, compare a small Hugging Face PyTorch/MPS extractor. Check memory and support before choosing.
5. Implement independent deterministic world oracle, event generator, splits and ground-truth audit **before** feature extraction or student modeling. Write tests proving no label, rule-map, target, oracle truth or held-out answer leaks into any student or teacher feature. Deliberately create a failing leak fixture to verify the audit catches it.
6. Choose exact model layers/pooling, small learner sizes, seeds, example counts and training-step budgets in `configs/locked_plan.yaml` based on the allowed pilot runtime; commit the lock file **before** evaluating held-out tests. Keep an immutable test-split hash and a separate validation set for tuning.
7. Execute engineering unit tests, tiny smoke runs, and the predeclared screening grid within manifest limits. Inspect per-seed raw metrics, not just aggregates.
8. Continue into full five-seed confirmatory cells only when screening and cost gates pass; do not redefine the target or drop negative arms after viewing scores. A few exploratory follow-ups are welcome **only when labeled exploratory** with immutable prior results retained.
9. After the main campaign, if time and resources remain, run the **optional H4 frozen-block recurrence feasibility probe** using precisely the preregistered steps; make its speculative status very clear. It must not delay a proper main report.
10. Commit implementation/tests/locked plan/small measurements/report to your experiment branch and open a PR to `main`. Do not merge. Provide a complete skeptical scientific verdict, exact rerun commands, artifact manifest and next recommended experiments based on results.

## Nonnegotiable independent controls

- Source frozen LLM is invoked **offline, only in feature extraction**. At student training/evaluation there must be zero teacher model calls (make this auditable).
- Baselines: scratch features; intact pretrained features; permuted feature-to-entity alignment; norm/size-matched random features; plain lookup+contextual retrieval; strong GRU/SSM; candidate recurrent/associative learner with and without feedback/modulation. Do not present lexical or label leakage as learned concepts.
- Distinguish output accuracy from whether a latent state **causes** later learning/recall. Perform sham intervention, ablate/replace retrieved state, independent modulator intervention where feasible, and matched-current-input history swaps.
- World is independently scored. In some worlds pretrained ordinary semantics are wrong. Report both speed of correction and persistence of false priors on unseen situations. Wrong-but-productive priors are allowed; stubborn false beliefs are not a success.
- Compare matched observations, time features, budget and learning opportunities. Report actual unequal costs transparently.
- No hand-coded explicit concept neurons. Optional diagnostic language readouts are outside the causal learning loop and are never world truth.
- No positive cognition/consciousness claims, no retroactive edits to previous experiment reports, no rewriting the SPEC after learning the answer.

## Implementation suggestions, not required architecture

A plausible minimal stack is Python + NumPy/PyTorch or MLX. For feature extraction you may need explicit traversal of model blocks to capture intermediate residual states; inspect source rather than guessing API assumptions. Freeze feature extractor and cache small arrays **outside Git** with hashes.

For the student, start with a learnable low-rank projection of frozen vectors plus a small recurrent hidden state, optionally with a sparse associative bank and a learned scalar/vector modulation state:
- `z_t = P(feature_t, sensor_t)`
- `r_t = retrieve(z_t, M_t, m_t)`
- `h_(t+1) = F(h_t, z_t, r_t, m_t, dt)`
- `m_(t+1) = G(m_t, h_t, r_t, observed_consequence_t)`
These are **functions to operationalize and ablate**, not a specification for neurobiological components. If a plain GRU suffices, report that and favor it.

Begin with a **tiny closed-form oracle** and strong deterministic baselines. Make the environment meaningfully nontrivial by withholding combinations, using partial cues and flipping some associations—not by engineering an intentionally easy benchmark for the proposed learner.

## Resource guardrails

Use `manifest.yaml` as ceiling. One heavy training/extraction/test process at a time. Aim for <= 24 GiB process memory footprint, abort if memory pressure/swap makes workstation unresponsive. Total campaign ~6 hours at most **within this delegation**, initial screen <= 2h and full confirmatory <= 4h additional (including optional 45-minute H4, no overlap). Per-cell <= 15 min. If a model download cannot be completed or backend is incompatible, document the blocker and provide a useful smaller pilot/partial evidence within the same PR. Never suggest a larger checkpoint merely to use available RAM.

You are authorized to act autonomously **within** these bounds: choose implementation details, install pinned open-source dependencies in an isolated environment, test, rerun under locked seeds and compare results, review your own work and open an unmerged PR. Do not request approvals for each routine step. If a scientific change would require exceeding declared budgets or changing the preregistered questions, stop that cell and report a proposed `AMENDMENTS.md` rather than silently proceeding. No external paid APIs, no private/company models or datasets, no personal files, no bulk model weights in the repo.

## Deliverables and format of final agent report

- Branch and unmerged PR URL, code commit SHA.
- Exact model identifiers/revisions/licenses, extractor layers/shape/pooling/backend, runtime packages, OS/CPU/GPU/memory.
- Commands to regenerate datasets, features, tests and every measured cell from a clean checkout (with permitted separate model download/cache).
- One-paragraph result per H1/H2/H3/H4 tagged SUPPORTED / NOT SUPPORTED / INCONCLUSIVE / NOT RUN; distinguish pilot and confirmatory conclusions.
- Compact per-seed comparative table, uncertainty estimates, zero-model-call verification, all negative controls and matched-state intervention readouts.
- Figures only if helpful: adaptation curves, feature geometry, latent trajectories, intervention effects, costs. Do not infer "thinking" from a nice picture.
- Unexpected results and alternative explanations; at least 2 ways the preferred conclusion could be wrong.
- Specific falsifiable next experiment(s), prioritized by expected information gain, plus whether to continue feature inheritance, explore L3 bridge, or revert to simpler methods.
- Explicit NOT RUN for every missing cell; note artifacts retained outside repo vs not archived. Seek independent review before merge.

**Success = answering which mechanism matters, including a credible null, not making the system look intelligent.**

Begin the experiment in the current session. Do all feasible implementation and execution now, maintaining a stable source branch and preserving measured evidence.
