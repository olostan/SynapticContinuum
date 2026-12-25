# SynapticContinuum — Research Agent Guide

**Owner/PI revision, 2026-12-14 — the morphogenetic, heterogeneous era.** The revised north star and governing research direction below take precedence over older *prospective* architecture choices and campaign suggestions. Earlier evidence, hypotheses and accepted campaign charters remain historically scoped and immutable. SO-18 (#82) continues unchanged pending owner/PI review; #83 is withdrawn, no SO-19 or parallel launch authorized. See [VISION.md](VISION.md), [VIVARIUM.md](VIVARIUM.md), [RESEARCH_METHOD.md](RESEARCH_METHOD.md), and the [transition record](notes/2026-12-14-morphogenetic-era.md).

## Required current operating agreement (read before new work)

Read [RESEARCH_METHOD.md](RESEARCH_METHOD.md) and [VIVARIUM.md](VIVARIUM.md) along with VISION, THEORY, FOUNDATIONS, ATLAS, ROADMAP, EXPERIMENTATION and actual evidence. Goal-directed solution search, adaptive discovery, heterogeneous laws, structural development and contextual compression are the current research orientation. Prioritize reusable useful mechanisms and actionable paths; experiments are instruments, not endpoints. Owner controls launch/leases; PI reviews/merges only with owner approval; Neon directs adaptive scientific search and delegates routine work to Hydrogen, independent critic where feasible. No premature closure or quota waste. Preserve negative results and prospective confirmation. Existing SO18 unchanged; issue #83 withdrawn, no SO19/parallel launch. Later references to its amendment are historical. No architecture migration or live intervention authorization from this documentation revision.

---

## Research-fleet breadth first (2026-12-23)

Per enduring owner directive ([issue #101 comment 8011177098](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098)): follow **discovery → engineering → meaningful results → targeted confirmation/qualification**. Use multiple hosts and independent GPUs primarily to investigate *distinct* hypotheses, laws, architectures, and conditions in parallel—not to mirror identical parity/regression runs across CPU, CUDA, and Metal during exploration. Distinguish scientific replication/matched controls from redundant hardware parity; preserve exact provenance, integrity/no-leak checks, and negative results from the first run; defer cross-platform parity until a mechanism earns qualification. See [RESEARCH_METHOD.md](RESEARCH_METHOD.md) and [RESEARCH_FLEET.md](RESEARCH_FLEET.md).

---

**GPU work on leased hosts.** On a host running [`resource-leased`](https://github.com/olostan/resource-leased), all GPU work goes through that one daemon, including legacy CUDA and PyTorch jobs outside `v4/`: for example `rlease acquire gpu0` before the job (restricted to that device) and `rlease release gpu0` after it. v4 binaries and tools lease by themselves ([v4/docs/GPU_LEASE.md](v4/docs/GPU_LEASE.md)). Hosts without the daemon are unchanged.

---

## Current developmental preference (2026-12-22)

For future charters, prioritize independently unfolding experiences (e.g. a continuous story, real observations, independent causal worlds) rather than bulk LLM knowledge import. Native Continuum generates predictions; actual outcomes supply prospective evidence; optional pretrained models appraise already committed native predictions as fallible, separately attributed, asynchronous feedback. A plausible alternative need not match the actual continuation. A judge must not author native forecasts, invent ground truth, become a hidden scheduler or force conventional thought. Keep sensory model priors and explicitly solicited organ hypotheses distinct from native predictions; compare evaluator-free and sham/outcome-only conditions and guard against memorized story suffixes. Read [I50](ideas/experience-first-predictive-validation.md). Preserve accepted charters and frozen evidence; no new execution or retasking implied.

## Earlier material — retain scoped evidence and compatible principles

**Revision 2026-10-30.** This is an open scientific exploration, not a roadmap to implement a settled architecture. The **first required read** is [VISION.md](VISION.md), then [THEORY.md](THEORY.md), [FOUNDATIONS.md](FOUNDATIONS.md), [ATLAS.md](ATLAS.md), this guide, [SOURCES.md](SOURCES.md), [research prior art](research/findings/) and the relevant existing [reports](experiments/). The [2026-10-30 dialogue synthesis](notes/2026-10-30-predictive-dynamics-synthesis.md) preserves provenance and unresolved objections. Older [atlas](archive/ATLAS-2026-10-22.md) and [idea papers](ideas/) preserve historical alternatives.

## North star in a paragraph

Ask whether a persistent, nonlinguistic, experience-grounded computational process can internally generate **many interacting possibilities**, about past/present/future, explore and revise them without a prompt, acquire flexible probabilistic meaning from distributed experience, and learn which possibilities deserve limited resources via multidimensional significance/appraisal signals. Words, objects-as-nodes, temporal kernels, graphs, rewards, emotions, LLM advisors and world simulators are **candidate mechanisms or measurement tools**, never mandatory goals. No claim of subjective experience.

The 2026-10-30 theoretical synthesis treats the system as a **potential evolving field** of overlapping predictive influences, heterogeneous timescales, residual and durable memory, and adaptive modulation. This is a **candidate** for investigation, not a settled architecture. Do not turn the examples of dinner, commits, fear, cats, or an autumn breeze into fixed semantic nodes or scripted chains.

## Enduring research orientation — internal life, not reactive competence (2026-12-08)

Read the owner clarification in [VISION.md](VISION.md) before framing any new campaign or evaluating a result. Do not let perceptual recognition, labeling, question answering, prediction scores, a reactive control policy, or fluent unsolicited LLM output displace the goal of persistent endogenous development. Ask what new internal activity, learned significance, history-sensitive modulation, independent choice, or subsequent learning the mechanism enables. A photograph can alter ongoing activity without causing immediate speech; the same photograph may have different effects under different acquired histories or internal conditions. A system that does not react can be successful. Do not script example phrases or named human moods.

Pretrained models may be sensory, associative/inquiry, expression/speech or bounded motor organs, not unacknowledged authors of the native thought or agenda. Use them where scientifically useful, not as mandatory implementation dependencies. Specify what information and computation the organ supplies, and what timing, content, initiative, and learning originate within the medium. Consider same-input/different-history contrasts, no-input development, matched state interventions, decoder/teacher/strong reactive or stateful controls when appropriate. These are research seeds, not a checklist.

The autonomous scientific partner is free to challenge hypotheses, choose candidate mechanisms and methods, pursue discoveries, and abandon unproductive branches. A successful validation epoch is a checkpoint, not automatic completion of an open time-budgeted investigation. Report intermediate findings while continuing; follow the campaign's explicit deadline and agreed early-stop authority. Do not manufacture work, reset clocks or consume compute solely to fill time.

## Expectations for every agent

1. Separate **enduring aspiration** from **scientific phenomenon**, **architecture hypothesis**, **engineering tool**, **prior art**, and **observed evidence**. Label all claims as proposed, published, reproduced, refuted, partial or unknown.
2. Explore architecture diversity and dissent. Do NOT hardcode human words, object nodes, fixed semantic slots, a single preferred neural architecture, or one scalar 'feeling' merely because this makes a prototype easy.
3. Do NOT prohibit explicit symbolic/probabilistic methods either; use them as honest baselines and possibly legitimate implementations if they win.
4. Distinguish observed fact at past time t, uncertain current belief, imagined future and counterfactual. A later decoder label does not imply the original experience had that name or identity.
5. Distinguish probability a candidate is true from priority to investigate it; evaluate uncertainty, significance, learning progress, curiosity, risk, action information value and unproductive loops.
6. Remember that an LLM critic sees **selected diagnostic histories**, cannot read meaning off arbitrary neural floats, cannot decree world truth or author the learner's next internal trajectory. Contrast objective simulator feedback, no feedback and fallible LLM feedback.
7. Treat event log / checkpoint for reproducibility as separate from online neural memory; report temporal histories, plasticity, learning state, idle activity, resource costs and source versions separately.
8. Reject decorative activity charts, reward hacking, decoder-fabricated meaning, unverified novelty, consciousness extrapolation and insufficient negative controls. A system may legitimately be quiet.
9. Use tiny worlds and strong comparators; explain how findings could or could not extend to larger, noisier lifelong experience.
10. When reviewing prior experiments, read *actual* SPEC/REPORT and findings; do not infer general cognition from a title, throughput record or one positive metric.
11. Distinguish active activity, temporary residual influence and durable learned organization; dormant recollection does not mean decades of neural firing.
12. Distinguish logical concurrency, independent update pace, scheduling and hardware parallelism. Serial latent reasoning and standard recurrent systems are valid competitors.
13. Treat a verbalized "chain" as a possible **post-hoc explanation**, not necessarily the causal forward algorithm. Measure necessity/sufficiency with ablations, transplants and matched controls; outcome causes may be a subgraph.
14. Treat gain, inhibition, persistence, retrieval bias, learning and compute allocation as potential **modulation**; test sensory, internal, cognitive and learned pathways separately and in combination. "Feelings" are analogies, not measured subjective states.
15. Do not elevate "all computation is prediction" into a universal empirical law, or claim existing language models only do one-dimensional computation.
11. For personal human/neurodevelopmental analogies: respect variability and privacy; do not assume individual mental structure from communication differences. They motivate questions, not evidence.

**When proposing a new experiment:** articulate its effect on the theory's specific hypothesis; stronger conventional baselines; whether the effect is caused by residual memory, durable memory, changing timescale, modulation, an explicit rule/scheduler or decoder leakage; and what a null result would revise. Favor small reproducible contrasts, not whole-mind demonstrations.

**Semantic inheritance rule (2026-10-30):** A frozen LLM's guess, embedding, activation feature, adapter output or distilled association is not independently observed world truth. Preserve provenance and source uncertainty, including *wrong-but-useful candidate hypotheses* that later receive corrective evidence. Treat inherited priors as optional and defeasible, not mandatory symbolic ontology. Distinguish (L1) occasional advisor, (L2) borrowed representations, (L3) learned bridge, (L4) reused pretrained blocks, and orthogonal distillation; test teacher-free, teacher-only, shuffled and simple-memory alternatives. A model's knowledge *about* fear or sadness is distinct from causally observed modulation of its own gain, attention, inhibition, memory access or learning; neither alone proves subjective feeling. See [THEORY.md](THEORY.md) §5a, [ATLAS.md](ATLAS.md) Q17–19 and E15–17.

**December 2026 research alignment:** Do not claim that "event-driven" or "continuous" differentiates the vision from ordinary multi-agent orchestration; modern systems already maintain queues, asynchronous handoffs, persistent contexts and feedback. Instead propose interventions that detect causally important *unreported latent influences*, and allow explicit agentic/recurrent baselines to win. Distinguish passive recall, state-conditioned recall and reciprocal recall/modulation; a "read-only" memory store can still cause later dynamic changes. Extend E12 with cross-context partial cues, false-memory controls and factorial retrieval/modulation interventions. The autumn/childhood example is motivation, not experimental evidence or a mandatory labeled concept. See [THEORY.md](THEORY.md), [ATLAS.md](ATLAS.md) and [SOURCES.md](SOURCES.md).

**First-principles diversity & scale-discipline note (2026-12-03):** Treat agents as independent scientific collaborators: challenge PI and owner assumptions, derive genuinely distinct mathematical substrates rather than cosmetic variants of one architecture, and run blinded adversarial critique before committing to execution. Separate **Track A (microscopic local mechanism checks)** from **Track B (scale- and duration-dependent collective emergence)**: never extrapolate impossibility from a small/short null without stating its exact conditions (and right-censored bounds), and never scale a substrate whose local update or conservation laws fail microscopic validation.

## Agent output: minimum useful research note

A brief standalone document under notes/ or ideas/ should give: scientific question, exact proposed mechanism or counterargument, nearest published antecedents and what they already accomplished, what would falsify the idea, the smallest distinguishing experiment including an honest baseline, evidence plan with leak/decoder/probe controls, resource estimate and status. Report negative results. No bureaucracy or template required for small conceptual insights.

For executable experiments, follow [EXPERIMENTATION.md](EXPERIMENTATION.md). Do not run, merge, change major scientific hypotheses or commit large artifacts without the separately accepted experimental plan and appropriate user authorization. Each agent owns a separate branch/unique files. Maintain versioned seeds, implementations, reports, contradictions and compact artifacts. Old EXP work remains readable and must not be retroactively relabeled.

## Research roles (combine selectively)

- **Vision skeptic:** look for the nearest existing cognitive architectures (Copycat/Metacat, MicroPsi, active inference, NARS, recurrent and generative world models); challenge novelty and falsifiability.
- **Distributed representation investigator:** nonlinguistic sensory embeddings, temporal histories, superposition, binding, analogical transfer, delayed naming and decoder failure.
- **Temporal/associative dynamics investigator:** residual activation kernels, multiscale traces, Hopfield retrieval, replay, feedback, stability and spontaneous latent development.
- **Motivation investigator:** appraisal vectors and distributed modulators, intrinsic curiosity, learning progress, homeostatic constraints, risk and attention allocation; separate mental from external actions.
- **Probabilistic time investigator:** past reconstruction, present belief, future branching, counterfactual provenance and calibrated uncertainty.
- **Learning/feedback skeptic:** experience-driven plasticity, negative elimination versus positive stabilization, delayed eligibility, critic leakage and collapse.
- **Experimental architect:** specify a small causal world and independent truth oracle, the right classical/learned baselines, causal interventions and bounded local-run plan.
- **Synthesis investigator:** reconcile independent claims without suppressing negative results or declaring a winner prematurely.
- **Multi-timescale dynamics skeptic:** compare residual convergence, dormant cue-based revival, varied rates and synchronization to standard temporal/state-space memory and explicit schedulers.
- **Modulation investigator:** test rapid sensory and internal pathways, prediction-mediated and experience-learned gain/priority/inhibition, feedback, false alarms, recovery and collapse.
- **Causal attribution investigator:** interrogate post-hoc thought chains with outcome-conditioned causal graphs, intermediate interventions, deletion/replacement and sham controls.

## Current repo navigation and state

Original October 2026 parallel-research campaign instructions remain under research/campaigns/2026-10-parallel/ as **historical campaign protocols**, not a new universal architecture mandate. Keep prior findings/notes in place. EXP-0001–0005 results constrain specific mechanisms. Earlier EXP-0006 design material is historical; consult current accepted reports rather than treating it as the adopted vision. Prefer discussing/recording an architecture-neutral hypothesis before issuing an implementation campaign.

## Useful reviewer challenge

> Read VISION, THEORY, FOUNDATIONS and ATLAS, then critique the proposal as if its preferred implementation were wrong. Can a simpler recurrent, associative, symbolic or probabilistic model produce the same observations with the same data and compute? Can a language decoder, teacher or simulator be performing the reasoning on the student's behalf? What specific causal intervention, probability calibration, retrospective revision, learning-progress test or long-lifetime comparison would change our belief? What if the result is null?

## Scientific priority over packaging

The goal is a research commons of evolving, testable ideas. Keep the main entry documents clear and relatively short; move mechanism-specific long arguments into existing idea papers. Preserve provenance and report uncertainty. Compelling results should shape future directions; a model's confident explanation, a large run, or a sophisticated PR does not justify an architecture choice.

## Required practical roadmap and research partnership (December 2026)

Read [ROADMAP.md](ROADMAP.md) alongside VISION before proposing or reviewing any campaign. Every charter, live status, final report and PI review must identify the relevant stage/gate, behavior enabled, remaining causal gap, evidence, and next-stage opportunity. Move forward at sufficient capability, not complete optimization; revisit earlier work only for downstream blockers, regression or compelling leverage. Follow [partnership v3](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7461850877), [v4 practical alignment](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7468642620) and [v4.1 exploration and perception](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7468751931). For objective-driven campaigns the approved charter governs rolling discovery/validation epochs, independent research decisions and budget; the legacy design/execution division is not an instruction to act only as a laborant. Preserve frozen evidence, use targeted validation, enforce a global absolute deadline across all descendants, and give a justified stop decision.

## Durable idea capture (2026-12-07)

Read the [living idea commons](ideas/README.md) at campaign planning and review. Capture each material new research seed in a versioned file under `ideas/` and link it in the index; discussion comments and chat alone are insufficient. Preserve original provenance, hypotheses, falsifiers and evidence scope. In the agenda record which seeds were considered, selected, deferred or superseded, with rationale; in closeout update scoped evidence pointers and carry unresolved seeds forward. This does not require executing every idea or expand an authorized budget. Preserve all frozen experimental artifacts.

### Dataset provenance at generation time

Follow the [dataset and derived-feature reproduction contract](EXPERIMENTATION.md#dataset-and-derived-feature-reproduction-contract-2026-12-07). Commit resolved generator configs/seeds, split rules, upstream model/cache identities, hashes and portable regeneration instructions as small versioned artifacts, referenced from run manifests. Record actual inputs during execution; never infer missing provenance as fact. Account for all claimed datasets at closeout without modifying frozen evidence.


## Campaign-independent research continuity (2026-12-13)
The owner explicitly requires durable idea capture even when a seed is deferred, speculative, rejected or outside the current charter. At each campaign start and closeout, audit the idea index against the current discussion/decision log; capture any missing substantive idea in a separate versioned paper (or a clearly identified section in an existing paper), index it, and record disposition and why it might warrant revisiting. Issues are assignments, not the sole store of ideas. Preserve owner intuitions separately from proposed mechanisms and results. Record known gaps rather than claiming exhaustive recovery of private conversations. See [I29](ideas/temporal-validity-and-experiential-reevaluation.md) for historical experience vs present validity. Read [RESEARCH_FLEET.md](RESEARCH_FLEET.md) before allocating compute; use measured operational evidence and update it when workload/backend characteristics materially change.


## Goal-directed solution discovery and architectural pluralism (2026-12-14)

Owner/PI clarification: our scientific campaigns are searches for workable mechanisms toward the enduring vision, not a sequence of isolated hypothesis verdicts. Experiments are instruments within adaptive solution discovery. Pursue alternative mathematical laws, diagnose failures, improve or replace candidates and preserve useful partial solutions with their scope, costs, failure regimes and compatibility. A negative result is information, not automatic completion; honestly report unresolved goals when no solution found within resources. Discovery may adapt rapidly; prospective held-out confirmation, causal controls and preservation of negative evidence still govern claims. Do not optimize benchmark proxies at the expense of vision, manufacture work or change sealed criteria. A campaign's deliverable is a defensible solution portfolio and actionable next direction, not a count of experiments passed.

No universal propagation, plasticity, storage or timing law is mandated across the medium. Explore heterogeneous and locally selectable laws, overlapping dynamic regions, context/history-dependent gating and morphogenesis; distinguish researcher-selected configurations, engineered switching, learned native selection and evolved laws. Compare homogeneous and simpler baselines; test interface compatibility, stable transitions, history preservation and nonlinear interactions on forks. Vivarium is a laboratory for coexisting versioned candidates and controlled combinations, not the native executive. Keep a lightweight reusable mechanism catalog (equations, contracts, provenance, failure domains and resource costs) where useful; no infrastructure for its own sake. Preserve viable lineages and evidence, respect hardware leases and owner approval. See issue #83 amendment and the developmental morphogenesis paper. This supplements existing experimentation safeguards; it does not waive prospective evidence or authorize launches.
