# Experimentation protocol — SynapticContinuum

**Owner/PI revision, 2026-12-14 — the morphogenetic, heterogeneous era.** The revised north star and governing research direction below take precedence over older *prospective* architecture choices and campaign suggestions. Earlier evidence, hypotheses and accepted campaign charters remain historically scoped and immutable. SO-18 (#82, PR #84) and SO-19 (#85, PR #86) have since completed; #83 was withdrawn. See [CURRENT_STATE.md](CURRENT_STATE.md) for current V4 state. See [VISION.md](VISION.md), [VIVARIUM.md](VIVARIUM.md), [RESEARCH_METHOD.md](RESEARCH_METHOD.md), and the [transition record](notes/2026-12-14-morphogenetic-era.md).

## Current campaign contract — discovery and confirmation are distinct

[RESEARCH_METHOD.md](RESEARCH_METHOD.md) supersedes legacy linear design/execution sequencing for future *authorized* objective campaigns, not frozen specs or evidence standards. Define a practical capability goal and resource lease; adapt exploratory trials and pursue alternative solutions as evidence changes. Do not freeze entire campaign or stop on first hypothesis verdict. Commit prospective specs/source/config/data/splits/metrics and controls before fresh confirmation of a retained claim; preserve all exploratory and negative results, decision DAG and independent review. Never change sealed criteria retrospectively. Candidate portfolios include equations/contracts, evidence, scope, limitations and compatibility. Use common progressive experiences, growth curves and strong simple alternatives. For structural/law/region/tempo/organ changes follow [VIVARIUM](VIVARIUM.md): protected references, forks/sham, full state/version/history/queue compatibility, observer neutrality, safe transitions, resource leases and no resets. Test silent developmental yield against pause/frozen/noise/replay. No automatic new execution; SO18 remains governed by original charter, #83 withdrawn, SO19 deferred.

---

## Earlier material — retain scoped evidence and compatible principles

**Version 1.1 · 2026-10-30**. This protocol governs *new executable experiment directories* under `experiments/EXP-####-slug/`. Existing E001–E006 proposal documents remain valid and unchanged. Experiments are research, not production releases. The primary scientific goal is causal, persistent endogenous neural-state development, **not** conversational correctness, speed, or consciousness claims.

## Contract: design, execution, evidence, review

1. **Design agent** authors immutable-first `SPEC.md` (question, competing hypotheses, predictions, falsifiers, data, exact baselines, negative controls, interventions, split design, statistical plan), `PROMPT.md` (delegation), and `manifest.yaml` (runtime constraints). Commit these to a feature branch and optionally open a design PR; never claim an experiment has run.
2. **Execution agent** checks out the exact branch and reads this file, then SPEC, manifest, PROMPT. Detects physical hardware/backend and records configuration *before* modifying source. Implement experiment under its own folder, preserving experiment semantics. Run deterministic unit tests, tiny smoke test, then predeclared evaluation. Do not rewrite hypotheses/targets after looking at results; log an explicit `AMENDMENTS.md` with timestamp and justification when indispensable, marking affected runs exploratory.
3. **Evidence**: each run has a UTC timestamp+host-class+seed unique ID; commit source, dependency lock files if practical, run commands, small JSON/CSV aggregates and a detailed `REPORT.md`. Do not require committing checkpoints, recordings, full tensor dumps, large generated datasets or logs.
4. **Review agent** independently reads SPEC and raw *small* evidence, checks leakage, statistical variance and baseline parity, reproduces at least a smoke run where practical, and writes a skeptical review or PR comment. Only then may findings be described as independently reproduced.
5. **Synthesis** links conclusions to commits and reviews; negative or inconclusive findings are first-class outputs. Experiments never automatically update FOUNDATIONS/ATLAS.

## Required per-experiment layout

```text
experiments/EXP-####-slug/
  SPEC.md           preregistered scientific design and decisions
  PROMPT.md         reproducible local execution agent instructions
  manifest.yaml     targets, budgets, seeds, reproducibility
  src/              committed implementation
  tests/            deterministic correctness/smoke tests
  configs/          versioned configurations
  runs/             small records only, e.g. 2026.../metrics.json
  REPORT.md         detailed result narrative; initially NOT RUN
  AMENDMENTS.md     only if deviations occur
```
A planned experiment may have only the first three files. No speculative empty directories are required. Unique ID is allocated once, never reused; run IDs are separate. Source/data provenance and command lines are essential to reproduce an experiment without stored binary artifacts.

## Evidence requirements and comparison discipline

- Record repository commit and dirty-tree status, exact executable command/arguments, seed, OS/kernel, CPU/GPU, available RAM, Python/compiler/backend version, framework versions, accelerator availability, precision, training steps, batch sizes, optimizer, data generator version and hashes or deterministic generation parameters; device temperature/power only if measured.
- Train/validation/test splits must be deterministic and separated by *causal generalization target* (e.g. disjoint time intervals), not merely by random example ID. Report N and class balance. No retuning on held-out test.
- Baselines should include a trivial deterministic solution when one exists, plus a strong time-aware recurrent/SSM or other appropriate model; equalize event access, timing information and tuning effort. Show trainable parameters, steps, approximate MAC/FLOPs, wall time and peak RAM; total equality across all resource axes is impossible, so report Pareto comparisons.
- Report distributions across independent seeds, not just best run: individual scores, mean, dispersion/confidence interval with method, failures/NaNs, negative controls and held-out performance. Never interpolate unrun results.
- For free-running latent dynamics, independently vary elapsed physical/environment time, internal update count, input access and pre-readout compute. Intervene on hidden state and compare replay/sleep/noise and event-only controls. No claim of thought or consciousness from instability, complexity, random novelty or performance alone.
- Maintain full narrative: what was attempted, what actually executed, deviations, warnings, surprises, contradictory and null evidence, what is still unknown, and how someone can rerun exactly.

## Endogenous development versus sensory reaction (2026-12-08)

For new research claims about internal life, functional moods/modulation, self-initiated communication or behavior, distinguish the continuing medium from input-triggered inference or a fixed reactive policy. Perception, classification, prediction, reward and output accuracy may establish enabling prerequisites but cannot alone certify endogenous development. Choose discriminating evidence appropriate to the claim, such as matched current observations after different learned histories, internally induced state changes during silence, interruption or transplant of relevant internal activity, delayed or withheld expression, effects on future self-selected observations, and strong reactive/stateful alternatives. Preserve silence as a valid outcome. Do not require a specific mechanism, emotion label, scripted utterance, or every suggested control in every exploratory experiment.

When an external model acts as an organ (sensory features, associative suggestions, expression, motor translation or bounded execution), report the actual information/control boundary and causal provenance. Separate native initiation and intended content from organ inference, environmental truth and evaluation. An LLM's prompted response to a camera event, an externally scheduled decoder, or a teacher that supplies the answer does not establish the desired internally developed content. Record what is measured versus inferred; no subjective feeling claim. Retain authorization and safety boundaries for any real-world actuation. See [VISION.md](VISION.md) and [AGENTS.md](AGENTS.md).

## Small-Git / large-local policy (mandatory)

**Git includes:** human-written source, tests, configurations, prompts, reviewed documentation, tiny reproducibility metadata, aggregate metrics and small plots when useful. Default limits: individual data/report artifacts <= 1 MiB, per-run checked-in evidence <= 5 MiB. Above those limits: do not commit; summarize and reference locally or in opt-in external archival storage. A human may explicitly approve rare exceptions.

**Git excludes:** model/checkpoint weights (*.pt, *.pth, *.ckpt, *.safetensors, *.onnx, *.npz), tensor dumps, generated datasets, full stdout/stderr logs, recordings/videos, profiler traces, caches, build products, virtual environments, and large binary figures. Add per-experiment `.gitignore` and run a pre-commit size/diff check. Avoid Git LFS by default; a large artifact has no automatic scientific value.

**Recreation first:** generated data uses committed generation code+seed+config+version; pretrained data/models require exact source/version/license/hash (do not commit weights). If an essential unrecoverable artifact exists, report its limitations and optional external checksum/location, never claim full reproducibility without access.

**Run locally:** write bulk artifacts outside repo (default `$SC_ARTIFACT_ROOT/EXP-####/<run-id>/`, falling back to a user-chosen path outside repo). Reports include artifact manifest of filename, purpose, byte count, SHA-256 and whether retained/deleted. A cleaned-up bulky artifact is marked **not archived**, not falsely claimed available. Small metrics may be checked into `runs/<run-id>/metrics.json`. Never put private files, API keys, proprietary research or personal data in a public PR.

## Target machines (discovery, not assumptions)

- Apple Silicon MacBook Pro M4 Pro, ~48 GB unified RAM: prefer locally validated MLX or PyTorch/MPS for training if supported. Capture device actual discovery; CPU fallback.
- Always-on Linux mini PC ~16 GB RAM shared with integrated GPU: prefer PyTorch CPU for guaranteed simple correctness; use Vulkan only with experimentally verified framework backend and measured support, never assume a PyTorch Vulkan training backend works. Stay below available memory; recommend short smoke then bounded overnight run.
- Both: choose a common mathematical definition and data splits. Record numerical differences and unsupported operations. Hardware-specific optimizations must not silently change the tested algorithm.

## Local handoff

```text
Read EXPERIMENTATION.md and execute experiments/EXP-####-slug/PROMPT.md
from the named GitHub branch. Preserve SPEC.md and all falsification controls,
discover this machine's accelerator, implement and smoke-test, run within
manifest resource limits, commit code and compact evidence, write REPORT.md,
and open a PR to main. Never merge; never upload large artifacts.
```

If a long run terminates early, record partial metrics, reason and whether checkpoint resume is possible. Do not fabricate missing metrics. A PR can be **ready for design review** without any runs and should say so.


## Vision alignment for newly proposed experiments (2026-10-24)

Before designing a new executable EXP, read [VISION.md](VISION.md), [THEORY.md](THEORY.md), [FOUNDATIONS.md](FOUNDATIONS.md) and [ATLAS.md](ATLAS.md). A task benchmark, explicit-symbol world, neural-activity plot or simulation-scale result is only an **instrument**. State which uncertainty about *persistent, self-initiated, nonlinguistic meaning, branching hypotheses, revisable temporal belief, significance-steered attention, active information seeking or lifelong adaptation* the proposed test can constrain. Include honest simpler baseline(s), a way to detect semantic inference by the measurement decoder itself, and a stopping criterion. The candidate mechanism need not encompass the full vision, but every proposed claim must say what it does **not** test. Do not retroactively reinterpret earlier EXP results or turn the unmerged EXP-0006 design into an approved architecture.

## Inherited-semantic-prior safeguards (2026-10-30)

When proposing the semantic inheritance branch in [THEORY.md](THEORY.md), separate **candidate generation** from independent observation, evaluator truth, uncertain learned belief and learned functional modulation. Frozen-LLM text, embedding features and adapter outputs are not oracle labels. Predeclare manipulated prior quality (correct; wrong but usefully exploratory; confidently false; unrelated), teacher query budget and sampling budget, prior/teacher access to held-out ground truth, grounding evidence, and the exact point at which student states can revise a suggestion.

Compare scratch learning, teacher-only consultation, shuffled/random/capacity-matched representations, baseline retrieval, ordinary recurrent or explicit belief models, and (when relevant) teacher removal/model swap and distillation-only evaluation. Measure acquired novel relations, counterevidence update, belief calibration, bias toward offered hypotheses, false associations and computational cost. Test *semantic description of feelings* separately from *causal modulation of actual student dynamics*. Neither decodability nor adaptation alone proves feeling, consciousness, or a new general learning substrate.

## Retrieval / agentic baseline design checks (2026-12-02)

For the E12 extension in [ATLAS.md](ATLAS.md), preregister passive, state-dependent and reciprocal-retrieval conditions with *equal access* to cue data, memory capacity, elapsed time and compute. Independently manipulate (1) partial cue overlap, (2) retrieval outcome or stored episode, (3) modulatory/context state, and (4) feedback/learning gates. Measure not just immediate recall but downstream retrieval, predictions, behavior, retention, calibration, false completion and cost. Include context-conditioned similarity retrieval, memory/RAG + learned controller, associative memory, ordinary recurrent/SSM models and explicit event-driven agents as strong baselines. Report cases where a simpler system captures the effect.

A purported new latent-influence mechanism must have observable counterfactual dependence: an intermediate-state ablation or transplant, matched/sham control, fixed external events/explicit messages and nontrivial downstream effect. A readable retrospective chain, a successful RAG answer, or a continuously looping task manager alone does not demonstrate the candidate theory. Do not promote this alignment to an authorized experiment or alter earlier findings.

## Candidate-theory experimental safeguards (2026-10-30)

The new [THEORY.md](THEORY.md) is **not** an experiment specification. If evaluating parallel/convergent prediction, heterogeneous tempo, retrospective attribution, modulation or dormant-memory reactivation, preregister:
- **What the variable means:** distinguish actual predictive function from generic state transition, serial textual outputs from high-dimensional internal computation, and concurrent semantic activity from asynchronous/hardware scheduling.
- **The memory source:** active state, temporary residual trace, durable learned parameter, episodic store or external retrieval. Include no-idle-compute, memory-only and time-feature shortcut controls.
- **The modulator route:** sensory, internal/homeostatic, predicted consequences, history-dependent, fixed or learned; test individual route removal, shuffled gain, delayed feedback and return to baseline. Measure false alarms, over-suppression, reactivation and rumination, not only task accuracy.
- **The causal account:** distinguish an explanatory chain inferred by an interpreter/LLM from actual influential latent states. Intervene on single and joint contributing histories, replace with matched/sham state, and repeat with the exact same observations, elapsed time and compute.
- **The external oracle:** observed events, true environment state, learner beliefs, imagined/counterfactual continuations, and model text must have distinct provenance. Prevent semantic labels and hidden world truth leaking through stimulus generation or evaluation code.
- **Competitive baselines:** include (as appropriate) finite-state controllers, indexed/episodic memory, time-aware GRU/SSM, generative world models, Bayesian/probabilistic models, fixed schedulers, existing codelet/priority systems, and equal-resource retrained ablations.
- **Reportable outcomes:** causal usefulness and retained generalization, calibration of alternative hypotheses, cost/latency/resource use, failure rates and credible null outcomes. Never infer artificial consciousness or proven human-style cognition.

Prioritize small tests of **delayed joint influence and long-dormant cue reactivation** before multi-component architectures. Add heterogeneous time and multimodal modulation only as separately falsifiable factors. Experimental identifiers, designs, seeds and runtime are still subject to normal approval/review; earlier E/EXP reports are immutable historical evidence and must not be upgraded retroactively.

## Microscopic checks vs. scale-dependent emergence (2026-12-03)

Distinguish **Track A (microscopic mechanistic validation)**—where local stability, conservation, credit assignment, and causal-intervention invariants are decisively falsified at small scale—from **Track B (collective/developmental longitudinal exploration)**—where transitions may depend on population size, connectivity, or cumulative interaction duration. Never extrapolate a small/short null into universal impossibility without stating its exact $(N, D, E, T)$ conditions; report zero-transition longitudinal runs as **right-censored** with exact upper bounds (e.g., Clopper-Pearson / Kaplan-Meier) across independent root seeds (forks of one checkpoint are correlated trajectories, not independent seeds). Conversely, never invoke scale alone to excuse broken local mechanics or uncalibrated telemetry.

## Objective-driven campaigns and stage exit gates (December 2026)

For new scientific campaigns, [ROADMAP.md](ROADMAP.md) is a required alignment reference. Campaigns may contain multiple rolling discovery/validation epochs with separate prospective freezes; finishing a suite is a checkpoint rather than a stop criterion. Preserve old frozen protocols and evidence; define new measurable floors prospectively for each promoted claim. Keep validation targeted to practical capability advances. State gate readiness and remaining blockers, not merely prior-metric improvement. Approved campaign-specific resource limits govern execution; an absolute campaign deadline must cap every subprocess and descendant, with admission based on remaining runtime and reserved closeout. Never treat a per-job timeout as compliance with the overall deadline. See AGENTS.md for partnership and practical alignment.


## Dataset and derived-feature reproduction contract (2026-12-07)

For every new dataset, sensory world, generated curriculum, latent cache, or train/evaluation split used in a scientific claim, commit a small machine-readable recipe under the experiment's `configs/datasets/` (or an equivalently indexed versioned path). Reference its stable ID and content hash from the run manifest. Record at generation time, not from memory at closeout:

- Exact generator source commit/path, invocation, resolved parameters (including defaults), all RNG seeds and algorithms/stream derivations, ordering, sample counts, class/role definitions, world/relation construction, noise/augmentation, and deterministic train/validation/test membership or its generation rule. Distinguish dataset-generation seeds from optimizer, model initialization, evaluation and sampling seeds.
- Source dataset version, retrieval location, license and digest; for model-derived features record exact model/tokenizer/processor IDs and immutable revisions, weight hashes if available, preprocessing, precision, backend, framework/library versions, feature layer/pooling, normalization/whitening fit split, and output layout/dtype/endianness. Include every upstream cache recipe in the dependency chain, not just the final filename.
- Exact actual command and runtime environment, resulting file sizes and SHA-256, record count/order and split statistics, and whether bytes are retained, regenerable or unavailable. For generated LLM curricula save compact validated episode specifications or generation outputs with prompt/model/revision/sampling configuration; a seed alone does not guarantee identical API generation.
- Provide a portable regeneration command or script, with explicit input/output paths, no private machine assumptions, and a fail-closed check for required input/cache identity. Never silently substitute synthetic data for a requested encoded dataset. If a backend is not bitwise deterministic, specify a numerical comparison method and tolerance prospectively; distinguish exact artifact reconstruction from statistical reproduction.
- Keep bulk data/checkpoints outside Git per existing policy. Commit small recipes, hashes, split metadata, dependency locks or version captures and regeneration scripts. Where regeneration cannot recover essential bytes, record the limitation and optional licensed content-addressed archive; do not fabricate missing seeds, versions, hashes or provenance.

At each campaign closeout, account for every dataset/cache used in claimed results and test at least one applicable regeneration/smoke path when practical. Historical recovery may use original logs and generator metadata, but mark inferred defaults and unknown fields explicitly. Do not modify frozen raw evidence or specifications to retrofit provenance; attach a dated reproducibility addendum. Independent reproduction is not claimed until someone actually reruns the relevant computation. This contract complements the existing small-Git policy and does not authorize additional compute or extend any campaign deadline.
