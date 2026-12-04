# Execution strategy and handoff

## Roles and release

Owner sets vision and compute authorization. PI owns scientific design, evaluates evidence, posts PR reviews and may amend charter. AG executor is autonomous within released budget, challenges assumptions, records decisions, implements and runs tests. Do not wait for routine approvals within released scope. Stop for material scientific integrity issue, unsafe resource pressure or scope/budget change. Independent reviewer only for consequential design/final evidence; no swarm requirement for routine checks. No merge without owner/PI authorization for EXP10. EXP9 closeout independent.

## WP sequence

| WP | Goal | Proposed scope |
|---|---|---|
| WP01-A | A0/A1 actual model mechanistic instrumentation and a single relation family | First, staged bounded CPU/MLX pilot; design, positive/negative controls, teacher competence, real intervention, report |
| WP02-B | B0/B1 local law and phase explorer foundations | Separate code/design; small short trials; no overnight, map saturation vs selective propagation |
| WP03-A | A2 transfer + one conditional operator experiment | Following A1 results; independent outside-Transformer runtime, matched capacity and bridge controls |
| WP04-B | B2/B3 environmental selection and adaptive exploration | Following B0/B1; bounded short trials, contingent vs matched consequence, no global trainer |
| WP05-A | A3/A4 receptivity/modulation and correction | Can start A3 standalone if A1/A2 negative; separate causal claims |
| WP06-C | Knowledge-seeded field integration and functional retention | Only after evidence of transferable material and a suitable field law; otherwise document missing piece |
| WP07-C | Overlapping regional indirect activation and rhythms | Separate mechanism tests, exact matching reference then sparse; no distributed platform yet |
| Later | Long lifetimes, scaling, distribution | Conditional on scientific evidence and owner authorization; include rare-transition controls |

Track A immediate priority; Track B design can proceed alongside A but heavy compute serial. Numbering is provisional and can be revised by PI based on evidence. No need to finish all A before starting B. A/B independent progress even when other fails.

## First work package, detailed executor contract

Start from current main after EXP9 merge; rebase/cherry-pick EXP10 charter branch if needed, avoid altering historical evidence. Create separate implementation branch/PR. Read SPEC, TRACK_A, TRACK_B, ARCHITECTURE and prior EXP7/9 reports. Propose a focused A0/A1 design: exact model(s) and architecture, teacher task competence, matched minimal pairs, train/dev/confirmation split, intervention locations, control types, metrics, planned runtime and memory. Use one relation family, not an elaborate benchmark. Verify no-op and actual intervention using small model; if model does not demonstrate enough competence or hooks unavailable, document and move to a predeclared alternative. Prefer meaningful effects to merely decodable labels. Plan sample counts and practical effect threshold before confirmation, paired uncertainty and multiple-comparison/selection handling. Measure teacher natural performance. Use local cached models only, no downloads/remote paid compute; actual M5 host inventory authoritative.

Provisional release budget **up to 2 wall hours including analysis**, of which <=90 min compute, only after owner authorizes WP01-A. Start with <=15min instrumentation and profiling; use remaining time for focused intervention and held-out validation. If an interesting candidate warrants longer run, report evidence and proposed extension, do not silently extend. No full field simulation or expensive multi-model sweep in first WP. Negative result acceptable; useful instrumentation and reproducible causal test is deliverable. If A1 candidate weak, do not force A2 success. A concise design review checkpoint is preferred before expensive execution, but trivial hook verification within released budget need not wait. All public claims bounded by evidence.

## Common reproducibility and resource protocol

Before launch freeze code hash, artifact schema, model identity and exact splits, controls, random seeds, definitions and planned gates, wall cap and clean tree. Separate discovery and confirmation. Log actual exposure, CPU/GPU utilization, memory footprint/Metal allocated bytes, thermal/pressure, observer and checkpoint overhead where relevant. Use canonical ARC build if reusing Metal; no unbounded buffer growth; resource/finite checks. One heavy workload at a time on M5; preserve external raw artifacts with path, hashes, manifests, compact results and executable reproduction instructions. Bounded process watchdog and fail-closed errors; distinguish numerical/administrative stops vs scientific negative. No manufactured success. Never rerun a failed experiment only to select better seeds. Do not change a fixed law during live trial. Independent seeds/scenarios vs repeated fitting seeds explicit. Record counterfactual control alignment and missing evidence.

## Report and decision

Each work package produces hypothesis table, method/version/provenance, exact denominators/metrics and confidence/limitations, positive and negative evidence, interpretation vs alternatives, next smallest discriminating experiment. Report clear nontechnical summary on PR: what happened, what changed relative to control, what remains unknown. Include representative raw examples, compact machine-readable records, external artifact digests. Preserve all unsuccessful configurations. Update FINDINGS with evidence links; not rewrite old findings. Report READY FOR SCIENTIFIC REVIEW; PI reviews one consolidated round for material defects and next decision.

## Short prompt (after charter owner approval)

You are SynapticContinuum experimental executor. Read EXP-0010 README, SPEC, TRACK_A, TRACK_B, ARCHITECTURE, EXECUTION and manifest. Prepare WP01-A as specified, starting with real model internals and causal controls rather than another behavioral distillation or random field. Challenge assumptions and choose minimal informative methods. Use only cached local models and bounded compute; no concurrent heavy workload. Prepare a focused design and bounded instrumentation, commit in new PR and report READY FOR WP01-A DESIGN REVIEW. Do not merge, launch long campaigns or implement later WPs. If owner explicitly releases the WP01-A compute slot after design review, execute autonomously within its approved cap, preserving positive and negative evidence and report READY FOR SCIENTIFIC REVIEW.
