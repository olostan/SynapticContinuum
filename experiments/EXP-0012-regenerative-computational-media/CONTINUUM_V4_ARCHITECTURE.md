# Continuum v4 — a developmental, asynchronous causal medium

**Gen-2 addendum (2026-12-23, V4 Campaign 02 `#101`):** `feat/v4-dev-campaign-02` introduces `V4_ABI_VERSION=2` and checkpoint format `V4C2` (`schema_version=3`, explicitly rejecting `V4C1`/`V4CK` with no legacy migration adapter during the formative era; future days-long individuals will require durable migration/compatibility). Gen-2 adds composable `TaggedRef`/`RelationStore` (including relation-to-relation links), nested `ScopeStore` (depth ≤ 8, zero hardcoded `DEPICTED => false`), multi-domain/multiscale `TemporalRef`, credit-deduped `EpistemicRevisionStore`, pre-shortlist `RELATION_REF`/`REVISION_TARGET` routes into 704D `F2` (`12×56 + 32`), scope-safe `P1`, and deferred `Microscope` JSONL v3 linkage. See [CAMPAIGN_02_ARCHITECTURE.md](../../v4/docs/CAMPAIGN_02_ARCHITECTURE.md), [CAMPAIGN_02_REPORT.md](../../v4/docs/CAMPAIGN_02_REPORT.md), and [I51](../../ideas/contextual-applicability-and-retrospective-reinterpretation.md). *(Relocation notice, 2026-12-24: `src/continuum_v4/` moved to repository-root [`v4/`](../../v4/).)*

**Design review draft · 2026-12-18 · ACC/HEC · no implementation or experiment authorization**

This is the proposed consolidated architecture following the owner/PI interview in [#88](https://github.com/olostan/SynapticContinuum/issues/88) through D94, including Carbon's final [re-review](https://github.com/olostan/SynapticContinuum/pull/89#issuecomment-7858829725), the owner's GPU-native day-zero and goal clarifications, and constructive integration of the independent adversarial reviews ([review 1](https://github.com/olostan/SynapticContinuum/pull/89#issuecomment-7854853546), [Carbon](https://github.com/olostan/SynapticContinuum/pull/89#issuecomment-7855811580), [D89 response](https://github.com/olostan/SynapticContinuum/pull/89#issuecomment-7855300505), [D92 response](https://github.com/olostan/SynapticContinuum/pull/89#issuecomment-7856174950)). It is a design package, not an SO-20 charter, implementation, performance report, or claim of cognition. A decision ledger documents why; this package documents how the pieces compose. Preserve SO-19 v3s and all accepted/frozen results. Do not rewrite v3s in place. The owner should review and approve this package before any build assignment; a separate authorization is required for experiments/live individuals. For conflict with historical prospective directions, this draft explicitly proposes changes; existing accepted evidence and operating constraints remain intact.

## 1. What we are building, and why

**North star — develop a persistent, experientially grounded medium that can originate and develop its own context-dependent activity, rather than optimize a system for answering requests or obtaining externally defined useful outputs.** This meaning must govern all subordinate design decisions and experimental interpretations (owner clarification [D90](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7855353902); consistent with [repository vision](../../VISION.md)). The aim is many interacting temporally situated possibilities that arise, change, recur, and influence one another, including when there is no external stimulus. Experience and acquired organization should change the way the individual thinks; its ongoing activity should in turn be capable of changing its context, learned organization, dispositions, choices and interactions.

The intended long-view capabilities are complementary, not scalar objectives:

- **Endogenous continuation and reflection:** originate, revisit, combine and revise possibilities without a fresh request; remain quiet when appropriate. Native activity may affect later transient or durable organization, or leave no measurable effect. No one thought must justify itself to a judge.
- **Predictive understanding and imagination:** acquire context-sensitive expectations from experience and generalize, while also considering unlikely, novel, contradictory and counterfactual possibilities. A possible future is not necessarily believed, selected, or desired. Creative association is not random geometric distance, nor is every valid thought an environmental forecast.
- **Native initiative and choice:** select, decline, suspend, resume, explore or act among possibilities based on actual native history, learned dispositions and modulation, including forming preferences about future internal/external consequences. This is functional choice, not a claim of metaphysical free will. Do not overwrite empirical likelihood with preference.
- **Revisable acquired understanding:** use fallible observations/inquiry and internal activity to develop reusable relations, change what matters and what is retrieved, and tolerate contradiction and mistakes. The individual's development is a path, not a fixed external syllabus of correct answers.
- **Spontaneous interaction and expression:** sometimes originate inquiry, communication or authorized influence on the environment; sometimes decline. It may later convey something it was considering, not merely reply to a prompt. Organs can mediate intelligent perception, knowledge access and expression without originating the native agenda. Language is an optional external interface, not a native cognitive contract.
- **Adaptive internal dispositions:** reciprocal modulation influences thought, recall, exploration, plasticity, initiative and resource opportunity, and is influenced by activity and experience. Seed functional couplings and allow acquired context-sensitive dispositions to develop; human names such as curiosity, boredom or joy are analogies, not hardcoded classes or evidence of subjective emotion.

**What we are not building:** an LLM competitor, a question-answering service, a task/reward optimizer, a prompt-driven agent, a word graph, a fixed emotional script, a graph whose stability is the scientific endpoint, or a stochastic process run for billions of transitions hoping meaningful activity appears. A reactive perception/control policy, higher prediction accuracy, fluent unsolicited text, better throughput, activity longevity, and larger memory can each be useful engineering or scientific evidence; none is sufficient or a universal objective. An individual may develop an incorrect assumption, explore with no externally assessable result, decline to act or communicate, or change its preferences. It must be able to revise, not be infallible.

**Architectural goal versus research question:** design the *capability* for ongoing internally initiated, interacting native histories, situated experiential learning, alternative futures, native selection and bidirectional organ exchange from the foundation. Investigate *how* different lawful mechanisms acquire these capabilities in practice and what their limits are. We need not wait for all mature capacities to emerge before implementing the foundation; we also do not assert that cognition, subjective feelings, autonomous understanding or the desired developmental effects have already been demonstrated. Our environment and measurements are scientific instruments, not a centralized cognitive executive or universal fitness function.

The developmental loop is therefore the foundation, not an optional future layer:

1. **Experience** enters as situated native representations. A report is evidence of having received that report, not unquestionable reality.
2. **Memory and context** make relevant past occurrences and conditional relations available to current activity. Ordered history, time, provenance and actual contributors matter.
3. **Prediction** produces continuous possible directions/outcomes, not node IDs or words. Native selection can explore an unlikely future without believing it.
4. **Activity** generates new imagined occurrences; some continue, branch, slow, park, recall or originate an organ request/action. No external executive decides every thought.
5. **Evidence and learning**, asynchronously, compare a precommitted forecast to subsequent relevant experience, acquire reusable conditional transformations and adjust future context, source reliability and law influence. Imagination alone cannot validate a world prediction. Actual internal occurrences, recall, associative participation and actual self-state can also change future context/temporary priming/selection and nominate reusable relationships, without empirical forecast improvement. Native activity can contribute to acquired representational features and optional inquiry/expression; evaluation of these is scoped, not a universal reward.
6. **Representational development and modulation** can acquire versioned context state/features alongside a defeasible pretrained content geometry. Shared modulation influences what is explored, recalled and learned as well as relative computational opportunity; experiences and actual activity in turn affect modulation.
7. **Lifetime maintenance** retains useful organization, forgets boundedly, persists recoverable acquired state and allows the individual to continue, without globally pausing for perfect synchrony.

No component is justified solely because it is biologically inspired or computationally attractive. Each supports a link in this loop. Grounded prediction is an essential early developmental instrument: it gives the individual an opportunity to acquire and correct expectations rather than just traverse attractive geometry. Its validation is limited to the relevant empirical claims. The objective is not to maximize predictive score, eliminate unsupported imagination, or require each trajectory to improve learning. Causal significance can include a transient changed recall, novel coherent alternative, decision, self-modulatory change, later inquiry or expression as well as durable knowledge. Evaluation is sampled and plural, not a mandatory per-thought verdict. A healthy dynamic graph alone is not the goal.

## 2. Nonnegotiable principles versus initial candidates

**Normative direction (owner agreed):**
- First-class immutable causal activations, real elapsed lifetime time (including downtime), ordered trajectories; branch-local age independent of parent history. Separate acquisition/represented time, no global native tick.
- Native geometry is not linguistic ontology. A pretrained embedding is a useful prior, not truth and not forever binding. Model version/profile and optional retained source anchors support tested migration. No compulsory centroid destination, word/token conversion or external LLM.
- Rendezvous points are derived, evolving indexes for retrieving earlier occurrences/windows, never thoughts or their meaning. Acquired native contextual state, associations, features and shared transforms can develop independently from the index; the content geometry is not the whole cognitive state. Versioned optional priming/representation, explicit durable associative bridges and scoped acquired dispositions, and alternative law families preserve old occurrences. Associations are discovered before contextual shortlist selection when warranted and never change an old activation's coordinate or epistemic role. Reverse indexing can lag, overlap or omit; never modify old coordinates or confine propagation to spatial regions.
- Eventual **interaction without required consistency**. Stale/partial optional context and occasional semantic mistakes/loss are ordinary. No universal CPU reconciliation, exact replay, global barrier, manufactured evidence, unsafe memory alias or hidden fallback.
- Prediction, imaginative continuation/selection, grounded observation and physical execution are distinct roles. Hypotheses, including mistaken ones, can be useful; support/uncertainty/priority differ. Retrospective revision is new evidence/activity, not rewriting the past.
- **GPU-native from day zero, CPU-capable and hardware-adaptive.** Batch-oriented contracts, data isolation, asynchronous independent processes, resident device data, coalesced access and compatible law/shape scheduling are architectural foundations, not a later port. CUDA and Metal execute actual native mathematics in S0; S1 integrates the same developmental loop on GPU. CPU owns irregular orchestration/services, useful sparse execution and a small batch-shaped correctness/fallback backend; it is not the authoritative CPU-shaped architecture. No mandatory per-activation host intervention, global sync, full scans/copies or observation overhead. No arbitrary required transition speed or forced GPU work.
- Configurable heterogeneous laws, compact versioned profiles, gradual influence, mechanism pluralism and reversible choices. Stateless/one-step comparisons may shadow at zero influence; multi-step stateful comparisons use isolated lineage forks (not competing updates to one individual's state). One shared asynchronous organism modulation field initially, contextual response, no artificial energy/HP or hardcoded emotions. Modulation affects cognitive allocation but never disables integrity obligations.
- A developmental environment and independent evaluation exist early. Zero developed state is not zero priors. Native initiative is supported by acquired contextual laws, not random Sahara-desert emergence or LLM orchestration. Organs can be intelligent, stateful, bidirectional and fallible. Origin of externally supplied and native-generated information always matters.
- Silent propagation, recall, learning and contemplation can be meaningful; quiet is also lawful. No fake stimulus, forced energy or activity floor. No promise of perpetual activity or of subjective feelings. **No universal cognitive utility, truth, novelty, prediction-error or activity objective:** each law and scientific metric has a declared scope. Predictions can be grounded without requiring every imagined thought to earn evidence, reward, a durable write or an observable output.
- Selective memory and asynchronous recoverable persistence with explicit storage/write budgets. Volatile tails may be lost; no guarantee of perfect global latest-state recovery.

**Initial executable candidates:** the supporting documents deliberately select versioned v0 defaults to make an eventual first slice implementable. These are PI proposals for owner review, not scientifically validated laws or ABI constraints. A candidate may be replaced, compared or rejected. In particular dimensionality, feature map, context counts, model-bank limits, allocation weights, exploration, retention thresholds and physical backend layouts are not owner-selected constants.

## 3. Conceptual map and responsibility boundaries

```mermaid
flowchart TD
    W[Independent experiential world] <--> O[Intelligent organs]
    O -->|situated packets| I[Native ingress]
    I --> H[Immutable occurrences and episode groups]
    H --> C[Context construction]
    H -->|best effort visit/window descriptors| R[Adaptive retrieval indexes]
    R --> C
    B[Selected episodic and acquired memory] --> C
    E[Evidence views] --> C
    M[Shared modulation snapshot] --> C
    L[Versioned law and transform views] --> C
    C --> P[Continuous predictive candidates]
    P --> S[Native continuation and action selection]
    S -->|imagined occurrences and new branches| H
    S -->|inquiry/action intent| O
    P -->|sampled precommitted forecast| V[Asynchronous evidence matcher]
    I -->|later received evidence| V
    V --> E
    V --> A[Learning and consolidation]
    H --> A
    A --> B
    A --> L
    S -->|optional actual internal cues or nominations| J[Associative and representational development]
    H -. actual role-tagged history .-> J
    J -->|priming or acquired context features| C
    J -. candidate learned distinctions .-> A
    H -->|sampled activity| M
    E -->|bounded feedback| M
    M --> Q[Resource admission and scheduling]
    Q -. allocates opportunity .-> C
    Q -. allocates opportunity .-> A
    Q -. allocates opportunity .-> R
    S -. weak contextual hints .-> O
    X[Laboratory observer] -->|withheld outcomes| Z[Isolated scientific scoring]
    P -. sampled declared commitments .-> Z
    I -. sampled received evidence .-> Z
```

Arrows are data dependencies and feedback, **not a synchronous pipeline**. The laboratory observer's privileged state goes to **isolated scientific scoring (Z)**, never to native matcher V, ingress or learning; only independently declared public observation channels provide native experience. An explicitly authorized teacher intervention is distinct, never hidden. See [development contract §2](v4-design/02-DEVELOPMENT-ORGANS.md). A single process may implement several lanes; an arrow does not require IPC, a separate thread, microservice or kernel.

| Logical responsibility | Why necessary | Reads | Publishes | If unavailable |
|---|---|---|---|---|
| Ingress | Experiences and provenance anchor learning | Organ packets, space registry | Observations/groups/cue descriptors | Native activity can continue |
| Occurrence store | History independent of index or executable head | Committed records | Immutable blocks | Admit less work or explicit retirement; never forge a record |
| Context and retrieval | Current point alone is insufficient | Own suffix, retained windows, optional index/evidence/group/model views | Bounded prepared contexts | Own context/available memory, abstain if insufficient |
| Predictor | Generate continuous candidate relations | Prepared context, compatible law/model | Candidate vectors/horizons/support | No confident forecast allowed |
| Continuation selector | Distinguish plausible future from what to pursue | Candidates, contextual disposition, modulation | Occurrences, branches, eligible/waiting heads, intent | Park/abstain is legitimate |
| Evidence matcher | Ground forecast without blocking it | Commitments, subsequent situated observations | Immutable evidence and derived assessments | Forecast remains unknown |
| Associative/representational development | Let actual thought change later access, features or choice without requiring world reward | Actual role-tagged histories, optional native nominations and valid evidence | Bounded priming/cues, acquired state/key versions, optional candidates | No trace/h/profile fallback; no invented meaning |
| Learner/consolidator | Develop reusable generalization, not only copy memory | Retained independent pairs, context/history/evidence | Candidate/accepted model snapshots, summaries | Episodic fallback, no claim acquired competence |
| Rendezvous/index | Efficient retrieval of nearby historical coordinates and ordered windows | Sampled occurrences, current index | Asynchronous derived postings/centers | Raw bounded fallback, missed associations allowed |
| Modulation | Reciprocal dynamic dispositions | Sampled activity/evidence/self-state | Bounded shared field | Last compatible snapshot or configured initial field |
| Organ adapter | Intelligent perception, inquiry, action | Typed reports, intentions, weak hints | Experience, response/receipt | Other work continues; wait may expire |
| Runtime/persistence | Protect finite physical resources and recoverable state | Queues, published blocks, version registry | Resource opportunity, durable manifests | Explicit bounded degradation, not semantic arbitration |

**Core versus Vivarium:** native mechanisms own the individual's state, initiative and learned change. Vivarium's existing laboratory supervisor handles lifecycle, leases, observation, scientific interventions and comparisons; its separate environment capability produces experiences and observable consequences. These may run together but are distinct authority domains. The world may know hidden truth for evaluation; the individual knows only supplied experience. No observer writes cognitive decisions implicitly. An imposed modulation/law intervention is named/logged as such.

## 4. Identity and state distinctions

| State | Authoritative meaning | Lifetime/ownership |
|---|---|---|
| Activation | Immutable occurrence with native coordinate, actual parent/lineage, time and source role | Producer-published; retained or deliberately forgotten |
| Trajectory | Causal lineage with optional live continuations | Logical identity distinct from physical work |
| Frontier | Mutable owned continuation descriptor referencing a committed head | Runtime-owned, eligible/delayed/parked/waiting/retired |
| Candidate forecast | Possible native vector and target/horizon; not occurrence unless selected | Ephemeral by default; sampled committed predictions protected |
| Evidence | New report/assessment of a specific prior commitment or contextual observation | Append-only, later derived weights are mutable |
| Acquired context state / sparse trace | Versioned derived native state, optional contextual facilitation/relationship | Independent owner publishes, historical refs unchanged; safely absent |
| Rendezvous point | Mutable index center and derived references to occurrences/windows | Independent index owner; never authoritative old coordinates |
| Acquired transform | Reusable conditional operator with applicability, provenance and version | Learner publishes, consumers snapshot |
| Modulation | Shared versioned state + context sensitivity | Modulation owner, asynchronous reads |
| Physical compartment | Work/data placement and ownership | Runtime policy, never semantic region |

The [native model](v4-design/01-NATIVE-MODEL.md) fixes the logical contract and initial math; the [development and organ design](v4-design/02-DEVELOPMENT-ORGANS.md) closes the experience/evidence/action loop; the [runtime and lifetime design](v4-design/03-RUNTIME-LIFETIME.md) describes ownership, locality, resource sharing, retention and recovery; the [integration and validation guide](v4-design/04-INTEGRATION-VALIDATION.md) walks through complete lifecycles and defines research/implementation acceptance.

## 5. Preservation, deliberate departures, and why

Use [v3s semantic foundation](CONTINUUM_V3_SEMANTIC_FOUNDATION.md), its contract, fixtures and acceptance tests as references. Preserve exact logical identity/no slot alias, native learned semantic geometry with registered bridges, first-class timed coordinates and references, causal own/other/cold history sensitivity and shuffle controls, genuine multi-parent convergence, optional retrospective branching, rare/pending preservation, continuous direction before optional association, real law influence, coherent recoverable continuation and unforced silence. Repeat tests of the **function** using v4 contracts. V3s predicted in 32D and reranked in 256D; that is not a full 256D forecast. The 256D v4 candidate is new and unverified.

Do not preserve v3s tile-as-execution ontology, inline node back-index update, hot arena scans/locks, kernel shape, exact deterministic replay, or singleton prediction grounding bit just because they were tested. Earlier v3 prototype transition counters are not semantically equivalent to v3s useful predictions. No numeric speedup or acquired competence is implied here. V3s import/migration is separate from v4 design; frozen checkpoint formats remain intact. Prefer a clean v4 namespace and small reusable proven helpers when compatible, not a mechanical port.

## 6. Design review policy

Read the supporting documents in order, then the walkthrough and traceability table. The initial profile and interfaces should be reviewed together, not independently approved features. A change to identity, time, evidence, geometry, retention or law compatibility must update every consuming contract. Prefer two-way-door alternatives, benchmark equivalent useful semantics, and keep decision rationale in #88. Files should remain small maintainable modules; for future handwritten implementation target ~600 LOC per file as owner requested, with justified exceptions (generated code, device compilation constraints) and explicit review rather than arbitrary splits. Version schema and mechanism dependencies; validate on launch/restore/profile activation, not every transition. Stable logical contracts make individual laws replaceable: map compatible state and outputs, install at zero influence with isolating shadow scratch for one-step comparisons, use isolated Vivarium lineage branches for multiphase stateful evaluation, then activate gradually or choose among law families, stop admissions and drain/explicitly abandon allowed work when disabling, release only when references/leases allow; preserve acquired history and protected obligations. Incompatible migrations fork or explicitly convert state. Optional laws may be absent; required law family has declared compatible baseline or configuration rejection. These are two-way doors for mechanisms, not a promise every learned consequence or external effect can be reversed.

Review status: **final integrated design candidate, awaiting owner approval.** Carbon's independent re-review at `bb96067` found no fundamental architectural blockers; its five bounded seams C1–C5 are addressed in these contracts, alongside D94's day-zero GPU requirement. D89/D92/D93 and D94 are incorporated with scoped candidate defaults and alternatives, not frozen scientific mechanisms. Pre-code integrity and compatibility contracts are required; the numerical and cognitive policy variants remain open for Vivarium. The largest deliberate uncertainties are whether selected embedding geometry preserves usable temporal relations, which contextual/prediction laws lead to meaningful transfer and quiet continuation, how best to train inquiry/selection, and how to achieve efficient actual device execution. The design enables those inquiries; it does not answer them in advance. Implementation-ready means explicit semantics, a runnable GPU-native reference configuration with a CPU fallback/oracle, bounded resources and discriminating tests, not resolution of scientific questions. No experiments, code changes or merge authorized by this draft.
