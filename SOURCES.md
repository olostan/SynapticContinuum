# Annotated Research Sources and Novelty Map

**Owner/PI revision, 2026-12-14 — the morphogenetic, heterogeneous era.** The revised north star and governing research direction below take precedence over older *prospective* architecture choices and campaign suggestions. Earlier evidence, hypotheses and accepted campaign charters remain historically scoped and immutable. SO-18 (#82, PR #84) and SO-19 (#85, PR #86) have since completed; #83 was withdrawn. See [CURRENT_STATE.md](CURRENT_STATE.md) for current V4 state. See [VISION.md](VISION.md), [VIVARIUM.md](VIVARIUM.md), [RESEARCH_METHOD.md](RESEARCH_METHOD.md), and the [transition record](notes/2026-12-14-morphogenetic-era.md).

## Current reading directions (2026-12-14)

See the annotated prior-art discussion in [developmental morphogenesis](ideas/developmental-morphogenesis-and-contextual-consolidation.md). Relevant identifiable starting points: Fritzke, *A Growing Neural Gas Network Learns Topologies* (NIPS 1994 proceedings); Parisi et al., *Lifelong Learning of Spatiotemporal Representations With Dual-Memory Recurrent Self-Organization* (2018, https://arxiv.org/abs/1805.10966); McClelland et al., complementary learning systems (1995, https://pubmed.ncbi.nlm.nih.gov/7624455/); Baldassano et al., event structure (2017, https://pubmed.ncbi.nlm.nih.gov/28772125/); Stokes, activity-silent working memory (2015); Rigotti et al., mixed selectivity (2013); Littman, Sutton and Singh, predictive state representations (2001); Klinzing et al., sleep and memory consolidation (2019). Treat these as reading leads and bounded precedents, not independently reproduced results or evidence of literal dream-driven node merging. Further literature audit belongs to a separately authorized campaign.

---

## Earlier material — retain scoped evidence and compatible principles

**Initial review:** 2026-10-22. All links are to identifiable primary papers, official author pages, or original research posts where possible. This is a curated starting set, not a systematic literature review. A published claim is not equivalent to an independently reproduced result.

## Nearest to our idea

### Continuous Thought Machines (Sakana AI; 2025)
- Paper: https://arxiv.org/abs/2505.05522
- Official explanation: https://sakana.ai/ctm/
- Code: https://github.com/SakanaAI/continuous-thought-machines
- **What it does:** introduces internal neural time, neuron-level history processing, and synchrony-based representations. Reports results across tasks including mazes, classification, and RL.
- **Why we care:** makes temporally unfolding neural activity part of the actual computation, not merely a text-generation metaphor.
- **What it does not establish:** a general-purpose pretrained-LLM retrofit running unbounded, self-organizing activation with an independently triggered speech pathway.
- **Agent question:** How are states initialized, updated, and read out? How does time scale? Does performance increase monotonically with extra updates?

### Training-Free Looped Transformers (Chen et al.; 2026)
- Paper: https://arxiv.org/abs/2605.23872
- **What it does:** loops contiguous mid-stack blocks of frozen pretrained Transformers at inference; reports naive looping usually degrades performance, while damped updates can help on selected benchmarks.
- **Why we care:** the closest accessible starting point for reusing trained weights without immediate retraining.
- **Missing relative to our thesis:** still repeated blocks in a prescribed arrangement and finite evaluation; not free-form dynamic region activation or persistent autonomous state.
- **Agent question:** Which looping strategy and normalization is safe under growing step counts? Is a token-free update path actually exposed by the reference code?

### Huginn — Scaling up Test-Time Compute with Latent Reasoning (Geiping et al.; 2025)
- Paper: https://arxiv.org/abs/2502.05171
- Research portal: https://www.recurrentdepth.org/research
- **What it does:** trains a recurrent-depth model that can increase test-time computation by repeating internal blocks; reports significant improvements in selected settings.
- **Why we care:** strong evidence that repeated latent computation is a real model design choice, not just prompting.
- **Missing:** not a completely order-free, asynchronous, persistent region network; significant pretraining effort.

### T²MLR — Temporal Middle-Layer Recurrence (Cai et al.; 2026)
- Paper: https://arxiv.org/abs/2607.15178
- Code: https://github.com/princeton-pli/T2MLR
- **What it does:** sends information from a deeper middle-layer representation of a prior token into an earlier middle-layer representation of the next token using a light gated recurrent pathway; includes pretrained-model retrofit with finetuning.
- **Why we care:** directly relevant to small trainable cross-layer feedback and preserving pretrained weights.
- **Missing:** recurrent mechanism is tied to token positions; differs from free-running no-token latent state.

### LOTUS — Bridging Latent and Explicit Reasoning (Fan et al.; 2026)
- Paper: https://arxiv.org/abs/2606.31779
- Code: https://github.com/yingfan-bot/lotus
- **What it does:** loops latent blocks with parallel supervision, reporting parity with explicit CoT on some math settings and lower thought-phase latency at 3B parameters.
- **Why we care:** a useful bridge between hidden-state looping, training signals, and readout interpretability.
- **Missing:** a finite reasoning phase followed by decoding, not autonomous continuously routed state.
- **Caution:** reported benefits depend on evaluated tasks, model size, and supervision setup; do not assume transfer to persistent cognition.

### Coconut — Chain of Continuous Thought (Hao et al.; 2024/2025)
- Paper: https://arxiv.org/abs/2412.06769
- Code: https://github.com/facebookresearch/coconut
- **What it does:** feeds hidden-state representations back as subsequent inputs rather than decoding intermediate reasoning words; reports benefits on certain reasoning tasks.
- **Why we care:** direct evidence for latent reasoning without intermediate sampled words.
- **Missing:** feedback is organized around a prescribed series of latent steps rather than a fully persistent dynamic activation graph.
- **Counterevidence:** https://arxiv.org/abs/2512.11816 reports limitations and difficulty matching conventional CoT on mathematical reasoning with some latent RL approaches. Avoid one-sided reading.

## Cellular automata, recurrent dynamics, and stability

### Growing Neural Cellular Automata (Mordvintsev et al.; 2020)
- Original interactive article: https://distill.pub/2020/growing-ca/
- **What it does:** trains differentiable local update rules to grow, persist, and regenerate visual patterns.
- **Why we care:** proof of principle that local learned interactions can create durable global structure.
- **Missing:** no evidence of general language understanding or long-horizon abstract reasoning.

### Universal Transformers (Dehghani et al.; 2018)
- Paper: https://arxiv.org/abs/1807.03819
- **What it does:** applies repeated self-attention transformations and adaptive per-position halting to sequences.
- **Why we care:** historical foundation for recurrent-depth computation and adaptive computation.
- **Missing:** not independent evolving neural regions nor unbounded persistent activity.

### Deep Equilibrium Models (Bai et al.; 2019)
- Paper: https://arxiv.org/abs/1909.01377
- Code: https://github.com/locuslab/deq
- **What it does:** models computation through a fixed point of a weight-tied network rather than an explicitly deep stack, allowing implicit gradients.
- **Why we care:** alternative to endlessly unrolling recurrent steps; provides a principled stability-oriented view.
- **Missing:** seeking a fixed point is not autonomous evolving cognition.

### Neural Ordinary Differential Equations (Chen et al.; 2018)
- Paper: https://arxiv.org/abs/1806.07366
- **What it does:** treats hidden state as a learned continuous-time differential system.
- **Why we care:** foundations for variable-time computation and adaptive numerical integration.
- **Missing:** not a pretrained LM reuse method and not a ready-made cognitive architecture.

### Edge of chaos in echo state networks (Gao; 2025)
- Publication: https://www.sciencedirect.com/science/article/pii/S0960077925013463
- **What it does:** analytically characterizes a critical regime in a specific class of continuous-time echo state networks, with empirical diagnostics.
- **Why we care:** tools for probing recurrence stability and local sensitivity.
- **Caution:** does not prove that operation “at the edge of chaos” maximizes intelligence in arbitrary Transformers or cellular automata.

## Memory, representation and alternative explanations

### Titans — Learning to Memorize at Test Time (Behrouz et al.; 2025)
- Paper: https://arxiv.org/abs/2501.00663
- **What it does:** integrates learnable neural memory with attention and test-time memorization.
- **Why we care:** powerful alternative baseline: perhaps memory and state update, rather than uninterrupted neural thought, explain gains.
- **Missing:** not the same proposition as free-running neural activity with language as conditional output.

### Toy Models of Superposition (Elhage et al.; 2022)
- Original research: https://transformer-circuits.pub/2022/toy_model/index.html
- **What it does:** studies distributed representations and superposition of features.
- **Why we care:** cautions against treating raw neurons as semantically separable computational units.
- **Missing:** does not construct a persistent agentic recurrent system.

### Sparse Crosscoders (Lindsey et al.; 2024)
- Original research: https://transformer-circuits.pub/2024/crosscoders/index.html
- **What it does:** investigates features across multiple layers/models.
- **Why we care:** a potential way to think about region-level routing in a learned feature basis.
- **Caution:** interpreting features is not the same as training useful recurrent feature interactions.

## Open research requests for future scouts

1. Survey **asynchronous event-driven neural computation** with learned selection of active modules and compare training schemes.
2. Survey **spiking neural networks and neuromorphic computation** but avoid assuming biological plausibility is essential for task success.
3. Survey **reservoir computing / criticality / attractor memory** and identify measured limits.
4. Survey **adaptive compute allocation**, recurrent-depth scaling failures, and OOD generalization.
5. Survey **latent-state persistent agents** and distinguish actual recurrent hidden vectors from externally stored text/state.
6. Inspect current Apple Silicon inference/training capabilities at the exact library version. Avoid using outdated blog setup instructions as API guarantees.
7. Search specifically for work that combines pretrained-LM latent representations with **neural CA** or **dynamically activated region graphs**; quantify closest overlaps.

## How to extend this bibliography

For each new source, record title, link, authors/year, method, training/inference budget if stated, what it establishes, what it does **not** establish, and which hypothesis or experiment it informs. Prefer the original paper and implementation to secondary summaries. Add contradictory sources rather than only confirming ones.


## Temporal communication, online learning and live feedback — added 2026-10-22

- [Neural Controlled Differential Equations](https://arxiv.org/abs/2005.08926) (2020): models irregularly sampled input driving continuous hidden dynamics. **Not** a persistent general cognitive substrate.
- [Neural Hawkes Process](https://arxiv.org/abs/1612.09328) (2016): event-triggered recurrent intensity modelling; useful for temporal events. **Not** a learned general reasoning system.
- [S4: Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) (2021): compact learnable long-term sequence dynamics; candidate baseline against per-edge delay kernels.
- [Mamba](https://arxiv.org/abs/2312.00752) (2023): selective recurrent state conditioned on incoming data; excellent baseline for streaming inputs, **not** an autonomous self-plastic neural field.
- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037) (2024): full-duplex streaming speech handling; uses tokenized audio rather than the postulated shared activation substrate.
- [Differentiable Plasticity](https://proceedings.mlr.press/v80/miconi18a.html) (2018): trainable plastic connections in recurrent networks; relevant to connection-specific fast-changing state.
- [e-prop: A solution to the learning dilemma for recurrent networks of spiking neurons](https://www.nature.com/articles/s41467-020-17236-y) (2020): local eligibility and learning signals, a precedent for delayed modulation; our simplified trace equations are not the full method.
- [Constitutional AI](https://arxiv.org/abs/2212.08073) (2022): illustrates AI-generated feedback. In SynapticContinuum **the reference LLM is a fallible validator, not a teacher or a target to imitate**.

**New comparison questions:** What changes when timestamps are injected versus when extra neural cycles occur during silence? Can compressed source-traces match per-edge temporal kernels? Is an internally emitted communication command distinguishable from observed delivery? What validated outcome provides learning signals when the LLM validator is uncertain?


## 2026-10-24 — New vision: fluid concepts, motivated exploration and nonlinguistic meaning

These are **existing mechanism and theory precedents**, not papers claiming or proving SynapticContinuum's envisioned persistent open-ended inner process. Read [VISION.md](VISION.md) and [ATLAS.md](ATLAS.md) for the distinctions.

### Hofstadter / Mitchell — Copycat: fluid analogy and stochastic micro-agents
- Original cognitive architecture account (Hofstadter & Mitchell, 1995): https://melaniemitchell.me/PapersContent/HofstadterMitchellCopycat1995.pdf
- Historical MIT technical report (Hofstadter, 1984): https://dspace.mit.edu/entities/publication/f5c71f85-e38a-43f6-8897-8dfbb33dbd85
- **Relevance:** slipnet, workspace, stochastic codelets, dynamic temperature, partial analogy and selective attention. **Limit:** predetermined analogy microdomain and explicit conceptual components; do not claim it demonstrates general nonverbal spontaneous lifelong cognition.

### Bach — MicroPsi/Psi and Pei Wang — NARS
- Joscha Bach, *Principles of Synthetic Intelligence: PSI* (2009): https://doi.org/10.1093/acprof:oso/9780195370676.001.0001
- MIT Media Lab MicroPsi overview: https://www.media.mit.edu/projects/micropsi-an-architecture-for-motivated-cognition/overview/
- Pei Wang, NARS version 4.1 overview: https://aaai.org/papers/01135-AAAI00-204-non-axiomatic-reasoning-system-version-4-1/
- **Relevance:** internal drives, priority, context-sensitive processing, limited computation, uncertainty and autonomous behavior. **Limit:** rich prior art for functional goals; requires honest comparison, not a straw-man rule system.

### Oudeyer & Kaplan — intrinsic motivation and developmental exploration
- *What Is Intrinsic Motivation? A Typology of Computational Approaches* (2007): https://doi.org/10.3389/neuro.12.006.2007
- Oudeyer, Kaplan & Hafner, *Intrinsic Motivation Systems for Autonomous Mental Development* (2007): https://www.pyoudeyer.com/ims.pdf
- **Relevance:** curiosity/learning progress, reducible uncertainty, exploration without constant explicit external goals. **Risk:** seeking unpredictable noise; measuring more events does not prove better self-development.

### Schacter & Addis — constructive memory / past and future
- Schacter, Addis & Buckner, *Remembering the Past to Imagine the Future* (2007): https://doi.org/10.1038/nrn2213
- Computational generative reconstruction and replay (2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC10963272/
- **Relevance:** possible shared machinery for imagining future and reconstructing past; **risk:** imaginative trajectories can distort apparent memories. Do not import human neuroscience as proof of an artificial implementation.

### Gentner and distributed representation
- Gentner, *Structure-mapping* (1983): https://doi.org/10.1016/S0364-0213(83)80009-3
- Rigotti et al., *Mixed selectivity in complex cognitive tasks* (2013): https://www.nature.com/articles/nature12160
- Locatello et al., *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations* (2019): https://proceedings.mlr.press/v97/locatello19a
- **Relevance:** role/relationship transfer without copying irrelevant attributes, distributed coding, and limits on discovering a privileged factorization with no inductive biases.

### Associative retrieval, diverse possibility generation, temporal neural time
- Ramsauer et al., *Hopfield Networks Is All You Need* (2020): https://arxiv.org/abs/2008.02217
- Bengio et al., *GFlowNet Foundations* (2023): https://www.jmlr.org/papers/v24/22-0364.html
- Sakana AI, *Continuous Thought Machines* (2025): https://arxiv.org/abs/2505.05522
- **Relevance:** partial retrieval, probabilistic candidate exploration, time-dependent population dynamics. **Limit:** retrieving or generating many candidates is not necessarily lifelong autonomous, meaningful development.

### Active inference, appraisal, epistemic action
- Review *Active inference as a theory of sentient behavior* (2024): https://doi.org/10.1016/j.biopsycho.2023.108741
- **Relevance:** alternative mathematical coupling of uncertain beliefs, preferred states and epistemic actions. **Limit:** often assumes generative factors and objectives, and must not be presented as uniquely resolving consciousness.

**Research gaps to assign:** context-dependent nonlinguistic semantic probes; learned significance and priority updating; distinguishing observation from internal imagination; teacher/decoder contamination; persistent cross-episode endogenous influence; analogical role transfer; meaningful self-directed sensing. Cite original works, not merely broad conceptual resemblances.

## 2026-10-30 — Evolving predictive dynamics, multiple timescales, modulation and causal attribution

**Purpose:** sources for the revisable [THEORY.md](THEORY.md), not a novelty claim. Listed claims distinguish established demonstrations, authors' theoretical interpretations and our untested synthesis. This section supplements rather than overwrites the literature previously surveyed for CTM, Copycat, active inference, memory and developmental motivation.

### Blaise Agüera y Arcas — *What Is Intelligence? Lessons from AI About Evolution, Computing, and Minds* (MIT Press / Antikythera, 2025)

- [Complete openly readable author-hosted book](https://whatisintelligence.antikythera.org/) — use exact chapter headings below as navigational anchors, since the website groups multiple sections per chapter page.
- [Survival: Being in Time, The Umwelt Within, Latent Variables, Modeling](https://whatisintelligence.antikythera.org/chapter-02/): prediction of future environmental interaction from temporal experience, observer-dependent useful variables and emergence of semantic categories.
- [Learning: Neuromodulators, Beyond Reward](https://whatisintelligence.antikythera.org/chapter-04/): authors' account of longer-lived modulatory states, learning and drives; motivates but does not validate our gain/plasticity formulation.
- [Other Minds: Children of Time, Matryoshka Dolls, etc.](https://whatisintelligence.antikythera.org/chapter-05/): models of other predictors and possible recursive self-modeling; distinguishes conceptual interpretation from demonstrated social-cognition algorithms.
- [Transformers: Prediction Is All You Need, No Introspection](https://whatisintelligence.antikythera.org/chapter-08/): challenges "just next-word prediction" rhetoric and explores limitations of preserving individual computational history.
- [Generality: As If](https://whatisintelligence.antikythera.org/chapter-09/): streaming agents and apparent continuity complicate simplistic assertions about turn-based AI.
- **Our boundary:** many forms of predictive behavior qualify as intelligent on the author's account; we do not assert that all computation predicts or that existing AI lacks intelligence. Nor do we adopt disputed conclusions about machine consciousness as proven.

### Neural time, heterogeneous pace and latent reasoning

- [Darlow et al., Continuous Thought Machines (2025)](https://arxiv.org/abs/2505.05522), with [Sakana's detailed explanation](https://pub.sakana.ai/ctm/): per-neuron preactivation histories, learned temporal processing and synchrony-based representation across internal recurrent ticks independent of input sequence; concrete architectural precedent. **Limit:** task-conditioned finite internal computation is not a demonstrated indefinitely developing mind, and CTM's internal ticks should not be mistaken for independent wall-clock asynchronous processes.
- [Neural timescales from a computational perspective (*Nature Neuroscience*, 2026)](https://www.nature.com/articles/s41593-026-02343-8): review of heterogeneous timescales across brain activity, modeling mechanisms and task networks. **Limit:** variation is observed, but the particular mechanism/functional necessity remains open.
- [Hao et al., Training Large Language Models to Reason in a Continuous Latent Space / Coconut (2024)](https://arxiv.org/abs/2412.06769): a learned feedback route without decoding each intermediate state to a word, with some reported advantages on reasoning tasks. **Limit:** fixed latent-step schemes do not imply persistent self-directed cognition.
- [Qiu et al., Does Latent Chain-of-Thought Actually Reason? (2026)](https://arxiv.org/abs/2610.21182): contemporary causal interventions show some apparently meaningful latent reasoning traces can have weak or inconsistent downstream roles. **Important counterevidence:** decodable structure and task accuracy alone cannot verify that latent computation caused a decision.
- [Li et al., Dynamics Within Latent Chain-of-Thought (2026)](https://arxiv.org/abs/2602.08783): analyzes steps with interventions on latent states. **Relevance:** causal dependence and representational interpretation are separate questions, and apparent reasoning steps can have non-local roles.
- [Hofstadter/Mitchell, The Copycat Project (1995)](https://melaniemitchell.me/PapersContent/HofstadterMitchellCopycat1995.pdf) and [Hofstadter's original 1984 MIT report](https://dspace.mit.edu/entities/publication/f5c71f85-e38a-43f6-8897-8dfbb33dbd85): competing stochastic codelets, dynamically changing top-down salience, conceptual slipnet and context-sensitive analogy. **Important prior art:** changing biases and parallel associative search are already well articulated, albeit in a designed microdomain with explicit conceptual scaffolding.

### Mood, long-dormant associations and affective memory

- [Faul, Ford and Kensinger, Emotion and autobiographical memory (2024 review)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725323/): reciprocal influence of affect, retrieval and reconstruction; memories can be reorganized or reinterpreted in retrieval.
- [Mood-Congruent Memory Revisited (2023 review)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10076454/): mood can influence retrieval biases, with paradigm effects, mood-repair alternatives and false-memory hazards. **Limit:** not proof of a separate emotion gate or any specific artificial network equation.
- [Bobei et al., Is the Proust phenomenon fact or fiction? (2026 meta-analysis)](https://link.springer.com/article/10.3758/s13423-026-03025-z): odor-cued autobiographical memories were on average older, more emotional/evocative or pleasant in studied comparisons, but not uniformly more vivid, specific or rare; important study/modality limitations. **Consequence for theory:** a childhood memory returning from a breeze/odor does not imply continuously active years-long neural traces.
- [Schacter, Addis and Buckner, Remembering the Past to Imagine the Future (2007)](https://doi.org/10.1038/nrn2213): constructive episodic processes and the overlap between remembered and imagined experience. **Limit:** shared mechanisms do not imply internal fantasy is true evidence.

### Scientific boundaries / open challenges

1. **Prediction is not the same as general computation:** a state transition must make a falsifiable anticipation, reconstruction or control contribution to claim predictive function.
2. **No privileged thought-chain assumed:** a verbal trajectory may be one retrospective explanation among many. Causal subgraphs require interventions, not post-hoc narrative quality.
3. **No mood/feeling register is established:** fast sensory, internal/homeostatic, higher-order cognitive and persistent modulatory routes are candidates. Compare separate, integrated and no-modulation systems.
4. **Parallelism has multiple meanings:** logical overlapping activity, independent neural timescales, asynchronous scheduling, explicit branching and concurrent hardware are distinct.
5. **Dormant is not firing:** cue-dependent retrieval may arise from changed parameters, associative weights, episodic buffers or externally addressed memory. Test them fairly.
6. **No sex-binary hypothesis:** popular claims about fixed gender-specific pathways from sensation to feeling versus deliberation are neither necessary nor established architectural premises.
7. **Social/self-modeling is not new:** existing active-inference, theory-of-mind, model-based RL, MicroPsi/NARS and Copycat families deserve strong comparisons before any novelty claim.
8. **Test the simplest account:** CTM, copycat-style codelets, standard GRUs/SSMs, probabilistic graphical models, external retrieval and fixed scheduling may each reproduce part of the proposed behavior.

## 2026-10-30 — Pretrained semantic inheritance, imperfect priors and grounding

**New hypothesis:** a persistent learner can borrow distributed conceptual *possibilities* from pretrained LLMs, multimodal encoders, hidden states, learned bridges, or distilled students without delegating all internal activity to text decoding. **Knowing about an emotion or hazard is not an instance of actually undergoing the corresponding modulatory dynamics.** Incorrect candidate hypotheses can still be valuable if observable experience drives revision.

- [Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models* (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/1fa1ab11f4bd5f94b2ec20e794dbfa3b-Abstract-Conference.html): feature decompositions of polysemantic model activations and targeted causal analysis; recovered features are not a complete, unique universal ontology.
- [Templeton et al., *Scaling Monosemanticity* (2024)](https://www.transformer-circuits.pub/2024/scaling-monosemanticity/index.html): large-scale pretrained features spanning concepts and modalities, some steerable; authors stress major limits on faithfully capturing model computations. Having a "sadness" feature does not imply experiencing sadness.
- [Szot et al., *Large Language Models as Generalizable Policies for Embodied Tasks* / LLaRP (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8f9461d11e8ce9b0b28b21bfc645d74e-Abstract-Conference.html): frozen LLM plus trainable, environment-interacting policy. Pretrained knowledge can be adapted to embodied tasks, but it remains a task-trained hybrid, not an autonomous lifetime of unprompted prediction.
- [Peng et al., *Hypothesis, Verification, and Induction* / HYVIN (AAAI 2024)](https://ojs.aaai.org/index.php/AAAI/article/view/29376): LLM-suggested subgoal hypotheses are tested by interacting with an environment before skills are learned; an especially close precedent for **proposal ≠ verified fact**.
- [Krishnamurthy et al., *Can large language models explore in-context?* (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/d951f73c521d069fefbb73396df01424-Abstract-Conference.html): strong counterexample to casually assuming pretrained semantic knowledge produces effective autonomous exploration; many tested LLM configurations were not robust explorers.
- [*Grounding Open-Domain Knowledge from LLMs to Real-World Reinforcement Learning Tasks* (IJCAI 2025 survey)](https://ijcai.org/proceedings/2025/1198): compares ways to use pretrained LLM knowledge in embodied learning, emphasizing prior misalignment, hallucinated confidence, changing environments and the need for adaptation.
- [Margoni, Surian and Baillargeon, *The violation-of-expectation paradigm: A conceptual overview* (*Psychological Review*, 2024)](https://pubmed.ncbi.nlm.nih.gov/37917445/): infant expectations and surprise-driven model revision; informative analogy, not evidence that infants begin without biases or that every wrong prediction yields learning.
- [Schwarzer, *Infants' predictive minds: The role of motor experience* (2024)](https://onlinelibrary.wiley.com/doi/full/10.1111/cdep.12506): infants predict using statistical cues, prior knowledge and action/motor experience. Their prior structures are not directly analogous to LLM hidden states.

**Experimental boundary:** distinguish four integration levels—(1) optional advisor, (2) frozen semantic representations, (3) learned bridge, (4) reused pretrained neural machinery—plus orthogonal distillation. Require scratch/random/shuffled prior comparisons, source-provenance tracking, contradiction tests and teacher-disconnection or source-swap evaluations. Wrong but productive candidate predictions and stubbornly retained false beliefs are different outcomes. Match knowledge access, compute and training information before claiming transfer. No inferred machine feeling, subjectivity or anthropomorphic developmental equivalence.

**Status:** literature pointers verified at author-hosted or primary-publication level where possible; this is not a full method audit or independent replication. Future research scouts should identify contradictory evidence and update specific claims, not elevate the whole theory at once.

## 2026-12-02 — Pattern completion, retrieval-dependent change, and strong agentic controls

**Why these sources matter:** our theory separates retrieving content, context-dependent selection, and retrieved content *changing subsequent internal conditions*. These are not novel phenomena or a claim that external vector memories cannot influence behavior. The following are prior mechanisms and cautionary limits, not validation of SynapticContinuum.

- [David Marr, *Simple memory: a theory for archicortex* (1971)](https://pubmed.ncbi.nlm.nih.gov/4399412/) — early formal proposal for associative storage and retrieval from partial cues in the archicortical/hippocampal system. [Historical commentary (2015)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4360131/) reviews Marr's relation to later pattern separation/completion concepts. Do **not** assert that Marr unambiguously coined the phrase "pattern completion." Nor does a partial cue by itself explain an individual's autobiographical recollection.
- [John J. Hopfield, *Neural networks and physical systems with emergent collective computational abilities* (PNAS, 1982)](https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/) — an explicit attractor / content-addressable memory model with collective dynamics; a crucial comparison for distributed recall rather than a new invention in this project.
- [Anderson, Bjork & Bjork, *Remembering can cause forgetting: retrieval dynamics in long-term memory* (1994)](https://pubmed.ncbi.nlm.nih.gov/7931095/) — empirical evidence that retrieval can alter later access to related memories (retrieval-induced forgetting), with specific task/context limitations. This supports investigating readout–state feedback, **not** a universal rule that every recall rewrites stored memory.
- [Nader, Schafe & Le Doux, *Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval* (Nature, 2000)](https://pubmed.ncbi.nlm.nih.gov/10963596/) — reactivation-dependent lability/reconsolidation under particular fear-conditioning interventions; not direct proof that human autobiographical memories are always changed by recalling them. [Critical review of reconsolidation debates](https://www.nature.com/articles/nrn2590).
- Existing [mood-congruent-memory and odor-triggered autobiographical memory literature](#2026-10-30--evolving-predictive-dynamics-multiple-timescales-modulation-and-causal-attribution) helps motivate context-sensitive retrieval, but odor, season and affect are not interchangeable cues or evidence for a specified neural network structure.

**Experimental comparison:** passive episodic/RAG recall; context-conditioned similarity search; associative Hopfield-type completion; recurrent/SSM memory; fixed versus learned bidirectional retrieval/modulation; and a stateful event-driven multi-agent system with background events, explicit tasks, queues, memory and feedback. Treat any genuinely competitive result from conventional agentic systems as a finding about the hypothesis, not a reason to exclude them. Separate decoder explanation from causal trace ablations, and measure false completions, latency and matched information/compute.
