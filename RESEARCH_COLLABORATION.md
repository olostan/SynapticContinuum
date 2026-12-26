# How the research is done

SynapticContinuum is a personal research project led by Valentyn Shybanov. The research questions and direction are human-led. AI systems are used as research assistants and collaborators, not only as coding tools. The collaboration itself is also a subject we may study.

AI has been involved in scientific ideation, mathematical and architectural proposals, literature investigation, writing and reviewing code, designing and executing experiments, interpreting results, and drafting documentation. It would be inaccurate to describe its role as proofreading or to present the repository as entirely human-written.

## Who does what?

Valentyn originated the project and determines its scientific direction. He asks questions, challenges proposed mechanisms, sets practical constraints, decides which lines of investigation to pursue, and approves consequential changes. His background is in mathematics and systems engineering, not experimental neuroscience. The [research contribution record](RESEARCH_CONTRIBUTIONS.md) traces specific examples of his conceptual proposals and course corrections to the project's dated decisions, and distinguishes them from AI-generated work.

Different AI sessions are given different jobs. ChatGPT has often acted as an architectural interlocutor and critic. Antigravity sessions using Gemini models have led exploratory implementation and experimental work, sometimes with other models assisting or reviewing. The exact models, tools and responsibilities may change between campaigns. Internal role names such as “PI” and “co-investigator” describe this working arrangement; they are not academic positions or formal authorship.

The computational system under study is separate from these research assistants. A model that helps design the experiment is not necessarily a component of the runtime. When a pretrained model supplies an observation, embedding, appraisal or other experimental input, its contribution must be accounted for separately.

## How a research question becomes an investigation

The work often begins with a question, thought experiment or objection from Valentyn, not a request for a finished paper or a predefined software feature. Examples from everyday experience are useful here: they expose distinctions a plausible computational design may have missed. They are prompts for formalization and experiment, not evidence that the medium already has the corresponding capability.

The assistants help make such questions precise: identify related scientific work, expose assumptions, suggest competing mechanisms and mathematical formulations, propose discriminating experiments, and explain the consequences of different design choices. Valentyn can question that analysis in turn, introduce another counterexample, revise the goal or reject the proposed direction. A candidate may also originate with an AI assistant or external research; in that case its origin should be recorded as such. Related publications remain the work of their original researchers, and an AI-suggested citation or analogy is a lead to verify, not scientific authority.

Once a research direction is agreed, the implementation-oriented AI session is given room to explore and change mechanisms within the agreed scope and resource budget. It is not expected to seek approval for every detail or merely follow a checklist. [The V4 implementation charter](https://github.com/olostan/SynapticContinuum/issues/90) is a concrete example of this division: one authorized integrated investigation, autonomous work within bounds, and a final review rather than dozens of intermediate approvals. It did not authorize the implementation session to merge its own work or independently launch a new scientific campaign. Human approval governs the project's consequential decisions; it cannot turn an unsupported result into a finding.

## Why separate the roles?

An implementation-oriented session can pursue an idea across several experiments. A different session can then examine the code, question the evaluation or suggest a simpler explanation. Agreement between models is not evidence that a result is correct.

This is useful, but not independent peer review. Different models can make the same mistake. Some results have been generated and checked primarily by AI-assisted workflows, with human oversight rather than a separate human replication.

One example is [Campaign 06's review](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8099408497): a comparison presented as a checkpoint fork showed inconsistencies with inherited state. Investigation found that the invocation had silently started fresh instances. The evidence was [relabeled and the experiments repeated](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8100173474). The original result was not erased. The correction is itself subject to review.

This correction is useful evidence about the workflow, but not proof that it reliably catches every mistake.

Another recurring limitation is practical planning: an AI session may propose a technically valid experiment without adequately accounting for its calendar time, memory growth, hardware occupancy or the investigator's time spent waiting. The owner has repeatedly challenged those assumptions and distinguished efficiency that enables a scientific experiment from benchmark improvement as an end in itself. The [contribution record](RESEARCH_CONTRIBUTIONS.md#time-hardware-and-scientific-feasibility) gives concrete examples. This is an observation about our collaboration, not a general finding about AI cognition.

## What makes a result worth sharing?

The goal is to produce evidence a reader can examine without trusting the research assistants.

For exploratory work, that means keeping source versions, configurations, input histories, run artifacts, comparisons and negative results. For a publication, the bar is higher: separate discovery from fresh confirmation, check the claims against the code and evidence, cite actual primary research, and make the relevant experiments externally reproducible. Independent criticism from people working in related fields is especially welcome.

Formal publications will have accountable human authors and will disclose substantive AI participation according to the applicable venue's rules. An internal AI review is not a substitute for human responsibility or external scientific scrutiny. A systematic account of the collaboration itself is a possible subject of future research ([publication program](https://github.com/olostan/SynapticContinuum/issues/115)); its comparative merits have not been established.

For the detailed operating protocol, see [RESEARCH_METHOD.md](RESEARCH_METHOD.md), [EXPERIMENTATION.md](EXPERIMENTATION.md) and [AGENTS.md](AGENTS.md).
