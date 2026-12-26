# How the research is done

SynapticContinuum is a personal research project led by Valentyn Shybanov. It is also an experiment in working with AI systems as research tools, rather than only as coding assistants.

AI has been involved in scientific ideation, mathematical and architectural proposals, literature investigation, writing and reviewing code, designing and executing experiments, interpreting results, and drafting documentation. It would be inaccurate to describe its role as proofreading or to present the repository as entirely human-written.

## Who does what?

Valentyn originated the project and determines its scientific direction. He asks questions, challenges proposed mechanisms, sets practical constraints, decides which lines of investigation to pursue, and approves consequential changes. His background is in mathematics and systems engineering, not experimental neuroscience. The [research contribution record](RESEARCH_CONTRIBUTIONS.md) traces specific examples of his conceptual proposals and course corrections to the project's dated decisions, and distinguishes them from AI-generated work.

Different AI sessions are given different jobs. ChatGPT has often acted as an architectural interlocutor and critic. Antigravity sessions using Gemini models have led exploratory implementation and experimental work, sometimes with other models assisting or reviewing. The exact models, tools and responsibilities may change between campaigns. Internal role names such as “PI” and “co-investigator” describe this working arrangement; they are not academic positions or formal authorship.

The computational system under study is separate from these research assistants. A model that helps design the experiment is not necessarily a component of the runtime. When a pretrained model supplies an observation, embedding, appraisal or other experimental input, its contribution must be accounted for separately.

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
