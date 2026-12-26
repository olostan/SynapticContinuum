# Research in brief

SynapticContinuum is an attempt to study computational development over time. Its central question is whether accumulated experience can change not only a system's predictions, but also the way it organizes subsequent internal computation.

The long-term interest is in processes that can revisit, revise or combine past experiences without an external request to do so. Those are research questions, not claims that the current implementation understands its environment or thinks as people do.

## An experimental example

Suppose two experimental instances receive latent representations of different story histories. One has an unresolved thread about a missing ball; the other about a missing kite. Both then receive the same neutral observation, derived from a sentence about a visit to a bakery.

In a Campaign 05 mechanism test, the two histories led to different nonlinguistic inquiry proposals: one associated with an oak tree, the other with an orchard. No language model was called to choose the inquiry in that test. The proposals were latent vectors, not verbal questions.

A related test on a different story compared selective inquiry with random and indiscriminate probing. Selective inquiry recorded two target hits in six attempts; random inquiry recorded no hits in six attempts. However, the selective system's resolution error was worse than when inquiry was disabled. The experiment is small, and the result does not establish autonomous curiosity or improved understanding. It raises a more precise question: how can an unresolved concern be useful without repeatedly drawing attention away from new experiences?

See [Campaign 05 report, §2B](docs/CAMPAIGN_05_REPORT.md), including the comparisons and their limitations. The [evaluation source](v4/apps/v4_eval_c05_inquiry_lab.cpp) and [compact evidence](docs/campaign05_evidence/) are available for inspection.

## What the experimental medium contains

- A representation in continuous latent spaces, with candidate trajectories that can diverge and interact; predictions need not correspond to a known item or a word.
- Learned associative and activity-silent traces, with changing significance and mechanisms that can reactivate older experiences.
- Asynchronous computation across CPU and accelerator resources, with a checkpoint/fork system, observation tools and replaceable sensory or expressive interfaces.

These are deliberately engineered mechanisms, not evidence of emergence by themselves. Whether their interactions produce useful new organization must be tested. Pretrained encoders bring their own semantic priors; optional external model interfaces have to be distinguished from native computation in every relevant experiment.

## A few places to examine the evidence

| Investigation | Starting point | Important qualification |
| --- | --- | --- |
| Reciprocal endogenous activity | [Campaign 03 report](docs/CAMPAIGN_03_REPORT.md) | An uninterrupted 95-minute reference lifetime included silence windows. The report distinguishes feedback reorganization from content transfer and downgrades a confounded transplant pilot. |
| Content-dependent memory access | [Campaign 04 report](docs/CAMPAIGN_04_REPORT.md) | Controlled mechanism tests compare selective retrograde reactivation, latent causes and conventional alternatives. Some effects depend on the chosen representation and test regime. |
| Inquiry and competing interpretations | [Campaign 05 report](docs/CAMPAIGN_05_REPORT.md) | Results are mixed: more selective inquiry is not automatically better prediction. Later improvements require matched prospective cohorts and further validation. |

The stable research snapshot for this introduction is the [accepted Campaign 05 revision, 6899866](https://github.com/olostan/SynapticContinuum/tree/6899866f6b6a6a375bc0e7281b8eb98905cbae49). Subsequent development and its review can be followed in the [pull requests](https://github.com/olostan/SynapticContinuum/pulls). Open PRs are exploratory; merge acceptance is an internal review milestone, not peer review.

A candidate for the first scientific publication is tracked in [issue #115](https://github.com/olostan/SynapticContinuum/issues/115): whether internal activity during intervals without new input changes acquired organization and subsequent behavior, relative to appropriate control systems. A new, independently reproducible confirmation is still needed.

## How to examine the implementation

The active runtime lives in [v4/](v4/). The [Makefile](v4/Makefile) provides build targets for Linux and macOS, including a header check:

```sh
make -C v4 check-headers
```

This is a build sanity check, not a reproduction of a scientific result. The individual campaign reports and their evidence directories are the starting points for inspecting the experiments. Some histories, embedding inputs and raw telemetry depend on the original research environment; a self-contained external reproduction package is a publication-track deliverable, not something we claim to have completed.

## Research notebook

The original project documents, historical decisions and unsuccessful experiments remain part of the record:

- [Vision](VISION.md), [theory](THEORY.md), [foundations](FOUNDATIONS.md), [research atlas](ATLAS.md)
- [Vivarium](VIVARIUM.md), [research method](RESEARCH_METHOD.md), [experimentation protocol](EXPERIMENTATION.md), [agent operating instructions](AGENTS.md)
- [Roadmap](ROADMAP.md), [ideas](ideas/README.md), [literature and sources](SOURCES.md), [research landscape](RESEARCH_LANDSCAPE.md), [research fleet](RESEARCH_FLEET.md)
- [Experiments](experiments/), [findings](research/findings/), [prototypes](prototypes/), [notes](notes/), [archive](archive/)

The [December 14 transition record](notes/2026-12-14-morphogenetic-era.md) and [earlier README](https://github.com/olostan/SynapticContinuum/blob/6899866f6b6a6a375bc0e7281b8eb98905cbae49/README.md) explain earlier iterations of the project. Some historical documents still refer to their original campaign or file locations.

Feedback that would help most: related research the project has missed, alternative interpretations of a result, a simpler competing model, or a test that could distinguish a useful internal process from ordinary associative replay.
