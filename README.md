# SynapticContinuum

Can a computational system change through its own activity when nothing new is happening in its environment?

SynapticContinuum is an independent research project led by [Valentyn Shybanov](https://github.com/olostan), a software engineer with a background in mathematics and about 30 years of engineering experience. It is a noncommercial personal project, developed and tested on private hardware, separate from his employment.

Consider two instances of a system that begin identically. One has a series of calm encounters with a cat; the other has unpredictable encounters with the same cat. Later both see it again, in identical circumstances.

The interesting question is not just whether they remember different things. Could their experience change what they investigate, which older memories become relevant, or how they continue evolving when the cat is no longer there?

The current implementation experiments with persistent latent trajectories, memory, learned modulation and asynchronous computation. It can be exposed to experiences, observed, saved and forked to compare different histories or internal mechanisms. It need not produce a verbal answer, or even be active all the time.

This is not a chatbot project. It is not a demonstrated artificial mind, either.

## Start here

- [Research in brief](RESEARCH.md) — the questions, a concrete experiment, findings and limitations.
- [How the research is done](RESEARCH_COLLABORATION.md) — the role of the human investigator, AI research tools and experimental verification. See also the [record of research contributions](RESEARCH_CONTRIBUTIONS.md).
- [V4 runtime](v4/) and [Makefile](v4/Makefile) — the current implementation, including CPU, CUDA and Metal backends.
- [Vivarium](VIVARIUM.md) — the environment for observing, intervening in and comparing experimental instances.

The rest of this repository is primarily a research notebook. It includes competing proposals, experiments, corrections and abandoned directions. The [document map](RESEARCH.md#research-notebook) points to that history.

## About the work

The research is human-directed and extensively AI-assisted. Valentyn originates and refines the research questions; AI assistants help turn them into mathematical proposals, consult related literature, explore competing mechanisms, implement experiments and critically review the results. They also help write the documentation, including this page. See [how the research is done](RESEARCH_COLLABORATION.md) and the [contribution record](RESEARCH_CONTRIBUTIONS.md).

The findings are preliminary and have not yet been independently validated by outside researchers. Pointers to related work, simpler competing mechanisms and experiments that could disprove our interpretations are particularly welcome. You can open an [issue](https://github.com/olostan/SynapticContinuum/issues) or contact Valentyn through his [profile](https://github.com/olostan).

[Apache-2.0 license](LICENSE).
