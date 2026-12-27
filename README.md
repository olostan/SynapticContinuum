# SynapticContinuum

Can a computational system change through its own activity when nothing new is happening in its environment?

## Why I started this project

I've been writing software for almost 30 years, and I have a master's degree in mathematics, with a focus on probability theory. I still find it fascinating how a few simple rules, like the ones in cellular automata, can produce behavior that is surprisingly hard to predict. Reading Douglas Hofstadter's *I Am a Strange Loop* and Blaise Agüera y Arcas's *What Is Intelligence?* has given me even more questions to think about. I want to use the math I studied and the code I've been writing all these years to actually explore some of them.

I think LLMs are amazing tools. I use them extensively, including in this research. But I've always wondered whether they are the right starting point for the kind of system I have in mind. What if we could build something whose own internal processes keep developing through experience, even when nobody is asking it a question? I don't know how far we can get. That's the interesting part for me.

SynapticContinuum grew out of my own questions and ideas. I guide the research, working with AI assistants to explore, challenge and test those ideas, and encouraging them to come up with ideas of their own. It is an independent, noncommercial project that I pursue on my own time, using my own hardware, personal accounts and resources. I work at Google, but this project is not affiliated with Google or connected to my professional duties there.

— [Valentyn Shybanov](https://olostan.me/)

## What we are investigating

Imagine two initially identical systems encountering a cat named Pip. One experiences a series of gentle interactions; the other sees unpredictable ones. Later they receive the very same observation: Pip appeared at the window.

Could their different experiences change which memories become relevant, what they anticipate or investigate, and how they develop when no new observations arrive?

We have begun testing this question in a computational medium with persistent latent trajectories, adaptive memory, learned modulation and asynchronous computation. [Research in brief](RESEARCH.md) describes the actual Pip experiment, what it found and where simpler approaches performed as well or better. Our aim is to understand the developing internal processes themselves; evidence so far is preliminary.

## Start here

- [Current state](CURRENT_STATE.md) — concise V4 architecture, capabilities through Campaign 07, open challenges and fleet snapshot.
- [Research in brief](RESEARCH.md) — the experimental approach, results, limitations and reproducibility plans.
- [Collaboration](COLLABORATION.md) — how the human investigator and AI assistants work, including what each contributed and mistakes in the process.
- [V4 runtime](v4/) and [Makefile](v4/Makefile) — the implementation for CPU, CUDA and Metal.
- [Vivarium](VIVARIUM.md) — tools for observing, intervening in and comparing experimental instances.

The repository contains the research notebook, including competing proposals, corrections and abandoned directions. [Explore the document map](RESEARCH.md#research-notebook).

## About the work

The direction is human-led and the research is extensively AI-assisted. AI systems develop candidate mechanisms, investigate related work, implement and run experiments, review evidence and draft documentation, including the personal introduction on this page.

I'd love to hear from anyone who finds these questions interesting. I'm very open to collaboration, independent reviews, criticism, and experiments that challenge our ideas. If you're working on something similar, have a different perspective, or just want to talk about the research, please reach out to me directly through [my website (olostan.me)](https://olostan.me/) or open an [issue](https://github.com/olostan/SynapticContinuum/issues).

[Apache-2.0 license](LICENSE).
