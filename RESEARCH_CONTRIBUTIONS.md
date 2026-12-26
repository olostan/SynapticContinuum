# Research contributions

SynapticContinuum is led by Valentyn Shybanov. Much of the code, mathematical exploration, experimental work and written record has been produced with substantial AI assistance. That raises a reasonable question: what has the human investigator contributed to the research itself?

The distinction is not how many lines of code or pages of text each participant wrote. It is who introduced a question, challenged an assumption, proposed an alternative, helped develop it, and took responsibility for the resulting decision. The examples below are drawn from the project's dated design discussions. They describe contribution to this project, not claims of priority over other research.

## Changing the question, not just approving the result

A recurring problem in the collaboration is that measurable progress can take the research away from its purpose. AI assistants have often been effective at improving prediction scores, runtime performance, experimental coverage and implementation quality. Those improvements matter, but they are not what SynapticContinuum set out to discover.

Valentyn has repeatedly challenged proposals and results on that basis, including proposals from the AI session responsible for scientific direction. Two decisions show the tension particularly well:

- In [D34](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7780326162), he objected to building a long-running medium before establishing how to evaluate what its activity accomplishes. Persistent activity alone could consume enormous compute without doing anything scientifically interesting. The design was revised to require early relational and predictive evidence.
- Later, in [D90](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7855353902), he challenged the opposite tendency: turning predictive usefulness into the system's overall objective. Internal reflection, recall, imagination, changes of disposition and the choice to communicate need not each improve an externally scored prediction. The [resulting revision](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7855469809) changed all five V4 design documents in [PR #89](https://github.com/olostan/SynapticContinuum/pull/89).

These are not contradictory requirements. We need ways to test particular hypotheses without making those tests the purpose of the system.

## Examples of conceptual and methodological contributions

| Recorded contribution from Valentyn | What it changed or opened up |
| --- | --- |
| Questioned fixed representational units and proposed starting with near-zero developed units, growing and consolidating nodes, connections and regions with experience. | A shift toward morphogenetic, heterogeneous development rather than merely sustaining activity in a predefined network. [December 14 design note](https://github.com/olostan/SynapticContinuum/blob/main/notes/2026-12-14-morphogenetic-era.md) |
| Distinguished historical activation coordinates from moving rendezvous points, and proposed reusing neighboring reference lists to repair their indexes locally. | Retained experiences are not rewritten when their discoverability changes; the indexing mechanism has a concrete bounded alternative to global rebuilding. [D24](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7759791551), [D25](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7759835570) |
| Proposed feeding progressively revealed experiences from narratives and other media into the persistent system rather than waiting for physical embodiment. | A route to developmental experiments with independently revealed outcomes, multiple possible futures and periods of silence, without adopting next-token prediction as the runtime's objective. [D35](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7780691067), [D36–37](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7782492738) |
| Required modulation and trajectories to influence each other, with meaningful differences even under the same external history, without prescribing emotion labels. | A research direction for acquired dispositions and reciprocal internal dynamics; AI sessions developed candidate mechanisms and their evaluations. [D60](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7849865715) |
| Asked how a system could distinguish a particular cat, another cat, a depiction, and an inferred fact about the world. | The architecture distinguishes representation similarity, observation provenance, hypothesized identity and factual certainty; experience is situated and fallible. [D78](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7852450916), [D82](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7853574023) |
| Rejected campaigns structured as a checklist of isolated experiments, and redundant use of different research machines during discovery. | An adaptive search for alternative mechanisms, retaining negative results and allocating scarce compute to different hypotheses before targeted confirmation. [D71](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7851607534), [Campaign 02 directive](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098) |

These are design decisions and research directions. Their documentation does not establish that every proposed mechanism works, was implemented as described, or is scientifically novel.

## Time, hardware and scientific feasibility

There is a second, quite different kind of course correction. Valentyn has repeatedly brought the discussion back to the available machines, memory, execution time and the cost of waiting for evidence. In his retrospective account, AI sessions sometimes treated a slow implementation as a reason to wait longer rather than as a reason to reconsider the implementation. The observation concerns how these assistants planned the work, not a claim about whether AI systems subjectively experience time.

For SynapticContinuum, this matters because a computational individual intended to develop over days or weeks must remain practical as its history and internal structures grow. A fast short benchmark is not enough. If the cost of processing grows with the individual's lifetime, or a GPU repeatedly waits for the CPU, experimental duration and the number of hypotheses that can be investigated become limited. Conversely, apparent quiet is not interpretable as a native property if the mechanism simply had insufficient opportunity to execute.

The design history makes this contribution concrete:

- During SO-19, an [owner/PI amendment](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7742123946) prioritized native asynchronous GPU execution and device-resident computation over unnecessary global synchronization. The AI implementation team investigated the bottlenecks, introduced CUDA Graphs, Metal command-buffer batching, device-resident growth and quiet consolidation, and tested the revised foundation. In the [SO-19 report, section 8](https://github.com/olostan/SynapticContinuum/blob/6899866f6b6a6a375bc0e7281b8eb98905cbae49/experiments/EXP-0012-regenerative-computational-media/SO19_REPORT.md), the exploratory 8K-node, ten-minute Metal probes reported host-to-device traffic falling from 285.8 GB to 60 MB; the RTX 3080 Ti probes reported step time falling from 19.994 ms to 1.780 ms. These are scoped engineering results, not proof of cognition or week-long sustainability.
- In [D94](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7863496828), Valentyn rejected a CPU-reference-first design that would later be ported to the GPU. He required the architecture to be GPU-native, CPU-capable and hardware-adaptive from the start, with batching, independent work lanes and direct attention to warp/SIMD behavior, occupancy, divergence, memory traffic and synchronization. The resulting specification was implemented in [PR #91](https://github.com/olostan/SynapticContinuum/pull/91). Specific kernels, layout choices and measurements were developed and reviewed through the AI-assisted engineering process.
- Separately, in [D27–28](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7760363791) ([elapsed-time decision](https://github.com/olostan/SynapticContinuum/issues/88#issuecomment-7760588242)), he required the medium's temporal laws to use coarse real elapsed time, including downtime, rather than equating iteration count with age. This is a design choice about time inside the experimental individual, distinct from the wall-clock cost of conducting the research.

These interventions are not an abandonment of the scientific objective in favor of benchmark optimization. They are engineering contributions to experimental feasibility: what can be explored, at what scale and for how long, on the actual hardware. The research fleet's [breadth-first allocation rule](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098) applies the same reasoning to available compute: spend it on informative competing hypotheses, then confirm the promising ones with appropriate controls.

For a future study of our collaboration, it would be useful to track the proposed and actual wall-clock duration, device-hours, peak memory and growth, human intervention time, and which decisions changed after those constraints were raised. These are proposed measurements, not an existing controlled comparison of humans and AI research assistants.

## What happens between the contributions?

The working process is iterative. Valentyn can question the scientific aim or suggest a mechanism; ChatGPT may challenge it, develop competing designs, draft a research charter or review evidence; Neon and other AI sessions may propose different hypotheses, implement and test them, diagnose failures, or return with an alternative approach. The human investigator can reject a direction even if an AI review finds its implementation sound. Conversely, the AI sessions can uncover errors in a human-approved direction.

For example, during Campaign 06, an [AI-assisted review](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8099408497) identified that a reported fork comparison did not actually establish inherited state. The implementation session investigated and [corrected the evidence](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8100173474). That critique and correction are contributions of the AI-assisted workflow, not discoveries to attribute to Valentyn merely because he owns the repository.

See [how the research is done](RESEARCH_COLLABORATION.md) for the broader division of responsibilities and its limitations.

## Recording provenance more carefully

Many historical GitHub records are AI-drafted summaries of working discussions, published through the project owner's account. They record attributed proposals and decisions but are not independent proof of who typed the text. This page is also AI-assisted and should be checked by the human investigator before it is treated as his own account. It is a selective record, not a complete allocation of credit.

For future significant decisions, the proposed practice is to record the origin of the question or idea (human, AI session, jointly developed, external prior work or uncertain), the alternatives and objections, what changed and why, contributions to implementation and validation, relevant time and resource constraints, and links to the resulting evidence. An important human-originated intervention can be accompanied by a short note in Valentyn's own words, confirmed by him, without publishing private conversations.

This is useful even if no paper about the collaboration is ever written. It makes the history easier to inspect and the attribution easier to correct. For any formal publication, contribution and authorship will have to be assessed against the actual work underlying that paper, rather than inherited automatically from roles in the project.
