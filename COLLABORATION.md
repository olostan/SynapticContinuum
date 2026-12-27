# How the research is done

SynapticContinuum is an independent project led by Valentyn Shybanov, with extensive AI assistance in research and development. The division of responsibilities has evolved through the work.

## Complementary roles

Roles are durable and independent of specific AI vendors, products, or model generations; occupants are replaceable, and specific models or tools used in past work are recorded in the [historical contribution record](docs/RESEARCH_CONTRIBUTIONS.md) and campaign reports.

**Project Owner & Research Collaborator (Valentyn)** sets and revises the research direction, introduces questions and thought experiments, challenges proposed explanations, specifies architectural and physical constraints, and makes consequential decisions about what to investigate. He builds and operates the laboratory on his own hardware. In prior work he repeatedly challenged technically successful directions that had drifted toward benchmark optimization, and insisted on GPU-native architecture and practical long-lifetime costs.

**Principal Research Investigator (PI) / Research Architect** helps develop designs, assess related literature, formulate competing hypotheses, prepare research charters, inspect source code and compact evidence, challenge claims, and write much of the research documentation, including this page. In the current workflow this review is often remote: it cannot directly observe the laboratory's running workloads or independently rerun the entire fleet.

**Autonomous Scientific Co-Investigators** develop and test mechanisms with considerable autonomy. They originate substantive hypotheses and mathematical laws, make implementation and experimental design choices, run and diagnose experiments on the hardware, and report the evidence. They have delegated work to parallel **Research Workers**; the V4 implementation also employed a concurrent **Independent Scientific Reviewer** / workspace auditor. The bulk of recent runtime code and many specific update laws were generated through this process.

## How ideas develop

One example from [Campaign 06's decision journal](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_06_DECISION_JOURNAL.md) illustrates the distinction. Valentyn asked whether silence-driven reinterpretation could arise through reciprocal interactions between several memory assemblies, with consequences for later experience. The Autonomous Scientific Co-Investigator proposed a five-step coupled relaxation, implemented it and tested controls. The Principal Research Investigator / Research Architect examined the design, code and evidence and requested corrections. The resulting observations are reported in [Research in brief](RESEARCH.md). The human question and the concrete AI-developed mechanism are both substantive, different contributions.

Valentyn often relays messages between the assistants manually. Some messages begin as his own direct questions; others combine his reasoning with an AI collaborator's formalization. The repository's AI-drafted issues and comments do not consistently preserve that distinction. A GitHub username or a commit author cannot establish the origin of every idea. We record attributed examples where the evidence supports them and leave genuinely joint or uncertain origins unresolved.

The [historical contribution record](docs/RESEARCH_CONTRIBUTIONS.md) links specific decisions to their contemporaneous discussions. Among them: [the organ-interface proposal](https://github.com/olostan/SynapticContinuum/issues/70), [the V4 design decisions](https://github.com/olostan/SynapticContinuum/issues/88), and the [research-fleet allocation decision](https://github.com/olostan/SynapticContinuum/issues/101#issuecomment-8011177098).

## Where the workflow can fail

The pace of AI-assisted implementation and testing exceeds the time available for line-by-line human review. Human oversight to date has concentrated on the scientific questions, architecture, experiment design, live observations, resource use and interpretation. Source-level integrity has relied heavily on separate AI-assisted audits, regression tests and sanitizers. The owner authorizes consequential changes and merges following review; internal review remains distinct from external replication.

This separation has helped identify repeated defects, including [checkpoint thread safety](https://github.com/olostan/SynapticContinuum/pull/99#issuecomment-7981025330), [restore-state omissions](https://github.com/olostan/SynapticContinuum/pull/102#issuecomment-8014341752), [a deadlock](https://github.com/olostan/SynapticContinuum/pull/106#issuecomment-8023939587) and [forks silently starting cold](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8099408497). The last case was [corrected and rerun](https://github.com/olostan/SynapticContinuum/pull/114#issuecomment-8100173474). Other concerns include synthetic test worlds, complex parameterizations and shared blind spots in interpreting results. The assistants can also challenge or revise an earlier human or AI judgment. For example, selective inquiry in Campaign 05 achieved better target selection while hurting the prediction outcome we hoped to improve.

Our [execution assistant's review of these introductory documents](https://github.com/olostan/SynapticContinuum/pull/116#issuecomment-8107938577) raised several of these concerns. This review is another AI perspective, with access to a different part of the work.

## Credit and accountability

We deliberately give assistants room to propose their own ideas. A human-led project can contain AI-proposed mechanisms, and choosing to pursue an AI proposal does not make its original formulation a human invention. For consequential new decisions, we aim to preserve the original question or proposal where possible, record who made it (human, AI, joint, prior work or unknown), what changed, and the evidence for the decision. That includes wrong turns by all participants.

For a paper the relevant evidence and responsibilities have to be much more specific: the human author must examine and understand the claimed mechanism, its tests and counterexamples, check the relevant literature and confirm what was actually verified. We will describe substantive AI contributions, including scientific ideation, implementation, analysis, criticism and drafting, in accordance with the publication venue's rules.

The repository is an exploratory research record. The next credibility step is a small, externally reproducible experiment; we welcome independent scientific criticism. The collaboration itself is a potential longitudinal case study in the [publication program](https://github.com/olostan/SynapticContinuum/issues/115), with no established claim of comparative effectiveness.
