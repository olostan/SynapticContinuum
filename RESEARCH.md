# Research in brief

SynapticContinuum asks whether experience can change the way a persistent computational medium organizes its own subsequent activity, including intervals when it receives no new input. A useful test must distinguish changes caused by internal computation from changes due to time, replay, external inputs or a pretrained representation.

## An experiment with Pip the cat

In Campaign 06, two experimental instances shared an initial state. We exposed them to latent vectors from synthetic narratives describing gentle or erratic encounters with the same cat, Pip. Neither history contained an explicit emotion, valence or correct-answer label. Both were subsequently presented with the neutral observation from the README: "Pip appeared at the window."

The experiment compared several ways to represent history-dependent disposition: a shared global state, local receptors, a mechanism with interacting local assemblies and a wider modulatory field, and control conditions. Disposition here means a measured functional state that can influence subsequent computation, including memory access, inquiry and prediction.

The table reports the Euclidean distance between the two instances' four-dimensional local disposition vectors for each cue. A useful difference should be specific to Pip, rather than affect every observation indiscriminately.

| Mechanism | Pip | Similar cat (Mittens) | Unrelated brass kettle |
| --- | ---: | ---: | ---: |
| Adaptation disabled | 0.0000 | 0.0000 | 0.0000 |
| Shared global state | 0.0843 | 0.0843 | 0.0843 |
| Local receptor only | 0.0424 | 0.0047 | 0.0109 |
| Interacting multiscale state | 0.3043 | 0.0570 | 0.0055 |

The multiscale mechanism produced a much more cue-specific difference (reported Pip/kettle ratio 55.43). After four unrelated events and 30 seconds of silence assessed using elapsed-time decay, 57.2% of the initial Pip difference remained. The global comparison produced 18.7%.

A separate controlled silence experiment asked whether reactivating memories could change their functional disposition through interactions among assemblies. At the endpoint, after silence and unrelated events with no new Pip input, the difference in slow state between intact and severed-coupling conditions was 0.0286 for Pip and 0.0020 for the kettle. A live 40-second zero-input fork experiment also observed four internal cascades and two synthesized latent payloads with coupling intact, versus none in five control branches.

These are encouraging mechanistic observations from small, synthetic tests. The cue-specific state difference is a property of the designed mechanism, not a measurement of feelings or semantic understanding. The separate silence experiments probe a narrower question: whether internal interactions contribute to persistent state change without new sensory evidence.

**Where simpler approaches win.** On a short disjoint story (*Pinehollow*), an ordinary online gated recurrent baseline achieved a lower one-step cosine error than the multiscale mechanism (0.4259 vs 0.4359). Across eight fresh short cold-start runs, the multiscale and disabled variants were almost indistinguishable (0.4087 vs 0.4088 mean error). Earlier purported checkpoint forks were found to have started cold; the team retained those results under their corrected description and performed genuine forks. Three subsequent matched-prefix fork seeds gave promising directional results for the intact mechanism, but the forecast counts differed between arms, limiting causal attribution.

Read the [C06 report](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_06_REPORT.md) (executive summary and §2), [disposition laboratory source](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/v4/apps/v4_eval_c06_disposition_lab.cpp), [baseline evaluation](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/v4/apps/v4_eval_c06_baselines_and_expr.cpp), and [compact evidence](https://github.com/olostan/SynapticContinuum/tree/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/campaign06_evidence/) for the full comparisons, controls and limitations.

## What runs where?

```text
Experience (e.g. story observations)
         |
External encoder / precomputed vectors
         |
         v
Native medium: latent trajectories, adaptive memory,
local assemblies <-> wider modulation, internal activity
         |
         v
Observation, stored state, comparisons and controlled forks
```

Inputs can carry priors from a pretrained encoder. The native CPU/CUDA/Metal runtime evolves the resulting latent state, including during silence. Vivarium provides observation and controlled intervention; optional external model interfaces can be attached separately. The Pip mechanism test uses supplied vectors, and the C06 native-expression experiments did not attach a live language-model verbalizer.

Related foundations include [complementary learning systems](https://pubmed.ncbi.nlm.nih.gov/7624455/) (McClelland, McNaughton & O'Reilly, 1995), which distinguish fast and slower forms of memory acquisition and consolidation, and [activity-silent working memory](https://pubmed.ncbi.nlm.nih.gov/26051384/) (Stokes, 2015), which motivates considering latent state as well as ongoing activity. Our computational hypothesis is about the causal contribution of native, experience-dependent internal processes to subsequent organization; conventional recurrent and associative memory systems may account for some or all of the observed effects.

## Other results

| Investigation | Starting point | Finding or open question |
| --- | --- | --- |
| Endogenous activity | [Campaign 03](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_03_REPORT.md) | A 95-minute reference lifetime included silence windows; a confounded transfer pilot was downgraded. |
| Selective memory access | [Campaign 04](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_04_REPORT.md) | Controlled tests examine retrograde reactivation and conventional alternatives. |
| Selective inquiry | [Campaign 05](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_05_REPORT.md) | Two target hits in six selective attempts versus zero in six random attempts, with worse resolution error when selective inquiry interfered with ongoing experience. |
| Learned dispositions and silence | [Campaign 06](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/docs/CAMPAIGN_06_REPORT.md) | The Pip tests above, with selective history effects and limitations against standard baselines. |

This introduction is anchored to the [accepted Campaign 06 revision](https://github.com/olostan/SynapticContinuum/tree/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa) ([PR #114](https://github.com/olostan/SynapticContinuum/pull/114)). It is an internally reviewed exploratory research snapshot; independent replication and external scientific assessment remain outstanding.

## Examine or reproduce the work

The [v4 runtime](https://github.com/olostan/SynapticContinuum/tree/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/v4) and [Makefile](https://github.com/olostan/SynapticContinuum/blob/8d4ecc9477d317a61f80fcb0eaed13aeba19dfaa/v4/Makefile) are available. From a checkout of the reference revision, `make -C v4 check-headers` checks the build headers.

A self-contained, single-command CPU reproduction of a narrow claim is the next publication-artifact priority in [issue #115](https://github.com/olostan/SynapticContinuum/issues/115). The existing disposition lab is a candidate; publication preparation must package shareable input vectors, controls, source/configuration and exact expected measurements, check it on a fresh machine, and state the build and run times. Some existing experiments still depend on local inputs or raw telemetry that are not in Git.

## Research notebook

- [Vision](VISION.md), [theory](THEORY.md), [foundations](FOUNDATIONS.md), [research atlas](ATLAS.md)
- [Vivarium](VIVARIUM.md), [research method](RESEARCH_METHOD.md), [experimentation protocol](EXPERIMENTATION.md), [agent operating instructions](AGENTS.md)
- [Roadmap](ROADMAP.md), [ideas](ideas/README.md), [literature and sources](SOURCES.md), [research landscape](RESEARCH_LANDSCAPE.md), [research fleet](RESEARCH_FLEET.md)
- [Experiments](experiments/), [findings](research/findings/), [notes](notes/), [archive](archive/) (including early [prototypes](archive/prototypes/))
- [Collaboration](COLLABORATION.md) and [selected historical contribution record](docs/RESEARCH_CONTRIBUTIONS.md)

The [December 14 transition record](notes/2026-12-14-morphogenetic-era.md) and [earlier README](https://github.com/olostan/SynapticContinuum/blob/6899866f6b6a6a375bc0e7281b8eb98905cbae49/README.md) describe earlier iterations. The full repository history includes abandoned proposals, corrections and negative evidence.
