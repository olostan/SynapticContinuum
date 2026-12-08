# Research idea commons — living seed index

Read this alongside [VISION](../VISION.md), [THEORY](../THEORY.md), [ROADMAP](../ROADMAP.md), [AGENTS](../AGENTS.md) and [EXPERIMENTATION](../EXPERIMENTATION.md). The ideas are competing hypotheses, not a backlog of mandatory implementations, a replacement for the roadmap, or evidence of cognition. Scientific source of truth for tested claims is frozen specifications, raw evidence and reviewed reports.

## Active and deferred design seeds (snapshot: 2026-12-07, SO08 Epoch 4 closeout, PR #61)

| ID | Seed | Status / next useful question |
|---|---|---|
| I01 | [Modulation, overlapping regions and radial prototypes](modulation-overlapping-regions-and-radial-prototypes.md) §1 | **Partial positive (2026-12-07, SO-08 E4 PR #61, `e67ef356`, `108101..108108`):** On 100% CLIP `SO08_FluidField`, localized regional `m_r(t)` (`disc_rev=+0.2433, quiet=1.000, m_swap_flip=+0.0226`) beat `GLOBAL_MOD_D (+0.0455)`, capacity-matched `GLOBAL_MOD_MATCHED (+0.1488, quiet=0.750)`, and `NO_FEEDBACK_M (+0.0355)` at `N=512` and `N=1024`; however single-group reversion of `regional_mod` params did not degrade composite (`+0.044`) and dual-context `disc_ctx_min` remained negative (`-0.125`). |
| I02 | [Fluid and overlapping regions](modulation-overlapping-regions-and-radial-prototypes.md) §2–3 | **Partial positive (2026-12-07, SO-08 E4 PR #61, `108101..108108`):** Overlapping fluid regions `U_ir(t)` beat `HARD_PARTITION` (`+0.2433` vs `+0.0416`, `quiet 1.000` vs `0.466`), and `REVERT_FLUID_REGIONS` causally degraded composite (`-0.0798`); full split/merge and positive sensory 2-hop recombination remain open. |
| I03 | [Radial prototypes](modulation-overlapping-regions-and-radial-prototypes.md) §4 | **Partial positive (2026-12-07, SO-08 E4 PR #61, `108101..108108`):** Top-2 causal drifting radial prototypes `c_r(t)` beat `FIXED_PROTO (+0.0296, quiet=0.000)` and `NO_PROTO (+0.1242, quiet=0.000)`, and `REVERT_RADIAL_PROTOS` causally degraded composite (`-0.1566`); non-revision sensory composition (`disc_2hop`, `disc_ctx_min`) remains open. |
| I04 | [Unprompted traceability and publication](modulation-overlapping-regions-and-radial-prototypes.md) §5–7 | Partial checkpoint parity (`0.0` CPU resume diff, SO-08 E1–E3); actual causal silent trajectories (`ELAPSED_PASSIVE` near `INTACT` in E4), runtime/replay distinction, and reproducible public artifacts remain open. |
| I05 | [Developmental rule growth](developmental-rule-growth.md) | **Scoped positive + withdrawal evidence (2026-12-07, SO-08 PR #61):** E1–E3 structured-ensemble rule search/transfer (`ac66a397`); E4 100% CLIP `SO08_FluidField` CMA-ES beats default (`+0.2433` vs `-0.0385`) and retains revision on disjoint unseen CLIP World 2 after optimizer withdrawal (`+0.2247` persistent / `+0.2233` fresh vs default `-0.0462` & withdrawn GRU `+0.0793`). Sensory 2-hop/ctx and locally learned rule functions remain open. |
| I06 | [Adaptive education](developmental-rule-growth.md) | SO-08 E1–E3 surrogate `FastSimContinuum` TSCL vs shuffled null (`0.6354` vs `0.6406`); deferred in E4 — actual substrate education, local feedback, LLM-generated reproducible experiences and withdrawal remain open. |
| I07 | [Latent linguistic expression](latent-expression-and-multimodal-continuum.md) | **Mixed / Gate G5 OPEN (2026-12-07, SO-08 E4 PR #61, `108105..108108`):** Real persistent C++ IPC + saved `.pt` frozen `Qwen3-0.6B` L22 runtime verified (`qwen_invoked_quiet=0`, `quiet=1.000`, `225.2` concurrent ticks during gen), and `p_speak` separated alerts (`0.57–1.00`) from quiet (`0.014`); however all 3 sealed v2 holdouts scored `alert_exact_acc=0.000` (`poolg_mode == "Rest"` suppressed firing; weak sensory cue separation on `fluid_default`). |
| I08 | [Independent multimodal ports](latent-expression-and-multimodal-continuum.md) | Single-modality 100% continuous frozen CLIP port verified end-to-end (ZERO `set_ens`) in SO-08 E4 (`SO08_FluidField` & `SO08_HeteroRecurrent`); simultaneous multimodal audio+vision+text lifetimes and crossmodal recombination remain open. |
| I09 | [Inherited receptive geometry](receptive-geometry-and-dynamical-inheritance.md) | **Tested head-to-head (2026-12-07, SO-08 E4 PR #61, `108101..108108`):** `REVERT_RECEPTIVE_REC` was the largest causal driver in `SO08_FluidField` (`-0.2508`), while pure non-region `SO08_HeteroRecurrent` (`STATIC_GEOM`/`SHUFFLED_GEOM` near `INTACT`) trailed `SO08_FluidField` on CLIP (`disc_rev -0.002` vs `+0.243`); richer adaptive receptive rewiring remains open. |
| I10 | [History-sensitive diversity](receptive-geometry-and-dynamical-inheritance.md) | Deferred in SO-08 E4: multiscale history changing reception, habituation, attraction and priority without scheduler or novelty-only reward remains open. |
| I11 | [Dynamical inheritance](receptive-geometry-and-dynamical-inheritance.md) | SO-07 `TRAJ1` specific negative; deferred in SO-08 E4 — same-layer trajectory relations, temporal motifs and transferable learned local law priors remain candidates. |
| I13 | [Regenerative media and evolving local programs](regenerative-media-and-evolving-local-programs.md) | **Tested head-to-head (2026-12-07, SO-08 E4 PR #61, `108101..108108`):** 4-primitive local plasticity programs in `SO08_HeteroRecurrent` achieved `+0.0517` `disc_2hop` on synthetic latents (beating `HOMO_RULE +0.0097`) but trailed `SO08_FluidField` on real CLIP (`disc_rev -0.002` vs `+0.243`); richer local program mutation/copying remains an open alternative. |
| I12 | [Intrinsic exploration and practical vision](intrinsic-exploration-and-practical-vision.md) | Deferred in SO-08 E4: useful self-initiated exploration/play, revisiting, declining/rest, real-world engagement and continued learning remain open. |

The detailed papers preserve the substantive text of the recent discussion seeds from [issue #38](https://github.com/olostan/SynapticContinuum/issues/38), including literature, controls, provenance and earlier campaign references. See also the [original broad substrate charter #38](https://github.com/olostan/SynapticContinuum/issues/38) for warm-state preparation, topology, heterogeneous local programs, program copying/reinforcement and resource/scale hypotheses. These historical directions remain discoverable, not current execution authority. [SO08 charter #60](https://github.com/olostan/SynapticContinuum/issues/60) governs SO08; [PI review #61](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884) establishes initial evidence scope and outstanding implementation gaps.

## Earlier standalone idea papers — retain as alternatives

- [Adaptive plasticity and guardrails](adaptive-plasticity-and-guardrails.md)
- [Communication as activation](communication-as-activation.md)
- [Developmental communication](developmental-communication.md)
- [Dynamic routing](dynamic-routing.md)
- [Latent cellular automata](latent-cellular-automata.md)
- [Persistent state and speech](persistent-state-and-speech.md)
- [Pretrained retrofit](pretrained-retrofit.md)
- [Sensory substitution and learned ports](sensory-substitution-and-learned-ports.md)
- [Spontaneous social behavior](spontaneous-social-behavior.md)
- [Stability and adversarial hypotheses](stability-and-adversarial-hypotheses.md)
- [Temporal connection memory](temporal-connection-memory.md)

Also consult [historical notes](../notes/), [research findings](../research/findings/), [ATLAS](../ATLAS.md) and [SOURCES](../SOURCES.md). This is an index of the recovered recent seeds and existing papers, not a claim every private conversation has been recovered.

## Maintenance agreement

1. When an owner or researcher introduces a materially new mechanism, hypothesis, unresolved objection or promising literature-derived seed, capture its substance in a versioned idea paper (new file or existing relevant paper) and link it here. GitHub comments/chat alone are not durable project documentation.
2. Include provenance/date, status/scope, hypothesis, comparison/falsifier, known evidence/limitations, and source links. Separate aspirations from mechanisms and observed results. Do not retroactively edit frozen artifacts or erase negatives. No mandatory long template.
3. At every campaign start, review the index and relevant papers; record in the campaign agenda which seeds are considered, selected, deferred or superseded and why. Use stable IDs or explicit file/section links. Consideration is required, execution is not.
4. At closeout, update the relevant seed status or add a dated evidence pointer with experiment/PR and scope. Preserve unresolved alternatives, including those outside the currently preferred architecture. Do not equate structural check success or optimization score with passing a scientific gate.
5. Keep this index discoverable from AGENTS and the repository entry point. If a seed exists only in comments or a local/unpushed discussion, bring it into the next relevant PR; do not wait for a future campaign to rediscover it. Record gaps explicitly. New seed documents never authorize compute, extension or merge.
