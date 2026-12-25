# SynapticContinuum — Research Agent Guide

Start with [`CURRENT_STATE.md`](CURRENT_STATE.md) for the current V4 architecture, capabilities through Campaign 07, unintegrated prototypes, open challenges, and hardware fleet. This guide holds enduring governance and scientific principles only; historical campaign prompts and superseded materials live under [`archive/`](archive/) and `experiments/`.

## Required reading before new work

1. [`CURRENT_STATE.md`](CURRENT_STATE.md) — current V4 state and fleet summary.
2. [`VISION.md`](VISION.md), [`VIVARIUM.md`](VIVARIUM.md), [`RESEARCH_METHOD.md`](RESEARCH_METHOD.md), and [`EXPERIMENTATION.md`](EXPERIMENTATION.md) — north star, laboratory role, method, and experimental/provenance contracts.
3. [`THEORY.md`](THEORY.md), [`FOUNDATIONS.md`](FOUNDATIONS.md), [`ATLAS.md`](ATLAS.md), [`ROADMAP.md`](ROADMAP.md), [`RESEARCH_FLEET.md`](RESEARCH_FLEET.md), [`ideas/README.md`](ideas/README.md), and the actual reports/evidence relevant to your task.

## North star & developmental orientation

Ask whether a persistent, nonlinguistic, experience-grounded computational process can internally generate **many interacting possibilities**, explore and revise them without a prompt, acquire flexible probabilistic meaning from distributed experience, and learn which possibilities deserve limited resources via multidimensional significance/appraisal signals. No claim of subjective experience or consciousness.

- **Morphogenetic, heterogeneous era (2026-12-14):** Treat the system as a potential evolving field with heterogeneous and locally selectable laws, overlapping dynamic regions, activity-silent and durable memory, and morphogenesis. Do not mandate a universal propagation, plasticity, storage, or timing law. Vivarium is a laboratory for coexisting versioned candidates and controlled interventions, not the native executive. See [`notes/2026-12-14-morphogenetic-era.md`](notes/2026-12-14-morphogenetic-era.md).
- **Internal life, not reactive competence (2026-12-08):** Do not let recognition, labeling, QA, one-step prediction scores, or fluent LLM output displace persistent endogenous development. Ask what new internal activity, learned significance, history-sensitive modulation, or subsequent learning a mechanism enables. A system that legitimately stays quiet can be successful.
- **Experience-first predictive validation ([I50](ideas/experience-first-predictive-validation.md), 2026-12-22):** Prioritize independently unfolding experiences over bulk LLM knowledge import. Native Continuum generates predictions; actual outcomes supply prospective evidence; optional pretrained models appraise already committed predictions as fallible, separately attributed, asynchronous feedback — never authoring native forecasts, ground truth, or schedules.
- **Research-fleet breadth first (2026-12-23):** Follow **discovery → engineering → meaningful results → targeted confirmation/qualification**. Use multiple hosts/GPUs primarily to test *distinct* hypotheses, laws, and conditions in parallel rather than mirroring identical parity runs across CPU/CUDA/Metal during exploration. Defer cross-platform parity until a mechanism earns qualification. See [`RESEARCH_FLEET.md`](RESEARCH_FLEET.md).

## Governance & workflow

- **Roles (vendor- and model-independent; occupants are replaceable):** A human or AI researcher may occupy any role depending on capabilities and assignment.
  - **Project Owner & Research Collaborator (Valentyn):** launch authorization, hardware leases, vision, consequential decisions, and merges.
  - **Principal Research Investigator (PI) / Research Architect:** scientific direction, architectural coherence, critical review, and merge review (only with owner approval).
  - **Autonomous Scientific Co-Investigator:** independent research, hypothesis generation, adaptive solution discovery, and research coordination within an authorized charter.
  - **Research Worker:** delegated literature review, implementation, experimentation, monitoring, statistics, and documentation.
  - **Independent Scientific Reviewer:** adversarial scientific and architectural evaluation, separate from the implementer where feasible.
  - *Transparency:* Identify the actual providers, models, and tools used in specific research activities, reproducibility manifests, contribution records, and methodological disclosures.
- **Independent research authority within an authorized campaign:** An authorized campaign charter and resource envelope authorize adaptive investigation within scope — not merely a single pre-scripted run. The Autonomous Scientific Co-Investigator may independently derive, challenge, combine, and replace hypotheses and mathematical laws, consult literature and source code, select and execute successive investigations, and report findings as work progresses without requesting owner approval for each new investigation. A successful run, milestone, or pre-listed plan is a checkpoint, not an instruction to stop: while time and resource budget remain, proactively brainstorm and pursue additional, original, and even ambitious scientific directions without waiting to be asked what else to explore. Evaluate promising ideas both in isolation and integrated into the live continuum across multiple timescales (short and long runs, since mechanisms can succeed locally yet fail in integration or behave differently over long horizons), preserve negative results honestly, and keep following the evidence until the window closes or scientific avenues are genuinely exhausted. Ask the owner only for material scope or resource changes or consequential decisions (e.g., changing the north star, exceeding leases/budgets, merging to `main`).
- **Goal-directed solution discovery:** Experiments are instruments, not endpoints. Diagnose failures, compare alternative mathematical laws, and preserve useful partial solutions with scope, costs, and failure regimes. Preserve negative results and prospective held-out confirmation; never optimize benchmark proxies at the expense of the vision or alter sealed criteria.
- **Authorization & merge boundaries:** Outside an authorized campaign charter or hardware lease, do not launch runs, use GPUs, or alter project-level scientific direction without owner authorization. Never merge to `main` or commit large binaries/checkpoints. Work on a dedicated branch and open a reviewable PR.
- **GPU work on leased hosts:** On a host running [`resource-leased`](https://github.com/olostan/resource-leased), all GPU work goes through that one daemon, including legacy CUDA and PyTorch jobs outside `v4/`: for example `rlease acquire gpu0` before the job (restricted to that device) and `rlease release gpu0` after it. `v4` binaries and tools lease by themselves ([v4/docs/GPU_LEASE.md](v4/docs/GPU_LEASE.md)). Hosts without the daemon are unchanged.
- **Roadmap alignment:** Tie charters, status updates, reports, and reviews to [`ROADMAP.md`](ROADMAP.md) stage/gate, behavior enabled, remaining causal gap, evidence, and next opportunity.

## Core scientific expectations

1. **Label claim status clearly:** Separate enduring aspiration, scientific phenomenon, architecture hypothesis, engineering tool, prior art, and observed evidence (`proposed`, `published`, `reproduced`, `refuted`, `partial`, `unknown`).
2. **Pluralism & honest baselines:** Do not hardcode human words, object nodes, fixed semantic slots, or scalar "feelings". Do not prohibit symbolic, probabilistic, recurrent, or state-space baselines — allow simpler competitors to win.
3. **Temporal & epistemic hygiene:** Distinguish observed past fact, uncertain current belief, imagined future, and counterfactual. Distinguish truth probability from priority to investigate. Keep event logs/checkpoints separate from online neural memory.
4. **Semantic inheritance rule:** A frozen LLM's guess, embedding, feature, or distilled association is never independently observed world truth. Preserve provenance and defeasibility; distinguish advisor, borrowed representation, learned bridge, reused blocks, and distillation. Compare teacher-free, teacher-only, shuffled, and simple-memory controls.
5. **Causal attribution:** Treat verbalized chains as possible post-hoc explanations, not the forward algorithm. Test necessity/sufficiency with ablations, transplants, same-input/different-history contrasts, no-input development, and matched controls. Distinguish active activity, residual influence, and durable learned organization.
6. **Modulation & rigor:** Treat gain, inhibition, persistence, retrieval bias, learning, and compute allocation as candidate modulation pathways; test separately and together. Reject decorative charts, reward hacking, decoder-fabricated meaning, and unverified novelty. When reading prior work, read *actual* reports/specs and evidence rather than titles or single metrics.
7. **Scale discipline:** Separate **Track A (microscopic local mechanism checks)** from **Track B (scale/duration-dependent collective emergence)**. Never extrapolate impossibility from a small/short null without its conditions, and never scale a substrate that fails local update/conservation checks.
8. **Tiny worlds & limits:** Explain how findings on small/synthetic worlds could or could not extend to noisier lifelong experience. Report wall times, plasticity, learning state, idle activity, resource costs, and source versions separately.

## Durable records & provenance

- **Minimum research note (`notes/` or `ideas/`):** Question, proposed mechanism or counterargument, nearest prior art, falsifier, smallest distinguishing experiment with honest baseline, leak/decoder/probe controls, resource estimate, and status.
- **Durable idea capture:** Record material new research seeds (even if deferred or rejected) in `ideas/` and link them in [`ideas/README.md`](ideas/README.md). Chat and issue comments alone are insufficient.
- **Dataset provenance:** Follow [`EXPERIMENTATION.md`](EXPERIMENTATION.md#dataset-and-derived-feature-reproduction-contract-2026-12-07) — commit resolved generator configs/seeds, split rules, upstream model identities, hashes, and regeneration instructions. Never infer missing provenance.
- **Historical vs. active:** Treat `archive/`, `experiments/E001..E006`, `experiments/EXP-0001..0012`, and older campaign reports/run guides as **immutable historical evidence and protocols**, not active assignments. Do not retroactively relabel frozen artifacts.

## Reviewer challenge

> Critique any proposal as if its preferred implementation were wrong. Could a simpler recurrent, associative, symbolic, or probabilistic model match the observations with the same data and compute? Could a decoder, teacher, or simulator be reasoning on the learner's behalf? What causal intervention, calibration, retrospective revision, or long-lifetime comparison would change our belief — and what if the result is null?
