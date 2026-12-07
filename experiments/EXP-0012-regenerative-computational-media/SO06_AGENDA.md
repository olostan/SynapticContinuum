# EXP-0012 SO-06 — Autonomous Research Agenda & Living Hypothesis Ledger

- **Charter:** `olostan/SynapticContinuum#56` (8-hour soft horizon, dual-GPU M5 Pro + Gamian RTX 4050)
- **Infrastructure Reference:** `olostan/SynapticContinuum#55`
- **Accepted Base `main` SHA:** `c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1` (SO-05 PR #54 merged)
- **Campaign Branch:** `experiment/exp-0012-so06-autonomous-continuum`
- **Campaign Start (`T0`):** `2026-12-07T08:14:36Z` (`00:14:36 PST`)
- **Absolute Heavy Cutoff (`T0+480m`):** `2026-12-07T16:14:36Z` (`08:14:36 PST`)
- **Closeout Cutoff (`T0+495m`):** `2026-12-07T16:29:36Z` (`08:29:36 PST`)
- **Live Status File (coordinator-local, outside repo):** `/Users/olostan/.cache/synaptic-continuum/SO06/so06-20261207/SO06_STATUS.md`

## Initial Scientific Assessment (Post-SO-05)
- **S1 / G1:** `PROVISIONAL` — sufficient to support S2/S3; repair substrate defects only as exposed.
- **S2 / G2:** `OPEN` (strong partial) — blocked by (1) host-injected 100-step random bumps and 63–86% uncut recall degradation in `SO05_2D_STP_v11`; (2) external host `PortDynStateK` EMA/clock controller, seeded preferences, and differential pre-exposure (not isolated `w_e` transplant) in Bridge 2/3.
- **S3 / G3:** `NOT ASSESSED` — SO-05 unwhitened char-trigram random-projection pilots were null; real frozen pretrained encoders are cached locally (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `Qwen3-0.6B`) and ready for whitened/sparse sensory adapter experiments.

## Epoch 1 Parallel Research Agenda (Dual-GPU + `/swarm` Hydrogen Researchers)
1. **Workstream A (`s2-thought`, M5 Pro):** Diagnose uncut recall loss in `v11`, eliminate host-injected bumps via genuinely endogenous spatiotemporal dynamics (`idle_sw == 0`), achieve non-destructive offline/online synthesis with intact-world utility and direct-edge lesion verification.
2. **Workstream B (`s2-initiative`, M5 Pro):** Replace external `PortDynStateK` EMA/clock controller and seeded preferences with substrate-embedded choice & endogenous dwell timing; demonstrate true isolated `w_e`-only transplant vs fast-state transplant causality and superior downstream learning over `UniformRandom` / `ArgmaxNovelty`.
3. **Workstream C (`s3-perception`, M5 Pro / Gamian):** Build a real-modality temporal/cross-modal perception bridge using frozen pretrained encoders + whitened/sparse learned sensory adapter; beat encoder-only, passive episodic retrieval, linear probe, and shuffled-feature controls on held-out unseen combinations while proving causal impact on subsequent autonomous internal activity.
4. **Workstream D (`cuda-infra`, Gamian RTX 4050):** Harden `so06_watchdog.py` (fixing SO-05 closeout gaps), build portable `so06_remote_runner.py`, and certify a portable SoA CUDA C++ engine (`CUDA_ARCH?=sm_89`, `--fmad=false`, `compute-sanitizer`, 1-step parity, batch isolation) so Gamian executes disjoint scientific arms concurrently with M5 Pro.

## Rolling Epoch Strategy (Epochs 2–5)
- **Epoch 2 (~T+45m–T+150m):** Integrate winning S2 mechanisms into a single un-scaffolded continuous medium; port active hot law to Gamian CUDA; run disjoint dual-GPU discovery & scaling; iterate S3 real-perception adapter + temporal/cross-modal learning.
- **Epoch 3 (~T+150m–T+280m):** Freeze prospective SO-06 Wave 1 specifications (`SO06_SPEC_W1.md`) and run sealed holdouts on untouched roots (`106001+`) split cleanly across M5 Pro (Metal) and Gamian (CUDA) with matched controls on the same backend. Simultaneously launch **S4 (Continuous Education & Grounding)** and/or **S5 (Bounded Expression / Unsolicited Communication)** exploratory probes if S2/S3 bridges clear their causal checks.
- **Epoch 4 (~T+280m–T+420m):** Deepen S4/S5 breakthroughs or close any exposed S2/S3 blockers; freeze Wave 2 (`SO06_SPEC_W2.md`) and run sealed holdouts on fresh independent roots (`106101+`).
- **Epoch 5 (~T+420m–T+480m + 15m closeout):** Independent skeptical audit by Hydrogen auditor, programmatic table generation, SHA-256 manifest, final reconciled `SO06_REPORT.md`, and `READY FOR SCIENTIFIC OBJECTIVE REVIEW`.
