# EXP-0006 — Principal Researcher Critical Review Checklist

**Status: READY FOR INDEPENDENT SCIENTIFIC DESIGN REVIEW (2026-12-03 refresh).**
Give **GO / CHANGES REQUESTED / NO-GO**, cite exact document sections, and require concrete fixes for any gap. Do not approve implementation merely because the design package is thorough.

## 1. Design Acceptance Checklist
1. **Primary question & falsification ([SPEC.md](SPEC.md) §1):** Are the one-sentence primary question and one-sentence falsification sharp, falsifiable, and centered on ONE continuously maintained learner across a chronological lifetime? Does the design explicitly treat a null result (`B3_gru_online` / `B4_gru_replay` wins) as a valid scientific outcome?
2. **World & 5-layer provenance ([WORLD.md](WORLD.md) §1–6):** Can a human hand-verify `G1`, `G1b`, `G2`, and `G3` from the written rules? Are impossible actions recorded as `INVALID` rather than silently re-rolled? Do the deliberately failing leak tests actually catch hidden-parent leaks, seed-only template overlaps, and mutating probes?
3. **Exact state contract & online updates ([STUDENT.md](STUDENT.md) §1–3):** Are `(h, m, p, W, theta_opt, M_ep, E, rng, step_meta)` unambiguously separated? Is the distinction between online gradient updates (`W`, `theta_opt`) and local plasticity (`p`, `E`) exact? Are hidden episode resets forbidden across the Gate 1 stream?
4. **Fair baselines & anti-straw-man memory ([STUDENT.md](STUDENT.md) §4, [SPEC.md](SPEC.md) §4):** Do `B3_gru_online`, `B4_gru_replay`, `B4_episodic`, and `S_persistent` receive identical masked observations, timestamps, and online feedback? Do `B4_gru_replay` (reservoir/surprise eviction) and `B4_episodic` (top-k sharpened + LRU/salience) genuinely eliminate EXP-0007's FIFO and dense-softmax-dilution straw-man weaknesses?
5. **Gate 1 chronological lifetime & reset ablations ([MEASUREMENT.md](MEASUREMENT.md) §2–4):** Does the `A → B → Mixed → Transfer & A/B Revisit` schedule test acquisition, contradictory revision, long-horizon interference, and retention? Are all required reset/interruption arms (`reset_fast_h`, `reset_slow_m`, `reset_plastic_opt`, `full_reset`, `bounded_replay` vs `oracle_replay`, `exact_crash_resume`, `sim_pause` vs `hidden_world_advance`) specified on identical streams?
6. **Boundary-aligned causal interventions ([MEASUREMENT.md](MEASUREMENT.md) §5):** Are state captures/injections aligned to the exact pre-step boundary with self-transplant parity `< 1e-5`, `I0_sham = 0.0`, matched future streams, and multi-offset evaluation (`k = 1, 2, 8, 32`)?
7. **Statistics & resource realism ([SPEC.md](SPEC.md) §5, [manifest.yaml](manifest.yaml)):** Is the experimental unit strictly one independent whole-lifetime trajectory (never correlated checkpoints)? Are M5 Pro 64 GiB / MLX + CPU reference budgets realistic, with zero Ollama/27B dependency in Gate 0/1?
8. **Gate discipline & handoff ([WORKPACKAGES.md](WORKPACKAGES.md), [PROMPT.md](PROMPT.md)):** Are Gates 2–5 cleanly deferred with explicit triggers? Does `PROMPT.md` give the Mac worker clear autonomy within Gate 0/1 while preserving hard scientific review gates?

## 2. Five Concrete Ways a Positive Gate 1 Result Could Be Misleading

Reviewers and execution engineers must actively audit for at least these five failure modes before accepting any apparent advantage of `S_persistent`:

1. **Last-Event Label Copying Disguised as Relational Prior Revision:**
   - *How it happens:* After the Phase A→B shift, a learner rapidly achieves high accuracy on Rule B probes simply by echoing the most recently observed surface cue or label within a short window, rather than updating its internal occluded-carry model.
   - *Safeguard:* [MEASUREMENT.md](MEASUREMENT.md) §3 requires reporting **delayed occluded probes (`d >= 8` distractors)** separately from immediate-cue probes, plus checking `panel_A` retention without re-exposing Rule A cues.
2. **Artificially Weak Episodic / Replay Baseline (Straw-Man Competitor):**
   - *How it happens:* As observed in EXP-0007 H6, a FIFO-only buffer evicts Rule A deterministically after `M` steps, and dense unsharpened softmax dilutes retrieval across 1,000+ distractors, making a neural persistent learner look superior by comparison.
   - *Safeguard:* [STUDENT.md](STUDENT.md) §4 mandates strong `B4_gru_replay` (reservoir/surprise-stratified eviction) and `B4_episodic` (top-k sharpened retrieval + LRU/salience eviction), plus `B4_oracle_replay` as an explicit replay ceiling and full byte/FLOP Pareto accounting.
3. **Hidden Leakage via Transductive Normalization, Shared Utilities, or Privileged Features:**
   - *How it happens:* Computing feature mean/std across the full stream, accidentally passing `world_rule_version` or `parent_id` in an observation field, or giving one model exact numerical factors while another receives noisy/qualitative encodings (EXP-0007 H5 lesson).
   - *Safeguard:* 5-layer provenance separation ([WORLD.md](WORLD.md) §1), deliberately failing leak tests ([WORLD.md](WORLD.md) §6), and strict past-only/train-only normalization.
4. **Silent State Resets or Correlated Checkpoints Inflating Statistical Confidence:**
   - *How it happens:* Resetting `h`/`m`/`theta_opt` between interaction blocks turns a "lifetime" into independent short episodes; pooling 13 checkpoints from 1 trajectory as `N=13` samples fabricates narrow confidence intervals.
   - *Safeguard:* Single-instance continuity verified by monotonic `lifetime_obs_count` and state-hash lineage; bootstrap 95% CIs computed strictly over **independent whole-trajectory seeds** (`[11, 23, 37, 41, 53]`).
5. **Immediate-Readout Sensitivity Mistaken for Durable Causal Memory:**
   - *How it happens:* As in EXP-0007 Phase 1 H3, intervening on a state vector immediately consumed by the output head flips logits at `k=0` or `k=1` even when the state has no lasting influence on future inference or learning.
   - *Safeguard:* Boundary-aligned pre-step interventions evaluated across `k = 1, 2, 8, 32` future steps with `I0_sham` and verified self-transplant parity `< 1e-5` ([MEASUREMENT.md](MEASUREMENT.md) §5).

**Initial verdict requested for PR #16:** Scientific rigor, internal consistency, and execution readiness of the Gate 0/1 design only. [REPORT.md](REPORT.md) remains **NOT RUN**.
