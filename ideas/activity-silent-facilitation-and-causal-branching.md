# I28 — Activity-Silent Synaptic Facilitation & Causal Branching Lifetime Discriminator

- **Date:** 2026-12-13
- **Provenance:** Derived during EXP-0012 SO-13 (Charter [#73](https://github.com/olostan/SynapticContinuum/issues/73)) in response to the SO-12 authoritative PI reconciliation (`SO12_REPORT.md`) and literature on activity-silent working memory (Mongillo, Barak & Tsodyks 2008, *Science*) and offline awake replay (van der Meer & Bendor 2025, *TiCS*).
- **Status / Scope:** Tested in EXP-0012 SO-13 Waves 1–2 (`PR #74`, PI-reconciled): separate-process persistence seam and W2 washout residual cure (`maxWR <= 0.0081`) achieved, **but no complete closed causal loop established** (sham deep-displacement confound, W2A `H-W2.2` falsification, negative W2 resumption, pre-shift W2B fork, W2B `H-W2.4` post-shift failure for `SC13_FULL`). See `SO13_REPORT.md`.

## 1. Scientific Question
Can a continuing native medium sustain and resume an interrupted internal activity across an exogenous disturbance **without any host Boolean state flag or external cue re-presentation**, and can that endogenous activity causally steer voluntary experience selection to produce durable compositional reorganization?

## 2. Proposed Mechanism
1. **Presynaptic Activity-Silent Facilitation (`u_fac`):** Slow calcium-like facilitation ($\tau_{\text{fac}} = 48$ ticks) coupled to local E/I lateral competition and spike-frequency adaptation (`b_d`, $\tau_b = 28$ ticks) in `R_deep`. An exogenous interrupter suppresses the prior assembly's active firing via lateral inhibition, allowing the prior assembly's adaptation to recover while `u_fac` persists silently. Once the interrupter ends and fatigues, uniform background excitability selectively reignites the facilitated assembly.
2. **State-Conditioned Offline Consolidation:** Co-activity between `u_fac`-facilitated assemblies and self-selected physical consequences binds precursor and consequence assemblies in `W_dd` and `W_val` (protected by local mushroom-spine importance `imp_d`), persisting across a `120`-tick frozen-plasticity washout.
3. **Causal Branching Lifetime Discriminator:** At a preregistered quiet-interval eligibility condition, fork a full `Organism + World + RNG` snapshot into `INTACT`, energy-preserving `TRAJ_INTERVENE`, norm-matched orthogonal `SHAM_MATCHED`, and `YOKED_CROSS_REPLAY` (replaying `INTACT`'s realized sensory/physical stream into `TRAJ_INTERVENE`'s displaced state) to decompose exposure-mediated vs state-conditioned durable change.

## 3. Nearest Antecedents & Falsifiers
- **Antecedents:** Mongillo, Barak & Tsodyks (2008) synaptic theory of working memory; van der Meer & Bendor (2025) awake replay as offline fictive learning; Oudeyer, Kaplan & Hafner (2007) learning-progress intrinsic motivation (tested directly as `LP_EXPLORER` comparator); ordinary gated recurrent networks (`GRU_ONLINE`).
- **Falsifiers:** (a) Removing `u_fac` (`NO_FACILITATION`) does not degrade post-interruption resumption or closed-loop durable change; (b) `SHAM_MATCHED` produces equivalent choice/durable divergence to `TRAJ_INTERVENE`; (c) `washout_resid >= 0.05` (transient residual leakage); (d) `NO_SILENT_PLAST` matches `SC13_FULL` on durable change.
