# I55 — Reciprocal Functional Dispositions, Overlapping Dynamic Assemblies (Simmball Field), and Native Prelinguistic Expressive Initiative

**Status:** Proposed, implemented (`V4SF v6`, `V4C2 schema=13`), and experimentally evaluated in V4 Campaign 06 (*The Developing Individual*, `#113`, `2026-12-26`, branch `feat/v4-dev-campaign-06`). Builds on [I54](epistemic-tension-and-nonlinguistic-inquiry.md), [I53](acquired-law-selection-and-metaplasticity.md), [I52](content-conditioned-significance-and-retrograde-revival.md), [I01/I02](modulation-overlapping-regions-and-radial-prototypes.md), [I22](endogenous-itinerancy-mood-and-volition.md), [I29](temporal-validity-and-experiential-reevaluation.md), and [endogenous-expressive-activation.md](endogenous-expressive-activation.md). No claim of subjective experience or human emotion.

## Scientific Question

How can accumulated, unlabeled lived experiences change not only *what* Continuum predicts, but *what matters to it*, *how it thinks* (its attractor landscape, memory accessibility, computational law mixture, and willingness to explore), and *when it initiates a prelinguistic expressive event* — such that:
1. Two individuals from a common root with divergent histories (e.g., predictable reassuring vs. erratic startling interactions with the same entity) respond differently to the **identical neutral observation**, while leaving unrelated entities selective rather than globally smeared;
2. The acquired disposition persists across unrelated mundane events and genuine silence;
3. Subsequent reassuring experiences revise the *present* disposition without erasing the earliest strong historical trace (`m_hist`); and
4. Overlapping local assemblies emit compact collective signals into a wider field and across sparse learned couplings to evoke receptive computation elsewhere and receive return modulation (Hofstadter's *simmball* / I01–I02 intuition), all within a warp-uniform GPU-compatible L2-resident contract?

## Competing Mathematical Laws (`DispositionLaw` inside `V4SF v6`)

Rather than assuming a single architecture, we implement four directly comparable laws inside `SignificanceField::ContextBank`:
- **`DISP_OFF`:** C05 `V4SF v4` baseline (zero disposition/assembly coupling).
- **`DISP_GLOBAL_ONLY`:** Bank-global 4D momentum vector $M_{\text{wide}}(t) \in [-1,1]^4$ only (zero local assembly states, zero learned receptors).
- **`DISP_RECEPTOR_ONLY`:** Learned per-assembly 4D receptor vectors $r_k \in [-1,1]^4$ reading a single global $M_{\text{wide}}(t)$ (no distinct evolving local $m_k$, no cross-assembly $C_{jk}$).
- **`DISP_MULTISCALE_FULL` (Unified Candidate):** $K \le 12$ overlapping dynamic `AssemblySlot`s per isolated `(scope_bucket, time_domain_id)` bank:
  1. **Soft Overlapping Radial Membership:** $a_k(z) \propto \exp(4.0\, (\langle x_q, p_k \rangle - 0.25))$ for all assemblies with similarity $> 0.25$ (simultaneous multi-assembly overlap, not winner-take-all).
  2. **Unnamed 4D Dual-Timescale Functional Coordinates (`m_fast`, `m_slow`, `m_hist`):** Self-calibrated against bank baseline `ema_meta_err` (zero hardcoded emotion labels): `[0]` predictability momentum (Eldar et al. 2016), `[1]` volatility/epistemic tension, `[2]` grounded familiarity/comfort, `[3]` macro$\to$micro + sparse cross-assembly reciprocal return. Once an assembly acquires a strong initial disposition (`exposure_count >= 3, ||m_slow|| >= 0.18`), `m_hist` is frozen to preserve historical memory while subsequent experiences revise `m_slow`.
  3. **Simmball Micro$\leftrightarrow$Macro Reciprocal Coupling:** Active assemblies emit compact 4D summaries into wider field $M_{\text{wide}}$ ($\tau=30\text{s}$) and learn sparse lagged-Hebbian directional couplings $C_{j \leftarrow k}$ ($12\times 12$, pruned below `|0.02|`), returning $\Delta m_j^{\text{ret}} = \tanh(r_j \odot M_{\text{wide}} + 0.55 \sum_{k \neq j} C_{jk} a_k^{\text{prev}} m_k^{\text{eff}})$.
  4. **Reciprocal Functional Effects on Computation:**
     - Feeds evoked 4D disposition into `MetaLawRouter` (`cond[14]`, `theta_meta[6×14]`) and `theta_plast[2×14]`.
     - Shine-inspired dynamic attractor temperature $\tau_{\text{eff}} = \text{clamp}(\tau_0 \exp(0.45\, m_{\text{loc}}[1] - 0.30\, m_{\text{loc}}[0]), 0.35, 1.60)$.
     - Selective memory/frontier priority boost and inquiry willingness multiplier (`inquiry_mult`).
     - **Native Prelinguistic Expressive Initiative (`query_native_expression`):** Non-mutating, event-driven efference-copy habituated drive (`0.000000` poll-cadence invariance) emitting content-bearing `(assembly_id, drive, local_m, wide_m, hist_m, payload_z256, anchor_release_seq)` events with legitimate quiet abstention and full checkpoint refractory continuity (`V4SF v6` + `V4EP v2`).
  5. **Emergent Multi-Assembly Silence Relaxation (`endo_update_assemblies_locked`, `V4SF v6`):** During genuine silence (ZERO new external sensory input), retrograde revival of a dormant memory drives a $T=5$-step coupled multi-assembly dynamical field relaxation over both learned $C_{jk}$ and sparse semantic prototype affinity ($\text{sim}_{kj} > 0.28$) with lateral competition and self-anchored equilibrium settling (zero hardcoded reinterpretation rules). Coherent cross-assembly shifts durably consolidate into `m_slow` (surviving 30s+ genuine quiet and subsequent unrelated events) while write-once per-assembly `m_hist` remains bit-exact immutable (`max_L2_drift = 0.000000`). Co-active coalitions form brand-new transitive `C_couple` edges via Hebbian plasticity, bridge `W_endo_256`, and emit a coalition-attractor expressive payload weighted by $a_j^{(T)}(0.30 + \|\Delta_j\|)$ (`revival_origin_kind = 4`, `"c06_endo_synth_expr"`). Severing $C_{jk}$ eliminates silence cascades, transitive discovery, and synthesized payloads (`0`).
- **`SHAM_DISP`:** Compute-matched permuted/random disposition control.

## Nearest Published Antecedents & Falsifiers

- Eldar, Rutledge, Dolan & Niv (2016, *Trends Cogn. Sci.*, mood as representation of momentum); Shine et al. (2019/2021, *Nat. Neurosci.*, neuromodulatory gain reshaping attractor landscapes); Gershman et al. (2017, *eLife*, latent-cause extinction/renewal); Marder (2012, receptor heterogeneity); Hofstadter/Mitchell Copycat/Metacat (*simmball*).
- **Falsifiers:** (1) `DISP_GLOBAL_ONLY` or `DISP_RECEPTOR_ONLY` matching `DISP_MULTISCALE_FULL` on target-vs-unrelated selectivity and silence persistence; (2) surgical `DISP_LOCAL_M_ONLY` transplant failing to causally transfer disposition between identical-cue twins; (3) severing $C_{jk}$ showing zero return-modulation difference; (4) `FICTIONAL_WORLD` leaking into `DIRECT_OBSERVED` (`> 0.0`); (5) GPU `sig_query_batch_kernel` failing exact mathematical parity or `racecheck` safety.
