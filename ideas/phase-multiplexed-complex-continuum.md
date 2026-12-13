# I30 — Phase-Multiplexed Complex-Valued Continuum (Kuramoto-Predictive Field)

- **Date:** 2026-12-13
- **Provenance:** Derived during EXP-0012 SO-14 (Issue #75, Track C) by Neon and Hydrogen Collaborator C following forensic diagnosis of why positive rate-coded substrates (`HFC`, `PC_FIELD`, `CEF`, `SC13`) collapse under concurrent hypotheses and exogenous interruption (`SO13_REPORT.md`, Track C1).
- **Status / Scope:** Exploratory theoretical & Metal GPU dynamical prototype in SO-14 Track C2 (prospective sealed confirmation pending). Not an adopted architecture or roadmap gate pass.
- **Related Seeds:** [I01–I02](modulation-overlapping-regions-and-radial-prototypes.md), [I22](endogenous-itinerancy-mood-and-volition.md), [I28](activity-silent-facilitation-and-causal-branching.md), [I29](temporal-validity-and-experiential-reevaluation.md).

---

## 1. Scientific Motivation: The Positive Rate-Coded Single-Winner Bottleneck

Every native dynamical substrate tested in EXP-0012 through SO-13 (`DMF`, `HFC`, `PC_FIELD`, `CEF`, `SC13`) represents unit activity as a **non-negative real scalar** $a_i(t) \ge 0$ regulated by subtractive global or lateral inhibition (`-g_inh * mean(a)`). Under non-negative scalar dynamics, global inhibition mathematically enforces **winner-take-all competition**:
1. Introducing a second active hypothesis $B$ while hypothesis $A$ is active increases `mean(a)` and extinguishes $A$.
2. An exogenous interrupter $I$ actively suppresses $A$, forcing reliance on fragile secondary traces (`u_fac`) that can be hijacked by the interrupter itself (`I31`).
3. Preserving historical regimes across `A -> B -> A` (`I29`) requires either discrete context slots or separate weight banks because a single scalar state vector cannot simultaneously multiplex multiple competing possibilities.

This directly bottlenecks SynapticContinuum's north star ([VISION.md](../VISION.md)): sustaining **many overlapping, interacting possibilities** concurrently without erasing prior internal activity.

## 2. Proposed Mechanism: Complex-Valued Oscillatory Field with Shunting Inhibition

Represent each unit $i \in \{1, \dots, N\}$ as a complex-valued state $z_i(t) = r_i(t) e^{i\theta_i(t)} \in \mathbb{C}$, where:
- **Amplitude** $r_i(t) = |z_i(t)|$ encodes local salience/activation strength.
- **Phase** $\theta_i(t) = \arg(z_i(t))$ binds co-active units belonging to the same hypothesis, temporal regime, or internal thread without requiring predefined slots.

Local dynamics combine complex associative recurrence, **activity-gated shunting global inhibition** (preventing spurious anti-phase seeding of silent units), and cubic amplitude saturation (Stuart–Landau / Kuramoto normal form):
$$\frac{dz_i}{dt} = \left(g_{\text{rec}} \sum_j W_{ij} z_j - g_{\text{inh}} \frac{r_i}{r_i + \epsilon} \bar{z} + I_{\text{ext}, i}(t)\right) - \gamma z_i - \beta |z_i|^2 z_i, \quad \bar{z} = \frac{1}{N} \sum_k z_k$$

### Key Emergent Properties
1. **Self-Organized Phase Multiplexing:** Because global inhibition acts on the complex mean $\bar{z}$, two active assemblies $A$ and $B$ naturally repel in phase toward antipodal separation ($\Delta\theta = 180^\circ$, $\bar{z} \to 0$), and three active assemblies ($A, B, I$) self-organize into $120^\circ$ phase multiplexing ($\bar{z} \to 0$) — **canceling mutual global inhibition without extinguishing any assembly**.
2. **Activity-Gated Shunting Control:** Weighting global inhibition by $r_i / (r_i + \epsilon)$ ensures silent unpresented assemblies ($r_i = 0$) remain strictly silent ($R_{\text{decoy}} = 0$) rather than being spuriously driven into anti-phase oscillation.
3. **Hardware Fit (M5 Pro Unified Memory / Metal GPU):** Complex vector-matrix updates are memory-bandwidth-bound and map directly onto Apple M5 Pro's 300 GB/s unified memory via runtime-compiled Metal compute kernels (`MTLResourceStorageModeShared`).

## 3. Nearest Published Antecedents
- **Kuramoto (1975) / Stuart–Landau oscillators** & phase-coupled associative memories (Nishikawa et al., 2004; Hoppensteadt & Izhikevich, 1999).
- **Binding by synchrony / phase-multiplexed working memory** (Lisman & Jensen, 2013, *Neuron*, theta–gamma neural code; Singer, 1999).
- **Complex-valued neural networks & phasor associative memories** (Plate, 1995; Reichert & Serre, 2014; Frady & Sommer, 2019).

Originality in SynapticContinuum is **not** claimed for complex oscillators in isolation, but tested for whether local phase multiplexing resolves the concrete rate-coded interference and interruption-wipeout bottleneck observed in SO-12/SO-13.

## 4. Falsifiers & Known Failure Boundaries
1. **Overlapping Non-Orthogonal Assemblies:** When assemblies $A$ and $B$ share a substantial fraction of units (e.g., 25% overlap), shared units cannot simultaneously occupy two distinct phases — measuring exact degradation under controlled overlap is mandatory.
2. **Same-Phase Exogenous Interrupter:** If an interrupter arrives with $\theta_I \approx \theta_A$, does phase repulsion separate them or does $I$ merge with / overwrite $A$?
3. **Capacity Limit (Phase Crowding):** A 1D phase circle $S^1$ can only cleanly multiplex a small number ($M \approx 3\text{--}6$) of simultaneous assemblies before phase noise causes synchronization collapse (mirroring working memory's ~4-item capacity limit).
4. **Control Comparison:** Must beat an equal-$N$, equal-coupling `RATE_CODED_CONTROL` with identical shunting inhibition and an unpresented `R_decoy` negative control, with verified CPU↔Metal numerical parity.

## 5. Evidence Pointers
- **SO-14 Track C2 Discovery (`src/so14_track_c2_metal_phase.mm`, 2026-12-13):** At `N=4096, T=2000` on Apple M5 Pro Metal GPU (`192.0 GB/s`, `18.8x` vs 1t CPU at `N=1024`, CPU↔Metal `max_abs_diff = 5.96e-8`), `PHASE_COMPLEX_FIELD` preserved both $A$ and $B$ (`cos_A=1.000, cos_B=1.000, R_decoy=0.000`, exact `120.0 deg` 3-way phase multiplexing) across a 1.6x exogenous interrupter and 650 quiet ticks, whereas `RATE_CODED_CONTROL` suffered complete wipeout (`cos_A=0.000, cos_B=0.000`). Adversarial overlap & same-phase stress tests and sealed confirmation pending.
