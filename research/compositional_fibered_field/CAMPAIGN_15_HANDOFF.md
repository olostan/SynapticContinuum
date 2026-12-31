# Scientific Handoff for Campaign 15 — *The Origin of Curiosity*

**Status:** Foundational architectural recommendation (`proposed`, not an accepted V5 and not an implementation checklist).  
**Purpose:** Synthesize Campaign 14 (`Continuum-F v3`) and the pre-Campaign-15 foundational investigation (`P1`, `P2`, `P3`, `D=256` real prose) into a coherent, falsifiable scientific direction for Campaign 15 without constraining its experimental freedom.

---

## 1. The Emerging Central Hypothesis

> **Central Hypothesis:** *Acquired understanding can change the space of meaningful computational operations accessible to an individual, thereby creating new developmental opportunities without further external stimulation.*

Why this matters: Campaign 14 proved that a persistent fibered medium (`Continuum-F v3`) can learn streaming dynamics without catastrophic forgetting, transport lenses in silence, and settle to 0 Hz earned quiet — yet it remains **predominantly reactive**. Once pairwise bridges between isolated charts finish eligible updates, the medium settles even where unresolved epistemic doubt remains. Adding noise, forcing continuous activation, or scheduling "thoughts" would violate the north star. Instead, **self-renewing developmental opportunities** should emerge when acquiring a new structural representation (a factor, regional trunk, or compositional relation) **changes what can be compared, subtracted, composed, or questioned** across preserved experience — while still returning to genuine earned quiet when no further lawful gain exists. (The proposal that representational isolation and reactive settlement share a common root is a compelling working hypothesis for Campaign 15, not yet an experimentally proven equivalence.)

---

## 2. Core Architectural Recommendation: Dynamically Acquired Regional Hierarchies (vs. a Single Globally Privileged Trunk)

A decisive lesson from the real `D=256` prose experiments (`p2_real_prose_d256.cpp` vs `p2_hier_prose.cpp`) and our long-term viability critique is that **neither flat isolated charts nor a single globally privileged trunk is sufficient**:
- **Flat isolated charts (`Continuum-F v3`):** Preserve earlier experience cleanly (`0.0000` forgetting), but suffer severe **sample fragmentation** in high-D (`M=16` worse than `GlobLin` on `N=180`, `D=256`) and cannot compose across unseen combinations.
- **Single globally privileged trunk:** Solves small-sample fragmentation on a single homogeneous dataset, but creates a **catastrophic-drift bottleneck** across heterogeneous modalities or non-stationary eras (updating the global trunk invalidates all earlier local residual charts).

**Recommended Direction (`Continuum-F²` with Dynamically Acquired Regional Hierarchies):**
- Allow the medium to **dynamically form regional trunks (mesoscale shared operators)** over clusters of spectrally/geometrically compatible charts, while keeping **local residual charts** attached to their parent regional trunk:
  $$T_{\text{local}}(x) = T_{\text{parent}}(x) + \Delta T_{\text{local}}(x).$$
- **Heterogeneity & Identity Preservation:** Incompatible modalities or regimes (e.g., visual vs. linguistic, or incompatible dynamical spectra) naturally form **separate regional trunks** rather than fighting over one global trunk. When a regional trunk stiffens (high $\kappa$), its children remain protected; if a regional trunk undergoes slow covariant drift, only its local descendants require bounded residual transport (not the entire individual).
- **Compositional & Hierarchical Unlock:** Local charts can share statistical strength through their regional trunk (curing high-D sample fragmentation), compose via signed affine-barycentric or sequential operator composition within compatible regions (enabling zero-shot generalization), and expose **regional-level mismatches** (residuals that vanish at neither the local nor regional scale) as genuinely new developmental opportunities during silence.

---

## 3. Unifying the Eight Pillars of Campaign 15

Rather than eight separate cognitive subsystems, Campaign 15 should investigate how one compact mathematical field links them:

1. **Distributed Compositional Representations:** Move beyond single-winner isolation by allowing sparse, bounded coalitions (regional trunk + local residuals + optional signed/sequential composition) discovered purely from experience — **never** supplying ground-truth factor labels.
2. **Shared and Regional Acquired Structure:** Dynamically acquired regional trunks pool statistical strength across related experiences while allowing unrelated domains to remain orthogonal and non-interfering.
3. **Preservation of Earlier Experience as General Understanding Evolves:** Preserve `Continuum-F v3`'s strict separation of grounded observations (`grounded = 1`) vs. endogenous hypotheses (`grounded = 0`), stiffened mature operators, and covariant residual adjustment so improving general understanding does not erase specific past competence (explicitly addressing both the `3.2×–3.4×` inference-time routing/composition trade-off seen in `p2_silence_factorization.cpp` and true shared-parameter drift).
4. **Consequential Epistemic Doubt:** Keep doubt as a **multidimensional local diagnostic** (distinguishing irreducible noise, nonlinear curvature/model-class inadequacy, discrete latent sheet ambiguity, and path hysteresis — moving beyond `P3`'s supplied-covariate residual diagnostic and fixing its `NONLINEAR_DET` blind spot) that directly modulates plasticity, regional splitting, and inquiry.
5. **Internally Discovered Hypotheses & Compositional Relationships:** Any silence-discovered composition or regional abstraction enters as a **quarantined `grounded = 0` hypothesis** (protecting epistemic provenance), paired with fresh prospective experience (`I50`) or formal sequential/reusable-holdout control to maintain statistical validity under adaptive testing.
6. **Retrospective Reinterpretation:** When a regional trunk or compositional factor is newly acquired, re-evaluating preserved silence-immutable episodic anchors against the new regional/compositional basis can expose previously invisible structure in earlier experience without new external input.
7. **Independently Initiated Inquiry:** Upgrade Campaign 14's snapshot-polled inquiry eligibility into **medium-originated persistent epistemic request events** carrying their own causal identity, origin (contradiction vs. holonomy inconsistency vs. compositional gap), refractory waiting, and prospective source-credibility updates.
8. **Self-Renewing Development and Earned Quiet:** New understanding should trigger new internal work *only* when it creates a strictly positive, statistically calibrated reduction in unresolved local/regional residual or loop inconsistency; when no lawful gain remains, the medium must still settle to literal 0 Hz earned quiet.

---

## 4. What Survives from `Continuum-F v3`, What Changes, and What Infrastructure to Reuse

### Survives (`Continuum-F v3` Core Invariants)
- **Strict 2-phase barrier-separated GPU concurrency** (`read/propose -> barrier -> commit`) and lossless deduplicated union-queue sparse event dispatch (`99.99%` idle skip at `K=16,384`).
- **Epistemic provenance separation (`grounded = 1` vs `grounded = 0`)** and fail-closed capacity (`enable_consolidation = false` until competence-preserving consolidation is mathematically solved).
- **Physical-time decoupled real-time silence** with earned 0 Hz quiet and zero spurious wakeups.
- **Strictly read-only Passive Observatory** (`HostSnapshot` evaluation, target-blind prospective forecasting, fail-closed `NaN` on invalid forecasts).
- **Bit-exact `"CF01"` fail-closed checkpointing** verified across separate OS processes.

### Replaced / Generalized Mathematical Assumptions
- **Single-winner isolated chart lookup** $\to$ **Dynamically acquired regional trunk + sparse local residual / compositional routing** (with local $O(\text{deg})$ neighborhood routing for scale).
- **Static pairwise chart-to-chart bridging only** $\to$ **Hierarchical regional abstraction + compositional operator discovery** capable of unlocking multi-stage silence opportunities.
- **Naive holonomy = hidden sheet** $\to$ **Disambiguated epistemic inadequacy** separating noise, smooth nonlinearity/curvature, discrete latent context, and continuous path hysteresis.
- **Global snapshot-polled inquiry** $\to$ **Medium-originated persistent request events** causally bound to responses and source credibility.

### Engineering Infrastructure to Reuse
- Modular 3-kernel CUDA layout (`cf_sensory_kernel.cu`, `cf_endo_kernel.cu`, `cf_commit_kernel.cu`), keeping every file compact and cohesive (`< 450` lines) — **never** a monolith.
- Existing `rlease` GPU discipline, `cf_test_integrity` separate-process cold-restart harness, and cached real `D=256` prose/vision sensory streams on `x299` (`/mnt/work/v4_scratch/campaign09/real_prose_worlds/` and V4 cached vision corpora).

---

## 5. High-Information Discriminating Experiments Suggested for Campaign 15

1. **Regional Hierarchy vs. Global Trunk vs. Flat Charts on Multi-Domain Lifelong Streams (`D=256` Real Prose + Synthetic):** Directly test whether dynamically acquired regional trunks simultaneously beat flat charts on sample efficiency AND beat a single global trunk on zero-forgetting retention across incompatible eras.
2. **Retention-Preserving Compositional Generalization:** Test whether orthogonalized/residualized composition preserves `Continuum-F v3`'s `< 0.001` early-pair retention while retaining `> 3×` zero-shot compositional generalization — falsifying the design if retention degrades like `p2_silence_factorization.cpp`.
3. **4-Way Epistemic Disambiguation with Nonlinear Curvature Comparator:** Fix `P3`'s `NONLINEAR_DET` failure (`0/16`) by adding a local quadratic/smoothness residual comparator alongside loop holonomy and bimodality, testing clean 4-way separation (`FLAT_NOISY`, `NONLINEAR_DET`, `LATENT_SHEET`, `PATH_HYSTERESIS`).
4. **Adaptive-Testing-Safe Compositional Silence:** Test multi-stage endogenous discovery under strict `grounded = 0` quarantine + prospective experience-first (`I50`) confirmation (never reusing the same validation fold across adaptive rounds), verifying zero confabulation on `NOISY_TV`, `FLAT`, and `INCOMPAT_NONLINEAR` nulls.
5. **Medium-Originated Inquiry Events & Curiosity:** Test whether unresolved epistemic inadequacy (including curvature/holonomy and compositional gaps, not just binary twin splits) natively generates persistent inquiry events that improve future prospective accuracy more than matched-budget random/heuristic exploration.
