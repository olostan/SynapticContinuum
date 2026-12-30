# SynapticContinuum — Aggregated Foundational Research Report (Campaign 12 V19 Diagnosis & Exploratory Waves A–I)

**Date:** 2026-12-30  
**Archival Tags & Branches:**
- `archive/c12-v4sf-v18.4` (`e581632`, branch `feat/v4-dev-campaign-12`) — preserved Campaign 12 `V4SF v18.4` state.
- `archive/c12-v19-and-v5-foundations` (`6cabd94`, branch `feat/v4-c12-self-renewing`) — exact unmodified research history including experimental `V4SF v19` (`bbb6e85`, `6678e29`) and Waves A–I.
- Closeout PR branch `pr/c12-v19-diagnosis-and-v5-foundations` preserves all research code, reports, evidence, and archival V19 patch ([`archive/c12_v19_experiment/`](../archive/c12_v19_experiment/README.md)) **without replacing the accepted `v4/` runtime**.

**Hardware Fleet Used:** Apple M5 Pro (`m5`, 18c CPU, `clang++ -std=c++20 -O3 -mcpu=native`), `x299` `gpu0` (NVIDIA RTX 3080 Ti, `sm_86`), `x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB, `sm_120`)  
**Scope:** Holistic synthesis of the `V4SF v19` diagnosis and Foundational Waves **A1–A14, B1–B6, C1–C3, D1–D2, E1–E3, F1, G1–G3, H1, I1–I5** (30+ controlled exploratory studies), honest accounting of all falsifications and remaining open problems, and input options for **Campaign 13**.

> [!IMPORTANT]
> **Epistemic & Governance Calibration:**
> 1. **Preserving discoveries, NOT selecting a successor:** This report documents exploratory mathematical investigations, falsifications, and candidate architectural ideas. It does **not** declare Candidate V5 (or the algebraic-relational medium) the successor to V4; Campaign 13 will independently reconsider that architectural decision.
> 2. **Scheduler starvation $\neq$ proven structural exhaustion:** `V4SF v19`'s cessation (`sw = 0` over 2 hours in `C12-REF-V19`) demonstrates exhaustion of *scheduler-eligible work under V4SF's own scheduling, fatigue, and eligibility laws* over a finite 1-step archive — it does **not** by itself prove fundamental structural exhaustion of all meaningful developmental opportunities in the underlying medium.
> 3. **Isolated labs & GPU prototypes $\neq$ an independently developing individual:** Every experiment in Waves A–I is an *isolated mathematical laboratory on small synthetic operator worlds* or a *standalone GPU kernel/runtime prototype*. None of these experiments yet demonstrates a persistent, independently developing computational individual operating over realistic lifelong experience.

---

## 1. Executive Summary

Campaign 12 began by testing whether V4's developmental mechanisms could sustain endogenous viability without external stimulation or global heartbeats. When periodic heartbeat triggers and finite reopening allowances were removed in the experimental **V4SF v19** diagnostic build, the system stopped executing endogenous sweeps (`sw = 0` across 2 hours in `C12-REF-V19`). Carefully interpreted, this honest negative result exposed that prior V4SF versions appeared active over tens of minutes largely by rate-limiting a finite stepper, and that under V4SF's own scheduling, fatigue, and 1-step eligibility laws, scheduler-eligible work exhausts rapidly once decoupled from periodic clocks — leaving open whether the medium was structurally exhausted or rendered inaccessible by its own eligibility and scheduling machinery.

Pivoting into exploratory mathematical research (Waves **A–I**), we investigated in isolated laboratories and GPU kernel prototypes whether a **candidate unified algebraic-relational primitive** could express perception, memory, analogy, transitive composition, temporal statefulness, higher-order relations (2-morphisms), retrospective self-correction, modulation, and hardware-efficient local GPU execution — without separate cognitive executives, global loops, or artificial clocks.

### The Core Candidate Primitive Explored (Isolated Labs & GPU Prototypes)
Across our adversarial falsification suite (Wave B) and subsequent exploratory waves (Waves C–I), the candidate primitive that survived testing in synthetic operator worlds and standalone CUDA kernels is **Matrix-Free Commutative-Square Pathway Tension** evaluated on grounded experiential anchors:

$$E_k = G_k(A_k X_k) - B_k(F_k X_k)$$

paired with:
1. **Anchor Gram-Isometry Non-Degeneracy** ($\|(UX)^\top (UX) - X^\top X\|_F^2$) so trivial collapse $U \to 0$ is prevented without suppressing genuine non-commutation or contradiction (`-U`).
2. **Decoupled Stability:** norm-preserving / isometric operator geometry ($\sigma_{\max}(U_k) = 1.00$) paired with a smooth dissipative state update $h_{t+1} = \phi(U_k h_t + x_t)$, $\phi(z) = z / \sqrt{1 + \|z\|^2 / R_{\max}^2}$, resolving the contraction-vs-depth trade-off in isolated benchmarks (`C2`, `G2`, `H1`, `I3`).
3. **Continuous Non-Frozen Stiffness $\kappa_k(t) \in [0, 0.92]$:** places transient and enduring operators on one continuous axis so enduring structures remain plastic enough for retrospective refinement (`I3`: `3.2×` jump in unseen temporal regime synthesis in a synthetic 2-domain stream) and closed-loop holonomy self-correction (`I2`: `3,817×` unseen MSE reduction in closed silence in a synthetic 3-domain triangle).
4. **Matrix-Free Factored Scalar-plus-Low-Rank (SLR) GPU Physics** ($U_k x = s_k x + L_k (R_k^\top x)$) with **GPU-Native Residual Event Queues** (verified as a standalone kernel/runtime prototype in `I5` on RTX 5060 Ti: `K = 16,384, D = 64, r = 8`, `145.19 MB` VRAM, `268.99 us/active-round`, `96.92%` work avoided, `inact_max_err = 0.0`, **`0 / 8,388,608` float mismatches on the `L` factor buffer** after mid-run cold restart, and `0` activity on a consistent equilibrium state).

---

## 2. Complete Experimental Inventory (Waves A–I)

All code and JSON artifacts live under [`research/algebraic_medium/`](../research/algebraic_medium/README.md). Every functional experiment enforces **zero domain labels**, **zero ground-truth hints**, **zero external stimulation during closed silence**, and **strict null controls** (`FLAT_SINGLE`, `INCOMPATIBLE`, `NOISY_TV`).

### 2.1 Wave A (A1–A14) — Reflexive Algebraic Medium & Early Boundaries
- **Established (`reproduced`):**
  - `A1–A4`: Single algebraic pool self-specializes into Order-1 operators, cross-domain intertwiners, and commutators without domain labels (`A1`: `806×` lower unseen Domain-3 MSE, `FP=0.000`).
  - `A4–A5`: Proved **Centralizer Identifiability Limit** — a 1-pair intertwiner is identifiable only modulo $\text{Cent}(A_1)$; its admissible equivalence class naturally generates counterfactual disagreement that drives **native inquiry** (`A5`: max-disagreement inquiry beats random; 2 non-commuting pairs pin down conjugation modulo harmless $\pm I$, `4,061×` lower autonomous deployment MSE).
  - `A6–A8`: Soft spectral cap ($\sigma \le 1.0$) preserves both orthogonal rotations and projective subspace gates (`A6`: `18.0×` lower MSE than `ORTH_ONLY`); endogenous singular mediators $U_a (U_b U_b^\top) U_b$ (`A8`) exposed the **Fragmentation-Amplification Cascade** (`FLAT_SINGLE FP=0.625`).
  - `A10, A12, A12v2`: Local union-compression + continuous persistence $p_k(t)$ + baton-passing reciprocal persistence cured `FLAT_SINGLE` (`FP=0.000`, `24/24` seeds) and unlocked Order-3 recursive synthesis (`3Way=0.333`, `5.0×` over unconditional).
  - `A11v2, A14`: First GPU-native residual event queue (`gpu0`: `99.47%` work avoided, `bit_exact_inactive_corrupted=0`) and factored SLR microbenchmark (`D=256, K=65,536`).
- **Honest Limits Surfaced (`A13`):** 3,000-step closed-loop run showed `91%` of distinct classes in Epoch 1 (`15.1/16.7`) and `0/16` Order-3 hits due to frozen durables, transient persistence caps, and undirected $U_i U_j$ products.

### 2.2 Wave B (B1–B6) — Adversarial Falsification Suite
Full details in [`V5_FOUNDATIONAL_FALSIFICATION_REPORT.md`](V5_FOUNDATIONAL_FALSIFICATION_REPORT.md):
- **`B1` (`refuted`):** Proposal §2.2 decaying trace orthogonalization $C_\perp$ **FAILED** — caused `74%` slow limit-cycle revisits, reduced `lastT` (`918` vs `1193`), and suppressed `100%` of genuine contradictions (`-U`). **Abandoned.**
- **`B2` (`refuted`):** Non-strict $\sigma_{\max} \le 1.00$ with linear temporal recurrence **FAILED** — linear blowup (`max||h|| = 2000`) and undamped 3-way waves (`vel = 2.490`).
- **`B3` (`refuted`):** Single-unit fixed-rank SLR collapse at depth `1..5` **FAILED** on skew 64D rotations (`SLR_r8 = 84.95%` error vs distributed SLR chain `44.66%` / `0.0000` with fixed $s=1$). **Keep deep compositions distributed.**
- **`B4` (`reproduced`):** Calibrated complete-runtime exact SLR on `gpu0` (`D=64, K=65,536, 5%`: `530.3 MB`, `749.83 us/wave`; `D=256, K=65,536, 5%`: `2,104.7 MB`, `3,079.92 us/wave`, `inact_err = 0`) — `6.7–7.2×` slower than `A14` heuristic.
- **`B5` (`reproduced` + scaling trap):** Richness `1 -> 3 -> 6` extended `lastT: 539 -> 626 -> 2370`; small-world `SW6` beat `RING4`; **global softmax collapsed `K=128` to `lastT=34`**, proving sensory competition must be strictly local ($O(1)$ in $K$).
- **`B6` (`refuted`):** Unblocking `kappa=1.0` wiring lock raised `max_depth=3.31`, yet undirected $U_i U_j$ still exhausted earlier (`E1%=90%, lastT=1187`). **Proved undirected algebraic products are insufficient; structurally directed pathway tension is required.**

### 2.3 Waves C–E (C1–C3, D1–D2, E1–E3) — Pathway Tension, Decoupled Stability, Level-Free Unification & 2-Morphisms
- **`C1` (`reproduced`):** Matrix-free 64D SLR pathway tension $E = CAX - BCX$ + anchor Gram-isometry + local neighbor-subspace init (curing the 64D barren plateau!): `W2=1.000`, `W3_D3_MSE = 0.000436` (`280.2×` lower), `FP = 0.000` on all 3 nulls.
- **`C2` (`reproduced`):** Decoupled isometric operators ($\sigma_{\max}=1.00$) + smooth dissipative state map $\phi(z)$ preserved exact `[1.000, 1.000, 1.000]` norm at depths `5, 15, 25` AND bounded resonant state (`max||h|| = 5.38 < 10.0`) over `T=5000`.
- **`C3, D2, E2` (`reproduced`):** Matrix-free SLR pathway-tension CUDA kernels (`gpu0` & `gpu1` RTX 5060 Ti `sm_120`): `1.94×` less VRAM than `B4` (`1.05 GiB` fp32 at `K=262,144, D=64` and `K=65,536, D=256`), genuine nonzero-gradient convergence (`tens: 1.365 -> 0.0753, E_rat = 0.972` in `7.14 ms/step`), `all_buffers_finite = true`, `inact_err = 0`.
- **`D1, E1` (`reproduced`):** Truly level-free, unscheduled coexisting pathway-tension medium (zero `W1/W2/W3` branches, independent hidden bases `R1..R3`) on a strictly non-overlapping 3-domain bridge: `W1=9.8 -> W2d=3.88 (t=132) -> W3d=0.75 (44% seeds, t=840)`, `FP = 0.000` on all 3 nulls.
- **`E3` (`reproduced`):** **Relations transforming relations (2-morphisms)** via the exact same equation $E = \Phi(C_{12} X) - C_{34}(\Phi X)$ + proved **2-Morphism Relative Centralizer Theorem** (3 parallel relations collapse $\text{Cent}(M_a^\top M_b) \cap \text{Cent}(M_a^\top M_c) = \{\pm I\}$): `acc = 0.812`, zero-shot unseen 4th relation `UnseenRelMSE = 0.07446` (`3.2×` lower), `INCOMPATIBLE` & `NOISY_TV FP = 0.000`.

### 2.4 Waves F–I (F1, G1–G3, H1, I1–I5) — Holistic Problem Resolution & Integrated GPU Prototype
- **`F1` (`partial` + diagnostic):** Unified commutative-square physics on 4-domain chain with zero global loops surfaced three concrete issues: (1) `sq_A == -1` transitive validity bug, (2) unsigned `|cos|` collapsing `-U`, and (3) local duplicate cliques (`d1 = 33.2/64`) starving `d3/d4+`.
- **`G1` (`reproduced` + trade-off):** Fixed `sq_A == -1`, signed functional equivalence, and $O(\text{deg})$ local greedy-hop routing: slashed `FLAT_SINGLE` duplicates (`13.4 -> 1.4`) and `RICH_4DOM d1` (`41.8 -> 14.2`), brought all 3 nulls to `FP = 0.000`, but 1-start 3-hop routing had ~5% sensory misses (`ret = 0.0708`).
- **`G2, H1, I3` (`reproduced` — Temporal Statefulness vs. Matched `MoRNN`):**
  - `G2`: `6,940×` Era-1 retention and `32.4×` unseen Regime-3 rollout vs single-matrix Online RNN.
  - `H1`: Against a **matched-capacity Mixture-of-RNNs (`MoRNN`)** on an unlabeled switching temporal stream, both matched in-dist (`Era1=0.00262, Era2=0.00179`), while ONLY `UNIFIED_TEMPORAL_ALG` discovered bidirectional temporal intertwiners (`rel=1.75/2.00`) and synthesized unseen Regime 3 (`r3_rate=0.25`, `INCOMPATIBLE FP=0.000`).
  - **`I3` (`exp_i3_continuous_temporal_vs_mornn_m5.json`):** Replacing frozen enduring units with **continuous non-frozen temporal refinement** jumped unseen Regime-3 synthesis **`3.2×`** (**`r3_rate: 0.25 -> 0.81` = `13/16` seeds!**), cut **`Unseen_B3` MSE from `0.76700` (`MoRNN`) to `0.31380` (`2.4×` lower across all 16 seeds!)**, preserved `Era1=0.00262, Era2=0.00179`, and held **`INCOMPATIBLE_TEMPORAL_NULL: rel=0.00, r3_rate=0.00, FP=0.000`**!
- **`G3` (`reproduced`):** Crash-safe GPU checkpoint cold-restart on RTX 5060 Ti (`64.1 MB`, `save=21.6 ms, load=18.3 ms`, **`0 / 16,793,600` float mismatches, `max_abs_diff = 0.0`**).
- **`I1` & `I1b` (`partial` + honest negative diagnostic):**
  - `I1` (`exp_i1_multistart_marginal_4dom_m5.json`): Multi-start $O(\text{deg})$ local routing (`4` starts × `3` hops) + **Marginal-Functional-Contribution Resource Release** (signed `func_rel_diff` on grounded anchors) improved sensory retention `2.5×` (`ret: 0.0708 -> 0.0284`), held `d1 = 18.8`, and `FP = 0.000` on all 3 nulls — **but `d2 = 0.0`!**
  - `I1b` (`exp_i1b_affinity_rewiring_4dom_m5.json`): Adding Local 2-Hop Functional/Anchor-Affinity Rewiring tightened `d1` further (`18.8 -> 16.2`, `ret = 0.0365`, `FP = 0.000` on all 3 nulls), **yet `d2` still stayed `0.0`!**
  - **Root-cause diagnosis:** Removing `G1`'s basis-invariant trace-moment spectral-resonance pairing left blind pair sampling over `~16` non-duplicated units (`<1%` chance of hitting compatible `2+2` pairs inside `deg=12` within `age <= 240`). Proves **spectral-resonance pairing (`G1`) + multi-start routing (`I1`) + marginal release (`I1`) + affinity rewiring (`I1b`) are complementary requirements**, not interchangeable substitutes.
- **`I2` (`reproduced` — `exp_i2_holonomy_and_resident_2morphism_m5.json`):**
  - **Part 1 — Closed-Loop Holonomy Self-Correction ($E_{\text{hol}} = C_{23}(C_{12} X) - C_{13} X$, ZERO External Data!):** Retrospectively disambiguated a 1-pair centralizer-ambiguous intertwiner $C_{12}$ in complete closed silence: holonomy tension `1.1852 -> 0.0050`, **unseen $B_2$ MSE `0.65431 -> 0.00017` (`3,817.1×` reduction!!)**.
  - **Part 2 — Direct Resident 2-Morphism Square Completion ($U_{\text{res}}(\Phi X_1) = \Phi(C_{12,d} X_1)$):** Synthesized a strictly unseen 4th cross-domain relation $C_{34,d}$ directly as a resident unit (zero external $\Phi C \Phi^\top$ formula!): **MSE `0.25738 -> 0.06168` (`4.2×` lower!)**.
- **`I4` (`reproduced` — `exp_i4_richness_horizon_holonomy_m5.json`):** Richness-scaled closed-world developmental horizon (`D=12, n=10`, `T_CLOSED=600`, zero external stimuli; **scope caveat:** uses an explicit 4-mode stochastic dispatcher `mode = rng() % 4` over direct 1-hop, transitive multi-hop, holonomy, and 2-morphism operations with explicit domain IDs `emp[i].dom` and fixed `(0,1,2,3)` domain-pair lookups rather than a fully unlabeled/unscheduled medium):
  - `RICH_2DOM`: `t_last = 72.0 | disc = 2.0 | maxGap = 48.8 | FP = 0.000`
  - `RICH_3DOM_CYCLE`: `t_last = 299.0 | disc = 6.8 | maxGap = 197.1 | FP = 0.000`
  - `RICH_4DOM_2MORPH`: `t_last = 454.8 | disc = 10.2 | maxGap = 150.9 | FP = 0.000`
  - `INCOMPATIBLE_4DOM_NULL`, `FLAT_SINGLE_NULL`, `NOISY_TV_NULL`: **all `t_last = 0.0 | disc = 0.0 | FP = 0.000`!**
  - Demonstrates **`6.3×` longer closed-world horizon** and **`5.1×` more verified discoveries** with genuine silent pauses (`maxGap = 151–197` steps) followed by renewed waves in this explicit-mode synthetic harness, while also exposing a Lie-algebraic caveat: commuting toral operators ($M_1 M_2 = M_2 M_1$) share the same maximal-torus centralizer $T^6$, so centralizer-collapse identifiability requires non-commuting exact/low-noise orthogonal conjugacy pairs (as in `I2`) to collapse ambiguity to $\{\pm I\}$.
- **`I5` (`reproduced` — `exp_i5_integrated_gpu_coexisting_gpu1.json` on RTX 5060 Ti `sm_120`):**
  - Standalone GPU kernel/runtime prototype integrating matrix-free SLR pathway tension + non-degeneracy + continuous stiffness $\kappa_k(t)$ + GPU-native residual event queue + crash-safe checkpoint + passive read-only observatory at `K = 16,384, D = 64, r = 8, M = 4, deg = 8` (`145.19 MB` VRAM):
  - `QUIET_EQUILIBRIUM_NULL`: `256 -> next_active = 0` (immediate viable quiet).
  - `STRUCTURED_MULTIWAVE`: `128 -> peak 586 -> 503`, tension `0.5077 -> 0.0675`, `E_rat = 1.0089`, `mean_kappa = 0.840`, **`112.98 ms` total (`268.99 us/active-round`)**, **`96.92%` work avoided**, `all_finite = true`, **`inact_max_err = 0.0e+00`** (bit-exact across 8,192 inactive units in `L`).
  - Crash-safe cold-restart (Round `80 -> 420`): `save = 66.86 ms, load = 51.94 ms`, **`mismatches = 0 / 8,388,608` floats (`max_abs_diff = 0.0e+00`) on the `L` factor buffer** *(note: `I5`'s equivalence check compared `L` only, whereas `G3` verified `0 / 16,793,600` mismatches across `s, L, R, kappa`; `I5` also caught & fixed a real 2-warp shared-memory WAR hazard during verification)*.

---

## 3. Holistic Problem-to-Solution Matrix (What Failed, What Worked, What Remains Open)

| # | Core Problem Observed | Approaches Tried & Falsified | Candidate Mechanism Explored | Calibrated Status (Isolated Labs / Prototypes) |
|---|---|---|---|---|
| **1** | **Scheduler-Eligible Work Exhaustion & Artificial Activity** (`V4SF v19`, `A13`, `B1`, `B6`) | Global heartbeats, finite reopening allowances, decaying trace orthogonalization (`B1`: `74%` limit cycles, `100%` `-U` suppression), undirected $U_i U_j$ (`B6`) | **Commutative-Square Pathway Tension** $E = G(AX)-B(FX)$ + **Holonomy Self-Correction** (`I2`: `3,817×` in closed silence) + **2-Morphisms** (`E3, I2`: `4.2×`) + **Richness-Scaled Horizon** (`I4` explicit-mode harness: `6.3×` longer, `maxGap=197`, `FP=0.000`) | **Promising in small synthetic worlds**; finite relation-slot graphs still saturate, and long-horizon living viability remains unproven (see §4). |
| **2** | **Stability vs. Compositional Depth** (`B2`, `B3`, `C2`) | Non-strict $\sigma_{\max} \le 1.00$ linear recurrence (`B2`: blowup), strict $\rho \le 0.90$ contraction (`C2`: depth-25 vanishes), fixed-rank single-unit SLR collapse (`B3`: `85%` error) | **Decoupled Isometric Operators ($\sigma_{\max}=1.00$) + Smooth Dissipative State Map $\phi(z)$** (`C2`: `1.000` at depth 25 & `max||h||=5.38`) + **Matrix-Free Distributed SLR Chains** (`C1/C3/E2/I5`) | **Verified in isolated math & GPU benchmarks**; coupled multi-era stability under noisy non-orthogonal inputs still open. |
| **3** | **Duplication vs. Local Neighborhood Starvation** (`A8`, `B5`, `F1`, `G1`, `I1`, `I1b`) | Global softmax (`B5`: collapsed at `K=128`), unsigned `|cos|` dedup (`F1`: killed `-U`), blind pair sampling without spectral resonance (`I1`: `ret=0.0284, d1=18.8, d2=0.0`; `I1b` affinity rewiring alone: `d1=16.2, ret=0.0365, d2=0.0`) | Combine **all four** complementary mechanisms: multi-start $O(\text{deg})$ hop routing (`I1`) + signed marginal-contribution release (`I1`) + basis-invariant spectral-resonance pairing (`G1`) + 2-hop affinity rewiring (`I1b`) | **Unresolved jointly** (mechanisms verified individually; joint sparse-graph co-location remains open). |
| **4** | **Centralizer Ambiguity & Frozen Enduring Memory** (`A4`, `A5`, `H1`, `I2`, `I3`) | Single-pair intertwiners (`A4`: `W3=0.04`), frozen enduring units in silence (`H1`: `r3_rate=0.25`) | **Continuous Non-Frozen Stiffness $\kappa_k(t) \in [0, 0.92]$** (`I3`: `r3_rate` `0.25 -> 0.81`, `2.4×` vs `MoRNN`) + **Closed-Loop Holonomy** (`I2`: `3,817×`) + **Centralizer Inquiry** (`A5`) | **Verified under exact/low-noise non-commuting orthogonal conjugacy assumptions**; breaks down under commuting toral ops (`I4`), noise, or non-orthogonal/singular maps. |
| **5** | **64D Barren Plateau, GPU Throughput & Crash Continuity** (`C1`, `B4`, `C3`, `D2`, `E2`, `G3`, `I5`) | Random 64D SLR init (`C1`: barren plateau), dense `D×D` matrices (`16 GiB` at `K=65k, D=256`), in-place / warp-racy GPU kernels (`I5` initial catch) | Local neighbor-subspace init (`C1`: `W2=1.000`) + **Double-Buffered Event-Driven Matrix-Free SLR CUDA Prototype** (`I5`: `145 MB`, `269 us/round`, `96.9%` work avoided, `0` inactive drift in `L`, `0` `L`-buffer ckpt mismatches; `G3` verified all-buffer ckpt) | **Verified as a standalone GPU kernel prototype**; full integration with dynamic rewiring, marginal release, temporal rollouts, and full-state checkpoint check in `I5` remains unbuilt. |

---

## 4. Honest Remaining Scientific & Engineering Gaps

We must be completely transparent about what is **NOT yet solved** before authorizing a week-long unattended living individual:

1. **Finite Relation-Slot Saturation vs. Infinite Algebraic Generation:** Mathematically, a finite set of generic rotations in $SO(D)$ ($D \ge 3$) generates an *infinite* (dense) subgroup — so finite generators do **not** imply a finite algebraic closure. What saturated in `I4` (and `E1`) is the finite set of *explicit cross-domain relation slots* between 4 fixed domains (e.g., $4 \times 3 = 12$ directed domain pairs) plus fixed-capacity representation bounds. Sustained open-ended development over **days and weeks** requires mechanisms that can continually pose and ground new structural relationships (e.g., approximate/partial symmetries, contextual regimes, retrospective reinterpretation across high-dimensional continuous experiential streams, and/or autonomous inquiry in the open condition) without equating finite generators with finite closure or conflating open foraging with closed-silence viability.
2. **Centralizer-Identifiability Assumptions:** The uniqueness results in `A5`, `E3`, and `I2` ($\text{Cent}(A_1) \cap \text{Cent}(A_2) = \{\pm I\}$) rely on **non-commuting, exact or low-noise orthogonal conjugacy pairs** with shared spectra and aligned pairing. When operators commute (sharing a maximal-torus centralizer $T^{D/2}$, as exposed in `I4`), contain substantial noise, or are non-orthogonal/singular, centralizer identifiability degrades and requires approximate/probabilistic equivalence-class handling rather than exact conjugation.
3. **Sparse-Graph Relational Co-Location at Scale (`I1 / I1b`):** Eliminating duplicate cliques (`d1: 41.8 -> 18.8`) is necessary for bounded memory, yet sparse local neighborhoods (`deg = 8..12`) require **affinity-guided local rewiring combined with spectral-resonance pairing** (or multi-hop relational routing) so non-redundant operators from distinct domains reliably meet to form `2+2` squares and `3+`-hop chains without global enumeration.
4. **Full End-to-End GPU Integration & Complete-State Continuity:** `Exp I5` verified the core GPU-native SLR pathway-tension + event-queue + continuous stiffness kernel on RTX 5060 Ti (`sm_120`), with cold-restart bit-exactness checked on the `L` buffer (`G3` verified multi-buffer cold-restart separately). **Temporal statefulness (`h_t` rollouts)**, **marginal-contribution resource release**, **local 2-hop affinity rewiring**, and **full-state checkpoint equivalence inside the integrated event-driven runtime** have not yet been unified into one GPU binary.
5. **Realistic Experiential Grounding Beyond Toy Rotations:** All Waves A–I used synthetic orthogonal/projective/temporal operator worlds (`D = 6..256`). We have not yet tested how matrix-free SLR pathway tension handles noisy, non-orthogonal, streaming real-world or rich-environment sensory embeddings without collapsing or exploding.

---

## 5. Input Options & Recommendations for Campaign 13 (Architectural Decision Deferred to C13)

### 5.1 Scientific Readiness Verdict
These foundational investigations provide strong, reproducible evidence on what fails (`B1–B3, B5–B6, F1, I1/I1b`) and what shows genuine promise in isolated synthetic laboratories and GPU kernel prototypes (`C1–C3, D1–D2, E1–E3, G2–G3, H1, I2–I5`). However, **they do NOT yet demonstrate an independently developing individual**, and **we do NOT declare Candidate V5 our successor architecture here**. Campaign 13 should explicitly reconsider the architectural choice — comparing the candidate algebraic-relational medium against alternative mathematical formulations (including any independent PI/owner alternatives) before committing to a full next-generation runtime or any multi-day living reference run.

### 5.2 Candidate Architectural Option Preserved from Waves A–I (Subject to C13 Re-Evaluation)
If Campaign 13 chooses to advance the algebraic-relational candidate (preserving V4 untouched in `v4/`), the minimal unified primitives supported by Waves A–I are:
1. **Single Element Representation:** Factored SLR operator $U_k = (s_k, L_k, R_k)$ (`D=64, r=8` initially; scalable to `D=256`) + local temporal state $h_k(t)$ + grounded anchor buffer $X_k$ + continuous stiffness $\kappa_k(t) \in [0, 0.92]$ + sparse local neighbor list (`deg = 12`).
2. **Single Relational Law:** Matrix-free commutative-square pathway tension $E_k = G_k(A_k X_k) - B_k(F_k X_k)$ + anchor Gram-isometry non-degeneracy, operating identically across empirical operators, intertwiners, transitive compositions, closed-loop holonomy triangles, and 2-morphisms (zero depth/level branches).
3. **Decoupled Temporal Dynamics:** Isometric operators ($\sigma_{\max} = 1.00$) + smooth dissipative state update $h_{t+1} = \phi(U_k h_t + x_t)$, benchmarked against matched-capacity `Mixture-of-RNNs` and state-space competitors.
4. **Strictly Local Resource & Topology Governance:** Joint combination of multi-start $O(\text{deg})$ local hop routing (`I1`) + signed marginal-functional-contribution resource release (`I1`, preserving `-U` contradictions) + basis-invariant spectral-resonance pairing (`G1`) + local 2-hop functional/anchor-affinity rewiring (`I1b`).
5. **GPU-Native Asynchronous Runtime & Passive Observatory:** Double-buffered residual event queue (`I5`), bit-exact crash-safe checkpointing (`G3, I5`), optional passive $\le 1\text{ Hz}$ physical-time awareness (never a cognitive trigger), and a strictly read-only observatory measuring functional transfer, holonomy self-correction, retention, and genuine silent-pause-to-renewal intervals.

### 5.3 Suggested Progressive Gates If Advanced in Campaign 13
- **Gate 0 — Architectural Comparison & Charter Alignment:** Reconsider Candidate V5 alongside alternative mathematical substrates (including whether V4's scheduler/eligibility laws vs. a new substrate best address endogenous renewal) before locking an implementation target.
- **Gate 1 — Unified GPU-Native Coexisting Prototype (`gpu1` RTX 5060 Ti):** Unify `I5` with temporal rollouts (`I3`), signed marginal resource release (`I1`), spectral-resonance pairing (`G1`), and local 2-hop affinity rewiring (`I1b`). Verify `inact_err = 0`, `ckpt_mismatches = 0`, `FP = 0.000` on all 3 nulls, and end-to-end multi-hop + 2-morphism + holonomy emergence in ONE GPU-native binary.
- **Gate 2 — Rich Continuous & Noisy Experiential Benchmark (vs. Matched Baselines):** Move beyond 3–4 clean orthogonal domains to a rich multi-era, noisy, partially-observable continuous dynamical environment benchmarked head-to-head against matched-capacity `MoRNN` / SSM baselines on retention, unseen regime transfer, and closed-silence holonomy self-correction.
- **Gate 3 — First Attended Reference Lifetime (6–24 Hours on `gpu1`):** Establish one continuously observed reference individual under strictly passive read-only telemetry, alternating structured open experiential eras with multi-hour closed silence (zero rescuing, zero external stimulation), plus a mid-run cold-restart drill verifying zero rejuvenation.
- **Gate 4 — Owner-Authorized 7-Day Unattended Reference Individual:** Only after Gates 0–3 pass cleanly, request explicit owner authorization for a 7-day unattended lifetime on `gpu1`.

---

*V4 (`feat/v4-dev-campaign-12` / `archive/c12-v4sf-v18.4` at `e581632`) and `main` remain completely untouched. No self-merge or roadmap gate promotion performed.*
