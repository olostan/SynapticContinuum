# SynapticContinuum — Aggregated Foundational Research Report (Campaign 12 Self-Renewal Pivot $\to$ Candidate V5 Medium)

**Date:** 2026-12-30  
**Branch:** `feat/v4-c12-self-renewing` (V4 preserved untouched at `feat/v4-dev-campaign-12` / `e581632`; `main` untouched)  
**Hardware Fleet Used:** Apple M5 Pro (`m5`, 18c CPU, `clang++ -std=c++20 -O3 -mcpu=native`), `x299` `gpu0` (NVIDIA RTX 3080 Ti, `sm_86`), `x299` `gpu1` (NVIDIA RTX 5060 Ti 16 GiB, `sm_120`)  
**Scope:** Holistic synthesis of V4SF `v19` and Foundational Waves **A1–A14, B1–B6, C1–C3, D1–D2, E1–E3, F1, G1–G3, H1, I1–I5** (30+ controlled experimental studies), honest accounting of all falsifications and remaining open problems, unifying solutions discovered, and concrete recommendations for **Campaign 13 (Candidate V5)**.

---

## 1. Executive Summary

Campaign 12 began by testing whether V4's developmental mechanisms could sustain endogenous viability without external stimulation or global heartbeats. When artificial heartbeat triggers and finite reopening allowances were removed in **V4SF v19**, the architecture settled cleanly into permanent developmental quiet — an honest negative result that exposed a structural ceiling: V4 had accumulated a collection of finite developmental algorithms rather than a medium whose acquired organization recursively transforms the conditions of future development.

Pivoting into foundational mathematical exploration (Waves **A–I**), we tested whether a **single unified algebraic-relational primitive** could simultaneously express perception, memory, analogy, transitive composition, temporal statefulness, higher-order relations (2-morphisms), retrospective self-correction, modulation, and hardware-efficient local GPU execution — without separate cognitive executives, global loops, or artificial clocks.

### The Core Unifying Discovery
The single primitive that survived adversarial falsification across **all** dimensions (mathematical, functional, temporal, and GPU-hardware) is **Matrix-Free Commutative-Square Pathway Tension** evaluated on grounded experiential anchors:

$$E_k = G_k(A_k X_k) - B_k(F_k X_k)$$

coupled with:
1. **Anchor Gram-Isometry Non-Degeneracy** ($\|(UX)^\top (UX) - X^\top X\|_F^2$) so trivial collapse $U \to 0$ is impossible without collapsing genuine non-commutation or contradiction (`-U`).
2. **Decoupled Stability:** norm-preserving / isometric operator geometry ($\sigma_{\max}(U_k) = 1.00$) paired with a smooth dissipative state update $h_{t+1} = \phi(U_k h_t + x_t)$, $\phi(z) = z / \sqrt{1 + \|z\|^2 / R_{\max}^2}$, resolving the contraction-vs-depth dilemma (`C2`, `G2`, `H1`, `I3`).
3. **Continuous Non-Frozen Stiffness $\kappa_k(t) \in [0, 0.92]$:** unifies transient thinking and durable organization on one continuous axis while keeping enduring structures plastic enough for retrospective refinement (`I3`: `3.2×` jump in unseen temporal regime synthesis) and closed-loop holonomy self-correction (`I2`: `3,817×` unseen MSE reduction in complete closed silence with zero external data).
4. **Matrix-Free Factored Scalar-plus-Low-Rank (SLR) Physics** ($U_k x = s_k x + L_k (R_k^\top x)$) with **GPU-Native Residual Event Queues** (`I5` on RTX 5060 Ti: `K = 16,384, D = 64, r = 8`, `145.19 MB` VRAM, `268.99 us/active-round`, `96.92%` work avoided, `inact_max_err = 0.0`, **`0 / 8,388,608` cold-restart checkpoint mismatches**, and `0` activity on quiet equilibrium).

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
- **`I4` (`reproduced` — `exp_i4_richness_horizon_holonomy_m5.json`):** Richness-scaled closed-world developmental horizon (`D=12, n=10`, `T_CLOSED=600`, zero external stimuli):
  - `RICH_2DOM`: `t_last = 72.0 | disc = 2.0 | maxGap = 48.8 | FP = 0.000`
  - `RICH_3DOM_CYCLE`: `t_last = 299.0 | disc = 6.8 | maxGap = 197.1 | FP = 0.000`
  - `RICH_4DOM_2MORPH`: `t_last = 454.8 | disc = 10.2 | maxGap = 150.9 | FP = 0.000`
  - `INCOMPATIBLE_4DOM_NULL`, `FLAT_SINGLE_NULL`, `NOISY_TV_NULL`: **all `t_last = 0.0 | disc = 0.0 | FP = 0.000`!**
  - Demonstrates **`6.3×` longer closed-world horizon** and **`5.1×` more verified discoveries** with genuine silent pauses (`maxGap = 151–197` steps) followed by renewed waves, while also exposing a Lie-algebraic caveat: commuting toral operators ($M_1 M_2 = M_2 M_1$) share the same maximal-torus centralizer $T^6$, so holonomy disambiguation requires non-commuting pairs (as in `I2`) to collapse the centralizer to $\{\pm I\}$.
- **`I5` (`reproduced` — `exp_i5_integrated_gpu_coexisting_gpu1.json` on RTX 5060 Ti `sm_120`):**
  - Integrated matrix-free SLR pathway tension + non-degeneracy + continuous stiffness $\kappa_k(t)$ + GPU-native residual event queue + crash-safe checkpoint + passive read-only observatory at `K = 16,384, D = 64, r = 8, M = 4, deg = 8` (`145.19 MB` VRAM):
  - `QUIET_EQUILIBRIUM_NULL`: `256 -> next_active = 0` (immediate viable quiet).
  - `STRUCTURED_MULTIWAVE`: `128 -> peak 586 -> 503`, tension `0.5077 -> 0.0675`, `E_rat = 1.0089`, `mean_kappa = 0.840`, **`112.98 ms` total (`268.99 us/active-round`)**, **`96.92%` work avoided**, `all_finite = true`, **`inact_max_err = 0.0e+00`** (bit-exact across 8,192 inactive units).
  - Crash-safe cold-restart (Round `80 -> 420`): `save = 66.86 ms, load = 51.94 ms`, **`mismatches = 0 / 8,388,608`, `max_abs_diff = 0.0e+00`**! *(Caught & fixed a real 2-warp shared-memory WAR hazard during verification!)*

---

## 3. Holistic Problem-to-Solution Matrix (What Failed, What Worked, What Remains Open)

| # | Core Problem Observed | Approaches Tried & Falsified | Unifying Solution Discovered | Current Status |
|---|---|---|---|---|
| **1** | **Developmental Exhaustion & Artificial Activity** (`V4SF v19`, `A13`, `B1`, `B6`) | Global heartbeats, finite reopening allowances, decaying trace orthogonalization (`B1`: `74%` limit cycles, `100%` `-U` suppression), undirected $U_i U_j$ (`B6`) | **Commutative-Square Pathway Tension** $E = G(AX)-B(FX)$ + **Holonomy Self-Correction** (`I2`: `3,817×` in silence) + **2-Morphisms** (`E3, I2`: `4.2×`) + **Richness-Scaled Horizon** (`I4`: `6.3×` longer, `maxGap=197`, `FP=0.000`) | **Substantially resolved** for structured multi-domain worlds; finite worlds still eventually close (see §4). |
| **2** | **Stability vs. Compositional Depth** (`B2`, `B3`, `C2`) | Non-strict $\sigma_{\max} \le 1.00$ linear recurrence (`B2`: blowup), strict $\rho \le 0.90$ contraction (`C2`: depth-25 vanishes), fixed-rank single-unit SLR collapse (`B3`: `85%` error) | **Decoupled Isometric Operators ($\sigma_{\max}=1.00$) + Smooth Dissipative State Map $\phi(z)$** (`C2`: `1.000` at depth 25 & `max||h||=5.38`) + **Matrix-Free Distributed SLR Chains** (`C1/C3/E2/I5`) | **Resolved** (mathematically & on GPU). |
| **3** | **Duplication vs. Local Neighborhood Starvation** (`A8`, `B5`, `F1`, `G1`, `I1`, `I1b`) | Global softmax (`B5`: collapsed at `K=128`), unsigned `|cos|` dedup (`F1`: killed `-U`), blind pair sampling without spectral resonance (`I1`: `ret=0.0284, d1=18.8, d2=0.0`; `I1b` affinity rewiring alone: `d1=16.2, ret=0.0365, d2=0.0`) | Combine **all four** complementary mechanisms: multi-start $O(\text{deg})$ hop routing (`I1`) + signed marginal-contribution release (`I1`) + basis-invariant spectral-resonance pairing (`G1`) + 2-hop affinity rewiring (`I1b`) | **Open for Gate 1** (individually verified; joint combination in C13 Gate 1). |
| **4** | **Centralizer Ambiguity & Frozen Enduring Memory** (`A4`, `A5`, `H1`, `I2`, `I3`) | Single-pair intertwiners (`A4`: `W3=0.04`), frozen enduring units in silence (`H1`: `r3_rate=0.25`) | **Continuous Non-Frozen Stiffness $\kappa_k(t) \in [0, 0.92]$** (`I3`: `r3_rate` `0.25 -> 0.81`, `2.4×` vs `MoRNN`) + **Closed-Loop Holonomy** (`I2`: `3,817×`) + **Centralizer Inquiry** (`A5`) | **Resolved** in isolated & coexisting temporal/relational labs. |
| **5** | **64D Barren Plateau, GPU Throughput & Crash Continuity** (`C1`, `B4`, `C3`, `D2`, `E2`, `G3`, `I5`) | Random 64D SLR init (`C1`: barren plateau), dense `D×D` matrices (`16 GiB` at `K=65k, D=256`), in-place / warp-racy GPU kernels (`I5` initial catch) | Local neighbor-subspace init (`C1`: `W2=1.000`) + **Double-Buffered Event-Driven Matrix-Free SLR CUDA Physics** (`I5`: `145 MB`, `269 us/round`, `96.9%` work avoided, `0` inactive drift, `0` checkpoint mismatches) | **Resolved** for core GPU physics; dynamic rewiring/temporal GPU kernels next. |

---

## 4. Honest Remaining Scientific & Engineering Gaps

We must be completely transparent about what is **NOT yet solved** before authorizing a week-long unattended living individual:

1. **Finite-Closure Bound Under Finite Worlds:** Even with intertwiners, transitive squares, holonomy self-correction, and 2-morphisms (`I4`), a finite synthetic world of 4 orthogonal domains has a finite algebraic closure. Sustained development over **days and weeks** requires either (a) rich, high-dimensional continuous experiential streams with partial/approximate symmetries, contextual regimes, and retrospective reinterpretation, and/or (b) **autonomous centralizer-driven inquiry (`A5`)** in the autonomously-open condition — while keeping closed-silence viability strictly distinct from open-world foraging.
2. **Sparse-Graph Relational Co-Location at Scale (`I1 / I1b`):** Eliminating duplicate cliques (`d1: 41.8 -> 18.8`) is necessary for bounded memory, yet sparse local neighborhoods (`deg = 8..12`) require **affinity-guided local rewiring** (or multi-hop relational routing) so non-redundant operators from distinct domains reliably meet to form `2+2` squares and `3+`-hop chains without global enumeration.
3. **Full End-to-End GPU Integration:** `Exp I5` proved the core GPU-native SLR pathway-tension + event-queue + continuous stiffness + crash-safe checkpoint engine on RTX 5060 Ti (`sm_120`). However, **temporal statefulness (`h_t` rollouts)**, **marginal-contribution resource release**, and **local 2-hop affinity rewiring** have so far been verified on CPU (`M5 Pro`) and have not yet been unified into the single GPU-native runtime.
4. **Realistic Experiential Grounding Beyond Toy Rotations:** All Waves A–I used synthetic orthogonal/projective/temporal operator worlds (`D = 6..256`). We have not yet tested how matrix-free SLR pathway tension handles noisy, non-orthogonal, streaming real-world or rich-environment sensory embeddings without collapsing or exploding.

---

## 5. Recommendations for the Next Campaign (Campaign 13 — Candidate V5 Reference Medium)

### 5.1 Scientific Readiness Verdict
**Ready to transition from exploratory mathematical prototyping to a disciplined Candidate V5 Engineering & Longitudinal Viability Campaign (Campaign 13)** — **NOT yet ready** to launch an unattended 7-day run on day one. We should follow a strict progressive 4-gate ladder.

### 5.2 Recommended Candidate V5 Architecture (Minimal, Unified, Zero-Executive)
Build a clean, standalone experimental V5 substrate (preserving V4 untouched in `v4/`) centered on **five unified primitives**:
1. **Single Element Representation:** Factored SLR operator $U_k = (s_k, L_k, R_k)$ (`D=64, r=8` initially; scalable to `D=256`) + local temporal state $h_k(t)$ + grounded anchor buffer $X_k$ + continuous stiffness $\kappa_k(t) \in [0, 0.92]$ + sparse local neighbor list (`deg = 12`).
2. **Single Relational Law:** Matrix-free commutative-square pathway tension $E_k = G_k(A_k X_k) - B_k(F_k X_k)$ + anchor Gram-isometry non-degeneracy, operating identically across empirical operators, intertwiners, transitive compositions, closed-loop holonomy triangles, and 2-morphisms (zero depth/level branches).
3. **Decoupled Temporal Dynamics:** Isometric operators ($\sigma_{\max} = 1.00$) + smooth dissipative state update $h_{t+1} = \phi(U_k h_t + x_t)$, evaluated against matched-capacity `Mixture-of-RNNs` and state-space baselines.
4. **Strictly Local Resource & Topology Governance:** Multi-start $O(\text{deg})$ local hop routing + marginal-functional-contribution resource release (signed `func_rel_diff`, preserving `-U` contradictions) + local 2-hop functional/anchor-affinity rewiring.
5. **GPU-Native Asynchronous Runtime & Passive Observatory:** Double-buffered residual event queue (`I5`), bit-exact crash-safe checkpointing (`G3, I5`), optional passive $\le 1\text{ Hz}$ physical-time awareness (never a cognitive trigger), and a strictly read-only observatory measuring functional transfer, holonomy self-correction, retention, and genuine silent-pause-to-renewal intervals.

### 5.3 Proposed Progressive Gates for Campaign 13
- **Gate 1 — Unified GPU-Native Coexisting Engine (`gpu1` RTX 5060 Ti):** Unify `I5` (SLR pathway tension + event queue + stiffness + bit-exact checkpoint) with temporal rollouts (`I3`), marginal resource release (`I1`), and local 2-hop affinity rewiring (`I1b`). Verify `inact_err = 0`, `ckpt_mismatches = 0`, `FP = 0.000` on all 3 nulls, and end-to-end multi-hop + 2-morphism + holonomy emergence in ONE GPU-native binary.
- **Gate 2 — Rich Continuous & Noisy Experiential Benchmark (vs. Matched Baselines):** Move beyond 3–4 clean orthogonal domains to a rich multi-era, noisy, partially-observable continuous dynamical environment (e.g., 10+ coupled regimes with overlapping/hidden symmetries and non-orthogonal perturbations) benchmarked head-to-head against matched-capacity `MoRNN` / SSM baselines on retention, unseen regime transfer, and closed-silence holonomy self-correction.
- **Gate 3 — First Attended Reference Lifetime (6–24 Hours on `gpu1`):** Establish one continuously observed reference individual under strictly passive read-only telemetry, alternating structured open experiential eras with multi-hour closed silence (zero rescuing, zero external stimulation), plus a mid-run cold-restart drill verifying zero rejuvenation.
- **Gate 4 — Owner-Authorized 7-Day Unattended Reference Individual:** Only after Gates 1–3 pass cleanly, request explicit owner authorization for a 7-day unattended lifetime on `gpu1` (`~145–500 MB` VRAM, leaving ample headroom, with automated passive termination on numerical collapse or pathological recurrence).

---

*V4 (`feat/v4-dev-campaign-12` at `e581632`) and `main` remain completely untouched. No self-merge or roadmap gate promotion performed.*
