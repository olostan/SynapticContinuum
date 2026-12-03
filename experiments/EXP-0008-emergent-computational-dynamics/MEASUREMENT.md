# EXP-0008 — Discovery-First Measurement, Minimal `M1` Track & Causal Interventions

**Status:** `DESIGN ONLY — NOT RUN`  
**Principle:** Measure the six phenomena of the SynapticContinuum research vision **(a)–(f)** directly using cheap online observables, non-mutating cloned-checkpoint causal interventions, and read-only retrospective probes — without task-benchmark gating, without scripted target thoughts, and without a universal cognition score.

---

## 1. Operationalizing the Six Vision Phenomena `(a)–(f)`

| Phenomenon | Cheap Online Observables ($O(1)$/$O(k)$) | Cloned-Checkpoint Causal Interventions (Never Mutate Primary Run) | Read-Only Retrospective Probes (Frozen Snapshots Only) |
|---|---|---|---|
| **(a) Durable distributed traces & altered partial-cue / novel-combination response** | Slow-state drift $\|\Delta S_{\text{slow}}\|_2$ across silence gaps; response divergence $\Delta R(c_{\text{partial}})$ to repeated partial cues before vs after intervening experience. | **Reset-and-Cue (`I_reset_cue`):** Clone checkpoint, zero fast state ($a,x \leftarrow 0$) while preserving slow traces/weights/tapes, inject partial cue or novel pair $(A,B)$, compare vs naive/frozen-plasticity clone (`I7`). | **Cue-Completion & Novel-Combination Probe:** Linear/MLP readout on frozen post-cue states classifying unshown co-occurring partner $B$ or distinguishing seen-component novel pairs from shuffled controls. |
| **(b) Competing/cooperating endogenous activity & pathway recruitment (incl. silence)** | During silence ($\text{OBS}=\emptyset$), log active-component entropy, mode-switching rate between subgraphs, silent event count, and trajectory arc length. | **Silence-vs-Freeze-vs-Noise (`I8`):** Fork at silence onset into (1) endogenous evolution, (2) zero-compute freeze, (3) matched-variance noise, (4) open-loop replay; measure downstream divergence on a *later* probe cue. | **Pathway-Recruitment Decoder:** Cluster silent-window trajectories and test whether distinct endogenous modes predict distinct post-silence cue sensitivities above `I8` controls. |
| **(c) Heterogeneous effective timescales & priorities (beyond firing rate)** | Per-unit/site effective decay $\hat{\tau}_i(t)$, inter-event interval CV, and **compute-allocation Gini / top-10% share** on high-surprise vs routine windows. | **Split `I6` (`I6a` vs `I6b`):** `I6a` homogenizes baseline $\tau_i^0 \leftarrow \bar{\tau}_{\text{geom}}$; `I6b` clamps dynamic $\tau$-modulation $\tau_{\text{eff}}(t,\mathbf{m}) \leftarrow \tau_i^0$. Plus uniform-cadence equalization control. | **Multi-Horizon Retention Probe:** Decode stimulus identity at lags $\Delta t \in \{2, 8, 32, 128\}\tau_0$ from fast vs slow partitions; test whether priority-routed events retain higher causal leverage per op. |
| **(d) Bidirectional modulation feedback** | Online cross-lagged transfer entropy $\text{TE}(\text{act} \to \mathbf{m})$ and $\text{TE}(\mathbf{m} \to \text{routing}/\tau/\eta_w)$ *(association only; causality confirmed via interventions)*; $\|\mathbf{m}(t)\|$ covariance with surprise/noise/load. | **Bidirectional Battery:** `I1_clamp_mod`, `I2_shuffle_mod`, `I3_scalar_mod` (matched DOF/range/cost), `I5_sever_feedback` (zero internal $\to \mathbf{m}$), and **Context-Matched Opposite-History Delayed Donor Transplant (`I4_fixed`)**. | **Modulatory Identifiability Probe:** Predict effective gain, $\tau_{\text{eff}}$, and plasticity rate from $\mathbf{m}(t)$ vs rank-1 scalar projection. |
| **(e) Functional assemblies, structural reorganization & bounded BFF-style lineage** | Subgraph/subspace recurrence $P_{\text{asm}}$ across disjoint windows; **bounded structural lineage ring buffer** ($K_{\text{lin}}=10^4$ edits/rewrites storing `(parent_op_hash, site, motif_id, t)`, zero feedback to dynamics) tracking ancestry collapse & operator reuse. | **Targeted Assembly Ablation / Transplant:** Silence/lesion top-recurrent assembly $A^*$ vs norm-matched random subgraph of equal size; test selective impairment on dependent downstream cues while orthogonal cues stay intact. | **Effective-Operator & Lineage Audit:** Cluster lineage trees to detect conserved multi-step rewrite motifs/operators recurring across sensory contexts; distinguish world-coupled operators from `MONOCULTURE_DOMINANCE`. |
| **(f) Rare transitions in internal organization (stable OR itinerant)** | **Dual-Regime `M1` Primary Detector:** (1) *Structural shift:* CUSUM / Page-Hinkley on slow-weight/lineage/compression-gain rate; (2) *Itinerant/evolving shift:* sliding-window KL/Wasserstein divergence of state-occupancy & transition-matrix rank across macro-windows. | **Pre- vs Post-Transition Fork (`t_pre` vs `t_post`):** Fork checkpoints before and after a detected transition; run identical `M1` continuation + optional `M2`/`M3` probes to separate dynamic-only transition from functional change. | **Regime Classification:** Classify post-transition organization as `STABLE_NEW_REGIME`, `ITINERANT_EVOLVING`, or `TRIVIAL_MONOCULTURE / CHAOS`. |

---

## 2. Primary `M1` Continuous-Time Generator & Secondary Probes (`M2`/`M3`)

### 2.1 Exact Minimal `M1` Observable Stream (Primary Discovery Track)
- **Interface:** Strictly observable asynchronous event stream $(t_k, c_k, v_k)$ over $C = 12$ channels with bounded continuous amplitude $v_k \in [-1, 1]$ (mapped deterministically to 1-byte key $u_k \in \{0..255\}$ for `C³-local`). **Zero hidden truth oracle, zero task prompt, zero required answer target, zero semantic labels.**
- **Generator Laws (Deterministic from Seed):**
  1. *Latent Motif Library:* $M = 6$ directed compositional templates ($A \xrightarrow{\delta_1} B \xrightarrow{\delta_2} C$, jittered $\delta \sim \text{LogNormal}(\mu_\delta, \sigma_\delta)$), including asymmetric pairs ($A \to B$ vs $B \to A$) and **held-out novel combinations** $(A, C)$ introduced only after $t > T_{\text{novel}}$.
  2. *Background Poisson Distractors:* Independent channel pulses at rate $\lambda_{\text{bg}}$.
  3. *Heavy-Tailed Silence Gaps:* Alternating active bursts and silence intervals $\Delta t_{\text{silence}} \in [2\tau_0, 100\tau_0]$ (testing quiescence, `QUIESCENT_WAIT` lazy advancement, and endogenous reactivation).
  4. *Unannounced Regime Shifts:* Every $T_{\text{epoch}}$, permute motif transition probabilities, swap role-order ($A \to B \leftrightarrow B \to A$), or step $(\lambda_{\text{bg}}, \text{volatility})$.
- **Secondary Cloned-Checkpoint Probes (`M2`, `M3` — Optional, Never Gating `M1`):**
  - `M2`: Delayed relational conjunction & multi-relation capacity ($k \in \{1..4\}$, $d \in [4, 32]$), with balanced pre-revelation `P_pending` probes and optional equal-information `B5_hopfield_dynamic_slot` control.
  - `M3`: Decoupled volatility / irreducible-noise / compute-cost probe, verified in Phase 1 to actually exhibit distinct optimal response axes before claiming multi-dimensional modulation identifiability.

---

## 3. Causal Intervention Discipline (All R4 Fixes Integrated)

1. **Split `I6a` vs `I6b`:** `I6a_homogenize_baseline_tau` ($\tau_i^0 \leftarrow \bar{\tau}_{\text{geom}}$) and `I6b_clamp_tau_modulation` ($\tau_{\text{eff}}(t,\mathbf{m}) \leftarrow \tau_i^0$) are tested separately.
2. **Quiescence Compute Accounting:** Do **NOT** hold realized `n_executed` fixed when testing quiescence; match **maximum available compute budget** $B_{\max}$, report actual realized spend ($n_{\text{exec}} / B_{\max}$), and add an optional iso-compute comparison where needed.
3. **Context-Matched Opposite-History Delayed Donor Transplants (`I4_fixed`):** Pair trajectories sharing (i) identical time/regime phase $t$, (ii) identical recent observable suffix $O_{t-L:t}$, and (iii) matched state norm/energy, but **opposite prior histories** ($H_A$ vs $H_B$ before $t-L$). Measure **delayed downstream divergence** at $t + \delta$ ($\delta > 0$, skipping $t+0$ shock), anchored by `I0_sham < 1e-5`.
4. **Incremental Causal Delta Above Frozen Reservoirs:** Random/frozen dynamical substrates genuinely encode temporal history via fading memory; never dismiss their probe accuracy as "purely decoder computation." Partition baselines cleanly:
   - `B1_memoryless` / `B1_time_only` = pure decoder/clock baseline;
   - `Frozen_Untrained_Substrate` = fixed random-reservoir temporal capacity;
   - Report **incremental causal deltas**: $\Delta_{\text{plastic}} = \text{Score}(\text{Trained}) - \text{Score}(\text{Frozen})$ and $\Delta_{\text{mod}} = \text{Score}(\text{Modulated}) - \text{Score}(\text{Clamped})$.
5. **Exploratory vs Confirmatory Separation:** Unexpected dynamics discovered in `M1` are documented transparently as **exploratory findings** and frozen into preregistered follow-up protocols for independent verification—never retroactively relabeled as preregistered confirmations.

---

## 4. Competing-Hypothesis Outcome Table

| Observed Pattern | Online `M1` Dynamics & Lineage | Cloned-Checkpoint Interventions (`I0–I8`) | Retrospective Functional Probes | Scientific Interpretation |
|---|---|---|---|---|
| **`H_emergent_functional`** | Sustained/itinerant transition survives Tier-1/2 nulls & FDR | `I0=0`; ablation/transplant confirms causal specificity | Positive $\Delta_{\text{plastic}}$ / $\Delta_{\text{mod}}$ on unseen cues/recombination | **Functional Emergence Supported** (bounded to tested regime) |
| **`H_structural_dynamics_only`** | Real structural/lineage transition or `PROVEN_CYCLE` survives nulls | Perturbation alters dynamics, zero functional probe delta | $\Delta_{\text{plastic}} \approx 0$ on functional probes | **Dynamic Reorganization Only** (legitimate finding; NOT cognition) |
| **`H_monoculture_or_chaos`** | Ancestry collapse w/o sensory harvest, or high entropy w/o recurrence | Random drift or uniform impairment | Chance functional probes | **Falsified (Monoculture / Ungrounded Chaos)** |
| **`H_absorbing_or_quiet`** | Certified `ABSORBING_EXTINCTION` or bounded quiet state | Verified by full-state witness certificate | N/A (competing risk in CIF) | **Terminal Absorbing / Valid Quiescence** (preserve & reallocate) |
| **`H_artifact`** | Vanishes when monitor disabled or readout frozen | `I0_sham != 0` or monitor-parity failure | Disappears under strict chronology | **Invalid Instrument (Fix Before Claims)** |

---

## 5. Mandatory EXP-0006 Instrumentation Preconditions (If Reused Later)

EXP-0006 source is **untouched** in this design PR. Any future reuse of EXP-0006 harness components requires: (1) restricting Layer-3-diff `direct_inside` labeling to contiguous same-camera single-action transitions (or labeling newly-visible consequence directly); (2) gating `PreActionCue` on `observe=True` and binding `P_pending` by `(action_id, tick_id)` with deterministic gap/reset expiration; (3) carrying global `(event_cursor, obs_cursor)` across `WorldSimulator` restores and testing live OS restart at a verified active pending-cue boundary; (4) enforcing (not merely logging) `config_hash`, `schema_version`, and `git_dirty: false`; and (5) balanced held-out panels with canonical re-sorting on role-swap diagnostics.
