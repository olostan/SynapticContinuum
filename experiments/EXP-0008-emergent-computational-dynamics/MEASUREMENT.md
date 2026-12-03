# EXP-0008 — Measurement Without Scripting, Interventions & Controls

**Status:** `DESIGN ONLY — NOT RUN`  
**Principle:** Measure causally consequential internal organization without scripting target thoughts, without making `cat/box` task accuracy a prerequisite for emergence, and without letting retrospective decoders fabricate meaning. No universal cognition score.

---

## 1. Testbed Regimes (Informative Instruments, Not Destinations)

Rather than one monolithic benchmark, EXP-0008 uses four compact, strictly observable (Layer-3-only, zero hidden state/symbol leakage) continuous-time regimes designed to isolate distinct phenomena:

1. **Regime M1 — Free-Running / No-Task Nonstationary Stream:** Asynchronous continuous-time multi-channel signal streams with latent motifs, variable silence gaps, and sudden regime shifts (no task prompt, no external reward). Probes spontaneous assembly formation, quiescence, cross-scale interaction, and change-point transitions.
2. **Regime M2 — Delayed Relational Conjunction & Multi-Relation Capacity ($k \in \{1..4\}$, $d \in [4, 32]$):** Minimal continuous/vector sensory streams encoding directed relational events (`A→B` vs `B→A`) with variable intervening distractors and silence gaps, tested via pre-revelation `P_pending` probes on (a) familiar pairings, (b) **seen-identity role-swap**, (c) **unseen identities**, and (d) $k \in \{1, 2, 3, 4\}$ simultaneous relations sharing entities. Directly isolates EXP-0006's `T-BPTT=8` and role-swap failure modes without requiring symbolic object names.
3. **Regime M3 — Decoupled Volatility / Noise / Compute-Cost Environment:** Independently varies (i) true transition volatility (requires higher plasticity), (ii) irreducible observation noise (requires lower plasticity / precision damping), and (iii) action/compute budget pressure (requires selective quiescence/cadence). Specifically constructed so **5D/3D vector modulation is identifiable** against rank-1 scalar arousal.
4. **Regime M4 — Minimal Active-Sensing Sensorimotor Loop (Optional Track B):** Adds 2–3 low-cost exploratory sensing actions (inspect/wait/shift-port) under finite energy/compute budget, testing whether internally generated uncertainty steers information-seeking beyond matched passive/replayed observation streams.

---

## 2. Operational Metrics (Slot-Free, Non-Linguistic)

Every metric is paired with a matched null and reported with per-seed distributions (never best-seed cherry-picking):

| Phenomenon | Operational Metric | What It Distinguishes |
|---|---|---|
| **1. Sustained / Reproducible Assemblies** | Subgraph/subspace recurrence $P_{\text{asm}}$ across disjoint time windows **plus** re-emergence after transient state reset ($a, x \leftarrow 0$) upon partial cue. | Separates durable learned assembly from static fixed-point freeze or ungrounded limit-cycle chaos. |
| **2. Cross-Scale Interaction** | Interventional sensitivity $\|\Delta S_{\text{macro}}\|_2 / \|\Delta S_{\text{micro}}\|_2$ and lagged transfer entropy between fast activity ($a, x$) and slow/modulatory variables ($r, R, \mathbf{m}, w$) on identical inputs. | Tests whether micro-events causally reshape macro-context and vice versa (separate from mere correlation). |
| **3. Plasticity Effect** | Counterfactual trajectory divergence $\|\Delta S_{\text{plastic vs frozen}}(t)\|_2$ and downstream probe delta between matched checkpoints forked into plastic vs frozen-weight branches. | Isolates durable structural learning from transient recurrent/trace dynamics. |
| **4. Temporal Prioritization** | Differential event-queue/update allocation, latency, and effective gain assigned to high-surprise/consequential events vs routine background events under a **fixed total compute budget**. | Distinguishes genuine dynamic resource reallocation from uniform firing-rate inflation. |
| **5. Perturbation Response** | Recovery half-life $\tau_{\text{rec}}$, state divergence, and downstream decision flip rate under mid-silence freeze, event-delay jitter, targeted ablation, and noise injection. | Quantifies stability, sensitivity, and causal necessity vs sham (`0.000`). |
| **6. Learned Reciprocal Modulation** | Bidirectional causal test: (a) clamping/shuffling/severing $\mathbf{m}$ degrades adaptation/calibration, **AND** (b) intervening on internal history/counterevidence alters $\mathbf{m}(t)$ and subsequent retrieval/plasticity. | Separates genuine reciprocal modulation from fixed gain schedules or one-way sensory arousal. |

---

## 3. Independent Functional Evidence & Anti-Decoder-Fabrication Guards

Activity entropy, high-order compression (as in BFF), or sustained oscillation **alone** never count as cognitive progress (cf. Mitchell et al. 1993). Independent functional evidence requires at least two of:
1. **Prediction of unseen consequences:** Pre-revelation `P_pending` scored strictly *before* outcome observation (`NLL`, Brier score, balanced accuracy).
2. **Meaningful recombination under perturbation:** Above-chance transfer on unseen identity pairings, role swaps, and novel conjunctions of seen dynamics.
3. **Causal reuse:** Targeted ablation or transplant of an internal assembly selectively impairs dependent downstream predictions/actions while leaving orthogonal control probes intact.
4. **Retention & revision:** Retention across intervening silence/distractors *combined with* calibrated belief/behavior revision when world rules invert (counterevidence).

**Readout Isolation & Decoder-Fabrication Controls:**
- Any optional retrospective probe/readout is **read-only**, trained on frozen isolated snapshots, and never feeds gradients or signals back into the substrate.
- **Mandatory Null-Readout Baseline:** Run the exact same readout architecture on (a) a frozen untrained substrate, (b) a random-projection substrate, and (c) raw time-only / memoryless inputs. Any score achievable on a frozen/random substrate is **decoder computation**, not substrate emergence; only the *causal delta* above these controls is attributed to the substrate.
- **Distinguish decoded label from intrinsic representation:** Never label an internal cluster "fear", "cat", or "self-awareness" from decoder correlation alone.

---

## 4. Causal Intervention & Control Matrix

All interventions hold the external observation stream, elapsed physical time, and compute budget fixed:

| Control / Intervention | Operational Procedure | Confound Eliminated |
|---|---|---|
| **`I0_sham` (Self-Transplant)** | Replace target state/modulator with the run's own state at the same boundary. | Verifies `0.000` (`< 1e-5` float) instrumentation invariance. |
| **`I1_clamp_mod` / `I2_shuffle_mod`** | Fix $\mathbf{m}(t) \equiv \bar{\mathbf{m}}$, or permute $\mathbf{m}(t)$ across time windows. | Tests necessity and temporal contingency of modulation. |
| **`I3_scalar_mod`** | Project $\mathbf{m}(t)$ to rank-1 scalar with matched parameter count. | Eliminates 5D modulation complexity theater. |
| **`I4_norm_matched_transplant`** | Transplant $\mathbf{m}(t)$ from an unrelated episode **with matched state-norm/energy scaling** (*blinded-critic repair*). | Prevents out-of-distribution norm-shock false positives in naive donor transplants. |
| **`I5_sever_feedback`** | Zero activity/history $\to \mathbf{m}$ pathway while keeping sensory $\to \mathbf{m}$ intact. | Isolates reciprocal modulation from one-way sensory drive. |
| **`I6_fixed_tau`** | Clamp $\tau$-modulation and collapse heterogeneous $\tau$ bands to their geometric mean. | Tests whether heterogeneous timescales actually help. |
| **`I7_frozen_plasticity` / `I8_silence_noise_replay`** | Fork checkpoint with $\eta_w=0$; compare endogenous silence vs zero-compute freeze vs matched-variance noise vs open-loop replay. | Separates durable learning, transient traces, and genuine endogenous work from drift or replay. |
| **Pareto Resource Reporting** | Report accuracy/functional gain vs trainable params, `n_executed`, peak RAM, and wall time across `HPF-AE-v2`, `SEPRS-v2`, and `B0–B5`. | Prevents unfair compute/memory advantages from masquerading as architectural wins. |

---

## 5. Competing-Hypothesis Outcome Interpretation Table

| Observed Pattern | Assemblies & Cross-Scale | Causal Ablations / Transplants | Functional Evidence (Pred / Swap / Revision) | Beats Equal-Resource `B3–B5`? | Scientific Verdict |
|---|---|---|---|---|---|
| **`H_substrate`** | Sustained, reproducible, non-runaway | `I0=0`; `I1–I5` confirm bidirectional causality | Above chance; survives role-swap, unseen IDs & revision | Yes (or Pareto-superior memory/$O(1)$ scaling) | **Mechanism Supported** (bounded to tested regime) |
| **`H_conventional_baseline`** | Weak or matched by `SSM`/`Hopfield` | Standard recurrent sensitivity only | Matched or beaten by `B3_ssm`, `B4_replay`, or `B5_hopfield` | **No** | **Prefer Simpler Baseline** (revise theory) |
| **`H_surface_memorization`** | Brittle; collapses on unseen IDs | Fails role-swap (`<= 0.50` or inverted) | High familiar score, fails swap/unseen (EXP-0006 mode) | No | **Falsified (Surface Shortcut)** |
| **`H_oscillation_chaos`** | High entropy / persistent firing | Perturbations cause random drift | Chance functional prediction / revision | No | **Falsified (Ungrounded Dynamics)** |
| **`H_slot_required`** | Clean `k=1` binding, collapses at `k >= 2` | `R`/`z` interference confirmed | `B5_hopfield_dynamic_slot` succeeds where `R`/`z` fail | No (slots win) | **Falsifies Strict Slot-Free Assumption** |
| **`H_artifact`** | Vanishes with monitor off / frozen readout | `I0_sham != 0` or decoder-only gain | Disappears under `P_pending` chronology | N/A | **Invalid Instrument (Fix Before Claims)** |

---

## 6. Mandatory EXP-0006 Instrumentation Fixes Before Any Future Reuse

Per the PR #23 final PI review, EXP-0006 source is **not modified** in this design PR. If any EXP-0006 harness components are reused in future executable work packages, the following five fixes are **mandatory preconditions**:
1. **Gap / Camera / Action Feedback Ambiguity:** Preserve Layer-3-diff supervision (zero hidden `e.parent_id`), but restrict `direct_inside` labeling strictly to verified contiguous same-camera single-action transitions (or label the newly-visible consequence directly) so visibility gaps/camera shifts cannot inject unrelated objects or ambiguous negatives.
2. **Stale Pending Identity & Action-ID Matching:** Gate `PreActionCue` emission on actual cue observability (`observe=True`), bind `P_pending` entries to explicit `(action_id, tick_id)` rather than container-only matching, and cancel/expire stale pending entries deterministically on gaps or resets.
3. **Checkpoint Trace Continuity:** Carry global `(event_cursor, obs_cursor)` across `WorldSimulator` restores and append/audit trace segments rather than resetting trace arrays on restore; test live OS subprocess restart at a **verified active pending-cue/reveal boundary**, not only a stale-pending boundary.
4. **Locked Config Enforcement:** Enforce (not merely record) `config_hash`, `schema_version`, `git_dirty: false`, and unique run IDs in the official runner before execution begins.
5. **Balanced Held-Out Panels & Factorized Swap Hygiene:** Replace `generate_heldout_panels()` (`UNIT_TEST_FIXTURE_ONLY_GATE1_PANELS_PENDING`) with balanced depth/role panels; during role-swap diagnostics, preserve semantic attributes, re-sort canonical observation ordering, and audit label/observation invariance.
