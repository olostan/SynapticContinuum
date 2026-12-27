# I66–I68: First-Class Temporal Transformation Operators, Rotation-Invariant Local Subspaces & Calibrated Endogenous Hypothesis Genesis

**Date:** 2026-12-27  
**Campaign:** V4 Developmental Campaign 08 (*The Self-Developing Continuum*, [#120](https://github.com/olostan/SynapticContinuum/issues/120))  
**Status:** Active — verified in controlled rotated-subspace labs (`Wave 1A–1C`), real narrative embeddings (`StoryWorld C06`, `Riverbend Almanac`), ASan+UBSan integrity suite (`V4SF v8 + V8C8 + V4RI v3`), and integrated live `continuum_v4_run --c08-self-dev`.  
**No claim of subjective experience, consciousness, or human emotion.**

---

## 1. Scientific Question & Diagnosis of Post-C07 Exhaustion

Campaign 07 established sustained dormant interests (`I56`), supercritical phase-CTC (`I63`), and passive relational descriptors (`I64A`/`I65A`). Forensic inspection of the post-C07 live runtime exposed why integrated individuals still entered an absorbing behavioral freeze after sensory input ended:

1. **Passive, slot-ordered relational nodes:** `RelChangeNode[32]` computed `unit(proto_j - proto_k)` ordered by assembly slot index `k < j` (not observed temporal order) and was never read by `query_interpretation`, `W_endo_256`, or assembly geometry. Monotonic `C_couple` guaranteed permanent exhaustion after at most `12×11/2 = 66` pairs.
2. **Axis-alignment fragility in `I64B`:** Diagonal salience weights `g[D]` in `wave22` relied on axis-aligned synthetic subspaces (`dims 0..7`). Under arbitrary $O(64)$ orthogonal rotations (as in real 256D→64D Hadamard embeddings), diagonal metrics collapse back to isotropic cosine (`RemRecall = 0.000`).
3. **Repeated-clue relaxation drift in `ReflectiveInterestField`:** Re-applying stored clues on every sweep inflated weak `0.12` clues to `p > 0.85` (`100%` false overconfidence, `0.3156` drift over 10 sweeps) with zero new evidence.
4. **End-of-corpus silence blindspot & starved reflective sweeps:** `DevWorldC02::in_silence_window()` remained `false` after corpus exhaustion, and `b.recon.silence_sweep()` was only invoked inside the concern-revival path, starving awakened interests once concerns habituated.

---

## 2. Proposed Unified Mechanisms

### I66 — First-Class Temporal Transformation Operators (`TemporalOperatorField`)
- Records strictly **observed** temporally oriented transitions $\delta_t = \text{unit}(x_t - x_{t-1})$ (`is_observed = 1`) in a bounded ring (`kMaxObsTransitions = 64`).
- During genuine silence, extracts up to `6` orthonormal transformation operators $\{T_m\}$ (`is_observed = 0`) via **normalized-residual deflated Oja/power iteration** gated by an **out-of-sample leave-one-out (LOO) coherence floor** (`loo_coh >= 0.32`, `support >= 3`). When no further shared temporal structure exceeds the noise floor, sets `op_quiet = 1` (**earned quiet**).
- **First-class participation:** Matured operators are *applied* to dormant assembly prototypes $\hat{p}_k = \text{unit}(0.72 p_k + 0.68 T_m)$ to awaken previously remote (`raw_cos < 0.32`) memories, write bounded directed pathways into `W_endo_256`, and propose new discrete hypotheses to open interests.

### I67 — Rotation-Invariant Heterogeneous Local Subspace Geometry (`G_k = (1-\alpha)I + \alpha U_k U_k^\top`)
- Replaces diagonal `g[D]` with a per-assembly rank-2 orthonormal subspace $U_k \in \mathbb{R}^{64 \times 2}$ (`512 B/assembly`), updated online via Sanger's rule (Generalized Hebbian Algorithm) with LP-gated earned quiet.
- 100% invariant to arbitrary orthogonal rotations; allows coexisting regions to specialize into orthogonal subspaces ($U_A \perp U_B$) so remote memories selectively awaken the right region.

### I68 — Calibrated Evidence-Deduplicated Reconsideration & Endogenous Hypothesis Proposal
- `ReflectiveInterestField` (`V4RI v3`, `calibrated_fixed_point = 1`) computes log-odds strictly from `p_init` + distinct observed clues (`is_observed == 1`), yielding **exact `0.0000` repeat-sweep drift**.
- `propose_endogenous_hypothesis()` lets a matured operator propose `h_new = unit(0.70 * origin + 0.71 * T_m)` (`origin_kind = 2`, `is_observed = 0`, conservative prior `0.25`) to the most clue-resonant open/disengaged interest, waking it so **already-observed clues** decide whether the new hypothesis wins.

---

## 3. Falsifiers & Controls
- **Rotation-invariance falsifier:** Compare `HETERO_SUBSPACE_I67` against `DIAGONAL_I64B`, `STATIC_ISO`, and `SHAM_SUBSPACE` under Haar-random $O(64)$ rotations.
- **Null-world quiet falsifier:** On isotropic random transitions (zero shared operator), `OP_FIELD_RANK_R` must extract `0` spurious operators and reach `NullQuiet = 1.000`.
- **Non-circularity & calibration falsifiers:** Repeated sweeps with no new evidence must have `RepeatDrift == 0.0000`; irrelevant operator proposals must not flip already-supported beliefs (`NoiseResist == 1.000`); `op.is_observed == 0` and `obs.is_observed == 1` are enforced fail-closed at checkpoint restore.
- **Live causal controls:** Matched-seed `--c08-self-dev` vs `--c08-op-sham` (random orthonormal operators/subspaces) vs `--c07-adj-rel` vs `--c07-recon-law off`, plus matched-prefix counterfactual forks (`StoryWorld C06` → unseen `Riverbend Almanac`).

---

## 4. Scoped Evidence & Known Limits
- **Wave 1A (`x299` RTX 3080 Ti, `n=32`):** `T1_Cos=0.927`, `T2_Cos=0.722`, `RemAwak=1.000`, `UnseenT1=+0.2571`, `UnseenT2=+0.1313`, `NullSpur=0.00`, `NullQuiet=1.000`; real *StoryWorld C06* extracted cross-story metallic-sound→culprit operator (`al=0.749`/`0.701`) and captured `1.59×` sham delta energy on unseen *Riverbend*.
- **Wave 1B (`x299` RTX 5060 Ti, `n=24`):** `HETERO_SUBSPACE_I67` `RemRecall=0.979`, `HeteroSpec=+0.6290` (`2.43×` vs collapsed `DIAGONAL_I64B` `0.000` / `+0.2588`), `40.96 us/tick` L2-resident at `K=256`.
- **Wave 1C (`lenobox` CPU, `n=64`):** `RepeatDrift=0.0000`, `WeakInflation=0.000`, `OpUnlockAcc=1.000`, `NoiseResist=1.000`.
- **Known limits:** `kMaxObsTransitions = 64` is a bounded recency ring (older story transitions rotate out); linear additive operators `0.72*p + 0.68*T` capture directional shifts but not nonlinear state-dependent rotations; live multi-story and fork evaluations are in progress in Wave 2.
