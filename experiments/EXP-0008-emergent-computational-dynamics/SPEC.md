# EXP-0008 — Emergent Computational Dynamics: First-Principles Substrates

**Status:** `DESIGN ONLY — NOT RUN` (Revised for Final EXP-0008 Design Review; execution authorized ONLY in a new session after PI approval)  
**Branch:** `research/exp-0008-emergent-computational-dynamics`  
**Base Commit:** `c73f675bb8021cc487482783112f703f1f88f76c` (`main`, post-PR #23 merge; EXP-0006 Gate 0 FAIL preserved, Gate 1 paused)  
**Related Documents:** [ARCHITECTURES.md](ARCHITECTURES.md) · [SCALE_AND_TIME.md](SCALE_AND_TIME.md) · [MEASUREMENT.md](MEASUREMENT.md) · [PRIOR_ART.md](PRIOR_ART.md) · [WORKPACKAGES.md](WORKPACKAGES.md) · [PROMPT.md](PROMPT.md) · [manifest.yaml](manifest.yaml) · [REPORT.md](REPORT.md)

---

## 1. Research Question & Discovery-First Mission

> **Primary Question:** Can persistent, locally interacting computational substrates—operating without global backpropagation, without a prompt/response clock, and without predefined semantic/entity slots—develop durable distributed traces, competing/cooperating endogenous activity (including during silence), heterogeneous temporal priorities, bidirectional multi-dimensional modulation, emergent functional assemblies or new effective local operators, and rare longitudinal transitions in internal organization?

**Discovery First, Not Task-Benchmark Gating:** Following PR #24 PI/Owner review (`#7374531633`, `#7374917151`, `#7375127914`), EXP-0008 explicitly decouples three distinct scientific layers that were previously conflated:
1. **Engineering Validity Gate (Mandatory Hard Gate):** Closed local transition laws, exact conservation/boundedness, valid numerical integration, causal chronology, read-only probe/monitor invariance, verified circuit-breaker predicates, atomic restart parity, and resource safety. A broken implementation or law blocks *that variant only*; valid arms continue.
2. **Primary Discovery Track (`M1` Free-Running & Minimally Structured Continuous-Time Streams):** Directly observes the six vision phenomena **(a)–(f)** ([MEASUREMENT.md](MEASUREMENT.md) §1) across scale ($N, D$) and duration ($E, T_{\text{sim}}$) in a native C++20 6–8 hour unattended campaign on Apple M5 Pro 64 GiB. **No task-accuracy gate, no rising-hazard requirement, and no mandatory throughput floor block emergence exploration.** Structural-only transitions are legitimate evidence of dynamics (never automatically labeled "cognition"); interesting discoveries are characterized afterward via cloned-checkpoint causal interventions and read-only functional probes.
3. **Mechanism-Specific Hypotheses (`H1–H4`) & Optional Conventional Controls:** Tested via secondary cloned-checkpoint probes (`M2` delayed relational conjunction, `M3` decoupled volatility/noise/cost) and same-substrate counterfactuals. Conventional baselines (`GRU`, `SSM`, `Modern Hopfield / Dynamic Slot`, `Bayesian`) are **optional disambiguating controls** where relevant—never mandatory competitors for every run and never gates to longitudinal exploration.

---

## 2. Handoff Context (EXP-0006 & EXP-0007)

- **EXP-0006 Gate 0 (`c73f675`, PR #23):** Engineering/instrument checks passed for the bounded continuously observed single-action Rule A sanity regime (`29/29` tests), while the locked `B3_gru_online` learnability criterion **FAILED** (`1.000 / 0.800 / 0.500`; `~75%` of writes beyond `T-BPTT=8`; seen-entity role-swap collapsed `direct_inside` from `1.000 → 0.227` and `0.867 → 0.173`, indicating identity-role dependence though not a unique causal proof). EXP-0006 Gate 1 remains **paused**.
- **EXP-0007 (`REPORT.md`):** H5 found frozen LLM features trailed clean oracle physical attributes (`R0_scratch_attr`, asymmetric input channels) and factor-preserving random controls at `0.6B`, with partial recovery at `27B`/`35B-A3B` (not a blanket failure across all equal-information settings); H6 tested frozen-parameter within-trial interference (`100/1k/10k` continual streams `NOT RUN`); H7 showed transient `k=1..2` retrieval transplant effects. EXP-0008 uses **no runtime LLM oracle and no model downloads**.

---

## 3. Three Closed First-Principles Substrates & Independent Critique

All three substrate families are now **mathematically closed and C++20-executable** ([ARCHITECTURES.md](ARCHITECTURES.md)), each receiving a meaningful share of the 6–8 hour overnight campaign ([SCALE_AND_TIME.md](SCALE_AND_TIME.md)):

| Substrate | Family | Overnight Share | Primary Discovery Focus | Key Mathematical Closure in Revision |
|---|---|---|---|---|
| **`SEPRS-core`** | Minimal adaptive event-driven excitable graph | **~40%** (Primary scalable emergence) | Phenomena (a),(b),(c),(d),(e),(f); large $N \le 10^5$, long uninterrupted $E \le 10^9\text{–}10^{10}$ | Exact integrating-clock hazard $H_a, H_r, \Theta_b$ over piecewise-constant $\mathbf{u}$; $O(1)$ static-pool accumulators $A_p$; event payload snapshots; closed `norm_0`, `c/q/d/w/s_eff/W_u`. |
| **`HPF-AE-v3`** | Precision-weighted predictive field + asymmetric fast weights + eligibility | **~32%** (Local-credit/modulation + discovery) | Phenomena (a),(b),(c),(d),(e); non-equilibrium itinerancy vs gradient-flow reference | PI Lyapunov counterexample verified & fixed via exact gradient-flow reference $\dot{\mathcal{F}} \le 0$; closed RK/Euler-Maruyama + box projection; closed $\mathbf{m}(t)$ ODE; 3 local plasticity variants (no global $\delta_{\text{obs}}$). |
| **`C³-local`** | Conservation-bounded catalytic codelet chemistry (radical) | **~28%** (Constructive operator & lineage emergence) | Phenomena (a),(b),(e),(f); constructive rule creation, bounded BFF-style lineage | Removed smuggled `skill()` oracle & 2-ary slots; exact integer mass conservation $M_{\text{tot}}$; purely local `OBS` prefix-byte energy harvest; 11-op bounded deterministic VM + Gillespie SSA. |

### Independent Critique of PI / Owner Revision Framing (via `/swarm`)
1. **Scope-Compression Risk (3 C++20 Substrates + Circuit Breakers + Profiling in 45–90 min):** Building three distinct native substrates, exact full-state breakers, unit/parity tests, and M5 Pro profiling in `< 90 min` risks silent numerical bugs burning 6h of compute. **Mitigation:** Hard **Preflight Gate** (analytic/conservation parity `< 1e-6`, `M_tot` exact to `0` integer drift, adversarial circuit-breaker test suite, 60s smoke) before launching the overnight clock; if coding takes longer, shorten campaign wall clock within the `<= 8h` cap rather than skipping validation, and isolate/skip any broken variant without blocking valid arms.
2. **Opposite Failure Attractors (`C³-local` Monoculture vs `HPF-AE-v3` Static Freeze):** Unconstrained `C³-local` may form trivial syntactic copy-loops (logged as `MONOCULTURE_DOMINANCE`, never conflated with cognition), while strict gradient-flow `HPF-AE-v3` ($\dot{\mathcal{F}} \le 0$) mathematically freezes during silence. **Mitigation:** Use exact gradient-flow *only* as a deterministic unit-test reference limit; run discovery with asymmetric $R$, dynamic $\mathbf{m}$, and bounded $\sigma(\mathbf{m}) > 0$.
3. **`PROVEN_CYCLE` Under Stochasticity / External Forcing:** Exact full-state recurrence is measure-zero under active `M1` stimuli or nonzero noise/SSA. **Mitigation:** Restrict `PROVEN_FIXED_POINT`/`PROVEN_CYCLE` strictly to autonomous deterministic sub-regimes (zero future external events, $\sigma=\mu=0$, bit-exact `memcmp == 0`); never approximate with float similarity.
4. **Null-Calibration Sample-Size Trap (`R5`):** `0/10` dynamic nulls give a Clopper-Pearson 95% upper bound of `0.259`, not `<= 0.01` (`~299` zero-FP runs needed). **Mitigation:** Two-tier calibration — `n >= 300` cheap surrogate/window nulls for threshold calibration ($\alpha_{\text{cal}} \le 0.01$), plus honest Clopper-Pearson bounds on full-scale dynamic nulls (`K = 5–10`) and Benjamini-Hochberg FDR ($q \le 0.05$).

---

## 4. Operational Summary of Circuit Breakers & Budget Reallocation

To prevent wasting overnight compute on provably dead-end states—**without** ever terminating valid flat or slow-waiting trajectories—every run is classified into one of eight mutually exclusive statuses ([ARCHITECTURES.md](ARCHITECTURES.md) §5, [SCALE_AND_TIME.md](SCALE_AND_TIME.md) §4):

| Status Code | Terminates Run? | Condition (Summary) | Reallocates Budget? |
|---|---|---|---|
| `ABSORBING_EXTINCTION` | **Yes** | Mathematically sufficient full-state proof that zero future activity/reactions can occur under all remaining inputs & dynamics (e.g., empty queue + no future stream + $a_j < \min \theta_j$ in `SEPRS-core`; $x \equiv 0, \sigma_0=0$, no future `OBS` in `HPF-AE-v3`; $\Lambda_{\text{tot}}=0$ globally + no future `OBS` at populated $V_{\text{in}}$ in `C³-local`). | **Yes** (preserve certificate & ckpt) |
| `PROVEN_FIXED_POINT` / `PROVEN_CYCLE` | **Yes** *(autonomous deterministic only)* | Bit-exact (`memcmp == 0`) full Markov state recurrence (including weights, traces, modulation, queue relative times) with zero future external inputs and zero noise/mutation. Saved as potentially interesting emergent organization! | **Yes** (preserve cycle witness & ckpt) |
| `INVALID_NUMERIC` | **Yes** | `NaN`/`Inf`, mass conservation error $\ne 0$ (`C³-local`), or backward-time event ($t_{\text{arr}} < t_{\text{now}}$). | **Yes** (isolate/log defect) |
| `RESOURCE_LIMIT` | **Yes** | RSS exceeds dynamic cap (`60%` free RAM), swap growth `> 256 MB`, or PQ overflow `> Q_max`. | **Yes** (safety stop, not scientific dead end) |
| `QUIESCENT_WAIT` | **No** | Temporarily idle with future external/scheduled events; engine advances lazily in $O(1)$ with exact analytical decay. | No |
| `SUSPECTED_STAGNATION` | **No (Diagnostic Only)** | Flat online statistics or low activity without an absorbing proof. Triggers optional cheap checkpoint; **NEVER stops the run**. | **Never** |
| `ADMINISTRATIVE_CENSOR` / `COMPLETED_BUDGET` | **Yes** (clean end) | Reached predeclared $E_{\max}$ or wall deadline cleanly. | — |

**Preregistered Reallocation Policy:** Released worker slots pull deterministically from a pre-registered FIFO queue: (1) next unstarted independent root seed in the active cell (up to `K_max=15`), then (2) next planned scale/duration cell in `P1–P10`. **Never** restart the same seed from scratch to hide extinction; **never** reallocate based on best apparent score. Absorbing outcomes are analyzed as **competing risks** (Aalen-Johansen CIFs), never independent right-censoring.

---

## 5. Scoped Hypotheses & What Would Change Our Mind

- **H1–H4 (Mechanism Hypotheses):** Scoped to tested $(N, D, E, \text{regime})$; a null or simpler-baseline match narrows the specific mechanistic claim without universally falsifying slot-free representation, multi-dimensional modulation, or larger-scale emergence.
- **H5 (Longitudinal Structural / Organizational Transitions):** Scoped null reporting — `0/K` detections by $E_{\max}$ reports exact Clopper-Pearson 95% upper bound conditioned on $(N, D, E_{\max}, \text{regime})$ alongside competing-risk incidence of extinction/cycles, **never** claiming universal impossibility.
- **What Would Change Our Mind:** (1) Observing sustained structural/lineage transitions in `M1` that survive frozen/shuffled nulls and exhibit causal functional changes on cloned-checkpoint interventions; (2) Observing `C³-local` nucleate sensory-coupled catalytic cycles that resist monoculture collapse; (3) Observing persistent `ABSORBING_EXTINCTION` across parameter sweeps in any substrate, redirecting design toward homeostatic energy/drive laws; (4) Observing `B5_hopfield_dynamic_slot` succeed on $k \ge 2$ shared-entity probes where both `SEPRS-core` and `HPF-AE-v3` collapse, motivating emergent dynamic binding registers.

---

## 6. PR #24 Review Resolution Matrix (R1–R6 + Overnight & Circuit-Breaker Amendments)

| Review Item | Resolution in This Revision | Exact Files Updated |
|---|---|---|
| **R1** (Separate emergence from task competence; remove circular gates) | Decoupled engineering validity from `M1` primary discovery and secondary `M2`/`M3` mechanism probes; removed rising-hazard, `500k/s`, and Track A task-win gates; promoted `M1` and gave `C³-local` an independent ~28% share. | `SPEC.md`, `WORKPACKAGES.md`, `MEASUREMENT.md`, `manifest.yaml` |
| **R2** (`HPF-AE` Lyapunov counterexample & unclosed law) | Verified PI counterexample; derived exact gradient-flow reference ($\dot{\mathcal{F}} \le 0$) with $\operatorname{sech}^2$ and $\pi_i$; closed discrete integrator, box projection, Euler-Maruyama noise, `phi/psi/m(t)` ODE, 7-step order, and 3 local plasticity variants. | `ARCHITECTURES.md` §2 |
| **R3** (`SEPRS` lazy clock, modulation locality, unclosed laws, PDES) | Added exact accumulated-hazard clocks $(H_a, H_r, \Theta_b)$, $O(1)$ static-pool accumulators $A_p$, event payload snapshots, closed `norm_0`/`src=-1`/`c/q/d/w/s_eff/W_u`, removed unclosed `kappa`/`theta0`, deterministic semantic tie-key, and explicit PDES window caveat. | `ARCHITECTURES.md` §1 |
| **R4** (Minimal `M1` instrument & measurement flaws) | Defined exact minimal `M1` continuous-time generator; operationalized 6 vision phenomena `(a)–(f)` + BFF-style lineage ring buffer; split `I6a`/`I6b`; max-available-budget quiescence; context-matched opposite-history delayed `I4_fixed`; incremental delta over frozen reservoirs. | `MEASUREMENT.md` |
| **R5** (Scale counters, M5 Pro hardware, null-calibration trap, competing risks) | Defined substrate-specific 4-level counters; separated `E/N=const` vs `E=const`; native C++20 M5 Pro layout & `W in {1,6,12,18}` profiler; two-tier null calibration (`n >= 300` surrogates + honest Clopper-Pearson dynamic UB); Aalen-Johansen competing-risk CIFs. | `SCALE_AND_TIME.md`, `manifest.yaml` |
| **R6** (`PRIOR_ART` *Computational Life* v2 & EXP-0006/0007 precision) | Fixed 40% in 16k epochs (1,000-run dist), $2^{17}$ case study epoch ~2354/2355, separate ~15M book example, SUBLEQ finite result + RSUBLEQ4 25B seeded takeover, unreached theoretical error threshold, character-read cap, and qualified EXP-0006/0007 wording. | `PRIOR_ART.md`, `SPEC.md` |
| **Comment 2** (6–8h unattended native C++20 campaign, 1 execution PR, new-session `PROMPT.md`) | Unified execution into one self-contained 6–8h C++20 campaign plan (`40% SEPRS / 32% HPF-AE / 28% C³-local` + long lifetimes + nulls) with `caffeinate` supervisor and complete standalone new-session `PROMPT.md`. | `WORKPACKAGES.md`, `SCALE_AND_TIME.md`, `PROMPT.md`, `manifest.yaml` |
| **Comment 3** (Mathematically sound circuit breakers & budget reallocation) | Added closed sufficient predicates for `ABSORBING_EXTINCTION`, `PROVEN_FIXED_POINT/CYCLE`, and `QUIESCENT_WAIT` per substrate, 8-code taxonomy, adversarial false-positive test fixtures, FIFO reallocation policy, and competing-risk reporting. | `ARCHITECTURES.md` §5, `SPEC.md` §4, `SCALE_AND_TIME.md` §4, `PROMPT.md`, `manifest.yaml` |
