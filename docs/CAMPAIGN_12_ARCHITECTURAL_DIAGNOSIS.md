# SynapticContinuum V4 — Campaign 12 Architectural Re-Examination
## *Why Finite Developmental Algorithms Exhaust, What `V4SF v19` Proves, and the Path to Self-Renewing Development*

**Date:** 2026-12-29 *(Closeout calibration note added 2026-12-30)*  
**Original Research Branch & Archival Tag:** `feat/v4-c12-self-renewing` (`archive/c12-v19-and-v5-foundations` at `6cabd94`), branched from `feat/v4-dev-campaign-12` (`archive/c12-v4sf-v18.4` at `e581632`).  
**Preservation Note:** In the closeout PR, the experimental `V4SF v19` runtime diff and Wave 7A/7B scripts are preserved under [`archive/c12_v19_experiment/`](../archive/c12_v19_experiment/README.md) rather than overwriting the accepted `v4/` runtime.

> [!IMPORTANT]
> **Scientific Calibration (2026-12-30):** `V4SF v19`'s cessation (`sw = 0` over 2 hours in `C12-REF-V19`) proves that removing periodic heartbeats exposes **exhaustion of scheduler-eligible work under V4SF's own scheduling, fatigue, and eligibility laws** (operating over a finite 1-step archive). It does **not** by itself prove fundamental structural exhaustion of all meaningful developmental opportunities in the substrate. Likewise, `Wave 7A` (`I132`) is a calibrated toy Track-A prototype whose original setup included ground-truth coordinate hints, an artificially depth-limited baseline, and a flat-control false positive that motivated the strictly hint-free, null-controlled foundational explorations in Waves A–I.

**Context:** Written in direct response to the PI scientific review ([Issue #128 comment #8181800576](https://github.com/olostan/SynapticContinuum/issues/128#issuecomment-8181800576)) and Owner architectural mandate to confront the root cause of developmental exhaustion rather than layering compensatory mechanisms.

---

## 1. The Central Architectural Discovery

When we stripped away **every** periodic heartbeat (global `10 Hz`, adaptive `10 Hz -> 1 Hz`, local `18.4 Hz`, and level-triggered `observe_physical_time()`), removed the hardcoded `c12_sloop_reopens < 3` cap, and built a **truly event-driven, hardware-speed `V4SF v19`** verified with **strictly zero-mutation `--probe-readonly` probes**, we uncovered a fundamental architectural truth about `V4SF`:

> **Prior versions (`V17`, `V18.1`) appeared developmentally active for 25–60 minutes in closed silence largely because they rate-limited a small Monte-Carlo stepper (`maybe_retrograde_sweep`) to `1–10 Hz`. Once decoupled from periodic clocks and executed asynchronously at hardware speed (`V4SF v19`, `Wave 7B`), the current 1-step operator/archive medium exhausts its scheduler-eligible work under V4SF's own scheduling, fatigue, and eligibility laws in `70–117` sweeps (seconds) and settles honestly to `0.000 Hz`.**

This is an honest, load-bearing diagnostic result — not a failure to manufacture activity, and **not by itself proof of fundamental structural exhaustion of all meaningful developmental opportunities** — showing that removing periodic clocks exposes rapid exhaustion of *scheduler-eligible work* in the current `V4SF` pipeline, motivating both scrutiny of V4's eligibility/fatigue laws and exploration of alternative generative spaces.

---

## 2. Empirical Evidence (`Wave 7A` & `Wave 7B`)

### A. Track-A First-Principles Lab (`Wave 7A` on Apple M5 Pro, `n=64`)
File: [`docs/campaign12_evidence/wave7a_self_renewing_medium_m5.json`](campaign12_evidence/wave7a_self_renewing_medium_m5.json)
- **Reciprocal Coordinate-Operator Autocatalysis (`I132`) on `DEEP_4ORDER`** (4 nested compositional/context-gated orders where Orders 3 & 4 are mathematically invisible in raw $x$ until Orders 1 & 2 transform $\Phi(x)$):
  - `FINITE_PIPELINE_V18`: stalled at `depth=2.00`, `reach4=0.000`, `HO_MSE=0.03184`, `post_settle_sweeps=600.0` (1 Hz timer).
  - `UNBOUNDED_NO_OOF`: naive cap removal overfitted noise (`depth=12.00`, `NOISY_TV FP=1.000`, `HO_MSE` degraded `0.00633 -> 0.00669`).
  - **`I132_EVENT_1HZ` & `I132_EVENT_0_05HZ` (`20×` cadence contrast):** **Bit-for-bit identical** (`depth=3.83`, **`68.8%` reached Depth 4+**, `HO_MSE=0.02141` [`-32.8%`], **`NOISY_TV FP=0.000`**, **`post_settle_sweeps = 0.0`** — literal 0 Hz quiet once grounded structure is exhausted!).
- **Conflicting-Key Law Retention (`I131v2` vs `I131v1`, PI concern `S4`):**
  - On opposite transformation laws ($+T$ vs $-T$) sharing identical keys ($|\langle k_a, k_b \rangle| > 0.90$), key-only `I131v1` retained the rare law on only **`51.6%`** of seeds, whereas **joint key × signed-delta redundancy (`I131v2`)** retained it on **`100.0%` (`64/64`)**.

### B. Living CUDA Audit of `V4SF v19` (`Wave 7B` on `gpu0`, 240s closed from `C12-REF-V17 ckpt_e3`)
File: [`docs/campaign12_evidence/wave7b_v19_cadence_and_readonly_audit_gpu0.json`](campaign12_evidence/wave7b_v19_cadence_and_readonly_audit_gpu0.json)
- **Zero-Mutation `--probe-readonly` (`B2`):** Confirmed legacy `--freeze-learning` was mutating `SignificanceField` via `observe_transition` (`C05` appeared `0.385` vs true uncontaminated fixed-state `0.61259`).
- **True `20×` Cadence Contrast (`1.0 Hz` [`1000 ms`] vs `0.05 Hz` [`20,000 ms`] passive external time awareness):**
  - `V19_EVENT_1HZ`: `sw=117`, **`tail=0.000 Hz`**, **`nov=298`**, **`turn=3`**, **`cat=5`**, **`lawTV=0.0234`**, strictly read-only probes improved ALL 3 worlds vs ancestor (`C05: 0.61259 -> 0.61194`, `RB: 0.64870 -> 0.64631`, `CONJ: 0.27682 -> 0.26751` [`-0.00931`]).
  - `V19_EVENT_0_05HZ`: `sw=70`, **`tail=0.000 Hz`**, **`nov=298`**, **`turn=3`**, **`cat=5`**, **`lawTV=0.0233`** (`99.6%` identical), `RO C05=0.61235, RB=0.64355, CONJ=0.27726`.
- **Sanitizer & Parity Verification (`v4_test_c11_integrity` `42/42 PASS`, `v4_test_c12_integrity` `24/24 PASS` ASan+UBSan):**
  - Non-vacuous `T5`: settled populated bank reports `has_lawful_internal_work == false` across `+1s`, `+60s`, and `+3600s` (literal `0 Hz` quiet).
  - `T6`: full `"VC12" v3` uninterrupted vs checkpoint-restored developmental trajectory matches bit-for-bit (`c12_catalytic_transfers`, `c12_sloop_reopens`, `c12_analogy_bridges`, `c08_region_law_tv`).
- **Uninterrupted 2-Hour Reference (`C12-REF-V19`, `gpu1`, `7,200s` closed, [`ref_v19_gpu1_summary.json`](campaign12_evidence/ref_v19_gpu1_summary.json)) — COMPLETED:**
  - After 3-world childhood (`era1_c05`, `era2_c08`, `era3_conj`: `bops=5, refl=1, nov=4, turn=0, lawTV=0.0013, fin=True`), the individual executed **literally `sw = 0` sweeps** across the entire **`7,200s` (2-hour)** strictly closed silence (`obs=0, turn=0, nov=4, lawTV=0.001288, fin=True`), because `V4SF v19`'s hardware-speed event-driven pass had already exhausted all scheduler-eligible 1-step work during childhood under V4SF's eligibility and fatigue gates!
  - Updated `I122` (`v4_rqa_viability.py`) honestly classified the full 2-hour trace as **`QUIET_UNPROVEN_VIABILITY` (`stagnation_hazard = None`)**, rather than manufacturing a false `0.20` safe score or stimulating activity.
  - **Bottom Line:** This is a clean negative diagnostic result on `V4SF v19`: removing periodic clocks exposes that `V4SF`'s current 1-step scheduling and eligibility machinery ceases endogenous activity in closed silence rather than self-renewing over hours. While this does **not** prove structural exhaustion of all possible internal opportunities (scheduler/eligibility starvation remains a distinct factor), it motivated the exploratory operator-algebraic investigations in Waves A–I (Section 3) as one candidate direction alongside future re-examination in Campaign 13.

---

## 3. Why `V4SF v19` Ceased Scheduler-Eligible Activity in Closed Silence — Candidate Hypotheses

Our diagnosis highlights **two distinct factors** behind `V4SF v19` settling to `0.000 Hz` during closed silence (which should be separated from any claim of proven structural exhaustion):

1. **Scheduler/Eligibility Starvation & Finite 1-Step Archive Bounds:**
   Under `V4SF`'s current scheduling, fatigue, and eligibility laws operating over a finite archive $\mathcal{E}$ of $N=256$ noisy transitions $(x_t, x_{t+1})$, the grounded 1-step OOF learner rapidly exhausts scheduler-eligible 1-step prediction gains on $\mathcal{E}$ — and on a modern GPU, exhausting those eligible checks takes seconds, not hours.
2. **Candidate Architectural Limitations of `V4SF` (Exploratory Hypotheses for Next-Generation Design):**
   `V4SF` fits 1-step transformations $x_t \mapsto \Delta x_t$ over a small fixed ring buffer (`256` transitions) and a small fixed `durable_bank` (`128` key-val slots). Three candidate ingredients were subsequently explored in isolated mathematical laboratories (Waves A–I) to test whether richer relational spaces expand internal developmental opportunities:
   - **Compositional Operator Algebra ($A_k \circ \dots \circ A_1$):** Testing whether compositions of acquired operators commute (`[A_i, A_j] = 0`) or generate **internal path contradictions** ($A_i(A_j(x)) \neq A_j(A_i(x))$), creating genuinely new internal problems from acquired laws without external stimuli.
   - **Unified Operator-Coordinate Medium (Deleting Legacy Sidecar Tables):** Merging `op_nodes`, `bilin_ops`, `meta_phi`, `c11_refl_nodes`, and `durable_bank` into a **single** recursive operator-coordinate field where every verified operator immediately becomes a composable coordinate $\phi_m(x)$ for higher-order discovery (`Wave 7A` showed this unlocks Depth 1 $\to$ 4+ cleanly with `0.0%` Noisy-TV FP).
   - **Cross-Domain Structural Homomorphism Discovery:** Searching for graph/algebraic isomorphisms between operator sub-networks acquired in orthogonal eras (not just 1-step vector cosine alignment), coupled to **open, ongoing experience** so finite archives are continually enriched rather than sealed permanently.
