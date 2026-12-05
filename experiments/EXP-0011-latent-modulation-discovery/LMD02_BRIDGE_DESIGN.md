# LMD-02 Bridge Design — Meaningful Native Persistent-Field Modulation (Design Only)

**Status:** `DESIGN_ONLY_NOT_IMPLEMENTED` — Proposed follow-on to LMD-01 (`EXP-0011`), contingent on LMD-01 passing its cross-domain observational and causal gates (F1–F4 in [SPEC.md](SPEC.md)).

---

## 1. Purpose & Non-Negotiable Grounding Rule (Decoupled Two-Track Structure)

Per PI review (`PR #36 #7432905259 §6`), **native SynapticContinuum progress must NOT depend entirely on Qwen LMD-01 success**. We explicitly split native work into two independent tracks:
1. **Track 1 — Independent Native Positive Control (Decoupled from Qwen):** Establish a small, meaningful, seeded persistent field (`C++20`) with known grounded relations and engineered local prospective-selection modulation, compared under shared sensory apertures and compute budgets against a static priority scheduler and trained GRU.
2. **Track 2 — Compiled Teacher Effects (Gated on Validated Teacher Mechanism Only):** Compile external teacher modulation evidence *only* if a teacher discovery study passes its observational and causal specificity gates (never force compilation after a null/weak result like LMD-01).

**Hard guardrails:**
- **Compile validated causal influence effects only** — never static final-token CKA geometry.
- **No runtime teacher, no transformer layer/coordinate dependence, no global emotion vector, no hardcoded pleasant/unpleasant categories, no scripted thought sequences, and no mandatory external query.**
- **Explicitly distinguish engineered initialization from neural mechanism inheritance:** Any hand-seeded or offline Qwen-generated small world knowledge base is an *engineered positive control*, never presented as emergent neural inheritance.
- **Explicitly distinguish externally grounded utility from linguistic interpretation or subjective experience.** If no externally checkable utility metric can be met, revise the design rather than running abstract dynamics.

---

## 2. Meaningful Nonlinguistic World & Grounded Knowledge Seed

### 2.1 Continuous Partial-Aperture Micro-World (No Episode Resets)
Instead of single-shot classification or abstract XOR/rule benchmarks, LMD-02 uses a **continuous-time, nonlinguistic persistent environment** (e.g., a multi-room / multi-station household-workshop simulator with numeric sensory channels and discrete/continuous affordances):
- **Partial sensory apertures:** At any tick $t$, the native field observes only local sensory channels (e.g., current station sensors, ambient cues like timer tone / power-load hum / weather-pressure drop, and a local resource meter). Distant stations' states are unobserved unless inspected or remembered.
- **Grounded causal relations & unfinished intentions:**
  - Several concurrent, independently checkable processes evolve on **heterogeneous timescales** (e.g., a slow thermal/cooking process, an unfinished repair/commit task with a prerequisite, a depleting battery/supply, and an intermittent external opportunity window).
  - External events can block or unblock an unfinished activity, introduce a latent hazard (predictable from two converging cues before damage occurs), or open a brief low-cost alternative.
- **Optional actions, no mandatory query:** The system may emit an external action (move/inspect, resume unfinished task, trigger precaution, take alternative) or **remain silent/idle** (saving compute/energy). No prompt asks it "what should you do next?"

### 2.2 Positive Control Knowledge Seed
- All experimental arms start from the **exact same small grounded knowledge seed** (encoded as distributed local receptive affinities / associative pathways, NOT explicit labeled concept nodes like `DINNER` or `FEAR`).
- The knowledge seed is verified independently (hand-seeded or offline Qwen-generated + oracle-verified) so that **knowledge is held strictly constant** while **modulation history and coupling** are varied.

---

## 3. Native Computational Mechanism: Prospective Activation Selection & Reciprocal Coupling

Following the **Modulated Activation Selection Principle** and **Reciprocal Activation–Modulation Principle** ([Issue #35 comments 0–1](https://github.com/olostan/SynapticContinuum/issues/35)):
- **Indirect local activation:** Senders emit multidimensional patterns; local receivers determine their own response via context-dependent receptivity, activation thresholds, persistence timescales, and local competition.
- **Prospective activation hazard / ignition law (candidate, vs. continuous attractor alternative):**
  $$\lambda_i(t) = \lambda_{\text{base}, i}(\text{history}_i, \text{incoming}_i) \cdot g_i(m_i(t), \text{local\_context}_i)$$
  where local multidimensional modulation $m_i(t)$ (heterogeneous across regions and timescales) alters **activation onset probability/timing, threshold, persistence, and receptivity** — not merely post-ignition amplitude scaling.
- **Bidirectional / Reciprocal Coupling (Candidate Cross-Level Feedback):**
  1. External sensory cues shift local modulation $m_i(t)$ on fast/medium timescales.
  2. Internally activated associations and anticipated-consequence patterns **are received by the field's own receptors** and alter $m_j(t)$ (`a -> m`).
  3. Shifted modulation $m_j(t)$ alters which candidate pathways ignite next, when they ignite, and how long they persist (`m -> a`), enabling **hysteresis, recovery after circumstance change, and redirection when an alternative is found**.

---

## 4. Experimental Arms & Factorial Ablation Matrix

Hold initial knowledge seed, sensory stream, energy/compute budget, and independent random roots **identical** across all arms:

| Arm | Knowledge Seed | Modulation Source | Coupling | What It Isolates |
|---|---|---|---|---|
| **M0 — Knowledge-Only (Unmodulated)** | Intact | None (clamped constant) | None | Baseline utility of static associative knowledge |
| **M1 — Modulation-Only (No Seed)** | Zero/random | Compiled LMD-01 effects | Intact | Rules out modulation acting as a shortcut without grounded knowledge |
| **M2 — Aligned Combined (Prospective Selection)** | Intact | Compiled LMD-01 effects | Bidirectional (`a <-> m`), hazard/threshold/timing | Primary candidate mechanism |
| **M3 — Shuffled Modulation Control** | Intact | Context-shuffled LMD-01 effects | Bidirectional | Tests alignment specificity vs. generic extra capacity/noise |
| **M4 — Gain-Only Modulation** | Intact | Compiled LMD-01 effects | Post-ignition gain scaling only (fixed onset/threshold) | Tests **prospective activation selection** vs. mere amplitude gain |
| **M5 — Sever `a -> m` (External-Driven Only)** | Intact | External cues only | `m -> a` intact, `a -> m` severed | Tests necessity of internal activity modifying modulation |
| **M6 — Sever `m -> a`** | Intact | Intact | `a -> m` intact, `m -> a` severed | Tests necessity of modulation steering subsequent activation |
| **M7 — Yoked / Matched-Replay Modulation** | Intact | Replayed $m(t)$ trajectory from M2 (same distribution, no live contingency) | Open-loop replay | Rules out distributional/stochastic-resonance artifacts |
| **B1 — Frozen / Static Rule-Scheduler Baseline** | — | — | Explicit priority queue / heuristic | Strong conventional engineering comparator |
| **B2 — Trained GRU / SSM Baseline** | — | — | Equal-parameter recurrent network | Strong conventional neural comparator |

---

## 5. Concrete Externally Grounded Utility Endpoints (Not Entropy/Complexity Alone)

1. **Unprompted Contextual Relevance & Anticipation:** Fraction of latent hazards mitigated or expiring opportunities captured *before* external failure/timeout, without any query prompt.
2. **Unfinished-Intention Resumption Latency & Accuracy:** Time and precision to resume a dormant unfinished activity once its blocking condition clears, under matched distractors.
3. **Recovery & Hysteresis After Circumstance Reversal:** When a constraint or threat clears (or an alternative is found), does the field return to baseline / redirect cleanly rather than saturating, oscillating, or ruminating?
4. **Factual Retention & Non-Interference:** Core world-state tracking accuracy remains preserved across modulation shifts.
5. **Compute / Quiescence Efficiency:** Fraction of ticks spent quiescent during routine intervals (penalizing runaway activity or gratuitous firing).

**Go / No-Go Gate to Enter LMD-02:** LMD-01 must first establish (i) cross-domain predictive validity over nuisance baselines (F1–F2), (ii) causal intervention specificity without breaking factual competence (F3), and (iii) paraphrase robustness (F4).
