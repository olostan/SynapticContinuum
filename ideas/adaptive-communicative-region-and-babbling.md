# Adaptive Communicative Region, Prelinguistic Babbling & Social Contingency (I25)

- **Provenance:** Owner architectural research seed (2026-12-08, EXP-0012 SO-11 session, `16:29 PST`), extending [developmental-communication.md](developmental-communication.md), [communication-as-activation.md](communication-as-activation.md), [I07](latent-expression-and-multimodal-continuum.md), [I18](learner-initiated-latent-dialogue.md), [I19](model-independent-nonlinguistic-relational-interface.md), [I22](endogenous-itinerancy-mood-and-volition.md), [I23](targeted-neurogenesis-and-silent-stc.md), and [I24](endogenous-epistemic-organ-consultation.md).
- **Status:** Proposed architectural seed (**untested**; not yet executed or validated).
- **Epistemic framing:** Developmental/vocal-learning biology serves as **inspiration for functional mechanisms**, not an anatomical model or claim of subjective feelings, social consciousness, or human infant phenomenology.

---

## 1. Scientific Question

Can an experience-grounded continuum acquire **voluntary prelinguistic communication and abstention** through a **native adaptive communicative region** $R_{\text{comm}}$—governed by the same local plasticity and receptive adaptation as any other cortical-like region rather than acting as a whole-mind decoder—such that:
1. external emissions arise from competing internal activities propagating into (or inhibiting) $R_{\text{comm}}$ without a fixed speaking reward;
2. sensory consequences of emissions return through ordinary sensory regions to shape anticipation, exploration, and prelinguistic communicative interest **before language**; and
3. different developmental histories (contingent responsive vs. yoked non-contingent vs. unresponsive/aversive) produce divergent communicative dispositions?

---

## 2. Core Architectural Proposal

### 2.1 Native Adaptive Communicative Region (Not a Whole-Mind Readout)
- Rather than attaching a privileged global decoder over the full continuum state (contrast `I07`'s `EVENT_QWEN_L22` prefix bridge or `I22` E41's frozen linear readout), $R_{\text{comm}}$ is a **localized sub-region** within the shared continuous substrate.
- **Same laws as other regions:** $R_{\text{comm}}$ has learned receptive geometry (`I01`/`I02`/`I09`), local E/I balance and adaptation (`I22`), and two-pool / Synaptic Tagging & Capture plasticity (`I23`). It does **not** have read-all access to distant internal assemblies; distant internal activity influences expression **only** to the extent that synaptic pathways actually propagate into, reinforce, or inhibit $R_{\text{comm}}$.
- **Efference-copy trace (functional parallel):** Emission from $R_{\text{comm}}$ leaves a local motor/corollary-discharge trace (cf. songbird LMAN $\to$ Area X variability/efference copy, Fee & Goldberg 2011; Kao, Doupe & Brainard 2005; Ölveczky, Andalman & Fee 2005) enabling temporal credit assignment to what $R_{\text{comm}}$ emitted, distinct from sensory confirmation of what the environment returned.

### 2.2 Competing Propagation, Voluntary Emission & Legitimate Silence
- Multiple concurrent internal trajectories across the continuum compete to excite, modulate, or inhibit $R_{\text{comm}}$.
- Expression occurs only when $R_{\text{comm}}$ activity (or an attached local Schurger-like leaky stochastic accumulator, `I22`) crosses an endogenous threshold, emitting a compact prelinguistic motor/signal gesture (e.g., continuous/discrete acoustic-like syllable features, attention-directing pulses, or nonlinguistic `I19` relational packets).
- **Silence is always legitimate:** There is **no fixed speaking reward**, no utterance-rate target, and no forced turn-taking clock. When inhibition dominates or accumulation remains subthreshold, the continuum remains silent and continues internal dynamics (`I22`).

### 2.3 Ordinary Sensory Consequence Loop & Prelinguistic Communicative Interest
- External emissions from $R_{\text{comm}}$ alter the external environment (and/or social partner state). Resulting environmental/social responses—together with self-perceived physical feedback—re-enter the continuum **exclusively through ordinary sensory regions**, not via a separate semantic oracle or direct write into $R_{\text{comm}}$ weights.
- Through prediction-error novelty, contingency tracking, and multidimensional neuromodulation (`I22`/`I23`), the continuum learns to anticipate the sensory consequences of its own signals.
- **Prelinguistic interest before language:** Before any lexical vocabulary exists, this closed sensorimotor–social feedback loop can drive:
  - **signal novelty / vocal exploration** (testing how variations in emitted patterns shift sensory returns, cf. LMAN-driven exploration, Ölveczky et al. 2005);
  - **social contingency & confirmation-seeking** (emitting signals to probe uncertain environmental/social responsiveness, cf. Venditti, Murrugarra, McLean & Goldstein 2023);
  - **expectation-violation sensitivity** (transient persistence/extinction burst when expected contingency is abruptly withheld, cf. Goldstein, Schwade & Bornstein 2009); and
  - **multidimensional modulation** (distinct gain, exploration vs. inhibition, and consolidation shifts—never one scalar "emotion" value).

### 2.4 Experiential History $\to$ Divergent Communicative Dispositions
Starting from identical initialized substrates and identical total sensory energy where matched, distinct developmental histories should produce measurably divergent voluntary expression/abstention policies:
1. **Contingent responsive environment:** Temporally contingent, structure-sensitive responses following $R_{\text{comm}}$ emissions $\to$ selective stabilization of effective signal motifs (`I23` STC), increased repertoire maturity/complexity that persists after feedback ends (Goldstein, King & West 2003), and transient extinction burst upon sudden unresponsiveness ("still-face" probe, Goldstein et al. 2009).
2. **Yoked non-contingent environment:** Matched number, timing distribution, and sensory richness of external responses *uncorrelated* with the learner's own $R_{\text{comm}}$ emissions $\to$ fails to produce structured repertoire restructuring or contingency-specific extinction bursts.
3. **Unresponsive or aversive environment:** Persistent absence of contingency or punishing/contradictory sensory consequences following emission $\to$ learned suppression of $R_{\text{comm}}$ drive and elevated voluntary abstention (adaptive quietness rather than vocal spam).

### 2.5 Clean Architectural Boundary for a Future LLM Expression Organ
- If a future phase attaches an LLM (or open-weight) expression organ, it must respect a **strict region-local boundary**:
  - The LLM expression organ observes and translates **only** patterns that have successfully propagated into and been emitted by $R_{\text{comm}}$ (e.g., via `I19` anchor-relative packets or region-local projections).
  - The LLM organ **never** reads out non-$R_{\text{comm}}$ regions, **never** controls internal trajectories, **never** overrides abstention, and **never** writes directly into `W_slow`; any external reaction to the rendered utterance returns solely through ordinary sensory input ports.

---

## 3. Empirical Inspiration (Verified Parallels, Not Identity Claims)

- **Goldstein, M. H., King, A. P., & West, M. J. (2003).** *Social interaction shapes babbling: Testing parallels between birdsong and speech.* **PNAS**, 100(13), 8030–8035. DOI: `10.1073/pnas.1332441100` (PMID `12808137`). Demonstrated in 8-month-old infants that **contingent** (vs. **yoked noncontingent**) caregiver social feedback rapidly restructured babbling toward mature syllabic forms, and these vocal changes persisted after manipulation ended.
- **Goldstein, M. H., Schwade, J. A., & Bornstein, M. H. (2009).** *The value of vocalizing: Five-month-old infants associate their own noncry vocalizations with responses from caregivers.* **Child Development**, 80(3), 636–644. DOI: `10.1111/j.1467-8624.2009.01287.x` (PMID `19489893`). Demonstrated that 5-month-olds learn vocal-response contingencies and exhibit an **extinction burst** during a sudden "still-face" withdrawal only when prior caregiver responses were contingent (not in noncontingent controls); extinction-burst magnitude predicted later 13-month language comprehension.
- **Venditti, J. A., Murrugarra, E., McLean, C. R., & Goldstein, M. H. (2023).** *Curiosity constructs communicative competence through social feedback loops.* In **Advances in Child Development and Behavior**, Vol. 65, pp. 99–134. Elsevier. DOI: `10.1016/bs.acdb.2023.05.007` (PII `S0065240723000186`). Synthesizes prelinguistic vocalization as curiosity-driven information foraging within contingent social feedback loops.
- **Songbird vocal-learning & efference-copy circuit parallels:** **Ölveczky, B. P., Andalman, A. S., & Fee, M. S. (2005)** (*PLoS Biol.*, 3(5), e153; LMAN injects exploratory vocal variability required for juvenile babbling); **Kao, M. H., Doupe, A. J., & Brainard, M. S. (2005)** (*Nature*, 433, 638–643; basal ganglia–forebrain AFP circuit drives context-sensitive real-time vocal modulation); **Fee, M. S., & Goldberg, J. H. (2011)** (*Neuroscience*, 198, 152–170; Area X integrates HVC timing, LMAN efference copy of motor variability, and evaluative reinforcement signals).

---

## 4. Non-Language Prelinguistic Probes, Controls & Falsifiers

### 4.1 Required Controls & Baselines
1. **Yoked-contingency control (`YOKED_NONCONTINGENT`):** Identical stimulus types and aggregate rate/timing statistics replayed independently of the learner's $R_{\text{comm}}$ emissions (exact Goldstein et al. 2003/2009 control).
2. **Environment-disposition arms:** `CONTINGENT_RESPONSIVE` vs. `YOKED_NONCONTINGENT` vs. `UNRESPONSIVE` vs. `AVERSIVE_CONSEQUENCE` from identical initial weights/seeds.
3. **Architecture baselines:**
   - `WHOLE_MIND_LINEAR_READOUT`: direct readout over global state (tests whether $R_{\text{comm}}$ locality/plasticity adds developmental adaptation vs. whole-state readout).
   - `NO_SENSORY_RETURN` (deafened / severed sensory consequence loop) & `NO_EFFERENCE_COPY` (severed local emission trace): isolates sensorimotor loop and corollary-discharge credit assignment.
   - `GRU_RL_MATCHED`: standard recurrent RL policy at matched parameter count and sensory stream, without fixed speaking reward.

### 4.2 Prelinguistic Probes (Zero Lexical Tokens Required)
- **Repertoire restructuring & post-feedback persistence:** Does contingent response shift continuous/syllabic emission complexity or structure, and does that shift persist after contingent feedback stops (Goldstein et al. 2003)?
- **Still-face extinction burst:** When a responsive partner abruptly turns unresponsive, does `CONTINGENT_RESPONSIVE` show a selective transient emission surge compared with `YOKED_NONCONTINGENT` and `UNRESPONSIVE` (Goldstein et al. 2009)?
- **Abstention & confirmation specificity:** Under `AVERSIVE_CONSEQUENCE` or silent non-social states, does $R_{\text{comm}}$ suppress false-alarm chatter while reserving emissions for high-uncertainty/high-contingency situations?
- **Boundary-integrity probe (for Stage-B LLM organ):** Removing access to all non-$R_{\text{comm}}$ units must produce **0% degradation** (by construction); conversely, scrambling or inhibiting $R_{\text{comm}}$ pathways must causally abolish expressive responsiveness without disabling non-communicative internal computation.

### 4.3 Concrete Falsifiers
- **F1 (Contingency-blindness):** `CONTINGENT_RESPONSIVE` fails to exceed `YOKED_NONCONTINGENT` on post-manipulation repertoire restructuring or still-face extinction-burst specificity across $\ge 8$ seeds.
- **F2 (Speaking-spam or permanent silence collapse):** Without a fixed speaking reward, the system either chatters uncontrollably under `YOKED`/`AVERSIVE` regimes or remains permanently silent (`0%` emission) under `CONTINGENT_RESPONSIVE`.
- **F3 (Sensory-return irrelevance):** Severing the ordinary sensory consequence return (`NO_SENSORY_RETURN`) leaves $R_{\text{comm}}$ development indistinguishable from intact loops (indicating learning came from hidden oracle leakage or internal drift rather than sensory consequences).
- **F4 (Baseline/readout parity or boundary violation):** A fixed global readout or matched GRU+RL baseline matches all developmental divergence probes, or a future LLM expression organ requires access outside $R_{\text{comm}}$ to function.


## Owner priority follow-up (2026-12-13)
[Endogenous expressive activation](endogenous-expressive-activation.md) records the desire for spontaneous contextual modulation/thought-sharing through a replaceable linguistic organ. I25 is one candidate mechanism; do not require its specific region or learning law if alternatives prove better. Distinguish genuine native initiative from fixed notification and whole-state observer. Silence and faithful attribution remain essential.


## Self-supervised organ-use extension (2026-12-13)
[Developmental organ use and expressive self-supervision](developmental-organ-use-and-expressive-self-supervision.md) extends babbling into predictive learning of expressive consequences through a frozen linguistic organ and ordinary sensory return. Separate native initiation/content learning from adapter training; preserve no-return/yoked controls and independent grounding. No required architecture.
