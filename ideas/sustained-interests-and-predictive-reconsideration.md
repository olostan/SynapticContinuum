# I56 — Sustained Dormant Interests & Endogenous Predictive Reconsideration (The Reflective Continuum)

**Status:** Proposed & under active experimental evaluation in V4 Campaign 07 (*The Reflective Continuum*, [#117](https://github.com/olostan/SynapticContinuum/issues/117), `2026-12-26`, branch `feat/v4-dev-campaign-07`). Builds on [I55](reciprocal-disposition-and-assembly-field.md), [I54](epistemic-tension-and-nonlinguistic-inquiry.md), [I53](acquired-law-selection-and-metaplasticity.md), [I51](contextual-applicability-and-retrospective-reinterpretation.md), and [I50](experience-first-predictive-validation.md). No claim of subjective experience, consciousness, or human emotion.

## Scientific Question

Campaign 06 (`V4SF v6`) demonstrated content-selective dispositions and coupling-dependent $T=5$ diffusive relaxation during silence. Yet two core gaps remained:
1. **Diffusion is not reconsideration:** Pulling overlapping assemblies toward a weighted average (`h_eq = tanh(...)`, `z_endo_synth = Σ w_j z_j`) cannot hold distinct competing hypotheses, score which hypothesis better explains multiple remembered clues, or selectively flip an interpretation without blurring both alternatives.
2. **Transient concerns are not sustained interests:** Finite recycled `ConcernSlot`s react to single-step surprise and fade. They do not go dormant across unrelated mundane chapters, preserve competing candidate stances with explicit provenance, selectively re-awaken on later resonant cues, and cleanly close when evidence resolves the discrepancy (or disengage when unresolvable).

Can a **nonlinguistic, domain-general, zero-LLM mathematical law** enable an individual to:
- Acquire an open **interest** solely from unresolved predictive conflict or competing-continuation entropy (no keywords, task queues, or author-assigned mysteries);
- Let that interest go **dormant** (zero active polling) across unrelated experiences and real silence;
- **Re-awaken** it selectively when a later innocuous cue resonates with either the unresolved anchor *or* one of its competing hypotheses;
- Run **non-circular endogenous predictive reconsideration** during quiet/silence against already-acquired transitions and remembered clues;
- **Change its stance** (and downstream retrieval/inquiry/expression priority) *without* erasing the original observation or converting internal speculation into observed fact; and
- **Close** on decisive resolving evidence or **disengage** cleanly on no-answer/mundane stall?

## Mathematical Law (`InterestTrace` & `ReconsiderationLaw`)

Inside each scope- and time-domain-isolated `ContextBank` (preserving strict zero-leak partitioning between `DIRECT_OBSERVED`, `REPORTED_CLAIM`, and `FICTIONAL_WORLD`):

1. **Interest Genesis (Unlabeled Native Discrepancy):**
   When an observation produces high conflict $c = \text{fam} \cdot \text{pred\_err}$ (or high entropy $H(p)$ among accessible candidate anchors) above threshold $\theta_{\text{born}}$, allocate or merge into a bounded `InterestTrace`:
   - `origin_key[64]`, `origin_z[256]`, `origin_release_seq`, `birth_ms`, `scope_bucket`, `time_domain_id`.
   - Up to $M \le 4$ **distinct** anchored candidate hypotheses $h_m = (\text{key}_m[64], z_m[256], \text{anchor\_seq}_m, p_m, \text{source\_kind}_m)$. Candidate hypotheses are **never** vector-averaged; new candidates are admitted only if distinct ($\max_k \langle \text{key}, \text{key}_k \rangle < 0.85$).
   - `evidence_seqs[]`: bounded ring of acquired clue `(key[64], release_seq, weight, scope_bucket)` linked via native resonance to the origin or a hypothesis.

2. **Dormancy & Selective Re-Entry:**
   An interest carries `priority = interest_strength * H(p) * (1 - sat_hab)`. When no resonant cue arrives, it emits **zero** polling work. A later cue $x_q$ wakes interest $I$ only if $\max(\langle x_q, \text{origin\_key}_I \rangle, \max_m \langle x_q, \text{key}_{I,m} \rangle) > \theta_{\text{wake}}$.

3. **Competing Reconsideration Laws (Head-to-Head Ablations):**
   - `RECON_OFF`: C06 baseline (no sustained interest field).
   - `RECON_DIFFUSIVE`: Sustained interest storage, but hypothesis beliefs settle via diffusive neighbor averaging.
   - `RECON_SURPRISE_ONLY`: Priority driven solely by raw prediction error (no multi-clue explanatory scoring or entropy closure).
   - `RECON_VECTOR_AVG`: Merges matching clues into a single centroid vector (no discrete hypothesis competition).
   - `RECON_EXPLANATORY` (**candidate**): During bounded silence sweeps on an awake/pending interest, score each discrete hypothesis $m \in \{1..M\}$ against the bank's acquired predictive memory (`W_fwd`, `W_rev`) and linked acquired clues $E_I$:
     $$S_m = \frac{1}{|E_I|} \sum_{e \in E_I} \Big[ \lambda_{\text{fwd}} \langle \widehat{W}_{\text{fwd}} h_m, e \rangle + \lambda_{\text{rev}} \langle \widehat{W}_{\text{rev}} e, h_m \rangle + \lambda_{\text{sim}} \langle h_m, e \rangle \Big] - \lambda_{\text{contra}} \cdot \text{Contra}(h_m, E_I)$$
     Update posterior over hypotheses via temperature-scaled softmax with inertia (preventing oscillation and single-noise flips):
     $$p'(m) \propto p(m)^\gamma \exp(\beta S_m)$$
     **Strict non-circularity guard:** Internal scoring updates $p(m)$, `winning_hyp`, `hist_divergence`, and downstream retrieval/priority/inquiry bias — it **NEVER** appends imagined continuations into `W_fwd`, `W_rev`, or `DIRECT_OBSERVED` cue evidence, and **NEVER** overwrites `origin_z` or `m_hist`.
   - `RECON_EXPLANATORY_SHAM`: Identical compute and sweep count, with permuted/shuffled transition keys.
   - `RECON_EXPLANATORY_NO_SILENCE`: Identical genesis, dormancy, and re-entry, with zero-input silence reconsideration disabled.

4. **Closure vs. Clean Disengagement:**
   - **Closure:** When max hypothesis posterior $p(m^*) > \theta_{\text{close}}$ and entropy reduction $\Delta H > \theta_{\Delta H}$ supported by corroborating *observed* clues, mark interest `SETTLED` (retaining stance-change ancestry without consuming active compute).
   - **Disengagement:** When `reconsideration_count` grows with $|\Delta H| < \epsilon_{\text{lp}}$ (zero epistemic learning progress), increase `sat_hab` exponentially so unresolvable/no-answer threads go quietly dormant instead of ruminating indefinitely.

5. **Full Causal Ancestry (`Microscope v4`):**
   Every stance change and expressive event records: `interest_id`, `origin_release_seq`, `birth_ms`, `reconsider_ms`, `emission_ms`, `stance_before_seq`, `stance_after_seq`, `p_before[M]`, `p_after[M]`, `entropy_before`, `entropy_after`, `supporting_cue_seqs[K]`, `law_id`, `scope_bucket`, `time_domain_id`, `max_public_release_seq`.

## Nearest Published Antecedents & Falsifiers

- **Antecedents:** Gershman et al. (2017, *eLife*, latent-cause inference & renewal); Nader/Hardt/Lewis (memory reconsolidation & selective updating); Oudeyer & Kaplan (2007, *Front. Neurorobot.*, learning progress vs. raw surprise); Rao & Ballard / Friston (predictive coding & explanatory fit); Hofstadter & Mitchell (Copycat/Metacat fluid concept/slipnet competition); modern Hopfield associative retrieval (Ramsauer et al. 2020).
- **Falsifiers:**
  1. `RECON_EXPLANATORY` failing to beat `RECON_DIFFUSIVE`, `RECON_VECTOR_AVG`, and `RECON_SURPRISE_ONLY` on stance-accuracy, delayed clue integration, and no-answer restraint on unseen chronological scenarios.
  2. `RECON_EXPLANATORY_SHAM` or `RECON_EXPLANATORY_NO_SILENCE` matching `RECON_EXPLANATORY` (would refute causal role of acquired structure or silent reconsideration).
  3. **False reconsideration / fantasy confirmation:** flipping a *correct* original interpretation on uncorroborated noise or leaking `FICTIONAL_WORLD` into `DIRECT_OBSERVED`.
  4. **Runaway rumination:** failing to remain quiet on mundane or unresolvable threads.

## Wave 5–6 Theoretical & Empirical Extension — Exact Sphere-Tangent Contrastive Decomposition (`I57` seed)

Our initial real-story vignette (`INTEREST 10`, *footbridge intact* vs *Fred's collapse rumor*) exposed why unsigned Hebbian scoring confuses *topical relevance* with *disconfirmation*: shared topic vectors dominate raw cosine similarity.

1. **Origin-Removed Residual + Contrastive Fast-Weight (`DUAL_W_SIGNED`, `wave5_signed_polarity_lab.json`, `n=32`):**
   - Decompose $\delta h_m = \text{unit}(h_m - \langle h_m, x_0\rangle x_0)$, $\delta e = \text{unit}(e - \langle e, x_0\rangle x_0)$, plus learned prediction-error matrix $W_{\text{contra}}$.
   - `P1_DisC = 1.000`, `P2_Conf = 1.000`, `P3_Neut |Δp| = 0.015` (woke `1.00`, **`9.3×`** calmer than `SHAM 0.140`), `P4_Indir = 1.00`, **`P5_Mix = 0.997`** (vs `0.758` unsigned, `0.502` sham).
   - *Limitation revealed by real stories:* subtracting an unrelated origin $x_0$ (e.g., *rain*) failed to protect similar-entity distinction (*Mittens* vs *Pip* in `ab_ch06`).
2. **Exact Sphere-Tangent Contrastive Decomposition (`SPHERE_TANGENT`, `wave6_sphere_tangent_contrast.json`, `n=32` + real `StoryWorld C06`):**
   - For any pair of unit-norm competing hypotheses $\{h_1, h_2\}$:
     $$\mathbf{u}_{\text{shared}} = \text{unit}(h_1 + h_2) \;\perp\; \mathbf{u}_\Delta = \text{unit}(h_1 - h_2)$$
   - By exact orthogonality on the unit sphere, **shared topic/setting components cancel to zero on $\mathbf{u}_\Delta$** without needing an unrelated origin $x_0$.
   - Results: **`SimCat = 0.999`**, **`DisC = 1.000`**, **`Neut |Δp| = 0.037`**, **`Indir = 1.00`**, **`Mix = 0.974`**, and on **REAL `StoryWorld C06` *Mittens vs Pip* in the rain**: **`0.962`** (vs `0.571` unsigned, `0.649` origin residual)!
   - **Precision-weighting principle discovered:** `u_delta` dominates **direct high-overlap disambiguation** (`REAL_Mittens = 0.962`), whereas acquired `W_fwd`/`W_rev` dominates **indirect multi-hop clues** (`REAL_Compass` needed `W_fwd`/`W_rev` over uncentered `u_delta`: `0.023` when static `u_delta` dominated uncentered clue 1). Therefore, future `ReflectiveInterestField` revisions should **precision-weight** direct contrastive `u_delta` (by `||proj_{span(h_1,h_2)} e||`) against indirect associative `W_fwd`/`W_rev` (by `rconf`/`pred_conf`).
   - *Negative control finding:* Unconditional Landau double-well bistability (`TANGENT_BISTABLE`) broke symmetry on neutral mentions (`Neut |Δp| = 0.286`), confirming that evidence-gated updates beat unconditional bifurcation drift.
