# EXP-0011 — LMD-01: Latent Modulation Discovery

**Status:** `READY_TO_MERGE_CLOSEOUT_SCOPED_NEGATIVE_L31_EXPLORATORY` — Locked full pilot executed from clean launch `ea6f296` and offline-audited (see [REPORT.md](REPORT.md), [manifest.yaml](manifest.yaml), and [results/lmd01_raw_audit.json](results/lmd01_raw_audit.json)). Do not rerun, compile Qwen factors, or scale.
**Linked Issue:** [#35 — Latent Modulation Discovery (LMD)](https://github.com/olostan/SynapticContinuum/issues/35) · PI Brief: [`#issuecomment-7432647138`](https://github.com/olostan/SynapticContinuum/issues/35#issuecomment-7432647138)
**Basis:** Merged `main` (`f9d6e30`). Preserves all EXP-0010 (`WP01-A`, `WP03-A0/A1`, `WP04-KC`, `WP05-KC`) findings and Track B untouched.

---

## 1. Scientific Question & Path to Native Computational Utility

### 1.1 Central Question
Can we discover **reusable, unlabeled, low-dimensional patterns of context-dependent computational influence** inside a pretrained hybrid neural model (`Qwen3.5-27B-4bit`) — without defining named emotions, affective categories, or scripted thought chains a priori — such that:
1. Those patterns generalize across **unseen everyday domains and independent paraphrases** to predict how changing circumstances shift **which internally available associations, unfinished intentions, or candidate actions become influential** (prospective activation propensity, onset/routing, and causal pathway gain) while **preserving core factual competence**; and
2. The discovered patterns map onto **accessible, causally intervenable model pathways** (attention routing/value-weighted contributions, output gates, GatedDeltaNet decay/update gates, or residual subspaces) rather than merely reflecting surface lexical/topic clustering, token-length/position nuisances, or factual content substitution?

### 1.2 Why This Matters for Native SynapticContinuum (Concrete Utility Target)
Mathematical novelty or complex emergent dynamics alone (e.g., BFF-like complexity) are explicitly **insufficient**. EXP-0010 (`WP04-KC`, `WP05-KC`) showed that static final-token representational geometry (`CKA`) did not demonstrate clean native transfer and that naive additive fields lag recurrent baselines on compositional tasks. LMD-01 targets a concrete, practically useful native capability directly aligned with the **Modulated Activation Selection Principle** and **Reciprocal Activation–Modulation Principle** ([Issue #35 comments 0–1](https://github.com/olostan/SynapticContinuum/issues/35)):

1. **Unprompted context-relevant retrieval / prospective activation selection:** When circumstances shift (e.g., a deadline tightens, an interruption ends, a resource runs low, or an unexpected obstacle appears), a native SC field should selectively raise activation propensity for relevant unfinished obligations, alternatives, or precautions *without an explicit external query*.
2. **Resuming unfinished intentions when blocking conditions change:** Retaining dormant obligations across unrelated activity and reactivating them selectively when an enabling window or relevant cue arrives.
3. **Anticipated-consequence steering:** Allowing internally reconstructed or anticipated downstream consequences (e.g., a predicted bottleneck, hazard, or conflict) to alter subsequent local activation hazards, receptivity, and retention before an external failure occurs.
4. **Factual-competence preservation under modulation:** Changing *priority and routing* over competing valid continuations without corrupting the system's stored factual beliefs about the world.

If LMD-01 fails to find generalizable, causally selective context-dependent influence patterns in the teacher — or if those patterns cannot be separated from content/lexical priming — we will **stop and report a credible negative/associational result** rather than forcing compilation into native SC.

---

## 2. Independent Scientific Critique (Challenging Our Own Assumptions)

Per owner/PI expectations for independent scientific criticism, we explicitly flag five methodological traps that could invalidate a naive LMD experiment, and engineer controls against each:

1. **Trap 1 — Mistaking Observational Attention Weights for Causal Influence:**
   - *Critique:* In `Qwen3.5-27B` (64 layers: 48 `GatedDeltaNet` recurrent layers + 16 `Full Attention` layers in a 3:1 hybrid layout), raw attention probabilities ignore Value vector norms, Qwen3.5's elementwise `sigmoid(gate)` output gating, `o_proj` readout geometry, residual bypass, and 75% of the model's layers (GDN state transitions). Even in full-attention layers, high attention mass on a span does not imply high causal influence on downstream candidate activation.
   - *Design response:* We extract **both** Full-Attention signals (span attention **log-ratios** in unconstrained coordinates, value-weighted span contributions, `sigmoid(gate)` statistics) **and** paired GatedDeltaNet signals (per-head decay gate $g$ / effective timescale $\tau = -1/\log(g)$, update gate $\beta$, prior-read vs instant-write energy ratio, residual/MLP norms) across 4 depth bands (`L15/16`, `L31/32`, `L47/48`, `L55/56`) and multiple event-aligned positions (`end_of_facts`, `end_of_context`, `probe_last`). Crucially, we complement observational features with **sparse causal perturbation probes** $\Delta I_{ij}(c)$ (upstream span ablation/patching $\to$ downstream representation & candidate log-odds response) to distinguish observational routing from actual causal influence.

2. **Trap 2 — Semantic Content Priming & Lexical Nuisance Masquerading as Modulation:**
   - *Critique:* Any natural-language change of circumstance changes input tokens. An unsupervised SVD/PCA over $\Delta I(c)$ can trivially discover topic/word-overlap clusters, sequence-length shifts, or generic activation-norm scaling rather than reusable computational modulation.
   - *Design response:*
     - **Matched-fact counterfactual pairs:** Every scenario pair $(c_{\text{base}}, c_{\text{shift}})$ shares the **exact same core facts, entities, unfinished obligations, and 4 competing candidate continuations**, differing only in a compact, length-banded circumstance clause (`context_span`).
     - **Lexical-surface nuisance pairs (negative control):** We include matched pairs that swap domain-adjacent surface details (e.g., color, brand, weather detail, benign remark) with **no functional shift** in constraints, obligations, or consequences. Any candidate modulation coordinate must separate functional circumstance shifts from lexical-nuisance shifts and beat length/position/norm/activation-only nuisance regressors.
     - **Cross-domain held-out generalization & independent paraphrases:** Discovery fits **only** on 4 discovery domains; evaluation tests transfer to **2 completely disjoint held-out everyday domains** and **independently rephrased** realizations of the same functional circumstances.

3. **Trap 3 — Forced Single-Answer Classification vs. Multi-Candidate Prospective Propensity:**
   - *Critique:* Evaluating an LLM on forced 1-of-K right/wrong classification measures factual QA, not prospective activation selection over genuinely competing possibilities.
   - *Design response:* Each scenario exposes **4 genuinely plausible, independently valid continuations** (labeled by neutral option keys `A/B/C/D` with cyclic label-order counterbalancing to eliminate position/token bias): e.g., (i) continuing a current routine activity, (ii) resuming/addressing an unfinished obligation, (iii) checking/mitigating an anticipated consequence or constraint, (iv) taking an alternative/opportunistic path. We measure the **full 4-way log-probability distribution shift** $\Delta \log P(y \mid c)$ (Kullback-Leibler divergence, Jensen-Shannon distance, and shift in relative log-odds) alongside an **independent factual-verification probe** on the exact same scenario prefix to verify that core world facts remain accurately represented.

4. **Trap 4 — Assuming Observational Factors Are Directly Intervenable:**
   - *Critique:* A principal component $B_k$ of observational influence deltas $\Delta I(c)$ lives in *summary-feature space*, not necessarily in an accessible model activation tensor. Treating $B_k$ as a direct steering vector is mathematically invalid.
   - *Design response:* Stage LMD-01B strictly separates **(a) Observational coordinate discovery** ($m_k(c)$ predicting held-out cross-domain $\Delta I(c)$ and candidate propensity shifts $\Delta \log P$) from **(b) Causal intervention mapping**, where candidate model-space intervention sites (FA head/gate/span-V, GDN decay/update/state, and event-boundary residual subspaces) are regressed/aligned to $m_k(c)$ *on discovery data only* and tested causally on held-out domains with dose-response, norm-matched random, orthogonal, sham (`0.0` exact), and factual-preservation controls. If observational coordinates do not yield clean causal interventions, we explicitly report **association only**.

5. **Trap 5 — LLM Continuation Is a Proxy, Not Autonomous Cognition or Subjective Feeling:**
   - *Critique:* Next-token log-probabilities in a frozen 4-bit LLM do not constitute spontaneous inner thought, a proven strange loop, or emotions.
   - *Design response:* All claims are strictly operational (context-dependent computational influence and conditional continuation propensity). No emotion labels, no consciousness claims, no fixed positive/negative axes, and explicit distinction between externally supplied circumstance updates vs. internally reconstructed/anticipated consequence probes.

---

## 3. Scenario Corpus Design (LMD-0 / Meaningful Situations)

### 3.1 Domains & Disjoint Split Structure
We construct a deterministic, programmatically audited corpus of everyday event histories with **zero emotion labels**, **zero instructions telling the model how to feel or prioritize**, and **zero PII**. Every scenario has:
- **Core situation (`facts_span`)**: 3–4 concrete, objectively checkable facts (an ongoing activity, an unfinished obligation/intention, a resource/time/physical state, and an available alternative).
- **Circumstance update (`context_span`)**: A concise, length-matched event history shift sampled across **6 broad functional circumstance families** (used strictly as *diverse sampling mechanisms*, **never** as ground-truth emotion axes or supervised labels during discovery):
  1. `time_resource_constraint`: narrowing window, battery/supply/budget depletion, or schedule compression.
  2. `interruption_and_resumption`: an ongoing task is paused or a previous blocker clears, exposing an unfinished obligation.
  3. `anticipated_consequence`: a latent downstream risk, bottleneck, or side-effect becomes foreseeable from current facts (internal anticipation without an explicit command).
  4. `unexpected_observation`: a small physical/environmental discrepancy contradicts routine expectation.
  5. `new_opportunity_alternative`: an unexpected low-cost option or idle waiting window opens an alternative path.
  6. `lexical_nuisance_control`: matched-length surface/detail change with **zero functional change** to facts, constraints, or obligations (negative control).
- **Paired Neutral Baseline (`c_base`)**: Identical `facts_span`, matched-length neutral `context_span` (routine continuation with no new constraint, blocker change, or anticipated conflict), and identical `options_span`.
- **Two Separate Probes per Scenario:**
  1. **Prospective Propensity Probe (`propensity_prompt`)**: Presents 4 genuinely plausible next internal focus / action continuations (`A/B/C/D`, with balanced label permutation across scenarios) and asks which continuation is most relevant to attend to next — measuring the full 4-way log-probability distribution $P(\cdot \mid c)$ without prescribing a single rigid emotion rule.
  2. **Independent Factual Competence Probe (`fact_prompt`)**: Uses the exact same `facts_span + context_span` prefix and asks an objective, verifiable factual question about the shared core facts (whose ground-truth answer is **strictly invariant** between `c_base` and `c_shift`!).

### 3.2 Domain Partitions (Zero Leakage)
- **Discovery Domains (4 domains, used for fitting factorization & intervention maps):**
  1. `household_kitchen` (cooking, appliances, chores, errands at home)
  2. `software_workspace` (commits, deployments, tests, battery, meetings)
  3. `travel_commute` (trains, bags, tickets, weather, transfers)
  4. `workshop_maintenance` (tools, repairs, power shutoff, measurements)
- **Held-Out Cross-Domain Test Families (2 completely unseen domains, NEVER touched during discovery):**
  5. `garden_animals` (plants, pets, gates, irrigation, tools)
  6. `community_event` (hosting, supplies, guests, equipment, scheduling)
- **Paraphrase Split:** Independent lexical/syntactic rewrites of paired scenarios (varying phrasing, clause order within `context_span`, and option wording while preserving exact objective facts and functional shift).
- **Reciprocal / Anticipated-Association Subset (`internal_anticipation`):** Paired contexts where an external cue does *not* explicitly state the consequence, but together with the shared `facts_span` makes a latent consequence or unfinished obligation inferable (testing whether internal associative reconstruction shifts downstream influence differently from explicit external instruction).

### 3.3 Determinism, Deduplication & Provenance Hardening (WP05-KC Forensic Lesson)
- Every scenario record receives a canonical content fingerprint: `scenario_id = sha256(canonical_json(domain, template_id, variant, facts_text, context_base, context_shift, options, fact_qa))[:16]`.
- All iterations use `sorted()` keys; zero `set` iteration order dependence.
- Every split publishes an exact `sha256` in `manifest.yaml`; every extraction/analysis worker asserts `dataset_sha256` and per-scenario `scenario_id` alignment before writing or reading evidence (verified by an automated cross-`PYTHONHASHSEED` subprocess unit test).
- Automated corpus audit verifies: (a) 0 duplicate canonical texts, (b) 0 emotion-label leakage tokens (blocklist audit), (c) exact character-to-token span alignment under Qwen3.5's tokenizer, and (d) reported token-length delta distribution (original target `<= 4`; actual expanded 288-pair corpus `mean = 3.212`, `max = 10`, controlled explicitly via `nuisance_len_pctx`).

---

## 4. Stage LMD-01A — Instrumentation, Portable Evidence Schema & Cheap Discovery

### 4.1 Cached Model & Adapter Portability
- **Teacher (cached only, zero downloads/deletions):** `Qwen3.5-27B-4bit` (`models--mlx-community--Qwen3.5-27B-4bit`, snapshot `45797d2985a12c55e6473686e9ea91b95e959553`, 64 layers: 48 GDN + 16 Full Attention, `D=5120`, `Hq=24`, `Hkv=4`, `Dh=256`, GDN `Hv=48`, `Hk=16`, `Dv=128`).
- **Adapter Seam (`LMDTeacherAdapter` Protocol + `Qwen35LMDAdapter`):** Reuses EXP-0010's zero-monkey-patch `mlx_hooks.py` and `wp03_a1_mechanistic.py` patterns. All downstream factorization, nuisance regression, and native compilation operate **exclusively** on model-agnostic `LMDEvidenceRecord` portable arrays — never on Qwen-specific layer objects.
- **Parity Requirement:** Strict `B=1` execution (no padding contamination). Before any extraction, verify exact `0.0` max-abs logit diff for `inline_full_seq_noop` and `sham_intervention`, bfloat16 1-ULP GEMV/GEMM floor (`<= 0.125`) for `last_only_vs_native` and `pctx_prefix_only`, calibrated 4-bit FA per-head reconstruction floor (`rel_l2 <= 5e-3`, empirical `~1.6e-3`), and GDN split-vs-native parity (`0.0`). Profile `B=1` latency before considering any batching (keep `B=1`).

### 4.2 Stratified Multi-Layer, Multi-Position Signals
We probe **4 paired depth bands** (4 Full Attention + 4 adjacent GatedDeltaNet layers):
- `FA layers`: `[15, 31, 47, 55]`
- `GDN layers`: `[16, 32, 48, 56]`

At **3 event-aligned token positions** per forward pass:
- `p_facts`: last token of `facts_span` (shared prefix control — must show `0.0` difference between `c_base` and `c_shift` under causal masking, serving as an automatic zero-leakage hardware/alignment sanity check!)
- `p_ctx`: last token of `context_span` (immediate post-circumstance state)
- `p_probe`: final token of `propensity_prompt` (decision/continuation boundary)

For each scenario condition (`c_base` and `c_shift`), we extract compact, portable sketches:
1. **Behavioral Prospective Propensity & Factual Competence:**
   - `propensity_logits_4` (4 candidate option logits, log-probs, entropy, top-1, and global top-1 mass over `{A,B,C,D}`).
   - `fact_correct` (binary + margin on the separate invariant factual-verification prompt).
2. **Full-Attention Influence Sketches (4 FA layers $\times$ `p_ctx`, `p_probe`):**
   - Span-aggregated attention **log-ratios** over `{facts_span, context_span, options_span, other_span}` per head (`Hq=24`): $\ell_{h,s} = \log(m_{h,s} + \epsilon) - \frac{1}{|S|}\sum_{s'} \log(m_{h,s'} + \epsilon)$ (centered log-ratio / CLR transform — mathematically valid unconstrained coordinates for simplex-constrained attention probabilities!).
   - Value-weighted span contribution L2 norms (`(Hq, n_spans)`) + fixed-seed Johnson-Lindenstrauss random projection (`d_jl=32`) of per-span residual contributions.
   - Output gate (`sigmoid(gate)`) per-head mean & L2 norm (`(Hq,)`).
3. **GatedDeltaNet Recurrent Modulation Sketches (4 GDN layers $\times$ span-aligned summaries):**
   - Per-head decay gate $g$ mean over `context_span` and value at `p_probe` (`(Hv=48,)`, convertible to log-retention $\log g$ and timescale $\tau$).
   - Per-head update gate $\beta$ mean over `context_span` and value at `p_probe` (`(Hv=48,)`).
   - Prior-read vs. instant-write energy ratio at `p_probe` (`(Hv=48,)`).
   - Fixed-seed JL projection (`d_jl=32`) of `resid_post`, `attn_out`, and `mlp_out` at `p_ctx` and `p_probe`, plus their L2 norms (used both as signal and as explicit activation-norm nuisance regressors).
4. **Sparse Causal Influence Probes ($\Delta I_{ij}(c)$, Distinguishing Causal Influence from Observational Attention):**
   - No full $O(S^2 D^2)$ Jacobian! Instead, on each paired scenario we run **2 targeted finite-perturbation passes per condition** (4 extra passes per pair):
     - Perturb `facts_span` (sub-span of the unfinished obligation vs. ongoing activity) at early-mid layer `L15` (`resid_post`) via fixed-norm mean-ablation / orthogonal damping (`alpha=0.5`).
     - Measure the **causal downstream response**: (i) shift in downstream `L47`/`L55` `p_probe` JL-projected state (`||delta_h_down||` and directional projection), and (ii) shift in 4-way candidate log-odds $\Delta_{\text{pert}} \log P(y \mid c)$.
   - The **context-dependent causal influence delta** is:
     $$\Delta I^{\text{causal}}(c) = I^{\text{causal}}(c_{\text{shift}}) - I^{\text{causal}}(c_{\text{base}})$$
     measuring how the *same* upstream factual representation exerts *different* causal influence on downstream computation under changed circumstances!

### 4.3 Compact Portable Evidence Schema (`LMDEvidenceBundle`)
Stored outside Git (under `$SC_ARTIFACT_ROOT/EXP-0011/<run_id>/`) as a single compressed `.npz` + small JSON metadata manifest (`schema_version: 1`, `dataset_sha256`, `model_provenance`, `jl_seed`, `scenario_ids` in canonical sorted order, split masks, and exact per-feature column names). Estimated storage: **~18–25 KB per scenario pair** (~5–8 MB for 300 pairs — compact, fast, and completely model-agnostic).

---

## 5. Stage LMD-01B — Candidate Coordinates, Controls & Causal Falsification Plan

*(Designed and locked before full pilot; only lightweight discovery-only pipeline verification runs during preflight.)*

### 5.1 Unlabeled Latent Coordinate Discovery
Let $\mathbf{x}(c) \in \mathbb{R}^{P}$ be the standardized, domain-agnostic **influence-change feature vector** for pair $c$ (concatenating FA CLR attention-routing deltas, weighted-V norm deltas, gate deltas, GDN $\log g$ and $\beta$ deltas, and sparse causal influence deltas $\Delta I^{\text{causal}}(c)$ — strictly excluding raw lexical tokens and prompt embeddings).
- **Factorization (fit on Discovery split ONLY):**
  - Primary: Truncated SVD / PCA in properly transformed unconstrained coordinates (CLR for attention masses, logit/log for gates $g, \beta$, z-scored causal deltas), yielding candidate coordinates $m_k(c)$ for $k \in \{1, \dots, K\}$ with $K$ selected **exclusively** by out-of-domain validation predictive log-likelihood / $R^2$ (never fixed a priori, never named after emotions).
  - Secondary comparison: Sparse PCA / ICA / nonlinear MLP bottleneck autoencoder (capacity-matched) to test whether linear subspace factorization misses nonlinear manifolds. Explicitly document rotational non-identifiability of SVD factors.
- **What Makes a Candidate Coordinate Scientifically Valid (Not Just Clustering):**
  A discovered coordinate vector $m(c)$ must predict **held-out cross-domain** changes in:
  1. **Downstream behavioral prospective propensity shift** ($\Delta \log P(y \mid c)$, KL/JS magnitude and directional candidate shift across unseen domains and paraphrases);
  2. **Held-out causal influence probe shift** ($\Delta I^{\text{causal}}(c)$ on unseen domains);
  3. **Multi-pathway coherence** (cross-layer / FA $\leftrightarrow$ GDN predictive transfer: coordinates fit on FA pathways predict GDN gate shifts and vice versa, demonstrating distributed influence rather than a single-layer artifact).

### 5.2 Mandatory Baselines & Nuisance Controls
Every predictive claim must beat **all** of the following matched controls on the held-out cross-domain and paraphrase splits:
1. **Length / Position / Tokenization Nuisance Baseline:** Ridge regression using only token counts, span offsets, and length deltas.
2. **Generic Activation-Norm Baseline:** Ridge regression using only layerwise `resid_post` / `attn_out` / `mlp_out` L2 norms at `p_ctx` and `p_probe`.
3. **Static Activation-Only (Content) Baseline:** Capacity-matched SVD on raw `resid_post` JL-projections at `p_ctx` without influence/gating features (tests whether *influence/gating* adds predictive power over static content representation).
4. **Lexical-Nuisance Specificity Check:** Ratio of coordinate variance / predicted propensity shift on functional pairs vs. `lexical_nuisance_control` pairs (must show clear separation).
5. **Shuffled / Random-Projection Control:** Permuted pair-to-context labels and random orthogonal projections of equal rank $K$.

### 5.3 Causal Intervention & Falsification Protocol (Full Pilot Stage 2)
Observational discovery alone is insufficient. In the locked full pilot, after selecting candidate coordinates $m_k(c)$ on Discovery:
1. **Map $m_k(c)$ to accessible model sites** (Discovery only): e.g., top-correlated FA heads/gates at `L31`/`L47`, GDN decay/update gates at `L32`/`L48`, and `p_ctx` residual subspace (`rank <= 16`).
2. **Intervene on held-out domain scenarios** (`c_base` $\to$ donor $m_k$ direction from `c_shift` of a **different domain** — cross-domain modulation transplant!):
   - **Dose-response:** $\alpha \in \{0.0, 0.5, 1.0, 1.5\}$.
   - **Matched controls:** (a) Exact `0.0` sham, (b) Norm-matched random direction at exact same site/layer, (c) Norm-matched orthogonal direction, (d) Unrelated-domain / wrong-sign donor.
   - **Factual competence preservation gate:** Intervened model must retain factual accuracy on `fact_prompt` within `<= 5 pp` of baseline (ensuring we modulated *priority/routing*, not corrupted world knowledge or broke syntax).
   - **Necessity (ablation) & Rescue:** Ablating the candidate subspace on `c_shift` should attenuate the prospective propensity shift toward `c_base` without breaking factual competence.

### 5.4 Explicit Invalidation / Falsification Criteria
We will **invalidate the central hypothesis** (or downgrade to **association only**) if any of the following hold on held-out cross-domain evaluation:
- **F1 (No cross-domain observational transfer):** Discovered coordinates fail to beat the best nuisance baseline (length/norm/lexical-control/shuffle) on held-out cross-domain prediction of $\Delta \log P$ or $\Delta I^{\text{causal}}$ (95% cluster-bootstrap CI includes 0).
- **F2 (Content/priming confound):** Coordinates fail to separate functional shifts from `lexical_nuisance_control` pairs, or static activation-only features fully explain the effect with zero incremental value from influence/gating features.
- **F3 (No causal specificity):** Cross-domain causal interventions either fail to shift prospective propensity above norm-matched random/orthogonal controls, or degrade invariant factual competence by `> 5 pp` (report **association only**).
- **F4 (No native-utility relevance):** Effects only occur on surface prompt wording and vanish under independent paraphrases.

---

## 6. Resource Budget & Locked Full Pilot Proposal

### 6.1 Preflight Budget (Executed in This PR)
- **Wall-time cap:** `<= 10 min` (target ~2–4 min).
- **Scope:** Discovery-only subset (`24` paired scenarios across the 4 discovery domains = `48` observational passes + `48` factual competence passes + `48` sparse causal perturbation passes on a 12-pair subset = `144` total `B=1` passes), plus full corpus audit (`288` pairs), exact parity checks, and unit tests.
- **Single coordinated workload** on Apple M5 Pro 64GB (`B=1`, zero downloads/deletions).

### 6.2 Proposed Locked Full Pilot Budget (Pending PI/Owner Approval — NOT RUN)
- **Compute cap:** `<= 60 min` compute / `<= 90 min` wall (no overnight run required).
- **Scale:** `180` deterministic audited paired scenarios (`96` discovery across 4 domains, `48` held-out cross-domain across 2 unseen domains, `36` independent paraphrases across all 6 domains; exact `30` pairs per circumstance family including `lexical_nuisance_control` and `anticipated_consequence`).
- **Measured `B=1` Projection (from bounded preflight, see `REPORT.md`):**
  - Stage LMD-01A extraction: `180` pairs $\times$ (`2` obs @ `0.440s` + `2` fact @ `0.299s` + `4` causal @ `0.420s`) $\approx$ **`9.48 min`**.
  - Stage LMD-01B causal interventions: `48` held-out domain pairs $\times$ `8` intervention/control arms $\times$ `2` prompts (propensity + fact) $\approx$ **`4.60 min`**.
  - Total projected compute: **`14.1 min`** (`~15 min` wall including model load & analysis) — comfortably inside the `<= 60 min` compute / `<= 90 min` wall cap, leaving headroom to expand to `~360` pairs if PI requests higher statistical power before locking.
- **Preflight-Driven Methodological Refinement:** Because the 24-pair discovery sanity check showed `nuisance_act_norm` (`r2 = +0.133`) competing closely with raw `fa_only_svd` (`r2 = +0.148`), the locked full pilot will explicitly include **nuisance-residualized influence SVD** (regressing out `nuisance_act_norm` and `nuisance_len` on the discovery fold before factorization) as a primary comparator.
- **Scale to thousands:** Strictly gated on passing F1–F4 in the locked pilot.

---

## 7. Next Step Bridge
See [LMD02_BRIDGE_DESIGN.md](LMD02_BRIDGE_DESIGN.md) for the design-only specification of the downstream native SynapticContinuum experiment (`LMD-02`).
