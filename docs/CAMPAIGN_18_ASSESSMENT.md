# Independent Scientific Assessment for Campaign 18
## *Endogenous Hypothesis Construction, Native Self-Renewing Questioning, Acquired Interests, and Unified Developmental Continuity*

**Author:** Neon (Autonomous Scientific Co-Investigator & Research Architect)  
**Context:** Post-Campaign-17 PI-Calibrated Closeout (`feat/c17-questioning-individual`, initial execution archived at `archive/c17-initial-tip-18ead22`). **No Campaign 18 implementation, GPU execution, V5 promotion, or roadmap gate change is authorized or proposed here** — this is an independent scientific analysis to inform the Campaign 18 charter.

---

## 1. Honest Starting Point: What Campaign 17 Solved vs. What Remains Fundamentally Open

Campaign 17 demonstrated in controlled GPU and Track-A experiments that **accumulated understanding can create doubt without prediction failure** when a peer operator fits a confounded memory's raw anchors while disagreeing on translated counterfactuals. Equally important, Campaign 17's honest negatives and PI closeout audit exposed **four structural ceilings** that define the exact frontier for Campaign 18:

1. **Peer-Transfer Doubt Cannot Invent a Rival Hypothesis:** `Continuum-Q` (`DETF`) only questions memory $k$ when an *already-existing* peer chart $p$ matches $k$'s anchors. If no single peer chart fits — e.g., when the true alternative explanation is a **composition** of two earlier operators, a **subspace split** of a confounded covariate, or a **residual operator** exposed by a partial bridge — `Continuum-Q` stays blind.
2. **Self-Renewing Questioning Still Relied on Host Dispatch (`Exp 2`):** In `Exp 2`, resolving $M_1$ reopened $M_2$ only because the harness supplied decoupled observations and explicitly enqueued `c1` then `c2` from the host. And in unmodified live `CH-Life-02`, the Sparse-Slot Stride Blind Spot produced zero live openings across 4.75 hours. Genuine self-renewing questioning requires **discovery-dependent endogenous reactivation directly inside VRAM queues**, with zero host-side cognitive orchestration.
3. **Irreversible Single-Point Adoption & Fragile Slot Lifecycles:** Adopting `adopted_peer[k] = p` from one relative-error comparison risks adopting a poor rival, going stale if peer $p$ later mutates, or exhausting fixed `MAX_RIVALS=4` / `MAX_INQ=32` slots. Real epistemic development requires **reversible, provenance-tracked belief revision** where later evidence can falsify an adopted hypothesis and cascade revocation without destroying raw episodic anchors.
4. **Architectural Fragmentation Across Campaigns 13–17:** In building `c17/`, we preserved `CH-Life-01`'s arrays in `CH01 -> CH02`, yet `CQRuntime::predict_ro()` left C16's regional trunks, retrospective twins, contextual gates, and Debiased-OMP generators largely inert. Simply bolting C16's mechanisms back onto `c17/` would recreate V4's complexity trap.

---

## 2. Four Deep Scientific Pillars for Campaign 18 (Without Mechanism Sprawl)

### Pillar 1 — Endogenous Hypothesis Construction (Beyond Peer-Chart Lookup)
How can a persistent medium *construct* a genuinely new rival hypothesis $H_{\text{new}}$ when no single peer chart matches, without hardcoding a symbolic hypothesis grammar?
- **Candidate Mathematical Principle — Subspace-Structured Residual & Compositional Synthesis in Dual Space:**
  1. **Nullspace-Guided Factor Splits (Zero-Error Construction):** When chart $k$'s anchor Gram/covariance spectrum is rank-deficient (e.g., $x \approx z$ creates a near-zero singular direction $u_{\text{null}}$ in $X_k$ that *does* have high variance in global experience $\Sigma_{\text{global}}$), the medium does not need a pre-existing peer chart to know *where* non-identifiability lives! Projecting $\hat{W}_k$ onto orthogonal complements of $u_{\text{null}}$ internally constructs **two concrete counterfactual completions** $H_k^{(+)}, H_k^{(-)}$ that agree identically on $X_k$ yet diverge maximally along $u_{\text{null}}$ — **genuinely endogenous hypothesis construction from local-vs-global covariance geometry alone!**
  2. **Compositional & Bridge-Residual Operators (Non-Zero-Error Construction):** When a partial bridge or neighboring memory refutes one rival while leaving compressible residual (as prototyped in Lab 7 Part 2), fitting a compact dual residual operator $\Delta \tau$ (and testing bounded 2-step compositions $\tau_b \circ \tau_a$ from high-reliability operators) constructs a *new* candidate transformation with explicit provenance (`origin = constructed`, `grounded = 0`, `parent_ids`), subject to the exact same prospective refutation law.
- **Falsifier:** Does constructed hypothesis generation beat both peer-lookup-only `DETF` and an equal-budget nonlinear ensemble on worlds where *no* single peer chart matches the true alternative — without exploding false positives on `Identifiable` and `NoisyTV` controls?

### Pillar 2 — Native Discovery-Dependent Self-Renewal (Zero Host Dispatch)
How does resolving Question 1 natively awaken Question 2 inside the GPU substrate without host-side `c1 -> c2` enqueueing or arbitrary silence-round quotas?
- **Candidate Principle — Reverse-Dependency / Spectral Impact Graph in VRAM:**
  - Maintain a compact VRAM-resident **reverse-relevance index** (e.g., each structured operator/chart $p$ maps via multi-table LSH over its *output/input subspace signature* to a bounded list of peer charts whose local support overlaps $p$).
  - When chart $k_1$ updates its fit, adopts/refutes a hypothesis, or constructs a new operator $\tau^*$, the **GPU commit kernel itself** enqueues ONLY the affected overlapping peers directly into `dev.q_next` — strictly bounded by a **provenance depth cap** and **earned-quiet damping** (if a woken peer opens no new rival and resolves no ambiguity, it settles to 0 Hz immediately!).
- **Crucial Scientific Test:** A **true matched-information propagation-only ablation** where both arms receive the *exact same* external observations and compute budget, differing ONLY in whether GPU-native reverse-dependency reactivation is enabled!

### Pillar 3 — Acquired Persistent Interests & Reversible Epistemic Revision
How can unresolved understanding naturally give rise to **persistent, individual-specific interests** and **selective attention** without adding a separate hardcoded "interest/mood module"?
- **One Shared Tension Geometry (`U_k`):** Every chart's unresolved Rashomon / nullspace rivals define an implicit **epistemic tension operator** $U_k = \sum_{r} w_r (H_r - H_k)^\top (H_r - H_k)$.
  1. **Unsolicited Attentional Resonance (Zero-Oracle Resolution):** Integrating Lab 7's resonance score $s_k(x) = x^\top U_k x$ directly into `observe()` allows a living individual to **notice and capture rare naturally-arriving disambiguating events** in a noisy continuous stream — resolving doubt *without any Q&A oracle*, and automatically satiating ($U_k \to 0$) once resolved!
  2. **Reversible Belief Revision & Cascading Revocation:** Replace brittle mutable `adopted_peer[k]` pointers with **immutable versioned operator snapshots (or explicit soft mixture weights $w_{k,r}$ over $\{H_k\} \cup \mathcal{R}_k$)** updated continuously by prospective prediction errors. If a previously favored hypothesis later fails prospectively, its weight drops smoothly, its downstream ungrounded dependents are revoked, and the chart's raw immutable episodic anchors (`anc_x, anc_y, anc_occ`) remain intact for reinterpretation — also solving bounded slot exhaustion via principled least-supported-refuted slot retirement!

### Pillar 4 — Preserving Earlier Developmental Achievements Without Complexity Sprawl
Campaign 18 must **NOT** choose between C16's achievements and C17's achievements, nor pile them into a 1,500-line monolith. Instead, unify them through **one clean local-fiber + multi-timescale substrate**:
1. **Multi-Timescale Leaky Temporal Context (`tau in {2, 6, 18}` from Lab 6):** Replaces C16's supplied `ctx_h_in` with genuinely delayed temporal context carried natively in `h_live`, feeding a single contextual applicability gate that selects between competing local branches (preserving C13–C16 contextual contradiction retention and calibrated unidentifiable abstention!).
2. **Unified Residual-vs-Nullspace Diagnosis:** In one GPU kernel pass per active chart:
   - *High structured residual* $\implies$ Debiased Coefficient-Regressed Sparse-OMP (preserving C15–C16 full-rank `64/64` ossification immunity and retrospective twin/exception discovery);
   - *Low residual + non-identifiable nullspace / Rashomon rival* $\implies$ `DETF` zero-error doubt and counterfactual hypothesis testing;
   - *Incompressible noise (`LOO R^2 < floor`)* $\implies$ honest 0 Hz earned quiet.
3. **True Behavioral Continuity Test (`C16 -> C18` or `C17 -> C18`):** Before claiming developmental continuity across architectures, verify **actual pre-transition vs. post-transition behavioral equivalence** on the *original* runtime vs. the *new* runtime (not migrated-vs-migrated!), preserving trunks, twins, contextual gates, occurrence IDs, and serialized execution mode (`CH03` versioned schema with deterministic bucket ordering).
4. **Optional Observer-Only Tension Expression (Strictly Non-Authoring Precursor):** If explored, treat external expression of `DETF` tension transitions (e.g., Rashomon opening, internal refutation, or reopening) strictly as a **read-only, observer-side optional precursor** — never allowing a language model to author questions, set inquiry timing, or count as a Roadmap G5 promotion or proof of cognition.

---

## 3. Summary Recommendation for Campaign 18

1. **Test native hypothesis construction** (local-vs-global nullspace factor splits + compositional/bridge-residual operators) against peer-lookup-only `DETF` and equal-budget nonlinear ensembles.
2. **Eliminate host dispatch and external Q&A dependence** via GPU-native reverse-dependency reactivation (`dev.q_next`) and live unsolicited attentional resonance ($s_k(x) = x^\top U_k x$) under a true matched-information propagation-only ablation.
3. **Make belief revision reversible and slot-safe** (soft/versioned hypothesis weights + cascading revocation + deterministic versioned `"CH03"` persistence).
4. **Run a clean, compact-indexed, multi-hour living individual** from birth alongside a genuine cross-runtime behavioral continuity check — preserving C13–C17's strengths in one clean, modular GPU-native substrate without recreating V4's complexity trap.
