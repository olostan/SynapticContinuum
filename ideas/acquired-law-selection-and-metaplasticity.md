# I53 — Acquired Computational Law Selection and Metaplastic Routing (`MetaLawRouter`)

**Status:** Proposed and initially validated in V4 Campaign 04 Phase 2 (`#107`, `2026-12-24`, branch `feat/v4-dev-campaign-04`, `V4SF v2`, `V4C2 schema=9`). Extends [I52](content-conditioned-significance-and-retrograde-revival.md), [I51](contextual-applicability-and-retrospective-reinterpretation.md), and the [morphogenetic era transition record](../notes/2026-12-14-morphogenetic-era.md). No claim of subjective experience.

## Scientific Question

Why should every activation, trajectory, region, or developmental situation in Continuum follow a single fixed computational law? Rather than manually choosing `CMOD_BIAST`, `LATENT_INTERP`, or `HYBRID_DYN` via configuration flags, can the medium itself **acquire context-sensitive preferences over coexisting computational operators** from lived prospective experience — and does an acquired law-selection strategy transfer across completely unseen worlds where episode-specific associative memories do not?

## Proposed Mechanism (`MetaLawRouter` over Basis Operators)

1. **Coexisting Basis Operators ($L = 6$):**
   - `INERT` (persistence / legitimate quiet),
   - `ROUTINE` (damped slow consolidated baseline),
   - `ASSOC` (fast 1-shot forward gated-delta association $W_{\text{fwd}}$),
   - `RETRO` (Direct-256D retrograde residual bridge $W_{\text{endo},256}$ + active concern target),
   - `LATENT` (competing situational latent-cause posterior attractor),
   - `EXPLORE` (orthogonal novelty/hypothesis perturbation).
2. **Strictly Internal Condition Vector ($c \in \mathbb{R}^{10}$, zero external oracle):** Zero-centered features computed solely from native bank state (`familiarity`, `pred_err`, `native_conflict`, `concern_sig`, `cause_entropy`, `retro_conf`, `concern_hab`, `scope_bucket`, `in_silence`, small `bias = 0.25`).
3. **Online Prospective Contextual Hedge ($\Theta \in \mathbb{R}^{6 \times 10}$, 60 floats):** Starting from uniform $\Theta = 0$, before mutating state with an arriving observation $z_{\text{curr}}$, the router evaluates pre-outcome operator predictions from $z_{\text{prev}}$, computes centered cosine error $e_\ell$, and updates $\Theta_{\ell,j} \leftarrow \text{clip}(0.998\,\Theta_{\ell,j} + \eta_j (\bar{e} - e_\ell) c_j, -4, 4)$.
4. **Execution Architecture & Practical GPU Path:** In `V4SF v2`, `MetaLawRouter` and the 6 basis operators currently execute on the CPU preparation path (all 6 evaluated before mixing, with per-operator guards). Because the 6 operators share a single 256D→64D centered projection $x_q$, the practical GPU path is: (a) cache pre-projected cue vectors in the reservoir to eliminate per-query cue re-projection, (b) evaluate the 60-float router first and dispatch **sparse top-$k$** ($k = 2$) active operators (skipping operators with weight $< 0.08$), and (c) batch compatible linear operators (`W_fwd`, `W_endo_256`, `L_up`) into fused GEMMs while preserving asynchronous CPU/GPU overlap and eventual consistency.

## Nearest Published Antecedents & Falsifiers

- Contextual bandits / Hedge / EXP4 (Auer et al., 2002); Mixture-of-Experts routing (Shazeer et al., 2017); metaplasticity and adaptive learning-to-learn (Schmidhuber, 1987; Fusi et al., 2005); developmental morphogenesis in heterogeneous media.
- **Falsifiers:**
  1. Matched-policy or frozen-router transplant controls showing no advantage of acquired $\Theta$ over `meta_sham` or cold-start $\Theta = 0$ under identical post-fork policy and prospective cohort.
  2. Router collapse to a single static operator across distinct internal conditions (`mean pairwise TV ≈ 0`).
  3. Retrospective leakage (updating bank state from $z_{\text{curr}}$ prior to scoring pre-outcome operator candidates).

## Scoped Evidence & Open Questions (Campaign 04, 2026-12-24)

- **Controlled Law Lab (`v4_eval_c04_hetero_laws_lab`):** `MetaLawRouter` reached `0.0475–0.0737` held-out error vs `SHAM_META_ROUTER` (`0.1785–0.2292`), `UNIFORM` (`0.2894`), and every single fixed operator (`0.2290–0.4968`).
- **Sustained Living Individuals & Surgical `META_ONLY` Dissection:** See [CAMPAIGN_04_REPORT.md](../docs/CAMPAIGN_04_REPORT.md) §4–5. Under leak-free prospective ordering (`observe_epistemic_event()` strictly after `observe_transition()`) and matched-policy controls across two independent `x299` pairs (`s901`, `s902`), learned routing remained genuinely condition-dependent (`mean pairwise TV = 0.310–0.344` vs sham `0.196`), `META_ONLY` unlocked endogenous dormant revivals in `6/6` transfers (`0 → 3..9` frozen; `5 → 14` & `2 → 6` adapted), improved adapted `sel_err` on `2/2` pairs, and improved frozen `sel_err` on Pair A (`-0.0300` same-seed, `-0.0291` cross-individual), while frozen Pair B error was recipient-dependent (`B2` tied `B1`, `B3 +0.0185`), pointing directly to concern/within-story weighted prospective losses as the next refinement. CPU profiling measured `90.0 us/query` (`META_AUTO hot+deep`) vs `23.1 us/query` (`HYBRID_DYN`), bottlenecked by per-query cue re-projection (`~50 us/query`).
- **Open directions for future campaigns:** (1) Per-region / per-trajectory local $\Theta$ rather than bank-global $\Theta$; (2) metaplastic adaptation of *learning rates and decay constants* ($\alpha, \eta, \tau_{\text{hab}}$) in addition to inference-time operator weights; (3) sparse top-$k$ GPU-batched operator dispatch.
