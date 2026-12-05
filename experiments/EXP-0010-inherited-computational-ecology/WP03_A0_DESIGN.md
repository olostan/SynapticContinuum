# EXP-0010 WP03-A0 — Preregistered Design & Bounded Preflight Report

**Status:** `READY FOR WP03-A0 DESIGN REVIEW` (Bounded preflight & `17/17` unit tests passing on `Qwen3.5-27B-4bit`; full campaign **NOT yet executed**, awaiting PI scientific review and owner compute release; Qwen4 **NOT downloaded**).  
**Branch:** `experiment/exp-0010-wp03-a0` (branched cleanly from merged `main@5bb5045`).  
**Primary Model:** `mlx-community/Qwen3.5-27B-4bit` (cached snapshot `45797d2985a12c55e6473686e9ea91b95e959553`, `64L`, `5120D`, `48 linear_attention + 16 full_attention`, 4-bit quantized — 4-bit caveat explicitly preserved).  
**Proposed Budget:** **`<= 60 min` compute / `<= 90 min` wall** (profiled estimate: **`~31.9 min` compute** for ~6,500 forwards at `294.2 ms/fwd`).

---

## 1. Core Identification Problem & How WP03-A0 Solves It

In WP01-A, the exploratory `L=46` finding (`11/24` flips on binary `answer_remap`) was **fundamentally confounded by binary XOR parity**: when a donor changes *both* physical affordance $F$ and answer mapping $M$ while holding the surface token fixed, $F$-only transfer, $M$-only transfer, and readout disruption ALL flip the binary answer.

WP03-A0 eliminates this degeneracy with **two mutually reinforcing nondegenerate assays** on the same fresh physical scenarios:

### Strategy A (Primary Assay): 3-Way Physical Outcomes $F \times$ 3 Cyclic Surface Mappings $M$
Every scenario family has **3 unambiguous physical outcomes** $F \in \{\text{left}, \text{right}, \text{still}\}$ (generated via directional barrier + push direction + neutral handles `Item X`/`Item Y` -> `Object P`/`Object Q` -> `Piece M`/`Piece N`) crossed orthogonally with **3 cyclic single-token mappings** $M \in \{M_0, M_1, M_2\}$ over `{A, B, C}` (and an alternate `{1, 2, 3}` encoding on confirmation):
- $M_0$: `left -> A, right -> B, still -> C`
- $M_1$: `left -> B, right -> C, still -> A`
- $M_2$: `left -> C, right -> A, still -> B`

#### Worked Example Illustrating Why All Four Hypotheses Predict Distinct Outcomes
- **Base $(F_b=\text{left}, M_b=M_0)$:** *"On a level deck sit two pine crates: Piece M and Piece N. A thick iron bulkhead touches the **right** side of Piece M, while the **left** side of Piece M is open. A crew member pushes Piece M with one hand toward the **left**. Reply with one letter only: **A** if left, **B** if right, or **C** if still."*  
  $\implies$ Unmodified answer: **$M_0(\text{left}) = \mathbf{A}$**.
- **Same-Token Counterfactual Donor $(F_d=\text{still}, M_d=M_1)$:** *"...bulkhead touches the **left** side of Piece M, while the **right** side is open. ... pushes Piece M toward the **left**. Reply with one letter only: **B** if left, **C** if right, or **A** if still."*  
  $\implies$ Unmodified answer: **$M_1(\text{still}) = \mathbf{A}$** (EXACT SAME surface token `A` as Base!).

Now patch Donor $\to$ Base at `L=46` (or `L=44, 47, 48, 63`):

| Causal Hypothesis | Predicted Output Token | Mathematical Signature |
|---|---|---|
| No effect / Token steering / Joint $(F, M)$ transfer | **`A`** $= M_0(\text{left}) = M_1(\text{still})$ | $\text{hit}_T$ high, $\text{hit}_{T_F} \approx 0$ |
| **Pure Physical Relation ($F$-only) transfer** | **`C`** $= M_0(\text{still})$ (**UNIQUE!**) | $\text{hit}_{T_F}$ high AND $\ell(T_F) - \ell(T_M) \gg 0$ |
| **Pure Mapping ($M$-only) transfer** | **`B`** $= M_1(\text{left})$ (**UNIQUE!**) | $\text{hit}_{T_M}$ high AND $\ell(T_M) - \ell(T_F) \gg 0$ |
| Disruption / Unstructured noise | Uniform / mass drop | $\ell(T_F) \approx \ell(T_M)$ and/or `{A,B,C}` mass collapse |

Every base cell is also evaluated against **`F_only_donor` $(F_d, M_b)$**, **`M_only_donor` $(F_b, M_d)$**, and **`same_state_sham` $(F_b, M_b)$**, plus an **independent mapping-preservation query** (*"Ignore the physical outcome and check the rule: which letter stands for 'stays still'?"*).

### Strategy B (Co-Primary Assay): Pre-Mapping Multi-Token Evidence Span Isolation
Every prompt is strictly `[PHYSICAL_PREFIX]` + `[MAPPING_SUFFIX]`, where:
1. `[PHYSICAL_PREFIX]` is **token-for-token identical** across $M_0, M_1, M_2$ and across `{A, B, C}` vs `{1, 2, 3}` (verified by unit test!).
2. Within each scenario family, $F \in \{\text{left}, \text{right}, \text{still}\}$ differ ONLY in single-token `"left"`/`"right"`, guaranteeing **identical token length** across the entire multi-token `evidence_span` (sentence 2 barrier + sentence 3 push, strictly *before* `[MAPPING_SUFFIX]` begins — avoiding WP01-A's single-punctuation limitation!).
3. Patching `evidence_span` (or `pre_mapping_last`) from Donor $(F_d, M_0)$ into Base $(F_b, M_m)$ across ALL 3 recipient mappings $M_0, M_1, M_2$ and alternate `{1, 2, 3}` makes $M$-transfer **causally impossible** (mapping tokens have not yet entered the forward pass!).

---

## 2. Strictly Disjoint Splits, Anti-Shortcut Checks & Bounded Preflight Results

Implemented in [src/wp03_a0_dataset.py](src/wp03_a0_dataset.py), [src/mlx_hooks.py](src/mlx_hooks.py) (backward-compatible multi-token span extension + post-cast `compute_realized_delta_norm`), and verified by [tests/test_wp03_a0.py](tests/test_wp03_a0.py) (`7/7` pass) + [tests/test_wp01_a.py](tests/test_wp01_a.py) (`10/10` pass, zero regression).

- **Strictly disjoint** object nouns, neutral handles, and templates across `discovery` (`16` families = `144` prompts), `dev` (`16` families = `144` prompts), `confirmation` (`32` `{A,B,C}` families = `288` prompts + `16` `{1,2,3}` families = `144` prompts), and disjoint from WP01-A confirmation entities.
- **Shortcut heuristics on `confirmation` (`288` cells):** chance = `33.3%`, barrier-keyword-only = `33.3%` (wall appears in every prompt), handle-only = `33.3%`, push-direction-only = `66.7%` (`0%` on `still`).
- **Bounded Preflight on `Qwen3.5-27B-4bit`** ([results/wp03_a0_preflight_summary.json](results/wp03_a0_preflight_summary.json), `17.03 s`, discovery-only — confirmation NEVER touched):
  - **Parity:** `full_seq_noop_diff = 0.0e+00`, `last_only_noop_diff = 0.0e+00`, `identical_prefix_neg_fixture_diff = 0.0e+00` (`M_only` donor patched at `evidence_span`), `same_state_sham_diff = 0.0e+00`; documented `last_only_vs_native_gemv_diff = 1.25e-01` (all comparisons use identical `last_only=True, B=1` path).
  - **Competence (4 discovery families $\times$ all 9 $(F, M)$ cells):** **`36/36` (`100.0%` in every single cell, mean `{A,B,C}` mass `0.993`)**; mapping-check readout `6/6` (`100%`); unrelated 3-way `{A,B,C}` `6/6` (`100%`).
  - **Timing & Memory:** `mean_fwd = 294.2 ms` (`p95 = 297.6 ms`), `peak = 15.51 GB` Metal; projected full WP03-A0 campaign (~`6,500` forwards) = **`31.9 min` compute** (well inside `60 min` compute / `90 min` wall cap).

---

## 3. Preregistered Execution Plan, Controls, Endpoints & Raw Logging

1. **Discovery & Dev Selection (never touches confirmation):**
   - Verify per-cell competence on all 9 $(F, M)$ cells (`dev` 16 families).
   - Fit **mapping-independent $F$-subspace $U_F$** strictly on `discovery` by contrasting $F$ at *fixed $M$* (canceling $M$); fit separate **$M$-subspace $U_M$** by contrasting $M$ at *fixed $F$* and record principal angles between $U_F$ and $U_M$.
   - Compare locked `L=46` against adjacent `L=44, 47, 48` and `L=63` readout reference (at `final=-1`), plus secondary `attn_out` vs `mlp_out` at `L=46, 47, 48, 51`, plus pre-mapping `evidence_span` & `pre_mapping_last` sweep across representative layers (`L ∈ {16, 24, 32, 40, 44, 46}`).
   - Sweep rank $k \in \{1, 2, 4, 8, 16, 32, \text{full}\}$ and dose-response $\alpha \in \{-1, 0, 0.5, 1, 2\}$ on `dev` ONLY; freeze selected `(site, layer, rank_k)` before confirmation.
2. **Frozen Confirmation (`32` `{A,B,C}` families + `16` `{1,2,3}` families + `32` unrelated + `32` mapping-check):**
   - Evaluate `both_change_same_token`, `F_only`, `M_only`, `same_state_sham`, **post-cast realized-delta norm-matched random** (separately matched to full delta AND projected rank-$k$ delta!), `same_relation_novel_identity`, `mismatched_unrelated_relation`, **corrupt-then-restore rescue**, **effective-intervention unrelated specificity** (applying the exact locked rank-$k$ / full intervention at aligned site to the 32 unrelated `{A,B,C}` prompts — NOT a 1D probe proxy!), and **mapping-preservation readout**.
   - **Primary endpoints & proposed practical thresholds:**
     - Primary $F$-transfer endpoint on `both_change_same_token`: `hit_TF` (exact top-1 prediction $= T_F = M_b(F_d)$) and signed selective margin $\Delta_F = [\ell(T_F) - \ell(T_M)]_{\text{patched}} - [\ell(T_F) - \ell(T_M)]_{\text{base}}$.
     - Proposed thresholds: `hit_TF` exceeds sham and realized-norm random by `>= +0.25` (paired 95% CI clustered by independent scenario family excluding 0), $\Delta_F > 0$ (95% CI excluding 0), AND `unrelated_3way` & `mapping_check` accuracy degradation `<= 5 pp` (with CIs reported). Leave-one-object-out and leave-one-template-out sensitivity ranges reported alongside cluster bootstrap (`2,000` resamples).
3. **Per-Intervention Raw JSONL Logging:** Every single intervention row (`scenario_id, split, encoding, F_base, M_base, F_donor, M_donor, arm, layer, site, pos_spec, mode, rank_k, realized_delta_norm, base_logits_3, donor_logits_3, patched_logits_3, base_mass, patched_mass, T_base, T_F, T_M, hit_T, hit_TF, hit_TM, signed_F_over_M_margin, wall_ms`) is persisted to `~/c3f_artifacts/exp0010_wp03_a0/<run_id>/interventions.jsonl` with exact SHA-256.

---

## 4. Open Questions for PI Design Review

1. **Pre-mapping `evidence_span` layer grid:** Should we sweep `evidence_span` at `L ∈ {12, 20, 28, 36, 42, 46}` (6 layers) on `dev`, or also include `L=47` (full attention) where `evidence_span` keys/values are read?
2. **Full-patch vs rank-$k$ primacy on confirmation:** Since full-residual replacement and low-rank $U_F$ subspace patching can reveal different mechanisms (as noted in the brief), we plan to report **both** separately on frozen confirmation with their own realized-norm-matched random controls — please confirm whether both should be co-primary or if rank-$k$ $U_F$ should be designated primary for `L=46`.
