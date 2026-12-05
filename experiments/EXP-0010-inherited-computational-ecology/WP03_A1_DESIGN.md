# EXP-0010 WP03-A1 — Source- and Weight-Driven Mechanistic Reverse Engineering Design & Bounded Preflight

**Status:** `READY FOR WP03-A1 DESIGN REVIEW` (Bounded discovery-only preflight & `21/21` unit tests passing on `Qwen3.5-27B-4bit`; full campaign **NOT yet executed**, awaiting PI scientific review and owner compute release; existing models preserved; Qwen4 **NOT downloaded**).  
**Branch:** `experiment/exp-0010-wp03-a1` (branched cleanly from merged `main@66c26e7`).  
**Primary Model:** `mlx-community/Qwen3.5-27B-4bit` (`45797d2985a12c55e6473686e9ea91b95e959553`, `64L`, `5120D`, `48 linear_attention + 16 full_attention`, 4-bit affine `group_size=64` — 4-bit caveat explicitly preserved).  
**Proposed Budget:** **`<= 60 min` compute / `<= 90 min` wall** (profiled estimate: **`35.0 min` compute** for `~7,200` forwards at `283.6 ms/fwd` + `180` 3-layer traces at `325.1 ms/trace`, peak `14.44 GB` Metal, `B=1`, single heavy workload).

---

## 1. Scientific Motivation & Independent Challenges to WP03-A0 Assumptions

WP03-A0 established that `L=46` failed the preregistered primary gate, while frozen `L=47` (`full_attention`) and post-hoc `L=48` (`GatedDeltaNet`) showed a strong selective $F$-over-$M$ shift — but with a **`9.38 pp` (`3/32`) unrelated-specificity failure at `L=47`**, no matched random/specificity arms for `L=48`, a 3-cell cyclic base design, and black-box residual-vector patching.

Rather than running another black-box layer sweep or fitting a surrogate, **WP03-A1 inspects the exact `mlx_lm` inference source code, learned weights, quantization geometry, attention heads, output gates, and GatedDeltaNet recurrent state transitions** around `L=47`, `L=48`, and `L=51`.

### Four Independent Challenges to Prior Assumptions
1. **Challenge 1 (Residual-SVD Specificity Artifact vs Shared Routing Circuit):** Did `L=47`'s `9.38 pp` unrelated-task error come from `16D` residual-stream SVD (`U_F`) mixing $F$-directions with shared 3-way choice/formatting directions? *Test:* Directly extract and patch **sparse `L=47` attention heads** ($H_F \subset \{0..23\}$) and compare their $F$-selectivity and unrelated collateral drop against `16D U_F`. If even sparse head patches still degrade unrelated 3-way prompts, that falsifies a pure modular $F$-head and points to a shared decision/routing mechanism.
2. **Challenge 2 (Where Does `L=47` Actually Read $F$ From?):** Our discovery-only preflight trace already uncovered a striking surprise: `L=47`'s top-$F$-variance heads (`H17`, `H3`, `H4`, `H5`, with `F/M` variance ratios `16x–69x`) place **`51%–83%` of their attention mass on `mapping_span`** and only `4%–23%` on `evidence_span`! *Competing hypotheses:* **(H-A)** earlier layers (`L=0..46`) already propagated $F$ into `mapping_span` token residuals and `L=47` reads it there (or modulates it via its `pos=-1` sigmoid output gate `gate_h`); **(H-B)** the smaller `evidence_span` attention (`22.9%` in `H17`) is the actual causal source of $F$. *Test:* Factorize `fa_head_raw_patch` vs `fa_head_gate_patch` AND `fa_span_v_patch` (`evidence_span` vs `mapping_span`).
3. **Challenge 3 (Construct Validity & Cyclic/Lexical Shortcuts):** WP03-A0 tested 3 cyclic base cells (`left_M0, right_M1, still_M2`), one donor direction, one physical realization per $F$, and one option order. *Test:* Part B evaluates **all 9 base $(F, M)$ cells**, **both admissible same-token donor directions**, **non-cyclic permutations** ($N_0, N_1, N_2 \in S_3 \setminus A_3$, where $M_d \circ M_b^{-1}$ is still a 3-cycle so $T, T_F, T_M$ remain strictly distinct), **varied physical realizations** (`barrier_opposite` vs `open_or_clamped`), **both `still` push directions**, **explicit distractors & role reversal**, **varied option presentation order**, and **bidirectional cross-encoding** (`{A,B,C} <-> {1,2,3}` + `{X,Y,Z}`).
4. **Challenge 4 (Subspace Rank $\neq$ Operator Rank):** A 16D linear intervention subspace at `pos=-1` does NOT establish the intrinsic rank of the nonlinear attention/GatedDeltaNet operator. Part C therefore prioritizes **direct extraction of exact native pretrained weight slices** before any compression or surrogate fitting.

---

## 2. Part A — Exact Source, Weight & Mathematical Map (`mlx_lm 0.32.2`, `mlx 0.32.4`)

Audited directly from installed `mlx_lm` sources in [src/wp03_a1_mechanistic.py](src/wp03_a1_mechanistic.py) and recorded in [results/wp03_a1_preflight_summary.json](results/wp03_a1_preflight_summary.json):
- `mlx_lm/models/qwen3_5.py` (SHA-256 `851449fd9989...`)
- `mlx_lm/models/qwen3_next.py` (SHA-256 `67ca08a4d08c...`)
- `mlx_lm/models/gated_delta.py` (SHA-256 `f69e837ea686...`)
- All `L=47` (25 tensors), `L=48` (30 tensors), and `L=51` (25 tensors) live in `model-00003-of-00003.safetensors` (`4-bit affine`, `group_size=64`).

### Key Structural Discovery: Exact Per-Head Quantization Group Alignment
- **`L=47` & `L=51` (`Qwen3NextAttention`):** `24` Q heads, `4` KV heads (`6:1` GQA), `head_dim=256`, `partial_rotary_factor=0.25` (`64` RoPE dims, `base=10^7`), `q_norm`/`k_norm` (`RMSNorm(256)`), **per-head sigmoid output gate** (`q_proj` outputs `24 * 512 = 12288` split into `queries` and `gate`), `o_proj` (`6144 -> 5120`). Because `head_dim = 256 = 4 * 64` is an exact multiple of `group_size = 64`, **every head's `o_proj` slice $W_{O,h} \in \mathbb{R}^{5120 \times 256}$ has completely independent quantization groups** (zero cross-head quantization coupling!), decomposing `attn_out` additively across heads AND source token spans:
  $$\text{attn\_out}[L-1] = \sum_{h=0}^{23} \sum_{s=0}^{L-1} \alpha_{h,L-1,s} \cdot \big((V_{h//6, s} \odot \sigma(\text{gate}_{h,L-1})) W_{O,h}^\top\big)$$
- **`L=48` (`GatedDeltaNet`):** `16` K heads (`dim 128`), `48` V heads (`dim 128`, `3:1` V:K ratio), depthwise causal `conv1d` (`k=4`, `silu`), L2-normalized Q/K (`inv_scale = 128^-0.5`), scalar decay $g_{t,h_v} = \exp(-\exp(A_{\log,h_v})\,\text{softplus}(a_{t,h_v}+\text{dt\_bias}_{h_v}))$, write rate $\beta_{t,h_v} = \sigma(b_{t,h_v})$, `RMSNormGated(y, z) = silu(z) * rms_norm(y)`, `out_proj` (`6144 -> 5120`, `head_v_dim = 128 = 2 * 64` -> **also exact quantization-group-aligned per head!**).
  Splitting the recurrence into prefix `0..S-2` (exact pre-final-token state $S_{S-2} \in \mathbb{R}^{48 \times 128 \times 128}$ in `float32`) plus the single final step `S-1` yields the exact algebraic decomposition:
  $$y_{S-1, h_v} = \underbrace{g_{S-1, h_v}\,(S_{S-2, h_v} q_{S-1, h_k})}_{\text{prior-memory readout } y_{\text{prior}}} + \underbrace{\beta_{S-1, h_v}\,(k_{S-1, h_k}^\top q_{S-1, h_k})\big(v_{S-1, h_v} - g_{S-1, h_v} S_{S-2, h_v} k_{S-1, h_k}\big)}_{\text{instantaneous delta-rule write-read } y_{\text{instant}}}$$
- **Intrinsic `L=48` Timescale Spectrum (from `A_log` & `dt_bias` weights):** Baseline decay $g_0 \in [0.678, 0.99978]$ (median `0.9919`), spanning $\tau_0 \in [2.6, 4478.5]$ tokens (median `123.5` tokens) — mixing rapid local resetters with ultra-long-memory integrators.

### Bounded Preflight Verification (`results/wp03_a1_preflight_summary.json`, `33.6 s`, discovery-only)
- **Parity & Whole-Module Replay:**
  - `full_seq_noop_max_abs_diff = 0.0`, `last_only_noop_max_abs_diff = 0.0`, `last_only_vs_full_gemv_diff = 0.0625`.
  - **`L=47` whole-module standalone replay:** `max_abs_diff = 0.0`, `rel_l2_err = 0.0` (exact!).
  - **`L=48` whole-module standalone replay:** `max_abs_diff = 0.0`, `rel_l2_err = 0.0` (exact!).
  - **Per-head additive reconstruction parity:** `L=47` `rel_l2 = 0.0103` (`max_abs = 0.011`), `L=48` split-recurrence `rel_l2 = 0.0016` (`max_abs = 0.0048`), `L=51` `rel_l2 = 0.0064` (`max_abs = 0.017`).
  - `L=47` sham head-patch (`H0..3` base->base): `realized_dnorm = 0.048` (bfloat16 cast noise vs ~`5–15` real head deltas; `0.0` in float32 unit test).
- **Discovery Competence (`global_top1_match_rate = 1.000` on all 81 discovery prompts!):**
  - `open_or_clamped`: `9/9 (100%)`, `non-cyclic ABC_NC`: `9/9 (100%)`, `123`: `9/9 (100%)`, `XYZ`: `9/9 (100%)`, `distractor_role_rev`: `8/9 (88.9%)`, fresh `unrelated_3way`: `6/6 (100%)`.
  - `disc_abc_4fam`: `29/36 (80.6%)` (`left 12/12`, `right 12/12`, `still 5/12` — flagging weaker `still` phrasing on `a1_disc_t1` *"oak beam touches"* for inspection during discovery/dev competence check).
- **Discovery-Only Mechanistic Preview (`18` prompts, 2 discovery families):**
  - **`L=47` top-$F$ heads:** `H17` (`var_F=15.80, var_M=0.24, F/M=64.8x`, KV group 2), `H3` (`7.50, 16.1x`), `H4` (`5.84, 68.6x`), `H5` (`4.82, 56.1x`, all KV group 0!).
  - **`L=48` top-$F$ heads reveal TWO distinct modes:** `H23` (`var_F=3.47, F/M=32.6x`) is **instantaneous-write dominated** (`y_instant=0.0107 > y_prior=0.0058`), whereas `H2, H1, H8, H11` (`F/M=48x–82x`) are **prior-state $S_{S-2}$ readout dominated** (`y_prior` `10x–100x` larger than `y_instant`)!
  - **`L=51` secondary mapping candidate:** `H20` is mapping-dominant (`var_M=7.36` vs `var_F=2.74`, `F/M=0.37x`).

---

## 3. Part B — Preregistered Execution Plan, Controls & Complete Raw Logging

1. **Discovery & Dev Phase (NEVER touches confirmation):**
   - Full `discovery` (`32` families) head/state/MLP tracing at `L=47`, `L=48`, `L=51`: project per-head outputs onto discovery-fit $U_F$ and $U_M$ AND rank heads by direct `var_F / var_M` (comparing residual-SVD $U_F$ vs native head subsets $H_F$).
   - Verify `dev` (`16` families: `8` `barrier_opposite` + `4` `open_or_clamped` + `4` `distractor_role_rev`) competence across all 9 cells & both `still` directions; freeze:
     - `L=47` sparse head subset $H_F^{(47)}$ (sweep `top-1, 2, 4, 6, 8` heads on `dev`),
     - `L=48` sparse value-head subset $H_F^{(48)}$ (separating prior-state vs instant-write heads),
     - `L=51` candidate mapping head subset $H_M^{(51)}$,
     - Effective corruption site (e.g., ablating $H_F^{(47)}$ or `L=47 attn_out` — verified on `dev` to cause real competence drop `>= 30 pp`, fixing WP03-A0's weak `L=40` corruption!).
   - Run targeted mechanistic factorizations on `dev` (then confirm key arms on fresh confirmation):
     - `L=47` **gate-only vs raw-only vs gated** head patches (`fa_head_gate_patch`, `fa_head_raw_patch`, `fa_head_gated_patch`),
     - `L=47` **source-span `V` path patch** (`evidence_span` vs `mapping_span`),
     - `L=47` **`attn_out` vs `mlp_out`** separation,
     - **`L=47 -> L=48` mediation** (patch $H_F^{(47)}$ while freezing `L=48` `linear_attn` or `S_{S-2}` or `mlp_out` to base),
     - **`L=48` $S_{S-2}$ prior-state patch** vs final-token value-head patch.
2. **Fresh Frozen Confirmation (disjoint objects, handles, templates from WP01-A & WP03-A0):**
   - **All 9 base $(F, M)$ cells** $\times$ **both admissible donor directions** (`dir_1, dir_2`) on `confirmation_abc` (`16` families, balanced `still_left`/`still_right`, varied option orders), plus:
     - `confirmation_alt` (`open_or_clamped`, `8` families) -> **same-meaning, different-evidence** transfer (`alt -> barrier` and `barrier -> alt`),
     - `confirmation_dist` (`distractor_role_rev`, `8` families),
     - `confirmation_nc` (`non-cyclic S_3 \ A_3`, `8` families),
     - **Bidirectional cross-encoding:** `{A,B,C} -> {1,2,3}`, **inverse `{1,2,3} -> {A,B,C}`**, and `{A,B,C} -> {X,Y,Z}` (`8` families each).
   - **Own matched controls for EVERY primary arm (`L=47` head subset, `L=47` 16D $U_F$, `L=48` head/state subset, `L=48` 16D $U_F$):**
     - Own **post-cast realized-delta norm-matched random** in the exact same space (head space for head patches, residual space for residual patches, separately matched for novel-identity and cross-encoding deltas!),
     - Exact sham (`0.0`), same-meaning-different-evidence, wrong-relation donor, structured mapping/readout control (`U_M` / `L=51` $H_M^{(51)}$ / `L=63`),
     - Effective **unrelated specificity** on `32` fresh unrelated 3-way `{A,B,C}` prompts (primary gate: drop `<= 5 pp`),
     - Mapping preservation readout (`32` prompts),
     - **Effective-site corruption + actual restoration** (recording realized norm against the actual corrupted state, NOT a proxy!).
3. **Complete Per-Row Raw JSONL Schema (`~/c3f_artifacts/exp0010_wp03_a1/<run_id>/interventions.jsonl`):**
   - Every single row (including all controls, specificity, and rescue rows — zero aggregate-only controls!) logs:
     `run_id, split, arm, layer, site, head_subset, pos_spec, mode, rank_k, base_family_id, donor_family_id, base_encoding, donor_encoding, base_realization, donor_realization, F_base, M_base, F_donor, M_donor, donor_direction, same_obj, same_template, same_handles, base_logits_3, donor_logits_3, patched_logits_3, base_mass, donor_mass, patched_mass, base_global_top1_matches, patched_global_top1_matches, T_base, T_F, T_M, base_correct, donor_correct, hit_T, hit_TF, hit_TM, signed_F_over_M_margin, realized_delta_norm, matched_ref_norm, wall_ms`.

---

## 4. Part C — Direct Pretrained Component Export Proposal (Separate Release After A/B)

*Not executed in WP03-A1; refined and gated strictly on Parts A & B outcomes:*
1. **Direct Native Subgraph Extraction First (No Surrogate Fitting):**
   - Because `Qwen3.5-27B-4bit` head dimensions (`256` at `L=47`, `128` at `L=48`) are exact multiples of `group_size=64`, selected heads ($H_F^{(47)}$ and/or $H_F^{(48)}$) can be exported directly as **exact native pretrained weight slices** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `rope` / `in_proj_*`, `conv1d`, `A_log`, `dt_bias`, `norm`, `out_proj`) with zero cross-head quantization error.
2. **Staged Coordinate Bridge & Strict A1.5 vs A2 Separation:**
   - **Stage A1.5 (Teacher-hidden-state replay):** Execute the standalone exported subgraph on frozen `L=47`/`L=48` `resid_pre` tensors; verify parity and causal $F$ fidelity without the rest of the Transformer.
   - **Stage A2 (Independent sensory/field inputs, ZERO runtime teacher):** Attach an explicit low-dimensional coordinate bridge from external physical/field observations and compare head-to-head:
     1. Direct frozen extracted native subgraph,
     2. Reduced/pruned direct component (fewer heads / exact weight-slice SVD),
     3. Fitted surrogate,
     4. Same-capacity matched-label & matched-exposure scratch baseline,
     5. Shuffled / random-spectrum weight control,
     6. Behavioral K2 baseline & observable-physics baseline.
   - Evaluate unseen composition, specificity, and teacher-free corrective feedback.
3. **Falsification / Stop Rule:** If Parts A & B reveal that $F$-computation cannot be isolated into a sparse head/state subgraph without exceeding the `5 pp` unrelated-specificity bound (or collapses under varied realizations/distractors/non-cyclic permutations), we will **not** force a brittle export — we will characterize the mixed/entangled mechanism honestly and evaluate pivoting to Track B.

---

## 5. Open Questions for PI Design Review

1. **Weak `still` phrasing on `a1_disc_t1` (`5/12` in discovery preflight):** Should we tighten the `a1_disc_t1` verb (*"oak beam touches"* $\to$ *"oak beam blocks"*) before running the full campaign so discovery head-ranking has clean `still` competence, or keep it unmodified to study competence-conditioned errors?
2. **Confirmation forward allocation within the `60 min` compute cap:** Our profiled `35.0 min` estimate covers `~7,200` forwards (`16` ABC families $\times$ all `9` base cells $\times$ `2` donor directions = `288` pairs per arm, plus `8`-family `alt`/`dist`/`nc`/`123`/`XYZ` arms and full controls). Should we keep all 9 cells $\times$ 2 directions on `confirmation_abc` (`288` pairs/arm) for the core `L=47` head-subset & `L=48` head/state arms and use `1` balanced direction on secondary factorizations (`gate-only`, `raw-only`, `mediation`) to stay comfortably near `~35–45 min` compute?
