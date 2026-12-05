# EXP-0011 — LMD-01 Full Pilot Scientific Report

**Status:** `FULL_PILOT_COMPLETE_READY_FOR_SCIENTIFIC_REVIEW` — **Do NOT merge, do NOT launch native compilation, do NOT scale to thousands.**
**Linked Issue & PR:** [#35](https://github.com/olostan/SynapticContinuum/issues/35) · [PR #36](https://github.com/olostan/SynapticContinuum/pull/36) (PI Review `#7432905259` & Performance Follow-up `#7433006707`)
**Summary Artifact:** [results/lmd01_full_pilot_summary.json](results/lmd01_full_pilot_summary.json) (preflight preserved at [results/lmd01_preflight_summary.json](results/lmd01_preflight_summary.json))
**Note:** No CI/Mac verification has been performed independently by PI yet.

---

## 1. Executive Verdict

**Clean negative on primary observational (`F1 = FAIL`) and primary `L47` causal (`F3 = FAIL`) gates; small statistically reliable cross-domain directional signal at mid-depth `L31` (`~2.3%` of natural shift, `0 pp` practical rubric flips).**

1. **Prospective `p_ctx` influence coordinates fail to beat content/surface baselines across 4 unseen domains:** On `96` held-out pairs (`16` independent situations across `community_event`, `garden_animals`, `maritime_outdoor`, `medical_clinic_admin`), inexpensive `option_text_overlap` (`R² = +0.3589`), static `p_ctx` residual content `pctx_static_jl` (`R² = +0.2657`), and combined controls (`R² = +0.1903`) all decisively beat prospective `p_ctx` FA+GDN influence SVD (`R² = +0.0474`; paired `influence - static_jl = -0.2183 [-0.4469, -0.0482]`). Adding residualized `p_ctx` influence to controls **degraded** held-out prediction (`R² = +0.1362`, incremental $\Delta R^2 = -0.0540$ `[-0.2089, +0.0732]`, domain-equal `-0.0662`).
2. **Post-decision `p_probe` confirms PI #2's leakage critique:** At `p_probe` (after the option list), `pprobe_influence_svd` jumped to `R² = +0.3334` (vs `pprobe_controls = +0.2212`), proving that late-token influence features primarily decode an already-selected decision rather than prospective pre-option modulation.
3. **Auxiliary independent targets & fixed-space cross-pathway transfer are null:** Forecasting `causal_diff_clr` (`R² = -0.1049`), `no_list_continuation` (`R² = -0.3697`), and fixed-space `FA <-> GDN` transfer (`R² = -0.0117` / `-0.0004`) from `p_ctx` influence all failed.
4. **Causal interventions at `p_ctx` (`40` held-out functional pairs, `100%` factual preservation on Q1 & Q2):**
   - **Primary `L47` 8-arm suite FAILED `F3`:** `aligned_dose_1.0` shifted behavioral log-odds by only `+0.0049 [-0.0021, +0.0133]` (`0.5%` of natural shift), `rubric_hit = 0.375` (identical to `norm_matched_random = 0.375` and `norm_matched_orthogonal = 0.375`), `aligned - random = +0.0009 [-0.0065, +0.0087]`, `ablate_shift` null (`+0.0032`), and `no_list_16pair` null (`+0.0174 [-0.0207, +0.0473]`).
   - **Secondary `L31` 4-arm suite showed a genuine but practically tiny directional effect:** Frozen discovery-only `L31` `p_ctx` prototypes steered downstream `L55` representations (`dst_l55_cos = +0.2194 [+0.1484, +0.2704]` vs random `-0.0025`, paired `+0.2219 [+0.1450, +0.2929]`) and behavioral direction (`signed_align_cos = +0.3591` vs `sign_reversed = -0.2313` vs `random = +0.0373`; `ablate_shift` attenuated `+0.1858 [+0.0356, +0.3337]`), with `100%` `fact_q1` preservation — **but magnitude was only `2.33%` of natural shift (`+0.0233 [+0.0116, +0.0372]`) and produced `0` practical rubric flips (`rubric_hit_diff = -0.025 [-0.075, 0.000]`)**.
5. **Recommendation:** Do **not** compile Qwen LMD-01 factors into native SC and do **not** scale to thousands of scenarios. Instead, proceed via the **independent native positive-control track** in [LMD02_BRIDGE_DESIGN.md](LMD02_BRIDGE_DESIGN.md) (seeded persistent field with local prospective-selection modulation vs. static scheduler & GRU).

---

## 2. Provenance, Parity & Resource Efficiency Profile

- **Clean Launch Commit:** `ea6f296a7ab096a13de958960dd76a0762ec88fd` (`git_dirty = false`)
- **Run ID:** `lmd01_pilot_20261205_061620`
- **Host & Model:** Apple M5 Pro (`18` cores, `64 GiB` RAM, `macOS-27.2.1-arm64`), cached `qwen3_5_27b_4bit` (`snapshot 45797d2985a12c55e6473686e9ea91b95e959553`, zero downloads/deletions, `B=1` strict, `mlx 0.32.4`, `mlx-lm 0.32.2`).
- **Budget & Memory:** **`25.30 min`** total wall (`14.48 min` Stage 1A + `10.40 min` Stage 1B + `0.80 s` vectorized discovery/200 cluster permutations), **`14.61 GB`** peak Metal (well inside `60 min` compute / `90 min` wall).
- **External Artifacts (outside Git, `/Users/olostan/sc_artifacts/EXP-0011/lmd01_pilot_20261205_061620/`):**
  - `lmd01_evidence.npz`: `3,819,602 B` (`13.3 KB/pair`), SHA-256 `84ece773d3d0d897fc7305264b633d5f97775d605bc80d3a910761499fb1870f` (reload-verified).
  - `stage1a_records.jsonl`: `288` per-pair checkpoint/fingerprint rows.
  - `discovery_selection_artifact.json`: frozen discovery-only selection saved before Stage 1B interventions.
  - `stage1b_interventions.jsonl`: `480` raw intervention rows, SHA-256 `77a4278efb848bc783564c0c8c8bb5cb9b9843a61e2109584912de919e4823ac`.
- **Unit Tests:** `7/7` passed (`0.41 s`), incl. cross-`PYTHONHASHSEED` determinism and locked-discovery positive control.

### Parity & Stage 1A Hard Gate Table

| Check | Measured | Status |
|---|---|---|
| `inline_full_seq_noop_max_abs` (inline FA+GDN capture vs native) | **`0.0`** | **PASS** |
| `sham_intervention_max_abs` | **`0.0`** | **PASS** |
| `last_only_vs_native_gemv_max_abs` (bfloat16 1-ULP GEMV/GEMM floor) | `0.0625` | **PASS** |
| `pctx_prefix_only_max_abs` (bfloat16 seq-length GEMM floor, `S=147` vs `p_ctx`) | `0.06257` | **PASS** |
| `prefix_invariance_max_abs` (`p_facts` across all `288` pairs $\times$ `8` layers) | **`0.0`** | **PASS** |
| `fact_q1_acc` / `fact_q2_acc` (`576` passes each, 2 independent invariant QAs) | **`1.0000`** / **`0.9983`** | **PASS** |
| `global_top1_in_options_rate` / `mean_options_vocab_mass` | **`1.0000`** / **`0.9972`** | **PASS** |
| Re-ordered option robustness (`24` held-out pairs) | `clr_cos = 0.8523`, `role_agree = 83.33%` | **PASS** |

### Performance Optimization Profile (PI Follow-up `#7433006707`)
- **Cached `W_o_jl` projection init:** `0.0215 s` once (eliminated per-condition 4-bit `o_proj` dequantization across `576` observational calls).
- **Single-pass inline FA+GDN capture + batched `mx.eval`:** `mean_obs_sec = 0.4074 s` (down from `0.4401 s` preflight despite capturing BOTH `p_ctx` & `p_probe` + raw `L31/L47` residuals + `span_jl`).
- **Split-isolated exact input cache:** `369` factual cache hits (`369/1152 = 32.0%` saved, effective `mean_fact_sec = 0.2398 s` vs `0.2992 s` preflight) + `27` obs hits (`396` total passes saved).
- **Vectorized fold SVD + Ridge + 200 cluster permutations:** **`0.80 s`** total for full nested discovery grid + all 5 split evaluations + 200 batched cluster permutations.

---

## 3. Stage 1B Observational Results (Locked Discovery $\to$ Unseen Splits)

Frozen discovery selection (`144` pairs, `24` independent situations across `4` domains): `pctx_influence` selected `rank=12, alpha=200` (discovery LODO `R² = 0.1676`), `pctx_controls` selected `rank=12, alpha=1` (`R² = 0.2153`), `pctx_residualized_influence` selected `rank=12, alpha=200` (`R² = 0.1044`).

### 3.1 Primary Held-Out 4-Domain Split (`96` pairs, `16` independent situations)

| Model (All Fit Strictly on Discovery Split) | Held-Out `R²` | Row Cosine | MSE | Notes |
|---|---:|---:|---:|---|
| `option_text_overlap` (lexical surface overlap) | **`+0.3589`** | `0.5837` | `1.8353` | Strongest single predictor |
| `pctx_static_jl` (static `resid_post` content at `p_ctx`) | **`+0.2657`** | `0.5470` | `2.1021` | Beats `pctx_influence` by `+0.2183` |
| `pctx_controls_combined` (len + norm + static + BoW + overlap) | **`+0.1903`** | `0.5107` | `2.3179` | Primary control baseline |
| `pctx_controls_plus_influence` (incremental test) | `+0.1362` | `0.4712` | `2.4726` | **$\Delta R^2 = -0.0540$ `[-0.2089, +0.0732]` (FAIL F1)** |
| `pctx_gdn_only_svd` | `+0.1058` | `0.4613` | `2.5596` | |
| `pctx_fa_only_svd` | `+0.0848` | `0.4449` | `2.6198` | |
| `pctx_influence_plus_sjl` | `+0.0684` | `0.4521` | `2.6668` | Explicit `span_jl` adds `+0.021` |
| `pctx_influence_svd` (`FA+GDN` at `p_ctx`) | `+0.0474` | `0.4415` | `2.7269` | Beats perm null (`-0.1071`, `p95=-0.0118`) only |
| `pctx_nuisance_norm` | `+0.0282` | `0.4334` | `2.7817` | `inf - norm = +0.0192 [-0.1803, +0.2234]` |
| `pctx_nuisance_len` / `lexical_bow_diff` | `-0.0297` / `-0.0517` | `0.407` / `0.411` | `2.95` / `3.01` | |
| *Secondary `pprobe_influence_svd` (post-option-list)* | *`+0.3334`* | *`0.5853`* | *`1.9081`* | *Post-decision leakage (vs `pprobe_ctrl +0.2212`)* |

- **Per-Domain Held-Out Breakdown (`pctx_controls` $\to$ `pctx_combined`, $\Delta R^2$):**
  - `community_event` (`n=24`): `+0.2865 -> +0.3510` (`+0.0645`)
  - `garden_animals` (`n=24`): `+0.2240 -> +0.1027` (`-0.1213`)
  - `maritime_outdoor` (`n=24`): `-0.0665 -> -0.1158` (`-0.0493`)
  - `medical_clinic_admin` (`n=24`): `+0.1322 -> -0.0264` (`-0.1586`)
  - **Domain-equal mean $\Delta R^2$:** **`-0.0662`** (`+0.1440 -> +0.0779`).
- **Grounded Rubric & Behavioral Separation:** Teacher grounded rubric accuracy rose from `33.33%` (`c_base`) to `67.71%` (`c_shift`); functional vs. lexical-nuisance JS divergence `0.2057` vs `0.0024` (abs diff `+0.2033`).

### 3.2 Crossed-Circumstance (`n=12`) & Paraphrase Robustness (`n=24` disc / `n=12` held-out)
- **`paraphrase_discovery` (`4` training-domain situations):** `controls +0.2626 -> combined +0.3855` (`+0.1230 [+0.0317, +0.2329]`).
- **`paraphrase_heldout` (`2` unseen-domain situations):** `controls +0.2108 -> combined +0.1128` (`-0.0980 [-0.1859, -0.0419]`; `static_jl +0.3212`). Confirms in-domain paraphrase transfer does **not** carry to unseen domains.
- **`crossed_eval` (`12` pairs across 8 domains):** Pooled `R²` negative for all models (`pctx_influence -0.1423`, `controls -0.1663`, `option_overlap -0.0376`; note per-domain $R^2$ is undefined on single-pair domains where `n_pairs=1`). Notably, Qwen's grounded rubric accuracy on `crossed_eval` was `66.67%` (down from `75.0%` base) and `noop_resolved_constraint` elicited `beh_js = 0.1810` (larger than functional crossed pairs `0.0639`), revealing that the teacher itself is partially distracted by already-resolved deadline cues.

---

## 4. Stage 1B Real Model-Space Causal Interventions (`p_ctx`, `40` Held-Out Functional Pairs)

| Layer & Arm | `signed_proj_frac` [95% CI] | `signed_align_cos` [95% CI] | `dst_l55_cos` [95% CI] | Rubric Hit | Fact Q1 / Q2 | Realized L2 |
|---|---:|---:|---:|---:|---:|---:|
| **L47 `sham_zero`** | `0.0000` | `0.0000` | `0.0000` | `0.400` | `1.00 / 1.00` | `0.00` |
| **L47 `aligned_0.5`** | `+0.0039 [-0.0034, +0.0122]` | `+0.0072` | `+0.0716 [+0.001, +0.129]` | `0.375` | `1.00 / 1.00` | `18.79` |
| **L47 `aligned_1.0`** | `+0.0049 [-0.0021, +0.0133]` | `+0.0480` | `+0.0608 [+0.025, +0.093]` | `0.375` | `1.00 / 1.00` | `37.57` |
| **L47 `aligned_1.5`** | `+0.0003 [-0.0063, +0.0061]` | `-0.0236` | `+0.1220 [+0.077, +0.159]` | `0.375` | `1.00 / 1.00` | `56.36` |
| **L47 `sign_reversed`** | `+0.0008 [-0.0032, +0.0046]` | `-0.0426` | `+0.0816 [+0.027, +0.125]` | `0.375` | `1.00 / 1.00` | `37.57` |
| **L47 `norm_rand`** | `+0.0040 [-0.0002, +0.0073]` | `+0.0397` | `+0.0423 [-0.018, +0.108]` | `0.375` | `1.00 / 1.00` | `37.57` |
| **L47 `norm_orth`** | `+0.0022 [-0.0042, +0.0107]` | `-0.0304` | `+0.0520 [+0.005, +0.092]` | `0.375` | `1.00 / 1.00` | `37.58` |
| **L47 `ablate_shift`** | `+0.0032 [-0.0017, +0.0072]` | `+0.0651` | `+0.0147 [-0.047, +0.072]` | `0.800` | `1.00 / 1.00` | `25.47` |
| **L31 `aligned_1.0`** | **`+0.0233 [+0.0116, +0.0372]`** | **`+0.3591 [+0.180, +0.524]`** | **`+0.2194 [+0.148, +0.270]`** | `0.350` | `1.00 / —` | `22.85` |
| **L31 `sign_reversed`** | **`-0.0106 [-0.0160, -0.0056]`** | **`-0.2313 [-0.368, -0.113]`** | `-0.0361 [-0.120, +0.047]` | `0.350` | `1.00 / —` | `22.85` |
| **L31 `norm_rand`** | `+0.0028 [+0.0003, +0.0052]` | `+0.0373 [-0.056, +0.145]` | `-0.0025 [-0.052, +0.065]` | `0.375` | `1.00 / —` | `22.85` |
| **L31 `ablate_shift`** | **`+0.0122 [+0.0021, +0.0237]`** | **`+0.1858 [+0.036, +0.334]`** | **`+0.1312 [+0.020, +0.244]`** | `0.800` | `1.00 / —` | `18.54` |

- **Primary `L47` paired contrasts:** `aligned - rand = +0.0009 [-0.0065, +0.0087]` (FAIL `F3`), `aligned - orth = +0.0026 [+0.0001, +0.0057]`, `aligned - sign_rev = +0.0040 [-0.0015, +0.0117]`.
- **Secondary `L31` paired contrasts:** `aligned - rand = +0.0205 [+0.0076, +0.0354]` (`dst_l55_cos_diff = +0.2219 [+0.1450, +0.2929]`), `aligned - sign_rev = +0.0339 [+0.0174, +0.0517]` — clean directional/pathway steering at mid-depth `p_ctx`, **but `2.3%` magnitude yields `0 pp` practical rubric improvement** (`rubric_hit_diff = -0.025 [-0.075, 0.000]`).
- **No-candidate-list causal probe (`L47`, `16` held-out pairs):** `aligned_1.0 = -0.0054 [-0.0436, +0.0529]` vs `norm_orth = -0.0228 [-0.0509, +0.0091]` (`diff = +0.0174 [-0.0207, +0.0473]`, null).

---

## 5. Limitations & Next Scientific Direction

- **Scope:** Single quantized model (`Qwen3.5-27B-4bit`), single-position `p_ctx` residual prototype interventions (multi-token context-span / head-gate interventions were not tested at `L31`), and linear SVD factorization.
- **Decision:** Both primary gates (`F1_obs` and `F3_causal`) **FAILED**. Per `SPEC.md` §5.4 and PI #6, we report a credible **negative / tiny-L31-exploratory** outcome, do **not** compile Qwen factors into native SC, and recommend advancing native SynapticContinuum via the **independent seeded persistent-field feasibility positive control** ([LMD02_BRIDGE_DESIGN.md](LMD02_BRIDGE_DESIGN.md)).

**READY FOR SCIENTIFIC REVIEW.**
