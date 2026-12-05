# EXP-0011 — LMD-01 Full Pilot Scientific Report (Audited Closeout)

**Status:** `READY_TO_MERGE_CLOSEOUT_SCOPED_NEGATIVE_L31_EXPLORATORY` — Bounded offline forensic audit completed (zero new teacher inference). Do **not** compile Qwen factors into native SC or scale to thousands.
**Linked Issue & PR:** [#35](https://github.com/olostan/SynapticContinuum/issues/35) · [PR #36](https://github.com/olostan/SynapticContinuum/pull/36) (PI Design Review `#7432905259`, Perf Follow-up `#7433006707`, Scientific Review `#7433842849`)
**Committed Compact Evidence:** [results/lmd01_full_pilot_summary.json](results/lmd01_full_pilot_summary.json), [results/lmd01_raw_audit.json](results/lmd01_raw_audit.json) (preflight preserved at [results/lmd01_preflight_summary.json](results/lmd01_preflight_summary.json))
**Independent Verification Disclosure:** No CI checks are registered on this repo and PI has not independently executed tests or inspected Mac-local raw files.

---

## 1. Executive Verdict & Causal Construct Correction

**Scoped negative on primary observational (`F1 = FAIL`) and `L47` prototype steering (`F3 = FAIL`) gates; small exploratory context-conditioned steering lead at mid-depth `L31` (`2.33%` mean signed projection fraction, no net practical rubric improvement).** This is a scoped negative for the tested linear observational-feature & residual-prototype methods, **not** a claim of universal absence of modulation in LLMs.

### Prominent Causal Construct Clarification (PI Review `#7433842849 §1`)
In `src/lmd01_discovery.py` (`fit_locked_discovery_and_evaluate`), the Stage 1B intervention vectors were **NOT** an unlabeled observational-influence-to-state map. Instead, the code performed SVD of raw discovery `p_ctx` residual differences `H_disc` (`c_shift - c_base`) and projected **circumstance-family mean residual vectors** onto the top-8 subspace `U_mod`, and `_run_layer_interventions` selected the donor prototype using each held-out pair's known circumstance family. Consequently:
- Stage 1B tested **discovery-derived, supervised-by-family residual prototypes**, **not** unlabeled latent modulation axes or causal validity of discovered FA/GDN influence coordinates.
- `ablate_shift` removed the absolute `U_mod` projection from `c_shift` (not specifically the `c_shift - c_base` delta) without a norm-matched ablation or rescue arm; it is scoped as **exploratory attenuation only**, not proof of necessity.
- `L31` lacked its own `sham_zero`, `norm_matched_orthogonal`, dose sweep, `fact_q2`, no-list probe, direct semantic-content patch, and unrelated-family control; it is preserved as a **small exploratory context-conditioned steering lead**, not content-independent modulation or practically useful inherited steering.

### Core Findings
1. **Primary Observational Gate (`F1 = FAIL`):** Across `96` held-out pairs (`16` independent situations across `4` fixed unseen domains) at prospective **`p_ctx` (before options)**, `option_text_overlap` (`R² = +0.3589`), `pctx_static_jl` (`R² = +0.2657`), and `pctx_controls_combined` (`R² = +0.1903`) all outperformed `pctx_influence_svd` (`R² = +0.0474`; paired `influence - static_jl = -0.2183 [-0.4469, -0.0482]`). Adding residualized `p_ctx` influence to controls degraded held-out `R²` (`+0.1362`, $\Delta R^2 = -0.0540$ `[-0.2089, +0.0732]`, domain-equal `-0.0662`).
2. **Post-option-list `p_probe` decoding:** `pprobe_influence_svd` reached `R² = +0.3334` (vs `pprobe_controls = +0.2212`), which is **consistent with** an answer-selection confound (not proof of an already-selected decision).
3. **Auxiliary & Cross-Pathway Forecasts:** `causal_diff_clr` (`-0.1049`), `no_list_continuation` (`-0.3697`, also affected by the BPE boundary defect below), fixed-space `FA <-> GDN` (`-0.0117` / `-0.0004`), and `paraphrase_heldout` (`-0.0980`) all failed.
4. **Causal Prototype Steering (`40` held-out functional pairs, `8` situation clusters):**
   - **`L47` 8-arm suite (`F3 = FAIL`):** `aligned_dose_1.0` mean signed projection fraction was `+0.0049 [-0.0021, +0.0133]` (`aligned - rand = +0.0009 [-0.0065, +0.0087]`), with `100%` preservation on `fact_q1` and `fact_q2` (simple binary QA probes only). Individual paired rubric transitions vs matched `L47 sham_zero`: `0` `incorrect -> correct`, `1` `correct -> incorrect` (`net = -1`) across all non-sham arms. `L47` no-list (`16` pairs, `2` domains only) was null (`+0.0174 [-0.0207, +0.0473]`) and does not test `L31`.
   - **`L31` 4-arm suite (Small Exploratory Lead):** `aligned_dose_1.0` yielded **`+0.0233 [+0.0116, +0.0372]`** mean signed projection fraction (i.e., `2.33%` of natural `delta_role_clr` projection, NOT behavioral accuracy) vs `norm_matched_random` `+0.0028 [+0.0003, +0.0052]` (paired `+0.0205 [+0.0076, +0.0354]`) and `sign_reversed` `-0.0106 [-0.0160, -0.0056]`, plus downstream `L55` cosine `+0.2194` vs random `-0.0025` (paired `+0.2219 [+0.1450, +0.2929]`), with `100%` `fact_q1` preservation (`fact_q2` not run on `L31`). Individual paired rubric transitions vs unperturbed Stage 1A `c_base`: `0` `incorrect -> correct`, `2` `correct -> incorrect` (`net = -2`, vs `rand` `0` / `1`, `net = -1`) — **no net practical rubric improvement**.

---

## 2. Offline Forensic Audit & Reproducibility Disclosures (`results/lmd01_raw_audit.json`)

Executed offline via `src/lmd01_audit.py` with **zero model loading / zero teacher inference**:

### Host-Local Artifact Inventory (`/Users/olostan/sc_artifacts/EXP-0011/lmd01_pilot_20261205_061620/`)

| File | Bytes | SHA-256 | Verification |
|---|---:|---|---|
| `lmd01_evidence.npz` | `3,819,602` | `84ece773d3d0d897fc7305264b633d5f97775d605bc80d3a910761499fb1870f` | Matches summary, `288` canonical IDs & `dataset_sha256` exact, all arrays finite |
| `lmd01_evidence_meta.json` | `103,476` | `e3cde43a902bf584f44e6e0280a976e5de81afcdf621c358fa3363e1925d6db2` | Exact schema v2 & split hashes |
| `stage1a_records.jsonl` | `171,905` | `a5ccfac4eae264e99c7c2e57453e37c94da0eb4769d60f8ff81d86aebe09c06d` | `288/288` exact coverage, `max_prefix_abs = 0.0` |
| `discovery_selection_artifact.json` | `490` | `4a75c32cb4f5fa6b100567498c6282318c324569e132f6cb6eed050fd7eac2b3` | Hyperparameters only (written after held-out observational eval, before interventions) |
| `stage1b_interventions.jsonl` | `180,329` | `77a4278efb848bc783564c0c8c8bb5cb9b9843a61e2109584912de919e4823ac` | `480/480` unique `(layer, arm, scenario_id)` rows; `0.0` diff on recomputed `L47`/`L31` paired means |

### Explicit Non-Persisted Artifact & Scoring Disclosures
1. **Non-reconstructable intervention vectors:** Raw `L31`/`L47` `p_ctx` residual differences `H_disc`, orthonormal `U_mod`, and family prototypes existed only in memory during the run and were **not** serialized in `lmd01_evidence.npz` or `discovery_selection_artifact.json`. Nor were full per-condition activations/probabilities or the `64` no-list intervention arm rows persisted. Future artifact contracts must serialize actual directions, bases, normalizers, predictor weights, per-condition scores, and no-list rows.
2. **Factual-query intervention prefix check (`40/40` PASS):** Offline tokenizer verification confirmed exact token-ID prefix identity up to `p_ctx` for `40/40` intervened pairs across all four factual prompts (`q1_base`, `q1_shift`, `q2_base`, `q2_shift`).
3. **No-list BPE prefix boundary defect (`648/648` mismatch):** Offline tokenizer check revealed that `no_list_prefix` ended with a trailing space (`"Next, the person decides to "`), causing Qwen3.5's BPE tokenizer to merge the trailing space with the first continuation token on `648/648` (`100%`) prefix+continuation pairs; `len(prefix_ids)` therefore skipped the first merged token in `score_continuations_no_list`. All secondary no-list numbers should be treated as boundary-affected and exploratory only.
4. **No-list 16-pair intervention subset (`iv_pairs[:16]`) domain imbalance:** Covered only `2` of `4` held-out domains (`community_event: 10`, `garden_animals: 6`; `0` in `maritime_outdoor` and `medical_clinic_admin`) across `4` situation clusters (`ce_banner_and_cashbox: 5`, `ce_chairs_and_mic: 5`, `ga_compost_and_cover: 5`, `ga_hedge_and_coop: 1`).
5. **Exact paired individual rubric transitions (`40` held-out pairs):**
   - `L47 sham_zero` matched Stage 1A unperturbed `c_base` on `40/40` pairs (`16` correct, `24` incorrect).
   - Every non-sham `L47` arm (`aligned_0.5/1.0/1.5`, `rand`, `orth`, `sign_rev`): `0` `incorrect -> correct`, `1` `correct -> incorrect` (`net = -1`).
   - `L31 aligned_dose_1.0` & `sign_reversed` (vs Stage 1A unperturbed `c_base`): `0` `incorrect -> correct`, `2` `correct -> incorrect` (`net = -2`); `L31 norm_matched_random`: `0` `incorrect -> correct`, `1` `correct -> incorrect` (`net = -1`).
   - `L47` & `L31` `ablate_shift` (vs Stage 1A unperturbed `c_shift`): `0` `correct -> incorrect`, `0` `incorrect -> correct` (`32` stay correct, `8` stay incorrect).

---

## 3. Protocol, Statistical & Operational Scope Disclosures (PI Review §§3–4)

- **Retrospective Manifest:** Clean launch commit `ea6f296` executed the 288-pair runner while `manifest.yaml` still reflected the 180-pair preflight (`full_pilot_authorized: false`); the updated `manifest.yaml` is retrospective to the executed `ea6f296` run.
- **Discovery & Statistical Caveats:** Hyperparameter selection used LODO within discovery (not nested outer CV); BoW vocabulary was fit on all discovery text prior to LODO (zero held-out leakage, but fold vocabularies were not fold-independent); residualized search predicted `Y` while the final incremental model fit `Y - pred_ctrl` using in-sample `pred_ctrl[disc]`; `discovery_selection_artifact.json` was written after held-out observational evaluation inside the same script (before Stage 1B interventions), so it is not a persisted pre-holdout lock.
- **`crossed_eval` Singleton-Domain Correction:** In the original `lmd01_full_pilot_summary.json` (preserved untouched for provenance), `4` of `8` domains in `crossed_eval` had `n_pairs = 1` (zero target variance), producing `-1e12` per-domain `R²` and corrupting `domain_equal_mean_r2`. `lmd01_raw_audit.json` records corrected pooled `crossed_eval` MSE/R² (`pctx_influence -0.1423`, `controls -0.1663`, `option_overlap -0.0376`) with singleton domains marked `undefined_singleton_zero_variance` and `domain_equal_mean_r2 = null`, and `src/lmd01_discovery.py` now guards singleton/zero-variance domains for future runs.
- **Parity & Tolerance Reconciliation:** Original `SPEC.md` listed `FA rel_l2 < 1e-4` and `abs_token_len_diff <= 4`; actual measured values were 4-bit FA `rel_l2 = 1.64e-3 / 1.66e-3` (preflight), `abs_token_len_diff_max = 10` (`mean = 3.212`), `inline_full_seq_noop = 0.0`, `sham = 0.0`, and `pctx_prefix_only = 0.06257` (checked on the first prompt only, bfloat16 GEMM-length floor).
- **Operational Scope:** Watchdog checks elapsed time between scenarios (`58 min` compute / `85 min` wall, not a hard async process kill); `stage1a_records.jsonl` stores compact scalar checkpoints (not resumable full features); `396` avoided passes (`369` fact + `27` obs) are exact split-isolated input cache hits (no prefix KV/GDN cache reuse); preflight vs full-pilot per-pass timings are not a matched equal-work speedup claim because instrumentation differed.

---

## 4. Next Research Direction (After Merge)

Preserve the `L31` exploratory directional lead in Issue #35, stop further Qwen static/prototype extraction campaigns for now, and proceed to **LMD-02 Track 1 (independent meaningful native seeded persistent-field feasibility in C++20)** — decoupled from Qwen extraction, with an independently verified small knowledge seed, asynchronous concurrent activities, unfinished intentions, blockers, anticipated consequences, partial sensory apertures, and comparisons against strong rule-scheduler and GRU baselines.

**READY TO MERGE.**
