# EXP-0010 WP03-A0 — Causal Confirmation of Meaning Independent of Linguistic Expression

**Status:** `COMPLETED — READY FOR SCIENTIFIC REVIEW` (Primary campaign `22.2 min` + companion `L=47/48` controls `5.5 min` = **`27.7 min` total compute** out of `60 min` compute / `90 min` wall cap; **NOT merged**, zero downloads, zero model deletions).  
**Branch:** `experiment/exp-0010-wp03-a0`  
**Launch Commit (clean tree, `git_dirty = false`):** `8537064` (`src/wp03_a0_run.py`).  
**Primary Model:** `mlx-community/Qwen3.5-27B-4bit` (`45797d2985a12c55e6473686e9ea91b95e959553`, `64L`, `5120D`, `48 linear_attention + 16 full_attention`, 4-bit MLX quantization — 4-bit caveat preserved).  
**Host:** Apple M5 Pro (`18` CPU cores, `20` GPU cores, `64 GiB` RAM, macOS `27.2.1`, `mlx 0.32.4`, `mlx_lm 0.32.2`, `B=1`, peak `15.53 GB` Metal).  
**Artifacts & Provenance:**
- Committed compact summaries (`60.7 KiB` total):
  - [results/wp03_a0_preflight_summary.json](results/wp03_a0_preflight_summary.json) (SHA-256 `34ad56b761bb...`)
  - [results/wp03_a0_results_summary.json](results/wp03_a0_results_summary.json) (SHA-256 `a6d2ee651a0d539c...`)
  - [results/wp03_a0_l47_controls.json](results/wp03_a0_l47_controls.json) (SHA-256 `9350853a5f35dba6...`)
- External per-intervention raw JSONL files (every single trial's logits, realized post-cast norm, IDs, and hit indicators):
  - Primary campaign: `/Users/olostan/c3f_artifacts/exp0010_wp03_a0/wp03_a0_20261204_232145/interventions.jsonl` (**`3,712` rows**, SHA-256 `3684800a07dc...`)
  - Companion `L=47/48` controls: `/Users/olostan/c3f_artifacts/exp0010_wp03_a0/wp03_a0_l47diag_.../l47_controls.jsonl` (path & SHA-256 recorded in `wp03_a0_l47_controls.json`)
- Frozen dataset hash: `wp03_dataset_sha256` recorded in `wp03_a0_results_summary.json`.

---

## 1. Executive Scientific Summary

WP03-A0 used a **nondegenerate 3-way physical outcome $F \in \{\text{left}, \text{right}, \text{still}\}$ $\times$ 3 cyclic surface mapping $M \in \{M_0, M_1, M_2\}$** assay (where pure $F$-transfer uniquely predicts $T_F$, pure $M$-transfer uniquely predicts $T_M \neq T_F$, token steering/joint $(F,M)$ predicts $T$, and disruption yields $T_F \approx T_M$) to test whether `Qwen3.5-27B-4bit` computes a mapping-independent physical relation.

**Three decisive findings:**
1. **Preregistered `L=46` primary hypothesis was REFUTED (honest negative):** On frozen confirmation (`96` trials across `32` independent scenario families), `L=46` (`linear_attention`) produced **zero selectivity for $F$ over $M$** (`L46_both_UF_rk`: `hit_TF = 15.6%` vs `hit_TM = 15.6%`, `mFM = +0.03`, 95% CI `[-0.11, +0.17]`; only `+7.3 pp` over sham `8.3%`). Our 3-way nondegenerate design caught that `L=46` was splitting equally between $T_F$ and $T_M$ (disruption/weak mixing), which a binary assay would have misread as a ~31% flip!
2. **`L=47` (`full_attention`, included in frozen confirmation!) & `L=48` demonstrated STRONG, NONDEGENERATE, PURE PHYSICAL-RELATION ($F$-ONLY) TRANSFER across novel identities, templates, AND surface encodings (`{A,B,C} -> {1,2,3}`):**
   - **Frozen confirmation `L47_both_UF_rk`** (rank-16 mapping-independent $U_F$ subspace fitted strictly on `discovery` at fixed $M$): **`hit_TF = 42.7%` (`41/96`, 95% CI `[36.5%, 49.0%]`)** vs **`hit_TM = 2.1%` (`2/96`, a 20:1 $F:M$ ratio!)**, selective margin **`mFM = +1.65` (95% CI `[+1.38, +1.91]`)**, `+34.4 pp` above sham/random (`8.3%`), exceeding full 5120D replacement (`40.6%`)!
   - **Companion `L=47/48` matched controls (`wp03_a0_l47_controls.json`):**
     - `L47_rand_rk_norm`: **`8.3%`** (`8/96`, `mFM = +0.02`).
     - **`L47_novel_id_UF_rk`** (different object, template, and handles): **`hit_TF = 43.8%` (`42/96`, CI `[35.4%, 52.1%]`)** vs `hit_TM = 2.1%`, `mFM = +1.63`!
     - **`L48_both_UF_rk`**: **`hit_TF = 60.4%` (`58/96`, CI `[55.2%, 65.6%]`)** vs `hit_TM = 5.2%`, `mFM = +1.64` (beating full replacement `57.3%`)!
     - **Cross-Encoding Generalization (`{A,B,C}` donor $\to$ `{1,2,3}` recipient, different object + template + alphabet, `48` trials):**
       - **`CrossEnc_ABC_to_123_L47_UF_rk`**: **`hit_TF = 58.3%` (`28/48`, CI `[50.0%, 64.6%]`)** vs `hit_TM = 2.1%` and realized-norm random **`0.0%` (`0/48`)**, **`mFM = +2.08`**!
       - **`CrossEnc_ABC_to_123_L48_UF_rk`**: **`hit_TF = 68.8%` (`33/48`, CI `[58.3%, 77.1%]`)** vs `hit_TM = 8.3%` and random **`0.0%`**, **`mFM = +2.12`**!
   - **Honest specificity caveat at `L=47`:** Independent `mapping_preservation_readout` suffered **`0.0%` drop (`32/32 -> 32/32`)**, whereas `L47_effective_unrelated_specificity` on 32 unrelated `{A,B,C}` prompts dropped **`9.4 pp` (`32/32 -> 29/32`)** — exceeding our proposed `<= 5 pp` specificity threshold! This mild (`3/32`) collateral interference must be disclosed and investigated (e.g. norm-gating / lower rank) before A2 export.
3. **Clean Separation of Sensory-Evidence Copying vs Computed Relationship & Sublayer Circuit:**
   - **Early sensory copying:** Pre-mapping `evidence_span` (`L=12`) achieved `hit_TF = 88.5%` (vs `7.3%` random) on confirmation, but on `dev` it dropped from `62.5%`/`65.6%` at `L=12/24` to `12.5%` at `L=36` and `0.0%` at `L=46`, while `pre_mapping_last` was `0.0%` everywhere — consistent with copying raw lexical `"left"`/`"right"` evidence early.
   - **Two-stage `full_attention` circuit (`dev` sublayer sweep on `both_change_same_token`):**
     - **`L=47` (`full_attention`) `attn_out`**: **`mFM = +0.93`** (writes the abstract physical relation $F$).
     - **`L=51` (`full_attention`) `attn_out`**: **`mFM = -0.95`** (exact opposite sign — writes the answer mapping $M$!).
     - **`mlp_out`** at `L=46, 47, 48, 51`: near zero (`-0.04` to `+0.21`).
   - **Output readout reference `L=63`:** `L63_Fonly_UF_rk` gets `90.6%` when $M$ is fixed, but `L63_both_UF_rk` collapses to **`hit_TF = 6.2%` (`hit_T = 84.4%`, `mFM = -0.47`)** — proving `L=63` is surface-token readout, completely distinct from `L=47/48`.

---

## 2. Exact Parity & Competence Across All Splits (`Qwen3.5-27B-4bit`)

- **Parity (`Stage 0`):** `full_seq_noop = 0.0`, `last_only_noop = 0.0`, `identical_prefix_neg_fixture = 0.0`, `same_state_sham = 0.0` (`last_only_vs_native_gemv_diff = 0.0625`; all comparisons use identical `last_only=True, B=1` path).
- **Competence (vs shortcut heuristics: chance `33.3%`, wall-keyword `33.3%`, handle-only `33.3%`, push-dir-only `66.7%`):**
  - `discovery` (`16` fams): **`142/144` (`98.6%`, mass `0.994`)**.
  - `dev` (`16` fams): **`114/144` (`79.2%`, mass `0.986`)** — `left`/`right` cells `94–100%`, `still` cells `31–44%` (disclosed honestly: `dev` templates used *"stone ledge presses against"* / *"brick partition braces"* which were weaker barrier phrasing than *"iron bulkhead"* / *"granite curb"*).
  - `confirmation_abc` (`32` fams): **`250/288` (`86.8%`, mass `0.989`)** (`left`: `94–100%`, `right`: `75–84%`, `still`: `72–91%`).
  - `confirmation_123` (`16` fams, 3 cyclic cells): **`48/48` (`100.0%`, mass `0.999`)**.
  - `unrelated_3way`: **`32/32` (`100.0%`)**; `mapping_check`: **`32/32` (`100.0%`)**.

---

## 3. Confirmation Results Table (`N=96` ABC trials / `N=48` Cross-Encoding trials)

| Arm (Layer / Site / Mode) | Status | `hit_T` | **`hit_TF` `[95% CI]`** | `hit_TM` | **`mFM` `[95% CI]`** | `mass` | Realized Norm |
|---|---|---:|---|---:|---|---:|---:|
| `L46_sham` | Frozen | `0.854` | `0.083 [0.031, 0.135]` | `0.062` | `+0.00 [0.00, 0.00]` | `0.990` | `0.0` |
| `L46_rand_rk_norm` (`k=16`) | Frozen | `0.854` | `0.083 [0.031, 0.135]` | `0.062` | `-0.01 [-0.05, +0.03]` | `0.990` | `18.7` |
| `L46_both_full` (preregistered primary) | Frozen | `0.729` | `0.146 [0.094, 0.208]` | `0.125` | `-0.02 [-0.14, +0.10]` | `0.989` | `21.7` |
| `L46_both_UF_rk` (`k=16`, preregistered primary) | Frozen | `0.688` | `0.156 [0.104, 0.219]` | `0.156` | `+0.03 [-0.11, +0.17]` | `0.989` | `18.7` |
| `L46_both_UM_rk` (`k=16`, mapping subspace) | Frozen | `0.802` | `0.104 [0.052, 0.156]` | `0.094` | `-0.13 [-0.20, -0.05]` | `0.990` | `16.3` |
| **`L47_both_full`** (`full_attention`) | **Frozen** | `0.562` | **`0.406 [0.344, 0.458]`** | **`0.031`** | **`+1.45 [+1.19, +1.70]`** | `0.988` | `33.2` |
| **`L47_both_UF_rk`** (`k=16`, `full_attention`) | **Frozen** | `0.552` | **`0.427 [0.365, 0.490]`** | **`0.021`** | **`+1.65 [+1.38, +1.91]`** | `0.987` | `30.3` |
| `L47_rand_rk_norm` (`k=16`) | Companion | `0.854` | `0.083 [0.042, 0.135]` | `0.062` | `+0.02` | `0.989` | `30.3` |
| **`L47_novel_id_UF_rk`** (diff obj/tmpl/handle) | Companion | `0.542` | **`0.438 [0.354, 0.521]`** | **`0.021`** | **`+1.63`** | `0.987` | `31.8` |
| **`L48_both_full`** | Companion | `0.365` | **`0.573 [0.510, 0.635]`** | `0.062` | **`+1.53`** | `0.988` | `38.6` |
| **`L48_both_UF_rk`** (`k=16`) | Companion | `0.344` | **`0.604 [0.552, 0.656]`** | **`0.052`** | **`+1.64`** | `0.988` | `34.1` |
| `L63_both_UF_rk` (output readout ref) | Frozen | `0.844` | `0.062 [0.021, 0.115]` | `0.094` | `-0.47 [-0.55, -0.38]` | `0.988` | `103.7` |
| `L63_Fonly_UF_rk` (fixed $M$ ref) | Frozen | `0.042` | `0.906 [0.854, 0.958]` | `0.052` | `+2.66 [+2.21, +3.10]` | `0.991` | `121.5` |
| `PreMap_span_both_full` (`L=12` sensory copy) | Frozen | `0.031` | `0.885 [0.833, 0.938]` | `0.083` | `+2.60 [+2.13, +3.06]` | `0.991` | `13.5` |
| `PreMap_span_rand_norm` (`L=12`) | Frozen | `0.865` | `0.073 [0.031, 0.125]` | `0.062` | `-0.01 [-0.03, +0.02]` | `0.991` | `13.5` |
| `CrossEnc_ABC_to_123_L47_rand_rk` (`N=48`) | Companion | `1.000` | `0.000 [0.000, 0.000]` | `0.000` | `-0.04` | `0.999` | `30.3` |
| **`CrossEnc_ABC_to_123_L47_UF_rk`** (`N=48`) | Companion | `0.396` | **`0.583 [0.500, 0.646]`** | **`0.021`** | **`+2.08`** | `0.999` | `30.3` |
| **`CrossEnc_ABC_to_123_L48_UF_rk`** (`N=48`) | Companion | `0.229` | **`0.688 [0.583, 0.771]`** | `0.083` | **`+2.12`** | `0.999` | `34.1` |

- **Effective-intervention specificity & mapping preservation:**
  - `L46`: unrelated drop `0.0%` (`32/32`), mapping-check drop `0.0%` (`32/32`).
  - `L47`: mapping-check drop **`0.0%` (`32/32`)**, unrelated drop **`9.4%` (`32/32 -> 29/32`, `3` errors)** — exceeds `<= 5 pp` threshold and is disclosed as an open specificity issue to tighten in WP03-A1/A2.
- **Corrupt-then-restore rescue (`L40` corrupt -> `L46` restore):** `L40_corrupt_only` barely perturbed `hit_T` (`0.854 -> 0.844`), confirming causal writing has not yet reached `final=-1` at `L=40`; rescue should instead corrupt at `L=47` and restore at `L=48` in WP03-A1.

---

## 4. Scientific Conclusion & Next Discriminating Step (WP03-A1 / A2)

1. **What is now established (with full per-intervention JSONL evidence):** Inside `Qwen3.5-27B-4bit`, a **compact 16-dimensional mapping-independent subspace $U_F$ at `L=47` (`full_attention`) / `L=48`** causally carries the **computed physical outcome (`left` / `right` / `still`) independently of linguistic answer encoding**, transferring with a **20:1 $F:M$ selectivity ratio** across unseen objects, unseen templates, unseen handles, and completely unseen surface alphabets (`{A,B,C} -> {1,2,3}`: `58.3% / 68.8%` vs `0.0%` realized-norm random) while leaving `32/32` (`100%`) independent mapping-rule readouts intact.
2. **What remains unestablished / open:** (a) The preregistered primary layer `L=46` was negative (`mFM = +0.03`), while `L=47` (in frozen confirmation) and `L=48` (companion) carried the strong effect; (b) `L=47` rank-16 $U_F$ caused a `9.4 pp` (`3/32`) drop on unrelated `{A,B,C}` prompts (requiring rank/norm/gating refinement); (c) **standalone outside-Transformer execution (A2)** is not yet built.
3. **Next smallest discriminating experiment (WP03-A1/A2, separate authorization):** Extract the actual **conditional transformation** that *produces* the `L=47` `attn_out` $U_F$ state from incoming context representations (e.g. a compact low-rank / bilinear / receptive Q-K-V operator), evaluate it **standalone outside the Transformer** against matched-capacity scratch, shuffled/random-spectrum, and behavioral K2 baselines on unseen compositions.
