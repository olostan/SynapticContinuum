# EXP-0010 WP01-A — Mechanistic Instrumentation & Causal Mechanism Report

**Status:** `COMPLETED — ACCEPTED AS MIXED/NEGATIVE PRIMARY RESULT + PROMISING UNCONFIRMED EXPLORATORY LEAD (READY TO MERGE)`  
**Compute Used:** `20.2 min` (`1212.4 s`) primary campaign + `2.6 min` (`156.7 s`) exploratory post-hoc mid-layer diagnostic = **`22.8 min` total** (within `90 min` compute / `2 h` wall cap; zero downloads, zero model deletions).  
**Branch:** `experiment/exp-0010-wp01-a` (retains the EXP-0010 charter from `03509a6`, superseding draft PR #29 upon merge).  
**Commit Provenance:**
- Primary A1 launch commit (clean tree, `git_dirty = false`): `523c7be` (`wp01_a_run.py`).
- Exploratory post-hoc diagnostic (`wp01_a_midlayer_diag.py`) & initial results commit: `5ad86e1`.
- Narrow scientific/documentation closeout: this commit (no experiment re-run).

**Host & Environment:** Apple M5 Pro (`18` CPU cores, `20` GPU cores, `64 GiB` unified memory, macOS `27.2.1`, Python `3.11.15`, `mlx 0.32.4`, `mlx_lm 0.32.2`, `transformers 5.21.0`, `numpy 2.4.6`).  
**Artifacts & Provenance:**
- Committed compact summaries:
  - [results/a0_verification_summary.json](results/a0_verification_summary.json) (`8.8 KiB`, SHA-256 `55c903a4e848f6b8...`)
  - [results/wp01_a_results_summary.json](results/wp01_a_results_summary.json) (`135 KiB`, SHA-256 `e2467563473f295a9e1659ab1cefae8f4826ff25ce40563efedc4e6f70cb0460`)
  - [results/wp01_a_midlayer_diag.json](results/wp01_a_midlayer_diag.json) (`7.7 KiB`, SHA-256 `1896ac9e16f0d5a0e6e3f7022215223e6a9b0816522fc7924b9718aa4c738709`)
- External host-local artifact: `/Users/olostan/c3f_artifacts/exp0010_wp01_a/wp01_a_20261204_191431/qwen3_5_27b_4bit_a1_full.json` (`184,450 B`, SHA-256 `0e3d14a70e616b22acf3517e17a9f9de7980ce91d8e8e5dc78fe2a2c789a683f`). **Granularity disclosure:** this external JSON stores the full aggregate `model_result` including per-layer `probes_dev` curves, *not* raw per-patch `(pair_id, base_ld, patched_ld)` rows. Future work packages (WP03-A0) will persist per-patch rows so paired differences vs controls can be recomputed directly.
- Frozen dataset SHA-256s (verified directly from `wp01_a_results_summary.json`):
  - `v1_dataset_sha256 = ca386b58fec48b1680b28bed3336ba3d249468ca3c32e4e29282c04e172eab7b`
  - `v2_dataset_sha256 = 5227d6f0c11633aa8657f9aa33636dfd4fb140c8f0cf9970f195f7aa022b33d4`
- Weight hash scope disclosure: `weights_index_sha256` hashes `model.safetensors.index.json` (`9B`/`27B`) or the first 64 KiB header of `model.safetensors` (`header64k:...` for `0.6B`), not full multi-GB safetensors payloads.

---

## 1. Overall Verdict & Hypothesis Ledger

**Primary WP01-A Verdict:** **Mixed / negative on the primary preregistered A1 gate** (upstream single-token `push_end` patching failed, `L=63` patching captures low-rank surface-token readout rather than abstract relational computation, and effective-intervention specificity on unrelated prompts was not established due to a code-level control limitation), **paired with a promising but unconfirmed exploratory post-hoc lead at `L=46`** (`11/24` cross-mapping flips across `12` pairs).

| Claim / Question | Status | Exact Quantitative Evidence (`Qwen3.5-27B-4bit`, unless noted) | Scoped Interpretation & Limitations |
|---|---|---|---|
| **A0 Parity & Instrumentation** | **PASS** | Full-sequence native no-op parity: **`0.00e+00`** (`0.6B`, `9B`, `27B`). Same-path `last_only=True` no-op parity & prefix-identity negative fixture: **`0.00e+00`**. Last-only GEMV vs native full-seq GEMM mismatch (logged in A0): `6.25e-02` (`0.6B`/`9B`), `1.25e-01` (`27B`). `10/10` unit tests pass. | All A1 baseline and intervention comparisons use the identical `last_only=True`, `B=1` path; native full-seq parity is exact (`0.00e+00`) when full sequence is returned. |
| **Teacher Competence (Anti-Shortcut)** | **PASS on `27B`; FAIL gate on `0.6B` & `9B`** | `dev` acc: `0.6B = 75/128` (`58.6%`), `9B = 102/128` (`79.7%`: `ts=46/64`, `cf=56/64`), **`27B = 60/64`** (`93.8%`, 32-pair subset: `ts=28/32`, `cf=32/32`). `27B` held-out: v1 `conf = 28/32` (`ts`), `31/32` (`cf`), `32/32` (`comp`); v2 `factorial_2x2 = 63/64` (`98.4%` vs `75%` heuristics), `reversed_constraint = 24/24` tested items (`100%` from 12 pairs vs `50%`), `answer_remap = 24/24` tested items (`100%` from 12 pairs), `indirect_role = 17/24` tested items (`70.8%` from 12 pairs vs `50%`), multi-token spot-check `11/12` (`91.7%`). | `27B` solves context-dependent push affordance well above naive target-name and keyword heuristics. `0.6B` and `9B` are preserved honestly as below-gate comparators. |
| **Early Probe vs Single-Site Patch Dissociation** | **OBSERVED (Scoped)** | Linear probes on `dev` reach `100.0%` acc / `1.000` AUROC at `L=1` (`cf`) & `L=12` (`ts`) at `push_end`, and `L=27–29` at `final`, yet single-token patching at `L=0..32` yields `0/32` flips (`dLD ≈ 0.0`). On `dev` at `L=63`, `probe_dir_1d_patch` flips `0.0% / 12.5%` while `probe_orthogonal_patch` (*dev diagnostic only*) flips `75.0% / 87.5%`. | Shows single-token/single-site replacement at those sites (and 1D probe direction at `L=63`) is insufficient for causal flipping. Does **not** prove early information is unnecessary or prove distributed upstream storage. |
| **Upstream Single-Token (`push_end`) Localization** | **NEGATIVE (Frozen)** | Locked `L=30 push_end` on held-out `confirmation`: **`0/32` flips** (`dLD = +0.19` ts, `+0.25` cf; `rec = 0.040 / 0.033`). | Negative result for single-token compression at the period before the question. |
| **Final-Layer (`L=63`) Readout Patching** | **PARTIAL / READOUT ONLY (Frozen)** | Locked `L=63` full patch (`24/32` ts, `28/32` cf; `rec = 1.000` by construction of direct final-residual replacement) and rank-1/2 SVD patch (**`25/32` ts, `29/32` cf**) strongly exceed norm-matched full-delta random (`1/32`, `0/32`) and random layer `L=31` (`0/32`, `0/32`). `answer_remap` cross-mapping flip at `L=63` is `0/24` (expected by construction for direct final-residual replacement). | Meaningful result is **low-rank (rank-1/2) readout transfer** at `L=63`, **not** discovery of upstream relational computation. Preregistered specificity gate not passed (see §3 deviations). |
| **Pre-Output Zone (`L=46`) & `L=47/51` Sublayers** | **UNCONFIRMED EXPLORATORY LEAD (Post-Hoc)** | Post-hoc `answer_remap` sweep across sampled layers `L ∈ {36, 40, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62}` at `final=-1` (`12` pairs $\times$ 2 dirs = `24` non-independent interventions): **`11/24` (`45.8%`) flips at `L=46` (`+2.32` shift toward `alt`)**, `0/24` on sampled `L=48..62` (`L=47` not sampled). Separate `v1` `dev` sublayer sweep (`8` pairs = `16` patches): `full_attention` `attn_out` at `L=47` (`+0.82/+1.20` dLD) and `L=51` (`+1.22/+1.27` dLD) exceeds `linear_attention` and `mlp_out`. | **Crucial caveat:** `answer_remap` changes *both* physical affordance $F$ and mapping $M$ while holding surface token fixed; flipping at `L=46` could reflect transfer of $F$, transfer of $M$, or joint-state disruption. `L=46` is a candidate pre-output context/relational-sensitive zone requiring orthogonal $2 \times 2$ $(F \times M)$ confirmation in WP03-A0. |

---

## 2. Model Competence & Anti-Shortcut Verification (Exact Denominators)

| Model (`wall_s`, `peak_GB`) | Native Full-Seq No-Op / Same-Path Last-Only / Prefix-Neg | `dev` Competence (`ts`, `cf`, overall, mass) | Gate (`>=0.80`) | `v1` Held-Out `ts` / `cf` / `comp` (subset `N`) | `v2` Held-Out `fac_2x2` / `rev_c` / `ind_role` / `remap` (tested items) |
|---|---:|---|---:|---|---|
| `qwen3_0.6b` (`12.0s`, `1.34 GB`) | `0.0 / 0.0 / 0.0` *(last-only vs native: `6.25e-02`)* | `33/64`, `42/64` (**`75/128` = `58.6%`**, `0.988`) | **FAIL** | — *(below-gate comparator)* | — |
| `qwen3_5_9b_4bit` (`135.7s`, `5.47 GB`) | `0.0 / 0.0 / 0.0` *(last-only vs native: `6.25e-02`)* | `46/64`, `56/64` (**`102/128` = `79.7%`**, `0.824`) | **FAIL** | — *(below-gate comparator)* | — |
| `qwen3_5_27b_4bit` (`1064.5s`, `15.56 GB`) | `0.0 / 0.0 / 0.0` *(last-only vs native: `1.25e-01`)* | `28/32`, `32/32` (**`60/64` = `93.8%`**, `0.973`) | **PASS** | `28/32` (`87.5%`) / `31/32` (`96.9%`) / `32/32` (`100%`) | `63/64` (`98.4%`) / `24/24` (`100%`) / `17/24` (`70.8%`) / `24/24` (`100%`) |

*Note on `27B` subsetting:* Per `wp01_a_run.py`, `27B` ran on documented matched subsets (`64` discovery pairs, `32` dev pairs = `64` items, `48` v1 confirmation pairs = `16` each of `ts`/`cf`/`comp` = `32` items/factor, and `12` pairs = `24` tested items each for v2 `indirect_role`, `reversed_constraint`, and `answer_remap`, plus all `64` items of `factorial_2x2`).

---

## 3. Frozen Held-Out Confirmation Controls (`Qwen3.5-27B-4bit`) & Methodological Disclosures

*Metric note:* `Rec*` below is **normalized recovery toward the matched counterfactual donor** ($\text{LD}_{\text{matched\_donor}} - \text{LD}_{\text{base}}$), which for `cross_pair_same_relation`, `same_answer_diff_mechanism`, `mismatched_unrelated_donor`, `zero_ablation`, and `norm_matched_random` is the matched counterfactual denominator rather than the actual patched donor's LD. All `valid_denom` counts equal `n_trials` (`32/32`, or `16/16` for `same_answer_diff_mechanism`).

| Control / Intervention | `ts @ L=30 push_end` (flips / `dLD` / `Rec*`) | `ts @ L=63 final` (flips `[95% CI]` / `dLD` / `Rec*`) | `cf @ L=30 push_end` (flips / `dLD` / `Rec*`) | `cf @ L=63 final` (flips `[95% CI]` / `dLD` / `Rec*`) |
|---|---|---|---|---|
| `matched_full_patch` (`N=32`) | `0/32` / `+0.19` / `0.040` | `24/32` (`0.750` `[0.55, 1.00]`) / `+4.98` / `1.000` | `0/32` / `+0.25` / `0.033` | `28/32` (`0.875` `[0.67, 1.00]`) / `+7.70` / `1.000` |
| `matched_rank_k_patch` (`k=1` ts / `k=2` cf, `N=32`) | `0/32` / `+0.18` / `0.040` | **`25/32`** (`0.781` `[0.59, 1.00]`) / `+5.15` / `1.028` | `0/32` / `+0.19` / `0.025` | **`29/32`** (`0.906` `[0.80, 1.00]`) / `+7.00` / `0.920` |
| `probe_dir_1d_patch` (`N=32`) | `0/32` / `+0.02` / `0.004` | `0/32` (`0.000` `[0.00, 0.00]`) / `+0.38` / `0.083` | `0/32` / `+0.13` / `0.017` | `1/32` (`0.031` `[0.00, 0.10]`) / `+1.75` / `0.231` |
| `zero_ablation` (`N=32`) | `0/32` / `+0.02` / `0.011` | `0/32` (`0.000` `[0.00, 0.00]`) / `+2.49` / `0.500` | `0/32` / `+0.09` / `0.012` | `0/32` (`0.000` `[0.00, 0.00]`) / `+3.85` / `0.500` |
| `norm_matched_random` *(full-delta norm, `N=32`)* | `0/32` / `+0.00` / `0.001` | `1/32` (`0.031` `[0.00, 0.11]`) / `+0.12` / `0.020` | `0/32` / `+0.01` / `0.001` | `0/32` (`0.000` `[0.00, 0.00]`) / `+0.03` / `-0.003` |
| `random_nonselected_layer` (`L=62` push / `L=31` final, `N=32`) | `0/32` / `-0.00` / `-0.001` | `0/32` (`0.000` `[0.00, 0.00]`) / `-0.01` / `-0.001` | `0/32` / `+0.01` / `0.002` | `0/32` (`0.000` `[0.00, 0.00]`) / `+0.02` / `0.003` |
| `cross_pair_same_relation` (`N=32`) | `0/32` / `+0.12` / `0.023` | `25/32` (`0.781` `[0.63, 0.93]`) / `+4.98` / `1.108` | `0/32` / `+0.22` / `0.030` | `28/32` (`0.875` `[0.75, 0.97]`) / `+7.70` / `1.011` |
| `same_answer_diff_mechanism` *(`stay->move` only, `N=16`)* | `1/16` / `+0.12` / `0.027` | `13/16` (`0.812` `[0.63, 1.00]`) / `+6.95` / `1.746` | `0/16` / `+0.22` / `0.027` | `13/16` (`0.812` `[0.60, 1.00]`) / `+5.73` / `0.739` |
| `mismatched_unrelated_donor` *(from `final=-1`, `N=32`)* | `0/32` / `+0.07` / `0.017` | `15/32` (`0.469` `[0.43, 0.50]`) / `+2.49` / `0.500` | `0/32` / `+0.10` / `0.013` | `16/32` (`0.500` `[0.50, 0.50]`) / `+3.85` / `0.500` |

### Disclosed Control Limitations & Protocol Deviations (Honest Accounting)
1. **Unrelated specificity control (`wp01_a_run.py`):** Applied the **`target_swap` 1D linear-probe direction** (scaled to median full-delta norm) at `final=-1` for both `L=30` and `L=63` (`base=31/32 -> steered=32/32`, `0.0` `move`/`stay` mass shift). It did **not** apply the effective rank-$k$ SVD or full matched patch, and did **not** test `constraint_flip`. Consequently, **unrelated-behavior specificity of the effective intervention is NOT established**, and the full preregistered A1 gate is **not** claimed passed.
2. **Norm-matched random control:** Matched to the **full** donor-minus-base delta norm, not the projected rank-$k$ delta norm.
3. **Unrelated donor alignment:** At `push_end`, `mismatched_unrelated_donor` injected the unrelated prompt's `final=-1` activation (not an aligned mid-prompt position).
4. **Omitted / partial controls relative to `WP01_A_DESIGN.md`:** Corrupt-then-restore rescue and mean ablation were not executed (zero ablation was run); `same_answer_diff_mechanism` was evaluated in the `stay_to_move` direction only (`N=16`); `probe_orthogonal_patch` was run on `dev` (`dev_localization`) rather than frozen `confirmation`.
5. **Local operator $R^2$ diagnostic (`dev` only):** Affine rank-16 achieved $R^2 = 0.870$ (`ts @ final`) and $0.684$ (`cf @ final`) vs rank-4 ($0.770 / 0.454$) predicting projected single-layer updates $\Delta h$ on `dev`. This is an exploratory layer-update regression diagnostic, not functional transfer and not proof that rank-4 is fundamentally insufficient.

---

## 4. Exploratory Post-Hoc Mid-Layer Diagnostic (`results/wp01_a_midlayer_diag.json`, `156.7 s`)

**Strictly post-hoc / unconfirmed.** Run after observing the frozen confirmation nulls at `L=30 push_end` and `L=63 final`:

1. **`answer_remap` Cross-Mapping Sweep (`final=-1`, sampled `L ∈ {36, 40, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62}`, `12` pairs $\times$ 2 dirs = `24` non-independent interventions):**
   - `L=36`: `1/24` (`4.2%`, `+1.59`), `L=40`: `1/24` (`4.2%`, `+1.79`), `L=44`: `3/24` (`12.5%`, `+1.75`), **`L=46`: `11/24` (`45.8%`, `+2.32` shift toward `alt`)**, sampled `L=48..62`: `0/24` (`+0.44 -> +0.04`). (`L=47` was not sampled in this sweep.)
   - **Scoped interpretation:** Because `answer_remap` pairs simultaneously change physical affordance $F$ *and* output mapping $M$ while holding surface token fixed, the `L=46` flip (`11/24`) cannot distinguish transfer of $F$ alone, transfer of $M$ alone, or joint-state disruption. It identifies `L=46` as a **candidate pre-output context/relational-sensitive zone**, not proven token-independent affordance.
2. **Transition-Zone Sublayer Attribution (`v1` `dev` `8` pairs = `16` patches/factor, separate from `answer_remap`):**
   - `full_attention` `attn_out`: `L=43` (`+0.30/+0.42` dLD), `L=47` (`+0.82/+1.20` dLD), `L=51` (`+1.22/+1.27` dLD).
   - `linear_attention` `attn_out`: `L=40` (`-0.01/+0.03`), `L=44` (`+0.27/+0.36`), `L=48` (`+0.16/+0.14`), `L=50` (`+0.05/+0.06`).
   - `mlp_out`: `-0.21` to `+0.01` dLD across all 8 sampled layers.
   - **Scoped interpretation:** Shows larger single-site effects for `full_attention` outputs on `v1` `dev` pairs; does **not** prove those layers bind `A`/`B` mapping, does not prove MLPs are irrelevant, and does not establish necessity/sufficiency.

---

## 5. Evaluation of Newly Released `Qwen4-35B-A3B` (Optional Research Model)

Evaluated without downloading or deleting any cached models:
- **Architecture:** `Qwen/Qwen4-35B-A3B` — 40-layer hybrid (`30 GatedDeltaNet` + `10 Qwen Sparse Attention` with 4-token block indexer), MoE (`256` routed + `1` shared expert, `8` routed active, ~3–3.8B active core / ~35B core), `20.5B` Per-Layer N-gram Embedding (PLE) table (~55–57B logical params), and `4` gated residual streams.
- **MLX & Instrumentation Compatibility:** Current `.venv` (`mlx 0.32.4`, `mlx_lm 0.32.2`) is incompatible (requires `mlx >= 0.32.5` + `mlx-lm` PR #2140 in an isolated `.venv-qwen4`), and current single-stream hooks (`src/mlx_hooks.py`) are invalid for Qwen4's 4 residual streams, QSA indexer, MoE router, and PLE injection.
- **Host Fit (Apple M5 Pro, `64 GiB` RAM, `449 GiB` free disk):** `mlx-community/Qwen4-35B-A3B-4bit-text` (~`31.3–34 GB` disk, ~`32–35 GB` peak unified RAM) fits comfortably under serial execution without deleting existing models.
- **Recommendation:** Defer to a later cross-architecture / A3 work package; do not download without explicit owner authorization.

---

## 6. Next Smallest Discriminating Experiment (Proposed WP03-A0 Before A2)

Per Principal Researcher guidance, before attempting A2 standalone extraction, run a bounded preregistered **WP03-A0 confirmation (`~30–60 min` compute)** on `Qwen3.5-27B-4bit` using fresh held-out templates/entities and an **orthogonal $2 \times 2$ $(F \times M)$ crossover** within the same scenario (changing $F$ only, $M$ only, both, and same-state sham; locking `L=46`, adjacent `L=44/47/48`, and `L=63` readout reference; saving per-patch raw rows; testing effective SVD/full interventions on unrelated controls with matched projected-delta norms and rescue). Proceed to A2 extraction only if selective $F$-transfer holding recipient mapping $M$ beats mapping-only and disruption controls on unseen cases.
