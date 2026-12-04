# EXP-0010 WP01-A — Mechanistic Instrumentation & Causal Mechanism Report

**Status:** `COMPLETED — READY FOR SCIENTIFIC REVIEW` (Authorized WP01-A campaign `20.2 min` + targeted post-hoc mid-layer diagnostic `2.6 min` = **`22.8 min` total compute** out of `90 min` cap; **NOT merged**, zero downloads, zero model deletions).  
**Branch:** `experiment/exp-0010-wp01-a`  
**Launch Commit (clean tree):** `523c7be` (`git_dirty = false`)  
**Host:** Apple M5 Pro (`18` CPU cores, `20` GPU cores, `64 GiB` unified memory, macOS `27.2.1`, Python `3.11.15`, `mlx 0.32.4`, `mlx_lm 0.32.2`, `transformers 5.21.0`, `numpy 2.4.6`).  
**Artifacts:**
- Committed compact summaries: [results/a0_verification_summary.json](results/a0_verification_summary.json) (`8.8 KiB`), [results/wp01_a_results_summary.json](results/wp01_a_results_summary.json) (`135 KiB`, SHA-256 `e2467563473f295a...`), [results/wp01_a_midlayer_diag.json](results/wp01_a_midlayer_diag.json) (`7.7 KiB`, SHA-256 `1896ac9e16f0d5a0...`).
- External full raw artifact: `/Users/olostan/c3f_artifacts/exp0010_wp01_a/wp01_a_20261204_191431/qwen3_5_27b_4bit_a1_full.json` (SHA-256 `0e3d14a70e616b22acf3517e17a9f9de7980ce91d8e8e5dc78fe2a2c789a683f`).
- Frozen dataset hashes: `v1_dataset_sha256 = ca386b58fec48b1680b28bed3336ba3d249468ca3c32e4e29282c04e172eab7b`; `v2_dataset_sha256 = 74e6879c...` (recorded in summary JSON).

---

## 1. Hypothesis & Evidence Summary Table

| Claim / Question | Status | Quantitative Evidence (`Qwen3.5-27B-4bit`, unless noted) | Interpretation & Caveats |
|---|---|---|---|
| **A0 Parity & Fail-Closed Instrumentation** | **PASS (Exact)** | `full_seq_noop = 0.0`, `last_only_noop = 0.0`, `prefix_neg_fixture = 0.0` across all 3 models (`0.6B`, `9B`, `27B`); `10/10` unit tests pass. | Bit-exact non-invasive MLX hooks on both pure Transformer and hybrid `GatedDeltaNet + Full Attention`. |
| **Teacher Competence (Anti-Shortcut)** | **PASS on `27B`; FAIL gate on `0.6B` & `9B`** | `dev` acc: `0.6B = 58.6%`, `9B = 79.7%` (`ts=71.9%`, `cf=87.5%`), **`27B = 93.8%`** (`ts=87.5%`, `cf=100%`). `27B` held-out: v1 `conf = 87.5% / 96.9% / 100%`, v2 `factorial_2x2 = 98.4%` (vs `75%` heuristics), `reversed_constraint = 100%` (vs `50%`), `answer_remap = 100%` (`24/24`), `indirect_role = 70.8%` (vs `50%`), multi-token spot-check `91.7%` (`11/12`). | `27B` solves context-dependent push affordance far above target-name-only and keyword-only shortcuts. `0.6B` and `9B` honestly recorded as below-gate comparators. |
| **Decodable vs Causal Dissociation** | **STRONG POSITIVE** | Linear probes reach **`100.0%` acc / `1.000` AUROC** at `L=1` (`cf`) & `L=12` (`ts`) at `push_end`, and `L=27–29` at `final` — yet causal patching at `L=0..32` yields **`0.000` flip rate (`dLD ≈ 0.0`)**. At `L=63`, 1D probe patch flips **`0.0% / 3.1%`**, while probe-orthogonal patch flips **`75.0% / 87.5%`**. | Textbook double dissociation: linear decodability is neither necessary nor sufficient for causal computation. |
| **Upstream Single-Token (`push_end`) Localization** | **NEGATIVE** | Preregistered frozen confirmation at `L=30 push_end`: **`0.0%` flip rate** (`dLD = +0.19 / +0.25`, `rec = 0.03–0.04`). | The model does NOT compress the relational outcome into the single `.` token before the question; upstream evidence stays distributed across entity/constraint tokens. |
| **Final-Position (`L=63`) Patching** | **POSITIVE (Output Readout, NOT Abstract Relation)** | Locked `L=63` full patch: `flip = 75.0%` (`ts`, CI `[55%, 100%]`), `87.5%` (`cf`, CI `[67%, 100%]`); rank-1/2 SVD: `78.1% / 90.6%` (`rec = 0.92–1.03`) vs norm-matched random `3.1% / 0.0%`, random layer `0.0% / 0.0%`, unrelated acc drop `-3.1%` (`0.0` `move`/`stay` mass shift). **HOWEVER**, `answer_remap` cross-mapping flip at `L=63` is **`0.0%` (`0/24`)**. | `L=63` is a low-rank **surface-decision readout** (not abstract token-independent physics), confirmed cleanly by the `answer_remap` control! |
| **Pre-Binding Abstract Relational Zone (`L=46`) & Full-Attention Binding (`L=47, 51`)** | **POSITIVE (Exploratory Post-Hoc Diagnostic)** | Sweeping `answer_remap` across `L=36..62` at `final=-1`: cross-mapping relational flip peaks sharply at **`L=46` (`45.8%`, `11/24` patches flipped *away* from Donor's own surface token `T`, `shift_to_alt = +2.32`)**, then drops instantaneously to **`0.0%` at `L=48..62`**. Sublayer attribution in `L=39..51`: **`full_attention` `L=47` (`+0.82 / +1.20` dLD) and `L=51` (`+1.22 / +1.27` dLD)** dominate over `linear_attention` (`+0.05..+0.36`) and `mlp_out` (`-0.12..+0.01`). | **Major mechanistic finding (post-hoc, requires preregistered confirmation in WP03-A):** Abstract token-independent physical affordance exists at `L=46` immediately before `full_attention` layers `L=47/51` bind it to surface answer tokens (`A`/`B` or `move`/`stay`). |

---

## 2. Model Competence & Anti-Shortcut Verification

| Model (`wall_s`, `peak_GB`) | Parity (`full`/`last`/`neg`) | `dev` `ts` / `cf` (overall, mass) | Gate (`>=0.80`) | `v1` Held-Out `ts` / `cf` / `comp` | `v2` `fac_2x2` / `rev_c` / `ind_role` / `remap` |
|---|---:|---|---:|---|---|
| `qwen3_0.6b` (`12.0s`, `1.34 GB`) | `0.0 / 0.0 / 0.0` | `51.6% / 65.6%` (`58.6%`, `0.988`) | **FAIL** | — *(low-comp ref)* | — |
| `qwen3_5_9b_4bit` (`135.7s`, `5.47 GB`) | `0.0 / 0.0 / 0.0` | `71.9% / 87.5%` (`79.7%`, `0.824`) | **FAIL** | — *(low-comp ref)* | — |
| `qwen3_5_27b_4bit` (`1064.5s`, `15.56 GB`) | `0.0 / 0.0 / 0.0` | `87.5% / 100.0%` (`93.8%`, `0.973`) | **PASS** | `87.5% / 96.9% / 100.0%` | `98.4% / 100.0% / 70.8% / 100.0%` |

**Shortcut Heuristic Comparison (on held-out `v2` suites):**
- `v2_factorial_2x2` (`N=64`): target-name-only = `75.0%`, constraint-keyword-only = `75.0%`, **`Qwen3.5-27B = 98.4%`** (`mov_free=16/16`, `mov_blk=16/16`, `fix_free=15/16`, `fix_blk=16/16`).
- `v2_reversed_constraint` (`N=48`, identical `"bolted"`/`"open space"` keywords + negation): both heuristics = `50.0%`, **`Qwen3.5-27B = 100.0%`**.
- `v2_indirect_role` (`N=48`, identical neutral handle `"Item X"` / `"the first object"`): both heuristics = `50.0%`, **`Qwen3.5-27B = 70.8%`** (`17/24` pairs).
- `v2_answer_remap` (`N=48`, counterbalanced `A`/`B` mappings): prior = `50.0%`, **`Qwen3.5-27B = 100.0%`** (`24/24`).

---

## 3. Frozen Held-Out Confirmation Controls (`Qwen3.5-27B-4bit`, `N=32` patches/factor)

| Control / Intervention | `target_swap @ L=30 push_end` (flip / `dLD` / `rec`) | `target_swap @ L=63 final` (flip `[95% CI]` / `dLD` / `rec`) | `constraint_flip @ L=30 push_end` (flip / `dLD` / `rec`) | `constraint_flip @ L=63 final` (flip `[95% CI]` / `dLD` / `rec`) |
|---|---|---|---|---|
| `matched_full_patch` | `0.000` / `+0.19` / `0.040` | `0.750 [0.55, 1.00]` / `+4.98` / `1.000` | `0.000` / `+0.25` / `0.033` | `0.875 [0.67, 1.00]` / `+7.70` / `1.000` |
| `matched_rank_k_patch` (`k=1` ts / `k=2` cf) | `0.000` / `+0.18` / `0.040` | `0.781 [0.59, 1.00]` / `+5.15` / `1.028` | `0.000` / `+0.19` / `0.025` | `0.906 [0.80, 1.00]` / `+7.00` / `0.920` |
| `probe_dir_1d_patch` | `0.000` / `+0.02` / `0.004` | **`0.000 [0.00, 0.00]`** / `+0.38` / `0.083` | `0.000` / `+0.13` / `0.017` | **`0.031 [0.00, 0.10]`** / `+1.75` / `0.231` |
| `zero_ablation` | `0.000` / `+0.02` / `0.011` | `0.000 [0.00, 0.00]` / `+2.49` / `0.500` | `0.000` / `+0.09` / `0.012` | `0.000 [0.00, 0.00]` / `+3.85` / `0.500` |
| `norm_matched_random` | `0.000` / `+0.00` / `0.001` | `0.031 [0.00, 0.11]` / `+0.12` / `0.020` | `0.000` / `+0.01` / `0.001` | `0.000 [0.00, 0.00]` / `+0.03` / `-0.003` |
| `random_nonselected_layer` (`L=31`/`62`) | `0.000` / `-0.00` / `-0.001` | `0.000 [0.00, 0.00]` / `-0.01` / `-0.001` | `0.000` / `+0.01` / `0.002` | `0.000 [0.00, 0.00]` / `+0.02` / `0.003` |
| `cross_pair_same_relation` | `0.000` / `+0.12` / `0.023` | `0.781 [0.63, 0.93]` / `+4.98` / `1.108` | `0.000` / `+0.22` / `0.030` | `0.875 [0.75, 0.97]` / `+7.70` / `1.011` |
| `same_answer_diff_mechanism` (`stay->move`) | `0.062` / `+0.12` / `0.027` | `0.812 [0.63, 1.00]` / `+6.95` / `1.746` | `0.000` / `+0.22` / `0.027` | `0.812 [0.60, 1.00]` / `+5.73` / `0.739` |
| `mismatched_unrelated_donor` | `0.000` / `+0.07` / `0.017` | `0.469 [0.43, 0.50]` / `+2.49` / `0.500` | `0.000` / `+0.10` / `0.013` | `0.500 [0.50, 0.50]` / `+3.85` / `0.500` |

- **Unrelated specificity (`N=32` prompts):** Steering along the locked direction at `L=30` or `L=63` caused **`0` accuracy drop** (`base=96.9% -> steered=100.0%`) and **`0.0000` shift in `move`/`stay` probability mass**.
- **Local operator diagnostic (discovery -> dev $R^2$ on top-16 causal subspace):** Affine rank-16 reached $R^2 = 0.870$ (`ts @ final`) and $0.684$ (`cf @ final`), outperforming rank-4 ($0.770 / 0.454$) and rank-1 ($0.428 / 0.094$) — empirical evidence that **rank-4 is noticeably too narrow** for `constraint_flip` layer updates even inside a single layer.

---

## 4. Exploratory Post-Hoc Mid-Layer Diagnostic (`results/wp01_a_midlayer_diag.json`, `156.7 s`)

Because the frozen primary confirmation revealed (a) `0.0%` effect at single-token `L=30 push_end`, (b) `0.0%` `answer_remap` cross-mapping flip at `L=63`, and (c) a sharp causal rise across `L=40..52` at `final=-1`, we ran a bounded post-hoc diagnostic on `Qwen3.5-27B-4bit`:

1. **`answer_remap` Cross-Mapping Sweep (`L=36..62` at `final=-1`, `N=24` patches where Donor & Base share the SAME surface token `A` or `B` but have OPPOSITE physical affordance):**
   - `L=36`: `4.2%` flip (`+1.59` shift toward `alt`), `L=40`: `4.2%` (`+1.79`), `L=44`: `12.5%` (`+1.75`), **`L=46`: `45.8%` (`11/24` flipped *away* from Donor's own surface token, `+2.32` shift toward `alt`)**, then **`L=48..62`: `0.0%` (`+0.44 -> +0.04`)**!
   - **Interpretation:** At **`L=46`**, the residual stream encodes an **abstract, token-independent physical affordance** (`move` vs `stay`) that subsequent layers map through Base's own `A`/`B` rule. By `L=48`, that mapping has already occurred and the representation is fused with the surface token.
2. **Sublayer Attribution in the Transition Zone (`L=39..51`, `dev` `N=16` patches/factor):**
   - **`full_attention` layers dominate causal writing:** `L=47 attn_out` (`+0.82` ts / `+1.20` cf dLD) and `L=51 attn_out` (`+1.22` ts / `+1.27` cf dLD), plus `L=43 attn_out` (`+0.30` / `+0.42`).
   - **`linear_attention` (GatedDeltaNet) layers contribute modestly:** `L=44` (`+0.27` / `+0.36`), `L=48` (`+0.16` / `+0.14`), `L=50` (`+0.05` / `+0.06`).
   - **`mlp_out` layers contribute near zero across the entire transition zone:** `-0.21` to `+0.01` dLD.

**Caveat:** Both findings in §4 are **post-hoc exploratory diagnostics** (and `27B` is 4-bit quantized with limited entity/template count); confirming `L=46` abstract relational transfer with norm-matched random & unrelated controls on fresh held-out items is the exact next discriminating experiment for WP03-A.

---

## 5. Evaluation of Newly Released `Qwen4-35B-A3B` (Optional Research Model)

Evaluated via official model metadata and local host inventory (**zero downloads, zero deletions, zero delay to WP01-A**):
- **Architecture (`Qwen/Qwen4-35B-A3B`):** 40-layer hybrid decoder (`30 GatedDeltaNet` + `10 Qwen Sparse Attention` with 4-token micro-block indexer), **MoE** (`256` routed + `1` shared expert, `8` routed active / ~3–3.8B active core params out of ~35B core), **20.5B Per-Layer N-gram Embedding (PLE / engram) table** (~55–57B logical params total), and **4 gated residual streams**.
- **MLX Compatibility:** Current pinned `.venv` runs `mlx 0.32.4` and `mlx_lm 0.32.2` — **incompatible** with Qwen4 (requires `mlx >= 0.32.5` + `mlx-lm` PR #2140). Integrating Qwen4 requires a separate isolated venv (`.venv-qwen4`) to protect WP01-A reproducibility.
- **Instrumentation Requirements:** Current `src/mlx_hooks.py` (single residual stream, dense MLP, standard Qwen3.5 `linear_attn`/`self_attn`) is **invalid** for Qwen4. It requires a dedicated A0 module covering: (1) 4 gated residual streams, (2) QSA sparse block indexer & masks, (3) GatedDeltaNet states, (4) MoE router logits & top-8 expert routing hooks, and (5) per-layer PLE injection parity.
- **Disk & Memory on This M5 Pro (`64 GiB` RAM, `449 GiB` free disk):** `mlx-community/Qwen4-35B-A3B-4bit-text` requires **~31.3–34.0 GB disk** (fits easily in `449 GiB` free without deleting any cached models) and **~32–35 GB peak unified memory** fully resident (fits comfortably in `64 GiB` unified memory under serial execution).
- **Scientific Recommendation:** **Defer Qwen4-35B-A3B to WP03-A (cross-architecture replication) or WP05-A / A3 (receptive routing & MoE expert selection)** — do NOT integrate into WP01-A. WP01-A already cleanly established the `full_attention` vs `GatedDeltaNet` vs `MLP` dissociation on cached `Qwen3.5-27B-4bit`. Qwen4's **MoE router + QSA sparse indexer + 4 residual streams** is uniquely valuable for **A3 (receptive routing / conditional selection)** rather than basic single-stream A1 patching.
- **Authorization Request:** Requesting owner authorization (when ready for WP03-A / WP05-A) to create an isolated `.venv-qwen4` (`mlx >= 0.32.5`, `mlx-lm` PR #2140) and download `mlx-community/Qwen4-35B-A3B-4bit-text` (~34 GB) without deleting any existing models.

---

## 6. Next Smallest Discriminating Experiment (Proposed for WP03-A)

1. **Preregistered confirmation of the `L=46` pre-binding abstract relational zone** on `Qwen3.5-27B-4bit` (with norm-matched random, unrelated-behavior, and subspace-rank controls on fresh `answer_remap` + `indirect_role` + `reversed_constraint` items).
2. **A2 standalone extraction from `L=43..46` (NOT `L=63`!)**: test whether a compact **receptive/attention-like or rank-16 gated operator** extracted from the pre-binding `L=46` subspace transfers outside the Transformer better than matched-capacity scratch and EXP-0009's behavioral K2 distillation.
