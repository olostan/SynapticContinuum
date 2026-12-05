# EXP-0010 WP03-A1 — Source- and Weight-Driven Mechanistic Reverse Engineering Report (`L=47` & `L=48`, `Qwen3.5-27B-4bit`)

**Status:** `COMPLETED — MIXED / NEGATIVE FOR SINGLE-LAYER SPARSE SUBGRAPH EXPORT (READY FOR SCIENTIFIC REVIEW)`  
**Compute / Wall Used:** **`31.70 min` compute / `31.73 min` wall** (`6,000+` forwards, `0` secondary arms cut, peak `16.00 GB` Metal — well within `60 min` compute / `90 min` wall authorization; zero downloads, existing models preserved, Qwen4 not downloaded).  
**Branch & Launch Provenance:** `experiment/exp-0010-wp03-a1`, clean launch commit **`02b39b93`** (`git_dirty = false`), run ID `wp03_a1_20261205_014711`.  
**Artifacts & Integrity:**
- Committed compact summary: [results/wp03_a1_results_summary.json](results/wp03_a1_results_summary.json)
- Committed preflight summary (v1 dataset basis `2154fa4c3285...`): [results/wp03_a1_preflight_summary.json](results/wp03_a1_preflight_summary.json)
- Host-local raw per-intervention JSONL (`5,296` rows, zero aggregate-only controls, verified):  
  `/Users/olostan/c3f_artifacts/exp0010_wp03_a1/wp03_a1_20261205_014711/interventions.jsonl`  
  **SHA-256:** `b4e654914bed1baa62b04b1fc6a93855d046cdb6a5a71d028a3ea17512a424c7`
- Dataset amendment (PI Checklist §1): v1 preflight dataset SHA `2154fa4c3285b7d9...` preserved; v2 tightened immovable-barrier phrasing across all splits (pure semantic review before confirmation, SHA `d8c4f8afbb12544e...`).

---

## 1. Executive Verdict & Key Mechanistic Discoveries

**Verdict:** **MIXED — NO SINGLE ARM PASSES BOTH PREREGISTERED GATES (`>= 25 pp` `hit_TF` AND `<= 5 pp` specificity); SINGLE-LAYER `L=47`/`L=48` EXPORT IS NOT JUSTIFIED.**

Source- and weight-driven reverse engineering cleanly resolved *what `L=47` and `L=48` actually compute* and falsified naive single-layer extraction hypotheses:

1. **Exact `L=47` (`full_attention`) Mechanism — Redundant, Downstream-Reading Amplifier:**
   - Patching the frozen 8-head native subset `H_F_L47 = [17, 3, 4, 5, 0, 16, 12, 14]` produces a **highly selective, zero-mapping-contamination $F$-over-$M$ logit shift**: **`mFM = +1.43 [+1.29, +1.57]`** (`hit_TM = 0.000`) vs **`+0.00`** exact sham and **`+0.01 [-0.01, +0.03]`** own post-cast head-space matched random (`paired dMFM = +1.42 [+1.28, +1.57]`), AND **PASSES BOTH specificity gates (`3.12 pp` drop on 32 fresh unrelated 3-way prompts AND `3.12 pp` drop on 32 mapping-preservation prompts — both `<= 5 pp`!)**.
   - **However, `hit_TF` is only `2.8%` (`8/288`, `[1.0%, 4.5%]`, FAILS `>= 25 pp`)** because `L=47` is **NOT** a causal bottleneck: zero-ablating **ALL 24 heads** of `L=47` at `pos=-1` (`Corrupt_L47_ablate`) leaves **`144/144` (`100.0%`)** accuracy!
   - **Causal Factorization of `L=47` (Zero Ambiguity):**
     - **Value content (`head_raw`) vs Sigmoid Output Gate (`gate`):** **`100%`** of `L=47` `H_F`'s causal $F$-shift comes from `head_raw` (**`mFM = +1.55 [+1.28, +1.82]`**, `hit_TF = 4.2%`), while `gate_only` is **NULL** (**`mFM = +0.02 [+0.01, +0.04]`**, `hit_TF = 0.0%`).
     - **Source Span (`evidence_span` vs `mapping_span`) — Critical Finding:** Targeted final-query weighted-V replacement from **`evidence_span`** is **NULL** (**`mFM = -0.02 [-0.03, -0.01]`**, `hit_TF = 0.0%`), whereas **`mapping_span`** reproduces **`100%`** of the full head shift (**`mFM = +1.53 [+1.29, +1.77]`**, `hit_TF = 4.2%`)! Thus `L=47` does **NOT** compute $F$ directly from the physical evidence tokens — earlier layers (`L=0..46`) already propagated $F$ onto the `mapping_span` token residuals, and `L=47` reads and amplifies it there!
     - **`L=47` MLP** contributes a smaller, real selective shift (`mFM = +0.31 [+0.27, +0.36]`, `hit_TF = 0.0%`).
   - **Generalization of `L=47` `H_F` selective shift (`mFM`):** Holds across **same-meaning, different-evidence** (`open_or_clamped -> barrier`: **`+0.90 [+0.09, +1.67]`**), **distractor/role-reversal** (**`+1.54 [+1.24, +1.81]`**), **non-cyclic $S_3 \setminus A_3$** (**`+1.47 [+1.26, +1.67]`**), and **bidirectional cross-encoding** (`ABC -> 123`: **`+1.51 [+0.56, +2.39]`** vs `-0.01` own random; **inverse `123 -> ABC`**: **`+0.84 [+0.06, +1.56]`**; `ABC -> XYZ`: `+0.86 [-0.09, +1.68]`).

2. **Exact `L=48` (`GatedDeltaNet`) & `L=47 -> L=48` Mediation — Falsifies `L=48` as an $F$-Computation Subgraph:**
   - Patching `L=48`'s frozen 4-head GatedDeltaNet subset `H_F_L48 = [2, 23, 8, 1]` is **NULL** (`hit_TF = 0.0%`, `mFM = -0.10 [-0.12, -0.08]`).
   - Patching `L=48`'s pre-final recurrent state $S_{S-2}$ on `H_F_L48` (`L48_state_S_patch`) is **NULL** (`hit_TF = 0.0%`, `mFM = +0.02 [+0.01, +0.03]`).
   - **Mediation:** Freezing `L=48` `attn_out` (`mFM = +1.77 [+1.49, +2.05]`, `hit_TF = 6.2%`) or `L=48` `mlp_out` (`mFM = +1.61 [+1.34, +1.87]`, `hit_TF = 4.2%`) does **NOT** attenuate `L=47`'s causal effect (it slightly increases it!).
   - **Why did `16D U_F` residual patching at `L=47` (`26.7%` `hit_TF`) and `L=48` (`50.0%` `hit_TF`) succeed vs `0.0%` own exact norm-matched random?** Because `resid_post` overwrites the **accumulated multi-layer residual stream (`L=0..48`)** — NOT a localized `L=48` GatedDeltaNet operator — and doing so **FAILS specificity** (**`12.50 pp` unrelated drop, `15.62–18.75 pp` mapping drop**, directly validating Challenge 1!).

3. **`L=51` Secondary Mapping Candidate (`H_M_L51 = [16, 22, 18, 12]`):**
   - Shifts logits significantly in the **opposite (mapping) direction**: **`mFM = -0.34 [-0.43, -0.25]`** (`hit_TM = 0.0%`), confirming distributed directional $M$-sensitivity at `L=51`.

---

## 2. Phase 0 Parity & Competence Audit (`Qwen3.5-27B-4bit`, `B=1`)

- **Parity (all exact `0.0` except documented `last_only` GEMV `0.0625`):**
  - `full_seq_noop_diff = 0.0`, `last_only_noop_diff = 0.0`, `L47_standalone_replay = 0.0`, `L48_standalone_replay = 0.0`, `L48_split_vs_native_max_abs = 0.0`, **`L47_live_sham_logit_diff = 0.0` / `resid_dnorm = 0.0`**, **`L48_live_sham_logit_diff = 0.0` / `resid_dnorm = 0.0`**, `bpe_exact_sample = true`.
  - Additive per-head reconstruction relative L2 error: `L=47 = 0.00167`, `L=48 = 0.00167`, `L=51 = 0.00159`.
- **Competence (`global_top1_match_rate = 1.000` across ALL dev & confirmation splits; `base_and_donor_correct = 288/288` on primary confirmation!):**
  - `dev_abc`: `72/72 (100.0%)` (`left/right/still` each `24/24`, **Dev Gate PASS**), `dev_alt`: `36/36 (100%)`, `dev_dist`: `35/36 (97.2%)`.
  - `confirmation_abc`: `144/144 (100.0%)` (`48/48` each $F$), `confirmation_alt`: `72/72 (100%)`, `confirmation_nc`: `72/72 (100%)`, `confirmation_123`: `72/72 (100%)`, `confirmation_xyz`: `72/72 (100%)`, `confirmation_dist`: `70/72 (97.2%)`, `unrelated_3way`: `32/32 (100%)`, `mapping_pres`: `32/32 (100%)`.

---

## 3. Complete Confirmation Results Table (`16` Independent Family Clusters, `2,000` Bootstrap Resamples)

| Arm | `N` | `hit_T` | **`hit_TF` `[95% CI]`** | `hit_TM` | **`mFM` `[95% CI]`** | Site / Resid Norm | Unrel / Map Drop |
|---|---:|---:|---|---:|---|---:|---:|
| `L47_sham` (exact sham) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.00 [+0.00, +0.00]` | `0.00 / 0.00` | `0.00 / 0.00 pp` |
| **`L47_HF_heads`** (8 native heads) | 288 | 0.972 | `0.028 [0.010, 0.045]` | 0.000 | **`+1.43 [+1.29, +1.57]`** | `13.61 / 19.54` | **`3.12 / 3.12 pp` (PASS)** |
| `L47_HF_heads_rand_norm` (own rand) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.01 [-0.01, +0.03]` | `13.61 / 15.40` | — |
| `L47_UF_rk16` (16D resid SVD) | 288 | 0.733 | **`0.267 [0.184, 0.347]`** | 0.000 | **`+2.35 [+2.10, +2.59]`** | `— / 35.17` | `12.50 / 15.62 pp` (FAIL) |
| `L47_UF_rk16_rand_norm` (own rand) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.01 [-0.01, +0.04]` | `— / 35.17` | — |
| `L48_HF_heads` (4 GDN v-heads) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.10 [-0.12, -0.08]` | `7.36 / 7.82` | `0.00 / 0.00 pp` |
| `L48_HF_heads_rand_norm` (own rand) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.01 [-0.02, +0.01]` | `7.36 / 7.92` | — |
| `L48_state_S_patch` ($S_{S-2}$ on $H_F$) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.02 [+0.01, +0.03]` | `0.68 / 5.35` | — |
| `L48_UF_rk16` (16D resid SVD) | 288 | 0.493 | **`0.500 [0.427, 0.573]`** | 0.007 | **`+2.52 [+2.32, +2.71]`** | `— / 34.39` | `12.50 / 18.75 pp` (FAIL) |
| `L48_UF_rk16_rand_norm` (own rand) | 288 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.02 [-0.05, +0.02]` | `— / 34.38` | — |
| **`L47_HF_raw_only`** (donor V, base gate) | 144 | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | **`+1.55 [+1.28, +1.82]`** | `12.33 / 18.30` | — |
| `L47_HF_gate_only` (base V, donor gate) | 144 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.02 [+0.01, +0.04]` | `3.14 / 3.83` | — |
| `L47_final_span_V_ev` (evidence span V) | 144 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.02 [-0.03, -0.01]` | `2.16 / 2.51` | — |
| **`L47_final_span_V_map`** (mapping span V) | 144 | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | **`+1.53 [+1.29, +1.77]`** | `10.85 / 16.63` | — |
| `L47_mlp_only` | 144 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.31 [+0.27, +0.36]` | `— / 15.24` | — |
| `L47_to_L48_med_freeze_attn` | 144 | 0.938 | `0.062 [0.021, 0.111]` | 0.000 | `+1.77 [+1.49, +2.05]` | `12.15 / 17.67` | — |
| `L47_to_L48_med_freeze_mlp` | 144 | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | `+1.61 [+1.34, +1.87]` | `12.15 / 17.67` | — |
| `L51_HM_heads` (4 mapping heads) | 144 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | **`-0.34 [-0.43, -0.25]`** | `12.54 / 15.92` | — |
| `Corrupt_L47_ablate` (all 24 heads=0) | 144 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.40 [+0.25, +0.55]` | `18.90 / 19.71` | — |
| `L47_HF_alt_to_barrier` (diff evidence) | 72 | 0.972 | `0.028 [0.000, 0.069]` | 0.000 | **`+0.90 [+0.09, +1.67]`** | `12.38 / 17.49` | — |
| `L47_HF_distractor` (role rev + dist) | 72 | 0.944 | `0.056 [0.014, 0.111]` | 0.000 | **`+1.54 [+1.24, +1.81]`** | `12.62 / 18.36` | — |
| `L47_HF_noncyclic` ($S_3 \setminus A_3$) | 72 | 0.986 | `0.014 [0.000, 0.042]` | 0.000 | **`+1.47 [+1.26, +1.67]`** | `12.19 / 17.92` | — |
| `L47_HF_ABC_to_123` (vs `-0.01` rand) | 72 | 0.986 | `0.014 [0.000, 0.042]` | 0.000 | **`+1.51 [+0.56, +2.39]`** | `12.69 / 17.94` | — |
| `L47_HF_123_to_ABC_inverse` | 72 | 0.972 | `0.028 [0.000, 0.069]` | 0.000 | **`+0.84 [+0.06, +1.56]`** | `12.82 / 18.18` | — |
| `L47_HF_ABC_to_XYZ` | 72 | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.86 [-0.09, +1.68]` | `12.33 / 17.25` | — |

---

## 4. Model Portability Seam & Onboarding Recipe (PI Checklist §5)

To keep the workflow portable without over-engineering a generic framework, `src/wp03_a1_mechanistic.py` isolates Qwen3.5-specific source inspection, layer types, GQA/GDN head layout, 4-bit quantization dequantization, and interventions behind the minimal **`ModelAdapter` / `Qwen35Adapter`** seam, while `wp03_a1_dataset.py`, donor pair math, cluster bootstrap CIs, and the per-row JSONL schema remain model-agnostic.

**Onboarding Recipe for a Replacement Model (e.g., Qwen4 or another architecture):**
1. **Identity & Source Audit:** Record snapshot ID, `config.json`, tokenizer BPE boundary check, installed `mlx_lm` module SHA-256, layer kinds, and quantization group alignment.
2. **Minimal Adapter Subclass (~150 LOC):** Implement `inspect_source_and_weights()`, `trace_layer()`, `replay_layer()`, and `forward()` for the new architecture's attention/SSM/MoE blocks (do **not** assume layer index `47/48`, head count, rank, or coordinates transfer!).
3. **Gate Verification:** Pass exact `0.0` no-op, standalone replay, and live sham parity -> pass `>= 80%` overall and per-$F$ dev competence -> run coarse candidate layer localization before head/state reverse engineering.
4. **Compact Artifact Preservation (when extraction is authorized in A1.5):** Save exact packed weight slices + `scales`/`biases` + dependency closure (GQA shared K/V, norms, RoPE, recurrent state/conv/gates) + source revision, SHA-256 checksums, executable parity fixtures, and license metadata.

---

## 5. Scientific Conclusion & Recommended Next Steps (No Export Yet)

Because `L=47` is a redundant, downstream-reading (`mapping_span`) amplifier (`all-24-head ablation = 100%` accuracy) and `L=48` GatedDeltaNet heads/state do not carry the causal $F$ mechanism, **we do not recommend launching A1.5/A2 standalone export of `L=47` or `L=48`**. Two bounded options for PI/owner decision:
1. **Option A (Bounded Upstream Circuit Trace — WP03-A1b):** Trace upstream `full_attention` layers (`L=35, 39, 43`) to locate where `evidence_span` actually flows into `mapping_span`, and test whether a sparse **multi-layer native head circuit** (e.g., `L=43 + L=47`) achieves both `>= 25 pp` `hit_TF` and `<= 5 pp` specificity.
2. **Option B (Pivot to Track B / Architecture-Neutral Dynamics):** Accept the negative single-layer isolation result for `Qwen3.5-27B` `L=47/48` as a settled scientific finding (distributed multi-layer computation) and focus next compute on Track B or a replacement model via the adapter recipe above.
