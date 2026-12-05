# EXP-0010 WP03-A1 — Source- and Weight-Driven Mechanistic Reverse Engineering Report (`L=47` & `L=48`, `Qwen3.5-27B-4bit`)

**Status:** `COMPLETED — ACCEPTED AS MIXED / NEGATIVE FOR SINGLE-LAYER SPARSE EXPORT (READY TO MERGE)`  
**Compute / Wall Used:** **`31.70 min` compute / `31.73 min` wall** (peak `16.00 GB` Metal — well within `60 min` compute / `90 min` wall authorization; zero downloads, existing models preserved, Qwen4 not downloaded; offline closeout audit `src/wp03_a1_audit.py` used zero model compute).  
**Branch & Provenance:** `experiment/exp-0010-wp03-a1`, clean launch commit **`02b39b93`** (`git_dirty = false`), run ID `wp03_a1_20261205_014711`.  
**Artifacts & Integrity:**
- Committed compact summary: [results/wp03_a1_results_summary.json](results/wp03_a1_results_summary.json)
- Committed reproducible offline raw audit: [results/wp03_a1_raw_audit.json](results/wp03_a1_raw_audit.json) (reproducible via [src/wp03_a1_audit.py](src/wp03_a1_audit.py))
- Committed preflight summary (v1 dataset basis `2154fa4c3285b7d9...`): [results/wp03_a1_preflight_summary.json](results/wp03_a1_preflight_summary.json)
- Host-local raw per-intervention JSONL (`5,296` rows, verified by `wp03_a1_audit.py`; PI cannot independently replay Mac-local bytes):  
  `/Users/olostan/c3f_artifacts/exp0010_wp03_a1/wp03_a1_20261205_014711/interventions.jsonl`  
  **SHA-256:** `b4e654914bed1baa62b04b1fc6a93855d046cdb6a5a71d028a3ea17512a424c7`
- Dataset amendment (PI Checklist §1): v1 preflight dataset SHA `2154fa4c3285b7d9...` preserved; v2 tightened immovable-barrier phrasing across all splits (pure semantic review before confirmation, SHA `d8c4f8afbb12544e...`).

---

## 1. Executive Verdict & Scoped Causal Claims (Addressing PI Review `7430235333`)

**Verdict:** **MIXED — NO SINGLE ARM PASSES BOTH PREREGISTERED GATES (`>= 25 pp` `hit_TF` AND `<= 5 pp` specificity); SINGLE-LAYER `L=47`/`L=48` EXPORT IS NOT JUSTIFIED.**

1. **`L=47` (`full_attention`) Frozen 8-Head Subset `H_F_L47 = [17, 3, 4, 5, 0, 16, 12, 14]`:**
   - Yields a selective $F$-over-$M$ signed margin **`mFM = +1.43 [+1.29, +1.57]`** (`hit_TM = 0.000`) vs `+0.00` exact sham and `+0.01 [-0.01, +0.03]` own site-norm-matched random (`paired dMFM = +1.423 [+1.276, +1.566]`; **norm disclosure:** matched at head site `13.61` with `mean_abs_diff = 0.001`, while realized downstream residual norm was `19.54` vs `15.40`, `mean_abs_diff = 4.140`).
   - **Fails the `>= 25 pp` `hit_TF` gate** (`8/288 = 2.8% [1.0%, 4.5%]`). Observed specificity meets the `<= 5 pp` point threshold (`1/32 = 3.12 pp` on unrelated 3-way and `1/32 = 3.12 pp` on supplementary appended mapping query), **but `N=32` Wilson 95% CIs are wide (`[0.55%, 15.74%]`)**.
   - **Ablation & rescue scope:** Zero-ablating all 24 `L=47` heads at `pos=-1` only (`Corrupt_L47_ablate`) leaves restricted & global choice accuracy intact (`144/144`) on this task — this does **not** test earlier token positions or the full `L=47` layer (including MLP), and does not separate redundancy from information already available upstream. Because corruption did not degrade accuracy, **both rescue arms are uninformative** (and logged total delta norm relative to clean base rather than restoration norm relative to the actual ablated state).
   - **Causal factorization scope at `L=47`:**
     - `L47_HF_raw_only` replaces **donor weighted head output ($Q/K/V$ jointly)** while keeping base sigmoid gate (`mFM = +1.55 [+1.28, +1.82]`, paired `+0.086 [+0.044, +0.127]` vs `L47_HF_heads[dir_1]`), not $V$ content alone. `L47_HF_gate_only` has a **negligible** nonzero effect (`mFM = +0.02 [+0.01, +0.04]`, CI excludes 0; not literal zero).
     - `fa_final_span_v_patch` replaces donor weighted-$V$ aggregate minus base weighted-$V$ aggregate, so it **includes donor routing/attention weights as well as $V$ content** (not fixed base $Q/K$ pure $V$). The contrast (`mapping_span` `+1.53 [+1.29, +1.77]` vs `evidence_span` negligible `-0.02 [-0.03, -0.01]`, paired `+1.544 [+1.307, +1.792]`) supports strong path association via `mapping_span`, not proof of computational origin or 100% attribution, and no factorial interaction was measured.
     - `L47_mlp_only` adds a modest selective shift (`mFM = +0.31 [+0.27, +0.36]`, `hit_TF = 0.0%`).
   - **Secondary generalization scope (`8` families = `72` pairs each):**
     - `L47_HF_alt_to_barrier` is a **counterfactual cross-realization arm changing both $F$ and $M$** (`alt -> barrier` only, not a same-$F$ different-evidence donor; `mFM = +0.90 [+0.09, +1.67]`).
     - `L47_HF_distractor`: `+1.54 [+1.24, +1.81]`; `L47_HF_noncyclic` ($S_3 \setminus A_3$): `+1.47 [+1.26, +1.67]`.
     - Cross-encoding: `ABC -> 123` `+1.51 [+0.56, +2.39]` vs own site-matched random `-0.01` (`paired +1.512 [+0.552, +2.396]`, `resid_norm_diff = 3.568`); inverse `123 -> ABC` `+0.84 [+0.06, +1.56]`; `ABC -> XYZ` `+0.86 [-0.09, +1.68]` (**CI includes zero**).

2. **`L=48` (`GatedDeltaNet`) & `L=47 -> L=48` Mediation Scope:**
   - Selected 4 heads (`H_F_L48 = [2, 23, 8, 1]`) and `L48_state_S_patch` show no useful selective $F$-transfer (`hit_TF = 0.0%`, small nonzero margins `mFM = -0.10 [-0.12, -0.08]` and `+0.02 [+0.01, +0.03]` — not literal zero). Paired mediation on the exact same `144` `dir_1` rows shows freezing `L=48` final `attn_out` (`+0.311 [+0.254, +0.370]`) or `mlp_out` (`+0.146 [+0.121, +0.178]`) slightly increases rather than attenuates `L=47` `H_F`'s margin. **Scope caveat:** These targeted tests do **not** prove absence of GatedDeltaNet $F$-computation in other heads, earlier prefix positions, or other linear layers.
   - `L47_UF_rk16` (`77/288 = 26.7%` `hit_TF`, `mFM = +2.35`) and `L48_UF_rk16` (`144/288 = 50.0%` `hit_TF`, `mFM = +2.52`) beat `0/288` own exact norm-matched random (`resid_norm_diff <= 0.007`), **but FAIL specificity** (`12.50 pp` unrelated drop, Wilson CI `[4.97, 28.07] pp`; `15.62–18.75 pp` mapping drop). Overwriting accumulated residual-stream representations is a plausible explanation for this trade-off, not a proven mechanism for the specificity failure.

3. **`L=51` Secondary Mapping Candidate (`H_M_L51 = [16, 22, 18, 12]`):**
   - Produces a small negative margin (`mFM = -0.34 [-0.43, -0.25]`, `hit_TM = 0.0%`) — a directional lead, not confirmed mapping computation.

---

## 2. Phase 0 Parity, Competence & Offline Raw-Row Audit (`results/wp03_a1_raw_audit.json`)

- **Parity:** `full_seq_noop = 0.0`, `last_only_noop = 0.0`, `last_only_vs_full_gemv = 0.0625`, `L=48` split-vs-native `= 0.0`, live `L=47` & `L=48` sham `= 0.0` (logit diff & resid norm), `bpe_exact_sample = true`. Live in-memory whole-layer replay (`L=47`, `L=48`) `= 0.0` (uses live layer modules on teacher `resid_pre`, not detached exported weights). Additive head reconstruction rel L2: `0.00167` (`L=47`), `0.00167` (`L=48`), `0.00159` (`L=51`).
- **Competence & Global Top-1 Verification:** `dev_abc = 72/72 (100%)`, `confirmation_abc = 144/144 (100%)`, `base_and_donor_correct = 288/288` on primary confirmation. Offline audit verified **`global_top1_match_rate = 1.000` on ALL `37` arms (`5,296/5,296` rows)** — restricted 3-token argmax and global vocabulary top-1 are identical on every row.
- **Primary Subgroup & LOO/LTO Stability (`16` physical family clusters, `N=288`):**
  - `L47_HF_heads`: `dir_1 +1.46 / dir_2 +1.41`; `F: left +1.59, right +1.44, still +1.27`; `M: M0 +1.52, M1 +1.33, M2 +1.45`; LTO `mFM [1.37, 1.51]`, LOO `[1.41, 1.48]`.
  - `L47_UF_rk16`: `dir_1 22.9% / dir_2 30.6%`; `F: left 27.1%, right 20.8%, still 32.3%`; `M: M0 30.2%, M1 26.0%, M2 24.0%`; LTO `hit_TF [0.245, 0.292]`, LOO `[0.252, 0.285]`.
  - `L48_UF_rk16`: `dir_1 35.4% / dir_2 64.6%`; `F: left 52.1%, right 43.8%, still 54.2%`; `M: M0 53.1%, M1 52.1%, M2 44.8%`; LTO `hit_TF [0.486, 0.514]`, LOO `[0.489, 0.515]`.
- **Cross-Arm Surface Overlap (`alt_to_barrier`, `ABC->123`, `123->ABC`, `ABC->XYZ`):** `diff_obj = 100%`, `diff_template = 100%`, `diff_handles = 50%`, `all_three_diff = 50%`.
- **Explicit Schema & Control Gaps Disclosed (`wp03_a1_raw_audit.json`):**
  - **Specificity/mapping JSONL rows** (`256` rows) store `base_logits_3`, `patched_logits_3`, `base_correct`, `patched_correct`, `patched_global_top1_matches`, `donor_family_id`, `realized_site_dnorm`, `realized_resid_dnorm`, `wall_ms` — they **omit** `donor_logits_3`, `base_mass`, `donor_mass`, `patched_mass`, `base_global_top1_matches`, and pair-specific fields (`F_base`, `M_base`, etc.).
  - **Completed vs omitted controls (`secondary_cut=[]` means no runtime watchdog cut, NOT that every design-doc arm was implemented):**
    - *Own matched random completed:* `L47_HF_heads` (site-matched), `L47_UF_rk16` (resid-matched), `L48_HF_heads` (site-matched), `L48_UF_rk16` (resid-matched), `L47_HF_ABC_to_123` (site-matched).
    - *No own matched random / specificity:* `L48_state_S_patch`, `L47_HF_123_to_ABC_inverse`, `L47_HF_ABC_to_XYZ`, `L47_HF_alt_to_barrier`, `L47_HF_distractor`, `L47_HF_noncyclic`, `L48_HF_ABC_to_123`.
    - *Planned in design doc but not executed:* `L47_to_L48_med_freeze_S_negctrl`, `L47_HF_wrong_rel_donor`, reverse `barrier -> alt`, same-$F$ different-evidence donor, and `U_M`/`L=63` structured mapping control.

---

## 3. Complete Confirmation Results Table (`16` Primary Clusters / `8` Cross Clusters, `2,000` Bootstrap Resamples)

| Arm | `N` (Cl) | `hit_T` | **`hit_TF` `[95% CI]`** | `hit_TM` | **`mFM` `[95% CI]`** | Site / Resid Norm | Unrel / Map Drop `[Wilson 95% CI]` |
|---|---:|---:|---|---:|---|---:|---|
| `L47_sham` (exact sham) | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.00 [+0.00, +0.00]` | `0.00 / 0.00` | `0.00 / 0.00 pp` |
| **`L47_HF_heads`** (8 heads) | 288 (16) | 0.972 | `0.028 [0.010, 0.045]` | 0.000 | **`+1.43 [+1.29, +1.57]`** | `13.61 / 19.54` | `3.12 [0.55,15.74]` / `3.12 [0.55,15.74]` pp |
| `L47_HF_heads_rand_norm` | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.01 [-0.01, +0.03]` | `13.61 / 15.40` | — |
| `L47_UF_rk16` (16D resid) | 288 (16) | 0.733 | **`0.267 [0.184, 0.347]`** | 0.000 | **`+2.35 [+2.10, +2.59]`** | `— / 35.17` | `12.50 [4.97,28.07]` / `15.62 [6.86,31.75]` pp |
| `L47_UF_rk16_rand_norm` | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.01 [-0.01, +0.04]` | `— / 35.17` | — |
| `L48_HF_heads` (4 v-heads) | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.10 [-0.12, -0.08]` | `7.36 / 7.82` | `0.00 [0.00,10.72]` / `0.00 [0.00,10.72]` pp |
| `L48_HF_heads_rand_norm` | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.01 [-0.02, +0.01]` | `7.36 / 7.92` | — |
| `L48_state_S_patch` *(no rand)* | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.02 [+0.01, +0.03]` | `0.68 / 5.35` | — |
| `L48_UF_rk16` (16D resid) | 288 (16) | 0.493 | **`0.500 [0.427, 0.573]`** | 0.007 | **`+2.52 [+2.32, +2.71]`** | `— / 34.39` | `12.50 [4.97,28.07]` / `18.75 [8.89,35.31]` pp |
| `L48_UF_rk16_rand_norm` | 288 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.02 [-0.05, +0.02]` | `— / 34.38` | — |
| `L47_HF_raw_only` ($Q/K/V$ joint) | 144 (16) | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | `+1.55 [+1.28, +1.82]` | `12.33 / 18.30` | — |
| `L47_HF_gate_only` (negligible) | 144 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.02 [+0.01, +0.04]` | `3.14 / 3.83` | — |
| `L47_final_span_V_ev` (negligible) | 144 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.02 [-0.03, -0.01]` | `2.16 / 2.51` | — |
| `L47_final_span_V_map` (w-V agg) | 144 (16) | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | `+1.53 [+1.29, +1.77]` | `10.85 / 16.63` | — |
| `L47_mlp_only` | 144 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.31 [+0.27, +0.36]` | `— / 15.24` | — |
| `L47_to_L48_med_freeze_attn` | 144 (16) | 0.938 | `0.062 [0.021, 0.111]` | 0.000 | `+1.77 [+1.49, +2.05]` | `12.15 / 17.67` | — |
| `L47_to_L48_med_freeze_mlp` | 144 (16) | 0.958 | `0.042 [0.014, 0.069]` | 0.000 | `+1.61 [+1.34, +1.87]` | `12.15 / 17.67` | — |
| `L51_HM_heads` (directional lead) | 144 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `-0.34 [-0.43, -0.25]` | `12.54 / 15.92` | — |
| `Corrupt_L47_ablate` (pos=-1 only) | 144 (16) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.40 [+0.25, +0.55]` | `18.90 / 19.71` | *(uninformative rescue)* |
| `L47_HF_alt_to_barrier` *(F+M, no rand)* | 72 (8) | 0.972 | `0.028 [0.000, 0.069]` | 0.000 | `+0.90 [+0.09, +1.67]` | `12.38 / 17.49` | — |
| `L47_HF_distractor` *(no rand)* | 72 (8) | 0.944 | `0.056 [0.014, 0.111]` | 0.000 | `+1.54 [+1.24, +1.81]` | `12.62 / 18.36` | — |
| `L47_HF_noncyclic` *(no rand)* | 72 (8) | 0.986 | `0.014 [0.000, 0.042]` | 0.000 | `+1.47 [+1.26, +1.67]` | `12.19 / 17.92` | — |
| `L47_HF_ABC_to_123` (vs `-0.01` rand) | 72 (8) | 0.986 | `0.014 [0.000, 0.042]` | 0.000 | `+1.51 [+0.56, +2.39]` | `12.69 / 17.94` | *(rand res 14.37)* |
| `L47_HF_123_to_ABC_inv` *(no rand)* | 72 (8) | 0.972 | `0.028 [0.000, 0.069]` | 0.000 | `+0.84 [+0.06, +1.56]` | `12.82 / 18.18` | — |
| `L47_HF_ABC_to_XYZ` *(CI incl. 0)* | 72 (8) | 1.000 | `0.000 [0.000, 0.000]` | 0.000 | `+0.86 [-0.09, +1.68]` | `12.33 / 17.25` | — |

---

## 4. Model Portability Seam & Post-Merge Direction

`src/wp03_a1_mechanistic.py` isolates Qwen3.5-specific source inspection, head/quant layout, tracing, and interventions behind the minimal **`ModelAdapter` / `Qwen35Adapter`** seam so dataset, donor logic, metrics, bootstrap CIs, and raw logging remain model-agnostic. For a replacement model, onboard via: (1) source/config/tokenizer/quant identity audit, (2) ~150 LOC adapter subclass without assuming layer indices or coordinates transfer, (3) exact `0.0` parity & `>= 80%` dev competence gates.

**Post-merge direction (pending owner/PI design discussion — no new experiment started):** Rather than another broad upstream layer-fishing campaign, the next proposed direction is **Knowledge Compilation into native SynapticContinuum computational structures** (treating the pretrained model as an offline source of causal/conditional relations and traces, evaluated against scratch, behavior-only, shuffled-teacher, and analytic baselines on a compositional/temporal task without runtime teacher leakage).
