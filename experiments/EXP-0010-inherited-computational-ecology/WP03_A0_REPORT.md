# EXP-0010 WP03-A0 — Causal Confirmation of Meaning Independent of Linguistic Expression

**Status:** `COMPLETED — ACCEPTED AS FAILED PRIMARY L=46 GATE + STRONG UNCONFORMED/PARTIAL L=47/48 LEAD (READY TO MERGE)`  
**Compute Used:** `22.2 min` (`1332.6 s`) primary campaign + `5.5 min` (`328.7 s`) companion `L=47/48` controls = **`27.7 min` total** (within `60 min` compute / `90 min` wall cap; zero downloads, zero model deletions).  
**Branch:** `experiment/exp-0010-wp03-a0`  
**Commit Provenance:**
- Primary launch commit (clean tree, `git_dirty = false`): `8537064` (`src/wp03_a0_run.py`).
- Companion `L=47/48` post-hoc controls & initial report commit: `5a457cb`.
- Narrow scientific closeout & offline raw JSONL audit (`src/wp03_a0_audit.py`, zero model compute): this commit.

**Primary Model & Host:** `mlx-community/Qwen3.5-27B-4bit` (`45797d2985a12c55e6473686e9ea91b95e959553`, `64L`, `5120D`, `48 linear_attention + 16 full_attention`, 4-bit MLX quantization — 4-bit caveat preserved) on Apple M5 Pro (`18` CPU, `20` GPU, `64 GiB` RAM, macOS `27.2.1`, `mlx 0.32.4`, `mlx_lm 0.32.2`, `B=1`, peak `15.53 GB`).  
**Artifacts & Provenance:**
- Committed compact summaries:
  - [results/wp03_a0_preflight_summary.json](results/wp03_a0_preflight_summary.json) (SHA-256 `34ad56b761bb...`)
  - [results/wp03_a0_results_summary.json](results/wp03_a0_results_summary.json) (SHA-256 `a6d2ee651a0d...`)
  - [results/wp03_a0_l47_controls.json](results/wp03_a0_l47_controls.json) (SHA-256 `9350853a5f35...`)
  - [results/wp03_a0_raw_audit.json](results/wp03_a0_raw_audit.json) (reproducible offline audit via `src/wp03_a0_audit.py`)
- External host-local per-intervention JSONL files (verified by `wp03_a0_audit.py`):
  - Primary campaign (`run_id = wp03_a0_20261205_002145`): `/Users/olostan/c3f_artifacts/exp0010_wp03_a0/wp03_a0_20261205_002145/interventions.jsonl` (**`3,712` rows**, SHA-256 `3684800a07dc...`).
  - Companion `L=47/48` controls: **`528` rows** (exact path & SHA-256 recorded in `results/wp03_a0_raw_audit.json`).

---

## 1. Executive Verdict & Scoped Claims

**Verdict:** **Primary preregistered `L=46` gate FAILED** (`15/96` `hit_TF` vs `15/96` `hit_TM`, `+7.29 pp` vs sham, margin CI crossing zero). **Secondary frozen `L=47` (`41/96` `hit_TF`, `2/96` `hit_TM`) and companion `L=47/48` controls (`42/96` novel-id, `28/48` & `33/48` `{A,B,C} -> {1,2,3}` cross-encoding vs `0/48` random)** provide a **strong positive lead** — not full gate success (due to `L=47` `3/32` = `9.38 pp` unrelated drop exceeding `<= 5 pp` and post-hoc companion status on reused confirmation panel) and not yet an exported standalone operator.

### Key Scientific Scope Clarifications (Addressing PI Review `7429132959`)
1. **3-way assay scope:** Distinguishes idealized pure $F$-transfer ($T_F$), pure $M$-transfer ($T_M$), and surface-token/joint $(F,M)$ transfer ($T$), not all possible mixed or disrupted internal states. `L=46` failed this specific test, not all possible mechanisms.
2. **Restricted base-cell & cyclic-direction design:** Confirmation evaluated 3 cyclic base cells (`left_M0`, `right_M1`, `still_M2` — confounding $F$ and $M$ across base cells) with one cyclic donor direction, not all 9 $(F, M)$ base cells or both admissible donor directions. Numeric `{1,2,3}` competence (`48/48`) tested only that restricted 3-cell subset (not all `144` cells), retained cyclic ordering, and did not test reverse `{1,2,3} -> {A,B,C}` transfer.
3. **Metric definition:** All `hit_T`, `hit_TF`, and `hit_TM` rates are **restricted 3-token argmax** over `{A,B,C}` (or `{1,2,3}`), not global vocabulary top-1 (though mean 3-token mass is `0.987–0.999`).
4. **Actual donor overlap (audited in `wp03_a0_raw_audit.json`):** Because donors were paired via cyclic index shifts (`+7` / `+11`), not all surface attributes differed on every pair:
   - `L47_novel_id_UF_rk` (`32` family pairs): different object **`30/32` (`93.8%`)**, different template **`25/32` (`78.1%`)**, different handles **`14/32` (`43.8%`)**, all three different **`10/32` (`31.2%`)**.
   - `CrossEnc_ABC_to_123` (`16` family pairs): different object **`16/16` (`100.0%`)**, different template **`13/16` (`81.2%`)**, different handles **`4/16` (`25.0%`)**, all three different **`3/16` (`18.8%`)**.
5. **Subspace orthogonality & sublayers:** Fixed-$M$ $U_F$ contrasts do not guarantee mapping orthogonality (rank-8 principal angles between $U_F$ and $U_M$ at `L=46` start at `5.98°`, `11.28°`, `21.77°`). `L=47/51` `dev` sublayer output patches (`+0.93` vs `-0.95` `mFM`) suggest candidate paths, not proof that those layers write $F$/$M$ or that MLPs are irrelevant. Early `evidence_span` transfer (`L=12`: `88.5%`, decaying to `0%` at `L=46`) is compatible with lexical evidence copying, not proof of a separate abstract circuit. `L=63` full final-residual replacement (`hit_T = 83.3%`) is expected by construction.

---

## 2. Parity, Competence & Base-Correctness Audit (`Qwen3.5-27B-4bit`)

- **Parity:** `full_seq_noop = 0.0`, `last_only_noop = 0.0`, `identical_prefix_neg_fixture = 0.0`, `same_state_sham = 0.0`. Both preflight and primary logged `last_only_vs_native_gemv_diff = 0.0625` (all baseline and intervention comparisons use identical `last_only=True, B=1` path).
- **Competence:** `discovery = 142/144` (`98.6%`), `dev = 114/144` (`79.2%` — weak `still` cells `31–44%` on *"stone ledge presses against"* / *"brick partition braces"* phrasing; scope generalization accordingly), `confirmation_abc = 250/288` (`86.8%`), `confirmation_123 = 48/48` (`100%`, restricted 3-cell subset), `unrelated_3way = 32/32`, `mapping_check = 32/32`.
- **Base-correctness audit on `L47_both_UF_rk` (`wp03_a0_raw_audit.json`):**
  - On the **`82` base-correct trials**: `hit_T = 0.646` (`53/82`), **`hit_TF = 0.329` (`27/82`)**, **`hit_TM = 0.024` (`2/82`)**, **`mean_mFM = +1.735`**.
  - On the **`14` base-incorrect trials**: `hit_TF = 1.000` (`14/14`), `mean_mFM = +1.179`.

---

## 3. Audited Confirmation Results Table (Exact JSON Norms & Paired Contrasts)

| Arm (Layer / Site / Mode) | Status | `hit_T` | **`hit_TF` `[95% CI]`** | `hit_TM` | **`mFM` `[95% CI]`** | `mass` | Exact Mean Norm |
|---|---|---:|---|---:|---|---:|---:|
| `L46_sham` (`N=96`) | Frozen | `0.854` | `0.083 [0.031, 0.135]` | `0.062` | `+0.00 [0.00, 0.00]` | `0.990` | `0.000` |
| `L46_rand_rk_norm` (`k=16`) | Frozen | `0.854` | `0.083 [0.031, 0.135]` | `0.062` | `-0.01 [-0.05, +0.03]` | `0.990` | `18.708` |
| `L46_both_full` (primary) | Frozen | `0.729` | `0.146 [0.094, 0.208]` | `0.125` | `-0.02 [-0.14, +0.10]` | `0.989` | `21.701` |
| `L46_both_UF_rk` (`k=16`, primary) | Frozen | `0.688` | `0.156 [0.104, 0.219]` | `0.156` | `+0.03 [-0.11, +0.17]` | `0.989` | `18.710` |
| `L46_both_UM_rk` (`k=16`) | Frozen | `0.802` | `0.104 [0.052, 0.156]` | `0.094` | `-0.13 [-0.20, -0.05]` | `0.990` | `16.340` |
| **`L47_both_full`** (`full_attention`) | **Frozen** | `0.562` | **`0.406 [0.344, 0.458]`** | `0.031` | **`+1.45 [+1.19, +1.70]`** | `0.988` | `33.249` |
| **`L47_both_UF_rk`** (`k=16`, `full_attention`) | **Frozen** | `0.552` | **`0.427 [0.365, 0.490]`** | **`0.021`** | **`+1.65 [+1.38, +1.91]`** | `0.987` | `30.334` |
| `L47_rand_rk_norm` (`k=16`, same-fam norm) | Post-hoc | `0.854` | `0.083 [0.042, 0.135]` | `0.062` | `+0.02` | `0.989` | `30.335` |
| `L47_novel_id_UF_rk` (`k=16`) | Post-hoc | `0.542` | `0.438 [0.354, 0.521]` | `0.021` | `+1.63` | `0.987` | `31.414` |
| `L48_both_full` *(no own random/spec arm)* | Post-hoc | `0.365` | `0.573 [0.510, 0.635]` | `0.062` | `+1.53` | `0.988` | `35.620` |
| `L48_both_UF_rk` (`k=16`) *(no own random/spec arm)* | Post-hoc | `0.344` | `0.604 [0.552, 0.656]` | `0.052` | `+1.64` | `0.988` | `32.095` |
| `L63_both_UF_rk` (output readout ref) | Frozen | `0.844` | `0.062 [0.021, 0.115]` | `0.094` | `-0.47 [-0.55, -0.38]` | `0.988` | `103.702` |
| `L63_Fonly_UF_rk` (fixed $M$ ref) | Frozen | `0.042` | `0.906 [0.854, 0.958]` | `0.052` | `+2.66 [+2.21, +3.10]` | `0.991` | `121.482` |
| `PreMap_span_both_full` (`L=12`) | Frozen | `0.031` | `0.885 [0.833, 0.938]` | `0.083` | `+2.60 [+2.13, +3.06]` | `0.991` | `13.457` |
| `PreMap_span_rand_norm` (`L=12`) | Frozen | `0.865` | `0.073 [0.031, 0.125]` | `0.062` | `-0.01 [-0.03, +0.02]` | `0.991` | `13.458` |
| `CrossEnc_ABC_to_123_L47_rand_rk` (`N=48`) | Post-hoc | `1.000` | `0.000 [0.000, 0.000]` | `0.000` | `-0.04` | `0.999` | `33.021` |
| `CrossEnc_ABC_to_123_L47_UF_rk` (`N=48`) | Post-hoc | `0.396` | `0.583 [0.500, 0.646]` | `0.021` | `+2.08` | `0.999` | `33.022` |
| `CrossEnc_ABC_to_123_L48_UF_rk` (`N=48`) *(no own rand)* | Post-hoc | `0.229` | `0.688 [0.583, 0.771]` | `0.083` | `+2.12` | `0.999` | `34.586` |

### Audited Paired Contrasts, Norm Deviations & Missing Evidence (`results/wp03_a0_raw_audit.json`)
- **Paired `L47_both_UF_rk` (primary) vs `L47_rand_rk_norm` (companion):** `hit_TF` diff = **`+0.3438` (`+34.38 pp`, 95% CI `[+0.2917, +0.3958]`)**; `mFM` diff = **`+1.630`**. Realized post-cast norm match: `mean_abs_diff = 0.0026`, `max_abs_diff = 0.0109`.
- **Paired `L47_novel_id_UF_rk` vs `L47_rand_rk_norm`:** `+0.3542` (`[+0.2812, +0.4271]`). **Norm caveat:** `L47_rand_rk_norm` was matched to same-family delta (`30.335`), *not* novel-identity delta (`31.414`; `mean_abs_diff = 5.329`, `max_abs_diff = 20.696`).
- **Paired `CrossEnc_L47_UF_rk` vs `CrossEnc_L47_rand_rk`:** `+0.5833` (`[+0.5000, +0.6458]`); norm match `33.022` vs `33.021`.
- **Specificity, mapping & rescue caveats:**
  - `L47_effective_unrelated_specificity` dropped **`9.38 pp` (`3/32` errors)** — **FAILS** the proposed `<= 5 pp` specificity threshold.
  - `L47_mapping_preservation_readout` (`32/32`, `0.0` drop) appends a separate mapping query sentence, changing the prompt context — it does not alone prove the original mapping state was preserved during the physical query.
  - `L=48` has **no** own matched random or specificity arm (do not treat `L=47` random as matched for `L=48`).
  - `L=40` corruption barely perturbed `hit_T` (`0.854 -> 0.844`), so `L=40 -> L=46` rescue is uninformative (and its logged norm used `vd46_F` proxy rather than the actual corrupted `L=46` state).
- **Raw schema limitations (disclosed):** Primary `interventions.jsonl` stores `base_logits_3` and `patched_logits_3` (not `donor_logits_3`); companion `l47_controls.jsonl` omits raw logits and `donor_family_id`; unrelated specificity and mapping preservation were saved as aggregates only. All missing fields will be added to the per-row JSONL schema in WP03-A1.

---

## 4. Next Step (WP03-A1 — Pending Merge Authorization)

After PR #31 is merged, open a fresh branch/PR for **WP03-A1 (source- and weight-driven mechanistic reverse engineering of `L=47` full attention and `L=48` GatedDeltaNet on `Qwen3.5-27B-4bit`)** — mapping exact `mlx_lm` source, tensors, Q/K/V/gate/RoPE heads, and recurrent state transitions before any new sweep or operator export.
