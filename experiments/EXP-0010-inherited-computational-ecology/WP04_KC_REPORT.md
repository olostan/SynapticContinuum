# EXP-0010 WP04-KC — Knowledge Compilation into Native SC Computational Structures (Audited Pilot Closeout)

**Status / Verdict:** `MIXED / INCONCLUSIVE (TEACHER COMPETENCE & PRIMARY GATES FAILED — DO NOT SCALE; READY TO MERGE AS ENGINEERING + NEGATIVE/EXPLORATORY RECORD)`  
**Clean Launch Commit:** `ffb6267ee1f57c4ca39b4725479da731e513e0bf` (`git_dirty = false`; `33/33` unit tests passing).  
**Run ID:** `wp04_kc_20261205_032626`  
**Total Wall / Peak Metal:** **`4.74 min` (`284.22 s`)** (`146.99 s` teacher extraction & no-rules ablation + `97.76 s` C++20 compilation of `44,804,480` ARF episode evaluations across 35 jobs × 400 gens + `7.47 s` C++20 training of `6,400,640` GRU episode evaluations across 5 seeds × 400 gens + `31.10 s` evaluation, lesions, reversal & certifications); peak **`14.611 GB`** Metal during compile-time extraction only (`< 0.2 GB` during compilation & runtime).

### Exact Artifact Provenance & Audit Scope ([src/wp04_kc_audit.py](src/wp04_kc_audit.py) → [results/wp04_kc_raw_audit.json](results/wp04_kc_raw_audit.json))
- **Raw Intact-Evaluation JSONL (host-local):** `/Users/olostan/c3f_artifacts/exp0010_wp04_kc/wp04_kc_20261205_032626/episodes.jsonl` (`15,360` intact eval rows, full SHA-256 `08be3afeb8a6ee3d05f2d33c88e6516cb3aa4ea51554905bbd9f683f0575ae6a` verified).
- **Dataset SHA-256:** `18b5d25296fc65766b32f24f64fccc0ee65c014b9840604eb2bcbf2f1c94ab60` (`dev_val` strictly restricted to `16` seen combinations, `0` OOD combinations; `reversal_adapt` and `reversal_test` strictly disjoint from all other splits).
- **Evidence Bundle (`kc_evidence_bundle_v1`, host-local):** `114,390 bytes` total (`evidence_tensors.npz` `97,814 B`, SHA-256 `3c27ac7cfbb388d971e5b76e5f05d2059d813f076fc0282f4f784d4f9d5c5cec` + `evidence_manifest.json` `16,576 B`, SHA-256 `166673fc66eabc7a6f5da3a5170382b706dfe4a9b6fb9a5df334c9a2b05a5b19`); `168` minimal counterfactual pairs (`D, C, R, P`), compile-only PCA `recon_rel_l2 = 0.24042`. **Disclosure:** PCA `means`/`bases` were NOT persisted in the saved bundle (only projected tensors & reconstruction error).
- **Saved Portable Artifacts (`7` `seed101` ARF directories only, `~35.5 KB` each including `arf_weights.npz` + `arf_weights.bin` + `artifact_manifest.json`):** `A1` `35,527 B`, `A2` `35,522 B`, `A3` `35,501 B`, `A4` `35,515 B`, `A5` `35,550 B`, `A6b` `35,524 B`, `A6a` `35,550 B` (exact per-file SHA-256 hashes recorded in `results/wp04_kc_raw_audit.json`). **Disclosure:** The other `28` ARF seed models (`seeds 102–105`) and `5` GRU models were NOT serialized or certified.
- **Explicit Audit & Runner Omissions:**
  - `episodes.jsonl` covers ONLY the `15,360` intact evaluation rows; frozen-artifact lesions (`return_rows=False`) and online reversal (aggregate per-seed summaries only, no per-feedback-event raw rows) are NOT logged as raw JSONL rows.
  - `src/wp04_kc_run.py` did not implement a hard wall-time watchdog or mid-run checkpoint interruption (the run completed comfortably in `4.74 min` vs `60 min` cap).

---

## 1. Protocol Deviation: Teacher Competence Gate Failed & Construct Scope

- **Prespecified Teacher Competence Gate (`dev_val >= 80%`): FAILED.** Actual `Qwen3.5-27B-4bit` (`B=1`, `global_top1 = 1.000`, `restricted_mass = 0.9991`) achieved **`49/64 = 76.5625%`** on `dev_val` (`< 80%`) and **`102/128 = 79.6875%`** on `compile_train` (preflight `87.5%` was on a smaller `24`-episode discovery sample). `src/wp04_kc_run.py` did not halt on this failure.
- **Scientific Classification:** We do **not** retrospectively lower the gate or discard the run. All teacher-inheritance comparisons (`A2`–`A6b`) are explicitly classified as **exploratory / inconclusive under the prespecified competence gate**, not proof of conversion impossibility.
- **Matched 32-Episode `with_rules` vs `no_rules` Ablation (from saved `evidence_tensors.npz`, zero rerun):**
  - `compile_32`: `with_rules = 84.38% (27/32)` vs `no_rules = 50.00% (16/32)` → paired delta **`+34.38 pp`**.
  - `dev_32`: `with_rules = 84.38% (27/32)` vs `no_rules = 50.00% (16/32)` → paired delta **`+34.38 pp`**.
  - Teacher accuracy on `holdout_comp_ood` was NOT measured. Because the teacher prompt supplied the relay physics truth table in prose while native arms saw only orthogonalized sensory vectors, HMCR is a **rule-conditioned computation compilation assay** (NOT equal information/exposure with `A1`, and NOT proof of pure pretrained world-knowledge extraction).

---

## 2. Native C++20 Backend Benchmark & Scoped Parity Verification

Retained Python scalar/vectorized references and compile-time MLX/Metal backend alongside the new reusable native C++20 backend ([wp04_kc_arf.hpp](src/native/wp04_kc_arf.hpp), [wp04_kc_arf_lib.cpp](src/native/wp04_kc_arf_lib.cpp), [wp04_kc_cli.cpp](src/native/wp04_kc_cli.cpp), [wp04_kc_cpp_bridge.py](src/wp04_kc_cpp_bridge.py)). Benchmarked on all `128` `compile_train` episodes + `168` CF pairs ([results/wp04_kc_cpp_benchmark.json](results/wp04_kc_cpp_benchmark.json)):

| Backend (Full `A5_compile_combined` Objective) | `sec / job-gen` | `init_loss` diff vs Python `P1` | `15-gen best_loss` diff vs `P1` | `15-gen param_max` diff vs `P1` | Projected `35 jobs × 300 gen` |
|---|---:|---:|---:|---:|---:|
| Python `P1` vectorized (1w) | `0.1209 s` | Reference | Reference | Reference | `21.16 min` |
| Python `P3` vectorized parallel jobs (10w, 1-thread BLAS) | `0.01518 s` | `0.0` | `0.0` | `0.0` | `2.66 min` |
| MLX / Metal GPU `P4` batched `(P, B, N, d)` | `0.0100 s` | `4.17e-5` | `4.69e-3` | — | `1.76 min` |
| **Native C++20 `CPP_10jobs_1t` (Selected)** | **`0.00672 s`** | **`3.62e-8`** | **`1.64e-7`** | **`2.17e-5`** (`A6b`: `9.80e-5`) | **`1.18 min`** |
| Native C++20 `CPP_8t_cand` (single job, 8 threads) | `0.0103 s` | `0.0` vs `CPP_1t` | `0.0` vs `CPP_1t` | `0.0` vs `CPP_1t` | `1.80 min` |

- **Scoped Parity & Certification Disclosures:**
  - `1.64e-7` is the 15-generation `best_loss` difference on `A5`, whereas 15-gen parameter max diff is `2.168e-5` (`A5`) and `9.796e-5` (`A6b`) — fixed-candidate FP32/FP64 parity is verified (`<= 1e-5`), NOT bit-identical long-horizon optimizer trajectory equivalence, and near-boundary threshold ties over 400 generations were not exhaustively stress-tested.
  - Runtime certification scope: **7 `seed101` ARF artifacts** passed isolated Python subprocess verification (`det_diff = 0.0`, `mlx/mlx_lm/torch/transformers/huggingface_hub` blocked) and standalone zero-Python C++20 CLI (`build/wp04_kc_cli`, `det_diff = 0.0`). The C++20 CLI checks fixed config, binary file size, and a synthetic probe twice (it does not validate JSON manifest/SHA-256, run same-episode Python parity, or execute local adaptation — not full portable-runtime conformance).
  - `ARF` is a **synchronous discrete-time dense-affinity receptive-field proxy** (top-K accepted reception), NOT genuinely asynchronous event-driven scheduling.

---

## 3. Primary & Secondary Held-Out Results (5 Seeds, 4 Disjoint Families)

### Accuracy Across Splits (`A0`–`A8`; `25%` is uniform-random reference; fixed combo holdout is non-IID)
| Arm | Supervision | `dev_val` (`n=64`) | `holdout_id` (`n=64`) | `holdout_id_long` (`idle=8`) | **`holdout_comp_ood` (`n=96`, PRIMARY)** | `ood_short` (`idle=0,4`) | `ood_long` (`idle=8`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0_analytic_oracle_fsm` | Known rules (ceiling) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `A8_pooled_shortcut` | Oracle (linear non-recurrent) | `81.2%` | `81.2%` | `81.2%` | **`4.2%`** | `4.2%` | `4.2%` |
| `A7_trained_gru` (`H=29`) | Oracle (`4,122` params) | `100.0%` | `100.0%` | `97.5%` | **`64.6%`** | `60.0%` | `73.8%` |
| `A1_native_scratch` | Oracle (`4,116` params) | `98.4%` | `99.7%` | `82.8%` | **`41.2%`** | `38.4%` | `46.9%` |
| `A2_distill_behavior` | Teacher `p` only | `72.5%` | `73.1%` | `50.3%` | **`34.4%`** | `33.4%` | `36.2%` |
| `A3_compile_depth_geometry` | Teacher `p` + CKA | `72.5%` | `73.1%` | `53.4%` | **`42.1%`** | `40.0%` | `46.3%` |
| `A4_compile_counterfactual` | Teacher `p` + CF | `73.8%` | `76.2%` | `48.7%` | **`38.3%`** | `39.1%` | `36.9%` |
| `A5_compile_combined` | Teacher `p` + CKA + CF | `72.8%` | `75.3%` | `49.1%` | **`39.2%`** | `38.8%` | `40.0%` |
| `A6b_aligned_beh_shuf_aux` | Aligned `p` + shuf (CKA+CF) | `70.9%` | `72.2%` | `48.1%` | **`34.8%`** | `34.1%` | `36.2%` |
| `A6a_full_shuffle` | Full shuffle (diag) | `23.7%` | `23.1%` | `21.6%` | **`28.5%`** | `27.8%` | `30.0%` |

### Paired Hierarchical Seed × Family Bootstrap Contrasts on `holdout_comp_ood`
- **Preregistered Primary Contrasts (ALL FAILED `>= +5.0 pp` & CI > 0):**
  - `A5 vs A1`: **`-2.08 pp` `[-8.33, +4.79]`** | `A5 vs A2`: **`+4.79 pp` `[-0.21, +10.00]`** | `A5 vs A6b`: **`+4.38 pp` `[-0.83, +11.46]`** | `A5 vs A6a`: `+10.63 pp [+1.67, +19.58]` | `A5 vs A7_trained_gru`: **`-25.42 pp` `[-31.04, -17.71]`**.
- **Secondary Exploratory Contrasts (Multiple Arms; 4 Family Clusters × 5 Seeds — NOT Confirmatory):**
  - `A3 vs A2`: **`+7.71 pp` `[+1.04, +14.58]`** (per-seed: `-3.12, +1.04, +15.62, +11.46, +13.54 pp`) — secondary exploratory lead only.
  - `A3 vs A1`: **`+0.83 pp` `[-10.42, +12.08]`** (no established advantage over scratch).
  - `A3 vs A5`: **`+2.92 pp` `[-5.83, +11.88]`** (CI spans zero; cannot assert CF harmed `A3`).
  - `A3 vs A6b`: **`+7.29 pp` `[-0.21, +13.75]`** (CI includes 0; furthermore, `A6b` shuffles BOTH depth + CF objectives, so it is NOT a matched geometry-only control for `A3` — generic regularization cannot be ruled out).
  - `A3 vs A7_trained_gru`: **`-22.50 pp` `[-32.29, -14.17]`**.
  - **Scope on Baselines:** `A7_trained_gru`'s `64.6%` OOD advantage is real for this task and ES optimizer, but is NOT proof that multiplicative gating alone caused it (requires controlled native gating ablation). `A8` linear shortcut failure (`4.2%`) does not exclude nonlinear non-recurrent solutions. Per-seed and per-family OOD accuracy tables are preserved in `results/wp04_kc_raw_audit.json`.

---

## 4. Frozen-Artifact Lesions & Disjoint Online Reversal

- **Frozen-Artifact Lesions on `holdout_comp_ood` (Aggregate Only; No Raw Lesion Rows or Paired CIs):**
  - Disabling reception (`no_reception`): `A1 +15.21 pp`, `A4 +11.46 pp`, `A3 +10.42 pp`, `A5 +8.75 pp`, `A6b +4.17 pp`, `A2 +1.25 pp`, `A6a -0.21 pp`.
  - Disabling slow trace (`no_slow_trace`): `A5 +8.54 pp`, `A4 +6.67 pp`, `A3 +6.46 pp`, `A6b +4.79 pp`, `A1 +1.87 pp`, `A2 +1.67 pp`, `A6a +0.21 pp`.
  - Disabling modulation (`no_modulation`): `A6b +3.96 pp`, `A3/A4 +3.54 pp`, `A5 +2.50 pp`, `A1 +0.42 pp`, `A2 -0.63 pp`, `A6a -2.92 pp`.
  - *Scope:* Shows frozen solutions depend on tested reception/slow-trace pathways (lesions are distribution shift; `A1` scratch reception drop is larger than any compiled arm, so this does NOT prove the teacher uniquely taught reception).
  - *CF Denominator Audit:* `holdout_comp_ood` has `12` flip pairs (`4` families × `3` idle delays × `1` minimal flip pair per family-delay) and `0` same-outcome minimal pairs (`cf_same_invariance_rate = None` — OOD invariance not measured).
- **Disjoint Online Reversal (`144` `reversal_adapt` × `3` passes = `432` feedback steps/seed → `144` frozen `reversal_test` episodes on `2` disjoint families; state reset every episode, no continuous lifetime):**
  - `A5` per-seed (`101..105`): `orig_affected = [50.0, 100.0, 75.0, 50.0, 50.0]%` (mean `65.0%`); `frozen = 0.0%` all seeds; `readout_only = [25.0, 66.7, 25.0, 58.3, 83.3]%` (mean `51.7%`); `full_local = [33.3, 66.7, 33.3, 66.7, 75.0]%` (mean **`55.0%`**, seed SD `20.07 pp`); `pre_unaff = [61.4, 57.6, 60.6, 59.1, 62.9]%` → `full_local_unaff = [71.2, 71.2, 68.9, 66.7, 62.9]%` (mean drop **`-7.88 pp`**, seed SD `4.98 pp`).
  - *Scope:* Negative retention drop reflects accuracy improvement from extra oracle feedback on unchanged states during the `432`-step adaptation stream, not a continuous-lifetime retention proof. Because `readout_only` (`51.7%`) captures nearly all of `full_local` (`55.0%`), adaptation is dominated by classifier readout plasticity rather than deep internal rule change. Family-level reversal CIs are not obtainable from aggregate reversal summaries.

---

## 5. Closeout Decision & Next Direction (No Run Yet)

- **Decision:** Accept engineering delivery (reusable native C++20 backend, Python references, offline MLX teacher pipeline, compact portable artifacts) and record the scientific pilot as **mixed / inconclusive** (both teacher competence gate and primary `A5` gate failed). **Do not scale automatically.**
- **Proposed Follow-Up (WP05-KC, awaiting owner discussion):** (i) genuinely pretrained relational task (or clearly separated rule-conditioned assay) with enforced teacher competence gate; (ii) controlled multiplicative/context-conditioned native receptive gating ablation vs additive `ARF` and `GRU`; (iii) exact geometry-only shuffled-auxiliary control for `A3` (matching CKA weight, plus oracle+CKA to isolate teacher errors); (iv) keep genuine asynchronous event-driven scheduling as a separate scientific variable.
