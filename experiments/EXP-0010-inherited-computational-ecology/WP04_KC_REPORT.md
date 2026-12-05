# EXP-0010 WP04-KC — Knowledge Compilation into Native SC Computational Structures (Audited Pilot Report)

**Verdict:** `MIXED / NEGATIVE FOR PRIMARY GATE — DO NOT SCALE AUTOMATICALLY (READY FOR SCIENTIFIC REVIEW)`  
**Clean Launch Commit:** `ffb6267ee1f57c4ca39b4725479da731e513e0bf` (`git_dirty = false`; `33/33` unit tests passing).  
**Run ID:** `wp04_kc_20261205_032626`  
**Total Wall / Peak Metal:** **`4.74 min` (`284.22 s`)** (`2.45 min` teacher extraction & no-rules ablation + `1.63 min` C++20 compilation of 35 ARF jobs × 400 gens + `0.12 min` C++20 training of 5 GRU jobs × 400 gens + `0.52 min` eval, lesions, disjoint reversal & Python/C++20 runtime certifications); peak **`14.611 GB`** Metal during compile-time extraction only (`< 0.2 GB` during compilation & runtime).  
**Raw Artifact Provenance (host-local; audited via [src/wp04_kc_audit.py](src/wp04_kc_audit.py) → [results/wp04_kc_raw_audit.json](results/wp04_kc_raw_audit.json)):**
- Raw JSONL: `/Users/olostan/c3f_artifacts/exp0010_wp04_kc/wp04_kc_20261205_032626/episodes.jsonl` (`15,360` rows, SHA-256 verified).
- Portable Evidence Bundle (`kc_evidence_bundle_v1`): `97,814 bytes` (`95.5 KB`), `168` minimal counterfactual pairs (`D, C, R, P`), compile-only PCA `recon_rel_l2 = 0.24042`, SHA-256 `3c27ac7cfbb388d9...`.
- Dataset SHA-256: `dataset_sha256` verified deterministic; `dev_val` strictly restricted to `16` seen combinations (`0` OOD combinations); `reversal_adapt` and `reversal_test` strictly disjoint from all other splits.

---

## 1. Executive Summary & Preregistered Gate Outcome

WP04-KC tested whether compiling distributed multi-layer depth profiles and input counterfactual contrasts from a fallible offline teacher (`Qwen3.5-27B-4bit`, `79.7%` compile / `76.6%` dev accuracy, `1.000` global top-1, `0.999` restricted mass) into a discrete-time **Receptive-Field Proxy (`ARF`, `N=16, d=8`, `4,116` params)** improves held-out compositional generalization (`holdout_comp_ood`) and teacher-free online rule reversal beyond matched-budget scratch (`A1`), behavior-only distillation (`A2`), aligned-behavior shuffled-auxiliary control (`A6b`), full-shuffle control (`A6a`), and a parameter-matched trained `GRU` (`A7`, `H=29`, `4,122` params).

### Preregistered Gate Audit ([results/wp04_kc_raw_audit.json](results/wp04_kc_raw_audit.json))
- **Primary OOD Gate (`A5_compile_combined >= +5.0 pp` with 95% hierarchical bootstrap CI excluding 0 vs `A1` AND `A2` AND `A6b`): FAILED.**
  - `A5` (`39.2%`) vs `A1_native_scratch` (`41.2%`): **`-2.08 pp` `[-8.33, +4.79]`** (fails; note `A1` receives 100% oracle hard labels whereas `A2`–`A5` receive only ~79.7%-accurate teacher soft distributions).
  - `A5` (`39.2%`) vs `A2_distill_behavior` (`34.4%`): **`+4.79 pp` `[-0.21, +10.00]`** (positive directional trend, CI touches 0).
  - `A5` (`39.2%`) vs `A6b_aligned_beh_shuf_aux` (`34.8%`): **`+4.38 pp` `[-0.83, +11.46]`** (positive directional trend, CI includes 0).
  - `A5` (`39.2%`) vs `A6a_full_shuffle` (`28.5%`): **`+10.63 pp` `[+1.67, +19.58]`** (CI excludes 0).
- **Notable Secondary Mechanistic Lead (`A3_compile_depth_geometry`):**
  - `A3_compile_depth_geometry` (`42.1%` OOD — teacher behavior + coordinate-free 4-depth-quantile CKA) beat `A2_distill_behavior` (`34.4%`) by **`+7.71 pp` `[+1.04, +14.58]` (95% CI excludes 0)** and slightly exceeded oracle-supervised `A1_native_scratch` (`41.2%`) despite relying solely on a `79.7%`-accurate teacher! Meanwhile, `A6b_aligned_beh_shuf_aux` (`34.8%`) gained nothing over `A2` (`34.4%`), ruling out generic regularization.
- **Honest Conventional Baseline Verdict (`A7_trained_gru` dominates OOD):**
  - Parameter-matched `A7_trained_gru` (`H=29`, `4,122` params, identical 400-gen ES budget & oracle labels) achieved **`100.0%` `dev`/`holdout_id`**, **`97.5%` `holdout_id_long` (`idle=8`)**, and **`64.6%` `holdout_comp_ood`** (`+25.42 pp` `[+17.71, +31.04]` over `A5` and `+23.4 pp` over `A1`).
- **Shortcut & Construct-Validity Diagnostics:**
  - `A8_pooled_shortcut` scored `81.2%` on `dev`/`holdout_id` but collapsed to **`4.2%`** on `holdout_comp_ood`, confirming `holdout_comp_ood` defeats non-recurrent linear shortcuts.
  - `prompt_no_rules` teacher ablation (`64` forwards) dropped teacher `dev` accuracy from `76.6%` to **`50.0%`** (2× chance `25%` from commonsense transmit/invert/block priors, but `26.6 pp` below prose-rule accuracy) — explicitly scoping HMCR as a **rule-conditioned computation compilation assay**, not proof of pure pretrained world-knowledge extraction.
- **Teacher-Free Runtime Certification (All 7 Compiled Arms):** `100%` passed **BOTH** isolated Python subprocess verification (`mlx/mlx_lm/torch/transformers/huggingface_hub` blocked, `det_diff = 0.0`) AND standalone zero-Python C++20 CLI verification (`build/wp04_kc_cli`, `det_diff = 0.0`).

---

## 2. Native C++20 Backend Benchmark & Parity Verification

Before launching the pilot, we implemented a reusable, cache-efficient **native C++20 backend** ([src/native/wp04_kc_arf.hpp](src/native/wp04_kc_arf.hpp), [wp04_kc_arf_lib.cpp](src/native/wp04_kc_arf_lib.cpp), [wp04_kc_cli.cpp](src/native/wp04_kc_cli.cpp), [wp04_kc_cpp_bridge.py](src/wp04_kc_cpp_bridge.py)) preserving exact FP32 ARF proxy laws, FP64 loss/CKA/Adam accumulations, deterministic top-K tie handling, and zero per-tick Python crossings. Benchmarked on all `128` `compile_train` episodes + `168` CF pairs ([results/wp04_kc_cpp_benchmark.json](results/wp04_kc_cpp_benchmark.json)):

| Backend (Full `A5_compile_combined` Objective) | `sec / job-gen` | `init_loss` diff vs Python `P1` | `15-gen best_loss` diff vs `P1` | Projected `35 jobs × 300 gen` |
|---|---:|---:|---:|---:|
| Python `P1` vectorized (1w) | `0.1209 s` | Reference | Reference | `21.16 min` |
| Python `P3` vectorized parallel jobs (10w, 1-thread BLAS) | `0.01518 s` | `0.0` | `0.0` | `2.66 min` |
| MLX / Metal GPU `P4` batched `(P, B, N, d)` | `0.0100 s` | `4.17e-5` | `4.69e-3` | `1.76 min` |
| **Native C++20 `CPP_10jobs_1t` (Selected)** | **`0.00672 s`** | **`3.62e-8`** | **`1.64e-7`** | **`1.18 min`** |
| Native C++20 `CPP_8t_cand` (single job, 8 threads) | `0.0103 s` | `0.0` vs `CPP_1t` | `0.0` vs `CPP_1t` | `1.80 min` |

- `CPP_10jobs_1t` beat BOTH Python `P3` (`2.26×` faster) and MLX/Metal GPU `P4` (`1.49×` faster), achieved **`10⁻⁷` 15-generation trajectory parity** with Python `P1` and **exact `0.0` determinism** across thread/job counts, and executed all `44.8M` pilot episode rollouts (`35` ARF jobs × `400` gens) in **`97.76 s` (`1.63 min`)**.
- Teacher extraction remained strictly at `B=1` (`146.99 s` for `192` primary + `64` no-rules forwards; equal-length `B=2` previously gave only `1.09×` speedup with `0.125` logit / `1.0` residual drift).

---

## 3. Main Held-Out Accuracy & Crossed Composition × Delay Table (5 Seeds)

| Arm | Supervision | `dev_val` (seen) | `holdout_id` (seen, short) | `holdout_id_long` (seen, `idle=8`) | **`holdout_comp_ood` (PRIMARY)** | `ood_short` (`idle=0,4`) | `ood_long` (`idle=8`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0_analytic_oracle_fsm` | Known rules (ceiling) | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `A8_pooled_shortcut` | Oracle (non-recurrent) | `81.2%` | `81.2%` | `81.2%` | **`4.2%`** | `4.2%` | `4.2%` |
| `A7_trained_gru` (`H=29`) | Oracle (`4,122` params) | `100.0%` | `100.0%` | `97.5%` | **`64.6%`** | `60.0%` | `73.8%` |
| `A1_native_scratch` | Oracle (`4,116` params) | `98.4%` | `99.7%` | `82.8%` | **`41.2%`** | `38.4%` | `46.9%` |
| `A2_distill_behavior` | Teacher `p` only | `72.5%` | `73.1%` | `50.3%` | **`34.4%`** | `33.4%` | `36.2%` |
| `A3_compile_depth_geometry` | Teacher `p` + CKA | `72.5%` | `73.1%` | `53.4%` | **`42.1%`** | `40.0%` | `46.3%` |
| `A4_compile_counterfactual` | Teacher `p` + CF | `73.8%` | `76.2%` | `48.7%` | **`38.3%`** | `39.1%` | `36.9%` |
| `A5_compile_combined` | Teacher `p` + CKA + CF | `72.8%` | `75.3%` | `49.1%` | **`39.2%`** | `38.8%` | `40.0%` |
| `A6b_aligned_beh_shuf_aux` | Aligned `p` + shuf aux | `70.9%` | `72.2%` | `48.1%` | **`34.8%`** | `34.1%` | `36.2%` |
| `A6a_full_shuffle` | Full shuffle (diag) | `23.7%` | `23.1%` | `21.6%` | **`28.5%`** | `27.8%` | `30.0%` |

- **Composition vs. Delay Decomposition:** Comparing `holdout_id` (`99.7%` for `A1`) → `holdout_id_long` (`82.8%` for `A1`, `97.5%` for `A7`) → `holdout_ood_short` (`38.4%` for `A1`, `60.0%` for `A7`) shows that the dominant bottleneck for `ARF` is **compositional generalization across unseen 4-way combinations**, NOT idle delay persistence (in fact, `ood_long` slightly exceeded `ood_short` across arms!).

---

## 4. Mechanism Lesions & Disjoint Teacher-Free Online Reversal

### Frozen-Artifact Lesions on `holdout_comp_ood` (Mean Drop vs Intact, 5 Seeds)
| Arm | `no_reception` drop | `no_slow_trace` drop | `no_modulation` drop | `cf_flip_exact` (`n=12` pairs) | Idle quiescence frac (`idle>0`) |
|---|---:|---:|---:|---:|---:|
| `A1_native_scratch` | **`+15.21 pp`** | `+1.87 pp` | `+0.42 pp` | `0.000` | `0.089` |
| `A2_distill_behavior` | `+1.25 pp` | `+1.67 pp` | `-0.63 pp` | `0.217` | `0.175` |
| `A3_compile_depth_geometry` | **`+10.42 pp`** | **`+6.46 pp`** | `+3.54 pp` | **`0.283`** | `0.193` |
| `A4_compile_counterfactual` | **`+11.46 pp`** | **`+6.67 pp`** | `+3.54 pp` | `0.217` | `0.062` |
| `A5_compile_combined` | **`+8.75 pp`** | **`+8.54 pp`** | `+2.50 pp` | `0.150` | `0.147` |
| `A6b_aligned_beh_shuf_aux` | `+4.17 pp` | `+4.79 pp` | `+3.96 pp` | `0.117` | `0.183` |
| `A6a_full_shuffle` | `-0.21 pp` | `+0.21 pp` | `-2.92 pp` | `0.000` | `0.267` |

*(Disclosure: the 8 sparse `OOD_COMBINATIONS` contain `12` flip pairs and `0` same-outcome minimal pairs, so `cf_same_invariance_rate` is `None` on `holdout_comp_ood`.)*

- **Mechanistic Takeaway:** Unlike `A2` (`+1.25 pp` reception drop), `A3`/`A4`/`A5` rely causally on **both** indirect top-K receptive communication (`+8.75` to `+11.46 pp` drop when lesioned) and slow residual traces (`+6.46` to `+8.54 pp` drop). Local modulation contributes a smaller effect (`+2.50` to `+3.54 pp`).

### Disjoint Online Reversal (`reversal_adapt` → Frozen `reversal_test`, 5 Seeds)
| Arm | Pre-change orig affected | Reversed acc (`frozen` / `readout_only` / `full_local`) | Unaffected post (`full_local`) | Unaffected drop (`readout_only` / `full_local`) |
|---|---:|---|---:|---|
| `A1_native_scratch` | `50.0%` | `0.0%` / `45.0%` / `51.7%` | `79.8%` | `-1.36 pp` / `+1.21 pp` |
| `A2_distill_behavior` | `66.7%` | `0.0%` / `51.7%` / `53.3%` | `65.5%` | `-6.21 pp` / `-7.12 pp` |
| `A3_compile_depth_geometry` | `63.3%` | `0.0%` / `31.7%` / `33.3%` | `67.7%` | `-7.27 pp` / `-6.67 pp` |
| `A5_compile_combined` | `65.0%` | `0.0%` / `51.7%` / `55.0%` | `68.2%` | `-8.94 pp` / `-7.88 pp` |
| `A6b_aligned_beh_shuf_aux` | `55.0%` | `0.0%` / `43.3%` / `31.7%` | `68.0%` | `-9.55 pp` / `-9.09 pp` |

- **Honest Attribution:** Online eligibility adaptation achieves strong reversal recovery (`0.0% → 51.7%–55.0%`) with zero catastrophic forgetting on unaffected heldout families (negative drop means unaffected accuracy actually improved from environment feedback). However, **`readout_only` captures nearly all of `full_local`'s gain** (`51.7%` vs `55.0%` on `A5`), indicating adaptation is currently dominated by classifier readout plasticity rather than deep internal rule rewriting.

---

## 5. Conclusions & Next Scientific Decisions

1. **Do NOT scale to a 6–8h overnight campaign** under the current `ARF` proxy + `A5` objective: the preregistered primary gate failed, and a parameter-matched `GRU` (`A7`, `64.6%` OOD) outperformed the current `ARF` proxy (`39.2%–42.1%` OOD) by `> 22 pp`.
2. **Two Concrete Scientific Leads Worth Investigating Next (if authorized):**
   - **Why `GRU` beat `ARF` on compositional OOD (`64.6%` vs `41.2%`):** `ARF`'s additive `a + u_rec + 0.5*r` transition lacks multiplicative gating between context/coupler state and incoming trigger pulses. Testing **multiplicative/bilinear receptive gating** in the native C++20 substrate (which now runs 35 jobs × 400 gens in `1.6 min`!) is a cheap, high-leverage hypothesis.
   - **Why `A3_compile_depth_geometry` beat `A2` by `+7.71 pp` `[+1.04, +14.58]` while `A6b` did not (`+0.4 pp`):** Coordinate-free depth-profile CKA transferred genuine relational geometry from a fallible `79.7%` teacher without copying layer coordinates, whereas adding noisy input-CF deltas in `A5` slightly diluted it (`42.1% → 39.2%`).
3. **Reusable Foundation Delivered:** Native C++20 backend (`10⁻⁷` parity, `1.63 min` for `44.8M` rollouts), standalone zero-Python C++20 CLI verifier, compact portable artifacts (`17.8 KB` weights, `95.5 KB` evidence bundle), and audited raw evidence pipeline.
