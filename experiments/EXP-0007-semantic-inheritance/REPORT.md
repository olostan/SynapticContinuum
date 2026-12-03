# EXP-0007 Execution Report — Semantic Inheritance and Experience-Corrected Latent Dynamics

**Date:** 2026-12-03  
**Status:** EXECUTED (Confirmatory 5-seed Primary + Exploratory 9B/35B-A3B & H4)  
**Branch:** `experiment/exp-0007-semantic-inheritance`  
**Preregistered Spec:** [SPEC.md](SPEC.md) · **Manifest:** [manifest.yaml](manifest.yaml) · **Locked Plan:** [configs/locked_plan.yaml](configs/locked_plan.yaml) · **Amendments:** [AMENDMENTS.md](AMENDMENTS.md)  
**Independent Review:** PENDING

---

## 1. Executive Scientific Verdicts

| Hypothesis | Verdict | Key Quantitative Evidence |
|---|---|---|
| **H1 (Pretrained Transfer)** | **INCONCLUSIVE / PARTIAL** | `R1_intact` (`Qwen/Qwen3-0.6B` `layer_14::mean_pool`) strongly beats `R2_permuted` and `R3_random` on held-out `T1_test` (`0.550±0.105` vs `0.253±0.043` / `0.262±0.084` for `S1_gru`) and drops to chance (`0.227`) on `T1_arb`. Exploratory `9B-4bit` (`0.661`) and `35B-A3B-4bit` (`0.647`) improve further. **However**, `R0_scratch` (19-dim clean sensor codes alone) achieves `0.923±0.095` because all 8 entities and 6 surfaces appear individually in train and high-dim (1024–4096) frozen features overfit on 28 training pairs. |
| **H2 (Experience Corrects Inherited Priors)** | **SUPPORTED (with S0 caveat)** | On `T2_probe` (4 counter-prior obs + 4 distractors + partial-cue probe), `S2_associative` achieves `0.755±0.048` (`R1_intact`, `0.6B`) with `false_prior_rate = 0.047`, outperforming `S1_gru` (`0.436±0.094`, `false_prior=0.247`) and `S3_no_reciprocal` (`0.503±0.061`), and holding under `no_dt` control (`0.777`). **Caveat:** non-parametric `S0_lookup` achieves `1.000±0.000` via explicit episodic buffering. |
| **H3 (Persistent Reciprocal Influence)** | **SUPPORTED (causal state dependence)** | On `paired_h3` (matched Phase 3 probe & timing), `I0_sham` produces `0.000` flip / `0.000` logit delta. `I1_retrieval_replacement` (`0.527` flip, `dlogit=3.105`), `I3_history_transplant` (`0.693` flip, `dlogit=4.153`), `I2_modulation_ablation` (`0.307` flip), and `I5_feedback_off` (`0.507` flip) cause large downstream shifts, and removing reciprocal feedback (`S3_no_reciprocal`) drops `T2_probe` by `25.2%` (`0.755 -> 0.503`). |
| **H4 (Frozen Block Recurrence — Exploratory)** | **NOT SUPPORTED** | Reapplying frozen `layers[14:18]` of `Qwen/Qwen3-0.6B` (0..32 iterations) causes `36.99×` norm explosion (undamped), `6.50×` norm drift (damped `0.2`), or `cos_to_h0 = 0.084` directional drift (RMS-normalized) with `top1_preserved = 0.0` at `k=32`. |

---

## 2. Machine Discovery & Model Inventory

- **Host:** Apple M5 Pro, 20-core GPU, Metal 4, 64 GiB unified memory (`68,719,476,736` bytes), 432 GiB free disk.
- **OS:** macOS 27.2.1 (Build `26B131`).
- **Runtime:** Python 3.11.15 (`.venv`), `mlx==0.32.4`, `mlx_lm==0.32.2`, `transformers==5.21.0`, `numpy==2.4.6`, `pytest==9.2.0`, `pyyaml==6.0.3`, `huggingface_hub==2.3.0`.
- **oMLX:** `0.8.0rc1` (`omlx-server` RSS ~945 MB, models unloaded prior to all heavy extraction/training).

| Role | Model ID | Revision / Path | Architecture | Params (Total / Active) | Quant | Hidden / Layers | Peak Mem (MiB) | License |
|---|---|---|---|---|---|---|---|---|
| **Primary (Model A)** | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Dense causal LM | 0.6B / 0.6B | bf16 | 1024 / 28 | 1,179.3 | Apache-2.0 |
| **Exploratory (Model B)** | `mlx-community/Qwen3.5-9B-MLX-4bit` | `938d8919941c6e7efd3c7150eff7fe9d12afa631` | Hybrid linear+full attn | 9B / 9B | 4-bit | 4096 / 32 | 5,050.1 | Qwen/Apache |
| **Exploratory (Model C)** | `mlx-community/Qwen3.6-35B-A3B-4bit` | `38740b847e4cb78f352aba30aa41c76e08e6eb46` | Hybrid MoE (256E / 8A) | 35B / 3B | 4-bit | 2048 / 40 | 18,727.9 | Qwen |

*Other cached models inventoried (not run):* `mlx-community/embeddinggemma-2-8bit` (1.2 GB), `BAAI/bge-small-en-v1.5` (128 MB), `sentence-transformers/all-MiniLM-L6-v2` (888 MB), `mlx-community/Qwen3-Coder-Next-4bit` (42 GB, excluded by 24 GiB limit).

---

## 3. MLX Extraction Validation & Feature Geometry

- **Forward-Pass Parity:** Across all three models (`Qwen3-0.6B`, `Qwen3.5-9B-MLX-4bit`, `Qwen3.6-35B-A3B-4bit`), manual layer-by-layer extraction matched `model.model(x)` to **`max_abs_diff = 0.0`**.
- **Anisotropy Discovery:** Raw `Qwen3-0.6B` `layer_14::mean_pool` vectors exhibited `mean_pairwise_cos = 0.9996` due to common-mode residual-stream bias, whereas **train-only standardization** (and centered cosine `0.3129`) exposed the semantic structure.
- **Validation-Only Layer Selection (`seed=11` `S1_gru` `t1_val_bal_acc`):**
  - `embed::mean_pool`: `0.3102`
  - `layer_7::mean_pool` (25%): `0.6343`
  - **`layer_14::mean_pool` (50%): `0.6713`** (locked in `configs/locked_plan.yaml`)
  - `layer_24::mean_pool` (90%): `0.4352`
  - `last_token` across layers: `0.2500`–`0.4074` (dominated by trailing `"."` token).
- **Zero-Teacher-Call Audit:** `tests/test_students_smoke.py` verifies by AST inspection that `src/runner.py` and `src/students.py` never import `mlx_lm` or `src/extractor.py`.

---

## 4. Main Confirmatory Results (`Qwen/Qwen3-0.6B`, 5 Seeds: `[11, 23, 37, 41, 53]`)

Run ID: `20261203T053958Z-macos-m5-confirmatory-primary_qwen3_0.6b` (wall time: `80.13s`).

| Rep | Student | Params | T1 Test Bal Acc | T1 Arb Control | T2 Probe Bal Acc | T2 No-dt | T2 False Prior |
|---|---|---:|---:|---:|---:|---:|---:|
| `R0_scratch` | `S0_lookup` | 0 | `0.250±0.000` | `0.250` | **`1.000±0.000`** | — | `0.000` |
| `R0_scratch` | `S1_gru` | 27,972 | `0.923±0.095` | `0.225` | `0.491±0.043` | `0.464` | `0.200` |
| `R0_scratch` | `S2_associative` | 56,649 | **`0.924±0.099`** | `0.218` | `0.720±0.080` | `0.749` | `0.107` |
| `R0_scratch` | `S3_no_reciprocal` | 56,649 | `0.924±0.099` | `0.218` | `0.513±0.057` | `0.437` | `0.217` |
| `R1_intact` | `S0_lookup` | 0 | `0.250±0.000` | `0.250` | **`1.000±0.000`** | — | `0.000` |
| `R1_intact` | `S1_gru` | 93,508 | `0.550±0.105` | `0.227` | `0.436±0.094` | `0.400` | `0.247` |
| `R1_intact` | `S2_associative` | 122,185 | `0.504±0.097` | `0.228` | **`0.755±0.048`** | `0.777` | **`0.047`** |
| `R1_intact` | `S3_no_reciprocal` | 122,185 | `0.504±0.097` | `0.228` | `0.503±0.061` | `0.545` | `0.130` |
| `R2_permuted` | `S1_gru` | 93,508 | `0.253±0.043` | `0.244` | `0.422±0.098` | `0.425` | `0.240` |
| `R2_permuted` | `S2_associative` | 122,185 | `0.233±0.068` | `0.247` | `0.513±0.142` | `0.546` | `0.213` |
| `R3_random` | `S1_gru` | 93,508 | `0.262±0.084` | `0.289` | `0.301±0.085` | `0.272` | `0.293` |
| `R3_random` | `S2_associative` | 122,185 | `0.226±0.030` | `0.284` | `0.422±0.033` | `0.495` | `0.230` |

### H3 Causal Interventions (`R1_intact`, `paired_h3`, 5 seeds)

| Intervention | `S2_associative` Flip Rate | `S2` Logit Delta | `S2` Acc vs A -> B | `S3_no_reciprocal` Flip Rate |
|---|---:|---:|---:|---:|
| `I0_sham` | `0.000±0.000` | `0.000` | `0.527 -> 0.195` | `0.000±0.000` |
| `I1_retrieval_replacement` | `0.527±0.132` | `3.105` | `0.173 -> 0.696` | `0.333±0.116` |
| `I2_modulation_ablation` | `0.307±0.231` | `2.428` | `0.647 -> 0.211` | `0.393±0.152` |
| `I3_history_transplant` | `0.693±0.092` | `4.153` | `0.073 -> 0.791` | `0.387±0.112` |
| `I5_feedback_off` | `0.507±0.161` | `2.825` | `0.180 -> 0.241` | `0.000±0.000` |

---

## 5. Exploratory Model-Size & Architecture Comparison (3 Seeds: `[11, 23, 37]`)

| Model | Layer / Dim | Extract Time | Peak Mem (MiB) | `R1 S1_gru` T1 | `R1 S2_assoc` T1 | `R1 S1_gru` T2 | `R1 S2_assoc` T2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-0.6B` (Dense) | `layer_14` / 1024 | `5.00s` | 1,179.3 | `0.521` | `0.463` | `0.378` | `0.747` |
| `Qwen3.5-9B-MLX-4bit` (Dense) | `layer_16` / 4096 | `62.90s` | 5,050.1 | **`0.661`** | `0.608` | **`0.560`** | **`0.783`** |
| `Qwen3.6-35B-A3B-4bit` (MoE) | `layer_20` / 2048 | `56.33s` | 18,727.9 | `0.647` | **`0.625`** | `0.474` | `0.739` |

Larger models (`9B-4bit` and `35B-A3B-4bit`) improved `T1` relational transfer by `+12–14%` over `0.6B` despite higher input dimensionality, and `35B-A3B` MoE extracted faster than `9B` dense (`56.3s` vs `62.9s`) due to sparse active parameters (3B), while still trailing `R0_scratch` (`0.964`) when clean sensor IDs are shared.

---

## 6. Exploratory H4: Frozen Pretrained Block Recurrence (`Qwen/Qwen3-0.6B`, `layers[14:18]`)

Run ID: `20261203T054454Z-macos-m5-exploratory-h4` (wall time: `2.45s`).

| Condition | `k=0` Norm / Cos / Top1 | `k=4` Norm / Cos / Top1 | `k=16` Norm / Cos / Top1 | `k=32` Norm / Cos / Top1 |
|---|---|---|---|---|
| `identity_control` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` |
| `undamped` | `1.00 / 1.000 / 1.00` | `4.18 / 0.663 / 0.00` | `16.33 / 0.360 / 0.00` | `36.99 / 0.249 / 0.00` |
| `damped_0.2` | `1.00 / 1.000 / 1.00` | `1.55 / 0.892 / 0.00` | `3.50 / 0.673 / 0.00` | `6.50 / 0.521 / 0.50` |
| `norm_damped_0.2` | `1.00 / 1.000 / 1.00` | `1.00 / 0.871 / 0.00` | `1.00 / 0.392 / 0.00` | `1.00 / 0.084 / 0.00` |
| `random_ortho_0.2` | `1.00 / 1.000 / 1.00` | `0.58 / 0.673 / 0.00` | `0.40 / 0.046 / 0.00` | `0.33 / -0.016 / 0.00` |

---

## 7. Alternative Explanations, Limitations, & Next Steps

1. **Why `R0_scratch` beat `R1_intact` on T1:** In T1, the 19-dim sensor vector uses consistent per-seed entity/surface codes across train and test, so a 64-dim MLP/GRU easily learns the underlying physical rule from 19 dims, whereas 1024–4096-dim frozen LLM features introduce variance that overfits on 28 training pairs. A stricter **zero-shot novel-entity** split (where test entities have *never* been seen in `sensor` codes) would isolate pure semantic transfer without `R0_scratch` shortcutting via shared entity IDs.
2. **Why `S0_lookup` achieved `1.000` on T2:** T2 episodes have length 9 (`4 + 4 + 1`), so an explicit episodic buffer with cosine similarity trivially retrieves the Phase 1 match. Testing longer lifelong streams (100+ distractors, conflicting episodes, capacity limits) is needed to see if `S2_associative` generalizes where `S0_lookup` saturates.
3. **Recommended Next Experiments:**
   - **Test zero-shot novel-entity T1** (unseen sensor codes) with regularized/low-rank `L2` projection to isolate semantic transfer cleanly.
   - **Abandon naive frozen-block looping (H4)** without learned adapters (`L3`/`E003`), as frozen blocks drift/explode rapidly.
   - **Scale T2 to lifelong multi-episode interference** to compare `S2_associative` vs `S0_lookup` under bounded memory.

---

## 8. Reproducibility & Artifact Manifest

```bash
# 1. Run unit, leakage-audit, and smoke tests
.venv/bin/pytest -v experiments/EXP-0007-semantic-inheritance/tests/

# 2. Extract Qwen/Qwen3-0.6B features (offline, outside Git)
.venv/bin/python -c "import sys; sys.path.insert(0,'experiments/EXP-0007-semantic-inheritance'); from src.extractor import extract_features_for_descriptions; from src.run_campaign import collect_all_descriptions; extract_features_for_descriptions('Qwen/Qwen3-0.6B', collect_all_descriptions([11,23,37,41,53]))"

# 3. Run 5-seed confirmatory campaign (zero teacher calls)
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/run_campaign.py --mode confirmatory --cache-npz ~/sc_artifacts/EXP-0007/feature_cache/Qwen--Qwen3-0.6B_731e15b3711c7e0c.npz --cache-meta ~/sc_artifacts/EXP-0007/feature_cache/Qwen--Qwen3-0.6B_731e15b3711c7e0c.meta.json --tag primary_qwen3_0.6b

# 4. Run optional H4 probe
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/h4_probe.py
```

### External Artifacts (Retained Locally Outside Git)
- `Qwen--Qwen3-0.6B_731e15b3711c7e0c.npz` (26 MB, SHA-256: `08b9062578553f8640032710b4af365a1bf05ab55e31662044d7b73b2f5756de`)
- `--Users--olostan--.omlx--models--mlx-community--Qwen3.5-9B-MLX-4bit_731e15b3711c7e0c.npz` (52 MB, SHA-256: `033086349627170b34de826e23e363ff850510f5d18307371a2ac0adfbfa49cc`)
- `--Users--olostan--.omlx--models--mlx-community--Qwen3.6-35B-A3B-4bit_731e15b3711c7e0c.npz` (26 MB, SHA-256: `78a3484eb30012f3229c3c8e05916b3667a38868ab44f392b4e5832495c73145`)
