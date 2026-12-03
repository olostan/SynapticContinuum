# EXP-0007 Execution Report — Semantic Inheritance and Experience-Corrected Latent Dynamics

**Date:** 2026-12-03  
**Status:** PHASE 1 (REPAIRED) + PHASE 2 (CONFIRMATORY & EXPLORATORY) EXECUTED  
**Branch:** `experiment/exp-0007-semantic-inheritance`  
**Preregistered Spec:** [SPEC.md](SPEC.md) (immutable) · **Manifest:** [manifest.yaml](manifest.yaml) · **Phase 1 Plan:** [configs/locked_plan.yaml](configs/locked_plan.yaml) · **Phase 2 Plan:** [configs/phase2_locked_plan.yaml](configs/phase2_locked_plan.yaml) · **Amendments:** [AMENDMENTS.md](AMENDMENTS.md)  
**Independent Review:** PENDING

---

## 1. Executive Scientific Verdicts (H1–H7)

### Phase 1 Verdicts (Preserved & Qualified After Review)
| Hypothesis | Verdict | Key Quantitative Evidence & Qualification |
|---|---|---|
| **H1 (Phase 1 Transfer)** | **NOT SUPPORTED vs `R0_scratch`** | `R0_scratch` (19-dim clean sensor codes) achieved **`0.923±0.095`** (`S1_gru`), outperforming `R1_intact` (`Qwen/Qwen3-0.6B`, `0.550±0.105`). Whole-description `R2_permuted` (`0.253`) and `R3_random` (`0.262`) destroyed factor sharing, so `R1 > R2/R3` did not isolate conceptual transfer. |
| **H2 (Phase 1 Correction)** | **QUALIFIED: Within-Episode Recall Only** | `S2_associative` reached `0.755±0.048` (`false_prior=0.047`), beating `S1_gru` (`0.436`) and `S3` (`0.503`), but state reset every 9-event episode and non-parametric `S0_lookup` scored **`1.000±0.000`**. Does not establish durable cross-episode prior revision. (`obs_to_06` indexing repaired in `src/runner.py`.) |
| **H3 (Phase 1 Reciprocal Influence)** | **DEMOTED: Immediate Readout Sensitivity** | Phase 1 `I1`/`I2` intervened at the final probe consumed directly by `head([h,ret,m])`, and `I5`/`S3` altered whole-episode gain/training. Replaced by surgical `H7` in Phase 2. |
| **H4 (Frozen Block Recurrence — Repaired)** | **NOT SUPPORTED** | Repaired `h4_probe.py` (`k=0` = 1 full traversal of `layers[14:18]` with exact `model(x)` parity, run `20261203T060548Z-macos-m5-phase1-repair-h4`): `damped_0.2` preserves `top1=1.0` for `k=1..2` (`norm_damped_0.2` up to `k=4`), then collapses to `top1=0.0` at `k=16, 32` (`norm_ratio=21.69` undamped; `cos_to_h0=0.400` RMS-normalized). |

### Phase 2 Verdicts (New Confirmatory 5-Seed & Exploratory Evidence)
| Hypothesis | Verdict | Key Quantitative Evidence |
|---|---|---|
| **H5 (Unseen-Entity Transfer & Factor Controls)** | **NOT SUPPORTED** | On genuinely unseen entities (`E6, E7`) and surfaces (`S4, S5`), `R0_scratch_attr` (fair 9-dim physical attributes) achieved **`0.802±0.015`** (`unseen_ent=0.911±0.010`, `S1_gru`). `Qwen/Qwen3-0.6B` `R1_intact` scored `0.400±0.021` (`S1_gru`) / `0.455±0.050` (`S2`), **failing to beat factor-preserving random `R3_factor_random`** (`0.531±0.064`, `S1_gru`), though beating `R2_factor_shuffled` (`0.291±0.054`). Validation step curves (`100/500/2000`) confirmed this is not undertraining. Exploratory `Qwen3.6-35B-A3B-4bit` MoE improved `S2` unseen-entity accuracy to `0.759±0.047` (still below `R0_scratch_attr` `0.840`). `R4_embedding` (`BAAI/bge-small-en-v1.5`) was **NOT RUN** (`torch` not installed in `.venv`). |
| **H6 (Sustained Streaming Correction & Retention)** | **PARTIAL (Beats Bounded `S0` at `D=16..64`, Decays at `D=256..1024`)** | `S2_associative` adapted in **1 contradiction** (`0.333 -> 0.827`, vs `S1_gru` `0.273 -> 0.387`) and outperformed capacity-bounded `S0_bounded_16` at `D=16` (`0.587` vs `0.213`) and `S0_bounded_64` at `D=64` (`0.380` vs `0.200`). However, all parametric models decayed to near-chance (`0.253–0.273`) by `D=256–1024` distractors. |
| **H7 (Surgical Earlier-Timestep Reciprocal Effect)** | **SUPPORTED (Transient `k=1..2` & Pathway Ablation; Decays by `k=4` Unless Memory Transplanted)** | Intervening **only** at `t_iv=4` with unmodified readout and identical `t=5..8` inputs: `I0_sham` gave `0.000` flip/dlogit at all offsets. `I1_early_ret` (replacing `ret` only) caused `17.3%` flip (`dlogit=0.963`) at `k=1`, decaying to `8.0%` (`k=2`) and `5.3%` (`final_probe`). `I4_early_full_with_prevy` caused `38.0%` (`k=1`), `34.7%` (`k=2`), and `58.7%` (`final_probe`). On the **same** trained `S2`, disabling `ret->h` dropped `T2` accuracy by `-12.3%` (`0.656 -> 0.533`), `ret->m` by `-8.9%` (`0.567`), `ret->readout` by `-9.7%` (`0.559`), while `mod_gain` had zero effect (`0.657`). |

---

## 2. Machine Discovery, Model Inventory & Reproducibility Audits

- **Host:** Apple M5 Pro, 20-core GPU, Metal 4, 64 GiB unified memory, macOS 27.2.1 (`26B131`).
- **Runtime:** Python 3.11.15 (`.venv`), `mlx==0.32.4`, `mlx_lm==0.32.2`, `transformers==5.21.0`, `numpy==2.4.6`, `pytest==9.2.0`, `pyyaml==6.0.3`, `huggingface_hub==2.3.0`.
- **oMLX:** `0.8.0rc1` (`omlx-server` RSS ~903–945 MB, unloaded during all heavy runs).

| Role | Model ID | Revision | Arch / Quant | Hidden / Layers | Peak Mem (MiB) |
|---|---|---|---|---|---|
| **Primary (Model A)** | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Dense / bf16 | 1024 / 28 | 1,179.3 |
| **Exploratory (Model B)** | `mlx-community/Qwen3.5-9B-MLX-4bit` | `938d8919941c6e7efd3c7150eff7fe9d12afa631` | Hybrid / 4-bit | 4096 / 32 | 5,050.1 |
| **Exploratory (Model C)** | `mlx-community/Qwen3.6-35B-A3B-4bit` | `38740b847e4cb78f352aba30aa41c76e08e6eb46` | MoE (256E/8A) / 4-bit | 2048 / 40 | 18,727.9 |

- **Audits Passed (`10/10` pytest):**
  - Cache keys & load validation enforce `(model_id, revision, layer_fractions, pooling_modes, extractor_code_sha256, desc_sha256)` (`test_extractor.py` verifies stale-cache rejection).
  - Runtime teacher-call audit blocks `mlx_lm.load` during student training/eval (`test_students_smoke.py`).
  - Zero entity/paraphrase overlap and deliberate leak-fixture tests (`test_world_and_leakage.py`, `test_phase2.py`).

---

## 3. Phase 1 Evidence (Preserved + Repaired H4)

- **Original Phase 1 Confirmatory (`Qwen/Qwen3-0.6B`, 5 seeds, `80.13s`):** `runs/20261203T053958Z-macos-m5-confirmatory-primary_qwen3_0.6b/metrics.json` (preserved unchanged).
- **Exploratory 9B & 35B-A3B Screening (3 seeds):** `runs/20261203T054252Z-macos-m5-screening-exploratory_qwen3.5_9b_4bit/metrics.json` and `runs/20261203T054509Z-macos-m5-screening-exploratory_qwen3.6_35b_a3b_4bit/metrics.json`.
- **Repaired H4 (`k=0` = 1 full traversal of `layers[14:18]`, exact `model(x)` parity):** `runs/20261203T060548Z-macos-m5-phase1-repair-h4/metrics.json` (`1.82s`). Original buggy H4 run (`20261203T054454Z-macos-m5-exploratory-h4`) retained for provenance.

| H4 Condition | `k=0` Norm / Cos / Top1 | `k=2` Norm / Cos / Top1 | `k=4` Norm / Cos / Top1 | `k=16` Norm / Cos / Top1 | `k=32` Norm / Cos / Top1 |
|---|---|---|---|---|---|
| `identity_control` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` | `1.00 / 1.000 / 1.00` |
| `undamped` | `1.00 / 1.000 / 1.00` | `1.90 / 0.912 / 0.50` | `2.84 / 0.819 / 0.00` | `9.88 / 0.491 / 0.00` | `21.69 / 0.361 / 0.00` |
| `damped_0.2` | `1.00 / 1.000 / 1.00` | `1.17 / 0.991 / 1.00` | `1.34 / 0.972 / 0.75` | `2.46 / 0.838 / 0.00` | `4.16 / 0.693 / 0.00` |
| `norm_damped_0.2` | `1.00 / 1.000 / 1.00` | `1.00 / 0.990 / 0.75` | `1.00 / 0.967 / 1.00` | `1.00 / 0.719 / 0.00` | `1.00 / 0.400 / 0.00` |
| `random_ortho_0.2` | `1.00 / 1.000 / 1.00` | `0.70 / 0.890 / 0.00` | `0.58 / 0.674 / 0.00` | `0.40 / 0.054 / 0.00` | `0.34 / -0.001 / 0.00` |

---

## 4. Phase 2 Confirmatory Results (`seeds: [101, 203, 307, 401, 503]`, `51.45s`)

Run ID: `runs/20261203T060919Z-macos-m5-phase2-confirmatory/metrics.json`.

### 4.1 H5: Unseen-Entity Generalization & Factor-Preserving Controls (`steps=500`)
Validation step curve (`seed=101`, `S1_gru` `val_bal_acc`) was identical at `100 / 500 / 2,000` steps (`R0_scratch_attr: 0.7897`, `R1_intact: 0.3808`, `R3_factor_random: 0.5333 -> 0.6000 -> 0.6000`), ruling out undertraining.

| Representation | Student | Params | Test Bal Acc | Unseen-Entity Bal Acc |
|---|---|---:|---:|---:|
| `R0_scratch_attr` (9-dim attrs) | `S1_gru` | 27,972 | **`0.802±0.015`** | **`0.911±0.010`** |
| `R0_scratch_attr` (9-dim attrs) | `S2_associative` | 56,649 | `0.728±0.076` | `0.840±0.036` |
| `R0_scratch_id` (raw IDs only) | `S1_gru` | 27,972 | `0.535±0.064` | `0.463±0.113` |
| `R1_intact` (`Qwen3-0.6B`) | `S1_gru` | 93,508 | `0.400±0.021` | `0.401±0.029` |
| `R1_intact` (`Qwen3-0.6B`) | `S2_associative` | 122,185 | `0.455±0.050` | `0.475±0.071` |
| `R2_factor_shuffled` | `S1_gru` | 93,508 | `0.291±0.054` | `0.284±0.103` |
| `R3_factor_random` | `S1_gru` | 93,508 | `0.531±0.064` | `0.516±0.050` |
| `R3_factor_random` | `S2_associative` | 122,185 | `0.387±0.034` | `0.397±0.079` |

**Exploratory 3-seed H5 (`[101, 203, 307]`):** `Qwen3.5-9B-4bit` (`4096-dim`) collapsed (`S1_gru` `test=0.223±0.021`, `unseen_ent=0.154±0.035`), while `Qwen3.6-35B-A3B-4bit` MoE (`2048-dim`) reached `0.534±0.054` (`S1_gru`, `unseen_ent=0.625±0.042`) and `0.575±0.063` (`S2_associative`, `unseen_ent=0.759±0.047`).

### 4.2 H6: Contradiction Curve (`0..8`) & Long-Interference Sweep (`0..1024` Distractors)

| Model | `C=0` (Prior) | `C=1` | `C=2` | `C=4` | `C=8` | `D=0` | `D=4` | `D=16` | `D=64` | `D=256` | `D=1024` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_unbounded` | `0.180` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.953` | `0.460` | `0.207` |
| `S0_bounded_16` | `0.180` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.213` | `0.220` | `0.240` | `0.207` |
| `S0_bounded_64` | `0.180` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.200` | `0.233` | `0.140` |
| `S1_gru` | `0.273` | `0.387` | `0.653` | `0.753` | `0.773` | `0.753` | `0.620` | `0.427` | `0.313` | `0.333` | `0.260` |
| `S2_associative` | `0.333` | **`0.827`** | `0.820` | `0.787` | `0.787` | `0.787` | `0.713` | **`0.587`** | **`0.380`** | `0.273` | `0.253` |

### 4.3 H7: Surgical Earlier-Timestep Interventions (`t_iv=4`) & Single-Model Pathway Toggles

| Intervention at `t_iv=4` | `k=1` (`t=5`) Flip / dLogit | `k=2` (`t=6`) Flip / dLogit | `final_probe` Flip / dLogit |
|---|---|---|---|
| `I0_sham` | `0.000 / 0.000` | `0.000 / 0.000` | `0.000 / 0.000` |
| `I1_early_ret` (only `ret`) | `0.173±0.083 / 0.963` | `0.080±0.061 / 0.646` | `0.053±0.038 / 0.312` |
| `I2_early_mod` (only `m`) | `0.120±0.051 / 0.621` | `0.040±0.028 / 0.379` | `0.033±0.041 / 0.183` |
| `I3_early_h` (only `h`) | `0.060±0.015 / 0.491` | `0.047±0.018 / 0.459` | `0.047±0.051 / 0.317` |
| `I4_early_full_with_prevy` | `0.380±0.069 / 2.115` | `0.347±0.107 / 1.899` | `0.587±0.227 / 2.991` |

**Single-model pathway toggles (`T2 test`):** `full_S2 = 0.656±0.097`, `no_mod_gain = 0.657±0.112`, `no_ret_to_h = 0.533±0.123`, `no_ret_to_m = 0.567±0.035`, `no_ret_to_readout = 0.559±0.055`.

---

## 5. Limitations & Prioritized Next Experiments

1. **Frozen LLM features vs structured attributes:** High-dimensional frozen causal-LM residual states (`1024–4096`-dim) did not beat compact observable attributes (`R0_scratch_attr`) or factor-preserving random vectors (`R3_factor_random`) on unseen-entity generalization. Next: test **low-rank bottlenecked / contrastive semantic distillation** rather than direct linear projection of raw hidden states.
2. **Long-horizon retention:** `S2_associative` beats capacity-bounded `S0` at `D=16..64` distractors, but decays to chance by `D=256..1024`. Next: test **consolidation / slow weight plasticity** (`E003`-style fast/slow weights) for 1,000+ distractor retention.
3. **Abandon naive frozen-block looping (H4):** Confirmed negative even with exact `k=0` parity.

---

## 6. Reproducibility & External Artifact Manifest

```bash
.venv/bin/pytest -v experiments/EXP-0007-semantic-inheritance/tests/
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/h4_probe.py
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/run_phase2_campaign.py
```
External caches (`~/sc_artifacts/EXP-0007/feature_cache/`, outside Git):
- Phase 2 `Qwen/Qwen3-0.6B` cache: `Qwen--Qwen3-0.6B_110b3d5fa582390b.npz`
- Phase 1 caches: `Qwen--Qwen3-0.6B_731e15b3711c7e0c.npz` (`08b906257855...`), `Qwen3.5-9B-MLX-4bit_731e15b3711c7e0c.npz` (`033086349627...`), `Qwen3.6-35B-A3B-4bit_731e15b3711c7e0c.npz` (`78a3484eb300...`).
