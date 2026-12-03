# EXP-0007 Execution Report — Semantic Inheritance and Experience-Corrected Latent Dynamics

**Date:** 2026-12-03  
**Status:** PHASE 1 (REPAIRED) + PHASE 2 (REPAIRED & EXPLORATORY 27B DENSE) EXECUTED  
**Branch:** `experiment/exp-0007-semantic-inheritance`  
**Preregistered Spec:** [SPEC.md](SPEC.md) (immutable) · **Manifest:** [manifest.yaml](manifest.yaml) · **Phase 1 Plan:** [configs/locked_plan.yaml](configs/locked_plan.yaml) · **Phase 2 Plan:** [configs/phase2_locked_plan.yaml](configs/phase2_locked_plan.yaml) · **Amendments:** [AMENDMENTS.md](AMENDMENTS.md)  
**Independent Review:** PENDING

---

## 1. Executive Scientific Verdicts (H1–H7)

### Phase 1 Verdicts (Preserved & Qualified)
| Hypothesis | Verdict | Key Quantitative Evidence & Qualification |
|---|---|---|
| **H1 (Phase 1 Transfer)** | **NOT SUPPORTED vs `R0_scratch`** | `R0_scratch` (19-dim clean sensor codes) achieved **`0.923±0.095`** (`S1_gru`), outperforming `R1_intact` (`Qwen/Qwen3-0.6B`, `0.550±0.105`). Whole-description `R2_permuted` (`0.253`) and `R3_random` (`0.262`) destroyed factor sharing. |
| **H2 (Phase 1 Correction)** | **QUALIFIED: Within-Episode Recall Only** | `S2_associative` reached `0.755±0.048`, beating `S1_gru` (`0.436`) and `S3` (`0.503`), but state reset every 9-event episode and non-parametric `S0_lookup` scored **`1.000±0.000`**. Does not establish durable cross-episode prior revision. |
| **H3 (Phase 1 Reciprocal Influence)** | **DEMOTED: Immediate Readout Sensitivity** | Phase 1 `I1`/`I2` intervened at the final probe consumed directly by `head([h,ret,m])`. Replaced by surgical `H7` in Phase 2. |
| **H4 (Frozen Block Recurrence — Repaired)** | **NOT SUPPORTED** | Repaired `h4_probe.py` (`k=0` = 1 full traversal of `layers[14:18]` with exact `model(x)` parity, run `20261203T060548Z-macos-m5-phase1-repair-h4`): `damped_0.2` preserves `top1=1.0` for `k=1..2` (`norm_damped_0.2` up to `k=4`) before collapsing to `0.0` at `k=16, 32` (`norm_ratio=21.69` undamped; `cos_to_h0=0.400` RMS-normalized). |

### Phase 2 Verdicts (Repaired Confirmatory 5-Seed + Exploratory 27B Dense)
| Hypothesis | Verdict | Key Quantitative Evidence & Limitations |
|---|---|---|
| **H5 (Unseen-Entity Transfer & Factor Controls)** | **NOT SUPPORTED** | On genuinely unseen entities (`E6, E7`) and surfaces (`S4, S5`), `R0_scratch_attr` (**oracle-attribute / ground-truth-factor baseline**, receiving exact 9-dim physical variables) achieved **`0.802±0.015`** (`unseen_ent=0.911±0.010`, `S1_gru`). `Qwen/Qwen3-0.6B` `R1_intact` (receiving qualitative English text + one-hot IDs) scored `0.400±0.021` (`S1_gru`) / `0.455±0.050` (`S2`), **failing to beat factor-preserving random `R3_factor_random`** (`0.531±0.064`, `S1_gru`), though beating `R2_factor_shuffled` (`0.291±0.054`). Note: input channels between `R0_scratch_attr` and `R1_intact` are asymmetric, and the flat single-seed (`seed=101`) step curve (`100/500/2000`) alone does not rule out feature/capacity bottlenecks. Exploratory `Qwen3.5-27B-4bit` dense (`0.617` unseen-entity) and `Qwen3.6-35B-A3B-4bit` MoE (`0.759` unseen-entity) improved over `0.6B` and `9B` (`0.154`), but still trailed `R0_scratch_attr`. |
| **H6 (Within-Trial Interference Retention, Frozen Params)** | **PARTIAL (Within-Trial Adaptation; Decays by `D=256..1024`; Long Streams NOT RUN)** | **Scope:** Evaluates frozen-parameter within-trial interference retention, **not** sustained continual learning (`100/1k/10k` streams and reset regimes are **NOT RUN**). At `C=0` (pre-evidence), `S1_gru` (`c0_nat_acc=0.053`, `p_nat=0.079`) and `S2_associative` (`c0_nat_acc=0.060`, `p_nat=0.081`) do **not** start from a natural-world prior (they predict anti-natural outcomes from T2 training), so `C=1` (`0.880` for `S2`) reflects rapid within-trial adaptation to observed labels rather than revising a natural prior. `S2` beat `S0_bounded_16` at `D=16` (`0.613` vs `0.213`) and `S0_bounded_64` at `D=64` (`0.327` vs `0.200`), but all models decayed to `0.187–0.213` by `D=1024`. Crucially, `S0`'s `D=16/64` drop is due to FIFO eviction and `S0_unbounded_nodecay`'s `D=256..1024` drop (`0.333 -> 0.213`) is due to dense softmax dilution over 1,024 distractors, not a fundamental limit of episodic memory. |
| **H7 (Surgical Earlier-Timestep Reciprocal Effect — Repaired)** | **SUPPORTED (Transient `k=1..2` Propagation Only; No Durable Influence)** | Boundary-aligned at `pre_step_4` (self-transplant max diff `< 1e-5`): `I0_sham` = `0.000` at all offsets. `I1_early_ret` (replacing `ret` only at `t=4`) caused `12.7%` flip (`dlogit=1.079`) at `k=1`, decaying to `7.3%` (`k=2`) and **`4.0%` (`final_probe`)**. `I4_early_full_with_prevy` (multi-variable state+memory transplant) caused `35.3%` (`k=1`), `34.7%` (`k=2`), and `67.3%` (`final_probe`). Single-model pathway toggles (`T2 test`): disabling `ret->h` (`0.528` vs `0.720`) or `ret->m` (`0.592`) degraded accuracy (inputs out of training distribution), while `mod_gain` had minimal effect (`0.672` vs `0.720`). |

---

## 2. Executed vs. NOT RUN Matrix

| Condition / Scope | Status | Run ID / Reason |
|---|---|---|
| Phase 1 Confirmatory (`Qwen/Qwen3-0.6B`, 5 seeds) | **EXECUTED** | `runs/20261203T053958Z-macos-m5-confirmatory-primary_qwen3_0.6b/metrics.json` |
| Phase 1 Exploratory `9B-4bit` & `35B-A3B-4bit` (3 seeds) | **EXECUTED** | `runs/20261203T054252Z-...` & `runs/20261203T054509Z-...` |
| Phase 1 Repaired H4 (`k=0` exact parity, `Qwen3-0.6B`) | **EXECUTED** | `runs/20261203T060548Z-macos-m5-phase1-repair-h4/metrics.json` |
| Phase 2 Repaired Confirmatory (H5, H6, H7, 5 seeds) | **EXECUTED** | `runs/20261203T065146Z-macos-m5-phase2-repaired/metrics.json` |
| Phase 2 Exploratory `Qwen3.5-27B-4bit` Dense H5 (3 seeds) | **EXECUTED** | `runs/20261203T065827Z-macos-m5-exploratory-h5-27b-dense/metrics.json` |
| `R4_embedding` (`BAAI/bge-small-en-v1.5`) | **NOT RUN** | `torch` not installed in `.venv` |
| H6 `100 / 1,000 / 10,000` continual learning streams | **NOT RUN** | Deferred to a future EXP; H6 tested within-trial frozen-param interference only |
| H6 `transient_reset_params_retained` & `full_reset` regimes | **NOT RUN** | Deferred alongside continual streaming protocol |

---

## 3. Model Inventory & H5 Cross-Scale Comparison (3 Seeds: `[101, 203, 307]`)

All models verified at `parity_max_diff = 0.0` against `model.model(x)`, with oMLX unloaded (`~900 MB` RSS) and peak process memory `< 24 GiB`.

| Model | Revision / License | Arch / Quant | Hidden / Layers | Extract Time / Peak MiB | `S1_gru` Params | `S1` Test / Unseen-Ent | `S2` Test / Unseen-Ent |
|---|---|---|---|---:|---:|---:|---:|
| `R0_scratch_attr` (oracle factors) | N/A | 9-dim physical | 9 / — | — | 27,972 | **`0.802±0.015`** / **`0.911`** | `0.728±0.076` / `0.840` |
| `Qwen/Qwen3-0.6B` | `c1899de...` / Apache-2.0 | Dense / bf16 | 1024 / 28 | `5.0s` / 1,179 | 93,508 | `0.400±0.021` / `0.401` | `0.455±0.050` / `0.475` |
| `Qwen3.5-9B-MLX-4bit` | `938d891...` / Qwen | Hybrid / 4-bit | 4096 / 32 | `62.9s` / 5,050 | 290,116 | `0.223±0.021` / `0.154` | `0.227±0.015` / `0.203` |
| `Qwen3.5-27B-4bit` | `45797d2...` / Apache-2.0 | Hybrid / 4-bit | 5120 / 64 | `59.2s` / 14,627 | 355,652 | `0.505±0.032` / `0.617` | `0.474±0.014` / `0.585` |
| `Qwen3.6-35B-A3B-4bit` | `38740b8...` / Qwen | MoE (256E/8A) / 4-bit | 2048 / 40 | `56.3s` / 18,728 | 159,044 | `0.534±0.054` / `0.625` | `0.575±0.063` / `0.759` |

*Interpretation:* `Qwen3.5-27B-4bit` (5120-dim) recovers from `9B-4bit`'s collapse (`0.617` vs `0.154` unseen-entity) and beats `0.6B`, but still trails `35B-A3B` MoE (`0.759` on `S2`, 2048-dim) and `R0_scratch_attr` (`0.911`). Larger dense models do not automatically win when raw high-dimensional residual states are linearly projected on small datasets.

---

## 4. Repaired Phase 2 Confirmatory Details (`20261203T065146Z-macos-m5-phase2-repaired`)

### 4.1 H6 Within-Trial Interference & Pre-Evidence Prior (`5 seeds`)
| Model | `C0` Nat Acc / Prob | `C=0` | `C=1` | `C=4` | `D=16` | `D=64` | `D=256` | `D=1024` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_unbounded` (`decay=0.02`) | `0.473 / 0.250` | `0.180` | `1.000` | `1.000` | `1.000` | `0.867` | `0.307` | `0.207` |
| `S0_unbounded_nodecay` (`decay=0.0`) | `0.473 / 0.250` | `0.180` | `1.000` | `1.000` | `1.000` | `0.887` | `0.333` | `0.213` |
| `S0_bounded_16` (FIFO) | `0.473 / 0.250` | `0.180` | `1.000` | `1.000` | `0.213` | `0.207` | `0.227` | `0.207` |
| `S0_bounded_64` (FIFO) | `0.473 / 0.250` | `0.180` | `1.000` | `1.000` | `1.000` | `0.200` | `0.240` | `0.147` |
| `S1_gru` | `0.053 / 0.079` | `0.373` | `0.360` | `0.507` | `0.207` | `0.207` | `0.207` | `0.193` |
| `S2_associative` | `0.060 / 0.081` | `0.273` | **`0.880`** | **`0.907`** | **`0.613`** | **`0.327`** | `0.227` | `0.187` |

### 4.2 H7 Boundary-Aligned Surgical Interventions (`pre_step_4`, `5 seeds`)
- Self-transplant parity (`donor = ep_a` into `ep_a`): `max_abs_diff = 0.0` across all 5 modes.
- `I0_sham`: `0.000 / 0.000` at `k=1, 2, final`.
- `I1_early_ret` (single-variable `ret` at `t=4`): `0.127±0.130` (`dlogit=1.079`) at `k=1` → `0.073±0.064` (`0.619`) at `k=2` → `0.040±0.044` (`0.356`) at `final`.
- `I2_early_mod` (single-variable `m` at `t=4`): `0.073` (`k=1`) → `0.007` (`k=2, final`).
- `I3_early_h` (single-variable `h` at `t=4`): `0.087` (`k=1`) → `0.127` (`k=2`) → `0.047` (`final`).
- `I4_early_full_with_prevy` (multi-variable state+memory+`prev_y`): `0.353` (`k=1`) → `0.347` (`k=2`) → `0.673` (`final`).
- Single-model pathway toggles (`T2 test`): `full_S2=0.720±0.105`, `no_ret_to_h=0.528±0.053`, `no_ret_to_m=0.592±0.070`, `no_mod_gain=0.672±0.108`, `no_ret_to_readout=0.638±0.125`.

---

## 5. Reproducibility & External Artifacts

```bash
.venv/bin/pytest -v experiments/EXP-0007-semantic-inheritance/tests/
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/h4_probe.py
.venv/bin/python experiments/EXP-0007-semantic-inheritance/src/run_phase2_campaign.py
```
External caches (`~/sc_artifacts/EXP-0007/feature_cache/`, outside Git):
- Phase 2 `Qwen/Qwen3-0.6B`: `Qwen--Qwen3-0.6B_110b3d5fa582390b.npz`
- Exploratory `Qwen3.5-27B-4bit` (H5 3-seed): `mlx-community--Qwen3.5-27B-4bit_7beaa11689ea9c17.npz`
- Phase 1 caches: `Qwen--Qwen3-0.6B_731e15b3711c7e0c.npz`, `Qwen3.5-9B-MLX-4bit_731e15b3711c7e0c.npz`, `Qwen3.6-35B-A3B-4bit_731e15b3711c7e0c.npz`.
