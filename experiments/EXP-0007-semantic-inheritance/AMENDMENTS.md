# EXP-0007 Protocol Amendments (Exploratory Extensions)

**Date:** 2026-12-03  
**Status:** Exploratory additions preserving preregistered `Qwen/Qwen3-0.6B` primary condition.

1. **Exploratory Model B (`mlx-community/Qwen3.5-9B-MLX-4bit`):**
   - Cached locally (`938d8919941c6e7efd3c7150eff7fe9d12afa631`, 5.6 GB, 4-bit quantized, hybrid `linear_attention` + `full_attention`, 32 layers, `hidden_size=4096`).
   - Added as an exploratory larger-dense comparison under matched student architecture (`d_proj=64`, `t1_steps=250`, `t2_steps=250`) and 3 screening seeds `[11, 23, 37]`.
   - Does **not** replace `Qwen/Qwen3-0.6B` as the preregistered primary reference.

2. **Exploratory Model C (`mlx-community/Qwen3.6-35B-A3B-4bit`):**
   - Cached locally (`38740b847e4cb78f352aba30aa41c76e08e6eb46`, 19 GB, 4-bit quantized, MoE 256 experts / 8 active, 40 layers, `hidden_size=2048`).
   - Added as an exploratory MoE comparison on 3 screening seeds `[11, 23, 37]` if memory remains below 24 GiB.

3. **Exploratory R4 Embedding Control (`BAAI/bge-small-en-v1.5` / `mlx-community/embeddinggemma-2-8bit`):**
   - Cached locally; evaluated as an exploratory sentence-embedding control (`R4_embedding`) alongside the primary causal-LM comparisons.

---

## 4. Phase 1 Validity Repairs & Verdict Qualifications (2026-12-03)

Following independent Principal Researcher review of commit `013ffbbc`:
- **H2 qualification:** Original Phase 1 T2 (`20261203T053958Z-macos-m5-confirmatory-primary_qwen3_0.6b`) resets student state every 9-event episode and `S0_lookup` achieves `1.000`. That evidence is qualified as **within-episode counter-prior recall**, not durable cross-episode knowledge revision. `obs_to_06` indexing in `src/runner.py` was corrected so post-observation predictions (`logits[:, 1:p1_len+1, :]`) are scored after `1..k` observations.
- **H3 qualification:** Original Phase 1 interventions `I1`/`I2` acted at the final probe consumed directly by `head([h,ret,m])`, measuring immediate readout sensitivity rather than future reciprocal influence. Phase 1 H3 is demoted to **causally consequential current state/readout**; true temporal reciprocity is tested separately in Phase 2 (`H7`).
- **H4 repair:** Original `h4_probe.py` skipped `layers[14:18]` at `k=0`. Repaired in `h4_probe.py` (`k=0` = 1 full traversal of `layers[14:18]` with exact `model(x)` logits parity) and re-executed as `runs/20261203T060548Z-macos-m5-phase1-repair-h4/metrics.json`. Original run retained as historical evidence.
- **Reproducibility & audits:** `src/extractor.py` cache keys and load validation now enforce `model_id`, `revision`, `layer_fractions`, `pooling_modes`, `extractor_code_sha256`, and `desc_sha256`. Added runtime `mlx_lm.load` blocking test and stale-cache rejection test.

---

## 5. Phase 2 Preregistered Hypotheses & Protocol (2026-12-03)

Preserving `SPEC.md` immutable. Phase 2 uses independently seeded held-out worlds (`seeds: [101, 203, 307, 401, 503]`):

- **H5 (Semantic Transfer & Sample Efficiency):** Given genuinely **unseen entities/surfaces** in `test` (raw IDs never seen in `train`) alongside fair observable physical attributes (`R0_scratch_attr`), frozen pretrained features (`R1_intact`: `Qwen/Qwen3-0.6B`, exploratory `Qwen3.5-9B-4bit`, `Qwen3.6-35B-A3B-4bit`, and embedding control `BAAI/bge-small-en-v1.5`) improve sample efficiency or held-out generalization over `R0_scratch_attr`, factor-preserving shuffled (`R2_factor_shuffled`), and factor-preserving random (`R3_factor_random`) controls.
- **H6 (Sustained Experience-Driven Correction & Retention):** In a streaming, independently scored world (`100 / 1,000 / 10,000` events) with `0 / 1 / 2 / 4 / 8` contradictory observations and an interference sweep (`0, 4, 16, 64, 256, 1,024` distractors), an inherited prior can be revised by direct counterevidence and retained across long interference without LLM calls, compared against bounded episodic retrieval (`S0_bounded`, capacity `M=16, 64`), `S1_gru`, and `uninterrupted` vs `transient_reset` vs `full_reset` controls.
- **H7 (Surgical Earlier-Timestep Reciprocal Causal Effect):** Intervening at an earlier timestep `t_iv` on a single prespecified component (`ret`, `m`, `h`, or full state with `prev_y` restored), followed by `k >= 1` normal intervening updates with identical sensory inputs and unmodified readout head, causally alters later predictions/retrieval/updates beyond `I0_sham`, isolated via independent pathway toggles (`ret_to_h`, `ret_to_m`, `mod_gain`, `ret_to_readout`).

---

## 6. Phase 2 Review Repairs & 27B Dense Exploratory Comparison (2026-12-03)

Following Principal Researcher review `6164716849` on commit `12c1b52`:
- **H7 state-boundary repair (`src/phase2_runner.py`):** `step_episode_surgical` now captures and injects `(h, r_fast, r_slow, m, mem_keys, mem_vals, prev_y)` at the exact same `pre_step_4` boundary (and `ret` immediately after `_retrieve` at `t=4`). Self-transplant (`donor=ep_a` into `ep_a`) is verified at `< 1e-5` max diff in `tests/test_phase2.py`.
- **Train-only feature standardization:** `run_h6_streaming_eval` and `run_h7_surgical_eval` now compute feature mean/std strictly from `t2["train"]` descriptions (removing transductive normalization).
- **H6 scope & controls:** H6 is explicitly qualified as **within-trial interference retention with frozen parameters** (not sustained continual learning); `100/1,000/10,000` streams and `transient_reset_params_retained`/`full_reset` regimes are marked **NOT RUN**. Added `S0_unbounded_nodecay` (`recency_decay=0.0`) and `C=0` `natural_outcome` prior calibration.
- **Exploratory 27B dense model (`mlx-community/Qwen3.5-27B-4bit`, Apache-2.0):** Added 3-seed H5 comparison (`runs/20261203T065827Z-macos-m5-exploratory-h5-27b-dense/metrics.json`) against `0.6B`, `9B-4bit`, and `35B-A3B-4bit` MoE.
