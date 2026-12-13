# EXP-0012 SO-13 Wave 3 — Prospective Frozen Specification: Nonlinguistic LLM Activation-Propagation Geometry & Unsupervised Shape-of-Thought Transfer

- **Status:** **PROSPECTIVELY FROZEN PRIOR TO WAVE 3B SEALED RUNS**
- **Provenance:** Motivated by owner guidance on nonlinguistic LLM dynamical inheritance ("learning the shape of thought" without copying architecture or using runtime language) and `ideas/receptive-geometry-and-dynamical-inheritance.md` (I11). Preserves Waves 1 (`afb0ea1`) and 2 (`7a899ee`) 100% verbatim.
- **Wave 3A (Empirical Nonlinguistic LLM Geometry — Completed Across 3 Models / 2 Families / 2 Hosts):**
  - `Qwen/Qwen3-0.6B` (`28L, d=1024`, M5 Pro MPS, `runs/so13_sealed/w3a_qwen3_06b_m5pro.json`)
  - `Qwen/Qwen3-4B` (`36L, d=2560`, x299 RTX 3080 Ti CUDA `bf16`, `runs/so13_sealed/w3a_qwen3_4b_x299.json`)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`24L, d=2048`, x299 RTX 3060 CUDA `bf16`, `runs/so13_sealed/w3a_smollm2_17b_x299.json`)
  - Zero runtime text generation; pure hidden-state layer-to-layer & temporal trajectory geometry.
- **Wave 3B Frozen Source:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so13_w3_shape_of_thought.cpp`
- **Disjoint Sealed Seed Allocation (`n = 16` independent roots, zero overlap with Discovery `219xxx`, Wave 1 `1191xx/1192xx`, Wave 2 `1193xx/1194xx`):**
  - `119501..119508` (`n = 8`) on **M5 Pro** (Apple `clang++ -O3 -std=c++20`)
  - `119509..119516` (`n = 8`) on **x299** (`g++ 15.2.0 -O3 -std=c++20`)

---

## Prospective Hypotheses & Falsifiers (Wave 3B, Pooled `n = 16`)

### H-W3.1 — Unsupervised Developmental Alignment Without Language or Architecture Copying
- **Claim:** During `T_edu = 2,400` ticks of unlabeled abstract sensory exposure (disjoint from the test world, `h_phys = 0`), local 3-factor developmental updates increase each shaped arm's geometric alignment score (`edu_final > edu_init`) while maintaining `16/16` `finite_ok = true` and `washout_resid < 0.05` in the subsequent unseen continuing lifetime.
- **Falsifier:** `edu_final <= edu_init` or any `washout_resid >= 0.05` or non-finite value.

### H-W3.2 — Strict Transfer Test After Complete Teacher Withdrawal (`LLM_ORDERED_SHAPE` vs Controls)
- **Claim (Falsifiable):** After complete withdrawal of the LLM and geometric critic, `LLM_ORDERED_SHAPE` improves unseen continuing-life performance (`ben_vs_haz_gap`, `wo_val_diff_interv / wo_val_diff_sham`, and `wo_holdout_diff_interv / wo_holdout_diff_sham`) above **all three** controls:
  1. `LLM_SHUFFLED_TIME` (exact same LLM vectors, temporally permuted — destroys temporal order),
  2. `RUMINATION_SHAPE` (negative control from LLM repetitive loops),
  3. `NATIVE_SCRATCH` (identical `T_edu = 2,400` exposure, zero geometric critic).
- **Prospective Pass Criteria:** `LLM_ORDERED_SHAPE` exceeds `LLM_SHUFFLED_TIME`, `RUMINATION_SHAPE`, and `NATIVE_SCRATCH` on `ben_vs_haz_gap` (by `>= +0.05`) AND achieves `wo_val_diff_interv >= 2.0 * wo_val_diff_sham`.
- **Falsifier (Equally Valuable Scientific Outcome):** If `LLM_ORDERED_SHAPE` fails to beat `LLM_SHUFFLED_TIME`, `RUMINATION_SHAPE`, or `NATIVE_SCRATCH`, record an **honest prospective falsification** of global scalar trajectory-shape transfer (demonstrating that global autocorrelation/PR statistics alone act primarily as persistence/turnover knobs rather than transferring structured relational dynamics).
