# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 6 (Real Pixel-Composed Multi-Object CIFAR-10 CLIP World)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110601..110616`
- **Source File:** `src/so10_e4_pixel_clip_life.cpp` (compiled `-O3 -std=c++20 -Wall -Wextra`, 0 warnings)
- **Dataset Recipe:** `configs/datasets/ds_so10_e6_pixel_composed_clip.yaml` (real 64x64 RGB pixel collages, fail-closed SHA-256 verified in binary)
- **Discovery Roots Used (disjoint):** `19811..19814`
- **Sealed Holdout Roots (untouched):**
  - `110601..110608` (`n = 8`): M5 Pro (ARM64 macOS) + Lenobox (x86_64 Linux parity)
  - `110609..110616` (`n = 8` **additional disjoint roots**): Gamian (x86_64 WSL2 Linux) — **16 genuinely independent untouched roots total**!
- **PI #7524079613 Critique #2 Directly Addressed:**
  1. Real `64x64` RGB pixel collages `[Obj_A | BG_Distractor]` encoded by frozen pinned CLIP (`comp_fg_centroid_cos = 0.0662`), ZERO sum-of-embeddings shortcut.
  2. ZERO `is_salient_event` oracle flag (endogenous frame-change salience detection).
  3. Temporal-order-only `UNIFIED_HFC_SHUF_ORDER_KEEP_VALENCE` (preserves exact valence events `v_ext`).
  4. Equal delayed-naming text training for `EXPLICIT_GRAPH_EQUAL` and `CONTINUOUS_LINEAR_EQUAL`, plus multi-exemplar `ENCODER_ONLY_NN`.
  5. Real runtime `std::isfinite` verification over all weight arrays.

---

## Prospective Hypotheses, Floors & Falsifiers (`110601..110616`)

| Hypothesis | Prospective Floor (Mean across `n = 8` roots per split) | Falsifier |
|---|---|---|
| **H-E6.1 (Real Pixel-Composed Multi-Object Scenes & Endogenous Salience):** `UNIFIED_PC_FIELD` (true zero K/V target bank!) beats `UNIFIED_PC_FIELD_NO_REST`, `EXPLICIT_GRAPH_EQUAL`, `CONTINUOUS_LINEAR_EQUAL`, `ENCODER_ONLY_NN`, and `SHUF_ORDER_KEEP_VALENCE` on real single-image async 2-hop (`ASYNC_2H`), real `64x64` pixel collages (`PIX_COMP`), and equal delayed naming (`LATE_TXT`). | `UNIFIED_PC_FIELD`: `ASYNC_2H >= 0.60`, `PIX_COMP >= 0.42` (and `>= +0.30` over `EXPLICIT_GRAPH_EQUAL`, `>= +0.10` over `CONTINUOUS_LINEAR_EQUAL`), `LATE_TXT >= 0.72` (and `>= +0.15` over `CONTINUOUS_LINEAR_EQUAL` and `EXPLICIT_GRAPH_EQUAL`); `NO_REST <= 0.15`, `ENCODER_ONLY_NN <= 0.20`. | Fails if `EXPLICIT_GRAPH_EQUAL` or `CONTINUOUS_LINEAR_EQUAL` matches `UNIFIED_PC_FIELD` on `PIX_COMP` or `LATE_TXT`, or if `NO_REST` matches intact. |
