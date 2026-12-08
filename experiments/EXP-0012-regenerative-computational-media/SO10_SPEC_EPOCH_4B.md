# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 4B (Native-Generated Nonlinguistic Relational Port, I18/I19 Fixed)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110401..110416`
- **Source File:** `src/so10_e4_native_relational_port.cpp` (compiled `-O3 -std=c++20 -Wall -Wextra`, 0 warnings)
- **Discovery Roots Used (disjoint):** `19811..19814`
- **Sealed Holdout Roots (untouched):**
  - `110401..110408` (`n = 8`): M5 Pro (ARM64 macOS)
  - `110409..110416` (`n = 8` **additional disjoint roots**): Gamian (x86_64 WSL2 Linux) — **16 independent untouched roots total**!
- **PI #7524079613 Critique #3 Directly Addressed:**
  1. **ZERO privileged `xb_obs` shortcut:** Anchor-relative query packet generated 100% natively from internal `hb_pred = W_fast * ha` (`R(hb_pred)_k = cos(hb_pred, h_anchor_k)`).
  2. **Provisional fast-memory assimilation:** Oracle hints modulate provisional fast traces weighted by learned `w_port`, NOT direct `W_slow` overwrite; durable `W_slow` updates only from grounded real-world consequences.
  3. **Matched controls:** `YOKED_PASSIVE_HINTS`, `NO_PORT_NATIVE` (with equal low-cost `INSPECT`), and `NO_DISCONFIRM_INSPECT` ablation.
  4. **Real runtime `std::isfinite` verification** over all weight arrays.

---

## Prospective Hypotheses, Floors & Falsifiers

| Hypothesis | Prospective Floor (Mean across `n = 8` roots per node) | Falsifier |
|---|---|---|
| **H-E4B.1 (Native-Generated Packet Alignment & Sparse Reliable Benefit):** 100% natively generated `hb_pred` anchor-relative packets achieve `PKT_AC >= 0.90`, `RELIABLE_ORACLE` beats `NO_PORT_NATIVE` on `ON_ACC` (`>= +0.03`) and reduces `I_RATE` (`<= 0.05` vs `NO_PORT_NATIVE`) with sparse querying (`Q_RATE <= 0.15`), and retains `WD_RET >= 0.90, WD_NEW >= 0.95` after withdrawal. | `PKT_AC >= 0.90`, `RELIABLE ON_ACC >= 0.92`, `RELIABLE ON_ACC - NO_PORT >= +0.03`, `Q_RATE <= 0.15`, `WD_RET >= 0.90`, `WD_NEW >= 0.95`. | Fails if `PKT_AC < 0.85`, if `RELIABLE` fails to beat `NO_PORT` on `ON_ACC`, or if `WD_NEW < 0.90`. |
| **H-E4B.2 (Disconfirming `INSPECT` Escapes the Wrong-Avoidance Trap):** Under `SYSTEMATICALLY_WRONG` (90% inverted oracle), real consequences drive `W_PORT <= 0.15`, and active disconfirming `INSPECT` beats `NO_DISCONFIRM_INSPECT` by `>= +0.15` on `ON_ACC`, `>= +0.15` on `ON_UTL`, and `>= +0.15` on `WD_RET` (achieving `WD_RET >= 0.90` recovery!). | `SYSTEMATICALLY_WRONG`: `W_PORT <= 0.15`, `WD_RET >= 0.90`, `ON_ACC - NO_DISCONFIRM >= +0.15`, `ON_UTL - NO_DISCONFIRM >= +0.15`. `SHUFFLED_ANCHORS`: `W_PORT <= 0.25`. | Fails if `SYSTEMATICALLY_WRONG` fails to drop `W_PORT <= 0.20` or fails to beat `NO_DISCONFIRM_INSPECT`. |
