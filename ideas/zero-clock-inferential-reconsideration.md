# I37 — Zero-Clock Cross-Context Inferential Reconsideration

- **Provenance / Date:** 2026-12-13, SO-14 Track A Wave 6 (Neon & Hydrogen Track A researcher; motivated by the adversarial audit of Wave 5's `d_tau = 0.14f` silent drift and owner's `I29` intuition on non-clock reasons to reconsider historical experience).
- **Status / Scope:** **Scoped Partial (`H-A6.1`/`H-A6.3`) + `H-A6.2` Failure (`16/16`, `bcd1097 -> 222e1be`, Lenobox).** Near-zero pause drift (`PauseU = 0.000013`, fixed world shift times; role permutation is not held-out timing) and engineered template `W_ctx` transplant sufficiency (`iAT/iAS = 0.5625/0.0000`, `iCT/iCS = 0.0000/0.6250`; evaluator-constructed template matrix, not naturally acquired topology) observed; online unsupervised `W_ctx` learning failed `H-A6.2` (`wAB% = 0.6169 < 0.80`, `Rec% = 0.3125 < 0.45`, `EngA = 5.25 < 8.0`).

## 1. Scientific Motivation & Mechanism

Track A Wave 5 (`46f8d69 -> 982a68f`) demonstrated stimulus-free silent reactivation and proactive silent `INSPECT`, but relied on a nonzero background silent drift (`d_tau = 0.14f`) scaled by per-context volatility `v_vol[d]`. Per-context volatility can only detect volatility in context `A` *after* directly experiencing shifts in `A`.

**Hypothesis (`I37`):** An organism with **strictly zero wall-clock drift (`d_tau == 0` in silence)** can learn symmetric cross-context co-surprise couplings `W_ctx[d, j]` online from co-occurring prediction errors (zero hardcoded graph, zero site IDs). When a previously avoided hazard `A` is never touched again, observing an unexpected regime shift in a **correlated context `B`** propagates surprise locally through `W_ctx(A <- B)` into `A`'s uncertainty `u_unc[A]`, endogenously igniting `A`'s recurrent attractor in silence and triggering targeted `INSPECT(A)` — while leaving uncorrelated untouched hazard `C` quiet and preserving strict zero-clock physical pause invariance (`PauseU == 0.000`).

## 2. Observed Evidence (SO-14 Track A Wave 6, `bcd1097 -> 222e1be`, `n = 16` Lenobox)

- **Strict Zero-Clock Physical Pause Invariance (`H-A6.1` partial):** `ASSOC_INFER_RECON` achieved `PauseU = 0.0000`, `pInA = 0.0`, `pInC = 0.0` (vs `FIXED_AGE PauseU = 0.1028`, `pInA = 0.8`, `pInC = 0.4`), `17×` fewer false inspections on uncorrelated `C` (`0.3` vs `5.1`), and `25×` stronger Era 1 hazard retention than `ORDINARY_FORGET` (`RetC = 0.277` vs `0.011`; `HazC = 0.1` vs `1.6`).
- **Exact-L2 Causal `W_ctx` Transplant Double Dissociation (`max_l2_err = 0.000000`, `H-A6.3`):** Transplanting Frobenius-matched `W_ctx` (`B -> A` vs `B -> C`) followed by a `B`-shift surprise and 300 ticks of pure silence (`ext_sens == 0`) produced symmetric silent `INSPECT` (`iAT/iAS = 0.56/0.00`, `iCT/iCS = 0.00/0.62`; peak silent cosines `0.598 / 0.743`) with **zero baseline leakage** (`LOCAL_VOL_ONLY = 0.00/0.00`, `SHUFFLED_WCTX_CTRL = 0.00/0.00`, `ORDINARY_FORGET = 0.00/0.00`; `FIXED_AGE = 0.31/0.31` indiscriminate).
- **Honest Bottleneck (`H-A6.2` partial/missed magnitude floors):** Online unsupervised `W_ctx` learning from only 2 co-shifts in Era 1 dropped from `wAB% = 0.967` (`n = 8` discovery) to `wAB% = 0.617` (`n = 16` sealed), dragging autonomous `Rec%` to `0.31` (beating `SHUFFLED_WCTX_CTRL 0.06` and `ORDINARY_FORGET 0.00`, edging `LOCAL_VOL_ONLY 0.25`, missing the `0.45` pre-registered floor).

## 3. Falsifiers & Next Steps (SO-15)

- **Next mechanism:** Multi-episode co-occurrence / slow-fast correlation covariance learning for `W_ctx` (or predictive error-correlation traces) so `wAB% >= 0.85` reliably across seeds without relying on sparse 2-shift coincidences.
- **Falsifier:** Fails if richer co-occurrence statistics still cannot separate `ASSOC_INFER_RECON` from `LOCAL_VOL_ONLY` by `>= +0.25` in `Rec%` without inflating `FalsC` or breaking `PauseU == 0`.
