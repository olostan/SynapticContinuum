# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 5 (Bursty Endogenous Rest Timing & Sparse CEF Scaling Law)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110501..110516`
- **Source File:** `src/so10_e5_bursty_rest_and_cef_scale.cpp` (compiled `-O3 -std=c++20 -Wall -Wextra`, 0 warnings)
- **Discovery Roots Used (disjoint):** `19821..19824`
- **Sealed Holdout Roots (untouched):**
  - `110501..110508` (`n = 8`): M5 Pro (ARM64 macOS) on BOTH `DIAMOND` and `DAG`
  - `110509..110516` (`n = 8` **additional genuinely disjoint independent roots**): Lenobox (`DIAMOND`) + Gamian (`DAG`) — **16 independent untouched roots** per topology across all 3 physical nodes!
- **Real Runtime Finiteness:** `check_finite_runtime()` inspects every weight and state array on every root.

---

## Prospective Hypotheses, Floors & Falsifiers

| Hypothesis | Prospective Floor (Mean across `n = 8` roots per split) | Falsifier |
|---|---|---|
| **H-E5.1 (Endogenous Rest Timing Beats Exact-Count-Matched Periodic Rest in a Bursty Non-Stationary Life):** Across `T=600` ticks (Burst 1 `0..80`, Calm Harvest `80..260`, Burst 2 reversal+new `260..340`, Calm Harvest `340..600`), `PC_ENDOGENOUS_REST` concentrates consolidation during/after bursts instead of wasting calm harvest ticks, beating **exact rest-count-matched `PC_MATCHED_PERIODIC_REST`** (`>= +8.0` `CUM_RWD`), `PC_SHAM_IDLE` (`>= +15.0` `CUM_RWD`), and `PC_NO_REST` (`>= +10.0` `CUM_RWD`) on BOTH `DIAMOND` and `DAG`. | Both `DIAMOND` & `DAG`: `CUM_RWD(ENDO) - CUM_RWD(PERIODIC) >= +8.0`, `CUM_RWD(ENDO) - CUM_RWD(SHAM) >= +15.0`, `CUM_RWD(ENDO) - CUM_RWD(NO_REST) >= +10.0`. | Fails if blind periodic rest matches endogenous rest within `5.0` `CUM_RWD`. |
| **H-E5.2 (Track-B Scaling Law for List-Free `CEF_SPARSE`, Upgraded I20 — ZERO K/V Bank, ZERO `h2` List, ZERO Replay List):** Scaling `CEF_SPARSE` from `D_SPARSE=256 (k=16)` to `D_SPARSE=512 (k=20)` with contradiction-triggered local habituation reset lifts post-reversal `REV_AC` by `>= +0.20` and `CUM_RWD` by `>= +20.0` on BOTH `DIAMOND` and `DAG`, achieving `REV_AC >= 0.75`, `RET_AC >= 0.75`, and beating `CEF_SPARSE_512_NO_REST` by `>= +25.0` `CUM_RWD`. | Both `DIAMOND` & `DAG`: `CEF_512 REV_AC >= 0.75`, `RET_AC >= 0.75`, `CEF_512 - CEF_256 >= +0.20 REV_AC` & `>= +20.0 CUM_RWD`, `CEF_512 - CEF_512_NO_REST >= +25.0 CUM_RWD`. | Fails if `CEF_512` fails to beat `CEF_256` or `CEF_512_NO_REST`. |
