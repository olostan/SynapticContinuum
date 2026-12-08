# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 4A (Unified Continuing Life Across Two Topologies)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110401..110416`
- **Source File:** `src/so10_e4_integrated_life.cpp` (compiled `-O3 -std=c++20 -Wall -Wextra`, 0 warnings)
- **Discovery Roots Used (disjoint):** `19811..19814`
- **Sealed Holdout Roots (untouched):**
  - `110401..110408` (`n = 8`): M5 Pro (ARM64 macOS) on BOTH `DIAMOND` and `DAG`
  - `110409..110416` (`n = 8` **additional genuinely disjoint independent roots**): Lenobox (`DIAMOND`) + Gamian (`DAG`) — yielding **16 independent untouched roots** per topology across 3 physical compute nodes!
- **Real Runtime Finiteness:** `check_finite_runtime()` inspects every weight/state array (`T_fast`, `T_slow`, `W_back`, `W2`, `J_sparse`, `Dec_sp`, `amb_trace`, `val_port`).

---

## Prospective Hypotheses, Floors & Falsifiers

| Hypothesis | Prospective Floor (Mean across `n = 8` roots per topology) | Falsifier |
|---|---|---|
| **H-E4A.1 (Unified Non-Hopfield `UNIFIED_PC_FIELD` in Irregular Continuing Life — TRUE Zero K/V Target Storage):** One persistent `UNIFIED_PC_FIELD` state over `T=420` real irregular ticks (zero host sleep schedule, zero host context IDs, endogenous `REST`/`INSPECT`/`APPROACH`/`AVOID`/`MOVE_NEXT`) beats `SHAM_IDLE_NO_PLASTICITY` (exact same rest ticks, silent plasticity frozen) and `YOKED_NO_REST` on BOTH `DIAMOND` and `DAG` topologies. | `DIAMOND`: `PRE_AC >= 0.78`, `RET_AC >= 0.75`, `PRE_AC - SHAM_IDLE >= +0.18`. `DAG`: `PRE_AC >= 0.78`, `REV_AC >= 0.65`, `NET_UTL >= +0.28`, `PRE_AC - SHAM_IDLE >= +0.18`. | Fails if `SHAM_IDLE` or `NO_REST` matches `INTACT` across both topologies. |
| **H-E4A.2 (Active Disconfirming `INSPECT` Escapes the Wrong-Avoidance Trap):** Ablating staleness/uncertainty-driven `INSPECT` (`UNIFIED_PC_GREEDY_NO_INSPECT`) degrades post-reversal accuracy (`REV_AC`) on `DAG` (and/or `DIAMOND`), demonstrating that active information-seeking breaks the wrong-avoidance trap inside a single continuing life. | On `DAG`: `REV_AC(INTACT) - REV_AC(GREEDY_NO_INSPECT) >= +0.20`. | Fails if `GREEDY_NO_INSPECT` matches `INTACT` on `REV_AC`. |
| **H-E4A.3 (Sparse Overcomplete List-Free `UNIFIED_CEF_SPARSE`, Upgraded I20):** A purely continuous field with ZERO K/V bank, ZERO `h2` cause list, and ZERO replay list (`D_SPARSE=256, k=16`) breaks the Epoch-1 dense-`CEF` capacity wall on `TOPO_BOTTLENECK_DAG` (`PRE_AC >= 0.72`, `NET_UTL >= +0.22`, beating `UNIFIED_CEF_SPARSE_NO_REST` by `>= +0.12` on `PRE_AC`). | `DAG`: `PRE_AC >= 0.72`, `PRE_AC - NO_REST >= +0.12`, `NET_UTL >= +0.22`. (On `DIAMOND`, report honestly whether sparse continuous coding still trails `PC_FIELD` on dual-context reversal!) | Fails if `UNIFIED_CEF_SPARSE` fails `DAG` (`PRE_AC < 0.65` or `<= NO_REST`). |
| **H-E4A.4 (Multi-Root Full-Trajectory Separate-OS-Process Lifecycle Checkpoint):** Serializing 100% of world + medium + RNG at `t=210` and resuming in a separate OS child process reproduces the **exact action-by-action trajectory `t=210..419` AND byte-exact final serialized state** across **ALL 8/8 roots** for BOTH `UNIFIED_PC_FIELD` and `UNIFIED_HFC` on M5 Pro, Lenobox, and Gamian. | `pc_full_trajectory_os_ckpt_exact_roots == 8` AND `hfc_full_trajectory_os_ckpt_exact_roots == 8` on every node. | Fails if any root diverges on any action or final state byte. |
