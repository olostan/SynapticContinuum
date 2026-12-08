# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 3 (Branches B5 & B6)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110201..110208`
- **Source Files:**
  - `src/so10_b5_transpose_retrograde.cpp` (Branch 5: Continuous Backward-Weight `W_back` Retrograde Revision After Strict Episodic Eviction — I21 / G4 Bridge)
  - `src/so10_b6_scarce_priority_checkpoint.cpp` (Branch 6: Unbiased Scarce-Silence Priority Advantage Over Round-Robin + Full Separate-OS-Process Lifecycle Checkpoint/Resume — G1 + G2 Closure)
- **Discovery Roots Used (disjoint):** `19801..19804`
- **Sealed Holdout Roots (untouched):** `110201..110208` (`n = 8` independent roots)
- **Execution Nodes:** M5 Pro (ARM64 macOS) + Lenobox (x86_64 Linux) via `git archive` of this freeze commit.

---

## Prospective Hypotheses, Floors & Falsifiers (`110201..110208`, `n = 8`)

| Track / Hypothesis | Prospective Floor (Mean across `110201..110208`) | Falsifier |
|---|---|---|
| **H-E3.1 (B5 — Continuous `W_back` Retrograde Revision After Eviction, I21):** Under strict episodic eviction (`M_CAP=32 < 72` transitions, `A0` NEVER re-presented in Session 4), `CONTINUOUS_WBACK` reconstructs evicted `A0` purely from `W_back * B0` and achieves `S1_REV >= 0.70` (beating `UNIFORM_WSLOW`, `BANK_RETROGRADE`, and `SHUFFLED_WBACK` by `>= +0.40`) on BOTH `HFC` and non-Hopfield `PC_FIELD`, while keeping `S1_3RET >= 0.85` and `S6_NEW >= 0.95`. | Both `HFC_CONTINUOUS_WBACK` & `PCF_CONTINUOUS_WBACK`: `S1_REV >= 0.70`, `S1_REV - BANK_RETROGRADE >= +0.40`, `S1_REV - SHUFFLED_WBACK >= +0.40`, `S1_3RET >= 0.85`, `S6_NEW >= 0.95`. | Fails if `BANK_RETROGRADE` or `SHUFFLED_WBACK` matches, or if `W_back` erases `S1_3RET < 0.80`. |
| **H-E3.2 (B6 — Unbiased Scarce-Silence Priority Advantage over Round-Robin):** Across 20 noisy-TV distractors + 2 critical chains in per-epoch random order with strictly scarce silence (`6` ticks total across `24` slots), `PRIORITY_SCARCE` beats `RR_SCARCE` and `NO_REST_SCARCE` by `>= +0.40` accuracy and `>= +0.25` net utility on BOTH `HFC` and `PC_FIELD`. | Both `HFC_PRIORITY_SCARCE` & `PCF_PRIORITY_SCARCE`: `NOVEL_AC >= 0.85`, `NET_UTIL >= +0.35`, `NOVEL_AC - RR_SCARCE >= +0.40`. | Fails if `RR_SCARCE` matches or exceeds `0.55`. |
| **H-E3.3 (B6 — Full Separate-OS-Process Lifecycle Checkpoint/Resume, G1):** Serializing 100% of substrate + valence port + bank + RNG + tick counter mid-life and resuming in a separate OS child process yields `0.00000000` max_abs_diff across `W_slow`, `W_fast`, and 20-step downstream action trajectory for BOTH `HFC` and `PC_FIELD`. | `hfc_separate_os_process_max_abs_diff == 0.0` AND `pcf_separate_os_process_max_abs_diff == 0.0` on BOTH M5 Pro and Lenobox. | Fails if any diff `> 0.0` or child process exits non-zero. |
