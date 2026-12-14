# SO-17 Track 1A — Compute-Led Longitudinal Sealed Confirmation Specification

- **Status:** `FROZEN` (post-Critic Track 1A-v2 PASS + `226091` sanity check PASS)
- **Source:** `experiments/EXP-0012-regenerative-computational-media/src/so17_t1a_longitudinal.cpp`
- **Source SHA256:** `8d7c8c68ce5f896813fe2efe7ad214500dcb7fbdd97e18e9f1ac7b0cb7054712`
- **Sanity Calibration (`226091`, `T=15,100`, `--sanity`, 1 thread):** `14.67s`, `OS-Ckpt=1/1 (diff=0.0e+00)`, `Packets=287`, `Epoch3 Deep-Rest Quiet=1.0000 (0/4356 emits)`. Projected `n=16` (`T=60,000`, `12` threads on M5 Pro): ~`2 min` real native C++20 parallel compute (`~0.38` worker-hours).
- **Track:** 1A Longitudinal Sealed Confirmation (Post-Critic v2 Substrate)
- **Hardware Target:** M5 Pro CPU (`clang++ -O3 -std=c++20 -pthread`, parallelized across roots)
- **Sanity Seed (Pre-Freeze Discovery Only):** `226091` (`--t-scale 0.25` ~15s calibration + `0.0e+00` OS-process parity)
- **Sealed Confirmation Seeds:** `126001..126016` (`n=16` independent roots)
- **Outputs (Sealed Run):**
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_sealed_1260xx.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_sealed_packets.jsonl`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_chronicle_raw.jsonl` (uncherry-picked longitudinal event log + sparse trajectory for 2 designated roots)

## 1. Exact Architecture Parity with Track 1A-v2
All substrate dimensions, local plasticity rules, and adversarial audit fixes from `so17_t1a_v2_endogenous_expression.cpp` are preserved identically:
- `D_SP = 256` (`16x16`), `D_DEEP = 128`, `D_COMM = 176` factorized into `Sub-column S (80, RF_FAN=96 -> z[0..9,16..21])`, `Sub-column M (48, RF_FAN=96 -> z[10..13,22..25])`, and `Sub-column H (48, RF_FAN=32 -> z[14..15,26..31])` with strictly within-subcolumn divisive E/I and zero speaking reward.
- **Longitudinal timescale extensions (for `T = 60,000` continuous life without forgetting):**
  - `r_hist` slow history integration rate calibrated to longitudinal fork duration (`h_alpha = 0.006` over `22,000` fork/accommodation ticks instead of `0.065` over `500` ticks).
  - `m_avr_slow` durable aversive consolidation (`0.99996` passive decay across quiet rest, extinguished by safe `da_pulse` matches) so `Twin C` retains aversive restraint across extended `12,000`-tick zero-input silences.
- **All Critic-audited controls preserved:**
  - Fair strengthened `FIXED_THRESHOLD_ALERT` (with full access to `sig_curr` + modulators).
  - Non-zero live `z_comm` exported on `silent_control` packets (zero norm shortcut eliminated).
  - Zero generator-matched norm gates (`0.06/0.65/1.25/1.38`).

## 2. Continuing Lifetime Protocol (`T_TOTAL = 60,000` Ticks / Fork)
1. **Epoch 0 (`t = 0 .. 15,999`, `16,000` ticks) — Early Developmental Grounding:**
   - Sensory predictive map (`W_gen`), `Cue -> Content` transitions (`W_rec_s`), babble efference calibration (`W_eff_pred`), mundane calm, silence gaps.
   - Root serialized & cloned into 5 forks at `t = 16,000`: `Twin A` (`H_TWIN_A`), `Twin B` (`H_TWIN_B`), `Twin C` (`H_AVERSIVE`), `Ablated A` (`ablate_r_comm_gate=true`), `Late-Attach A` (`detach_r_comm_organ=true`).
   - Bit-exact OS-process `--ckpt-load` parity verified across all `n_roots`.
2. **Epoch 1 (`t = 16,000 .. 27,999`, `12,000` ticks) — Divergent History & Organ-Free Development:**
   - Forks diverge under `H_TWIN_A`, `H_TWIN_B`, `H_AVERSIVE` (with ~10% periodic cue refresh).
   - `Late-Attach A` develops organ-free (`DetachedEmits == 0`).
   - Snapshot probe **CP1 (`E1_ATTACH`)** at `t = 28,000` on non-plastic clones measures pre-accommodation attachment readiness.
3. **Epoch 2 (`t = 28,000 .. 37,999`, `10,000` ticks) — Late Organ Attachment & Plastic Accommodation:**
   - `Late-Attach A` attaches its expressive organ (`detach_r_comm_organ = false` at `t = 28,000`) and continues plastic development alongside `Twin A/B/C/Ablated`.
   - Snapshot probes at **CP2 (`t = 32,000`, 4k post-attach)** and **CP3 (`t = 38,000`, 10k post-attach)** measure `LATE_ATTACH` convergence (`CoreRet`, `TwinA HistAlign`, `NOIN_S/F`, `UNS_J`).
4. **Epoch 3 (`t = 38,000 .. 49,999`, `12,000` ticks) — Extended Zero-Input Quiet & Incubation:**
   - Four uninterrupted `1,500`-tick `I_ext = 0` deep-rest blocks (`6,000` ticks) testing chosen silence and stability + `36` extended `100`-tick `I_ext = 0` cue/calm incubation episodes + zero gaps.
5. **Epoch 4 (`t = 50,000 .. 59,999`, `10,000` ticks) — Interference Endurance & Late-Life Evaluation:**
   - `t = 50,000 .. 55,999` (`6,000` ticks): Reminder-free mixed mundane/habituation/outcome interference epoch.
   - `t = 56,000 .. 59,999` (`4,000` ticks): Comprehensive non-plastic **CP4 (`LATE_LIFE`)** probe across all 7 arms (`NATIVE_R_COMM_V2`, `FIXED_THRESHOLD_ALERT`, `RATE_MATCHED_PERIODIC`, `RATE_MATCHED_RANDOM`, `YOKED_TIMING`, `WHOLE_STATE_LINEAR_OBSERVER`, `WHOLE_STATE_BILINEAR_OBSERVER`), causal `TRANSPLANT` vs `SHAM`, `Packet Swap`, `ABLATE`, and `LATE_ATTACH` convergence.

## 3. Chronicle & Sealed Packet Exports
- **`results/so17_t1a_sealed_packets.jsonl`:** Track 1B-compatible schema (`dev`, `fork_train`, `cue_setup`, `sensory_probe`, `habituation_repeat`, `twin_probe`, `unseen_combo`, `no_input_incubation`, `silent_control`, plus `late_attach` metadata) with real live `z_comm`.
- **`results/so17_t1a_chronicle_raw.jsonl`:** Uncherry-picked longitudinal event stream for designated roots `0` and `1` (`Twin A`, `Twin B`, `Twin C`, `Late-Attach A`): logs EVERY emission plus deterministic stride samples (`every 250 ticks` + epoch/quiet-window boundaries) with `tick`, `wall_ms`, `epoch`, `regime`, `is_no_input`, `event_type`, `g_init`, `chosen_silence_reason_if_silent` (strictly causal native state reason, never oracle), `history_id`, and `z_comm`.
