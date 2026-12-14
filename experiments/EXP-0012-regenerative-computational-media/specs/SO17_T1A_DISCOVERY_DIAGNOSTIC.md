# SO-17 Track 1A — Phase-1 Discovery Diagnostic Specification

- **Track:** 1A (Endogenous Expressive Continuum — Native Initiation & Content Trajectory)
- **Hardware Lease:** M5 Pro CPU (`clang++ -O3 -std=c++20`)
- **Discovery Seeds:** `226001..226008` (`n=8` independent roots; sealed `126xxx`/`127xxx` untouched)
- **Source:** `experiments/EXP-0012-regenerative-computational-media/src/so17_t1a_endogenous_expression.cpp`
- **Outputs:**
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_diag_summary.json`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t1a_diag_packets.jsonl`

## 1. Scientific Hypotheses & Falsifiers
1. **H1A-1 (Learned Multi-Cause Initiation & Legitimate Silence):** A continuing nonlinguistic medium with local plastic region $R_{\text{comm}}$ (zero speaking reward, no phase flags, no hardcoded scalar-to-phrase alert) develops endogenous initiation across both sensory-triggered events and genuine zero-input (`x_in == 0`) internal reactivation/incubation periods, while preserving legitimate silence under (a) aversive overload, (b) repeated-stimulus habituation, and (c) mundane familiarity.
   - *Falsifier:* `FIXED_THRESHOLD_ALERT` or `RATE_MATCHED_*` achieves equal or higher initiation specificity across sensory, no-input, habituation, overload, and mundane regimes.
2. **H1A-2 (Compositional Native Trajectory $z_{\text{comm}} \in \mathbb{R}^{32}$):** Native-initiated emissions produce a 32-D trajectory `z_comm = [u_early(16), u_late(16)]` reflecting `(acquired_history × contextual_modulation × internal_content)` that generalizes to strictly unseen `(modulation, content)` combinations and diverges sharply on `SAME_INPUT_DIFF_HISTORY` twin forks.
   - *Falsifier:* Unseen-combination factor decoding fails to exceed chance/yoked controls, or twin-fork `z_comm` cosine distance on identical sensory input is near zero.
3. **H1A-3 (Whole-State Observer Comparison & Causal Double Dissociation):**
   - Test `NATIVE_R_COMM` against supervised `WHOLE_STATE_LINEAR_OBSERVER` and `WHOLE_STATE_BILINEAR_OBSERVER` (trained strictly on dev `t < 2100`, zero test leakage).
   - Verify causal double dissociation:
     1. *Initiation ablation:* silencing $R_{\text{comm}}$ (`g_init = 0`) leaves core medium associative/valence learning intact (**organ-free life**).
     2. *State/content transplant:* keeping Root A's initiation timing and sensory input while transplanting Twin B's internal $R_{\text{comm}}$ state (vs L2-matched orthogonal sham) shifts output `z_comm` readout to Twin B's history; packet-level `z_comm` swap shifts downstream readout with ~100% fidelity.
4. **H1A-4 (Separate-OS-Process Bit-Exact Persistence):** Full state serialization at `t=1600` + reload in a separate OS subprocess (`--ckpt-load`) yields `max_abs_diff == 0.0` and identical future initiation ticks and `z_comm` trajectories.

## 2. Continuous Timeline (Zero Phase Flags Exposed to Agent)
- `t = 0..1599`: Developmental ecology (9 seen `(m, c)` combos, 2-hop cues `Q_c -> C_c`, mundane calm baseline, repetition runs, contingent structured sensory echo on emission with zero speaking reward).
- `t = 1600`: OS-process checkpoint verification + Twin Fork (`Twin A: H_0`, `Twin B: H_1`, `Twin C: H_AVERSIVE`).
- `t = 1600..2099`: Divergent post-fork experience (`H_0`: `{C0, C2}` unresolved/inquiry-significant vs `{C1, C3}` calm; `H_1`: mirrored opposite; `H_AVERSIVE`: chaotic overload following emissions).
- `t = 2100..3199`: Unified evaluation probes (P1 sensory vs mundane silence; P2 repetition habituation; P3 genuine `x_in == 0` no-input incubation vs calm no-input; P4 same-input/different-history twin probes across all 12 `(m, c)` pairs including 3 unseen combinations; P5 overload silence on `Twin C`).

## 3. Track 1B Handoff Packet Schema (`so17_t1a_diag_packets.jsonl`)
Each line is a JSON object with fields:
- `root_id`, `seed`, `regime`, `tick`, `is_no_input`, `event_type` (`native_initiated`, `sensory_triggered`, `no_input_internal`, `silent_control`), `z_comm` (`float[32]`), `g_init`, `history_id`, `eval_oracle` (strictly for post-hoc evaluation; NEVER fed to expression organs).
