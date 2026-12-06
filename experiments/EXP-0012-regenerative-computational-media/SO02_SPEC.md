# EXP-0012 SO-02 — Operational Protocol & Scientific Specification

- **Objective Issue:** `olostan/SynapticContinuum#46` (including PI Release Amendment `#issuecomment-7452160565`)
- **Base Commit:** `dee88408478e280c58ec78db9108516e84d88706` (`main`, post-SO-01 merge)
- **Branch:** `experiment/exp-0012-so02-endogenous-continuity`
- **Status:** `PREDECLARED — ACTIVE INVESTIGATION`
- **Campaign Start:** `2026-12-05T21:17:39-08:00`
- **Budget:** `2h` nominal / `3h` absolute cumulative wall cap; Apple M5 Pro (`18` cores, `64 GiB` RAM, `<= 40 GiB` RSS cap); single coordinated heavy execution on host; external hard deadline wrapper on all simulation runs.

---

## 1. Immutable Predecessor References & Carried-Forward Gaps

All prior WP02, WP03, and SO-01 artifacts (`runs/so01/*`, `runs/so01_holdout/*`, `runs/so01_closeout/*`) and source files remain strictly untouched.
- **Accepted Incumbent (`SO01_G0D1_unified` closeout path):** Fixed uniform `b_local_tonic = 0.35f`, corrected `ek == 7` non-fallthrough on `CUT_G4_FEEDBACK`. Demonstrated: 12k-step background stability (`act ~ 0.58`, `R < 0.027`), selective `A → E_A → B` transmission, 0-lag exact per-node replay, unconfounded `BG_B`-mediated context-sensitive reception.
- **Historical Alternatives:** `wp03_H1_clean_m990`, `wp03_H2_balanced`.
- **Explicit Carried-Forward Gaps (NOT claimed as passed regressions):**
  1. Weak unified Org A `R_A → BG_A → R_A` dynamic range (`0.003` due to `C1` saturation at ceiling `0.512`).
  2. Absence of demonstrated non-relay functional transformation (Org B matched static linear matched-filter relay on Sustained vs. Fragmented challenge).
  3. Dormancy of functional assemblies (`A0..A2`, `B0..B2`) once external input ceases.

---

## 2. Strictly Separated Seed Splits & Held-Out History Variants

No exposed WP02, WP03, or SO-01 seeds (`3001..3004`, `60001`, `90001..90004`, `95001..95101`, `96001..96201`, `97001..97004`) are used for SO-02 validation.

- **SO-01 Regression Reference Only:** `97001, 97002`
- **SO-02 Discovery / Calibration / Mechanism Ablation:**
  - `16k` fast mechanism screen: `4001, 4002`
  - `65k` discovery, detector calibration & ablation: `4001, 4002, 4003, 4004`
- **SO-02 Sealed Holdout Validation (untouched until code, config, detector, readout, and gates are frozen):**
  - `65k` primary panel (4 independent fresh graph/init roots): `98001, 98002, 98003, 98004`
  - `256k` integrated/larger-scale confirmation (2 independent fresh roots): `98101, 98102`
- **History Variants (4-assembly symmetric organization `0, 1, 2, 3`):**
  - **Discovery Set D:** G3 (`H_fwd: 0→1→2→3` vs `H_rev: 3→2→1→0` vs `H_shuf` vs `H_none`); G4 (`V_A: (0→1),(1→2), iso 3` and `V_B: (0→1),(1→3), iso 2`).
  - **Held-Out Set H (validation):** Fresh rotated/permuted history variants `V_C: (2→3),(3→0), iso 1` and `V_D: (1→2),(2→0), iso 3`, plus G3 `H_fwd2: 1→3→0→2` vs `H_rev2: 2→0→3→1`, ruling out any assembly-index or graph-layout bias.

---

## 3. Competing Mechanism Families (Discovery Hypotheses)

All mechanisms must obey hard local-law constraints: no global occupancy/entropy controller, no cue-ID routing, no runtime decoder/reward/optimizer, no hardwired ring or pacemaker, no externally scheduled internal pulses, and uniform fixed local coefficients across parent and diagnostic clones.

- **Baseline 0 (`SO01_incumbent`):** Unmodified SO-01 closeout law — confirms zero endogenous functional regeneration in silence.
- **Family M1 (`SO02_M1_PlasticRecurrentBG`):**
  - 4 symmetric assemblies per org (`A0..A3`, `B0..B3`), warm frustrated `BG_A`/`BG_B`, shared untyped 2D carriers (`E_A: A→B`, `E_B: B→A`), symmetric sparse plastic inter-assembly edges (`ek == 8`, uniform initial weights `w_init`, zero hardwired ring).
  - Warm `BG` local amplitude/coherence fluctuations + local readiness `(1 - q)^2` provide strictly local endogenous initiation.
  - Local two-timescale asymmetric eligibility plasticity (`e_fast` for 1-hop experienced transitions, `e_slow` for 2-hop offline transitive consolidation during endogenous chaining) adapts bounded `w_e`.
  - Non-relay Org B transformation: coherence-persistence temporal gating `p_coinc` (discriminates Sustained vs. Fragmented matched-dose emissions where static linear matched filter fails) + vectorial `BG_B` slow context (eliminates winner degeneracy).
- **Family M2 (`SO02_M2_NonPlasticRebound`):**
  - Identical topology and warm `BG`, **zero synaptic weight plasticity (`eta = 0`)**. Endogenous initiation via homeostatic slow-excitability rebound + `BG` fluctuations. Discriminates whether non-plastic state dynamics alone suffice for G1–G4 or whether local plasticity is necessary for G3/G4.
- **Family M3 (`SO02_M3_CrossOrgReciprocal`):**
  - Emphasizes cross-organization `A → E_A → B → E_B → A` reciprocal re-entry with weak/no intra-A plasticity, testing whether cross-org loops alone sustain selective, experience-conditioned continuity.

---

## 4. Goal-by-Goal Operational Definitions, Floors & Falsifiers

### Hard Invariants (Fail-Closed on Every Run)
1. 100% finite state, 0 NaNs, 0 watchdog aborts, peak RSS `<= 40 GiB`.
2. Audited `sensory_writes_during_silence == 0`.
3. Zero external leakage into `E_A`, `E_B`, or `Org B` (`ext_to_B == 0`, `S_A_to_B == 0`, `A_direct_to_B == 0`).
4. Cloned sham equivalence: `sham_diff == 0.0`.
5. Matched external cue dose across `C0..C3` (`<= 1%`) and matched delivered receiver dose (`<= 5%`).

### G0 — Preserve Warm, Receptive Computational Capacity
- Warm asynchronous `BG_A`/`BG_B` across silent and mixed-stimulation lifetimes: `0.15 <= bg_act <= 0.85`, `R < 0.25`, turnover `a2d > 0.001` & `d2a > 0.001`.
- Per-assembly recovery (`< 0.05` post-episode) and preserved sensory selectivity (`A_mar >= 0.15`, `B_mar >= 0.15`, frozen readout `>= 90%`) at both early and aged mixed-regime checkpoints.
- Unified `R_A → BG_A → R_A` dynamic range (moderate/sub-ceiling probe): delayed contrast `>= 0.05` and `>= 5×` vs `CUT_BG_A`.

### G1 — Endogenous Initiation & Sustained Regeneration (Primary)
- **Independent Event Detector (calibrated on discovery, frozen before validation):**
  - Assembly `k` enters a functional recruitment event when mean `a_k >= 0.22` AND winner margin `a_k - a_2nd >= 0.12` for `>= 8` contiguous steps.
  - Event ends when `a_k < 0.08`; valid bounded episode requires duration `< 150` steps and subsequent recovery `a_k < 0.05`.
- **Floors (over `T_sil = 6,000` steps of audited zero-sensory silence; protected long run `12,000+` steps):**
  - `>= 5` valid independent functional events in EACH window: Early (`200..2000`), Middle (`2000..4000`), Late (`4000..6000`), and Extended (`6000..12000` in long run), well past slow eligibility/modulation timescales.
  - Zero latching (`max_episode_dur < 150`), zero global ignition (`multi_winner_frac < 0.05`).
  - Report cold-start (no-experience) and stimulus-seeded lifetimes separately.
  - **Causal necessity:** Same-time cloned `CUT_BG_TO_A` collapses endogenous event rate by `>= 5×`; restoration/rescue restores activity.

### G2 — Regenerative, Selective Internal Consequences (Primary)
- Endogenous Org A events selectively recruit Org B (`>= 80%` single-winner Org B recruitment; `CUT_A_TO_B` collapses to `0`).
- **Unconfounded context-sensitive reception:** 0-lag exact per-node `E_A` replay across cloned contexts (`rx_trace_max_diff == 0.0`, `interact >= 0.12`, within-context `B_mar >= 0.15`, `CUT_BG_B` collapses `>= 5×`).
- **Non-relay temporal transformation:** Matched-direction, matched-delivered-dose Sustained vs. Fragmented emission challenge: Org B peak difference `>= 0.25` (`>= 5×` ratio), while static linear matched-filter relay difference `< 0.02`.
- Quantify transition entropy, conditional dependencies, and non-monotony vs. periodic ring and uniform randomness.

### G3 — Experience-Conditioned Endogenous Trajectories (Primary)
- Balanced, matched-energy, order-reversed histories (`H_fwd` vs `H_rev` vs `H_shuf` vs `H_none`) from identical checkpoints, identical silence, paired randomness, plus held-out variants.
- Directional transition bias `D_dir = P(fwd_step) - P(rev_step)` in silence: `H_fwd >= +0.30`, `H_rev <= -0.30`, `|H_shuf| <= 0.15`, `|H_none| <= 0.15` across early/middle/late windows.
- **Causal mediation:** Targeted slow-state / plastic-weight transplant from `H_rev` into `H_fwd` (preserving active & `BG` state) reverses `D_dir` (`>= 70%` flip), separating active replay from passive drift.

### G4 — Demonstrable Functional Utility of Autonomous Computation (Primary)
- **Challenge:** Offline Transitive Relational Integration — during Experience, present `(X→Y)` and `(Y→Z)` separated by long ITI (`>> tau_slow`, zero direct `X,Z` co-presentation) plus matched isolated distractor `W`.
- **Paired Branches from common post-experience checkpoint (all pathways restored before probe; no-probe subtraction included):**
  1. `INTACT_SILENCE` (`T_sil = 3,000` steps, audited `0` sensory writes)
  2. `CUT_SILENCE` (`ek == 8` inter-assembly recruitment cut during silence; `BG` warm, passive weights/traces evolve identically; restored before probe)
  3. `SHUFFLED_SILENCE` (matched-energy random endogenous activation during silence; restored before probe)
  4. `NO_IDLE` (immediate probe, `T_sil = 0`)
  5. `RESCUE_SILENCE` (cut intact `ek == 8`, replay recorded `X→Y→Z` episodes during silence; restored before probe)
- **Metric & Floor:** Transitive target advantage `U_trans = resp(Z) - resp(W)` (no-probe subtracted) on restored external probe `X`:
  - `U_trans(INTACT_SILENCE) - U_trans(CUT_SILENCE) >= +0.10`
  - `U_trans(INTACT_SILENCE) - U_trans(SHUFFLED_SILENCE) >= +0.10`
  - `U_trans(INTACT_SILENCE) - U_trans(NO_IDLE) >= +0.10`
  - `RESCUE_SILENCE` restores `>= 70%` of intact advantage.
  - Evaluated across `>= 4` fresh roots and held-out history variants (`V_A..V_D`), with paired root-wise effect estimates and uncertainty.

### Cross-Regime Requirement
- Single uninterrupted `18,000`-step lifetime (zero resets, zero phase switches, zero scheduler):
  - `0..1500`: Experience A (`H_fwd`)
  - `1500..6500`: Extended Silence 1 (`5,000` steps) → verify G1/G2/G3 (`H_fwd` bias)
  - `6500..8000`: Unexpected/Novel Experience B (`H_rev`) → verify intact sensory responsiveness
  - `8000..15000`: Extended Silence 2 (`7,000` steps, past slow-trace equilibration) → verify adaptation to `H_rev` and sustained regeneration
  - `15000..18000`: Renewed mixed sensory probes → verify G0/G1/G2 sensory selectivity intact.
