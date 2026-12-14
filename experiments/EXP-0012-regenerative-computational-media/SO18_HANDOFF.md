# EXP-0012 SO-18 Handoff — Priority Frontier After SO-17

- **Predecessor Campaign:** SO-17 (`experiment/exp-0012-so17-first-voice`, base `main` `b8bd377fc897d0140f6fc18339922e2cddd074e6`; see [SO17_REPORT.md](SO17_REPORT.md) and [SO17_DECISION_LOG.md](SO17_DECISION_LOG.md)).
- **Current Gate State Inherited (`G5 OPEN`):** `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`.
- **Consumed SO-17 Seed Bands (DO NOT REUSE):** Discovery `226xxx`/`227xxx`; Sealed Confirmation `126xxx`/`127xxx` (plus SO-16 `224xxx`/`225xxx` & `1241xx..1258xx`).
- **Proposed Fresh SO-18 Seed Bands (verify zero prior collision at launch):** Discovery `228xxx`/`229xxx`; Sealed Confirmation `128xxx`/`129xxx`.
- **Fleet Advisory (`D16`):** Verify `x299` availability after garage relocation before scheduling dual-GPU `Qwen3-4B` / `SmolLM2-1.7B` workloads; use **M5 Pro** (`clang++` C++20 / MLX) and **Lenobox** (`12t`) for rapid native substrate integration.

---

## Priority 1 — Activation-Carried Predictive History (`#80#issuecomment-7688607345`)
- **Starting Evidence:** Track 4 Sealed (`127101..127116`, `results/so17_t4_sealed_1271xx.json`) passed `4/4` prospective hypotheses (`MultiP1HO=0.6872` vs isomorphic `NODE_LOCAL_MATCHED 0.1547`, `FIXED_LAG_TAP_K10 0.2391`, `SHUFFLED 0.0916`; `4.60x` causal `p_in` transplant selectivity; `0.00e+00` 2-packet OS-process parity), but remains scoped to a 5-region synthetic DAG with a 2-slot FIFO hub queue.
- **Required SO-18 Extensions & Controls:**
  1. **Concurrent Selective Packet Merging (`K > 2` Overlap):** Replace Track 4's bounded 2-slot FIFO wave queue with learned/salience-gated selective packet merging (`p_merge`) when `3+` waves converge at Hub `X`, comparing against equal-byte `NODE_LOCAL_MATCHED` and fixed-order FIFO.
  2. **Longitudinal Integration with Adaptive Clocks (`T = 120,000`):** Couple `PACKET_CARRIED` propagation histories (`W_pp = expm(skew)`) into Track 2B's 8-region adaptive-tempo hierarchy (`H=256`, salience-retained non-FIFO `endo_buf`), testing whether activation-carried dwell histories outperform node-local traces on delayed multi-hop consolidation (`hop2`/`hop3`) across `I_ext=0` gaps.
  3. **Frozen-LLM Layer-Specific `K/V` Temporal-Slot Conditioning:** Move beyond single-snapshot `L_mid` / `C-Cal` packets by projecting temporal activation packets (`p_in(t-k)..p_in(t)`) into layer-specific frozen-LLM `K/V` slots, tested strictly against **equal-slot snapshot controls** (`K/V` slots filled with repeated/static `a_out(t)` or shuffled packet order) and `SIMPLE_TRANSPARENT_READOUT`.

---

## Priority 2 — Developmental Organ Use & Expressive Self-Supervision (`D06` / `Track 3` Recovery)
- **Why Track 3 Failed (`227001..227004`, `results/so17_t3_multirate_diag.json`):** Cold-start `MULTIRATE_REAFFERENCE` pulled prompt-end `h_mid` toward standalone text `r_text`, pushing the ungrounded `30,720`-D soft prefix off the instruction-following manifold (`0.3889 -> 0.0278` autoregressive factor acc, degenerating to `'( ( ( ( ( ( ( ('`).
- **Day-1 SO-18 Protocol (`ideas/developmental-organ-use-and-expressive-self-supervision.md`):**
  1. **Anchor-Commissioned Warm Start:** Initialize from `Track 1B-v3`'s anchor-commissioned organ (`Organ C-Anchor` / calibrated readout-space `Organ B`, avoiding cold-start `30,720`-D prefix drift).
  2. **Calibrated Readout-Space Re-Afference + Grounded Listener Consequences:** Compute re-afferent discrepancy in calibrated readout/anchor space (`P_xi(z_t) -> \hat{r}_anchor` or calibrated logit space) rather than raw prompt-end `h_mid`, paired with a bounded grounded listener returning real consequential feedback (`r_world`) that alters subsequent internal state and behavior (closing the `G5` action-consequence loop).
  3. **Mandatory Factorial Attribution (`E_theta x A_phi`):** Separate native continuum plasticity (`E_theta` only) vs adapter fitting (`A_phi` only) vs co-adaptation (`E_theta + A_phi`) vs `OPEN_LOOP`, `CYCLE_ONLY_NO_GROUNDING`, and `SHUFFLED_CONSEQUENCE` controls, verifying `twin_hist_div > 0` (which remained `0.0000` in Track 3) and non-degradation of held-out `HELDOUT_UNSEEN` fidelity.

---

## Priority 3 — Unresolved Expressive & Adaptive-Tempo Integration (`G5` Gate Evaluation)
1. **Close Track 1A `LATE_ATTACH` & `HAB_Q` Gaps:**
   - In `1260xx`, organ-free development followed by late organ attachment (`LATE_ATTACH`) reached `HistAlign=0.9317` and `NOIN=4.07x` but trailed always-attached `NATIVE_R_COMM_V2` on `UNS_J` (`0.6972` vs `0.8315`). Test longer or replay-assisted post-attachment accommodation (`W_rec_s` + `Organ C-Anchor` commissioning) to close this gap.
   - Diagnose why `NATIVE_R_COMM_V2` tied fair `FIXED_THRESHOLD_ALERT` on `HAB_Q` (`0.7608` vs `0.7611`) and test genuinely graded habituation trajectories (non-binary repetition durations).
2. **Continuous Non-Episodic Drift Falsifier for Adaptive `omega_r` Clocks (`Track 2B`):**
   - `Track 2B` Sealed (`1262xx`) and `2B-v2` (`226281..226288`) falsified stateful `omega_r` clocks against `STATELESS_INPUT_CHANGE_B3` on piecewise-episodic jumps (`||Δu||=1.0`, `Acc/GF 0.1422` vs `0.0745`).
   - Test **continuous slow drift + sub-threshold jitter** (where `||Δu_t||` stays below single-tick jump triggers while cumulative error/novelty accrues, plus variable dwell times without abrupt boundaries), alongside integrating `2B-v2`'s **salience-retained non-FIFO `endo_buf`** at `T >= 120,000`.
   - Preserve `D05` discipline: report absolute associative duty (`R5..R7`) separately from sensory idling, and never equate simulated FLOPs to unmeasured hardware energy.
3. **`G5` Advancement Criteria:** Evaluate whether integrating (i) a multi-epoch continuing lifetime (`T >= 60k–120k`), (ii) activation-carried `K/V` history conditioning, (iii) calibrated replaceable expressive organs (`Organ C-Anchor` / `C-Cal` verified on `1261xx`), and (iv) a bounded real-task/domain listener consequence loop (where unsolicited native expressions or chosen silences alter future world interactions and learning) suffices to advance **`G5`** from **`OPEN`** to **`PROVISIONAL`** or **`PASS`** (within stated scope) under independent adversarial review.
