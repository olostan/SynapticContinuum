# SynapticContinuum V4 — Campaign 08 Decision Journal ("The Self-Developing Continuum")

**Issue:** [#120](https://github.com/olostan/SynapticContinuum/issues/120)  
**Branch:** `feat/v4-dev-campaign-08` (from `main` @ `3a37a8e1752bbd589afb67295c6980a4e4860ce6`)  
**Started:** 2026-12-27 01:52 PST (4-hour initial resource envelope → hard closeout budget ~05:52 PST)  
**Co-Investigator:** Autonomous Scientific Co-Investigator (Antigravity / Gemini)  
**Hardware Fleet:** `x299` (`cuda:0` RTX 3080 Ti `sm_86` 12 GiB; `cuda:1` RTX 5060 Ti `sm_120` 16 GiB, 32 MiB L2), `lenobox` (Ryzen 5 PRO 5650GE 12t CPU). (`mac.lan` unreachable at launch.)

---

## D001 — Initial Forensic Diagnosis of Post-C07 Live Runtime (`2026-12-27 02:00 PST`)

**Source inspection:** `v4/runtime/continuum_engine.cpp`, `v4/runtime/significance_field.hpp/.cpp`, `v4/runtime/reflective_interest_field.hpp`, `v4/apps/v4_eval_c07_wave22_i64ab_synergy.cu`, `v4/apps/v4_eval_c07_wave24b_t1_t2_t3_unlock.cu`.

**Five concrete architectural bottlenecks diagnosed:**
1. **End-of-corpus silence blindspot (`continuum_engine.cpp:2696-2701`, `dev_world_c02.cpp:413-415`):** When a corpus exhausts (`active_cursor_ >= active_indices_.size()`), 0 packets arrive, yet `metrics_.in_silence` stays `false` outside explicit `--silence-after-sec` windows. Genuine silence should be sensed intrinsically (sensory-drive EMA), not gated on a world-clock boolean.
2. **Passive `RelChangeNode[32]` + slot-ordered differences (`significance_field.cpp:2017-2127`):** `diff = unit(proto_j - proto_k)` uses assembly slot index `k < j` (not observed temporal order), and `RelChangeNode` is **never read** by `query_interpretation`, `eval_sig_batch_device`, `W_endo_256`, or assembly geometry. Meanwhile `C_couple` is monotonic (`>= 0.08` permanently excludes `(k, j)`), guaranteeing absorbing exhaustion after at most `12*11/2 = 66` pairs.
3. **Starved reflective sweeps (`significance_field.cpp:2266`):** `b.recon.silence_sweep()` is only invoked inside the normal concern-revival path, never in the `--c07-phase-ctc` / `--c07-adj-rel` branch; endogenous wakes can sit unprocessed once concerns habituate.
4. **C07 lab shortcuts that won't transfer directly:**
   - `I64B` (`wave22`) uses a *diagonal* coordinate metric `g[D]` on axis-aligned synthetic subspaces (`dims 0..7`), which breaks under arbitrary orthogonal rotations (real 64D Hadamard embeddings).
   - `I65B` (`wave24b`) is a 6-epoch offline deflationary power-iteration loop on 16 static vectors, not a persistent online dynamical process.
5. **Repeated-clue relaxation in `ReflectiveInterestField::score_one()`:** Re-applies all stored clues on every sweep even with zero new evidence. Needs calibrated evidence-deduplicated posterior semantics so revisits only shift beliefs when genuinely new acquired structure or observations arrive.

**Initial 3-Track Fleet Breadth-First Strategy:**
- **`x299 cuda:0` (RTX 3080 Ti):** **Track A — First-Class Temporal Transformation Operators & Residual Subspace Unlocking** (`TransformOperatorBank`, rotation-invariant low-rank operators learned from *observed* temporal transitions, applied during silence to awaken remote memories and discover second-order residual operators `T1 → T2`, plus causal transfer to unseen domains).
- **`x299 cuda:1` (RTX 5060 Ti, 32 MiB L2):** **Track B — Heterogeneous Local-Geometry Field (`G_k = (1-α)I + α U_k U_k^T`) & Reciprocal Multiscale Dynamics** (replacing diagonal `g[D]` with rotation-invariant per-assembly rank-`r` subspaces, testing simultaneous heterogeneous regional evolution, remote memory awakening, and earned quiet without fixed-point collapse).
- **`lenobox` (CPU 12t):** **Track C — Calibrated Evidence-Deduplicated Reconsideration & Operator-Mediated Hypothesis Genesis** (fixing repeated-clue double-counting in `ReflectiveInterestField` and testing whether acquired operators can propose non-observed candidate hypotheses that causally improve reconsideration without laundering imagination into evidence).

**Honest baselines required from Run 1:** Static pairwise similarity (`I63`-like), diagonal metric (`I64B`-like), sham-rotated operators/subspaces, no-silence control, and an online recurrent/MLP comparator where relevant.

---

## D002 — Wave 1 Parallel Fleet Discovery Results (`2026-12-27 02:08 PST`)

All three distinct hypotheses ran in parallel across `x299 cuda:0` (RTX 3080 Ti), `x299 cuda:1` (RTX 5060 Ti), and `lenobox` (CPU 12t):

1. **Track A (`I66`, `x299 cuda:0`, `docs/campaign08_evidence/wave1a_operator_unlock.json`):**
   - Controlled rotated-subspace crucible (`n=32`, arbitrary $O(64)$ rotations): after fixing residual normalization before LOO coherence checking, `OP_FIELD_RANK_R` achieved **`T1_Cos=0.927`, `T2_Cos=0.722`, `RemAwak=1.000`, `UnseenT1=+0.2571`, `UnseenT2=+0.1313`**, **`NullSpur=0.00`, `NullQuiet=1.000`** — beating `NO_SILENCE` (`0.000`), `STATIC_PAIRWISE` (`0.000`), `DIAGONAL_METRIC` (`T2=0.000`), `ONLINE_W_FWD` (`-0.6592` on orthogonal unseen domain), and `SHAM_OP` (`-0.1865`).
   - **Real *StoryWorld C06* (39 temporally oriented transitions, zero keywords, zero LLM):** extracted 4 operators; **`Op #1` (`LOO_coh=0.526`)** linked *Pinehollow* `ph_ch06 (113→114)` (*"Down in the cool stone cellar David heard a clear metallic..."* → *"Jasper sat beside the cider barrels with his frayed red [collar]"*, `al=0.749`) with *Alderbrook* `ab_ch07 (47→48)` (*"Down at the boathouse dock, Old Arthur heard a faint metallic..."* → *"Pip darted out from beneath the cedar skiff with his leather [bell collar]"*, `al=0.701`)!
   - **Unseen *Riverbend Almanac* (90 transitions):** SW-C06 rank-4 operators captured **`1.59×`** more transition delta energy than equal-rank sham (`0.0917` vs `0.0576`).

2. **Track B (`I67`, `x299 cuda:1` RTX 5060 Ti, `docs/campaign08_evidence/wave1b_local_geometry.json`):**
   - **Confirmed critique of C07 `I64B`:** Under arbitrary 64D rotations (`n=24`), diagonal `DIAGONAL_I64B` **collapsed completely** (`RemRecall=0.000`, `HeteroSpec=+0.2588` vs `STATIC_ISO +0.2541`).
   - **`HETERO_SUBSPACE_I67`** (per-assembly rank-2 orthonormal Sanger subspace $G_k = (1-\alpha)I + \alpha U_k U_k^\top$) achieved **`SubAlign=0.637`, `HeteroSpec=+0.6290` (`2.43×`), `RemRecall=0.979` (vs `0.000`), `QuietEnd=0.938`**.
   - **L2-resident `sm_120` throughput:** `33.09 us/tick` (`K=32`, `16 KiB`) and **`40.96 us/tick` (`K=256`, `128 KiB`)**.

3. **Track C (`I68`, `lenobox` CPU, `docs/campaign08_evidence/wave1c_calibrated_recon.json`):**
   - Exposed C07's repeated-clue bug quantitatively (`n=64`): `C07_REPEATED_RELAX` drifted **`0.3156`** over 10 sweeps with zero new evidence and caused **`100%` (`1.000`) false overconfidence** on a single weak 0.12 clue.
   - `CALIBRATED_OP_PROPOSE` achieved **`RepeatDrift=0.0000`, `WeakInflation=0.000`, `OpUnlockAcc=1.000` (vs `0.000` `CALIBRATED_NO_OP` and `CALIBRATED_SHAM_OP`), `NoiseResist=1.000`**.

**Decision:** Immediately integrate unified `I66 + I67 + I68` + intrinsic sensory-drive silence detection + unstarved reflective sweeps into the live V4 runtime (`V4SF v8` + `V4RI v3`), then test on living individuals with genuine post-corpus silence, matched-prefix counterfactual forks, and a clean interleaved multi-story corpus (zero `is_silence=1` placeholders).

---

## D003 — Wave 2 & Wave 3 Live Integrated Results (`2026-12-27 02:33 PST`)

1. **Wave 2C Honest Conventional Baseline Showdown (`lenobox` CPU, `n=32`, $O(64)$-rotated, `wave2c_baselines.json`):**
   - `ONLINE_MLP_2LAYER`: `RemAwak=0.969`, `UnseenT1=+0.0903`, `UnseenT2=-0.0935`, `NullSpur=1.00`, `NullQuiet=0.000`.
   - `EPISODIC_KNN_DELTA`: `RemAwak=1.000`, `UnseenT1=+0.2370`, `UnseenT2=-0.0588`, `NullSpur=1.00`, `NullQuiet=0.000`.
   - `UNGATED_PCA_DELTA`: `RemAwak=1.000`, `UnseenT1=+0.2520`, `UnseenT2=+0.1234`, `NullSpur=3.00`, `NullQuiet=0.000`.
   - `OP_FIELD_I66_I67`: **`RemAwak=1.000`, `UnseenT1=+0.2520`, `UnseenT2=+0.1234`, `NullSpur=0.00`, `NullQuiet=1.000`**.

2. **Wave 2A Live 3-Seed Multi-Story (`RTX 5060 Ti`, `seeds 8801–8803`, clean 165-item corpus, `wave2a_multistory_3seed.json`):**
   - `C08_SELF_DEV`: `sel_err=0.4370`, `p2_err=0.4216`, `ops=6.0`, `hyp=5.7`, **`win=2.00` (`6/17 = 35.3%`)**, `qsk=520.7`, `set=9.7/31.7 (30.6%)`, `flp=16.3`, `0` leaks.
   - `C08_OP_SHAM`: `sel_err=0.4367`, `p2_err=0.4148`, `ops=6.0`, `hyp=5.7`, **`win=0.33` (`1/17 = 5.9%` — `6.0×` lower!)**, `qsk=519.0`, `set=10.0/32.7`, `flp=16.0`, `0` leaks.
   - `C07_ADJ_REL`: `sel_err=0.4361`, `p2_err=0.4184`, `set=37.0/45.0 (82.2%` repeated-sweep inflation!).
   - `C06_NO_RECON`: `sel_err=0.4368`, `p2_err=0.4198`, `0` interests.
   - *Forensic catches from Wave 2A/2B:* (a) `op_node_count == 6` blocked new operators across worlds; (b) `ingest_world_packets()` overwrote intrinsic `metrics_.in_silence`; (c) `rem_awaken` was `0` at `0.48` threshold and operators hadn't yet written directly into `W_endo_256`.

3. **Wave 3 Live Upgrades + Counterfactual Forks (`RTX 3080 Ti`, `wave3_counterfactual_forks.json`) + Live Trace (`v4_eval_c08_live_trace`):**
   - Added lifelong lowest-coherence operator slot recycling, direct `W_endo_256` operator coupling (`c08_op_pred_hits`), calibrated `0.40` subspace remote-awakening threshold, and preserved intrinsic `in_silence`.
   - ASan+UBSan `v4_test_c08_integrity`: **ALL PASSED (0 failures)**, including byte-exact `V4SF v8 + V8C8 + V4RI v3` round-trip and fail-closed rejection of v7 headers and truncated blobs.
   - Live 165-item `SignificanceField` trace (`v4_eval_c08_live_trace`): **`ops=7` (recycled `Op #6` `0.391` → `Op #7` `0.466`), `rem_awaken=12`** (lifting `raw_cos=-0.068 → sub_cos=0.453` on *Riverbend* weathervane link), **`op_hyp=7`, `op_win=3`, `flp=7`, `silC=297`, `op_quiet=1` (`op_qsk=147`)**.
   - Live CUDA Counterfactual Forks (`REF_L0_SWC06` checkpointed pre-silence → 4 forks on unseen *Riverbend*):
     - `F_C08_SELF_DEV`: **`in_sil=True`**, `ops=10`, `hyp=10`, **`win=1`**, `pred=10`, `qsk=681`, `flp=13`, `sel=0.3034`, `p2=0.3938`.
     - `F_C08_OP_SHAM`: `in_sil=True`, `ops=13`, `hyp=9`, **`win=0`**, `pred=13`, `qsk=679`, `flp=12`, `sel=0.3044`, `p2=0.3933`.
     - `F_C08_NO_SIL`: `in_sil=True`, `ops=0`, `hyp=0`, `win=0`, `flp=4`, `sel=0.3036`, `p2=0.3932`.
     - `F_C07_ADJ_REL`: **`in_sil=False`** (blind to end-of-corpus silence!), `ops=0`, `set=9`, `flp=6`, `sel=0.3044`, `p2=0.3933`.
   - *Honest boundary:* Live 1-step `sel_err` / `p2_err` remains near-null (`-0.0010` vs sham/C07) and `rem_awaken` remained `0` inside the full GPU fork run (vs `12` in standalone `SignificanceField` trace, likely because live `DevWorldC02` paces `observe_transition` with different assembly recruitment timing than sequential `v4_eval_c08_live_trace`). Both are documented transparently.

**Decision:** Run Independent Scientific Reviewer adversarial audit, fix any blockers found, write `docs/CAMPAIGN_08_REPORT.md`, commit clean small-Git artifacts, push `feat/v4-dev-campaign-08`, and open reviewable PR (no self-merge).

---

## D004 — Independent Scientific Review Resolution & Wave 3B Live Verification (`2026-12-27 02:44 PST`)

- **Independent Scientific Reviewer audit (`303ba88f`):**
  - Caught **Blocker 1**: `--c06-disp-law multiscale_full` was silently ignored by `continuum_v4_run.cpp:414` (only accepted `"multiscale"`), leaving `c06_active_assemblies = 0` in Wave 2A/Wave 3 live CUDA runs. Fixed fail-closed in `continuum_v4_run.cpp` (accepts both `"multiscale"` and `"multiscale_full"`, exits `2` on unknown strings) and fixed `run_c08_wave2_live.py`.
  - Caught **Blocker 2**: corrected `c08_op_pred_hits` comment in `significance_field.hpp` to accurately describe silence-time `W_endo_256` writes.
  - Resolved hardening items: `V4RI v3` `deserialize()` rejects `state != EMPTY && n_hyps == 0`; `v4_test_c08_integrity.cpp` now explicitly tests fail-closed rejection of `obs.is_observed == 0` and `op.is_observed == 1` (`15/15 PASS` under ASan+UBSan); removed superseded `wave2b_counterfactual_forks.json`.
- **Wave 3B Live Active-Assembly Verification (`RTX 5060 Ti`, `seed = 8811`, `21` active assemblies, `wave3b_live_active_assemblies.json`):**
  - `C08_SELF_DEV` vs `C08_OP_SHAM`: **`c08_remote_awakenings = 70 vs 3` (`23.3×`)**, **`c08_op_hyp_wins = 3/9 vs 1/10` (`3.0×`)**, **`c06_endo_silence_cascades = 1,424 vs 1,081` (`+31.7%`)**, `selected_policy_cos_error = 0.4330 vs 0.4369`, `p2_cos_error = 0.4274 vs 0.4162`, `c08_op_quiet_skips = 474`, `in_silence = True`, `0` leaks.
- **Closeout:** All small-Git evidence verified, headers verified (`sm_86` + `sm_120`), zero running Continuum processes, ready for PR submission (no self-merge, no automatic gate promotion).
