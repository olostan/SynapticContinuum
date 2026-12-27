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
- **Closeout (PR #121 Intermediate Milestone):** All small-Git evidence verified, headers verified (`sm_86` + `sm_120`), zero running Continuum processes, opened PR #121 (`c83ba37`) as an intermediate scientific milestone.

## Wave 4–7 Continuation (2026-12-27, Post-PR #121 — Solving the Deeper Exhaustion Problem)

### D007 — Diagnosing Wave 3B's `t = 60s` Permanent Freeze (`L_BASE_10M`)
- **Decision:** Observe the integrated Wave 3B individual in Vivarium for 10 minutes of zero-input silence (`RTX 5060 Ti`, `seed=8811`) before designing new mechanisms.
- **Finding (`docs/campaign08_evidence/wave5_base_10m_freeze.json`):** Wave 3B froze completely at `t = 60s` (`ops=13, rem=68, hyp=10, win=3, ctcB=27, silC=1476, swp=446, flp=21` unchanged from `t = 60s` to `t = 590s` while `qsk` climbed `306 -> 5,499`). Confirming the owner's concern: static first-order operators merely postpone exhaustion.

### D008 — 4D Reciprocal Modulation, FitzHugh-Nagumo Sleep-Wake, & 2nd-Order Meta-Operators (`I69`–`I70`)
- **Decision:** Prototype 4D reciprocal modulation (`M = [ten, lp, sat, ap]`) + WLC focus fatigue + grounded `SynthPool` (`is_observed = 0`) + tethered subspace reframing (`Wave 4A`, RTX 3080 Ti) and 2nd-order meta-operators $M_{ab}: T_c \mapsto T_c'$ (`Wave 4B`, lenobox), then integrate into live runtime as `V4SF v9 + V9C8`.
- **Critical Discovery & Fix during Wave 5 Null-World Stress Test:** At `N=64, D=64`, cubic-weighted LOO coherence cherry-picked random correlations in isotropic noise (`ops=10, rem=5,531`), and unconstrained 2D subspace cosine inflated noise to `~0.64`. Replacing cubic LOO with a **Marchenko-Pastur excess-eigenvalue gate**, adding a **strict 64D empirical floor (`>= 0.30–0.32`)**, and replacing memoryless softmax with **FitzHugh-Nagumo hysteretic sleep-wake (`enter >= 0.78, exit <= 0.22`)** eliminated 100% of null-world hallucinations across 24 simulated hours (`864,000` ticks: `ops=0, rem=0, comp=0, meta=0, refr=0, rest=97.39%`, `wave6_24h_continuous_day.json`) while sustaining flat `28–32 us/tick`, bounded `w_endo_frob = 1.49 -> 1.48`, and `RestFr = 0.754 -> 0.751` on the real 165-item corpus.
- **Integrity:** `v4_test_c08_integrity` **17/17 PASS** under ASan+UBSan (`V4SF v9 + V9C8 + V4RI v3` byte-exact round-trip + fail-closed corruption checks).

### D009 — Self-Learned Metaregulatory Law (`I71`) & Recursive Contrastive Morphogenesis (`I72` / `I72-R`)
- **Decision:** Test two deeper self-development hypotheses on `lenobox` while running 30-minute live Vivarium twins (`L_V9_SELF_30M` vs `L_V9_SHAM_30M`) on `x299` dual GPUs:
  1. **`I71` (`wave6b_learned_metareg.json`):** Online contextual adaptation of `Theta_reg[3x4]` from intrinsic LP automatically specialized to `[0.63, 0.16, 0.21]` on `WorldA_Conc` vs `[0.06, 0.09, 0.85]` on `WorldB_Deep` (`4.00` vs `1.00` concrete / `3.00` balanced), with `NullFP = 0.00, NullRest = 1.000`.
  2. **`I72` (`wave7_i72_morphogenesis.json`) & `I72-R` (`wave7b_i72r_recursive_morph.json`):** Treating an acquired operator's empirical hit/miss boundary during silence as an active internal experiment (`Welch t >= 2.8` cross-validated) recovered hidden causal context axes buried beneath larger irrelevant clutter (`AxisCos = 0.752` vs `0.074` unsupervised 2-means), unlocked masked conditional operators (`CondOpCos = 0.811` vs `0.012`), and recursively self-terminated at exact latent world complexity (`0.000 / 0.000 / 1.000 / 1.969` splits across `0/1/2/3`-regime worlds; `NullFP = 0.000`).

### D010 — Live 30-Minute Zero-Input Vivarium Twins & Pure-History Counterfactual Transfer (Completed)
- **Result (`wave6_live_30m_vivarium.json`, `wave6_unseen_c05_transfer.json`):** `L_V9_SELF_30M` sustained active development across all 30 minutes (`1,010` vs `28` remote awakenings [`36.1×`], `960` vs `15` comp [`64.0×`], `6,485` vs `1,254` silC [`5.17×`], late stance flip at `t = 1,275s`). On 100% unseen `storyworld_c05`, pure-history counterfactual `FORK_SELF_30M` vs `FORK_SHAM2SELF_30M` (identical GPU & `--c08-self-dev` law, differing only in prior 30m silence) produced **`+103` vs `+8` (`12.9×`)** remote awakenings, **`+103` vs `+7` (`14.7×`)** comp, and **`+1,601` vs `+739` (`2.17×`)** silC, at identical `sel_err` (`0.3891` vs `0.3892`).

### D011 — Wave 8 Cumulative Autonomous Development Crucible (`I73`, 100% Disjoint Val/Test Split)
- **Decision:** Test whether chaining coarse operator extraction → recursive contrastive mitosis (`I72-R`) → 2nd-order meta-synthesis (`I70`) during zero-input silence can unlock a 4th latent Domain D that had **ZERO observed transitions**, using persistence-trap distractors (`src_i` itself in the witness bank) so raw persistence scores `0.000`.
- **Reviewer Catch & Fix:** Independent Scientific Reviewer flagged val/test overlap in Domain-D gating; separated into disjoint unpaired validation pool (`val_src_d`/`val_witness_d`) vs disjoint held-out test set (`heldout[3]`/`test_witness_d`).
- **Result (`wave8_i73_cumulative_dev.json`, `n=32`):** `C08_I73_CUMULATIVE` unlocked disjoint Domain D (`0.000 -> 0.000 -> 0.000 -> 0.477`, `MetaCos = 0.454`, `Splits = 1.750`, `NullFP = 0.000`), while `CYCLIC_V9_NO_MORPH`, `STATIC_V8_NO_META`, `SHAM_DEV`, and `NULL_ISOTROPIC` all scored exact `0.000`.

### D012 — Live `V4SF v10 + V10C8` Integration & QMC Lock-In Discovery
- **Decision:** Integrate `W_endo_256` residual novelty-vs-rehearsal gating (`I73`), live contrastive assembly mitosis + conditional operators (`I72`), and plastic metaregulatory law `theta_reg[3×4]` (`I71`) into `SignificanceField` (`V4SF v10 + V10C8`).
- **Discovery during 24h Stress Test:** Greedy `argmax(w_reg)` caused Regime 1 exploration lock-in after Hour 1 (`d_met = 0, d_ref = 0` in Hours 2–24). Replacing `argmax` with deterministic **golden-ratio QMC sampling** (`0.6180339887 * tick mod 1`, zero RNG) immediately restored multi-regime exploration (`d_met = 25, d_ref = 357` in Hours 1–12), flat `24.7–28.3 us/tick`, bounded `w_endo = 1.17 -> 1.25`, and exact **`0` false positives across 864,000 null-world ticks (`rest = 97.68%`)**.
- **Integrity:** `v4_test_c08_integrity` **`26/26 ALL PASSED`** under ASan+UBSan (`V4SF v10 + V10C8` byte-exact round-trip + fail-closed `v7`/`v8`/`v9`, `V10C8` magic, and `NaN` in `theta_reg` rejection). Independent Scientific Reviewer verified **PASS** on `V4SF v10` non-circularity, bounds safety, and fail-closed serialization.

### D013 — Live 15-Minute `V4SF v10` Vivarium Observation (Completed)
- **Result (`wave10_live_v10_15m_vivarium.json`, `seed=8840`, `all_finite = true`, `sil_obs = 0`):** `L_V10_SELF_15M` (`RTX 5060 Ti`) vs `L_V10_SHAM_15M` (`RTX 3080 Ti`) achieved **`556` vs `13` (`42.8×`)** remote awakenings, **`242` vs `7` (`34.6×`)** genuine `W_endo`-novel discoveries (with `134` rehearsals cleanly filtered at `LP=0`), **`145` vs `3` (`48.3×`)** 2nd-order meta-operators, **`10/34` vs `0/8`** endogenous hypothesis wins against observed clues, and **`4,862` vs `1,143` (`5.55×` silent delta)** silence cascades. Most remarkably, plastic `theta_reg[3×4]` **autonomously inverted its prior** from `[0.12, 0.57, 0.31]` → `[0.08, 0.35, 0.57]` (t=495s) and settled into a balanced `[0.07, 0.48, 0.45]` equilibrium (t=885s).

### D014 — Wave 11 Fleet-Wide Discovery: Breaking `V4SF v10`'s Linear Interference & Global-Law Ceilings (`I74` + `I75`)
- **Decision:** Challenge our own `V4SF v10` assumptions across all 3 fleet devices in parallel:
  1. **Wave 11A (`I74`, `RTX 3080 Ti`, `wave11a_i74_durable_staircase.json`):** Replace linear `W_endo` with GPU-L2-resident `M=512` `ConsolidatedTraceBank`. Broke linear interference (`Gen2Cut = 0.992` vs `0.059` `LINEAR_W_ENDO_V10`), achieved `Gen1Ret = 1.000, Gen3DomD = 1.000`, **exact `0.000` late rediscovery** (vs `1.000` `RING_BUFFER_V9`), and `NullFP = 0.000`.
  2. **Wave 11B (`I75`, `lenobox`, `wave11b_i75_hetero_regions.json`):** Replace bank-global `theta_reg` with per-region plastic $\Theta_{\text{reg}}^{(k)} \in \mathbb{R}^{3 \times 4}$ + redundant-region merge. Achieved **`LawTV_AB = 0.470`** (`16.2×` stronger than `GLOBAL_METAREG_V10 = 0.029`), `RegB_w2 = 0.745` vs `0.378`, `MergeRt = 0.344`, `NoisQ = 1.000`, `NullFP = 0.000`.
  3. **Wave 11C (`RTX 5060 Ti`, `wave11c_multiday_gpu.json`):** Fused GPU-resident `K=16/64/256` heterogeneous regions × `M=512` sparse bank ran at **`7.16 / 13.11 / 49.08 us/tick`** (`261–336 KiB` L2-resident), and a 72-hour + Day-3 new-experience trajectory demonstrated `G1/G2/G3 = 1.00/1.00/1.00`, `0` rediscoveries across Hours 6–72 (`2,376,000` rest ticks), immediate Day-3 awakening (`DomE = 1.00`), and zero catastrophic forgetting.
- **Closeout (Wave 11):** All Wave 11 fleet-wide analytical prototypes committed (`f3b0fec`).

### D015 — Wave 12: Live `V4SF v11 + V11C8` Zero-Scaffold Integration & 15-Minute Vivarium Twins (Completed)
- **Decision:** Remove all analytical scaffolds from Wave 11 and integrate `I74` (`durable_bank[128]` + emergent multi-hop chaining) and `I75` (per-region plastic `asm_theta_reg[k]`, asynchronous local FitzHugh-Nagumo rest, cross-region wake pulses) directly into live `SignificanceField` (`V4SF v11 + V11C8`).
- **Verification & Review:** `v4_test_c08_integrity` **`32/32 ALL PASSED`** under ASan+UBSan; Independent Scientific Reviewer returned **PASS WITH 0 BLOCKERS** (recommended Caveat #1 meta-op rehearsal LP fix applied and re-verified).
- **24-Hour Live `SignificanceField` (`wave12_v11_24h_day.json`):** `LawTV: 0.000 -> 0.323`, `14` emergent chains (`11` Hr 1, `3` Hr 2, `0` Hrs 3–24), `22.7–23.2 us/tick`, **exact `0` FP across 864k null-world ticks (`rest = 96.37%`)**.
- **15-Minute Live Vivarium Twins (`wave12_live_v11_15m_vivarium.json`, `seed=8850`, `all_finite = true`, `sil_obs = 0`):** `L_V11_SELF_15M` (`RTX 5060 Ti`) vs `L_V11_SHAM_15M` (`RTX 3080 Ti`) achieved **`104` durable slots == `104` novel discoveries** (clean diminishing-returns saturation `+61, +17, +11, +6, +5, +2, +2, +0`, `0` eviction churn, vs `18` sham), **`462` rehearsals filtered at `LP=0`**, **`8` vs `0` emergent chained discoveries**, **`3` vs `0` cross-region wakes**, **`126` vs `1` (`126×`) meta-ops**, **`LawTV = 0.032` vs `0.000`**, and **`2/15` vs `0/7` endogenous hyp wins**.
- **Campaign 08 Final Closeout Integrity Audit:** Hardened regional state lifecycle on assembly recycling (`asm_subspaces`, `asm_wlc_fatigue`, `asm_theta_reg`, `asm_m_endo`, `asm_lp_base`, `asm_resting`, `asm_reg_init` cleanly reset; mitosis child given unique `asm_ids`), tightened `V11C8` `deserialize()` range/boolean guards, verified exact bit-for-bit 20-sweep post-restore continuation parity and post-recycling round-trip under ASan+UBSan (`38/38` checks PASS), clarified unique meta-operators vs. repeated synthesis events (`c08_meta_ops`), and documented scaling/durable-bank turnover limitations for Campaign 09. Clean small-Git commit pushed to `feat/v4-dev-campaign-08` (PR #121), headers verified (`sm_86`/`sm_120`), zero running Continuum processes, all GPUs idle. Ready for final merge review (no self-merge, no automatic gate promotion).
