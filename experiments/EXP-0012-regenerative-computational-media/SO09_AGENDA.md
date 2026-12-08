# EXP-0012 SO-09 Scientific Agenda — Grow an Experience-Grounded Inner World

- **Charter:** [`olostan/SynapticContinuum#62`](https://github.com/olostan/SynapticContinuum/issues/62)
- **Date:** `2026-12-07` (`T0 = 2026-12-07T21:39:49-08:00` / `2026-12-08T05:39:49Z`)
- **Global Heavy Cutoff (`T0 + 480 min`):** `2026-12-08T05:39:49-08:00` (`2026-12-08T13:39:49Z`; rolling validation & cleanup reserve starts `~04:25 PST`; `$0.00` cloud spend)
- **Base `main` SHA:** `21e1aaa0d5e4ee5e9b9f6308ea0a91adc8e67e4a` (merged PR `#61`)
- **Branch:** `experiment/exp-0012-so09-inner-world`
- **Fresh Root Allocation (Zero Collision Verified):**
  - **Discovery:** `19501..19599` *(avoiding legacy `src/campaign.hpp:403` `19001+`)*
  - **Epoch A Sealed Holdout:** `109001..109008` (`n=8`, untouched until prospective freeze)
  - **Epoch B Sealed Holdout (if rolling second freeze):** `109101..109108` (`n=8`, strictly disjoint)

---

## 1. Mechanistic Diagnosis of SO-08 E5 & Core Hypothesis DAG

Code-level diagnosis of `SO08_FluidField` (`src/so08_e5_common_eval.cpp`) on the E5 common serialized CLIP world (`108201..108208`) identified four concrete structural bottlenecks explaining why it achieved `7/8` paired `B1->C1` reversal yet failed `a2c2_pre (-0.036)`, `2hop (-0.158)`, `ctx_min (-0.129)`, and silent consolidation (`ELAPSED_PASSIVE == FREEZE_PLAST_SILENT`):

1. **Subcritical Settling & Non-Error-Corrective `W`:** `a2c2` was itself a 2-hop chain (`A2->B2->C2`). During settle ticks (`!sensory_active`), `pos_sum <= 0.91` minus `dyn_thresh` + `a_adapt` makes recurrent gain subcritical (`A->B` decays before driving `B->C`), and the 4 Hebbian primitives lack error-corrective delta-rule projection `(v - Wk)k^T` and fast/slow separation.
2. **Additive-Only Context Drive:** Linear `i_sens + i_rec` cannot invert `X->C1` vs `X->C2` under `CTX_A` vs `CTX_B`, while `m_reg` decayed with `tau ~ 4` ticks (`3.5%` residual after 12 ticks).
3. **Non-Generative Silent Carrier:** `i_endo` was an uncorrelated `sin(0.29*tick + 0.67*i)` signal yielding `pe_pred_buf ≈ 0`, incapable of replaying or bridging separately learned `A->B` and `B->C` into `A->C`.
4. **Scheduled Probe Readout & Uncalibrated Speech Gate:** E5 live speech used the frozen E4 world constructor rather than `common_world.json`, had `25%` quiet false alarms without `"Rest"` suppression, and lost to `FACTORED_LINEAR`.

### Decision DAG (Adaptive — Follow Evidence, Not Fixed Matrix)
- **Node D1 (Mechanistic Unlock — Common World):** Can three genuinely distinct substrates — (A) `DeltaModField` (FluidField v2 with multiplicative `z_ctx` + `W_fast/W_slow` delta-rule + supercritical settling + trace-seeded 2-step silent replay), (B) `HopfieldFastWeightContinuum` (`HFC`, energy-based Hadamard bilinear key + `W_fast/W_slow` + iterative Modern Hopfield settling + silent chaining), and (C) `MetaPlasticMLP` (Gamian RTX 4050 Backpropamine-learned local plasticity MLP frozen at test time) — unlock **simultaneous positive `a2c2_pre/post`, `2hop`, `ctx_min`, `paired_rev`, and genuine silent-window `A->C` consolidation** above `NO_IDLE`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `SHUFFLED_SILENT_STATE`, and `FIXED_REPLAY`, while competing honestly against `COMPOSING_GRAPH_MEMORY`, `ADAPTIVE_LINEAR_W2`, and `ADAPTIVE_GRU` (matched online W2)?
  - *If A or B unlocks all 4 capabilities + silent benefit:* advance winner(s) into **D2 (Continuous Real-Substrate Education + LLM Experiences)**, **D3 (Intrinsic Sandbox Initiative)**, and **D4 (Event-Driven Live Expression)**.
  - *If C (`MetaPlasticMLP`) learns a superior local plasticity rule function:* export its frozen MLP weights into the C++ continuum and test zero-gradient W2/held-out topology transfer.
  - *If a mechanism fails (e.g. silent replay still null):* diagnose whether replay seeding, settling gain, or `W_slow` consolidation rate is the cause; test targeted intervention or pivot before burning budget.
- **Node D2 (Continuous Real-Substrate Education & LLM Experiences — G4 / I06):** Run persistent living lineages (with disk checkpoint/fork, no reset) on verified structured episodes generated offline by local `Qwen/Qwen3-0.6B` (pinned SHA `c1899de2...`, serialized verbatim under `configs/datasets/`) + CLIP/multimodal vectors. Withdraw teacher (`teacher_calls_test==0`) and outer optimizer; test mature life & fresh-init learned rules on unseen topologies vs `TEACHER_FREE`, `SHUFFLED_CURRICULUM`, `TEACHER_ONLY`, `EQUAL_COMPUTE_NO_TEACHER`.
- **Node D3 (Intrinsic Sandbox Initiative — G2 / I12):** On deterministic sandbox ports (`REST_ABSTAIN`, `INSPECT`, `QUERY_PREDICT`, `EXPRESS_ALERT`, zero hardcoded timers), test whether epistemic-uncertainty / Learning-Progress (`LP`) modulation produces history-sensitive information-seeking on unfamiliar/contradictory cues and selective rest once resolved, beating `RANDOM/PERIODIC_ACTION` and failing cleanly under state swap/lesion.
- **Node D4 (Event-Driven Live Asynchronous Expression — G5 / I07):** On the **exact same SO-09 common serialized world**, run persistent C++ `--mode live_server` IPC + frozen `Qwen/Qwen3-0.6B` L22 prefix adapter with calibrated `AbstentionGate` (zero `"Rest"` guard) and contrastive prefix training; measure `quiet_fa_rate == 0.0`, `same_cue_b1_exact_c1_to_c1new`, `same_cue_x_ctxA_vs_ctxB`, beating `FACTORED_LINEAR`, with exact before/after decode ticks and `bg_tick_errors == 0`.
- **Side Branch R1 (Reproducibility Smoke):** Clean isolated-root CPU smoke replication verifying portable public reproduction instructions.

---

## 2. Living Idea Commons Disposition (`ideas/README.md`, `I01..I16`)

| ID | Seed | SO-09 Disposition | Rationale |
|---|---|---|---|
| **I01** | Regional/multiscale modulation | **SELECTED** | Upgraded with slow context trace `z_ctx` + multiplicative/FiLM gating in `DeltaModField`. |
| **I02** | Fluid overlapping regions | **SELECTED** | Tested against non-regional `HFC` energy substrate to determine whether regions are needed for composition. |
| **I03** | Causal drifting radial prototypes | **SELECTED** | Tested alongside `W_fast/W_slow` delta-rule & split-ablation (`READOUT_ONLY` isolating `W_fast`, `W_slow`, `C_proto`). |
| **I04** | Unprompted traceability & resume | **SELECTED** | Mandatory floor: bit-exact disk checkpoint/resume (`0.0` diff), per-root JSON, `is_finite_all`, `idle_sw_calls==0`. |
| **I05** | Developmental rule growth | **SELECTED** | Upgraded from 4 scalar coefficients to learned local plasticity MLP (`MetaPlasticMLP`) + evolved `DeltaModField`/`HFC` rules. |
| **I06** | Adaptive education & withdrawal | **SELECTED** | Moved from toy surrogate to **actual C++ sensory substrate** with verified local LLM-generated curricula & full teacher withdrawal. |
| **I07** | Live asynchronous expression | **SELECTED** | Upgraded to common serialized world, calibrated `AbstentionGate` (no `"Rest"` guard), contrastive L22 training, event-driven trigger. |
| **I08** | Continuous & multimodal ports | **SELECTED (CLIP + optional MM)** | Fail-closed CLIP vision (`b1c69e94...`) + optional `SO07` text/audio multimodal streams on held-out topologies. |
| **I09** | Inherited receptive geometry | **DEFERRED (retained)** | Lower priority than fast/slow bilinear composition & meta-plasticity; `HFC` tests continuous geometric keys directly. |
| **I10** | History-sensitive diversity/habituation | **SELECTED (integrated)** | Integrated into `LP` + habituation initiative policy (avoiding noisy-TV trap, enabling rest). |
| **I11** | Dynamical inheritance | **DEFERRED** | Prior `TRAJ1` negative; revisit only if local meta-plasticity rules plateau. |
| **I12** | Intrinsic exploration / play / rest | **SELECTED** | Directly tested via deterministic 4-action sandbox port with `LP`/uncertainty modulation & lesion controls. |
| **I13** | Evolving local programs | **SELECTED (via MLP)** | Realized as differentiable/evolvable local plasticity MLP (`MetaPlasticMLP`, I16). |
| **I14** | Fast/slow delta-rule + silent transitive replay | **NEW — SELECTED** | Captured in `ideas/fast-slow-bilinear-replay-and-meta-plasticity.md` §1. |
| **I15** | Multiplicative bilinear context binding | **NEW — SELECTED** | Captured in `ideas/fast-slow-bilinear-replay-and-meta-plasticity.md` §2. |
| **I16** | Differentiable local plasticity MLP + LP initiative | **NEW — SELECTED** | Captured in `ideas/fast-slow-bilinear-replay-and-meta-plasticity.md` §3–4. |

---

## 3. 3-Node Fleet Plan (Dynamic Allocation, Cutoff `05:39 PST`)
- **M5 Pro (`m5_heavy`, 64 GiB / 18 CPU / MPS):** Common world generation, C++ builds, `DeltaModField` evolution & living-lineage education, local `Qwen3-0.6B` curriculum generation & live async IPC expression.
- **Gamian (`gamian_cuda`, RTX 4050 6 GiB):** PyTorch CUDA `MetaPlasticMLP` Backpropamine meta-learning (enforcing `>=1 GiB` VRAM reserve) + `ADAPTIVE_GRU` matched online baseline.
- **Lenobox (`lenobox_cpu`, Ryzen 5650GE 12T / 30 GiB):** `HopfieldFastWeightContinuum` (`HFC`) evolution, silent-consolidation control sweeps, and clean-room reproducibility smoke.
- **Timeline:** `21:40–22:45 PST` Epoch 1 Build, Smoke & Fast Mechanistic Pilots -> `22:45–01:30 PST` Epoch 2 Parallel 3-Node Discovery (Substrates A/B/C + Education + Initiative) -> `01:30–03:30 PST` Epoch 3 Deep Integration, Rolling Freeze A (`109001..109008`), Live Async Expression -> `03:30–04:25 PST` Epoch 4 Refinement / Freeze B (`109101..109108`) if warranted -> `04:25–05:39 PST` Final Validation, Fail-Closed Audit, Report/PR & Fleet Cleanup.
