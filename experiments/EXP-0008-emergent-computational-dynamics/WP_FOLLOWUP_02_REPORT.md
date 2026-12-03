# EXP-0008 — `WP-FOLLOWUP-02` Execution Report & Scientific Conclusions

**Status:** `EXECUTED — READY FOR SCIENTIFIC REVIEW`  
**Run ID:** `20261203T1615Z-m5pro-wp02`  
**Branch:** `experiment/exp-0008-wp-followup-02`  
**Launch Commit (Clean):** `64073f1d75c01b7b5cb1c5f668a6a8aa91a0a7a4` (`git_dirty: false`)  
**Host:** Apple M5 Pro (`18` cores, `64 GiB` RAM, `W = 12` workers, `caffeinate -i -s`)  
**External Artifacts:** `/Users/olostan/sc_artifacts/EXP-0008/20261203T1615Z-m5pro-wp02/` (`72` unique-lifetime final checkpoints + `216` segment checkpoints, SHA-256 indexed in [artifact_manifest.json](runs/20261203T1615Z-m5pro-wp02/artifact_manifest.json); WP-01 `20261203T1058Z-m5pro-wp01` preserved untouched).  
**Compact Checked-In Evidence:** [wp02_analysis.json](runs/20261203T1615Z-m5pro-wp02/wp02_analysis.json) · [per_lifetime_summaries.jsonl](runs/20261203T1615Z-m5pro-wp02/per_lifetime_summaries.jsonl) · [interventions_wp02.json](runs/20261203T1615Z-m5pro-wp02/interventions_wp02.json) · [c3_program_disassembly.json](runs/20261203T1615Z-m5pro-wp02/c3_program_disassembly.json) · [manifest_run.json](runs/20261203T1615Z-m5pro-wp02/manifest_run.json)

---

## 1. Executive Scientific Verdict

1. **Engineering, Quota Parity & Experimental Validity (`100%` Clean):**
   - Executed **`6.20 h` (`22,320.7 s`)** at **`99.98%` mean worker occupancy** (`74.389` realized worker-hours across `12` workers, `216` segments, `153` seamless same-state continuations, `72` unique lifetimes: `64` primary + `8` reserve).
   - **Realized arm shares:** **`33.05% SEPRS (24.59 w-h) / 33.03% HPF (24.57 w-h) / 33.92% C³ (25.23 w-h)`** — within **`0.08%`** of the predeclared `33/33/34` quotas (fixing WP-01's `73.2 / 26.2 / 0.56%` imbalance).
   - **Zero operational failures:** `0` `INVALID_NUMERIC`, `0` `RESOURCE_LIMIT`, `0` `dropped_events`, `0` `C³` integer mass violations, `20/20 PASS` preflight regression suite (including `T0.5b`, `T0.9b`, `T0.10`, `T0.11`), and `50/50` cloned-checkpoint interventions with **`I0_sham_diff == 0.0`** across every substrate.
   - **Clean provenance & fresh seeds:** Committed clean before launch (`git_dirty: false`, `64073f1d`), primary seeds `{307, 311, 313, 317}` strictly disjoint from WP-01 (`{101..173}`) and dynamic-null calibration seeds (`{211, 223, 227}`).

2. **Primary Scientific Verdict (`H_emergent_functional`: `0 / 3` Substrates — Informative Mechanistic Nulls & Sharp Falsifications):**
   - **No substrate demonstrated functional emergence (`H_emergent_functional`) or structured M1-specific learning beyond paired `shuffled_M1` / `frozen_plasticity` controls**, even under deep persistent lifetimes (`~60–94 min` per primary root; up to `9.5B` SEPRS events, `144B` HPF active-edge evaluations, and `~90B` C³ VM opcodes per root).
   - **Crucial interpretive discipline:** All three substrates exhibit rich **plasticity- or replication-driven internal dynamics** (SEPRS `7,000+`-generation post-silence cascades; HPF stabilized weights & `V≈W` alignment; C³ replicator-enriched quasispecies with `COPY_SPLIT` doubled to `~16–18%` and conserved multi-byte lineage motifs). However, paired `shuffled_M1`, `frozen_plasticity`, and `free_running` controls prove these dynamics are **driven by intrinsic local update/replication rules rather than M1 temporal structure or sensory-predictive organization**.
   - These results falsify the *specific tested local laws under passive M1* (right-censored CP95 upper bounds `0.31–0.78` per cell), **not** the broader `VISION.md` aspiration.

---

## 2. Budget, Exposure & Unique-Lifetime Accounting (PI #1)

| Arm | Target Share | Realized Share | Realized Worker-Hours | Primary Lifetimes (`K`) | Reserve Lifetimes | Total Segments | Avg Wall / Primary Root | Max Exposure / Root |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`SEPRS-core`** | 33.0% | **33.05%** | **24.588 w-h** | 23 | 0 | 57 | ~64 min (90 min driven) | `9.50B` events (`t = 691k`) |
| **`HPF-AE-v3`** | 33.0% | **33.03%** | **24.567 w-h** | 22 | 4 | 75 | ~66 min (`N=1k/10k`) | `236B` active evals (`t = 786k`) |
| **`C³-local`** | 34.0% | **33.92%** | **25.234 w-h** | 19 | 4 | 84 | ~79 min (90–94 min `r3`) | `6.11B` SSA / **`~90B` VM opcodes** |
| **Total** | 100% | **100%** | **74.389 w-h** | **64** | **8** | **216** | — | `99.98%` occupancy |

*Note:* All primary cell statistics below exclude the `8` late-pulled reserve seeds (`B1_RES`, `C1_RES`, which were right-censored near the deadline) and count **unique lifetimes (`root_task_id`)**, never segments, as replicates.

---

## 3. Substrate-by-Substrate Scientific Findings

### 3.1 Arm A — `SEPRS-core` (`N = 10,000, D = 16`, `23` Primary Lifetimes)

| Cell | Variant | Mode | `K` | Mean `t_sim` | Events | Rate (`/t`) | `w_mean` / `w_std` | `w_sat` | `Wu_fro` | `I_reset_cue` | `I8a` / `I8b` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `A1` | `orig_driven` | `driven_M1` | 3 | 433.9k | 7.89B | 18,182 | 0.168 / 0.206 | 1.01% | 7.1e-5 | 0.205 | 50k / 0 |
| `A2` | `norm_s_transport` | `driven_M1` | 4 | 622.7k | 8.83B | 14,180 | 0.163 / 0.191 | 0.68% | 2.8e-5 | 0.181 | 50k / 0 |
| `A3` | `contractive_w1` | `driven_M1` | 2 | 691.3k | 9.43B | 13,640 | 0.164 / 0.162 | 1.64% | 5.2e-5 | 0.058 | 50k / 0 |
| `A4` | `seeded_silence` | `drv->sil` | 2 | 108.4k | 1.40B | 12,955 | 0.156 / 0.133 | 0.00% | 0.0 | 0.107 | 0 / 0 *(post-sil: 96.5M, d=7,799)* |
| `A4n` | `seeded_silence_norm` | `drv->sil` | 2 | 107.6k | 1.12B | 10,397 | 0.162 / 0.130 | 0.00% | 0.0 | 0.106 | 0 / 0 *(post-sil: 64.1M, d=7,011)* |
| `A5` | `recip_mod` | `driven_M1` | 2 | 443.0k | 8.00B | 18,050 | 0.170 / 0.205 | 1.03% | **2.61e-3** | 0.205 | 50k / 0 |
| `A5s` | `recip_mod_severed` | `driven_M1` | 2 | 364.2k | 6.40B | 17,569 | 0.168 / 0.204 | 0.93% | 0.0 | 0.205 | 50k / 0 |
| `A6f` | `frozen_plasticity` | `driven_M1` | 2 | 14.5M | 5.59B | **386** | 0.244 / 0.068 | 0.00% | 0.0 | 0.00025 | 1.2k / 0 |
| `A6o` | `orig_driven` | `shuffled_M1` | 1 | 321.2k | 5.33B | 16,592 | 0.168 / 0.201 | 0.85% | 8.3e-5 | 0.201 | 50k / 0 |
| `A6s` | `norm_s_transport` | `shuffled_M1` | 2 | 446.0k | 5.99B | 13,425 | 0.163 / 0.188 | 0.62% | 4.2e-5 | 0.181 | 50k / 0 |

- **Partial falsification of WP-01's non-contractive `s_eff` hypothesis:** Isolating `w_eff = min(w, 1)` (`A2`, holding `w_max = 1.5` fixed) reduced event rate by only `22%` (`18.2k -> 14.2k/t`), and capping `w_max = 1.0` (`A3`) reduced it by `25%` (`13.6k/t`). Neither eliminated the `35–47×` plastic rate boost over `frozen_plasticity` (`386/t`). However, `contractive_w1` cut `I_reset_cue` by `3.5×` (`0.205 -> 0.058`), showing `w > 1` edges drive most cue-triggered state divergence.
- **Finite multi-thousand-generation endogenous cascades (`A4`, `A4n`):** After all M1 input ceased at `t_silence = 100,000`, `seeded_silence` sustained **`96.5M` post-silence events** across **`7,799` causal generations** (`~8,420` sim-time units), and `seeded_silence_norm` sustained **`64.1M` events** across **`7,011` generations** (`~7,616` sim-time units) before relaxing cleanly to `final_pq_size = 0` while retaining durable weight structure (`I_reset_cue = 0.084–0.129`). Clearing the event queue (`I8b_queue_cleared`) yields exact `0` everywhere.
- **Reciprocal modulation (`A5` vs `A5s`/`A5c`):** Raising `eta_u = 0.1, lambda_u = 5e-4` grew `Wu_fro` ~40× (`2.61e-3` vs `7.1e-5`) and increased `I5_sever_feedback_a_diff` ~50× (`1.1e-5` vs `2e-7`), proving real causal `W_u` feedback — yet it remains **3 orders of magnitude weaker** than fixed open-loop modulation (`I1 = 0.029–0.038`, which is equally large in `recip_mod_severed` and even larger in `frozen_plasticity` `A6f` at `0.034–0.069`).
- **Null vs `shuffled_M1`:** `A1` vs `A6o` and `A2` vs `A6s` are statistically indistinguishable on `max_kl`, `w_mean/std`, and `I_reset_cue` (`0.181` vs `0.181`).

---

### 3.2 Arm B — `HPF-AE-v3` (`N = 1,000` & `N = 10,000`, `22` Primary + `4` Reserve Lifetimes)

- **Track A Microscopic Fixture (`T0.10`, `N = 4` chain `[0, 250] -> silence [250, 500]`):** Confirmed `W10` growth and post-silence retention across decay laws: `orig (2e-3)`: `0.319 -> 0.222` (collapses below init `0.30`); `slow (1e-4)`: `0.452 -> 0.477`; `no_decay (0)`: `0.460 -> 0.497`; `norm_scaled`: `0.449 -> 0.464`; `V1`: `0.182 -> 0.110`; `frozen`: `0.300 -> 0.300`.

| Cell | Variant | Mode | `N` | `K` | Mean `t_sim` | Active Evals | `W_fro` (`seg0 -> fin`) | `R_fro` | `wv_cos` | `I_reset_cue` | `I1_clamp_x` | `I7_frz_x` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `B1` | `V2_slow_decay` | `driven_M1` | 1k | 4* | 500.1k | 18.28B | `6.81 -> 6.79` | 0.092 | 1.000 | 0.056 | 0.032 | 8e-4 |
| `B2` | `V2_no_decay` | `driven_M1` | 1k | 2 | 500.1k | 143.7B | `23.33 -> 26.52` | 0.365 | 1.000 | 0.104 | 0.025 | 5.7e-3 |
| `B3` | `V2_norm_scaled_decay` | `driven_M1` | 1k | 4 | 463.1k | 114.1B | `7.22 -> 7.54` | 0.093 | 1.000 | 0.068 | 0.031 | 7e-4 |
| `B4` | `V2_orig_control` | `driven_M1` | 1k | 2 | 610.7k | 2.16B | `0.27 -> 0.25` | 0.004 | 0.998 | 0.069 | 0.036 | 2e-5 |
| `B5f` | `frozen_plasticity` | `driven_M1` | 1k | 2 | 719.8k | 216.6B | `18.91 -> 18.91` | 0.000 | 0.986 | 0.072 | **0.037** | 0.0 |
| `B5s` | `V2_slow_decay` | `shuffled_M1` | 1k | 2 | 480.4k | 17.25B | `6.72 -> 6.72` | 0.082 | 1.000 | 0.055 | 0.031 | 7e-4 |
| `B5n` | `V2_norm_scaled_decay` | `shuffled_M1` | 1k | 2 | 352.1k | 82.75B | `7.15 -> 7.51` | 0.082 | 1.000 | 0.067 | 0.031 | 7e-4 |
| `B6` | `V2_slow_decay` | `driven_M1` | 10k | 2 | 49.0k | 70.71B | `8.77 -> 3.51` | 0.007 | 1.000 | 0.039 | 0.011 | 1.4e-5 |
| `B7` | `V2_norm_scaled_decay` | `driven_M1` | 10k | 2 | 36.3k | 89.92B | `16.48 -> 12.38` | 0.010 | 1.000 | 0.041 | 0.011 | 2.0e-5 |

*\*`B1` shows the `K=4` matched primary seeds `{307,311,313,317}` cleanly separated from the `4` late-pulled reserve seeds `B1_RES`.*

- **Weight collapse fix confirmed & Track B scale divergence (`N = 1k` vs `10k`):** `V2_orig_control` (`B4`) collapsed to `W_fro = 0.25`, while `V2_slow_decay` (`6.79`), `V2_norm_scaled_decay` (`7.54`), and `V2_no_decay` (`26.52`) all preserved large weights at `N = 1,000` with `wv_cos = 1.000` (exact `V -> W` feedback alignment). Crucially, at **`N = 10,000`** (where sensory fraction is `10×` sparser), `V2_slow_decay` (`B6`) still eroded (`8.77 -> 3.51`, `mean_abs_W = 0.00193`), whereas `V2_norm_scaled_decay` (`B7`) retained `12.38` (`mean_abs_W = 0.0248`, **`13×` higher**).
- **Null vs `shuffled_M1` & `frozen_plasticity`:** At matched exposures, `B1` vs `B5s` and `B3` vs `B5n` are indistinguishable across `W_fro`, `R_fro`, `m_final`, `I_reset_cue`, and `I1–I7`. Furthermore, `frozen_plasticity` (`B5f`) exhibits **equal or larger** `I1–I5` (`0.033–0.038`), `I8` (`0.115`), and `I_reset_cue` (`0.072`) than plastic variants — proving `I1–I6` and `I8` reflect fixed-weight modulation dynamics, not learned M1 structure.

---

### 3.3 Arm C — `C³-local` (`|V| = 64, P_max = 64`, `19` Primary + `4` Reserve Lifetimes)

| Cell | Variant | Mode | `K` | Mean `t_sim` | SSA Events | VM % | VM Opcodes | Rewrites | Causal `INT<OBS` (`cnt` / `E`) | `rho_E` | Final Pop (`f` / `uniq`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `C1` | `r3_ecological` | `driven_M1` | 4* | 49.1M | **6.00B** | 59.2% | **89.7B** | **2.47B** | 526.3 / 26.42 | 0.0 | 838 (559f / 645u) |
| `C2` | `r3_ecological` | `shuffled_M1` | 4 | 45.7M | **5.58B** | 59.0% | **83.5B** | **2.30B** | 467.0 / 23.07 | 0.0 | 815 (569f / 611u) |
| `C3` | `r3_pop_frozen` | `driven_M1` | 3 | 6.06M | 1.53B | 98.6% | 11.6B | 0.0 | 0.0 / 0.00 | 0.0 | 4096 (411f / 4096u) |
| `C4` | `r3_no_copysplit` | `driven_M1` | 3 | 335.9M | 1.10B | 8.8% | 6.1B | 70.3k | 1.7 / 0.06 | 0.0 | **14.3 (14.3f / 1.0u)** |
| `C5` | `r3_unstructured_inflow` | `free_running` | 3 | 47.6M | **5.56B** | 60.0% | **86.9B** | **2.47B** | 0.0 / 0.00 | 0.0 | 866 (586f / 654u) |
| `C6` | `orig_continuity` | `driven_M1` | 2 | 50.0M | 0.91B | 70.0% | 9.5B | 14.6k | 765k / 633k | **99.6M** | 3983 (0f / 2984u) |

*\*`C1` shows the `K=4` matched primary seeds `{307,311,313,317}` separated from the `4` late-pulled reserve seeds `C1_RES`.*

- **100× VM Exposure & Honest Causal Harvest Bound:** Primary `C1` delivered **`~89.7 BILLION` VM opcodes** and **`2.47 BILLION` bilateral tape rewrites** per root (`59.2%` VM reactions, `3.3%` `diff_s`, `0` free `rho`, `dM = 0`). Strict pre-observation 4-byte `INT < OBS` harvest in `C1` (`10.72` hits/M-`t_sim`, `match = 0.7308`) is **statistically indistinguishable from paired `C2 shuffled_M1`** (`10.22` hits/M-`t_sim`, `match = 0.7306`), and `C2` (`2/4`) + `C5` (`1/3`) produced more detector flags than `C1` (`0/4`).
- **WP-01 `orig_continuity` (`C6`) audit confirmed:** `99.37%` of `C6`'s harvest (`99.63M E` vs `633k E`) was free `rho` baseline, and in `interventions_wp02.json` **`ref_harvest_delta == I7_frozen_tape_harvest_delta`** (`167.25` / `183.29`), proving WP-01's apparent harvest was completely invariant to freezing tape execution.
- **Direct Program Disassembly (`c3_program_disassembly.json`) — Two Concrete Mechanistic Discoveries:**
  1. **Replicator-enriched quasispecies (`C1`, `C2`, `C5` vs uniform `9.09%`):** Across `driven_M1`, `shuffled_M1`, and `free_running` identically, **`COPY_SPLIT` doubled (`16.1–17.9%`)** and **`NOP` more than doubled (`20.8–21.9%`)**, while `STORE_PKT` dropped (`5.5–6.1%`). Top clones (`0.45–1.12%` share) share a conserved leading `NOP` runway (`@0..@4:NOP`) followed by tandem `COPY_SPLIT` clusters. Because unstructured ambient inflow (`~943M E`) swamps strict `INT < OBS` harvest (`~26.4 E`) by `3.6 × 10^7×`, selection is **100% replicator-driven and blind to M1**.
  2. **The "Zero-Eraser" Bilateral Attractor (`C4 r3_no_copysplit`):** Removing `COPY_SPLIT` collapsed `unique_tags` to **`1.0` in all 3 seeds** (`pop = 14.3`, `NOP = 74.0%`, `s307` = `100%` all-zero `00 00 ... 00` `NOP` sleds hoarding `852–3,403 E`). Because VM calls initialize `A = 0, ptr = 0`, any `STORE_PKT` before modifying `A` overwrites partner tapes with `0x00` (`NOP`) from byte `0` onward, freezing the soup into inert `NOP` energy sinks once `COPY_SPLIT` mutation is removed.

---

## 4. Independent `/swarm` Scientific Synthesis & Recommended Next Steps

Three independent `/swarm` reviewers (`wp02-seprs-hpf-critic`, `wp02-c3-chem-critic`, `wp02-vision-skeptic`, plus two pre-launch auditors `prelaunch-code-auditor` and `prelaunch-design-critic`) audited the implementation and raw results. Their consensus: **do not run longer campaigns with these same local laws** — the bottlenecks are now **mechanistically pinpointed**:

1. **Move from passive M1 + generic CUSUM to a closed-loop causal oracle task (`VISION.md` "meaning as behavior and consequence"):** Test delayed-cue prediction and withheld recombination with objective accuracy/information-value metrics and compute-matched GRU/SSM/Bayes baselines, rather than relying on state-divergence proxies (`I1–I3` already fire on `frozen_plasticity`).
2. **`SEPRS-core`:** Replace un-gated cascade fanout with prediction-error-gated event emission and bounded local eligibility, requiring `I7_frozen_plast` and `I5_sever_feedback` to exceed `frozen_plasticity` on a paired cue-recombination contrast; amplify or normalize `W_u` drive (`ds * A_pool`) if testing learned reciprocal modulation.
3. **`HPF-AE-v3`:** Retain `V2_norm_scaled_decay` for scale stability at `N = 10,000`, and add lateral/predictive decorrelation or error-driven asymmetric plasticity so `driven_M1` beats paired `shuffled_M1` on held-out sequence prediction in Track A (`N = 4..32`) before further scaling.
4. **`C³-local`:** Eliminate the `10^7:1` ambient-vs-harvest selection dilution by (a) setting `ambient_energy_inflow < basal_metabolic_decay` (including per-tick decay on `NOP`/idle tapes to prevent `C4`-style inert energy sinks) so replication *cannot* close its energy budget without `OBS` harvest, (b) replacing the 1-opcode `COPY_SPLIT` shortcut with bilateral tape-copying (`ALLOC` + `STORE_PKT`), and (c) requiring `I7_frozen_tape` ablation to *degrade* `driven_M1 > shuffled_M1` harvest in a short probe before any multi-hour run.

---

## 5. Status

- **Do NOT merge automatically.** Preserves `WP-OVERNIGHT-01` (`20261203T1058Z-m5pro-wp01`) and adds `WP-FOLLOWUP-02` (`20261203T1615Z-m5pro-wp02`) evidence, code, interventions, C³ program decodes, and `/swarm` critique.
- **`READY FOR SCIENTIFIC REVIEW`.**
