# EXP-0008 — `WP-OVERNIGHT-01` Execution Report

**Status:** `EXECUTED — READY FOR EXP-0008 EXECUTION REVIEW`  
**Run ID:** `20261203T1058Z-m5pro-wp01`  
**Branch:** `experiment/exp-0008-overnight-native`  
**Base Commit:** `b681069bc8e05925aaaa8451bf4c47f320c6d648` (`main`, PR #24 merged)  
**External Artifacts:** `$SC_ARTIFACT_ROOT/EXP-0008/20261203T1058Z-m5pro-wp01/` (`8.0 GiB`, `228` SHA-256-indexed checkpoints & summaries; retained locally outside Git)

---

## 1. Executive Scientific Verdict (Honest Negative / Null Discovery Result)

1. **Engineering & Safety Validity (`100% PASS`):** All three mathematically closed native C++20 substrates (`SEPRS-core`, `HPF-AE-v3`, `C³-local`), the minimal `M1` stream generator, read-only circuit-breaker monitor, bounded structural lineage ring buffer, and single native `caffeinate -i -s` campaign supervisor passed **11/11 Hard Preflight Gate `T0` checks** and executed **142/142 trajectories cleanly** (`0` `INVALID_NUMERIC`, `0` `RESOURCE_LIMIT`, `0` integer mass conservation errors across `>170M` `C³-local` SSA reactions, `0.0` `I0_sham` intervention error across all `9` tested checkpoints, peak RSS `< 0.87 GiB` per `N=100,000` worker).
2. **Primary Discovery Outcome (`0/12` BH-FDR vs Matched `shuffled_M1` Nulls):** **No evidence for `H_emergent_functional` and no null-surviving `H_structural_dynamics_only` transitions** (`0/12` primary cells reached Benjamini-Hochberg `q <= 0.05` against matched `shuffled_M1` dynamic nulls; all `raw_p = 1.0`, `bh_q = 1.0`).
3. **Critical Methodological & Mechanistic Diagnostics (Confirmed by Independent `/swarm` Audit):**
   - **Detector Nonstationarity Artifact (Tier-1 vs Tier-2):** `T0.4` calibrated thresholds on a stationary 120-window synthetic AR(1) surrogate (`1/300` held-out FP per substrate). Under real `M1` heavy-tailed burst/silence dynamics, `SEPRS-core` triggered `occupancy_kl` (`0.227–0.276 > 0.0328`) in **both** primary `P1/P3` (`100%`) and matched `P4_shuffled_M1` (`5/5`) / `P4_clamped_mod` (`5/5`). Under `C³-local`, `COPY_SPLIT` saturating `P_max=64` drove `win_mutations -> 0`, triggering Page-Hinkley CUSUM (`146–1977 > 9.62`) in **both** primary `P8/P9` (`100%`) and `P10_shuffled_M1`/`P10_random_mutation`/`P10_decoupled_mod` (`15/15`), while `P10_frozen_tape` had `0/5`.
   - **`HPF-AE-v3` Weight-Decay Collapse:** Over `t_horizon = 50,000` (`100` decay time constants at `lambda_W = 0.002`), spatially attenuated `V2_GROUNDED_LOCAL` `delta_loc` failed to offset `-lambda_W * W`, collapsing `W, V -> 0` and yielding `0/23` transitions (`mean_n_executed = 600M` at `N=1k`). By contrast, `P7_frozen_plasticity` kept initial `W, V` intact, executing **26× more active-edge updates (`15.72B`)** and triggering `4/5` burst-driven `occupancy_kl` flags (`0.0425 > 0.0224`).
   - **`C³-local` Population Amplification (Not Motif Learning) & Under-Exposure:** `P8_default (|V|=64)` harvested `395.1k` energy vs `165.5k` for `P10_frozen_tape`, but `P10_shuffled_M1` (`393.8k`) and `P10_random_mutation` (`396.0k`) harvested the **exact same amount**. The `2.4×` gain is pure `COPY_SPLIT` population growth (`P_init=16 -> P_max=64` scaling `r_pkt` 4×) combined with `prefix_match` averaging `2/3` on uniform random bytes. Moreover, `t_horizon=200k..500k` ended `C³-local` runs in `3–31s` (`3.5–9.1M` ops, `0.56%` realized compute share), leaving `C³-local` **under-exposed** relative to the planned `10^8` target.
   - **Intervention Confounds Caught by `/swarm`:** In `SEPRS-core` `P3`, `I8_silence_endo_exec = 25,000` was confounded by in-flight `pq` events at `ckpt_final` saturating the `dE/2` budget before draining (not proven self-sustained endogenous activity), and `I_reset_cue_vs_naive` was confounded by un-cleared `pq` + `t_novel = 0.6 * t_horizon` difference. In `C³-local`, `I7_frozen_tape` was a no-op at `ckpt_final` because sites had already saturated `P_max=64`.

---

## 2. Hardware, Compiler & Aggregate Timing Breakdown

- **Host:** Apple M5 Pro (`18` CPU cores: `6` super + `12` performance), `64 GiB` unified memory (`68,719,476,736` bytes), AC Power (`100%` charged), `408.5 GiB` free disk.
- **Compiler & Flags:** `Apple clang version 21.0.0 (clang-2100.4.1.1)`, `-std=c++20 -O3 -mcpu=native -fno-fast-math` (strict IEEE-754; zero fast-math).
- **Exact Wall-Clock Breakdown (Hard Cap `<= 8.0h`):**
  - **Phase 1 (C++20 implementation, `T0` preflight, M5 Pro `W in {1,6,12,18}` profiling, config lock):** `~17 min` (`02:41–02:58` local).
  - **Phase 2 (Unattended `caffeinate -i -s` native supervisor, `W_opt = 12`, `142/142` runs):** `10,204.2 s` (`2.83 h`, `1,738.6` realized worker-minutes).
  - **Phase 3 (Cloned interventions, Aalen-Johansen/BH-FDR analysis, `/swarm` audit, `REPORT.md`, PR):** `~15 min`.
  - **Total Aggregate Wall Time:** **`~3.35 hours`** (cleanly inside `<= 8.0h`).

---

## 3. Hard Preflight Gate `T0` & M5 Pro Micro-Profiling

### 3.1 Gate `T0` (`configs/preflight.json` — `11/11 PASS` in `0.29 s`)
| Check | Result | Key Measured Parity / Statistic |
|---|---|---|
| `T0.1a` `SEPRS-core` hazard clock & $O(1)$ pool parity | **PASS** | `hazard_clock_err = 1.32e-12`, `pool_O1_vs_ON_err = 4.16e-17`, `norm0(0)=0` |
| `T0.1b` `HPF-AE-v3` gradient-flow Lyapunov descent | **PASS** | PI 2-node: `F: 0.002191 -> 7.50e-5` (monotone); rand16: `2.8457 -> 0.2122` |
| `T0.1c` `C³-local` exact mass/energy conservation | **PASS** | `n_exec = 100,000`, `Delta M_tot = 0`, `E_tot = 18.71 / 8192`, provenance valid |
| `T0.2` Adversarial Circuit-Breaker Fixtures 1–6 | **PASS** | All-zero absorbing (3/3); HPF `x=0` w/ nonzero `E,W` & noise non-trigger; SEPRS nonzero `r,W_u` & future `M1` non-trigger; static fixed point `period=1` (`memcmp==0`); drifting `W` rejected; `C³` neighbor diff & empty `V_in` + future `OBS` non-trigger; monitor-disabled parity `0.0` (3/3) |
| `T0.3` Live 2-process OS atomic restart parity | **PASS** | Bit-exact SHA-256 full-state digest match across mid-run OS restart (`seprs=1, hpf=1, c3=1`) |
| `T0.4` Tier-1 surrogate calibration (`n_fit=300`, `n_test=300`) | **PASS** | Held-out test FP: `1/300` (`0.33%`) on all 3 substrates (`seprs C=10.81, KL=0.0328`; `hpf C=15.13, KL=0.0224`; `c3 C=9.62, KL=0.0424`) |

### 3.2 Apple M5 Pro Micro-Profiler (`configs/m5pro_profile.json`, `W_opt = 12`)
| Substrate (Scale) | `W=1` (agg) | `W=6` (agg) | `W=12` (agg / per-worker) | `W=18` (agg) | Peak RSS @ `W=12` |
|---|---:|---:|---:|---:|---:|
| **`SEPRS-core`** (`N=10k, D=16`) | `2.82M/s` | `11.86M/s` | **`21.19M/s`** (`1.77M/s`) | `29.62M/s` | `0.97 GiB` |
| **`HPF-AE-v3`** (`N=1k, D=16`) | `41.51M/s` | `232.63M/s` | **`445.43M/s`** (`37.12M/s`) | `613.93M/s` | `0.04 GiB` |
| **`C³-local`** (`|V|=64, P_max=64`) | `0.32M/s` | `1.68M/s` | **`3.20M/s`** (`0.27M/s`) | `4.51M/s` | `0.04 GiB` |

---

## 4. Intended vs Realized Compute Budget & FIFO Reallocation

| Substrate | Planned Share | Actual Worker-Min | Actual Share | Runs Completed | Status Breakdown (`COMP / CENS / EXT / OP`) |
|---|---:|---:|---:|---:|---|
| **`SEPRS-core`** | `40.0%` | `1,273.0 min` | **`73.22%`** | `53` (`47` planned + `6` FIFO reserve) | `21 / 27 / 5 / 0` |
| **`HPF-AE-v3`** | `32.0%` | `455.8 min` | **`26.22%`** | `43` | `37 / 6 / 0 / 0` |
| **`C³-local`** | `28.0%` | `9.8 min` | **`0.56%`** | `46` | `45 / 0 / 1 / 0` |
| **Total** | `100.0%` | **`1,738.6 min`** | `100.0%` | **`142`** | **`103 / 33 / 6 / 0`** |

- **Why the budget skewed:** (1) `C³-local`'s steady-state SSA rate is energy-limited by `M1` `OBS` arrival rate (`~18` reactions/time-unit), whereas the 8s profiler measured the initial high-energy transient (`E_init=2.0/codelet` -> `266k/s`), so `t_horizon=200k..500k` ended `C³-local` in `3–31s` (`~150×` below `E_target`). (2) `HPF-AE-v3` `P6` (`t_horizon=100k`, `2M` macro-steps) completed in `20.35` worker-min (vs `240` planned) due to `V2` weight-decay damping reducing `n_executed`. (3) `6` certified `ABSORBING_EXTINCTION` runs (`5/5` `P4_seprs_free_running` at `n_exec=0` + `1/5` `P10_c3_shuffled_M1` at `t_sim=199,986`) triggered deterministic FIFO reallocation to `6` reserve seeds (`P1_RES_seprs_N1000_s151..s173` and `P1_RES_seprs_N10000_s151`).

---

## 5. Per-Cell Outcomes, Per-Cell Aalen-Johansen CIFs & BH-FDR

All `142` runs (including all extinct, quiet, and null trajectories) are recorded in `runs/20261203T1058Z-m5pro-wp01/analysis.json`. Operational stops (`INVALID_NUMERIC`, `RESOURCE_LIMIT`) were **`0/142`**, and `PROVEN_CYCLE` was **`0/142`** (cycle detector OFF for driven/stochastic runs per PI #1).

| Cell (`Group \| Sub \| Variant \| Input \| Scale`) | `K` | Trans (`CP95 2-sided`) | Ext | Stag | Mean `n_executed` | Mean `t_sim` | Mean `max_CUSUM` | Mean `max_KL` | Fisher `p` / BH `q` vs `shuffled_M1` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `P1 \| seprs \| default \| driven_M1 \| N1000` | 15 | `15/15` `[0.78, 1.00]` | 0 | 0 | `9.02e8` | `210,416` | `0.00` | `0.276` | `p=1.00 / q=1.00` |
| `P1 \| seprs \| default \| driven_M1 \| N10000` | 11 | `11/11` `[0.72, 1.00]` | 0 | 0 | `2.34e9` | `163,085` | `0.00` | `0.243` | `p=1.00 / q=1.00` |
| `P2 \| seprs \| default \| driven_M1 \| N100000` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `2.29e9` | `64,038` | `0.00` | `0.048` | `p=1.00 / q=1.00` |
| `P3 \| seprs \| default \| driven_M1 \| N10000` (Long) | 2 | `2/2` `[0.16, 1.00]` | 0 | 0 | **`6.37e9`** | `362,031` | `0.00` | `0.243` | `p=1.00 / q=1.00` |
| `P4 \| seprs \| clamped_mod \| driven_M1 \| N10000` | 5 | `5/5` `[0.48, 1.00]` | 0 | 0 | `1.56e9` | `118,027` | `0.00` | `0.234` | *(null)* |
| `P4 \| seprs \| default \| shuffled_M1 \| N10000` | 5 | `5/5` `[0.48, 1.00]` | 0 | 0 | `1.52e9` | `118,433` | `0.00` | `0.227` | *(null ref)* |
| `P4 \| seprs \| frozen_plast \| driven_M1 \| N10000` | 5 | `2/5` `[0.05, 0.85]` | 0 | 0 | `7.54e7` | `200,002` | `0.00` | `0.053` | *(null)* |
| `P4 \| seprs \| default \| free_running \| N10000` | 5 | `0/5` `[0.00, 0.52]` | **5** | 0 | `0` | `0` | `0.00` | `0.000` | *(null)* |
| `P5 \| hpf \| V2_default \| driven_M1 \| N1000` | 10 | `0/10` `[0.00, 0.31]` | 0 | 10 | `6.01e8` | `50,000` | `0.00` | `0.022` | `p=1.00 / q=1.00` |
| `P5 \| hpf \| V2_default \| driven_M1 \| N10000` | 6 | `0/6` `[0.00, 0.46]` | 0 | 6 | **`4.13e9`** | `30,522` | `0.00` | `0.002` | `p=1.00 / q=1.00` |
| `P5 \| hpf \| V3_endogenous \| free_running \| N1000` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `3.72e8` | `50,000` | `0.00` | `0.000` | `p=1.00 / q=1.00` |
| `P6 \| hpf \| V2_default \| driven_M1 \| N1000` (Long) | 2 | `0/2` `[0.00, 0.84]` | 0 | 2 | `7.82e8` | `100,000` | `0.00` | `0.023` | `p=1.00 / q=1.00` |
| `P7 \| hpf \| V1_passive_decay \| driven_M1 \| N1000` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `4.39e8` | `50,000` | `0.00` | `0.022` | *(null)* |
| `P7 \| hpf \| V2_default \| shuffled_M1 \| N1000` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `5.95e8` | `50,000` | `0.00` | `0.025` | *(null ref)* |
| `P7 \| hpf \| frozen_plast \| driven_M1 \| N1000` | 5 | **`4/5`** `[0.28, 0.99]` | 0 | 5 | **`1.57e10`** | `50,000` | `0.00` | `0.043` | *(null)* |
| `P7 \| hpf \| scalar_mod \| driven_M1 \| N1000` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `1.12e9` | `50,000` | `0.00` | `0.021` | *(null)* |
| `P8 \| c3 \| default \| driven_M1 \| V16` | 10 | `10/10` `[0.69, 1.00]` | 0 | 10 | `3.52e6` | `200,000` | `1977.2` | `0.000` | `p=1.00 / q=1.00` |
| `P8 \| c3 \| default \| driven_M1 \| V64` | 10 | `10/10` `[0.69, 1.00]` | 0 | 10 | `3.59e6` | `200,000` | `168.4` | `0.000` | `p=1.00 / q=1.00` |
| `P8 \| c3 \| default \| driven_M1 \| V256` | 4 | `4/4` `[0.40, 1.00]` | 0 | 4 | `3.62e6` | `200,000` | `146.4` | `0.002` | `p=1.00 / q=1.00` |
| `P9 \| c3 \| default \| driven_M1 \| V64` (Long) | 2 | `2/2` `[0.16, 1.00]` | 0 | 2 | **`9.02e6`** | `500,000` | `1160.4` | `0.000` | `p=1.00 / q=1.00` |
| `P10 \| c3 \| decoupled_mod \| driven_M1 \| V64` | 5 | `5/5` `[0.48, 1.00]` | 0 | 5 | `3.57e6` | `200,000` | `192.4` | `0.000` | *(null)* |
| `P10 \| c3 \| default \| shuffled_M1 \| V64` | 5 | `5/5` `[0.48, 1.00]` | 1 | 5 | `3.62e6` | `199,997` | `543.7` | `0.000` | *(null ref)* |
| `P10 \| c3 \| frozen_tape \| driven_M1 \| V64` | 5 | `0/5` `[0.00, 0.52]` | 0 | 5 | `1.96e6` | `200,000` | `0.0` | `0.000` | *(null)* |
| `P10 \| c3 \| random_mutation \| driven_M1 \| V64` | 5 | `5/5` `[0.48, 1.00]` | 0 | 5 | `3.60e6` | `200,000` | `684.4` | `0.000` | *(null)* |

*(Note: `n_monoculture_flagged == 0` and `exact_mass_violations == 0` across all `46` `C³-local` runs. All `SUSPECTED_STAGNATION` flags were diagnostic-only and never terminated any run.)*

---

## 6. Cloned-Checkpoint Causal Interventions (`I0_sham`–`I8`) & `/swarm` Audit

All 9 cloned-checkpoint batteries passed `I0_sham_diff == 0.0` bit-exactly:
- **`HPF-AE-v3` (`P6_s101`, `P6_s103`, `P5_10k_s101`):** Modulation interventions (`I1_clamp_mod = 0.031`, `I2_shuffle_mod = 0.028–0.029`, `I3_scalar_mod = 0.028–0.029`, `I5_sever_feedback = 0.026–0.028`) and timescale interventions (`I6a_homogenize_tau = 0.0060–0.0075`, `I6b_clamp_tau_mod = 0.0033–0.0038`) produced reproducible causal state divergence, while short-window `I7_frozen_plast` was negligible (`3.4e-6..1.8e-5`).
- **`SEPRS-core` (`P3_s101`, `P3_s103`):** Modulation interventions (`I1=0.017–0.025`, `I2=0.011–0.021`, `I3=0.0065–0.0095`, `I6b=0.0093–0.014`) showed clear causal state leverage, whereas `I5_sever_feedback` (`4.3e-8..1.7e-7`) was negligible (confirming `M_err * bar_s` dominated `W_u * A_pool`). **Audit caveats:** `I8_silence_endo_exec = 25,000` is confounded by in-flight `pq` events at `ckpt_final`, and `I_reset_cue_vs_naive` (`0.181–0.187`) is confounded by un-cleared `pq` and `t_novel = 0.6 * horizon`; neither is claimed as functional emergence.
- **`C³-local` (`P9_s101`, `P9_s103`, `P8_256_s101`):** `I7_frozen_tape_harvest_delta` was identical to `ref_harvest_delta` (`25.89 vs 25.89`, `23.61 vs 23.61`, `12.69 vs 12.69`) because sites had already saturated `P_max=64`; `I1_decoupled_mod` slightly increased harvest (`28.64`, `25.54`). Lineage ring buffers were not serialized in checkpoints (`lineage_unique = 0` on post-load intervention clones), logged as a harness bug for `WP-FOLLOWUP-02`.

---

## 7. Concrete Next Steps for `WP-FOLLOWUP-02` (Separate Future Authorization Only)

1. **Empirical Matched-Null Detector Calibration:** Replace `T0.4`'s synthetic AR(1) surrogate with empirical threshold calibration on matched-horizon `shuffled_M1` / `frozen_plasticity` trajectories per `(substrate, N)` so burst/silence nonstationarity and burn-in transients cannot trigger false transitions.
2. **Fix `HPF-AE-v3` Weight-Decay Collapse:** Rebalance `lambda_W` vs `eta_W` (or add homeostatic row-norm maintenance) so `V2_GROUNDED_LOCAL` sustains non-vanishing recurrent dynamics over `t_sim >= 50,000`.
3. **Fix `C³-local` Exposure, `P_max` Saturation & Harvest Discrimination:** Scale `t_horizon` / `OBS` arrival cadence so `C³-local` reaches `E >= 10^8` (~28% compute share), add codelet mortality/recycling so `P_max` does not freeze `COPY_SPLIT`, and replace the uniform-byte `2/3`-mean `prefix_match` with a sharper thresholded/exact multi-byte match so random bytes cannot harvest energy at the same rate as structured predictors.
4. **Fix Harness Details:** Clear `pq` cleanly in `I8` / `I_reset_cue` (and match `t_novel` across naive controls), serialize `lineage` + `detector` in checkpoints, and set `StatusCode::RESOURCE_LIMIT` on `SeprsEventQueue` `Q_max` overflow.
5. **`EXP-0006` Gate 1 remains paused.**
