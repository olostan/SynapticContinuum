# EXP-0008 — `WP-OVERNIGHT-01` Execution Report (Revised After PI Execution Review)

> **Follow-Up Executed (`2026-12-03`):** The authorized 6.20h `WP-FOLLOWUP-02` campaign (`20261203T1615Z-m5pro-wp02`, `74.389` w-h, `33.05% / 33.03% / 33.92%` shares, `0` errors) is reported in **[WP_FOLLOWUP_02_REPORT.md](WP_FOLLOWUP_02_REPORT.md)**. All `WP-OVERNIGHT-01` evidence below is preserved untouched.

**Status:** `EXECUTED (INITIAL EXPLORATORY RUN PRESERVED) — FOLLOW-UP WP-FOLLOWUP-02 COMPLETE`  
**Run ID:** `20261203T1058Z-m5pro-wp01`  
**Branch:** `experiment/exp-0008-overnight-native`  
**Base Commit:** `b681069bc8e05925aaaa8451bf4c47f320c6d648` (`main`, PR #24 merged)  
**Provenance Note (R2):** *Provisional provenance for initial run `20261203T1058Z-m5pro-wp01`: `manifest_run.json` recorded base commit `b681069b` because execution source was committed afterward at `aba5ad76`; worker ran compiled C++20 defaults rather than parsing `configs/locked_laws.json` dynamically. All 142 original runs are preserved untouched.*  
**External Artifacts:** `$SC_ARTIFACT_ROOT/EXP-0008/20261203T1058Z-m5pro-wp01/` (`8.0 GiB`, `228` SHA-256-indexed checkpoints & summaries; retained locally outside Git)

---

## 1. Executive Scientific Verdict (Honest Exploratory Result & Corrective Scope)

1. **Engineering & Safety Validity (`100%` Clean on 142 Initial Runs + `16/16` R1/R2 Regression Suite):** All 142 initial runs completed with `0` `INVALID_NUMERIC`, `0` `RESOURCE_LIMIT`, `0` `dropped_events` across all substrates, and `0` integer mass violations across all 46 `C³-local` runs. All compact per-root summaries are now checked into [per_root_summaries.jsonl](runs/20261203T1058Z-m5pro-wp01/per_root_summaries.jsonl) (`142/142` rows, `112 KiB`), alongside exact stop-witness accounting in [original_run_audit.json](runs/20261203T1058Z-m5pro-wp01/original_run_audit.json) and direct checkpoint-state measurements in [checkpoint_state_diagnostics.jsonl](runs/20261203T1058Z-m5pro-wp01/checkpoint_state_diagnostics.jsonl).
2. **Primary Discovery Outcome (Relabeled Descriptive Unmatched Exploratory per PI R2):** No functional emergence (`H_emergent_functional`) was demonstrated in this initial run, nor is emergence ruled out. Prior BH-FDR comparisons against a single per-family `shuffled_M1` cell are **reclassified as descriptive unmatched exploratory** (not confirmatory) because WP-01's `M1Stream` seeded `gen_rng` from `(mode, cond_id)` rather than pairing `(root_seed, regime_id)` identically across variants, and `C³-local` / `HPF-AE-v3` were severely under-exposed.
3. **Why the Initial Campaign Ended Early (R1 Root Cause):** Phase 2 ran `10,204.2 s` (`2.83 h`, `1,738.6` realized worker-min = **`41.4%`** of the nominal `4,200` worker-min `12 × 350m` budget; `85.2%` mean worker occupancy while active). It stopped early because the v1 supervisor exited once the static task queue emptied (`103` `COMPLETED_BUDGET | Reached t_horizon`, `33` `ADMINISTRATIVE_CENSOR | Wall deadline reached`, `6` `ABSORBING_EXTINCTION`, `0` missing/failed). In particular, `C³-local` received only **`9.79` worker-min (`0.56%`)** because `t_horizon = 200k..500k` finished in `3–31 s` (`3.5–9.0M` SSA events, of which ~75% was passive packet diffusion).
4. **R1 & R2 Fixes Implemented & Verified (`16/16 PASS` in `1.29 s`, No Large Rerun Yet):** All R1/R2 correctness, pairing, causality, checkpoint-telemetry, and budget-aware quota/continuation supervisor issues are fixed and verified by regression tests (`T0.1–T0.9`). A practical 6–8h follow-up plan ([WP_FOLLOWUP_02_PLAN.md](WP_FOLLOWUP_02_PLAN.md)) is ready for PI review before any new large campaign is launched.

---

## 2. Direct Checkpoint-State Diagnostics & `/swarm` R3 Scientific Findings

Direct read-only inspection of preserved WP-01 checkpoints ([checkpoint_state_diagnostics.jsonl](runs/20261203T1058Z-m5pro-wp01/checkpoint_state_diagnostics.jsonl)) combined with two independent `/swarm` R3 critiques (`r3-seprs-hpf-critic` and `r3-c3-chemistry-critic`) uncovered three concrete mechanistic root causes:

1. **`SEPRS-core` — Bounded Non-Selective Excitatory Loop Lock-In (Not Proven Hebbian Backbone):**
   - Plasticity lowered `mean_w` (`0.243 -> 0.168`) while tripling `std_w` (`0.069 -> 0.205`), latching `0.33–0.41%` of synapses to `w_max = 1.5` (`P1_10k`, `P3_10k_long`), driving `35–46×` higher event rates (`14.0k–17.4k/t` vs `379/t` frozen) with `dropped_events = 0` (`pq_size ~ 20.5k–20.9k` at `N=10k`, `434k` at `N=100k`).
   - **Exact `/swarm` mechanism:** In `seprs_core.hpp`, `s_new = clamp((1 - alpha_s) * s_old + alpha_s * w[e] * s_snap, -1, 1)` with `alpha_s = 0.25`. Whenever `w[e] > 1.0`, `(1 - alpha_s) + alpha_s * w = 1.125 > 1.0` — **non-contractive `s_eff` diffusion**, allowing closed loops with `w > 1` to self-amplify `s_eff -> +1` and lock at `w_max = 1.5`. Meanwhile `Wu_fro` stayed `O(1e-4)` (`1.27e-4 -> 4.92e-5`) because `lambda_u = 0.005` dominated `eta_u * ds * A_pool`, leaving modulation plasticity functionally inert.
   - **Follow-up test:** Contractive `w_max = 1.0` vs original `1.5`, seeded-stimulus-then-silence (`I8a` natural vs `I8b` queue-cleared), and active reciprocal modulation gain (`eta_u = 0.1, lambda_u = 5e-4`).
2. **`HPF-AE-v3` — Direct Confirmation of `W_fro` / `V_fro` Decay Collapse:**
   - Direct norms at `t_sim = 50,000`: `P7_frozen` **`W_fro = 18.9739`** (`mean_abs_W = 0.1193`) vs `P5_V2` **`W_fro = 0.3160`** (`1.67%`, `mean_abs_W = 0.000193`, **618× drop**), `P6_V2_long` `0.2683`, `P5_V3_endo` `4.70e-5`, and `P7_V1_decay` `7.02e-43` (matching `18.97 * exp(-100) = 7.06e-43`).
   - **Follow-up test:** Slow decay (`lambda_W = 1e-4`) and homeostatic row-norm stabilization vs original `lambda_W = 2e-3` + matched frozen controls, plus a Track A `N = 4` analytic local-learning chain fixture.
3. **`C³-local` — `diff_s` Counter Inflation, `r_cc` Starvation & Built-In `COPY_SPLIT` Saturation:**
   - Per-class breakdown (`T0.8`) revealed **`75.2%` of `n_executed` was passive packet diffusion (`diff_s = 7,679 / 10,205`)**, and only `23.7%` was actual VM execution (`vm_cc = 1,079`, `vm_pkt = 1,340`). All `~170M` WP-01 `C³-local` events should therefore be labeled **SSA events (including diffusion)**, not funded VM executions.
   - In WP-01 checkpoints, `48–50/64` sites saturated `P_max = 64` with `0` mortality (`COPY_SPLIT` is a 1-opcode replicator present in `1 - (10/11)^16 ≈ 78%` of random 16-byte tapes), and `funded_codelets = 0` at snapshot because `OBS -> free 0.25*prefix_match(rho, obs) harvest -> EMIT -> energy drain` starved `r_cc` (stalling `rewrite_op` at `11.4k -> 13.3k` while `emit_op` doubled `249k -> 493k`).
   - **Follow-up test:** `34%` quota (`~26.3` worker-hours, `>= 10^8`–`10^9` events), `enable_recycling = true`, causal `INT <= OBS` lineage-attributed sharper harvest, population-matched `P_init=64` frozen control, `no_copysplit` bilateral-rewrite control, and unguided `free_running` chemistry.

---

## 3. Exact Stop-Witness & Budget Accounting of Preserved Run `20261203T1058Z-m5pro-wp01`

| Metric | Value | Notes |
|---|---|---|
| Total tasks completed / missing / failed | `142 / 0 / 0` | All `142` compact records in `per_root_summaries.jsonl` |
| Nominal Phase 2 budget (`12 × 21,000 s`) | `252,000 s` (`4,200` w-min) | Supervisor exited at `10,204.2 s` when static queue emptied |
| Realized worker-time (occupancy while active) | `104,315.6 s` (`1,738.6` w-min) | `41.4%` of nominal budget (`85.19%` while active) |
| Realized shares (`SEPRS / HPF / C³`) | `73.22% / 26.22% / 0.56%` | Planned: `40.0% / 32.0% / 28.0%` |
| `COMPLETED_BUDGET \| Reached t_horizon` | `103` | `0` hit `E_target` first; all `103` hit `t_horizon` |
| `ADMINISTRATIVE_CENSOR \| Wall deadline reached` | `33` | `27` `SEPRS-core` (`P1/P2/P3/P4`), `6` `HPF-AE-v3` (`P5 N=10k`) |
| `ABSORBING_EXTINCTION` (certified) | `6` | `5` `SEPRS free_running` (`n_exec=0`, inactive init control) + `1` `C³ shuffled_M1` (`t=199,986`) |
| `INVALID_NUMERIC` / `RESOURCE_LIMIT` / `dropped_events` | `0 / 0 / 0` | Zero numerical errors, zero queue drops across all 142 runs |

---

## 4. R1 & R2 Corrective Regression Suite (`make test` — `16/16 PASS` in `1.29 s`)

| Check | Status | Verification Summary |
|---|---|---|
| `T0.1a–c` Analytic, Lyapunov & Conservation | **PASS** | `SEPRS` clock `1.32e-12`, pool `2.78e-17`; `HPF` PI 2-node & 16-node monotone `F`; `C³` `10^5` SSA `dM=0` |
| `T0.2` Fixtures 1–6 (Adversarial Circuit Breakers) | **PASS** | All-zero absorbing (3/3); non-absorbing slow/future/noise non-triggers; static cycle `period=1` (`memcmp==0`); drifting `W` rejected; `C³` diffusion/empty-`V_in` non-triggers; monitor-disabled parity `0.0` (3/3, fixed struct-padding hash!) |
| `T0.3` Live 2-Process OS Restart Full Telemetry Parity | **PASS** | Bit-exact `full_digest_with_telemetry` (including serialized `lineage`, `detector`, counters, RNG) across all 3 substrates |
| `T0.4` Tier-1 Synthetic Surrogate Calibration | **PASS** | `1/300` held-out FP per substrate (scoped to synthetic AR(1) only; not confirmatory for real `M1`) |
| `T0.5` R2 `M1Stream` Pairing & Prefix Stability | **PASS** | `DRIVEN_M1` vs `SHUFFLED_M1`: exact timestamps & channel marginals (`n_ev=1897`); horizon extension `[0,1000]` bit-exact; paired initial graph/weights across `cond_id` |
| `T0.6` R2 `HPF-AE-v3` Strict Causal Event Boundary | **PASS** | Future event at `t=0.12` has `0.0` effect on state at `t=0.10` and `t=0.15` pre-step; takes effect causally afterward |
| `T0.7` R2 `SEPRS-core` Hard Horizon & `Q_max` Stop | **PASS** | Stops cleanly at `t_horizon=50.0` even with active PQ; `Q_max` overflow triggers `StatusCode::RESOURCE_LIMIT` |
| `T0.8` R2 `C³-local` Per-Class Counters & Recycling | **PASS** | `n_vm_cc + n_vm_pkt + n_diff_p + n_diff_s == n_executed` (`10,205`); `enable_recycling=true` recycles `536` depleted codelets with exact `dM=0` |
| `T0.9` R1 Budget-Aware Supervisor Regression | **PASS** | Tiny 3s live supervisor test confirms early `COMPLETED_BUDGET` triggers lawful continuation (`continuation_count >= 1`) AND `ABSORBING_EXTINCTION` triggers FIFO reserve pull (`extinction_realloc_count >= 1`) |

---

## 5. Next Action

- **Do NOT merge automatically.** Awaiting PI scientific review of this corrective revision and [WP_FOLLOWUP_02_PLAN.md](WP_FOLLOWUP_02_PLAN.md) before authorizing and launching the 6–8h `WP-FOLLOWUP-02` campaign.
- `EXP-0006` Gate 1 remains **paused**.
