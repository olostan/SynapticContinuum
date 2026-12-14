# EXP-0012 SO-18 — Scientific Report: Continuum Vivarium, Persistent Developmental Lifetimes & Activation-Carried Predictive History

- **Campaign:** EXP-0012 SO-18 — *Continuum Vivarium: Persistent Developmental Lifetimes & Scientifically Safe Integration*
- **Charter:** [olostan/SynapticContinuum#82](https://github.com/olostan/SynapticContinuum/issues/82)
- **Branch:** `experiment/exp-0012-so18-continuum-vivarium` (base `main` [`f1e38e66`](https://github.com/olostan/SynapticContinuum/commit/f1e38e6610a5c5222b5bfb9937d1baab28d6f393); reconciled with `origin/main` [`59d0304e`](https://github.com/olostan/SynapticContinuum/commit/59d0304e50326c10ac234e95a25975ab31c08cf3) at [`d89d2faa`](https://github.com/olostan/SynapticContinuum/commit/d89d2faa654e97cea11555392b59f46a8db55b34))
- **Operating Window:** `2026-12-14T03:32:06-08:00` to `2026-12-14T13:19:26-08:00` PST (inside the 12–16h envelope; hard stop `19:32 PST`)
- **Fresh Seed Bands (disjoint from SO-01..SO-17):** Discovery `228xxx` / `229xxx`; Sealed Confirmation `128xxx` / `129xxx`
- **Decision Provenance:** [SO18_DECISION_LOG.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO18_DECISION_LOG.md) (`D001`–`D014`)
- **Reproduction & Local Storage Index:** [SO18_REPRODUCE.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO18_REPRODUCE.md)

---

## Executive Summary & Inherited Gate Status

**Gate Status (Unchanged — Zero Artificial Promotions):**
- **`G1`: `PROVISIONAL`** *(scoped to C++20 mixed-lifetime stability and separate-OS-process checkpointing)*
- **`G2`: `SCOPED / PROVISIONAL`** *(simulated/continuous worlds)*
- **`G3`: `PROVISIONAL`** *(cached visual/multimodal studies from SO-10/SO-11)*
- **`G4`: `PARTIAL`** *(SO-10..SO-12 teacher/bridge studies)*
- **`G5`: `OPEN`** *(precursors only; external real-domain causal expression/action remains open)*
- **`G6`: `NOT ASSESSED`**

> [!IMPORTANT]
> **Reconciliation with 2026-12-14 `main` Capability Contract:** Following the merge of `origin/main` (`59d0304e`) at `d89d2faa`, the updated root documents — [VISION.md](file:///Users/olostan/code/SynapticContinuum/VISION.md), [VIVARIUM.md](file:///Users/olostan/code/SynapticContinuum/VIVARIUM.md), [RESEARCH_METHOD.md](file:///Users/olostan/code/SynapticContinuum/RESEARCH_METHOD.md), and [ROADMAP.md](file:///Users/olostan/code/SynapticContinuum/ROADMAP.md) — are preserved verbatim. **SO-18 implements only the minimal architecture-independent lifecycle substrate under original charter #82** (v1.0 file-backed runtime, atomic checkpoints, sparse telemetry, live forking, counterfactual steering, and deterministic watchdog) and **does not claim to implement the broader post-launch morphogenetic/heterogeneous-law playground vision** in [VIVARIUM.md](file:///Users/olostan/code/SynapticContinuum/VIVARIUM.md). No SO-19 or parallel campaign (#83 withdrawn) is authorized by this report.

**What SO-18 Delivered and Verified:**
1. **Minimal Architecture-Independent Vivarium Runtime (§1):** Static Go supervisor/watchdog ([`vivarium/`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/vivarium/VIVARIUM_CONTRACT.md), `darwin/arm64` + `linux/amd64`) wrapping three distinct C++20 substrates with `100%` separate-OS-process SHA-256 parity (`0.0` diff across 2-hop and 3-hop restores), `--no-telemetry`/`--no-ckpt` observer neutrality (`0.0` diff), `13/13` recovery/command assertions, non-disruptive live forking (`34.6–263.6 ms`), paired counterfactual steering, and `x299 -> Lenobox` bit-exact cross-host restore (`0.0` diff vs `2.45e-6` `x86_64 -> arm64` tolerance).
2. **Nonlinear Stability Qualification Matrix (§2):** Preserving unmodified `src/sc12_reciprocal_continuum.hpp` and `src/so17_t1a_longitudinal.cpp`, `T=200k` qualification (`n=4`) falsified default `two_pool_protect=true` (reverberatory plateau at `t ~ 2.5k–3k`, FAIL `4/4`) and `bounded_wmat` (cures plateau but loses valence selectivity, FAIL `4/4`), qualifying `SC12_V2_SINGLE_SCALE` (`two_pool_protect=false`, PASS `4/4`), `NATIVE_R_COMM_V2` (`T=500k`, PASS `4/4`), and `CONTINUOUS_PACKET_CONTINUUM` (`T=100k`, PASS on M5 Pro and Lenobox).
3. **12/12 Full 8.0–9.0 Hour Overnight Developmental Lifetimes (§3):** Three independent 4-root cohorts (`32,400 s` on `x299` & `M5 Pro`; `28,800 s` on `Lenobox`) ran to clean `max_wall_sec` completion with `100%` `finite_ok=true`, `436/436` verified checkpoints on disk, and `0` watchdog faults across `3,263` checks:
   - **Cohort A (`SC12_V2_SINGLE_SCALE`, `x299`, `9.00h`):** `79.26M–79.55M` ticks/root; mid-run `INTACT` vs `FROZEN` causal assays proved active homeostatic continuing learning (`rev_val_gap` swing `-1.60 -> +1.58` and `-0.68 -> +1.63` vs `-1.60` / `-0.68` frozen).
   - **Cohort B (`NATIVE_R_COMM_V2`, `M5 Pro`, `9.00h`):** `163.29M–164.81M` ticks/root; early (`t ~ 4.2M`) vs late (`t ~ 81M`) causal probes proved selective habituation of quiet chatter (`4.15x` novel surprise burst, `0/20,000` quiet-only emits, `W_dd` asymptoting at `43.5%` of clamp ceiling) rather than global suppression.
   - **Cohort C (`CONTINUOUS_PACKET_CONTINUUM`, `Lenobox`, `8.00h`):** `333.23M–333.86M` ticks/root (`14,929–14,961` reversals/root); forensic squared-norm partitioning of transient `weight_norm >= 80` excursions on `128021` (`max 87.84`, final `79.78`) vs `128023` (`max 73.67`) proved `85.77%` came from unclamped readout bias `b_y2` (`+943.29`) + `11.50%` `W_xpred_2` + `4.90%` `b_y1` (live plasticity intact under `REVERSAL_FREEZE`: `+4.89 pp` to `0.7981`; `SHAM_NOISE` null). All 12 ancestral lineages are preserved intact for SO-19.
4. **Reset-Free Activation-Carried Predictive History & `History × Adaptive Tempo` (§4):** Sealed Track 4 (`128201..128216`, `n=16`, `4/4 PASS` after independent adversarial audit caught 5 pre-freeze bugs) beat equal-or-larger `GRU_TBPTT_MATCHED` (`W=12`) and `NODE_LOCAL_MATCHED` by `+67.2–74.5 pp` `S_HO` (`0.8414 ± 0.0446` SD) and `+86.6–86.9 pp` `T_HO` (`0.9589 ± 0.0761`), with `4.29x` causal `p_pkt` transplant selectivity and `ORDER_REVERSED` Lie-group transpose symmetry (`0.8523`). Sealed `History × Adaptive Tempo` (`128231..128246`, `n=16`, `3/3 PASS` + `T=500k` stability `128251..128254`) established the mechanistic separation between **regional computational tempo `omega_r`** and **sensory integration time constants `tau_sens`**, curing `T_HO` collapse (`0.4245 -> 0.9234`).
5. **Replaceable Temporal Organ Attention (§5):** Concurrent `x299` dual-GPU swaps (`Qwen3-4B` `cuda:0` + `SmolLM2-1.7B-Instruct` `cuda:1`, `128501..128504`, `n=4`) passed `H-T5.1/T5.2/T5.3`: frozen LLMs attended selectively to native `K=4` history slots (`+46.3 / +47.3 pp` joint over `EQUAL_SLOT_CURRENT_SNAPSHOT`), while `TRANSPARENT_LINEAR_READOUT` (`0.9598` joint) honestly outperformed both LLM KV adapters on low-D `dt_acc`.

---

## §1. Minimal Architecture-Independent Vivarium Runtime & Parity/Recovery Evidence

### 1.1 Contract, Supervisor, and Binary Envelope
SO-18 implements [VIVARIUM_CONTRACT.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/vivarium/VIVARIUM_CONTRACT.md) (`schema_version: "1.0"`), separating native substrate execution (C++20 binaries owning state, update laws, plasticity, RNG, and internal time) from lifecycle supervision:

- **Go Static Supervisor & Deterministic Watchdog ([`vivarium/`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/vivarium/main.go)):** Replaced initial Python supervisor plans (`D003`) to eliminate Python 3.11/3.12/3.14 drift across hosts. Compiled statically for `darwin/arm64` (`build/vivarium`, `5,060,386 B`) and `linux/amd64` (`build/vivarium-linux-amd64`, `5,389,784 B`) using `go1.27.4` (`module synapticcontinuum/vivarium`, `go 1.22`). Exposes `init`, `launch`, `status`, `observe`, `steer`, `checkpoint`, `fork`, `stop`, `lineage`, and `watchdog`. All Go unit tests (`TestVivariumLifecycleAndFork`, `TestQueueCapAndCorruptCheckpointRejection`, `TestWatchdogSafetyTriggers`, `TestSC12VariantAndWatchdogLog` in [vivarium_test.go](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/vivarium/vivarium_test.go)) passed prior to cohort launch (`D003`).
- **Common C++20 Runtime Infrastructure ([so18_vivarium_common.hpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_common.hpp)):** Implements pure C++20 FIPS 180-4 SHA-256, the canonical `SC18V1` binary checkpoint envelope with payload hash, atomic `<path>.tmp.<pid> -> fsync -> rename` writes (with directory fsync), fail-closed `--resume-ckpt` verification against sibling `.manifest.json` (`bin_sha256` and `bin_bytes`), bounded command polling (`commands/<seq_6>_<cmd_id>.cmd.json` -> atomic `acks/<cmd_id>.ack.json` -> unlink), `VIVARIUM_LEASE_UNTIL_UTC` tracking, and `SIGTERM`/`SIGINT` checkpoint-and-stop handlers.

### 1.2 Separate-OS-Process Parity, Observer Neutrality & Recovery Assertions
All three C++20 Vivarium runtimes ([`so18_vivarium_sc12.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_sc12.cpp), [`so18_vivarium_rcomm.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_rcomm.cpp), [`so18_vivarium_packet.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_packet.cpp)) plus [`so18_t4_continuous_history.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_t4_continuous_history.cpp) implement separate-OS-process `verify-parity` and `test-recovery` harnesses (`run_verify_parity_common` and `run_test_recovery_common` in [`so18_vivarium_common.hpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_common.hpp#L1195-L1491)):

| Verification Dimension | Scope Tested | Observed Result | Source |
| :--- | :--- | :--- | :--- |
| **2-Hop & 3-Hop OS-Process Parity** | Uninterrupted `0..2000` vs 2-hop (`0->1000->2000`) & 3-hop (`0->500->1000->1500->2000`) separate OS processes across all matrices, buffers, queues, RNG & `telemetry.jsonl`/`events.jsonl` | **`0.0` diff / 100% SHA-256 match** on `sc12`, `rcomm`, `packet` (`D003`, `D007`) & `0.000000e+00` across `so18_t4` (`8` `(arm, tempo_mode)` targets) | [SO18_DECISION_LOG.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO18_DECISION_LOG.md#L39), [so18_t4_sealed_1282xx.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_t4_sealed_1282xx.json#L6) |
| **Observer Neutrality** | `--no-telemetry` and `--no-ckpt` separate OS processes vs default `run` | **`0.0` diff** (`final_state_sha256` & telemetry/events match; zero side-effect files created) | [so18_vivarium_common.hpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_common.hpp#L1257-L1285), [SO18_DECISION_LOG.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO18_DECISION_LOG.md#L39) |
| **Recovery & Command Queue** | `6` corrupt/incompatible ckpt rejections (manifest mismatch, internal SHA mismatch, bad magic, truncated `.bin`, `schema_version=999`, wrong `substrate_id`) + `7` command assertions (`steer_env`, fork divergence, cross-resume `rejected_duplicate`, `rejected_stale`, `rejected_unsupported`, `checkpoint`, `stop`) | **`13/13 PASS`** on `sc12`, `rcomm`, `packet` | [so18_vivarium_common.hpp](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_vivarium_common.hpp#L1373-L1488), [SO18_DECISION_LOG.md](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/SO18_DECISION_LOG.md#L39) |

### 1.3 Live Non-Disruptive Forking, Counterfactual Steering & Cross-Host Restore
Verified against live developing overnight parents (`~45 min` into development, `t = 6.71M–12.92M` ticks) in [so18_live_fork_steering.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_live_fork_steering.json):

- **Non-Disruptive Live Forking (`34.58–263.61 ms`):**
  - `rcomm_ref_128011` (`M5 Pro`, `PID 5663`, `tick 12,853,568 -> 12,857,664`, checkpoint `ckpt_000004_t12854336`): forked `ctrl` (`240.63 ms`) and `steer` (`100.72 ms`).
  - `rcomm_ref_128012` (`M5 Pro`, `PID 5666`, `tick 12,923,008 -> 12,927,360`, checkpoint `ckpt_000004_t12923392`): forked `ctrl` (`263.61 ms`) and `steer` (`109.51 ms`).
  - `sc12_ref_128001` (`x299`, `PID 8191`, `tick 6,710,976 -> 6,715,840`, checkpoint `ckpt_000004_t6713344`): forked `ctrl` (`186.75 ms`) and `steer` (`35.55 ms`).
  - `sc12_ref_128002` (`x299`, `PID 8203`, `tick 6,756,032 -> 6,758,464`, checkpoint `ckpt_000004_t6756928`): forked `ctrl` (`185.13 ms`) and `steer` (`34.58 ms`).
  - All 8 ancestral parents remained `running`, `pid_unchanged=true`, `tick_advanced=true`, `health="ok"`.
- **Mid-Life OS-Process Parity & Paired Counterfactual Steering (`+100k` ticks):**
  - Restoring `ckpt_000004_t12854336.bin` (`128011`) and `ckpt_000004_t6713344.bin` (`128001`) into two independent OS processes (`process_a`, `process_b`) yielded `sha256_match=true`, `byte_exact=true`, `max_byte_diff=0.0` (`95a158a1...` and `7158a36d...`).
  - Paired `ctrl` vs `steer` forks diverged deterministically (`diverged_sha256=true` on all 4 pairs) with idempotent second-hit command handling (`steer_idempotent_second_hit="ack"`): e.g., `rcomm_fork_128011_steer` (`quiet_prob=0.65`) increased `quiet_emits` (`2,861 -> 6,864`) and `surp_ema` (`0.3469 -> 0.6595`), while `sc12_fork_128001_steer` (`quiet_prob=0.65`) raised window `quiet_frac` (`0.5377 -> 0.8478`) and `last_fam_val_gap` (`0.4459 -> 0.9904`).
- **Cross-Host Restore Compatibility (`ckpt_000004_t6713344.bin`, `809,016 B`, `+50,000` ticks to `t=6,763,344`):**
  - **`x299 -> Lenobox` (`x86_64`, `g++ 15.2.0`):** `sha256_match=true`, `byte_exact=true`, `max_byte_diff=0.0` (`536b78be1506f5b00ac237d2c016500b25241b6144c0b78b2f58fa8711ac686f`).
  - **`x299 -> M5 Pro` (`arm64`, `Apple clang 21.0.0`):** `overall_max_float_diff = 2.4475e-06` (localized to `val_tag_d`; all other weight/state tensors `<= 3.58e-7`; `weight_norm` diff `0.0`, `fam_val_gap`/`rev_val_gap` diff `1.0e-7`, `quiet_rest_frac` diff `0.0`), reflecting `f32` FMA/libm differences across `x86_64` and `arm64`.

---

## §2. Scientific Compatibility & Qualification Matrix (Nonlinear Stability First)

Per Charter §3, unmodified SO-12 and SO-17 laws were qualified at `T = 60k–500k` ticks before launching overnight cohorts, preserving [`sc12_reciprocal_continuum.hpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/sc12_reciprocal_continuum.hpp) and [`so17_t1a_longitudinal.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so17_t1a_longitudinal.cpp) untouched (`D003`, `D004`):

| Substrate / Variant | Qualification Horizon & Seeds | Verdict | Measured Behavior & Root Cause |
| :--- | :--- | :--- | :--- |
| **`SC12_RECIPROCAL_CONTINUUM` (`default`, `two_pool_protect=true`)** | `T=60k` + `T=200k` (`228111..228114`, `n=4`) | **FAIL (`4/4`)** | Monotonic `w_dd_plast -> w_dd_mat` consolidation without `W_mat` decay locks `R_deep` into a persistent reverberatory plateau around `t ~ 2,500–3,000` (`d_mean_act=0.41–0.57`, `quiet_rest_frac=0.000`, `fam_val_gap/rev_val_gap ≈ 0`; verified in original `so12_e1_reciprocal_life --mode long50k`). Rejected from overnight cohort; preserved as negative compatibility evidence. |
| **`SC12_V2_BOUNDED_WMAT` (`two_pool_protect=true` + `w_dd_mat` cap `0.35f`)** | `T=200k` (`228111..228114`, `n=4`) | **PARTIAL / FAIL (`4/4`)** | Hard capping `w_dd_mat` cures the reverberatory plateau (`quiet_rest_frac=0.63–1.00`), but monotonic consolidation in `w_in`/`w_sd`/`w_ds` still smears `R_deep` representations (`fam_val_gap/rev_val_gap <= 0`). Rejected. |
| **`SC12_V2_SINGLE_SCALE` (`single_scale`, `two_pool_protect=false`)** | `T=200k` (`228111..228114`, `n=4`) | **PASS (`4/4`)** | Stationary `weight_norm` (`~90.7`), clean quiet rest (`quiet_rest_frac=0.91–0.95`), strong `fam_val_gap` (`+0.514..+0.747`) and `rev_val_gap` (`+0.823..+1.239`). Qualified for **Cohort A**. |
| **`NATIVE_R_COMM_V2` (`ExpressiveContinuumV2`)** | `T=60k` + `T=500k` (`228101..228104`, `n=4`) | **PASS (`4/4`)** | Finite, bounded norms, `quiet_frac ~ 0.451`, declining `quiet_emit_ratio` (`0.094–0.257 -> 0.042–0.123`). Open longitudinal watch item: slow `W_dd` norm drift (`27–32 -> 36–40` over 500k ticks). Qualified for **Cohort B**. |
| **`CONTINUOUS_PACKET_CONTINUUM` (`PACKET_CARRIED`)** | `T=100k` (`228301` on M5 Pro & Lenobox) | **PASS (`all_pass=true`)** | Reset-free `K=4` content-addressed packet continuum; finite, high online/reversal/post-silence accuracy, bounded norms. Qualified for **Cohort C**. |

---

## §3. Actual 8.0–9.0 Hour Overnight Developmental Trajectories (12/12 Lineages)

All `12` ancestral lineages completed their full scheduled wall-clock budgets (`32,400 s` = `9.00 h` for Cohorts A & B; `28,800 s` = `8.00 h` for Cohort C) with `exit_reason="max_wall_sec"`, `finite_ok=true` on `100%` of telemetry rows, and `100%` SHA-256 checkpoint integrity ([so18_overnight_trajectories_summary.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_overnight_trajectories_summary.json)).

### 3.1 Cohort A — `SC12_V2_SINGLE_SCALE` (`x299`, `9.00h` = `32,400 s`)

| Individual ID | Total Ticks | Exp. Events | Reversals | Ckpts | `weight_norm` (min / mean / max) | `quiet_rest_frac` (min / mean / max) | `fam_val_gap` (mean / max) | `rev_val_gap` (mean / max) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `sc12_ref_128001` | `79,262,437` | `22,920,063` | `33,021` | `37` | `90.76 / 91.11 / 91.23` | `0.950 / 0.9832 / 0.992` | `+0.5152 / +0.9397` | `+1.0058 / +1.4185` |
| `sc12_ref_128002` | `79,551,805` | `23,003,685` | `33,146` | `37` | `90.78 / 91.13 / 91.24` | `0.970 / 0.9968 / 1.000` | `+0.5702 / +1.1609` | `+1.1449 / +1.5723` |
| `sc12_ref_128003` | `79,474,332` | `22,981,378` | `33,104` | `36` | `90.77 / 91.15 / 91.26` | `0.970 / 0.9910 / 1.000` | `+0.6210 / +1.1477` | `+1.1210 / +1.5604` |
| `sc12_ref_128004` | `79,297,029` | `22,930,022` | `33,021` | `36` | `90.74 / 91.09 / 91.21` | `0.940 / 0.9831 / 0.992` | `+0.6172 / +1.1296` | `+1.0273 / +1.3824` |

- **Mid-Run Causal Diagnostic (`t ~ 39.64M–39.73M`, `INTACT_PLASTICITY` vs `FROZEN_PLASTICITY`, [so18_mid_cohort_ab_plasticity.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_mid_cohort_ab_plasticity.json)):** Because `weight_norm` remained tightly stationary (`~91.1`), forks were tested from `sc12_ref_128001` (`t=39,635,200`) and `sc12_ref_128003` (`t=39,728,128`) against a fresh contingency reversal. Under a 600-tick reversal assay, `INTACT` swung `rev_val_gap` from `-1.6038 -> +1.5840` (`128001`) and `-0.6830 -> +1.6290` (`128003`), while `FROZEN` stayed inverted (`-1.6047` and `-0.6838`). Over `+20,000` counterfactual ticks, `INTACT` achieved mean `rev_val_gap = +1.0020` (`128001`) and `+1.1427` (`128003`) with total parameter turnover `||W(t+20k) - W(t)||_F = 6.6486` and `9.0119` (while `weight_norm` moved only `-0.0675` and `+0.4126`), whereas `FROZEN` averaged `-0.1780` and `-0.0010` (`ΔW = 0`). **Verdict:** Stationary `weight_norm` reflects active homeostatic continuing learning (`row-norm caps` + `0.992` quiet decay), **not** plasticity saturation.

### 3.2 Cohort B — `NATIVE_R_COMM_V2` (`M5 Pro`, `9.00h` = `32,400 s`)

| Individual ID | Total Ticks | Exp. Events | Ckpts | `weight_norm` (start `t50k` / mean / max) | `w_dd_norm` (start `t50k` / `p100` / max) | `quiet_frac` (mean) | `quiet_emit_ratio` (`t50k -> p100`) | `total_emits` / `quiet_emits` (`p100`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| `rcomm_ref_128011` | `163,286,315` | `89,613,856` | `37` | `39.04 / 61.78 / 65.96` | `29.71 / 57.88 / 58.34` | `0.4512` | `0.2636 -> 0.0132` | `3,863,534 / 50,964` |
| `rcomm_ref_128012` | `164,011,394` | `90,009,039` | `37` | `38.88 / 62.32 / 65.32` | `29.51 / 56.81 / 57.87` | `0.4512` | `0.1330 -> 0.0336` | `4,705,681 / 157,899` |
| `rcomm_ref_128013` | `164,809,279` | `90,448,017` | `36` | `38.57 / 63.04 / 66.99` | `29.20 / 57.27 / 59.63` | `0.4512` | `0.1506 -> 0.0491` | `5,377,876 / 264,135` |
| `rcomm_ref_128014` | `163,688,330` | `89,833,733` | `36` | `36.83 / 62.83 / 66.48` | `26.82 / 57.37 / 58.94` | `0.4512` | `0.1776 -> 0.0652` | `5,170,329 / 336,920` |

- **Early (`t ~ 4.2M`) vs Late (`t ~ 81M`) Causal Assay ([so18_mid_cohort_ab_plasticity.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_mid_cohort_ab_plasticity.json)):** Tested `rcomm_ref_128011` (`t=4,209,408` vs `80,847,872`) and `rcomm_ref_128013` (`t=4,242,944` vs `81,666,048`) across four `20,000`-tick probes:
  - `NORMAL_MIXED` sensory emit rate stayed intact (`0.0391 -> 0.0394` on `128011`; `0.0545 -> 0.0609` on `128013`), while `quiet_vs_active_ratio` stayed `<= 0.055`.
  - `NOVEL_SURPRISE_BURST` immediately cleared `m_avr_slow` (`1.483 / 1.508 -> 0.000`) and drove `sens_emit_rate = 0.1636` (`4.15x` over `NORMAL_MIXED` on `128011`) and `0.1638` (`2.69x` on `128013`), with silence dominated by `efference_habituation` (`15,479` and `15,368` ticks).
  - `QUIET_ONLY` yielded `0/20,000` emits on both early and late forks; `AVERSIVE_PULSE` preserved `0.0398` (`128011`) and `0.0436` (`128013`) sensory emit rates.
  - `W_dd` Frobenius norm asymptoted near `55.69–57.88` (`~43.5%` of the `128.0` hard-clamp ceiling, `6.8–7.7%` entries `>= 0.98`) while turning over `||ΔW_dd||_F = 15.88–25.84` per 20k ticks. **Verdict:** Selective habituation of quiet chatter with intact responsiveness and plasticity, **not** progressive global suppression.

### 3.3 Cohort C — `CONTINUOUS_PACKET_CONTINUUM` (`Lenobox`, `8.00h` = `28,800 s`)

All 4 lineages are preserved intact for SO-19, including `128021` and `128022` which crossed the predeclared `weight_norm < 80.0` advisory watch threshold transiently during overnight execution:

| Individual ID | Total Ticks | Exp. Events | Reversals | Ckpts | `weight_norm` (start `t50k` / mean / `p100` / max) | `online_acc_ema` (mean / `p100`) | `rev_acc_ema` (mean / `p100`) | `post_sil_acc_ema` (mean / `p100`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `packet_exp_128021` | `333,638,718` | `228,077,574` | `14,950` | `32` | `45.33 / 69.90 / 79.78 / 87.84` | `0.7716 / 0.8710` | `0.8482 / 0.8814` | `0.7385 / 0.8452` |
| `packet_exp_128022` | `333,864,537` | `228,242,057` | `14,961` | `32` | `46.29 / 72.41 / 75.04 / 83.01` | `0.7770 / 0.8100` | `0.8488 / 0.8943` | `0.7473 / 0.7100` |
| `packet_exp_128023` | `333,229,528` | `227,748,219` | `14,929` | `32` | `44.95 / 63.84 / 69.06 / 73.67` | `0.8057 / 0.2647` | `0.8634 / 0.6792` | `0.7739 / 0.6088` |
| `packet_exp_128024` | `333,386,714` | `227,907,849` | `14,938` | `32` | `48.68 / 61.67 / 69.66 / 72.34` | `0.7770 / 0.7400` | `0.8456 / 0.8803` | `0.7470 / 0.7528` |

*(Note: `128023` `p100` instantaneous EMA `0.2647` coincided with a fresh reversal phase transition at `t=333.20M`, `err_r4_ema=0.1328`; mean `online_acc_ema` over the 8h trajectory was `0.8057`.)*

- **Forensic Divergence Root Cause (`packet_exp_128021` vs `128023` at `t=152,085,504` ticks / `ckpt_000015`, [so18_mid_cohort_c_divergence.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_mid_cohort_c_divergence.json)):**
  - Exact squared Frobenius norm decomposition of `||W_128021||_F^2 - ||W_128023||_F^2 = 1,099.77` (`weight_norm = 75.69` vs `68.04` at `ckpt_000015`, with `244` earlier telemetry rows `>=80.0` and `max 87.8417`):
    - **`b_y2`** (16-D readout output bias, zero decay/clamp): **`+943.29` (`85.77%` of excess)** (`||b_y2||_2 = 52.17` vs `42.17`).
    - **`W_xpred_2`** (Hub `R2` LMS predictor, zero decay/clamp): **`+126.46` (`11.50%`)** (`25.48` vs `22.86`).
    - **`b_y1`** (72-D readout hidden bias, zero decay/clamp): **`+53.90` (`4.90%`)** (`11.39` vs `8.70`).
    - **`W_y2_slow`:** `+18.83` (`1.71%`); **`b_sg`:** `+14.22` (`1.29%`); **`W_query`:** `+8.70` (`0.79%`).
    - **`W_key`:** elevated in *both* (`29.57` vs `30.66`, init `3.92`, zero decay/cap in `n_val >= 2` update), contributing `-65.59` (`-5.96%`).
    - **`W_rec`, `W_out`, `W_in`, `W_msg`, `W_ss`:** **`0.0` drift** (`W_sh` `-3.00` vs `-3.85` from init).
  - **Matched `20,000`-tick Counterfactuals on `/dev/shm`:**
    - `REVERSAL_FREEZE`: lifted `128021` window accuracy from `0.7492` (`UNSTEERED_CTRL`) to **`0.7981` (`+4.89 pp`)** and post-silence accuracy from `0.7262` to **`0.8214` (`+9.52 pp`)**, with `||ΔW||_F = 6.3136` (`W_slow` `0.7664`, `W_kq` `6.2473`), proving plasticity remained live (`128023`: `0.7904 -> 0.8332`).
    - `QUIET_BOOST` (`quiet_prob=0.65`, `96.9%–97.5%` quiet ticks): did **not** clear drifted readout bias (`weight_norm 75.690 -> 75.682`, `Δ = -0.0078`) because `b_y2`, `b_y1`, `W_xpred_2`, and `W_key` had zero silent decay while `W_fast` decayed to `~7e-15`.
    - `SHAM_NOISE` (matched-L2 zero-mean `h[0..4]` perturbation: `L2=0.716` on `128021`, `1.745` on `128023`): matched `UNSTEERED_CTRL` identically (`0.74919` vs `0.74919` on `128021`; `0.79035` vs `0.79035` on `128023`).

---

## §4. Activation-Carried Predictive History & `History × Adaptive Tempo`

### 4.1 Closing SO-17 Track 4 Caveats & Pre-Freeze Adversarial Audit Fixes
[`src/so18_t4_continuous_history.cpp`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_t4_continuous_history.cpp) replaces SO-17 Track 4's episodic DAG with a continuous, reset-free 5-region medium (`R0 -> R1 -> R2 (Hub) -> R3 -> R4`, `D_FAST=48`, `D_PKT=24`, `K_SLOTS=4` content-addressed/salience-weighted hub slots, zero `path_id`, zero `reset_stream_state()`, forward-mode local eligibility + three-factor prediction error + two-pool `W_slow + W_fast` consolidation across `100–300`-tick `I_ext=0` silence).

Before freezing `configs/so18_t4_confirmation_spec.json`, an independent Hydrogen adversarial audit (`D005`, `DO NOT FREEZE YET`) inspected the discovery run (`228201..228208`, `so18_t4_discovery_2282xx.json`) and caught **5 critical baseline/hygiene bugs**, all repaired and verified on `228211..228218` (`so18_t4_v2_discovery_22821x.json`) prior to freeze:
1. Missing `r == 1` branch in `NODE_LOCAL_MATCHED`'s `transfer_loc_elig` (giving zero gradient to `W_sh[0]`) + `24D -> 34D` aliasing (`D_SLOW_LOC` adjusted to `30` so `NODE_LOCAL_MATCHED` has `78,400` params and `507,192 B` `> PACKET_CARRIED`).
2. Handicapped `GRU_MATCHED` (diagonal e-prop, frozen biases, extra `t_r4` silent tick) -> fixed and augmented with a strong **`GRU_TBPTT_MATCHED` (`W=12`, `75,168` params, `505,904 B`)** online comparator.
3. `9.7 KB` under-count in `PACKET_CARRIED::state_bytes()` (`486,200 -> 496,008 B`).
4. Frozen `F` transport weights in `TIME_ONLY` and `ORDER_REVERSED` -> unfrozen.
5. Orphan-slot risk (`15` quiet ticks in `adaptive_omega`) and non-PID temporary checkpoint paths -> fixed.

### 4.2 Sealed Track 4 Confirmation (`128201..128216`, `n=16`, `Lenobox`, `4/4 PASS`)
Results from [so18_t4_sealed_1282xx.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_t4_sealed_1282xx.json) (`fixed` tempo, commit `cd4fa54`; `S_HO` `±` values denote reported population SD across `n=16` seeds):

| Arm | Params | State Bytes | `S_seen` | `S_HO` | `T_HO` | `2W_HO` | `Rev>3` | `3W_HO` | `PostSil (S / 2W / 3W)` | `TrSel` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PACKET_CARRIED`** | **`66,376`** | **`496,008`** | **`0.9617`** | **`0.8414 ± 0.0446`** | **`0.9589`** | **`0.7486`** | **`0.8033`** | **`0.6070`** | **`0.8559 / 0.7199 / 0.5844`** | **`4.2943x`** |
| `ORDER_REVERSED` | `66,376` | `496,008` | `0.9617` | `0.8523 ± 0.0427` | `0.8964` | `0.7439` | `0.7981` | `0.6112` | `0.8414 / 0.7181 / 0.5884` | `4.3704x` |
| `NODE_LOCAL_MATCHED` | `78,400` | `507,192` | `0.3246` | `0.1695 ± 0.0657` | `0.0901` | `0.1381` | `0.1154` | `0.1150` | `0.1512 / 0.1246 / 0.1057` | `1.0000x` |
| `GRU_TBPTT_MATCHED` (`W=12`) | `75,168` | `505,904` | `0.4410` | `0.0961 ± 0.0606` | `0.0927` | `0.0859` | `0.0491` | `0.0879` | `0.1141 / 0.0891 / 0.0773` | `1.0000x` |
| `GRU_MATCHED` | `79,580` | `489,448` | `0.2094` | `0.0426 ± 0.0622` | `0.0766` | `0.0689` | `0.0354` | `0.0635` | `0.0992 / 0.0879 / 0.0606` | `1.0000x` |
| `HISTORY_SHUFFLED` | `66,376` | `502,152` | `0.2379` | `0.0430 ± 0.0406` | `0.0005` | `0.0328` | `0.0322` | `0.0420` | `0.0781 / 0.0783 / 0.0738` | `0.1024x` |
| `TIME_ONLY` | `66,376` | `496,008` | `0.1887` | `0.0387 ± 0.0389` | `0.0094` | `0.0336` | `0.0414` | `0.0417` | `0.0777 / 0.0721 / 0.0700` | `1.0000x` |
| `HISTORY_DISABLED` | `66,376` | `496,008` | `0.1488` | `0.0324 ± 0.0252` | `0.0401` | `0.0318` | `0.0294` | `0.0363` | `0.0719 / 0.0830 / 0.0681` | `1.0000x` |

- **`H-T4.1` PASS:** Strictly smaller `PACKET_CARRIED` beat `GRU_TBPTT_MATCHED` and `NODE_LOCAL_MATCHED` by `+0.7453 / +0.6719` `S_HO`, `+0.6627 / +0.6105` `2W_HO`, `+0.7542 / +0.6879` `Rev>3`, and `+0.5191 / +0.4920` `3W_HO`.
- **`H-T4.2` PASS:** Causal `p_pkt` transplant (holding `h_local[0..4]` identical) gave `TrFlipB = 1.0000` vs `Sham = 0.2375 ± 0.0325` (`TrSel = 4.2943 ± 0.6189x`, `cos_margin = +0.6608` vs `-0.0016`).
- **`H-T4.3` PASS:** Post-silence retention (`0.8559 / 0.7199 / 0.5844`) exceeded `HISTORY_SHUFFLED` and `TIME_ONLY` (`0.070–0.078`) by `+0.51–0.78`.
- **`H-T4.4` PASS (Honest Boundaries):** Unfreezing `F` + `W_ss^T` Jacobian put `ORDER_REVERSED` at parity (`0.8523` vs `0.8414`, `Δ=0.0109 <= 0.05`) due to orthogonal Lie-group transpose symmetry ($A^\top B^\top = (BA)^\top$ with separable `key_ctx`/`dt`). Under `adaptive_omega`, `T_HO` collapsed (`0.4255`), and `adaptive_omega_dual_clock` modestly raised `S_HO` (`0.5641 -> 0.5820`) while `T_HO` remained collapsed (`0.4484 < 0.60`), falsifying the naive dual-clock hypothesis (`D006`).

### 4.3 `History × Adaptive Tempo` Mechanistic Resolution (`128231..128246` + `T=500k` `128251..128254`)
Diagnostic probing (`D006`) revealed `th(dt)` was already `1.000` under `adaptive_omega`; the actual cause of `T_HO` collapse was nonlinear sensory integration attenuation (`alpha_fast = base_leak * omega[1]`, `omega ~ 0.61`) collapsing `R1` mode separation (`cos(m0, m1) -> 0.999`, `th(m): 1.000 -> 0.43–0.66`). Decoupling sensory integration (`alpha_fast = base_leak` when `x_nrm > 0.25`) from adaptive regional tempo `omega[r]` (`adaptive_omega_decoupled_sens`) establishes the mechanistic distinction between **regional computational tempo `omega_r`** and **sensory integration time constants `tau_sens`**.

Sealed `n=16` results (`128231..128246`, commit `4c06da28`, [so18_t4_tempo_sealed_12823x.json](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so18_t4_tempo_sealed_12823x.json); `S_HO` and `T_HO` `±` values denote reported SD across `n=16` seeds):

| `PACKET_CARRIED` Tempo Mode | `S_HO` | `T_HO` | `2W_HO` | `Rev>3` | `3W_HO` | `PostSil_S` | `TrSel` | `Om(Act / Sil)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed` | `0.8430 ± 0.0260` | `0.9323 ± 0.1102` | `0.7400` | `0.8053` | `0.5896` | `0.8316` | `4.0639x` | `1.0000 / 1.0000` |
| `adaptive_omega` | `0.5449 ± 0.2049` | `0.4245 ± 0.2727` | `0.4318` | `0.4300` | `0.3839` | `0.5340` | `3.9171x` | `0.6094 / 0.5680` |
| `adaptive_omega_dual_clock` | `0.5641 ± 0.2012` | `0.4198 ± 0.2740` | `0.4525` | `0.4552` | `0.3991` | `0.5465` | `3.9450x` | `0.6094 / 0.5680` |
| **`adaptive_omega_decoupled_sens`** | **`0.8445 ± 0.0259`** | **`0.9234 ± 0.1175`** | **`0.7211`** | **`0.7670`** | **`0.5698`** | **`0.8305`** | **`3.9771x`** | **`0.6124 / 0.5689`** |

- **`H-T4T.1` PASS:** `T_HO = 0.9234` (`95% CI` `± 0.0647` via Student-t `df=15`, `+0.4989` vs `adaptive_omega`, `+0.5036` vs `dual_clock`), `S_HO = 0.8445` (`|Δ| = 0.0015` vs `fixed`), `Om_active = 0.6124 <= 0.65`, `TrSel = 3.9771x >= 3.5`.
- **`H-T4T.2` PASS:** `PostSil_S = 0.8305` (`+0.2965` vs `adaptive_omega`), `Rev>3 = 0.7670 >= 0.65`.
- **`H-T4T.3` PASS (`T=500,000` Stability Fork, `128251..128254` on `M5 Pro` RAM):** `4/4` `finite_ok=true`, `weight_norm_max <= 51.217` (all `< 80.0`), `500k` `online_acc_ema = 0.8165 ± 0.0369` (vs `fixed 0.8246`), `rev_acc_ema = 0.8612 ± 0.0451` across `22` reversals (`fixed 0.8663`), `post_sil_acc_ema = 0.6870` (`fixed 0.6845`), while preserving `Om(Act/Sil) = 0.6163 / 0.5139`.

---

## §5. Temporal Organ Attention & Replaceable Organs (`128501..128504`, `x299` Dual-GPU)

### 5.1 Native Acquisition Provenance vs External Organ Role
To avoid attributing native learning to pretrained LLMs:
1. **Native Acquisition (Zero LLM Supervision):** The exported trajectory files (`so18_t4_traj_128501..128504.jsonl`) were generated purely inside `ContinuousPacketContinuum` (`PACKET_CARRIED`, `TEMPO_FIXED`) using local online Jacobian eligibility + three-factor prediction error + `K=4` content-addressed hub slots. Each exported sample provides `M=4` native temporal slots `[(p_pkt, age_dt/10, h_local)]` (`d_slot = 24 + 1 + 48 = 73`) plus current snapshot `(p_now, 0, h_now)`.
2. **Swappable Linguistic Organ Interface:** [`so18_t5_temporal_organ_attention.py`](file:///Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/src/so18_t5_temporal_organ_attention.py) projects each slot independently via a `rank=16` linear-superposition adapter (`TemporalKVPrefixAdapter`, `1,254,770` params on `Qwen3-4B`; `1,672,562` params on `SmolLM2-1.7B-Instruct`) into `DynamicCache` prefix K/V pairs respecting each frozen model's exact layer count, GQA heads, `head_dim`, and RoPE `position_ids`, evaluated via leak-free independent 3-query prompts (`Origin`, `Mode`, `Timing`) on `n_eval=280` held-out unseen `(u, m, dt_bin)` combinations per root (`n=4` roots, `t_crit=3.1824`).

### 5.2 Sealed Cross-Family Swap & Honest Linear Comparator (`so18_t5_organ_sealed_1285xx.json`)

*(Values in the table below report `mean ± sample SD` across `n=4` independent roots `128501..128504`; exact `t`-distribution `95% CI` halfwidths with `df=3, t_crit=3.1824` are cited in text and stored in JSON.)*

| Organ / Comparator | Condition | `u_acc` | `m_acc` | `dt_acc` | `joint_combo_acc` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TRANSPARENT_LINEAR_READOUT`** | Direct L2 ridge (`λ=10`) on native slots | **`1.0000 ± 0.0000`** | **`1.0000 ± 0.0000`** | **`0.9598 ± 0.0176`** | **`0.9598 ± 0.0176`** |
| **`Qwen/Qwen3-4B`** (`cuda:0`, `bf16`) | `HISTORY_MULTISLOT_KV` | `0.9795 ± 0.0411` | `1.0000 ± 0.0000` | `0.5179 ± 0.2381` | **`0.5125 ± 0.2481`** |
| `Qwen/Qwen3-4B` | `ORDER_REVERSED` | `0.9170 ± 0.1288` | `0.9402 ± 0.0685` | `0.6134 ± 0.1721` | `0.4866 ± 0.1921` |
| `Qwen/Qwen3-4B` | `HISTORY_SHUFFLED` | `0.2929 ± 0.0287` | `0.5036 ± 0.0244` | `0.5393 ± 0.0693` | `0.1580 ± 0.0694` |
| `Qwen/Qwen3-4B` | `EQUAL_SLOT_CURRENT_SNAPSHOT` | `0.1866 ± 0.0939` | `0.5509 ± 0.0161` | `0.7116 ± 0.0828` | `0.0491 ± 0.0594` |
| `Qwen/Qwen3-4B` | `DECODER_ONLY` | `0.1232 ± 0.0215` | `0.4982 ± 0.0231` | `0.7241 ± 0.0263` | `0.0000 ± 0.0000` |
| **`SmolLM2-1.7B-Instruct`** (`cuda:1`, `bf16`) | `HISTORY_MULTISLOT_KV` | `0.9152 ± 0.1163` | `0.9643 ± 0.0714` | `0.6161 ± 0.0635` | **`0.5045 ± 0.1492`** |
| `SmolLM2-1.7B-Instruct` | `ORDER_REVERSED` | `0.7929 ± 0.1490` | `0.9366 ± 0.0805` | `0.6536 ± 0.1463` | `0.4232 ± 0.2110` |
| `SmolLM2-1.7B-Instruct` | `HISTORY_SHUFFLED` | `0.2866 ± 0.0536` | `0.5125 ± 0.0342` | `0.6304 ± 0.0331` | `0.1723 ± 0.0535` |
| `SmolLM2-1.7B-Instruct` | `EQUAL_SLOT_CURRENT_SNAPSHOT` | `0.1402 ± 0.0265` | `0.5170 ± 0.0626` | `0.7134 ± 0.0370` | `0.03125 ± 0.0258` |
| `SmolLM2-1.7B-Instruct` | `DECODER_ONLY` | `0.1232 ± 0.0215` | `0.5018 ± 0.0231` | `0.7241 ± 0.0263` | `0.0000 ± 0.0000` |

- **`H-T5.1` PASS:** `HISTORY_MULTISLOT_KV` exceeded `EQUAL_SLOT_CURRENT_SNAPSHOT`, `HISTORY_SHUFFLED`, and `DECODER_ONLY` by `+0.4634 / +0.3545 / +0.5125` joint (`+0.7929 / +0.6866 / +0.8563` `u_acc`) on `Qwen3-4B`, and `+0.4732 / +0.3321 / +0.5045` joint (`+0.7750 / +0.6286 / +0.7920` `u_acc`) on `SmolLM2-1.7B`. `ORDER_REVERSED` stayed close (`Δ = +0.0259 / +0.0813`) because each slot vector carries explicit `age_dt/10`.
- **`H-T5.2` PASS:** Both frozen model families swapped concurrently (`878.62 s` total wall time, `0` faults, Cohort A undisturbed at `~8.75M–8.80M` ticks) over the exact same frozen native trajectories.
- **`H-T5.3` (`CONFIRMED_HONEST_COMPARATOR`):** `TRANSPARENT_LINEAR_READOUT` (`0.9598`, `95% CI ± 0.0280`) outperformed both LLM KV-prefix adapters (`0.5125 ± 0.3948` CI95 and `0.5045 ± 0.2374` CI95) by `+0.4473` / `+0.4554` joint because the frozen LLMs lost accuracy on `dt_acc` (`0.5179` / `0.6161` vs `0.9598`). Thus the frozen LLM contributes a **replaceable linguistic/query interface** that selectively attends to native history slots over current snapshots, **not** superior low-D numerical classification over direct linear probing.

---

## §6. Fleet Utilization, Thermal/Power Safety & RAM-First SSD Lessons

- **Measured Per-Core Throughput:**
  - **`x299` (`SC12_V2_SINGLE_SCALE`, 4 of 24t, `g++ 15.2.0`):** `2,446–2,455 ticks/s/core` (`~79.4M` ticks in `32,400 s`).
  - **`M5 Pro` (`NATIVE_R_COMM_V2`, 4 of 18c, `Apple clang 21.0.0`):** `5,040–5,087 ticks/s/core` (`~163.9M` ticks in `32,400 s`; isolated `SC12_V2_SINGLE_SCALE` cross-host parity ran at `5,622 ticks/s` vs `2,993` on Lenobox and `2,448` on x299).
  - **`Lenobox` (`CONTINUOUS_PACKET_CONTINUUM`, 4 of 12t, `g++ 15.2.0`):** `11,570–11,593 ticks/s/core` (`~333.5M` ticks in `28,800 s`; Track 4 `n=16` 8-thread confirmation ran in `299.37 s`).
  - **`Gamian`:** Offline (`Host is down`, `D012`); `x299` (`/dev/shm`, `432.03 s`) and `M5 Pro` (RAM `56.09 s`) absorbed the `History × Tempo` sealed suite cleanly.
- **Thermal, Power & Watchdog Safety:**
  - Watchdog daemons logged **`3,263` total checks** across the 3 hosts (`1,122` observed directly on M5 Pro `watchdog.log`, `0` faults, `436/436` checkpoints verified intact on disk across 12 ancestral lineages + 8 forks = 20 individuals).
  - `x299` CPU thermal zone read `58°C` (`95.4%` free RAM) during mid-run; during active concurrent dual-GPU §5 organ training/evaluation (`gpu_telemetry` at finish), `RTX 3080 Ti` (`cuda:0`, `8,922 / 12,288 MiB`) read `71.12–71.78°C` / `325.09–331.78 W` (`350 W` cap) and `RTX 3060` (`cuda:1`, `3,941 / 12,288 MiB`) read `68.34–77.00°C` / `141.17–146.54 W` (`170 W` cap), inter-seed `nvidia-smi` checks read `62.97–63.47°C` / `44.66–61.00°C`, and post-campaign idle returned to `45.03°C / 46.12°C` (`thermal_pause_triggered=false`, threshold `80.0°C`).
  - At overnight completion, all 12 ancestral processes and all 3 watchdogs stopped cleanly (`0` lingering processes across `M5 Pro`, `x299`, and `Lenobox`).
- **Owner SSD Write-Wear Finding & RAM-First Policy (`D011`):**
  - Cohort B's `events.jsonl` (unbounded raw emission log in `so18_vivarium_rcomm`) wrote **`11,021,199,414 B` (`11.02 GB` / `10.26 GiB`)** across the 4 M5 Pro directories (`2.23–3.10 GB` per root; `11.20 GB` total Cohort B dir size), whereas Cohort A (`telemetry.jsonl` only) wrote `~5.7 MB` total (`30.1–30.9 MB` per root incl. checkpoints) and Cohort C wrote `~22.4 MB` of telemetry (`~79.5 MB` per root incl. checkpoints).
  - Following `D011`, all mid-run diagnostics and sealed tempo runs executed in memory / `/dev/shm` (`0` SSD intermediate writes), and future campaigns should make **RAM-first buffering (flush only on explicit request, clean exit, or signal handler)** the default for telemetry, event logs, and intermediate checkpoints.

---

## §7. Honest Limits, Negative Evidence & Open Questions

1. **No Gate Promotion, Consciousness Claim, or Forced Speech:** Gates remain `G1 PROVISIONAL`, `G2 SCOPED/PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`. None of these runs establish subjective experience, biological consciousness, or autonomous linguistic agency (`G5`).
2. **Unrepaired `SC12_TWO_POOL` & `BOUNDED_WMAT` Failures:** Default `two_pool_protect=true` fails at `t ~ 2.5k–3k` via reverberatory plateau, and `bounded_wmat` loses valence discrimination. `SC12_V2_SINGLE_SCALE` succeeded over 9h by disabling two-pool consolidation (`two_pool_protect=false`), leaving safe multi-timescale consolidation in `SC12` open.
3. **Cohort C Unclamped Readout Bias Drift (`128021`, `128022`):** While recurrent/packet matrices stayed bounded, unclamped `b_y2` (`85.77%` of excess squared norm), `W_xpred_2` (`11.50%`), and `b_y1` (`4.90%`) caused transient `weight_norm` excursions (`87.84` and `83.01` vs `<80` watch limit) that quiet periods did not reverse.
4. **`ORDER_REVERSED` Symmetry & LLM `dt_acc` Gap:** Orthogonal Lie-group transport with explicit `age_dt` gives near-parity under `ORDER_REVERSED` in both `so18_t4` (`0.8523` vs `0.8414`) and `so18_t5` (`0.4866` vs `0.5125`), and `TRANSPARENT_LINEAR_READOUT` (`0.9598`) substantially beats frozen LLM KV adapters (`0.5125 / 0.5045`) on low-D `dt_acc`.
5. **Dual-Clock Falsification & `R1` Sensory Attenuation:** Decoupling only the packet clock (`dual_clock`) failed to rescue `adaptive_omega` `T_HO` (`0.4198–0.4484`); only decoupling sensory integration (`alpha_fast`) from `omega[r]` resolved it (`0.9234`).
6. **Cohort B `events.jsonl` SSD Wear:** `~11.02 GB` of unthrottled per-emission JSONL writes occurred on M5 Pro before `D011` instituted RAM-first diagnostics.
7. **Verification Scope:** Separate-OS-process byte parity and sealed multi-host runs (`x299`, `M5 Pro`, `Lenobox`) were verified within this campaign; **independent third-party clean-checkout re-execution has not been performed**.
