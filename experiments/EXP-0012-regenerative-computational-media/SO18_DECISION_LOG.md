# EXP-0012 SO-18 Decision Log (Rolling Decision DAG)

- **Campaign:** SO-18 — Continuum Vivarium: Persistent Developmental Lifetimes & Scientifically Safe Integration
- **Charter:** GitHub Issue [#82](https://github.com/olostan/SynapticContinuum/issues/82)
- **Base Verified `main`:** `f1e38e6610a5c5222b5bfb9937d1baab28d6f393`
- **Branch:** `experiment/exp-0012-so18-continuum-vivarium`
- **Launch Timestamp:** `2026-12-14T03:32:06-08:00` (PST)
- **Operating Envelope:** 12–16 hours (`15:32–19:32 PST`); hard stop `2026-12-14T19:32:00-08:00`; closeout/verification window reserved from `<= 18:00 PST`.
- **Fresh Seed Bands (verified collision-free across SO-14..SO-17):**
  - Discovery: `228xxx` / `229xxx`
  - Sealed Confirmation: `128xxx` / `129xxx`
- **Inherited Gate State (zero premature promotions):** `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`.

---

## Decision DAG

### D001 — Phase 0 Fleet & Inheritance Audit Synthesis (`2026-12-14 03:36 PST`)
- **Parent Evidence:** Fleet Health Packet (M5 Pro, x299, Lenobox, Gamian); Candidate Substrate Compatibility Map (SO-09..SO-17 source audit); SO-17 raw `.jsonl` SHA-256 verification.
- **Alternatives Considered:**
  1. Treat `SO-17 Track 4` (`PACKET_CARRIED`) directly as the overnight reference organism. *Rejected:* episodic (`reset_stream_state()` per episode), host `PathState` routing, `6/35` 2-slot FIFO reversal bug, supervised BPTT.
  2. Build a single brand-new "unified" substrate combining all SO-12..SO-17 mechanisms before launching lifetimes. *Rejected:* violates §3 nonlinear safety discipline and risks spending half the campaign on unverified integration.
  3. Select two genuinely distinct, already-continuous C++20 substrates as preserved reference lineages (`ReciprocalContinuum` from SO-12 and `ExpressiveContinuumV2` from SO-17 T1A), wrap them in a minimal architecture-independent vivarium contract, qualify them at long horizons (`T=60k -> 500k+`), and launch parallel overnight cohorts early while developing a clean reset-free continuous activation-carried history substrate (`SO18_CONTINUOUS_PACKET`) in parallel. **SELECTED.**
- **Rationale:** Preserves architectural diversity (heterogeneous-timescale reciprocal E/I sheets + STC vs factorized `R_comm` + efference consequence prediction), respects nonlinear sensitivity by leaving reference laws untouched, closes SO-12's same-process partial-diff and SO-17's CLI/parity gaps, and guarantees early start of actual 8+ hour wall-clock native trajectories.
- **Resource Lease:** M5 Pro (`<= 8` CPU cores for native cohorts + dev), x299 (`<= 12` CPU cores initially; cold garage `28°C` CPU / `26.6°C` GPUs; `llama-server.service` left intact until GPU organ stage), Lenobox (hold until DevCadence CI `make race` clears), Gamian (unallocated unless needed).
- **Stopping Criterion:** Phase 1 runtime + parity + recovery tests pass before launching overnight cohorts; any reference substrate failing long-horizon (`T >= 500k`) qualification is diagnosed rather than silently reset.

### D002 — Minimal Architecture-Independent Vivarium Contract (`2026-12-14 03:38 PST`)
- **Parent Evidence:** Charter §2, `ideas/persistent-lifetimes-and-scientifically-safe-integration.md`.
- **Alternatives Considered:**
  1. HTTP/DB service or multi-node orchestration daemon. *Rejected:* unnecessary complexity, higher observer/scheduling risk, violates §2 minimalism.
  2. File-backed atomic command queue + atomic `write+fsync+rename` binary checkpoints + sparse JSONL telemetry + lightweight stdlib Python supervisor CLI (`vivarium_ctl.py`) + deterministic `watchdog.py`. **SELECTED.**
- **Rationale:** Zero external dependencies, native C++20 processes run completely independently if controller/Neon disconnects, easy cross-host SSH invocation (M5 Pro, x299, Lenobox), trivial to verify instrumentation on/off and checkpointing on/off neutrality (`0.0` diff), and atomic crash-safe checkpoint publication with SHA-256 verification.
- **Stopping Criterion:** Pass all 6 lifecycle & recovery tests (OS-process full-byte parity, instrumentation on/off neutrality, checkpointing on/off neutrality, kill/restart, corrupt/partial checkpoint rejection, idempotent/stale command & version rejection) on disposable copies before launching overnight cohorts.

### D003 — Go Supervisor Switch & Phase 1 Qualification Findings (`2026-12-14 03:49 PST`)
- **Parent Evidence:** Owner directive (avoid Python runtime fragility across 3.11/3.12/3.14 fleet); Worker A Go `vivarium` build (`go test` PASS, `darwin/arm64` + `linux/amd64` static ELF); Worker B C++20 parity/recovery/60k qualification packet.
- **Key Findings:**
  1. **Go Supervisor & C++20 Wrappers Verified:** Both `so18_vivarium_sc12` and `so18_vivarium_rcomm` passed 100% full-state separate-OS-process byte/SHA-256 parity (`0.0` diff across 2-hop and 3-hop restores), observer neutrality (`--no-telemetry` and `--no-ckpt` `0.0` diff), and 13/13 recovery/command assertions, plus E2E `build/vivarium` lifecycle.
  2. **Negative Qualification Discovery (`SC12_RECIPROCAL_CONTINUUM` default `two_pool_protect=true`):** At `T=60,000` continuous mixed exposure, monotonic `w_dd_plast -> w_dd_mat` consolidation without `W_mat` decay locks `R_deep` into a persistent reverberatory plateau around `t ~ 2,500–3,000` (`quiet_frac=0.0067`, `last_fam_val_gap=2e-6`). Verified present in original `so12_e1_reciprocal_life --mode long50k`. **Decision:** Do NOT silently patch `sc12_reciprocal_continuum.hpp`; reject unmodified `SC12_TWO_POOL` from 8h overnight cohort, preserve as negative nonlinear-compatibility evidence, and test a versioned homeostatic `SC12_SINGLE_SCALE` / bounded-`W_mat` fork separately.
  3. **Promising Reference (`ExpressiveContinuumV2` / `so18_vivarium_rcomm`):** Healthy at `T=60,000` (`5,508.8 ticks/s` on 1 M5 Pro core, `finite_ok=true`, `45.0%` quiet, `1,794` emits = `1,432` sens + `362` quiet, bounded norms).
- **Next Actions:**
  - Qualify `so18_vivarium_rcomm` (and a versioned `SC12_v2` with bounded `W_mat` row-norm homeostasis) at `T = 500,000` ticks across `n=4` independent discovery roots (`228101..228104`), checking embedded learning/retention/reversal competence + quiet recovery before launching the 8+ hour overnight cohorts on M5 Pro and x299.
  - Launch parallel high-priority §4 investigation: build clean, reset-free, path-ID-free `so18_t4_continuous_history.cpp` (`ContinuousPacketContinuum`) with `K=4` content-addressed/salience-gated hub slots (`>=3` concurrent unequal-dwell paths), local online predictive/eligibility updates, and equal-budget controls (`NODE_LOCAL_MATCHED`, `HISTORY_DISABLED`, `HISTORY_SHUFFLED`, `ORDER_REVERSED`, `TIME_ONLY`, `GRU_MATCHED`).

### D004 — Long-Horizon Qualification Results & Launch of 9-Hour Overnight Reference Cohorts (`2026-12-14 03:56 PST`)
- **Parent Evidence:** Qualification & Fleet Deployment Packet (`T=500k` `n=4` `so18_vivarium_rcomm` `228101..228104`; `T=200k` `n=4` `SC12_v2` variant factorial `228111..228114`; `x299` `g++ 15.2` compile + `verify-parity` PASS; `lenobox` CI cleared).
- **Key Qualification Findings:**
  1. **`SC12_v2` Nonlinear Compatibility Matrix (`T=200k`, `n=4`):**
     - `default` (`two_pool_protect=true`): **FAIL 4/4** — reverberatory plateau (`d_mean_act=0.41–0.57`, `quiet_rest_frac=0.000`, `fam_val_gap/rev_val_gap ≈ 0`).
     - `bounded_wmat` (`two_pool_protect=true` + `w_dd_mat` cap `0.35f`): **PARTIAL/FAIL 4/4** — cures plateau (`quiet_rest_frac=0.63–1.00`), but monotonic consolidation in `w_in/w_sd/w_ds` still smears `R_deep` (`fam_val_gap/rev_val_gap <= 0`).
     - `single_scale` (`two_pool_protect=false`): **PASS 4/4** — stationary `weight_norm` (`~90.7`), clean quiet rest (`quiet_rest_frac=0.91–0.95`), strong `fam_val_gap` (`+0.514..+0.747`) and `rev_val_gap` (`+0.823..+1.239`).
  2. **`so18_vivarium_rcomm` (`NATIVE_R_COMM_V2`, `T=500k`, `n=4`):** **PASS 4/4** — finite, bounded norms, `quiet_frac ~ 0.451`, declining `quiet_emit_ratio` (`0.094–0.257 -> 0.042–0.123`). Open longitudinal watch item: slow upward `W_dd` norm drift (`27–32 -> 36–40` over 500k ticks) — will be tracked over 9h.
- **Decision:** Prospectively commit Phase 1 infrastructure + `configs/so18_overnight_cohorts_spec.json`, then immediately launch two parallel 9.0-hour (`32,400 s`) independent reference cohorts (lease hard stop `2026-12-14T16:30:00-08:00`, deterministic Go `watchdog` active on both hosts):
  - **Cohort A (`SC12_SINGLE_SCALE_REF`):** `4` independent roots (`128001..128004`) on `x299` (`/mnt/work/so18/vivarium_data`, 4 CPU cores of 24t, `ckpt_interval=900s`, `telemetry_interval=50000`).
  - **Cohort B (`NATIVE_R_COMM_V2_REF`):** `4` independent roots (`128011..128014`) on `M5 Pro` (`~/.local/share/synaptic-continuum/vivarium`, 4 CPU cores of 18c, `ckpt_interval=900s`, `telemetry_interval=50000`).
- **Stopping Criterion:** Safe checkpoint-and-stop at `max-wall-sec=32400` (~13:00 PST) or immediately by `watchdog` on any `finite_ok=false`, seizure/dead fault, or thermal/RAM threshold breach. Zero automatic restarts of faulted lineages.

### D005 — §4 Track 4 Discovery, Independent Adversarial Audit & Pre-Freeze Fixes (`2026-12-14 04:10 PST`)
- **Parent Evidence:** Track 4 `n=8` discovery (`228201..228208`, `results/so18_t4_discovery_2282xx.json`); Independent Adversarial Audit by separate Hydrogen worker (`Worker D`).
- **Key Discovery Findings:**
  - `PACKET_CARRIED` closed all 5 SO-17 T4 caveats (reset-free, no `path_id`, `K=4` content-addressed hub slots, local online eligibility, `0.000000e+00` full-byte OS-process parity) and achieved `S_HO=0.8195`, `T_HO=0.8875`, `Rev>3=0.8143`, `3W_HO=0.5878`, `TrFlip=1.0000` vs `Sham=0.2437` (`4.19x`), `PostSil=0.8281/0.6857/0.5413`.
  - **History × Adaptive Tempo Negative Boundary:** `adaptive_omega` degraded `T_HO` (`0.8875 -> 0.3146`, `-57.3 pp`) because stimulus-driven `omega[2]` warped experiential `age_dt` relative to physical `dt_bin`.
- **Independent Adversarial Audit Verdict (`DO NOT FREEZE YET`):**
  - Confirmed **PASS** on zero `path_id`/oracle leakage, genuine post-silence decay (`~10^-46`), strict `h_local` lock in transplant, and 100% checkpoint field coverage.
  - Caught **5 critical baseline/hygiene bugs** requiring repair before confirmation freeze: (1) missing `r == 1` branch in `NODE_LOCAL_MATCHED` `transfer_loc_elig` (zero gradient to `W_sh[0]`) + 24D->34D aliasing; (2) handicapped `GRU_MATCHED` (diagonal e-prop, frozen biases, extra `t_r4` silent tick); (3) `9.7 KB` under-count in `PACKET_CARRIED::state_bytes()`; (4) frozen `F` weights in `TIME_ONLY`/`ORDER_REVERSED`; (5) orphan-slot risk (`15` quiet ticks in `adaptive_omega`) and non-PID temp ckpt paths.
- **Decision:** Hold confirmation freeze; direct Worker E to apply all 5 audit fixes, add a strong **`GRU_TBPTT_MATCHED` (`W=12`)** online recurrent comparator, and test **`adaptive_omega_dual_clock`** (decoupled physical vs experiential packet clock) on discovery `228211..228218`. Concurrently stage `x299` dual-GPU (`Qwen3-4B` `cuda:0` + `SmolLM2-1.7B` `cuda:1`) for §5 Temporal Organ Attention probes.

### D006 — Hardened Track 4 Discovery (`228211..228218`), `History × Tempo` Root Cause & Three-Host Expansion (`2026-12-14 04:31 PST`)
- **Parent Evidence:** `results/so18_t4_v2_discovery_22821x.json` (`n=8`, all 5 adversarial audit fixes applied, 7-way `0.000000e+00` full-byte OS-process parity).
- **Key Findings:**
  1. **Strong Recurrent & Node-Local Parity:** `GRU_TBPTT_MATCHED` (`W=12`, `75,168` params, `494.0 KB` > `484.4 KB`) reached `S_seen=0.413 / S_HO=0.110`; fixed `NODE_LOCAL_MATCHED` (`78,400` params, `495.3 KB`) reached `S_seen=0.366 / S_HO=0.148`. `PACKET_CARRIED` (`66,376` params, `484.4 KB`) still led by `+70.3 pp` `S_HO` (`0.851`), `+88.3 pp` `T_HO` (`0.939`), `+61.1 pp` `2W_HO` (`0.722`), `+66.5 pp` `Rev>3` (`0.811`), `+45.7 pp` `3W_HO` (`0.555`), `PostSil=0.84/0.68/0.53`, and `TrSel=4.34x`.
  2. **`ORDER_REVERSED` Transpose Symmetry:** Unfreezing `apply_F` + `W_ss^T` Jacobian brought `ORDER_REVERSED` to parity (`0.861` vs `0.851`), showing the earlier drop was a frozen-`F` artifact while `HISTORY_SHUFFLED` (`0.049`) and `TIME_ONLY` (`0.066`) stay at chance.
  3. **Falsified Dual-Clock Hypothesis & True `History × Tempo` Root Cause:** `adaptive_omega_dual_clock` gave modest `S_HO/2W/3W` gains (`+2.2/+1.6/+1.8 pp`) but did NOT restore `T_HO` (`0.455` vs `0.460`). Diagnostic factor probing proved `th(dt)` was already `1.000`; the real culprit is nonlinear regional integration attenuation (`alpha_fast = base_leak * omega[1]`, `omega ~ 0.61`) collapsing `R1` mode separation (`cos(m0, m1) -> 0.999`, `th(m): 1.000 -> 0.43..0.66`).
- **Decision:**
  1. Prospectively freeze and run `n=16` sealed confirmation (`128201..128216`) of `so18_t4_continuous_history.cpp` on `Lenobox`, while exporting real multi-slot trajectories (`128501..128504`) to `x299` for §5 Temporal Organ Attention (`Qwen3-4B` + `SmolLM2-1.7B`).
  2. Wrap `ContinuousPacketContinuum` (`PACKET_CARRIED`) into `src/so18_vivarium_packet.cpp` (`VIVARIUM_CONTRACT.md` v1.0) and qualify for an 8.0-hour Cohort C (`packet_exp_128021..128024`) on `Lenobox`, giving 3 distinct continuous substrates developing overnight across 3 hosts.

### D007 — Track 4 Sealed Confirmation (`4/4 PASS`), Cohort C Launch & §5 Temporal Organ Attention (`2026-12-14 04:42 PST`)
- **Parent Evidence:** `results/so18_t4_sealed_1282xx.json` (prospective commit `cd4fa54ab4861600574656ad161d665c850fcaff`, `n=16` `Lenobox`, `128201..128216`); Cohort C `so18_vivarium_packet` qualification (`228301`, `100k` ticks on M5 Pro + Lenobox, `all_pass=true`); `x299` dual-GPU smoke test.
- **Sealed Track 4 Confirmation (`n=16`):**
  - `H-T4.1` **PASS:** `PACKET_CARRIED` (`66,376` params, `496,008 B`) beat `GRU_TBPTT_MATCHED` (`75,168` params, `505,904 B`) & `NODE_LOCAL_MATCHED` (`78,400` params, `507,192 B`) by `+0.745/+0.672` `S_HO` (`0.8414 ± 0.0245`), `+0.663/+0.611` `2W_HO` (`0.7486 ± 0.0271`), `+0.754/+0.688` `Rev>3` (`0.8033 ± 0.0278`), `+0.519/+0.492` `3W_HO` (`0.6070 ± 0.0365`), `T_HO=0.9589 ± 0.0419`.
  - `H-T4.2` **PASS:** Causal `p_pkt` transplant `TrFlipB=1.0000` vs `Sham=0.2375` (`TrSel=4.2943 ± 0.3406x`).
  - `H-T4.3` **PASS:** Post-silence retention `0.8559 / 0.7199 / 0.5844` (`S/2W/3W`) vs `SHUFFLED` (`0.078/0.078/0.074`) & `TIME_ONLY` (`0.078/0.072/0.070`).
  - `H-T4.4` **PASS (Honest Boundary):** `ORDER_REVERSED` (`0.8523`) confirms Lie-group transpose symmetry; `adaptive_omega_dual_clock` improves `S_HO/2W/3W` slightly while `T_HO=0.4484 < 0.60` confirms `R1` `alpha_fast` attenuation.
- **Decisions (3 Parallel Workstreams):**
  1. **Cohort C (`CONTINUOUS_PACKET_CONTINUUM`):** Prospectively commit `so18_vivarium_packet.cpp` + `configs/so18_cohort_c_spec.json` and launch `4` independent 8.0-hour continuous roots (`packet_exp_128021..128024`) + Go `watchdog` on `Lenobox` (`lease_until 16:30 PST`). Now 3 distinct continuous substrates are developing overnight across 3 hosts (`x299`, `M5 Pro`, `Lenobox`).
  2. **§5 Temporal Organ Attention (`128501..128504`, `x299` Dual-GPU):** Prospectively freeze `configs/so18_t5_organ_confirmation_spec.json` and run `so18_t5_temporal_organ_attention.py --both-x299 --batch-size 8 --epochs 10` on real exported native trajectories (`Qwen3-4B` `cuda:0` + `SmolLM2-1.7B-Instruct` `cuda:1`, `OMP_NUM_THREADS=2`).
  3. **Live Developing-Individual Fork, Counterfactual Steering & Cross-Host Restore:** Fork developed Cohort A & B individuals (`t ~ 10M+` ticks) without disturbing parents, verify OS-process restore parity, run paired counterfactual `steer_env` forks, and measure cross-host (`x299 -> Lenobox` vs `x299 -> M5 Pro`) restore tolerance.

### D008 — Live Forking/Cross-Host Restore, §5 Sealed Temporal Organ Attention & Surgical `History × Tempo` Probe (`2026-12-14 05:00 PST`)
- **Parent Evidence:** `results/so18_live_fork_steering.json` (live non-disruptive forks at `t=6.7M–12.9M` ticks, `0.0` byte-exact OS-process parity, paired counterfactual steering, `x299 -> Lenobox` bit-exact vs `x299 -> M5 Pro` `2.45e-6` cross-arch tolerance); `results/so18_t5_organ_sealed_1285xx.json` (`n=4` concurrent `x299` dual-GPU `Qwen3-4B` + `SmolLM2-1.7B-Instruct`, zero faults, Cohort A undisturbed at `8.8M` ticks).
- **§5 Sealed Temporal Organ Attention Verdicts (`128501..128504`):**
  - `H-T5.1` **PASS:** `HISTORY_MULTISLOT_KV` beat `EQUAL_SLOT_CURRENT_SNAPSHOT` (`+46.3 pp` joint / `+79.3 pp` `u_acc` on `Qwen3-4B`; `+47.3 pp` joint / `+77.5 pp` `u_acc` on `SmolLM2-1.7B`), `HISTORY_SHUFFLED` (`+35.5 pp` / `+33.2 pp` joint), and `DECODER_ONLY` (`+51.3 pp` / `+50.5 pp` joint).
  - `H-T5.2` **PASS:** Cross-family replaceable organ swap (`Qwen3-4B` ↔ `SmolLM2-1.7B`) succeeded on identical frozen native trajectories without modifying native state.
  - `H-T5.3` **CONFIRMED_HONEST_COMPARATOR:** `TRANSPARENT_LINEAR_READOUT` (`0.9598 ± 0.0280` joint) outperformed both LLM K/V prefix adapters on `dt_acc` (`0.960` vs `0.518–0.616`), showing LLM K/V prefix conditioning is history-selective and swappable without claiming superiority over direct linear probing on low-D slots.
- **Next Surgical Probe (`228221..228228`):** Test whether decoupling `R1` sensory integration (`alpha_fast = base_leak` independent of `omega[1]`, while recurrent/packet clock remains governed by `omega[r]`) cures the `History × Adaptive Tempo` `T_HO` collapse (`0.448` -> `0.85+`) diagnosed in `D006`. Then enter low-quota autonomous overnight cruise (deterministic Go `watchdog` monitoring only; scheduled mid-run check at `~08:30 PST` and completion/closeout at `~13:15 PST`).

### D009 — Surgical `History × Adaptive Tempo` Mechanistic Confirmation (`228221..228228`) & Overnight Cruise Entry (`2026-12-14 05:07 PST`)
- **Parent Evidence:** `results/so18_t4_tempo_fix_discovery_22822x.json` (`n=8`, 8/8 `0.000000e+00` full-byte OS-process parity).
- **Mechanistic Resolution:** Decoupling sensory-input integration (`alpha_fast = base_leak` when `x_nrm > 0.25`) from adaptive regional tempo `omega[r]` (`adaptive_omega_decoupled_sens`) restored `cos(m0, m1)` (`0.992–0.998 -> 0.956–0.988`, `ho(m)=1.000` on 8/8 seeds) and completely cured the `T_HO` collapse (`0.5365 / 0.5687 -> 0.9365 ± 0.1098`, matching `fixed 0.9375`), `S_HO` (`0.6406 -> 0.8453`), and `PostSil(S)` (`0.4797 -> 0.8563`), while preserving adaptive regional tempo `Om(A/S) = 0.6116 / 0.5681` and `TrSel = 4.61x`.
- **Overnight Autonomous Operation:** All 12 independent individuals (Cohort A `x299` `9.0h`, Cohort B `M5 Pro` `9.0h`, Cohort C `Lenobox` `8.0h`) are running autonomously under zero-LLM Go `watchdog` daemons (`lease_until 16:30 PST`). Entering zero-polling sleep until mid-trajectory check at `~08:37 PST` (`+3.5h`) to conserve premium quota per Charter §0.

### D010 — PI Intermediate Guidance & SSD Write-Wear Verification (`2026-12-14 07:26 PST`)
- **Parent Evidence:** Intermediate report (`07:03 PST`, 12/12 healthy across 3 hosts); PI intermediate assessment & owner SSD write-wear check.
- **Adopted Mid-Trajectory Inspection Agenda (at `~08:37 PST` wakeup, preserving all 12 running parents untouched):**
  1. **Cohort C Divergence (`packet_exp_128021` vs `128023`):** Fork both from live checkpoints; diagnose internal weight/slot/plasticity divergence with matched counterfactual & sham controls (no modifying originals or masking instability).
  2. **Cohort A & B Continuing Learning vs Saturation/Suppression (on forks):** Test whether Cohort A's stationary `weight_norm` retains active reversal/new-learning plasticity and whether Cohort B's declining `quiet_emit_ratio` (`0.26 -> 0.012`) reflects selective habituation vs progressive suppression (alongside `W_dd` drift).
  3. **`History × Adaptive Tempo` Theoretical Distinction & Sealed Confirmation (`128231..128246`):** Separate regional computational tempo from sensory integration time constants; prospectively freeze and run `n=16` sealed confirmation + longer-horizon (`T=500k`) stability fork check on `Gamian` (zero contention with active overnight hosts).
  4. **§5 Temporal Organ Clarification & All-12-Lineage Preservation:** Clearly distinguish LLM linguistic/cross-family organ role vs `TRANSPARENT_LINEAR_READOUT` and native acquisition provenance; preserve all 12 developmental lineages (including struggling `128021`) for SO-19.

### D011 — Owner SSD Write-Wear Policy (RAM-First Architecture) (`2026-12-14 07:38 PST`)
- **Owner Directive:** Minimize SSD writes aggressively across all future runs and SO-19. Keep telemetry, event logs, and intermediate state **in memory only** by default (especially on M5 Pro 64 GiB and x299 62 GiB), flushing to SSD **only on explicit request, clean campaign end, or crash/signal handler**.
- **Immediate Action:** Preserve currently running 12 overnight lineages undisturbed; for any SO-18 diagnostic/counterfactual forks run at `~08:37 PST`, run with `--no-telemetry` / `--no-ckpt` (or Linux `tmpfs` `/dev/shm`) and flush only compact summary JSONs. Carry RAM-first vivarium design as a top engineering requirement into `SO19_HANDOFF.md`.

### D012 — Mid-Trajectory PI Diagnostics & `History × Adaptive Tempo` Sealed Confirmation (`2026-12-14 08:50 PST`)
- **Parent Evidence:**
  - `results/so18_mid_cohort_c_divergence.json` (PI #1, `Lenobox` `/dev/shm`, `t ~ 152M–162M` ticks, 0 SSD writes)
  - `results/so18_mid_cohort_ab_plasticity.json` (PI #2, `x299` `/dev/shm` + `M5 Pro` RAM, `t ~ 40M` / `81M` ticks, 0 SSD writes)
  - `results/so18_t4_tempo_sealed_12823x.json` (PI #3, prospective commit `4c06da28`, `x299` `/dev/shm` `n=16` `128231..128246` + `M5 Pro` RAM `T=500k` `128251..128254`; `Gamian` offline `Host is down` documented in spec)
- **Key Findings:**
  1. **Cohort C Divergence Root Cause (`128021` vs `128023` at `152M` ticks, `7,250+` reversals):** `85.77%` of `128021`'s excess squared norm (`max 87.84`, 244 rows `>=80.0`) comes from unclamped/unregularized readout bias `b_y2`, `11.50%` from unclamped `W_xpred_2`, `4.90%` from `b_y1`. All recurrent/packet matrices stayed tightly bounded; `REVERSAL_FREEZE` lifted `128021` to `0.7981` (`||ΔW||_F=6.31`, live plasticity); `QUIET_BOOST` did not clear bias drift; `SHAM_NOISE` matched control to 5+ digits.
  2. **Cohort A Active Continuing Learning (`t ~ 39.7M`):** `INTACT_PLASTICITY` reversed `rev_val_gap` from `-1.604 -> +1.584` (`128001`) and `-0.683 -> +1.629` (`128003`) in 600 ticks (`||ΔW||_F = 6.65 / 9.01` over `+20k`) at stationary `weight_norm ~ 91.1`, while `FROZEN_PLASTICITY` failed (`-0.178 / -0.001`). Confirms active homeostatic equilibrium, not saturation.
  3. **Cohort B Selective Habituation (`t ~ 4.2M` vs `81M`):** `NORMAL_MIXED` sensory emit rate preserved (`0.0394` / `0.0609`), `NOVEL_SURPRISE_BURST` drove `4.15x` selective response (`0.1636`) clearing `m_avr_slow -> 0.0`, `QUIET_ONLY` gave `0/20,000` emits, and `W_dd` sat at `43.5%` of clamp ceiling (`6.8–7.7%` near `±1`, `||ΔW_dd||_F = 15.9–19.5`). Confirms selective habituation, not progressive suppression.
  4. **`History × Adaptive Tempo` Sealed Confirmation (`3/3 PASS`):** `adaptive_omega_decoupled_sens` confirmed `H-T4T.1` (`T_HO=0.9234 ± 0.0647` vs `0.4245` `adaptive_omega` / `0.4198` `dual_clock`; `S_HO=0.8445` matching `fixed 0.8430`; `Om=0.612/0.569`; `TrSel=3.98x`), `H-T4T.2` (`PostSil_S=0.8305`, `Rev>3=0.7670`), and `H-T4T.3` (`T=500k`, `4/4` `finite_ok`, `weight_norm_max <= 51.22`, `online_acc=0.8165`, `rev_acc=0.8612` across 22 reversals). Establishes separation between regional computational tempo `omega_r` and sensory integration time constants `tau_sens`.
- **Next Action:** Enter final zero-polling autonomous cruise until `~13:15 PST` (`+4h 25m`), after all 12 overnight lineages finish their 8.0–9.0h wall-clock trajectories (`12:45–13:00 PST`), then run final verification, safe-stop, independent audit, and PR closeout.

### D013 — Owner Closeout & Reconciliation Directive (`2026-12-14 10:41 PST`)
- **Directive:**
  1. Complete full planned overnight lifetimes (`8.0h` Cohort C, `9.0h` Cohorts A & B) with no early termination unless safety requires it.
  2. Preserve all 12 final developmental states (including weaker individuals) locally with complete indexed paths, sizes, and SHA-256 hashes.
  3. Preserve revised `main` documents (long-term vision, research methodology, Vivarium capability contract) during reconciliation without implementing them in SO-18.
  4. Do NOT prepare an executable SO-19 charter or launch additional research (parallel inquiry #83 withdrawn); await PI review and owner authorization.
  5. Enforce strict small-Git / large-local policy and audit ALL newly introduced Git blobs across the entire branch history before opening the PR, reporting exact total repository size increase.
- **Status:** Remaining in zero-polling autonomous cruise until scheduled `~13:15 PST` wakeup.

### D014 — Overnight Completion Verification, Safe-Stop & Closeout (`2026-12-14 13:19 PST`)
- **Parent Evidence:** `results/so18_overnight_trajectories_summary.json` (`44.1 KiB`), `configs/so18_lifetime_registry_manifest.json` (`25.5 KiB`).
- **Completion Summary:**
  - **12/12 overnight ancestral lineages completed cleanly** (`state="stopped"`, `exit_reason="max_wall_sec"`, `finite_ok=true` on 100% of telemetry rows):
    - Cohort A (`SC12_V2_SINGLE_SCALE`, `x299`, `9.00h`): `79.3M–79.6M` ticks/root, `36–37` ckpts/root, stationary `w_norm=91.15–91.21`, `quiet_rest_frac=0.983–0.997` mean, `fam_val_gap=+0.515..+0.621`, `rev_val_gap=+1.006..+1.145`.
    - Cohort B (`NATIVE_R_COMM_V2`, `M5 Pro`, `9.00h`): `163.3M–164.8M` ticks/root, `36–37` ckpts/root, `w_dd_norm` asymptoted `56.8–57.9` (`max <= 59.6`), `quiet_frac=0.4512`, `quiet_emit_ratio=0.013–0.065`.
    - Cohort C (`CONTINUOUS_PACKET_CONTINUUM`, `Lenobox`, `8.00h`): `333.2M–333.9M` ticks/root, `14,929–14,961` reversals/root, `32` ckpts/root, mean `online_acc=0.772–0.806`, `rev_acc=0.846–0.863`, `post_sil_acc=0.739–0.774`; honest transient `w_norm >= 80` excursions on `128021` (`max 87.84`, final `79.78`) and `128022` (`max 83.01`, final `75.04`).
  - **Integrity & Safety:** `436/436` checkpoints verified intact on disk (`20/20` final checkpoints match manifest SHA-256 & byte size), `0` watchdog faults across `3,263` checks, all 3 Go watchdogs cleanly stopped, `0` lingering processes across `M5 Pro`, `x299`, `Lenobox`, all hosts cool & idle.
- **Next Action:** Merge `origin/main` (`59d0304`) cleanly preserving all 2026-12-14 vision/methodology/Vivarium docs, write closeout deliverables, run full-branch-history Git blob audit + Final Independent Hydrogen Audit, open single PR for PI review.

### D015 — Consolidated PI Review Reconciliation (`#7715481681`) (`2026-12-14 22:15 UTC`)
- **Parent Evidence:** Consolidated PI review `#7715481681`; post-seal Go supervisor safety guard (`vivarium/commands.go` `L283–312`, `vivarium/vivarium_test.go` `TestLaunchRefusesDestructiveModeOnRegisteredIndividual`, `5/5` `go test` PASS); `configs/so18_lifetime_registry_manifest.json` (`safety_notice` + `local_backup_status`); verified source audits (`src/so18_t4_continuous_history.cpp` `L2565–2747`, `src/so18_vivarium_common.hpp` `L1204`/`L1334`, `src/so18_vivarium_{sc12,rcomm,packet}.cpp`).
- **Reconciliation Applied Across Closeout Docs (`SO18_REPORT.md`, `SO18_REPRODUCE.md`, `SO19_HANDOFF.md`, `ROADMAP.md` SO-18 addendum, `ideas/README.md` SO-18 section — zero sealed code/spec/result JSONs or `origin/main` lines altered):**
  1. **Item 1 (§5 Provenance, Timing Confound & Offline Scope):** Documented `export_trajectories_jsonl` (`L2565–2747`) stage-hook alignment, min-`age_phys` slot selection, and Stage 3 (`L2667–2677`) direct assignment `b.slots[3].age_dt = static_cast<double>(ev.dt)` (absent from `current_snapshot`), explicitly labeling the timing / `EQUAL_SLOT_CURRENT_SNAPSHOT` comparison confounded by explicit world `ev.dt`, reframing §5 strictly as supervised offline event-aligned history decoding with explicit true elapsed duration (`TRANSPARENT_LINEAR_READOUT` receives the exact same duration; separate adapters run offline with no live attachment), and deferring a clean causal native-only exporter.
  2. **Item 2 (Longitudinal Scope, Actual Silence Schedules & Qualified Causal Language):** Reported exact code-verified longest consecutive no-input intervals (Cohort A `488` ticks; Cohort B `300` ticks / `300–303` incl. trailing gap; Cohort C `101–281` ticks unsteered), qualified causal claims across Cohorts A/B/C and Track 4 (continued plasticity in a designed bounded regime vs learned homeostasis; designed habituation/aversion pathways vs acquired selective habituation; exact squared-norm attribution; `REVERSAL_FREEZE` contingency freeze; externally scheduled synthetic stages, `state_bytes()` dynamic-state scope, `omega` tempo proxy), and carried unresolved **silent developmental yield** forward in `SO19_HANDOFF.md`.
  3. **Item 3 (Destructive Tooling Safety & Fork-First Resume Policy):** Documented the post-seal Go supervisor fail-closed guard (`5/5` `go test` PASS) and direct-CLI `remove_all` hazard in frozen `src/so18_vivarium_common.hpp` (`L1204`/`L1334`), replaced all unbounded resume CLIs with explicitly non-executing, fork-first, bounded placeholders (`--max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE`), and refined the RAM-first policy to bounded ring buffers while retaining periodic durable atomic checkpoints.
  4. **Item 4 (Reproducibility, Integrity & Exact Accounting):** Replaced all absolute local filesystem URI links with repository-relative markdown links (`0` matches across all SO-18/19 markdown files), recorded exact HF snapshot revisions for both models & tokenizers (`local_files_only=True`), trajectory export byte sizes/SHA-256s, exact `436` checkpoint breakdown, `local host disk only; no automated off-host backup` status, `SC18V1` schema, `4` forked parents (`8` forks) vs `8` uninterrupted Cohort A+B parents, `--no-telemetry`/`--no-ckpt` neutrality scope, `~9h 47m` total elapsed (`32,400s`/`28,800s` active=wall, `paused_sec=0.0`), full-history `origin/main..HEAD` blob audit command, and explicit disclaimer of no independent third-party clean-checkout rerun.
