# EXP-0008 — `WP-FOLLOWUP-02` Practical 6–8h Follow-Up Plan (For PI Review)

**Status:** `PROPOSED — NOT LAUNCHED` *(Awaiting PI/Owner authorization after PR #25 corrective review)*  
**Target Host:** Apple M5 Pro (`18` cores, `64 GiB`, `W_opt = 12`, `caffeinate -i -s`)  
**Total Wall Budget:** **`7.0 hours` (`25,200 s`)** inside `<= 8.0 h` hard cap (`~278,200` worker-sec @ `W=12`, `92%` target utilization)  
**Predeclared Fair Arm Quotas (`--arm-shares 33,33,34`):**
- **`SEPRS-core`: `33%`** (`~91,800` worker-sec / `25.5` worker-hours)
- **`HPF-AE-v3`: `33%`** (`~91,800` worker-sec / `25.5` worker-hours)
- **`C³-local`: `34%`** (`~94,600` worker-sec / `26.3` worker-hours — delivering `>= 10^8`–`10^9` events per surviving root, fixing WP-01's `0.56%` under-exposure!)

---

## 1. Scheduling & Experimental Validity Guarantees (R1 + R2 Fixed in Code)

1. **Few Longer Matched Lifetimes (Not 142 Micro-Runs):** `58` primary + paired-control trajectories across `4` independent root seeds (`{101, 103, 107, 109}`, reserve `{151, 157, 163, 167, 173}`) with identical initial topology, weights/codelets, and paired `M1` timestamps/marginals (`T0.5` verified).
2. **Budget-Aware Supervisor (`exp0008_supervisor`):** Tracks realized worker-seconds per arm; schedules the arm with the largest remaining quota shortfall; performs **lawful same-state continuation** (`--resume-ckpt`, doubling `t_horizon` and `E_target`, up to `max_extensions = 3`, zero state reset, horizon-independent `t_novel = 3000.0`) on ordinary `COMPLETED_BUDGET`, and pulls predeclared FIFO reserve seeds on certified `ABSORBING_EXTINCTION`/`PROVEN_CYCLE` (`T0.9` verified).
3. **Post-Burn-In Profiling & Honest Observability:** Calibrate `E_target` from steady-state (post-burn-in) throughput rather than an 8s initial transient. Report per-class `C³-local` counters (`n_vm_cc, n_vm_pkt, n_diff_p, n_diff_s`, `recycled_count`), `HPF` `n_edges_evaluated` vs `n_executed`, `SEPRS` `max_gen_depth` & `dropped_events`, and inspect saved checkpoints with independent functional probes even without a detector trigger.
4. **Matched Dynamic-Null Detector Calibration:** Fit detector thresholds on independent paired `shuffled_M1` / `frozen` trajectories per `(substrate, N)` (strictly separate from test seeds); never use stationary synthetic AR(1) thresholds for confirmatory claims.
5. **Clean Provenance Before Launch:** Commit all code & JSON configs with `git_dirty: false` BEFORE launching `WP-FOLLOWUP-02`; verify binary & config hashes on start and resume.

---

## 2. Independent R3 Scientific Hypotheses & Predeclared Arms (No Positive-Outcome Gate)

### Arm A — `SEPRS-core` (`33%` quota, `N = 10,000, D = 16`, `20` tasks = `5` conditions × `4` paired seeds)
- **R3 Question (from `/swarm` audit):** WP-01 plasticity drove `35–46×` more impulses (`2.17–6.39B` vs `75.8M` frozen) and pushed `0.33–0.41%` edges to `w_max = 1.5`, while `W_u` stayed `O(1e-4)`. `/swarm` identified an exact code mechanism: at `w > 1.0`, `s_eff` diffusion `(1 - alpha_s) + alpha_s * w = 1.125 > 1.0` is **non-contractive**, enabling self-amplifying loop lock-in.
- **Predeclared Conditions (`t_init = 50,000`, lawful continuation up to `400,000`):**
  1. `seprs_orig_driven`: Original law (`w_max = 1.5`, `driven_M1`) — continuity control.
  2. `seprs_contractive_w1`: Contractive `s_eff` (`w_max = 1.0`, `driven_M1`) — directly falsifies or confirms non-contractive loop lock-in.
  3. `seprs_seeded_silence`: `DRIVEN_M1` on `[0, 10,000]` → `FREE_RUNNING` on `[10,000, 50,000+]` — cleanly separates sensory-entrained activity from self-sustained endogenous persistence (with `I8a` natural vs `I8b` queue-cleared interventions).
  4. `seprs_recip_mod`: Active reciprocal modulation (`eta_u = 0.1, lambda_u = 5e-4`) vs paired `clamp_mod` / `sever_mod_feedback` — tests whether active `W_u` alters local timing/association beyond global gain.
  5. `seprs_paired_nulls`: Paired `frozen_plasticity` (`driven_M1`) and `shuffled_M1` (identical timestamps, marginals, and initial graph).

### Arm B — `HPF-AE-v3` (`33%` quota, `N = 1,000` & `N = 10,000`, `18` tasks)
- **R3 Question (from `/swarm` audit):** Direct checkpoint norms confirmed `lambda_W = 0.002` collapsed `W_fro` by `60×` in `V2` (`18.97 -> 0.316`) and to `7e-43` in `V1`, leaving only sensory-adjacent edges active.
- **Track A Microscopic Local-Learning Fixture (Preflight):** `N = 4` directed chain (`0->1->2->3`, `sigma_0 = 0`, deterministic drive on `[0, 2500]` then silence `[2500, 5000]`) measuring `W_{10}, W_{21}` formation and post-silence retention across `lambda_W = 2e-3`, `1e-4`, homeostatic row-norm, `V1`, and `frozen`.
- **Predeclared Track B Conditions (`4` paired seeds at `N = 1,000` + `2` long seeds at `N = 10,000`, `t_init = 50,000`):**
  1. `hpf_v2_slow_decay`: `lambda_W = 1e-4` (`5` decay constants over `50k`).
  2. `hpf_v2_homeostatic`: Activity-coupled row-norm decay `-lambda_W * (||W_i||^2 / C_W^2) * w_old` (prevents evaporation of unvisited deep edges).
  3. `hpf_v2_orig_control`: Original `lambda_W = 2e-3` (continuity control).
  4. `hpf_paired_frozen` & `hpf_paired_shuffled`: Exact matched initial `W, V, tau_0` and `M1` timestamps.

### Arm C — `C³-local` (`34%` quota, `|V| = 64, P_max = 64`, `20` tasks = `5` conditions × `4` paired seeds)
- **R3 Question (from `/swarm` audit):** WP-01 `C³-local` got only `0.56%` budget (`9.8` w-min), `75.2%` of `n_executed` was `diff_s`, `COPY_SPLIT` (present in `~78%` of random tapes) saturated `P_max=64` with `0` mortality, and free `0.25 * prefix_match(rho, obs)` masked causal `INT <= OBS` harvest while draining `n_funded -> 0` and starving `r_cc`.
- **Predeclared Conditions (initial `E_vm_target = 5e7` VM ops / `~2e8` total SSA events, lawful continuation up to `~10^9` events):**
  1. `c3_r3_ecological`: `enable_recycling = true`, causal `INT <= OBS` lineage-attributed harvest, sharper match kernel (`match^4` excess above random, reduced `rho` baseline), `driven_M1`.
  2. `c3_r3_shuffled`: Exact paired `shuffled_M1` (tests whether motif structure changes harvest or lineage diversity).
  3. `c3_r3_pop_frozen`: Population-matched `P_init = 64`, `frozen_tape = true`, `driven_M1` (eliminates WP-01's `4×` population confound).
  4. `c3_r3_no_copysplit`: `COPY_SPLIT` disabled, bilateral `STORE_PKT` tape rewrites + `enable_recycling` only (separates built-in cloning from constructive bilateral rewrites).
  5. `c3_r3_free_running`: Unguided `free_running` interaction chemistry (`enable_recycling = true`, higher initial energy pool, no external harvest pressure).
