# EXP-0012 SO-19 Handoff — Non-Executing State, Preserved Lineages & Carry-Forwards

> **NON-EXECUTING HANDOFF NOTICE:** This document is a strictly non-executing technical handoff summarizing the preserved artifacts and empirical carry-forwards from **SO-18** (`experiment/exp-0012-so18-continuum-vivarium`, Charter [Issue #82](https://github.com/olostan/SynapticContinuum/issues/82)). Parallel inquiry **#83 was withdrawn**, and **no SO-19 charter, schedule, architecture migration, or execution run is authorized** by this document. Any future SO-19 work awaits formal PI review of SO-18 and explicit owner authorization under the 2026-12-14 morphogenetic research framework ([VISION.md](../../VISION.md), [VIVARIUM.md](../../VIVARIUM.md), [RESEARCH_METHOD.md](../../RESEARCH_METHOD.md)).

- **Predecessor Campaign:** SO-18 (`experiment/exp-0012-so18-continuum-vivarium`, merged with `origin/main` `59d0304`; see [SO18_DECISION_LOG.md](SO18_DECISION_LOG.md) and [configs/so18_lifetime_registry_manifest.json](configs/so18_lifetime_registry_manifest.json)).
- **Inherited & Unchanged Gate State (Zero Gate Promotions in SO-18):**
  - `G1 PROVISIONAL`
  - `G2 SCOPED / PROVISIONAL`
  - `G3 PROVISIONAL`
  - `G4 PARTIAL`
  - `G5 OPEN`
  - `G6 NOT ASSESSED`
- **Consumed SO-18 Seed Bands (DO NOT REUSE):**
  - Discovery: `228xxx` (`228101..228104`, `228111..228114`, `228201..228208`, `228211..228218`, `228221..228228`, `228301`) — in addition to previously consumed SO-14..SO-17 bands (`224xxx..227xxx`, `124xxx..127xxx`).
  - Sealed Confirmation: `128xxx` (`128001..128004`, `128011..128014`, `128021..128024`, `128201..128216`, `128231..128246`, `128251..128254`, `128501..128504`).
- **Available Fresh Seed Bands for Future Campaigns (Verify Zero Prior Collision Before Launch):**
  - Discovery: `229xxx` or `230xxx`
  - Sealed Confirmation: `129xxx` or `130xxx`

---

## 1. Preserved Lineage Inventory (`20` Individuals, `436/436` Checkpoints Verified)

All **12 overnight ancestral lineages** and **8 counterfactual forks** completed cleanly (`state="stopped"`, `finite_ok=true`, `all_checkpoints_verified_on_disk=true`, `all_binaries_verified_on_disk=true`, `436/436` `SC18V1` checkpoints verified on disk — `Cohort A 146 [37+37+36+36] + Cohort B 146 [37+37+36+36] + Cohort C 128 [32×4] + 8 forks 16 [2×8] = 436` — `0` watchdog faults across `3,263` checks; `paused_sec = 0.0 s` across all 12 runs, so `wall_elapsed_sec == active_compute_sec`). **Local backup status:** `local host disk only; no automated off-host backup`. Refer to [configs/so18_lifetime_registry_manifest.json](configs/so18_lifetime_registry_manifest.json) for exact per-individual local directories, binary paths/SHA-256s, and non-executing `resume_cli_so19` placeholders, and to [results/so18_overnight_trajectories_summary.json](results/so18_overnight_trajectories_summary.json) for full telemetry summaries.

> [!CAUTION]
> **Preserved Originals & Non-Executing Fork-First Resume Policy:** Never resume preserved ancestral directories in-place or launch without explicit owner lease authorization. Always fork first and bind an explicit wall-clock/lease ceiling using the Go supervisor (`--lease-until-utc` in `vivarium/commands.go`; note that `configs/so18_lifetime_registry_manifest.json` prints `--lease-until` in its historical placeholder field):
> ```bash
> # NON-EXECUTING PLACEHOLDER TEMPLATE — DO NOT RUN WITHOUT OWNER LEASE:
> <VIVARIUM_BIN> fork --root <ROOT> --parent-id <ANCESTRAL_ID> --child-id <NEW_FORK_ID> --from-ckpt <FINAL_CKPT_ID> && \
>   <VIVARIUM_BIN> launch --root <ROOT> --individual-id <NEW_FORK_ID> --mode run --telemetry-interval 50000 --ckpt-interval-sec 900 \
>   --max-wall-sec <OWNER_APPROVED_SEC> --lease-until-utc <OWNER_APPROVED_UTC> # DO NOT RUN WITHOUT OWNER LEASE
> ```
> **Destructive CLI Guard & Pre-Campaign Refactor:** Post-seal Go supervisor guard [`vivarium/commands.go`](vivarium/commands.go#L283-L312) (verified by `TestLaunchRefusesDestructiveModeOnRegisteredIndividual` in `vivarium/vivarium_test.go`, `5/5` `go test` PASS) refuses non-`run`/`qualify` modes on registered individuals. However, frozen [`src/so18_vivarium_common.hpp`](src/so18_vivarium_common.hpp#L1195-L1335) (`45254f1e...`, immutable as-sealed) still calls `std::filesystem::remove_all` at `L1204`/`L1334` if invoked directly with `--individual-dir` in `--mode verify-parity` or `--mode test-recovery`; direct CLI diagnostics must target only an empty scratch directory, and scratch-isolation refactoring of `so18_vivarium_common.hpp` is required before any future campaign.

### 1.1 Cohort Summary & Host Binaries

| Cohort | Substrate (`variant`, `dtype`) | Host | Durable Root | Vivarium / Substrate Binary | Config SHA-256 |
|---|---|---|---|---|---|
| **A** (`SC12_SINGLE_SCALE_REF`) | `SC12_V2_SINGLE_SCALE` (`single_scale`, `f32`) | `x299` | `/mnt/work/so18/vivarium_data` | `/mnt/work/so18/vivarium-linux-amd64` / `/mnt/work/so18/so18_vivarium_sc12` (`770e3160...`) | `4c833901...` |
| **B** (`NATIVE_R_COMM_V2_REF`) | `NATIVE_R_COMM_V2` (`so17-t1a-v2-ref-v1`, `f32`) | `macbook64.lan` (M5 Pro) | `/Users/olostan/.local/share/synaptic-continuum/vivarium` | `.../build/vivarium` / `.../build/so18_vivarium_rcomm` (`2da08e0e...`) | `4c833901...` |
| **C** (`CONTINUOUS_PACKET_CONTINUUM_EXP`) | `CONTINUOUS_PACKET_CONTINUUM` (`so18-packet-v1`, `f64`) | `lenobox` | `/home/olostan/so18/vivarium_data` | `/home/olostan/so18/vivarium-linux-amd64` / `/home/olostan/so18/build/so18_vivarium_packet` (`cb93663f...`) | `3b13d519...` |

*(Full binary and config SHA-256 hashes are recorded in [configs/so18_lifetime_registry_manifest.json](configs/so18_lifetime_registry_manifest.json).)*

### 1.2 All 12 Overnight Ancestral Lineages (`max_wall_sec`, `finite_ok=true`)

| Individual ID | Cohort | Host | Wall (s) | Ticks | Ckpts | Final Ckpt ID | Bytes | Final Ckpt SHA-256 | Preserved Trajectory Note |
|---|---|---|---:|---:|---:|---|---:|---|---|
| `sc12_ref_128001` | A | `x299` | 32,400.0 | 79,262,437 | 37 | `ckpt_000037_t79262437` | 809,016 | `93470dbd92790ce1199fd604a1a71124257f5f7257ae6fdb706a138de1b8fd3e` | Stationary `w_norm` mean `91.11`, `quiet_rest_frac` `0.9832`, `fam +0.5152`, `rev +1.0058` |
| `sc12_ref_128002` | A | `x299` | 32,400.0 | 79,551,805 | 37 | `ckpt_000037_t79551805` | 809,016 | `56b6cee3b951e29668b48a498d5872293e44619cd46e739081f556570024b19a` | Stationary `w_norm` mean `91.13`, `quiet_rest_frac` `0.9968`, `fam +0.5702`, `rev +1.1448` |
| `sc12_ref_128003` | A | `x299` | 32,400.0 | 79,474,332 | 36 | `ckpt_000036_t79474332` | 808,993 | `194d1f6663ba21310a480736483ab445a393a9545bcffadc5447a95d562f39a8` | Stationary `w_norm` mean `91.15`, `quiet_rest_frac` `0.9910`, `fam +0.6210`, `rev +1.1210` |
| `sc12_ref_128004` | A | `x299` | 32,400.0 | 79,297,029 | 36 | `ckpt_000036_t79297029` | 808,993 | `dfe792cae07bfe39d1fb02bd2b92252ecf575d29777d98790c456fae2e0b6ad7` | Stationary `w_norm` mean `91.09`, `quiet_rest_frac` `0.9831`, `fam +0.6172`, `rev +1.0273` |
| `rcomm_ref_128011` | B | `macbook64.lan` | 32,400.0 | 163,286,315 | 37 | `ckpt_000037_t163286315` | 1,119,108 | `b2a420d64474c53ec6d6f9b72e1fc49496651fa2863a0a080495bd2467625100` | `w_dd_norm` max `58.34`, `quiet_frac` `0.4512`, `q_emit_ratio` `0.0132` (`p100`) |
| `rcomm_ref_128012` | B | `macbook64.lan` | 32,400.0 | 164,011,394 | 37 | `ckpt_000037_t164011394` | 1,119,122 | `6b0ca1882e5fa5f5918615c878964517b47985a515db4d02bd0f237548a1d543` | `w_dd_norm` max `57.87`, `quiet_frac` `0.4512`, `q_emit_ratio` `0.0336` (`p100`) |
| `rcomm_ref_128013` | B | `macbook64.lan` | 32,400.0 | 164,809,279 | 36 | `ckpt_000036_t164809279` | 1,119,094 | `56b6403fed5c5b9f5327267b5c5285e9c9e19f5737028ec57842122ca877ff9d` | `w_dd_norm` max `59.63`, `quiet_frac` `0.4512`, `q_emit_ratio` `0.0491` (`p100`) |
| `rcomm_ref_128014` | B | `macbook64.lan` | 32,400.0 | 163,688,330 | 36 | `ckpt_000036_t163688330` | 1,119,077 | `468c146aa9bd503ced6f564143a3ba3d93c7396434f7e7774ff8e6b873a0cda6` | `w_dd_norm` max `58.94`, `quiet_frac` `0.4512`, `q_emit_ratio` `0.0652` (`p100`) |
| `packet_exp_128021` | C | `lenobox` | 28,800.0 | 333,638,718 | 32 | `ckpt_000032_t333638718` | 2,361,820 | `a93f76487ed7c728b53b38d950a167317fc50e71117867a2ba8202783df85115` | **Divergent preserved:** `w_norm` max `87.84` (final `79.78`); `online 0.7716`, `rev 0.8482`, `post_sil 0.7385` |
| `packet_exp_128022` | C | `lenobox` | 28,800.0 | 333,864,537 | 32 | `ckpt_000032_t333864537` | 2,359,046 | `625cd329a0d4340c34f55e342f1231308c543411fe60e945414f5cd1f57b8e69` | **Divergent preserved:** `w_norm` max `83.01` (final `75.04`); `online 0.7770`, `rev 0.8488`, `post_sil 0.7473` |
| `packet_exp_128023` | C | `lenobox` | 28,800.0 | 333,229,528 | 32 | `ckpt_000032_t333229528` | 2,365,548 | `29b2fda55b7a8d75171adba65cfa276317d5d6e3bdda65c8952390d9c103a4b3` | `w_norm` max `73.67` (final `69.06`); `online 0.8057`, `rev 0.8634`, `post_sil 0.7739` |
| `packet_exp_128024` | C | `lenobox` | 28,800.0 | 333,386,714 | 32 | `ckpt_000032_t333386714` | 2,363,294 | `937e635518a0eed1340a155ba41a27d5f4d2f8cb408231af85a1ef2a0385ca45` | `w_norm` max `72.34` (final `69.66`); `online 0.7770`, `rev 0.8456`, `post_sil 0.7470` |

### 1.3 All 8 Counterfactual Forks (`max_ticks`, `finite_ok=true`)

| Fork ID | Cohort | Parent ID (`parent_ckpt_id`) | Host | Ticks | Ckpts | Final Ckpt ID | Bytes | Final Ckpt SHA-256 |
|---|---|---|---|---:|---:|---|---:|---|
| `sc12_fork_128001_ctrl` | A | `sc12_ref_128001` (`ckpt_000004_t6713344`) | `x299` | 6,813,344 | 2 | `ckpt_000005_t6813344` | 809,016 | `7158a36da204d13396845c8c4e5f63e0cf2d1a1abb276bf0f42fbd7fe846dd48` |
| `sc12_fork_128001_steer` | A | `sc12_ref_128001` (`ckpt_000004_t6713344`) | `x299` | 6,813,344 | 2 | `ckpt_000005_t6813344` | 809,041 | `c542d4b7ad7995a2016252a885f4ab1a1a5eadc16b544224954734243f85644d` |
| `sc12_fork_128002_ctrl` | A | `sc12_ref_128002` (`ckpt_000004_t6756928`) | `x299` | 6,856,928 | 2 | `ckpt_000005_t6856928` | 809,016 | `3fb9491bf9c9f5387fd63ca10cded3d32b36030b34e7bad150da3ee79c8c4c98` |
| `sc12_fork_128002_steer` | A | `sc12_ref_128002` (`ckpt_000004_t6756928`) | `x299` | 6,856,928 | 2 | `ckpt_000005_t6856928` | 809,044 | `ee2f08b603c87763ed472f760a07ab7310defc680d14759f23cf5960edbb9b2b` |
| `rcomm_fork_128011_ctrl` | B | `rcomm_ref_128011` (`ckpt_000004_t12854336`) | `macbook64.lan` | 12,954,336 | 2 | `ckpt_000005_t12954336` | 1,119,118 | `95a158a1d9a07a470fa3fa334c926f0589f53cf58303543b876a7a0a538448a5` |
| `rcomm_fork_128011_steer` | B | `rcomm_ref_128011` (`ckpt_000004_t12854336`) | `macbook64.lan` | 12,954,336 | 2 | `ckpt_000005_t12954336` | 1,119,149 | `54e36294c7f3a0717f21715ea0b38db582e99599ad429cf8b97c1159af68442e` |
| `rcomm_fork_128012_ctrl` | B | `rcomm_ref_128012` (`ckpt_000004_t12923392`) | `macbook64.lan` | 13,023,392 | 2 | `ckpt_000005_t12923392` | 1,119,117 | `9e7edf0fb967e9a51611d8633167d38a73fd77bf9d3601d738a62ec52ef41201` |
| `rcomm_fork_128012_steer` | B | `rcomm_ref_128012` (`ckpt_000004_t12923392`) | `macbook64.lan` | 13,023,392 | 2 | `ckpt_000005_t12923392` | 1,119,143 | `e6bd8a14ffaa48e9f3fbae7b3151eb02fa9d0d1c5bb7059cf2c59d32e632cb46` |

*(Note: `rcomm_fork_128012_ctrl` and `rcomm_fork_128012_steer` final checkpoint IDs in the manifest are `ckpt_000005_t13023392`; verify exact filenames and fork-first placeholder strings in [configs/so18_lifetime_registry_manifest.json](configs/so18_lifetime_registry_manifest.json).)*

### 1.4 Actual Silence Schedules & Longest Consecutive No-Input Intervals
- **Cohort A (`src/so18_vivarium_sc12.cpp` `L213–364`):** 5-regime `2,400`-tick cycle (`600` familiar, `500` `quiet_consolidation`, `600` reversal, `500` novel, `200` probe); longest consecutive no-input interval = **`488` ticks** (`quiet_consolidation` `regime_tick` `12..499`). Mid-run `INTACT` vs `FROZEN` probes (`n=2`) support continued plasticity in a designed bounded regime (`row-norm caps` + `0.992` quiet decay), not proof of learned homeostasis.
- **Cohort B (`src/so18_vivarium_rcomm.cpp` `L217–396`):** 4-regime `2,200`-tick cycle (`700` familiar, `500` `quiet_incubation`, `600` surprise, `400` novel); longest consecutive no-input interval = **`300` ticks** inside `quiet_incubation` (`300–303` ticks including trailing gap from Regime 0). Early vs late probes show preserved sensory response and surprise burst alongside designed habituation/aversion pathways (`QUIET_ONLY = 0` both early and late), not proof of an acquired selective habituation mechanism.
- **Cohort C (`src/so18_vivarium_packet.cpp` `L443–631`):** 4-regime cycle (`1,200`-tick active regimes alternating with silent consolidation); longest consecutive no-input (`is_silent`) interval = **`101–281` ticks** (capped at **`281` ticks** in nominal unsteered mode; `181–301` under `quiet_boost`).

---

## 2. Key Engineering & Scientific Carry-Forwards (Observations Only — Not an SO-19 Charter)

1. **Owner RAM-First SSD Wear Policy & Bounded Buffer Requirement (`SO18_DECISION_LOG.md#D011`):**
   - Over the 9.0-hour overnight run, Cohort B (`rcomm_ref_128011..128014` on M5 Pro) wrote `11,021,199,414` bytes (`~11.02 GB` / `10.26 GiB`) to `events.jsonl` alone (`11,202,932,737` bytes / `~11.20 GB` total across Cohort B local directories in [results/so18_overnight_trajectories_summary.json](results/so18_overnight_trajectories_summary.json)).
   - **Operational requirement for future work:** Keep telemetry and event logs in **bounded** RAM buffers (e.g., fixed-size ring buffers) by default (flushing only on explicit request or clean stop), while **retaining periodic durable atomic checkpoints** because signal handlers cannot guarantee crash recovery on power loss or `SIGKILL`.
2. **Cohort C Unclamped Bias/Predictor Drift (`results/so18_mid_cohort_c_divergence.json`):**
   - Mid-trajectory forensic comparison (`packet_exp_128021` vs `packet_exp_128023` at `t ~ 152M` ticks, `total_frob_sq_diff = 1,099.77`) provided an **exact squared-norm attribution** (not causal proof of random-walk performance or self-regulation) identifying the drivers of `packet_exp_128021`'s (`max 87.84`, final `79.78`) and `128022`'s (`max 83.01`, final `75.04`) transient `weight_norm` excursions:
     - `b_y2` (unclamped, zero-decay 16-D readout output bias): **`85.77%`** (`+943.29`) of excess squared Frobenius norm.
     - `W_xpred_2` (unclamped, zero-decay Hub `R2` LMS predictor): **`11.50%`** (`+126.46`).
     - `b_y1` (unclamped, zero-decay 72-D readout hidden bias): **`4.90%`** (`+53.90`).
   - Meanwhile, all recurrent and packet-transport matrices (`W_rec`, `W_ss`, `W_fast`, `W_slow`) remained tightly bounded, and `REVERSAL_FREEZE` (freezing environmental contingency, not plasticity) showed plasticity remained live (`0.7981`). Both `128021` and `128022` are preserved intact alongside `128023`/`128024` for root-cause and homeostatic-regularization studies.
3. **Unresolved Carry-Forward — Silent Developmental Yield (`PostSil` / `post_sil_acc_ema`):**
   - Post-silence accuracy metrics across Cohort C (`post_sil_acc_ema = 0.7385–0.7739`) and Track 4 (`PostSil = 0.8559 / 0.7199 / 0.5844`) measure **retention and resumption across silence**, NOT causal evidence that silent computation improves new learning over matched pause/elapsed controls. **Testing whether silent periods yield genuine developmental improvement over matched controls remains open and unresolved for future investigation.**
4. **`History × Adaptive Tempo` Integration & Resource/Schedule Boundaries (`results/so18_t4_tempo_sealed_12823x.json`):**
   - Under externally scheduled synthetic stages, observed consequences, and explicit evaluator freeze blocks, decoupling sensory integration (`alpha_fast = base_leak`, independent of `omega_r`) from adaptive regional tempo (`adaptive_omega_decoupled_sens`) passed `3/3` sealed hypotheses at `n=16` (`128231..128246`: `T_HO = 0.9234` vs `0.4245` `adaptive_omega` / `0.4198` `dual_clock`, `S_HO = 0.8445` matching `fixed 0.8430`, `Om_active/silent = 0.6124/0.5689`, `TrSel = 3.9771x`, `PostSil_S = 0.8305`, `Rev>3 = 0.7670`) and `T=500k` (`128251..128254`: `4/4` `finite_ok`, `weight_norm_max <= 51.22`, `online_acc_ema = 0.8165`, `rev_acc_ema = 0.8612` across 22 reversals). Note that `state_bytes()` accounts for dynamic state separately from parameter counts (excluding peak runtime allocation/compute), and `omega` is a computational tempo proxy rather than measured energy or physical speed.
   - This candidate mechanism is qualified for future multi-hour vivarium evaluation if explicitly authorized.
5. **§5 Confounded Timing Scope & Deferred Causal Native-Only Exporter (`results/so18_t5_organ_sealed_1285xx.json`):**
   - In `src/so18_t4_continuous_history.cpp` (`export_trajectories_jsonl`, `L2565–2747`), host `tick_hooks` select samples by true event stage (`post-step_tick`), Stage 2 selects the youngest valid hub slot (`min age_phys`) without proving trajectory identity, and Stage 3 (`L2667–2677`) injects `b.slots[3].age_dt = static_cast<double>(ev.dt)` while `current_snapshot` has `age_dt = 0.0`. Thus the §5 timing / `EQUAL_SLOT_CURRENT_SNAPSHOT` comparison is **confounded by explicit world `ev.dt`**, and §5 is scoped strictly as **supervised offline event-aligned history decoding with explicit true elapsed duration** (where `TRANSPARENT_LINEAR_READOUT` receives the exact same `age_dt/10` and beats both trained offline LLM KV adapters). **Implementing a clean causal native-only exporter (free of `ev.dt` injection) and testing live organ attachment are deferred to future work.**
6. **Alignment with Revised 2026-12-14 `main` (`VISION.md`, `VIVARIUM.md`, `RESEARCH_METHOD.md`):**
   - On 2026-12-14, `origin/main` reframed SynapticContinuum around goal-directed solution discovery, morphogenetic/heterogeneous laws, and contextual consolidation, and **withdrew parallel issue #83**.
   - **No SO-19 charter or execution run is authorized here.** Next steps await PI review of SO-18 and explicit owner authorization.
