# SynapticContinuum V4 — Developmental Campaign 01 Report (Issue #97)

- **Branch:** `feat/v4-dev-campaign-01` (from pinned `main` `5445731`, merging PR #96 `69de66f65004fbb8497194a16f790c15b47487f7` and PR #100 governing docs `f700352`)
- **Final Tested Code SHAs:** Periodic-checkpoint thread-safety fix (see §0c below, on top of `5da8e37` / `a8c939c` incorporating `039fcd0` `DecodeStatus`, `47c730c` P0 publication + P1 attribution, `9c07f3b` TSan UAF/race fixes); prior baseline closure SHAs `02d9210b88e1320f62acae8257e4529950976899` (CPU/Metal/Go/Python) and `80cf608` (CUDA-only) preserved for historical trace.
- **Compact In-Repo Evidence:** [campaign01_evidence/](campaign01_evidence/) (`run_manifests.json`, `summary_metrics.json`, `causal_traces_sample.md`, `gpu_scale_summary.json`, ~77 KB total; zero bulky checkpoints/models/raw logs).
- **Campaign Envelope:** Initial campaign ~2.5h wall-clock (~3.4 aggregate compute-hours) + PI review closure pass (~1.8h wall-clock).
- **Status:** **READY TO MERGE** (single integrated PR #99 against `main`; **not merged**).

> **Epistemic boundary:** This campaign evaluates mechanisms, causal continuity, hardware scaling, and bounded longitudinal dynamics in Continuum V4 + Vivarium. Phase 4a (**35m**) is a **bounded result**, not a full 1–3h longitudinal qualification. It does **not** claim mature cognition, free will, subjective experience, or that external nearest-neighbor labels are literal thoughts. Concurrent thread timers (`host_prep_ms`, `publish_index_ms`, `learn_ms`, GPU timers) overlap across threads and must **not** be summed as exclusive wall-clock fractions. Rolling 1024-batch quantiles (`batch_size_p50/p95/max`, `rolling_window_batches=1024`) are distinct from `batch_size_whole_run_max`.

---

## 0. PI Review Closure Summary (`#7975247765` — All 5 Findings Addressed)

| # | PI Finding | Root Cause & Fix | Verified Evidence |
|---|---|---|---|
| **1 (P0)** | Learning stopped after `SampleStore` 8,192 saturation | **Confirmed in Phase 4a:** `learner_fits` froze at `125` (`p2_model_version=8`) at `t=1,469.7s / 2,099.7s` (`+94,518` obs / `+1,391` clean arrived with zero refits). Fixed with monotonic `SampleStore::accepted_count_` (`V4AC` tail), `--sample-store-max N`, `--freeze-learning`, occupancy-bounded `delta = clamp(n/4, 8, 128)`, atomic `last_learn_accepted_` (`V4PI` trailer), separate `learner_fits_accepted`/`rejected` (`6d12c8a`, `2280162`). | `v4_test_c01_pi_fixes` PASS; live **R1** (`sample_store_max=1024`): `r1_parent` `accepted=3,496, evictions=2,472, fits=215 (36/179)`; `r1_c_adapt` `accepted=6,233, evictions=5,209, fits=192 (111/81)`. |
| **2 (P0)** | Single global `native_regime_key_` routed multi-track batches | Replaced with bounded per-track `track_regime_key_` / `traj_regime_key_` (`regime_mu_`, `V4PI` trailer) + `TrackObsSnap::regime_key` from public `MemberRole::CONTEXT` only (unknown → `0` base slot). Moved `route_for_regime(item_rk)` inside per-frontier loop (`model_slot_idx` per item, zero GPU ABI rewrite), routed `finalize_inflight_batch` via `fb.recipes[bi].regime_key`, and round-robin fit active regimes (`6d12c8a`). | `v4_test_c01_pi_fixes` PASS (interleaved contradictory tracks, permuted arrival, same-head different-history, unknown fallback, ckpt restore); live R1/R2 `active_regime_models=8`. |
| **3 (P0)** | Restore/fork silently overwrote `--world-split` | **Confirmed:** Pre-fix Phase 4c `restore_10m` stayed on `train_dev` and is **superseded**. Added `DevWorld::apply_prospective_transition()`, `effective_split()`, `effective_num_tracks()`, `split_name()`, and explicit CLI override flags (`e2747b8`, `6d12c8a`). | `v4_test_dev_world_c01` + `v4_test_c01_pi_fixes` PASS; live **R1 (`80cf608`)**: `r1_a_no_ov` stayed `train_dev` (`transition=false`); `r1_b_froz` transitioned to `holdout_regime` (`drained=109, release_seq=14163, frozen=true, P2=0.1847 < P0=0.1865`); `r1_c_adapt` transitioned (`P2=0.2205 > P0=0.1847`). |
| **4 (P1)** | Split overlap claims & random passive action codes | Removed random non-zero `action_code` and `ACTION_CONDITIONED` from passive multi-track episodes (`apply_action()` is sole source of agent-selected actions). Added full all-role & `t1`/`t2` overlap audit in `v4_test_dev_world_c01` (`e2747b8`). | **18/18 PASS `-Werror`**: `ENTITY` strictly disjoint (`ov=0/0/0/0`); shared compositional primitives explicitly tabulated in Section 3b below. |
| **5 (P1)** | Old UI `dist/`, `specific_evidence`, refusal reasons, confounds, evidence | Rebuilt `vivarium/observatory/dist/` (`index-CkJvaE1S.js`, `vitest` 7/7, `tsc`, verified over HTTP); Go catalog `130→144`; added `EvidenceView::lookup_for_act()` + `specific_evidence_status`; added optional trailing `str_u16(reason)` on non-OK V4SO/1 `RESPONSE` frames (empty→`"unavailable"`); ran clean unconfounded R2 organ 3-way (NO law ramp); committed ~77 KB in `docs/campaign01_evidence/`. | `r2_organ_on` client refusals: `{'insufficient_corpus_relevance': 8}` (0 nulls); `r2_organ_sham`: `{'insufficient_corpus_relevance': 10, 'model_unknown': 2, 'sham_control_no_update': 30}`; `specific_evidence_status`: `unavailable_at_capture` on 114/114 R1+R2 samples (zero fabricated links). |

### Concurrency & Numerical Fixes Found During PI-Closure Verification
- `3a4e1b0`: Added `model_bank_mu_`, drained all pending `model_upload_q_` slots when `!inflight_.active`, added `weights_all_finite_bounded()`.
- `4006822`: Added `sample_store_mu_` (fixed main/learn/ckpt heap-UAF race on `SampleStore`).
- `5b7ac70`: Raised `normalizer_std` floor `1e-5 → 1e-3` and tightened `weights_all_finite_bounded()` to `<= 100.0f` (`P2b` CUDA repro dropped `nonfinite_rejects: 4 → 0`, `P2=0.1934 < P0=0.2119`).
- `2280162`: Made `last_learn_accepted_` `std::atomic<uint64_t>` across learn/ckpt threads.
- `80cf608`: Guarded pinned `(gen, valid_len)` slab metadata staging before overwrite in `cuda_backend.cu` and added `block_all_finite_256` after `block_gather_readonly` in `eval_p1_candidate_generic`.

### Verified PI-Closure Runs (`80cf608`, `x299 cuda:1`, all exit `0`, zero crashes, `leaked=0`, `silence_obs=0`)
| Run ID | Effective Split / Mode | `obs` / `comm` | `ss_acc` / `evict` | `fits` (acc/rej) | `P0` / `P1` / `P2` | `clean` / `contra` | `organ` (q/r/ref) / `g_int` | `nonfin` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pi_r1_parent_2m` (`73101`) | `train_dev` (`max=1024`) | `18,628` / `87,898` | `3,496` / `2,472` | `215` (`36`/`179`) | `0.198`/`0.830`/`0.240` | `10,973` / `215` | `0` / `0` | `1` |
| `pi_r1_a_no_override_1m` | `train_dev` (no override) | `9,262` / `5,848` | `4,971` / `3,947` | `116` (`2`/`114`) | `0.168`/—/`0.193` | `16` / `0` | `0` / `0` | `1` |
| `pi_r1_b_frozen_holdout_1m` | **`holdout_regime` (frozen)** | `9,266` / `5,654` | `5,004` / `3,980` | `0` (`0`/`0`) | **`0.187`/`0.585`/`0.185`** | `3,988` / `23` | `0` / `0` | **`0`** |
| `pi_r1_c_adapt_holdout_2m` | **`holdout_regime` (adapt)** | `18,596` / `8,302` | `6,233` / `5,209` | `192` (`111`/`81`) | `0.185`/`0.533`/`0.220` | `985` / `8` | `0` / `0` | **`0`** |
| `pi_r2_organ_on_2m` (`73001`) | `train_dev`, real (no ramp) | `15,374` / `89,197` | — | `156` (`39`/`117`) | `0.205`/`0.754`/`0.208` | `6,894` / `116` | `29/24/4` / `8` | `4` |
| `pi_r2_organ_sham_2m` (`73001`) | `train_dev`, sham (no ramp) | `15,393` / `88,966` | — | `158` (`40`/`118`) | `0.204`/`0.829`/`0.202` | `6,894` / `122` | `42/31/6` / `9` | `8` |
| `pi_r2_organ_off_2m` (`73001`) | `train_dev`, off (no ramp) | `15,384` / `89,187` | — | `156` (`45`/`111`) | `0.204`/`0.732`/`0.202` | `6,102` / `103` | `0` / `0` | `1` |

*Residual uncertainty:* `1–8` items out of `~89k` (`0.001%–0.009%`) were safely rejected at `cuda_kernels.cuh:239` (`eval_p1_candidate_generic`) even after `block_all_finite_256` checks on both gathered inputs (candidate hypothesis: `block_decode_step` antipodal cancellation `||z+d|| < V4_NORM_EPS` or rare `eval_p1` lane issue; zero corruption occurred). Also note one transient segfault in `v4_suite cpu` on `02d9210` (10/10 repeats passed; `ulimit -c 0`).

### Section 3b — Realized Per-Role & Target Split Overlap Audit (`v4_test_dev_world_c01`, 64 tracks, `t=0..6000ms`)
```
Role/Target    | train_dev(n) | ho_episode(ov) | ho_combo(ov)   | ho_regime(ov)  | ho_xling(ov)
---------------+--------------+----------------+----------------+----------------+---------------
ENTITY         |    4         |    2 ( 0)      |    5 ( 0)      |    7 ( 0)      |    3 ( 0)
SUPPORT        |    3         |    3 ( 3)      |    4 ( 0)      |    4 ( 0)      |    4 ( 0)
RELATION       |    4         |    4 ( 4)      |    4 ( 0)      |    4 ( 0)      |    4 ( 0)
MOTION         |    7         |    7 ( 1)      |   11 ( 6)      |   10 ( 5)      |   10 ( 7)
CONTEXT        |    3         |    3 ( 3)      |    3 ( 3)      |    2 ( 1)      |    2 ( 1)
OCCLUDED       |    4         |    4 ( 0)      |    4 ( 4)      |    3 ( 3)      |    4 ( 4)
CONFIRM        |    2         |    1 ( 0)      |    2 ( 2)      |    2 ( 2)      |    2 ( 2)
CONTRADICT     |    2         |    1 ( 0)      |    2 ( 2)      |    2 ( 2)      |    2 ( 2)
DEPICTED       |    6         |    5 ( 1)      |    7 ( 2)      |    8 ( 4)      |    6 ( 5)
PHYSICAL       |    1         |    2 ( 0)      |    2 ( 0)      |    1 ( 1)      |    1 ( 1)
ACTION_EFFECT  |    0         |    0 ( 0)      |    0 ( 0)      |    0 ( 0)      |    0 ( 0)
TARGET_T1      |   31         |   30 ( 8)      |   35 (20)      |   36 (21)      |   32 (24)
TARGET_T2      |    6         |    6 ( 0)      |    6 ( 6)      |    6 ( 6)      |    6 ( 6)
```
*(Disjoint `ENTITY` across all holdouts; shared compositional primitives noted explicitly — not claimed disjoint. Passive `ACTION_EFFECT = 0` across all splits.)*

### 0b. Bounded PI Re-Review Closure (`#7979030962` — `a8c939c`)

All historical runs and `docs/campaign01_evidence/*` are preserved untouched. The following bounded fixes were merged on `feat/v4-dev-campaign-01` at `a8c939c` (zero GPU ABI change, zero global locks across fitting or GPU dispatch):

- **P0 — Generation-consistent model publication (`47c730c`):**
  - `run_learner_fit()` produces immutable candidate `ModelPackage`s (monotonic atomic `next_model_pkg_id_` / `next_h_version_`) into `model_upload_q_` without mutating `model_bank_` or reading `rep_h1_`.
  - Engine-owned `publish_pending_models_if_idle()` uploads only at `!inflight_.active` (and during `apply_restored_payload()`/`init()`) and commits via `ModelBank::install_at_slot()` (evicting any other regime sharing the reused slot) + `resident_slot_pkgs_` **only if `backend_->upload_model()` returns `true`**. Failed uploads increment `model_upload_failures` and never expose the candidate.
  - Batch prep captures ONE immutable `ModelBankSnapshot` before the `due_idx` loop with exact `(ptr, package_id)` resident verification (`route_for_regime`). Per-item `model_pkgs`, `f1_bases`, and `has_f1_base` are pinned inside `InFlightBatch`. `finalize_inflight_batch()` never touches live `model_bank_`; `eval_frontier_native_shadow()` uses `snapshot_published_models()`.
  - Verified by strengthened Test 3 (unconditional distinct slots + actual submitted/executed items) and new Test 5 (`RecordingBackend` adversarial P0: first/replacement upload failure, `max_model_slots=2` eviction, in-flight pin across replacement) in `apps/v4_test_c01_pi_fixes.cpp`.
- **P1 — Forecast score attribution (`47c730c`):**
  - Renamed `EvidenceRecord::pad_ev` → `uint8_t is_shadow = 0` (exact byte layout/size preserved) and propagated from `PredictionCommitment::is_shadow` in `evidence_matcher.cpp`.
  - `finalize_inflight_batch()` decodes `bo.selected_cand_packed & 0xFFFFu`: never relabels a winning P1 alternative (`primary_idx >= 1`) inside a P2 batch as P2. Accumulates `selected_policy_cos_error` strictly from clean `ev.is_shadow == 0` records, separately from matched per-law `p0_cos_error`, `p1_cos_error`, and `p2_cos_error`. Host P2 shadow uses only pinned `fb.model_pkgs[bi]` + `fb.f1_bases[bi]`; missing/unmatched P2 models increment `p2_forecast_unavailable` and emit no P2 commitment.
  - Verified by new Test 6 (forced P1 alt win in P2B batch verifying `is_shadow=0/1` separation and error attribution; missing P2 model verifying `p2_forecast_unavailable` and zero P2 commitments) in `apps/v4_test_c01_pi_fixes.cpp`.
  - **Historical attribution note:** Pre-`47c730c` runs (preserved untouched above and in `docs/campaign01_evidence/`) attributed `bo.primary_z_fp32` on P2 batches including winning P1 alternatives. Furthermore, the earlier frozen 1m vs adaptive 2m holdout comparison is **suggestive only** (unmatched durations and denominators), not a matched causal claim of frozen superiority; the short 2m real/sham/off organ comparison has sparse observations and demonstrates **no positive organ accuracy benefit**.
- **Zero-ABI `DecodeStatus` distinction (`039fcd0`):**
  - Added `DecodeStatus { OK, DEGENERATE_NORM, NONFINITE }` across `common/v4_math_hd.hpp`, `backends/cpu_backend.cpp`, `backends/cuda_kernels.cuh`, and `backends/metal_shader_src.hpp` (keeping existing bool wrappers). Finite-input antipodal cancellation (`||z + d|| < V4_NORM_EPS`) rejects only that candidate without incrementing `nonfinite_rejects`; genuine NaN/Inf behavior is preserved. Verified by `apps/v4_test_decode_status.cpp` (math + `x299` CPU/`cuda:1`/`cuda:0` + `m5` CPU + `lenobox` CPU).
- **CPU ASan/UBSan + TSan crash diagnostic & thread-safety fixes (`9c07f3b`):**
  - TSan on `ce3649c` caught the **exact root cause** of the previously reported transient CPU segfault: a **`heap-use-after-free`** in `EvidenceMatcher::evidence_view()` / `rebuild_view()` (non-atomic `std::shared_ptr<const EvidenceView>` overwritten by `learn_worker_loop` while copied by main thread), plus 7 related cross-thread data race families (`EvidenceMatcher::open_`, `DispositionStore` map, `SampleStore`, `DeficitLaneAllocator`, `run_learner_fit`, and `learn_worker_loop`/`process_evidence_and_learn_step` calling full `metrics()` across `CheckpointStore`/`CpuBatchBackend`/`LawRegistry`).
  - Fixed in `9c07f3b` with per-store mutexes (`EvidenceMatcher`, `DispositionStore`, `DeficitLaneAllocator`, `SampleStore`), atomic `current_lifetime_ms_`/`current_sim_ms_`/`pred_err_ema_`/`last_matched_err_`, and `learn_fit_mu_`.
  - **Re-verification on `a8c939c`:**
    - **ASan + UBSan:** **0 sanitizer errors** across `v4_test_decode_status`, `v4_test_c01_pi_fixes` (3×), CPU 10s parent + 10s holdout restore, and `v4_suite --gate all --backend cpu` (2×; only timing-sensitive `assay_p0b` missed late-recall deadline under ASan slowdown).
    - **TSan:** **0 UAF** (down from 1); `v4_test_decode_status` **0 warnings**; `continuum_v4_run` restore 10s **0 warnings** (down from 52); `v4_test_c01_pi_fixes` **0 warnings** (timed out at 150s under TSan overhead, no lock-order inversion); `v4_suite --gate all --backend cpu` 29/29 ×2 reduced **360→2 / 53→3** warnings (sole remaining location: test-only `v4_verify_p0_closure.cpp:249` calling `eng.model_bank().install_package()` directly). Periodic async `ckpt_worker_loop` vs `step()` (`--ckpt-interval-sec 5`) on the 10s parent run logged 9 non-UAF snapshot warnings (`continuum_engine_learn.cpp:668,676`, `A3BridgeStore::nominate`, `DevWorld::emit_due_scheduled`, `LawRegistry::snapshot_all`), transparently noted as pre-existing async checkpoint behavior.

#### Live P2b+H1b CUDA Verification Smoke (`a8c939c`, `pi_rereview_smoke_p2b`, `x299 cuda:1`, `seed=75101`, `sample_store_max=1024`)
| Run | Split / Mode | `pub_gen` / `upload_fail` | `sel_p2` / `sel_p1_alt` / `p2_unavail` | `P0` / `P1` / `P2` | `selected_policy` | `nonfin` / `leaked` |
|---|---|---:|---:|---:|---:|---:|
| `parent` (45s) | `train_dev` | `35` / `0` | `4,033` / `1,748` / `28` | **`0.2078` / `0.7195` / `0.1530`** | `0.2434` | `1` / `0` |
| `frozen` (30s) | `holdout_regime` (frozen) | `8` / `0` | `1,729` / `1,482` / `0` | `0.1857` / `0.5994` / `0.1877` | `0.1964` | **`0`** / `0` |
| `adapt` (45s) | `holdout_regime` (adapt) | `59` / `0` | `2,792` / `1,946` / `0` | `0.1902` / `0.2702` / `0.2277` | `0.2223` | **`0`** / `0` |

*Cross-backend regression matrix on `a8c939c`:* `v4_suite --gate all` **145/145 PASS** (`x299 cpu` 29/29, `x299 cuda:1` 29/29 [after 1 transient `assay_p0c` miss in the initial run], `x299 cuda:0` 29/29, `m5 metal` 29/29, `lenobox cpu` 29/29); `v4_test_c01_pi_fixes` **6/6 PASS** (`x299`); `v4_test_decode_status` **PASS** (math + `x299` cpu/`cuda:1`/`cuda:0` + `m5` cpu + `lenobox` cpu); `v4_test_telemetry_parity` **7/7 PASS** (`x299`); `v4_test_dev_world_c01` **18/18 PASS** (`x299`); `v4_test_semantic_organ` **6/6 PASS** (`x299`). (In the initial 45s P1 baseline smoke, `parent` hit `nonfinite_rejects=0, model_publication_gen=42, model_upload_failures=0, P2=0.1373, P0=0.2603` before failing only because default `ckpt-burst-mb=64` skipped auto-save; `pi_rereview_smoke_p2b` above used `--ckpt-burst-mb 512`.)

### 0c. Final Periodic-Checkpoint Thread-Safety Closure (`#7981025330`)

Preserved asynchronous disk writing, eventual consistency, immutable snapshots, and existing V4 checkpoint/restore/fork behavior with zero schema or GPU ABI changes:

- **`runtime/checkpoint_store.{hpp,cpp}`:** Guarded metadata and credit counters (`ckpt_count_`, `bytes_written_`, `last_gen_`, `budget_rejected_`, `last_save_wall_ms_`, `first_save_wall_ms_`, `credits_bytes_`, `last_credit_ms_`) with existing `meta_mu_` (never held across `serialize()`, `create_directories()`, `latest -> prev` rename rotation, or `write_atomic_file()`). Added private `available_write_credits_locked()`.
- **`runtime/continuum_engine.{hpp,cpp,learn.cpp}`:**
  - Replaced `ckpt_pending_` / `ckpt_pending_wall_ms_` with owner-captured `std::shared_ptr<const CheckpointPayload> ckpt_pending_payload_`, `bool ckpt_in_flight_`, and single-writer `std::mutex ckpt_write_mu_`.
  - Added `capture_checkpoint_payload()` (called **exclusively on the engine owner thread**, never on `ckpt_thread_`, reading `metrics_` scalars/string under `stats_mu_`, removing the duplicate `traj_hist_->serialize_state` call).
  - Added `persist_checkpoint_payload()` (serializes disk IO & rotation via `ckpt_write_mu_` with no engine locks held across IO; updates `metrics_.ckpt_*` under `stats_mu_`).
  - `enqueue_checkpoint_async()` skips redundant capture while `!force && (ckpt_in_flight_ || ckpt_pending_payload_)`, captures immutable payload on owner thread, and hands it to `ckpt_worker_loop()`.
  - `save_checkpoint()` drops any older unstarted `ckpt_pending_payload_` before capturing/persisting and is the only writer of `last_ckpt_ms_` alongside `step()`. `fork_lineage()` holds `ckpt_write_mu_` around `fork_from()`.
- **Verification (periodic-checkpoint TSan + focused `-O2` regressions):**
  - **TSan parent (`14s`, `--n-tracks 16 --sample-store-max 256 --seed 74001 --world-split train_dev --ckpt-interval-sec 5 --ckpt-burst-mb 512 --no-organs`):** `RC=0`, **`ckpt_count=2`** (`ckpt_latest.v4c` 16M + `ckpt_prev.v4c` 7.2M, `23,326,993` B, `skipped=0`, `failures=0`), **`0` TSan warnings**.
  - **TSan restore (`10s`, `--world-split holdout_regime --ckpt-in ... --ckpt-interval-sec 5 --ckpt-burst-mb 512 --no-organs`):** `restore_transition_applied=true`, **`ckpt_count=2`** (`ckpt_latest.v4c` 19M + `ckpt_prev.v4c` 15M, `35,258,587` B, `skipped=0`, `failures=0`), **`0` checkpoint TSan warnings**. Disclosed non-checkpoint finding: 3 pre-existing TSan warnings in `telemetry_json()` (`continuum_engine_learn.cpp:1020,1022,1023`) reading `cos_err_count_` / `p1_err_cnt_` / `p2_err_cnt_` outside `stats_mu_` while `learn_worker_loop` updated them under `stats_mu_` (left untouched to keep this patch strictly scoped to periodic checkpointing).
  - **Focused `-O2` regressions:** `v4_test_c01_pi_fixes` **6/6 PASS**, `v4_test_telemetry_parity` **7/7 PASS**, `v4_suite --gate all --backend cpu` **29/29 PASS**, `v4_suite --gate all --backend cuda --device 1` **29/29 PASS**.

---

## 1. Original Campaign 01 Summary (Historical Context — Pre-PI-Closure `e1cca05`)

### What Improved (Verified)
1. **Richer Prospective Experience (`v4_world_dev_c01_eg2.bin`, 384 items):** Encoded offline on `m5` using cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` (zero downloads, SHA256 `ac06446a5c196220eb06d88f1c1452d485418a2f415d8245adf2e1da768d8a6a`, verified identical on `x299`, `m5`, `lenobox`; `0..127` legacy parity `1.0`). Adds `HIGH_FRICTION` and `REVERSE_GRAVITY` regimes, disjoint `train_dev` / `holdout_combo` / `holdout_episode` / `holdout_regime` / `holdout_xling` splits, and multi-track scaling (`64/256/1024+`). Compared with the legacy 128-item fixture (`m5_legacy_5m`: `bs_p50/p95/max = 1/3/16`, `idle=86.7%`, `obs=517`, `cold_recalls=0`), C01 64-track runs sustained **`bs = 65–66/67/68`**, **`idle = 0.02%–13.9%`**, **`obs = 37k–301k`**, **`cold_recalls = 47k–211k`**, and **`active_regime_models = 7–8`**.
2. **Compact H2D / Staging Across CUDA & Metal (`gpu-d`):** Stripped unused 9,216 B (**82.5%**) inline fallback vectors from `PreparedContextItem` (`11,176 B`) with zero ABI breakage (`common/v4_batch_abi.hpp` untouched), zero atomics, and 100% parity: **5.59× fewer staging bytes (`45.78 → 8.19 MB`)**, **2.03–2.04× lower VRAM/unified allocation**, **`cuda:0 B=4096`: 5.55× faster H2D / 2.77× total (`1.53M/s`)**, **`cuda:1 B=4096`: 5.52× faster H2D / 2.38× total (`1.00M/s`)**, **`m5 metal B=4096`: 1.20× total (`1.52M/s`)**. Fixed Metal `evaluated_candidates` (`0 → 48,456`) and Metal `d2h_ms` timer (`70,757ms → 0.998ms` pure copy-out memcpy).
3. **Learner & Context-Prep Bottleneck Fixes (`laws-b`):** Fixed specialist regime acceptance, `ROLLBACK_LAW` family inference/tracking, `GeometryProfile` per-frontier copy (`-20.8% host_prep`/item, `+20.4%` throughput), 256-track evidence queue burst overflow (`lane_drops: 769 → 0`, `P2: 0.3884 → 0.2129`), and bit-exact `LearnerRidge` `mat_base`/`rhs_base` precomputation across `kLamGrid[5]` (eliminating 4/5 of normal-matrix builds).
4. **Live Stateful Semantic Organ (`qwen3` + real `EG2`) & Resilience (`organ-c`):** Silence gate strictly disabled external semantic queries during sensory silence (`0` external dispatches across every silence window) while preserving internal episodic recall and endogenous continuation. Healthy query success rate **81.2%–89.5%** (Wave 3A: `81/92`, Wave 3C: `56/69`, `val2m`: `34/38`, Phase 4a: `137/148`). Survived both an unplanned remote EOF outage (Wave 3B: 47 connection errors absorbed cleanly) and a controlled 30s stop/restart outage (Phase 4a: recovered and resumed 7/7 immediately, `137` feedback `APPLIED`). Sham feedback control (`--feedback-mode sham`) verified (`56 QUEUED`, `56 REFUSED/sham_control_no_update`, `0` sent).
5. **Longitudinal Observatory, SSE, Causal Traces & Checkpointing (`obs-e`):** Read-only API expanded `80 → 130` metrics (`POST → 405`), live embedded UI (`UI_HTTP=200`) + SSE (`/api/v1/events`, `473,947 B` across all 5 event types), 12TB HDD absence honestly surfaced (`storage_tier.cold_hdd_attached=false`), observer overhead **`+0.13%` submitted / `+0.48%` committed**, real `.v4c` checkpoint rotation (`ckpt_prev.v4c` `110 MB` + `ckpt_latest.v4c` `107 MB`, `0` failures), isolated `vivarium fork` + `semantic_organ fork-state`, and **restore continuity after `150s` downtime onto `holdout_regime` with `P2=0.1657 < P0=0.1871 < P1=0.2266`**.
6. **Live Law Ramp & Modulation Consumption:** `install_law` (`C1`, `CONTEXT`) → `ramp_law` (`target_prob=0.5`) → `rollback_law` causally influenced **`73 batches / 4,868 items`** (Wave 3C) and **`28 batches / 1,820 items`** (Phase 4a) before halting cleanly on rollback (`law_ramp_rollback_count=1`, `law_ramp_state="rolled_back"`).

### What Did Not Improve / Honest Nulls & Limitations
- **Aggregate 5m `P2` accuracy under external semantic organ (null):** Same-host `x299 cuda:1` 3-way (`seed=71101`, 5m) showed virtually identical `P2` (`0.2200` organ_on* / `0.2242` sham / `0.2211` organ_off). The causal difference observed was endogenous inquiry (`g_internal_triggers = 9 / 25 / 0`), not short-horizon vector prediction accuracy.
- **Long-run cumulative `P2` vs `P0` under high burst drops / contradiction load:** In Wave 3A (15m, pre-`83c8271`), `P2` (`0.257–0.269`) trailed `P0` (`0.200`) because `59.3%` of clean samples fell in the untrained first 30s while `learn_ms=445.9s` starved evidence draining (`53,097 lane_drops`). Even post-`83c8271` over 35m (`c01_long_cuda1`, `43,767 lane_drops`), cumulative `P2=0.2981 > P0=0.1988`; on `m5` `holdout_regime` (5m, `lane_drops=0`, `701 contradictions`), `P2=0.2654 > P0=0.1951`. By contrast, `lenobox` `holdout_combo` (`P2=0.1859 < P0=0.1979`), `c01_val2m_cuda1` (`P2=0.1649 < P0=0.2129`), and restored `holdout_regime` (`P2=0.1657 < P0=0.1871`) all beat `P0`.
- **`P1` multi-track displacement amplification:** `P1` degraded from `0.305` (legacy) to `0.628–0.896` on multi-track C01 because `v4_eval_p1` scales `(y_i - z_i)` by `clamp(horizon_ms / cand_dt_ms, 0.25, 4.0)` across cross-track/conflicting-regime neighbors with small `cand_dt_ms`.
- **CPU-bound integrated runtime:** GPU compute (`h2d+kern+d2h`) is **`< 1%`** of wall time at all tested natural scales (`0.8%` at 64, `0.5%` at 256, `0.26%` at 1024 tracks).
- **Zero `E0` outward expressions:** `e0_attempts=0` across all Campaign 01 runs (`e0_withheld` `66–1,497`).
- **Missing per-occurrence links in microscope & refusal reason propagation:** `specific_evidence=null` on all 66/66 Phase 4a microscope samples; client-side `organ_events.jsonl` logged `reason=None` on refusal events (exact reasons preserved in server-side `organ_*_diag.jsonl`).

---

## 2. Fleet, Leases, Checksums & Reproducibility

| Host | Hardware | Campaign Lease & Active Services | Scratch Root |
|---|---|---|---|
| `x299` | i9-10920X (12c/24t), 62 GiB RAM, RTX 3080 Ti (`cuda:0`), RTX 3060 (`cuda:1`) | `llama-server` (PID `2300036`, `qwen3` on `127.0.0.1:8080`) **untouched** (~10.4 GiB `cuda:0` / ~9.7 GiB `cuda:1`). V4 clamped: `cuda:0 <= 1.0 GiB`, `cuda:1 <= 1.5 GiB`. | `/mnt/work/v4_scratch/campaign01/` |
| `m5` | Apple M5 Pro (18c, 64 GiB unified, Metal) | `<= 4 GiB` unified. Hosts cached `mlx-community/embeddinggemma-2-8bit@7505ef2f` + V4SO/1 `semantic_organ` (`127.0.0.1:18741`, SSH tunnel `-L 18741 -R 18080`). | `~/v4_scratch/campaign01/` |
| `lenobox` | Ryzen 5 PRO 5650GE (12t, 30 GiB RAM) | `<= 8 GiB` RAM, `<= 8` threads (no `zlib1g-dev`). CPU reference & ablations. | `~/v4_scratch/campaign01/` |

- **12TB HDD check (detect-only):** Absent on `x299` (`lsblk`: `sda1` 954G `/mnt/data`, `nvme0n1p1` 938G `/mnt/work`, `nvme1n1` 238G `/`). No OS changes made.
- **Fixtures:** Legacy `v4_world_eg2.bin` (`n=128`, SHA256 `b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20`); Campaign 01 `v4_world_dev_c01_eg2.bin` (`n=384`, SHA256 `ac06446a5c196220eb06d88f1c1452d485418a2f415d8245adf2e1da768d8a6a`, manifest `configs/v4_world_dev_c01_manifest.json`, generator `tools/extract_v4_world_dev_c01_eg2.py`).
- **Model identities:** Embedding organ: `mlx-community/embeddinggemma-2-8bit@7505ef2f` (profile fingerprint `79708badeb53239476c1ffab0a2a5fd1b45418b53eab8f69ea85d9c083968ee7`); LLM organ: `qwen3` (`Qwen3-30B-A3B-Q4_K_M.gguf` via `x299` `llama-server`).

---

## 3. Experimental Matrix & Prospective Results

Every run below finished with `finite_ok=true`, **`leaked_rejected=0`**, **`nonfinite_rejects=0`**, and **`silence_obs_ingested=0`**.

| Run ID (Host/Backend, Dur, Seed, SHA) | Split / Mode | `obs` / `comm` | `bs` p50/p95/max | `P0` / `P1` / `P2` | `clean`/`cens`/`contra` | `cold_rec` / `dorm_rev` | `organ` (q/r/ref/to) | `g_int` / `drops` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_cuda1_60s` (`main` `5445731`, 60s, `70101`) | legacy 128 | `106` / `30,744` | `~4.4 avg` | `0.180`/`0.297`/`0.148` | `127`/`6`/`12` | `0` / `102` | `5/5/0/0` (episodic) | `0` / `0` |
| `c01_val2m_cuda1` (`4cd9a3d`, 120s, `70201`) | `train_dev`, organ real | `16,141` / `85,285` | `66/66/66` | `0.213`/`0.310`/`0.165` | `1,121`/`68`/`14` | `0` / — | `38/33/4/0` | `8` / `13,692` |
| `c01_p3_organ_on_15m` (`07efe85`, 900s, `71001`) | `train_dev`, organ real | `122,008` / `111,942` | `66/67/68` | `0.203`/`0.727`/`0.257` | `9,700`/`719`/`93` | `99,408` / `267` | `92/81/11/0` | `19` / `53,097` |
| `c01_p3_organ_off_15m` (`m5`, 900s, `71001`) | `train_dev`, no-organs | `121,873` / `175,522` | `65/65/68` | `0.200`/`0.704`/`0.269` | `44,081`/`2,817`/`807` | `211,362` / `257` | `0/0/0/0` | `0` / `3,840` |
| `c01_p3_ablate_hist_15m` (`lenobox`, 900s, `71001`) | `train_dev`, `--ablate-history` | `122,107` / `141,280` | `65/67/67` | `0.171`/`0.748`/`0.315` | `23,579`/`1,285`/`292` | `104,242` / `295` | `0/0/0/0` | `0` / `37,322` |
| `c01_p3b_organ_on_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, organ real* | `37,320` / `96,589` | `66/67/67` | `0.202`/`0.805`/`0.220` | `13,943`/`842`/`212` | `46,888` / `330` | `63/13/50*/0` | `9` / `12,126` |
| `c01_p3b_legacy_5m` (`m5`, 300s, `71101`) | legacy 128, no-organs | `517` / `51,325` | `1/3/16` | `0.173`/`0.305`/`0.131` | `827`/`36`/`90` | `0` / `163` | `0/0/0/0` | `0` / `0` |
| `c01_p3b_holdout_combo_5m` (`lenobox`, 300s, `71101`) | `holdout_combo` | `37,353` / `114,721` | `66/67/67` | `0.198`/`0.821`/`0.186` | `20,400`/`1,096`/`387` | `51,671` / `292` | `0/0/0/0` | `0` / `7,601` |
| `c01_p3c_organ_sham_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, organ sham + ramp | `37,270` / `101,180` | `66/67/67` | `0.199`/`0.896`/`0.224` | `13,436`/`816`/`217` | `93,956` / `659` | `69/56/13/0` | `25` / `11,250` |
| `c01_p3c_holdout_regime_5m` (`m5`, 300s, `71101`) | `holdout_regime` | `37,350` / `123,014` | `66/67/67` | `0.195`/`0.830`/`0.265` | `31,507`/`2,410`/`701` | `88,576` / `314` | `0/0/0/0` | `0` / `0` |
| `c01_p3c_ablate_ctx_5m` (`lenobox`, 300s, `71101`) | `train_dev`, `--ablate-context` | `36,746` / `121,465` | `65/66/66` | `0.201`/`0.813`/`0.293` | `20,174`/`1,314`/`399` | `100,743` / `130` | `0/0/0/0` | `0` / `6,696` |
| `c01_p3d_organ_off_5m` (`e1cca05`, 300s, `71101`) | `train_dev`, no-organs | `37,365` / `102,314` | `66/66/66` | `0.201`/`0.783`/`0.221` | `13,545`/`819`/`252` | `59,484` / `341` | `0/0/0/0` | `0` / `12,082` |
| `c01_long_cuda1` (Phase 4a, 2100s, `72001`) | `train_dev`, real + outage + ramp | `300,806` / `145,449` | `65/66/68` | `0.199`/`0.765`/`0.298` | `17,918`/`1,353`/`232` | `108,178` / `405` | `148/137/11/0` | `38` / `43,767` |
| `c01_ckpt_parent` (Phase 4b, 600s, `72101`) | `train_dev`, ckpt + UI/SSE | `83,956` / `106,255` | `66` p50 | `0.201`/`0.628`/`0.232` | `13,177`/`1,017`/`255` | `60,721` / `176` | `70/67/3/0` | `11` / — |
| `c01_ckpt_fork` (Phase 4b, 120s, `72201`) | `holdout_combo`, fork | `9,228` / `7,775` | `65` p50 | `0.180`/`0.505`/`0.198` | `71`/`0`/`0` | `13,124` / `0` | `47/43/0/1` | `0` / — |
| `c01_ckpt_parent` **restore** (4c, 600s, `72101`) | `holdout_regime`, +150s down | `84,448` / `18,375` | `1` p50 | `0.187`/`0.227`/`0.166` | `763`/`0`/`0` | `28,697` / `68` | `63/59/0/1` | `0` / — |

\*`c01_p3b_organ_on_5m` lost remote `semantic_organ` after query #17 (`13 OK`, `3 insufficient_corpus_relevance`, `1 eof`, `46 Connection refused`, `1 BUSY`) — handled gracefully with zero hangs/crashes.

---

## 4. Diverse Native Causal Sequences (`c01_long_cuda1`, Phase 4a)

Full excerpt saved at `/mnt/work/v4_scratch/campaign01/logs/phase4a/causal_traces_c01_long.md` (`n=66`, `OBSERVED_REPORT=32`, `IMAGINED=34`, `in_silence=3`, `has_alt=11`, `history_truncated=1`, `narrow_margin(<0.015)=12`, `history_vectors_dropped=0`, `specific_evidence=0/66`, `literal_thought=false`):

1. **`ActId=1:17` (`TrajId=1:18`, `t=0ms`, `OBSERVED_REPORT`, `max_public_release_seq=1`)**: Root observation, 0 parents, exact EG2 anchor hit (`cos=1.0000`, margin `0.0828`, `"A wooden toy car rests motionless..."`).
2. **`ActId=1:163` (`TrajId=1:135`, `t=303ms`, `IMAGINED`, `max_public_release_seq=29`)**: Early continuation (`M6 rev=3`), 6 material parents (`1:17`, `1:133`, `1:130` × primary/extra + `p1_contributor`), 6 context slots (`OWN`, `OLDER_ANCHOR`, `A1_PRIMED`, `GROUP`), top anchor `cos=0.7202` (margin `0.1350`).
3. **`ActId=1:444865` (`TrajId=1:443057`, `t=307,347ms`, `IMAGINED`, `has_alt=True`, `profile=1:351129`)**: Captured under the **live ramped shadow profile `1:351129`**, active **`M6 mod_m=[-0.020, 0.108, 0.037, 0.126, 0.009, 0.234]` (`rev=848`)**, `max_public_release_seq=48003`, 8 context slots including **`COLD_SUMMARY` + `A3_BRIDGE` + `A1_PRIMED` + `ANN`**, genuine anchor ambiguity (`cos=0.8994` vs `0.8902`, **margin `0.0092`**).
4. **`ActId=1:612316` (`TrajId=1:606353`, `t=688,194ms`, `IMAGINED`, `in_silence=True`, `history_truncated=True`)**: Deep 8-step truncated history inside sensory silence locked at `max_public_release_seq=94048`, `COLD_SUMMARY` + `ANN` context, ambiguous top anchors (`cos=0.1516`, margin `0.0067`).
5. **`ActId=1:605966` (`TrajId=1:605939`, `t=627,532ms`, `IMAGINED`, `in_silence=True`)**: Pure endogenous silence-window continuation (`max_public_release_seq=94048`), 8 material parents, ambiguous anchor (`cos=0.4714`, margin `0.0045`).
6. **`ActId=1:619073` (`TrajId=1:618369`, `t=748,826ms`, `IMAGINED`, `in_silence=True`)**: Silence-window branching/high-ambiguity (`max_public_release_seq=94048`), 3-step history (`Δ2400ms`, `Δ2394ms`), very low cosine (`0.0949`, margin `0.0016`).

**Full 4-Phase Async Organ Chain (`intent_id=1:42088`):**
- `ev:5` `t=3805ms` `dispatch` (`PENDING`, reason=`g_internal`, `traj=1:41626`, `src_act=1:41808`)
- `ev:13` `t=6931ms` `response` (`OK`, latency=`3130.28ms`)
- `ev:14` `t=6931ms` `resume` (`OK`, `committed_and_resumed`, `group=1:70938`, `result_acts=['1:70937','1:70939','1:70940','1:70941']`)
- `ev:15` `t=6931ms` `feedback` (`QUEUED`, `context_cue_feedback`, `src_act=1:70937`)
- `ev:23` `t=10181ms` `feedback` (`APPLIED`, `applied_weak_salience`, `src_act=1:70937`)
*(Server-side `organ_long_diag.jsonl`, `n=147`: `137 STATUS_OK (0)`, `8 insufficient_corpus_relevance`, `2 model_unknown`.)*

---

## 5. Live Law Ramp, Organ Resilience, Restore & Fork Proof

- **Live Law Ramp & Rollback (`c01_p3c_organ_sham_5m`):** `t=45s` `rev=0, state=idle, batches=0, items=0` → `t=105s` `rev=2, state=complete, progress=1, batches=73, items=4,868` → `t=250s` `rev=3, state=rolled_back, rollback_count=1, batches=73, items=4,868` (consumption halted on rollback). Repeated in Phase 4a (`28 batches / 1,820 items`, `rb=1`).
- **Restore & Fork Continuity (Phase 4b/4c):** `parent_10m` (`lt=597,763`, `d1=883`, `a3=16,384`, `regimes=8`) saved `ckpt_latest.v4c` (`114.4 MB`, `2` write-credit skips, `0` failures). `semantic_organ fork-state` created isolated `v4_fork` SQLite backup; `vivarium fork --parent-id c01_ckpt_parent --child-id c01_ckpt_fork_check --use-latest` recorded parent SHA256 `9371b097...`; `fork_2m` ran cleanly on `holdout_combo` (`lt=723,867`). After **`150s` intentional downtime**, restored `c01_ckpt_parent` continued onto `holdout_regime` (`lt=1,353,879`, `sim_ms=779,502`, `d1=1,005`, `a3=16,384`, `regimes=8`, **`P2=0.1657 < P0=0.1871 < P1=0.2266`**, `ckpt_prev.v4c` `110 MB` + `ckpt_latest.v4c` `107 MB`, `0` failures).

---

## 6. GPU Efficiency, Scale & Bottleneck Report (`07efe85` / `d76e610`)

### Matched `bench_v4_scale.py --ab-compact` (`v4_world_dev_c01_eg2.bin`, `P1_T1`, 100% parity)
| Target | `B` | H2D old→new | Total old→new | Speedup | Bytes old→new | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `x299 cuda:0` (3080 Ti) | 128 | `0.190→0.039ms` | `0.284→0.127ms` | **2.24×** | `1.43→0.26 MB` | 5.59× |
| `x299 cuda:0` (3080 Ti) | 512 | `0.742→0.136ms` | `0.980→0.373ms` | **2.63×** | `5.72→1.02 MB` | 5.59× |
| `x299 cuda:0` (3080 Ti) | 4096 | `5.746→1.035ms` | `7.406→2.671ms` | **2.77× (`1.53M/s`)** | `45.78→8.19 MB` | 5.59× |
| `x299 cuda:1` (3060) | 128 | `0.222→0.045ms` | `0.361→0.178ms` | **2.03×** | `1.43→0.26 MB` | 5.59× |
| `x299 cuda:1` (3060) | 512 | `0.864→0.161ms` | `1.255→0.546ms` | **2.30×** | `5.72→1.02 MB` | 5.59× |
| `x299 cuda:1` (3060) | 4096 | `6.856→1.238ms` | `9.726→4.079ms` | **2.38× (`1.00M/s`)** | `45.78→8.19 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 128 | `0.026→0.008ms` | `0.191→0.195ms` | 0.98× | `1.43→0.26 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 512 | `0.177→0.074ms` | `0.504→0.396ms` | **1.27×** | `5.72→1.02 MB` | 5.59× |
| `m5 metal` (M5 Pro) | 4096 | `1.749→1.343ms` | `3.252→2.700ms` | **1.20× (`1.52M/s`)** | `45.78→8.19 MB` | 5.59× |
| `x299 cpu` | 4096 | `0` | `47.436ms` (`86.3k/s`) | ref | `0` | — |
| `lenobox cpu` | 4096 | `0` | `37.357ms` (`109.6k/s`) | ref | `0` | — |

### 15s Integrated Natural-Track Probes (`x299 cuda:1`, `train_dev`, `seed=70501`)
| `n_tracks` (`bt`/`mf`) | `sub` | `bs` p50/p95/max | `host_prep` | **GPU (`h2d+kern+d2h`)** | `learn` | `lane_drops` | VRAM | `P2` vs `P0` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 (64/128) | 63,808 | 65/65/66 | 9,324.5ms | **123.3ms (0.8%)** | 4,028.4ms | 0 | 45.8 MB | **0.175 < 0.248** |
| 256 (256/512) | 61,603 | 262/263/264 | 9,930.9ms | **78.2ms (0.5%)** | 10,554.4ms | 723 | 105.3 MB | **0.212 < 0.244** |
| 1024 (256/1024) | 35,286 | 260/264/264 | 2,376.2ms | **38.7ms (0.26%)** | 9,103.4ms | 17,466 | 203.2 MB | 0.282 > 0.269 |

**Next limiting factor:** CPU-side `host_prep` (`rdv_shortlist` 37.5%, `a1_a3` 22.1%, `h_proj` 16.1%, `a2_d1` 14.9%, `walk_own` 6.2%, `grp_hist` 2.7%, `f1_base` 0.5%) and learner-thread burst contention — **76×–127× larger than GPU time**.

---

## 7. Storage, Thermal, Observer Overhead & Live API/UI Report

- **Storage write rates:** Run logs (`telemetry.jsonl`, `microscope_samples.jsonl`, `organ_events.jsonl`): `~2.8–3.4 KiB/s` (**`~0.24–0.29 GB/day`**; `c01_long_cuda1` 35m = **`5.7 MB`** total). Checkpoints (`107–114 MB` `.v4c`): bounded by `5 GB/day` SSD wear-credit bucket (`ckpt_write_rate_bps = 186–271 KiB/s`, `ckpt_failure_count=0`).
- **Thermals (`x299`):** `cuda:1` peaked at `54.7°C` (96% util mid-Phase 4a) and cooled to `44.7°C` post-run; `cuda:0` untouched (`36–45°C`, 0%).
- **Observer overhead (`seed=71201`, 2m `x299 cuda:1`):** `submitted: 97,088` (off) vs `97,213` (on, **`+0.13%`**); `committed: 86,647` (off) vs `87,067` (on, **`+0.48%`**).
- **Live Read-Only API & UI (`serve-api --observatory`):**
  - `GET /` → **`HTTP 200`** (embedded React Observatory UI; note `vivarium/observatory/node_modules` absent on `x299`, so UI JSX/TS edits were type/code-reviewed without fresh Vite rebuild).
  - `GET /api/v1/health` → `read_only: true`, `storage_tier.cold_hdd_attached: false`.
  - `GET /api/v1/metrics/catalog` → **`130` metrics** (up from 80).
  - `GET /api/v1/events` (SSE) → **`473,947 B` / 56 lines**, all 5 types (`health`, `metrics_delta`, `microscope_sample`, `organ_event`, `snapshot`).
  - `POST /api/v1/control` → **`HTTP 405`** (strictly read-only).

---

## 8. Final Scoped Regressions (`e1cca05162ffc8164a0d6b1dcb6dc590ac873a34`)

- `v4_suite --gate all`: **`x299 cpu` 29/29**, **`x299 cuda:1` 29/29**, **`x299 cuda:0` 29/29**, **`m5 metal` 29/29**, **`lenobox cpu` 29/29** (**145/145 PASS**).
- `v4_test_dev_world_c01`: **12/12 PASS (0 failures)**.
- `v4_test_semantic_organ`: **5/5 PASS**.
- `go test -race ./...` (`vivarium/`): **PASS**.
- `test_semantic_microscope.py` (`x299` venv): **8/8 OK**.
- `test_semantic_organ.py` (`m5` venv): **OK (skipped=1 — no persistent tunnel)**.
- **Fleet verified clean:** zero lingering `continuum_v4_run`, `serve-api`, or `semantic_organ` processes on `x299`, `m5`, or `lenobox`; `llama-server` PID `2300036` untouched.

---

## 9. Recommended Next Experiments
1. **Per-regime / cross-track gated `P1` displacement:** Gate `v4_eval_p1` candidates on compatible track/regime context and cap `horizon_ms / cand_dt_ms` amplification to diagnose the `0.63–0.89` multi-track `P1` spike.
2. **Parallelize / shard `host_prep` & learner ingestion:** Move read-only `rdv_shortlist` + `a1_a3` + `a2_d1` prep to a bounded worker pool and add an async sliding-window (`recent_p0/p1/p2_cos_error`) metric alongside cumulative means.
3. **Link per-occurrence `specific_evidence` & refusal reasons:** Populate exact evidence IDs inside `microscope_samples.jsonl` and copy server refusal reason tokens into client `organ_events.jsonl`.
4. **Rebuild Observatory `dist/` bundle** once `npm` install is authorized/cached so the updated UI components (`OverviewTab`, `LawsModTab`, `FleetHealthTab`, `MicroscopeDrawer`) ship inside the embedded binary.
