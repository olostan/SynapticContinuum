# EXP-0006 — Longitudinal Scientific Report (Gate 0 R1–R3 Corrected Evidence & Independent Analysis)

**Date:** 2026-12-03  
**Status:** **GATE 0 (`WP-00` & `WP-01`) R1–R3 REPAIRED & RE-EXECUTED — READY FOR SCIENTIFIC REVIEW** · **GATES 1–5: NOT RUN**  
**Branch:** `experiment/exp-0006-gate0` (PR #23 → `main`, not merged)  
**Independent Scientific Verdict (Gate 0):**
- **R1–R3 Instrument & Engineering Validity:** **PASS** (`29/29` tests, strictly Layer-3-diff observable feedback, `PreActionCue` + wired `P_pending`, instrumented chronology, independent `TraceOracle` scoring, CPU/MLX parity `5.66e-7`, live full-causal OS subprocess restart across 110 post-resume steps).
- **Gate 0 Locked Learnability Criterion (`B3_gru_online >= 0.70` on every validation seed `[101, 103, 107]`):** **FAIL (Authentic Negative Finding — Do Not Waive).** On the corrected clean-SHA run `gate0_20261203T090113Z` (`fc2ac0c`), `B3_gru_online` scored **`1.000` (101), `0.800` (103), `0.500` (107)** (mean `0.767 >= 0.75`, but seed `107` failed `>= 0.70` and gap `>= 0.15`), while `B1_memoryless = B1_time_only = 0.500` and `B2_symbolic = B_bayes_obs_ruleA_constrained = B0_oracle = 1.000`.

---

## 1. Run Provenance Registry (All Runs Preserved Intact)

All prior runs—including provisional and failed runs—are preserved untouched under `runs/`:

| Run ID | Provenance / SHA | Status | B3 Per-Seed (`101 / 103 / 107`) | Mean B3 | Wall / Peak RSS | Scientific Scope & Qualification |
|---|---|---|---|---:|---:|---|
| `runs/gate0_20261203T082645Z/` | `OFFICIAL` (`34a61ea`, `git_dirty: false`) | **PROVISIONAL / SUPERSEDED** | `0.935 / 0.750 / 0.990` | `0.892` | `242.5s` / `0.408 GiB` | **Qualified invalid for observable-only claim (R1–R3):** used hidden `e.parent_id` in Layer 5, post-action `action_status`, bypassed `P_pending`, hardcoded `B0_oracle=1.0`. Preserved intact. |
| `runs/gate0_20261203T085255Z/` | `OFFICIAL` (`433932e`, `git_dirty: false`) | **FAIL (R1–R3, stale-reset bug)** | `0.780 / 0.500 / 1.000` | `0.760` | `298.5s` / `0.493 GiB` | R1–R3 repaired, but `enqueue_next_gate0_episode` checked `effective_region(x)` before container moves (44 bogus `INVALID` moves / 30 eps; `16.5k` obs). Preserved intact. |
| **`runs/gate0_20261203T090113Z/`** | **`OFFICIAL` (`fc2ac0c`, `git_dirty: false`)** | **FAIL (R1–R3 Corrected)** | **`1.000 / 0.800 / 0.500`** | **`0.767`** | **`244.9s` / `0.485 GiB`** | **Primary corrected Gate 0 run:** `0` invalid ops, `13.3k` obs, Layer-3-diff feedback, `PreActionCue` + `P_pending` (`11,990` resolved), `TraceOracle` `B0_oracle`, CPU/MLX parity `5.66e-7`. Fails seed `107`. |
| **`runs/gate0_diag_20261203T090945Z/`** | **`EXPLORATORY` (`33bc4cd`, `git_dirty: false`)** | **DIAGNOSTIC** | — | — | `9.64s` / `0.417 GiB` | Bounded exploratory diagnostics on `[101, 103, 107]` checkpoints from `gate0_20261203T090113Z` (factorized shift, credit horizon, `T=8` vs `T=16`, CPU vs MLX timing). |

Host hardware verified at runtime: Apple M5 Pro, 64 GiB unified RAM (`macOS-27.2.1-arm64`), Python `3.11.15`, NumPy `2.4.6`, MLX `0.32.4` (`Device(gpu, 0)`), PyTest `9.2.0`. Confirmatory seeds `[41, 53, 61, 67, 71]` and screening seeds `[11, 23, 37]` were **never accessed**.

---

## 2. R1–R3 Blocking Repair Resolution Matrix

| Item | Blocking Issue Raised (PR #23 Review) | Concrete Resolution & Exact Files | Verification Evidence |
|---|---|---|---|
| **R1** | `_emit_layer5_feedback` read hidden `e.parent_id`; `extract_pre_revelation_queries` read post-action `action_status`; `P_pending` bypassed; dummy `chronology_records`; multi-action overwrite | Rewrote `_emit_layer5_feedback` strictly from Layer 3 diff (`obs_t - prev_visible_apps`, zero `e.parent_id`), keyed by `(obs_index, target_container_app_bytes)`, flagging `ambiguous_direct_parent` (masked from `direct_inside` supervision when nested container or `>1` entity revealed). Enforced single-action-per-tick in `world.py` (`step_tick`, `build_pre_action_cue`). Added `PreActionCue` + common production `OnlineDriver` (`src/runner.py`) wiring `PreActionCue -> probe -> P_pending -> step_tick -> feedback (scored vs recomputed_train_logits) -> observe -> known_entities` with monotonic `probe_seq < feedback_seq < observe_seq` logging. | `test_gate0_rejects_multi_action_tick`, `test_layer5_observable_diff_feedback_edge_cases` (co-located, nested open-inner, empty, off-camera, invalid `OPEN`), `test_online_driver_chronology_and_reversed_injection` (`inject_reversed_chronology=True` caught); `gate0_20261203T090113Z` logged `11,990` resolved `P_pending` entries per seed. |
| **R2** | String-only split disjointness; `split_name="train"` fell through to `HELDOUT_TEMPLATES`; `B0_oracle` hardcoded `1.0`; `B_bayes_obs` over-claimed; Gate 1 panels unbalanced | Fixed explicit split dict mapping in `src/splits.py` (raises `ValueError` on unknown split). Added `canonical_template_signature()` / `canonical_core_signature()` and logged actual stream-vs-eval structural overlap in `metrics.json` (`exact_full_overlap=0`, `core_substring_overlap=1/3` — explicitly labeled **Familiar-Appearance / Shared-Structure Online Sanity**). Hashed actual Layer 3 obs, Layer 5 feedback, and paired eval items in `manifest_run.json`. Scored `B0_oracle` via independent `TraceOracle` on every eval case (`run_gate0.py`). Relabeled `BBayesObsComparator` to `B_bayes_obs_ruleA_constrained` and flagged `generate_heldout_panels()` as `UNIT_TEST_FIXTURE_ONLY_GATE1_PANELS_PENDING = True`. | `test_splits_train_mapping_trace_oracle_and_canonical_signature`; `manifest_run.json` (`gate0_20261203T090113Z`) contains `per_seed_layer3_obs_sha256`, `per_seed_layer5_feedback_sha256`, `paired_eval_hashes`, and `split_manifest_sha256`; `B0_oracle` reports `scored_by: "TraceOracle"`. |
| **R3** | Replay-based restart test regenerated tape & reconstructed `known`; only checked final `h`/logit; MLX skip returned `passed: True` | Added `WorldSimulator.export_checkpoint()`/`from_checkpoint()` (full `WorldState` + `rng.bit_generator.state`) and atomic `OnlineDriver.save_checkpoint()`/`load_checkpoint()` (`tmp` + `os.replace`, `sha256`, `schema_version`, `config_hash`). Replaced restart test in `tests/test_student_contract.py` with live 2-process `OnlineDriver` OS subprocess restart at a **non-empty `B_bptt=8` and `P_pending > 0` boundary**, verifying **per-step** parity across `110` post-resume steps (`>= 6` nonzero grad updates, pending resolutions, probes): CPU `0.0` exact digest match, MLX `<= 1e-5` floats + exact discrete state. Fixed `_check_cpu_mlx_parity` to emit `skipped: true, passed: null` when MLX absent. | `test_os_subprocess_restart_cpu`, `test_os_subprocess_restart_mlx`, `test_corrupt_checkpoint_and_schema_mismatch_raise_value_error` — all passing (`29/29` total in `17.48s`). |

---

## 3. Corrected Official Gate 0 Sanity Results (`gate0_20261203T090113Z`, `fc2ac0c`)

Locked validation seeds `[101, 103, 107]`, `200` balanced paired hard queries/seed (`150` `direct_inside` + `50` `at_region`, `d >= 8`), `~13,313` live obs and `1,199` valid `OPEN` gradient steps per seed (`0` invalid ops), `wall = 244.95s <= 300s`, `peak_rss = 0.485 GiB <= 24 GiB`, CPU vs MLX parity `max_abs_diff = 5.662e-7 <= 1e-5`:

| Comparator | Seed 101 | Seed 103 | Seed 107 | Mean | Threshold | Status |
|---|---:|---:|---:|---:|---|---|
| `random_chance` | `0.500` | `0.500` | `0.500` | `0.500` | Reference | — |
| `B0_oracle` (`TraceOracle`) | `1.000` | `1.000` | `1.000` | `1.000` | Ceiling | Ceiling |
| `B_bayes_obs_ruleA_constrained` | `1.000` (`NLL 1e-6`) | `1.000` (`NLL 1e-6`) | `1.000` (`NLL 1e-6`) | `1.000` | Constrained ceiling | Ceiling |
| `B2_symbolic` | `1.000` (`NLL 0.0003`) | `1.000` (`NLL 0.0003`) | `1.000` (`NLL 0.0003`) | `1.000` | `>= 0.85` / seed | **PASS** |
| `B1_memoryless` | `0.500` | `0.500` | `0.500` | `0.500` | `<= 0.55` / seed, mean `<= 0.53` | **PASS** |
| `B1_time_only` | `0.500` | `0.500` | `0.500` | `0.500` | `<= 0.55` / seed | **PASS** |
| `B3_gru_online` (`T-BPTT=8`) | **`1.000`** (`NLL 0.186`) | **`0.800`** (`NLL 0.621`) | **`0.500`** (`NLL 0.587`) | `0.767` | `>= 0.70` / seed, mean `>= 0.75` | **FAIL (seed 107)** |
| `B3 - B1_mem` gap | `+0.500` | `+0.300` | **`+0.000`** | `+0.267` | `>= 0.15` / seed | **FAIL (seed 107)** |

Per-query-type breakdown for `B3_gru_online`:
- **Seed 101:** `direct_inside = 1.000` (`n=150`, NLL `0.185`), `at_region = 1.000` (`n=50`, NLL `0.189`).
- **Seed 103:** `direct_inside = 0.867` (`n=150`, NLL `0.429`), `at_region = 0.600` (`n=50`, NLL `1.197`).
- **Seed 107:** `direct_inside = 0.500` (`n=150`, NLL `0.605`), `at_region = 0.500` (`n=50`, NLL `0.531`); `b3_loss_end = 0.247` vs `0.114` (101) / `0.078` (103).

---

## 4. Bounded Exploratory Diagnostics (`runs/gate0_diag_20261203T090945Z/`, `EXPLORATORY`)

### 4.1 Diagnostic 1 — Factorized Appearance vs. Structural Shift (Identical Underlying Scenarios)
Evaluated on the exact saved `B3_gru_online` checkpoints from `gate0_20261203T090113Z`:

| Condition (Same Underlying `S1` Scenarios, `n=200`/seed) | Seed 101 (`direct_inside` / `at_region`) | Seed 103 (`direct_inside` / `at_region`) | Seed 107 (`direct_inside` / `at_region`) | Paired Flip Rate vs Base (`101 / 103 / 107`) |
|---|---|---|---|---|
| (a) Familiar app / familiar template | `1.000` / `1.000` | `0.867` / `0.600` | `0.500` / `0.500` | — |
| (b) **Seen identities, swapped roles (`X0↔X1`, `C0↔C1`)** | **`0.227`** / `1.000` | **`0.173`** / `0.500` | `0.500` / `0.500` | **`0.580 / 0.545 / 0.000`** |
| (c) **Unseen identities, identical template** (`val→train` pool) | **`0.500` / `0.500`** | **`0.500` / `0.500`** | **`0.500` / `0.500`** | `0.500 / 0.300 / 0.000` |
| (d) Unseen depth-2 nested template, familiar apps (`n=50`) | `1.000` (`B2=1.000`) | `0.500` (`B2=1.000`) | `0.500` (`B2=1.000`) | — |

**Key scientific takeaway (smoking gun):** Swapping `X0↔X1` and `C0↔C1` on the **exact same seen entities** inverted `B3_gru_online`'s `direct_inside` predictions **below chance (`1.000 → 0.227` on seed 101; `0.867 → 0.173` on seed 103)**! Even when `B3_gru_online` reaches `1.000` on familiar `S1`, it is **not** durable relational knowledge or thought—it is a brittle surface-vector-to-role memorization exploiting stream asymmetries (`C0` emptied/opened more often than `C1`). Moreover, `at_region` was completely unsupervised by `OPEN` feedback (any `at_region` accuracy above `0.50` is accidental readout spillover).

### 4.2 Diagnostic 2 — Actual Credit Horizon & `T=8` vs. `T=16`
- Across 100 episodes (`2,219` obs, `199` valid `OPEN`s, `0` invalid ops): `write_to_OPEN_distance` has `min = 6`, `median = 14.0`, `max = 28`; only **`25.1%` (`50/199`)** fall within `<= 8`, whereas **`67.3%` (`134/199`)** fall within `<= 16` (`42.2%` in `9..16`, `32.7%` `> 16`).
- Thus **~75% of all online `T-BPTT=8` updates have zero write-path gradient** back to `PUT`/`TAKE`, explaining why 1/3 seeds collapses to `0.500` across both independent R1-repaired runs (`seed 103` in `085255Z`, `seed 107` in `090113Z`).
- On `seed 107` at 300 episodes (`599` grad steps), both `T=8` (`bacc=0.500`, `NLL=1.054`, `Brier=0.326`) and `T=16` (`bacc=0.500`, `NLL=0.644`, `Brier=0.240`) remained at `0.500` accuracy, though `T=16` materially improved calibration (`NLL 0.644` vs `1.054`).

### 4.3 Diagnostic 3 — Matched CPU vs. MLX Wall-Time Pilot (`40` Episodes, `877` Obs, `79` Grad Steps)
- **CPU (`backend="cpu"`):** `0.141s` (**`6,213 obs/sec`**)
- **MLX (`backend="mlx"`):** `0.543s` (**`1,616 obs/sec`** — **3.85× slower** than NumPy CPU at batch=1 `d_h=128` due to Metal dispatch overhead; end-of-pilot parity `max_w_diff = 1.155e-6`, `max_h_diff = 9.090e-7`).
- **Bottleneck revelation:** Because CPU `B3_gru_online` runs `13,300` obs in `~2.1s`, **`~96%` of the `245s` Gate 0 wall time was `B_bayes_obs_ruleA_constrained` exact brute-force filtering**, NOT the neural GRU! Defaulting to CPU for batch=1 `d_h=128` online runs avoids premature MLX overhead.

---

## 5. Independent Interpretation, Challenges & Shared Identity-Binding Proposal for Gate 1

1. **Challenging Both Our Original Verdict and Gate 0 Assumptions:**
   - Our original `PASS` was premature (and masked by R1's `e.parent_id` shortcut and extra reset steps). Under clean Layer-3-only feedback, **plain concatenation-readout `B3_gru_online` with `T-BPTT=8` fails Gate 0's per-seed `>= 0.70` bar on 1/3 seeds** and fails role-swap (`0.227`) and unseen-identity (`0.500`) tests even when it passes familiar `S1`.
   - Crucially, `B1_memoryless = B1_time_only = 0.500` and `B2_symbolic = B_bayes_obs_ruleA_constrained = B0_oracle = 1.000` prove the **world and observation contract are valid, non-trivial, and solvable from Layer 3**—the bottleneck is the **unfactored concatenation readout + 75%-truncated `T-BPTT=8` credit horizon**, not a broken world.
2. **Recommended Shared Identity-Binding Front-End/Readout for Gate 1 (Proposal Only — Not Implemented):**
   - Give **all** neural arms (`B3_gru_online`, `B4_gru_replay`, `S_persistent`) the **exact same `SharedEntityBinder` front-end/readout** so no candidate receives privileged binding:
     1. Project each entity appearance to a normalized key `k(e) = norm(W_k @ app_e)` and update a small bounded set of entity-keyed latent slots `(k_j, s_j)` via key-matched attention on `obs_t` and `visible_action` arguments `(k(arg_0), k(arg_1))`.
     2. Read out queries `(q_type, (a, b))` **strictly from key-retrieved slot states `[s_a, s_b, s_a * s_b, h_global, q_type]`** — **never** feeding raw `app_a, app_b` into `ro_w1`, enforcing equivariance under identity relabeling (`seen_identities_swapped_roles` and `unseen_identities_identical_template` by construction!).
     3. Supervise `at_region` legally via observable re-observation/region-entry events (or restrict Gate 0/1 scoring to supervised relations) and benchmark against deterministic same-information episodic/state trackers.
   - **Does this change EXP-0006's scientific question?** **No—it isolates it.** EXP-0006 asks whether persistent/plastic/multi-timescale dynamics (`S_persistent`) improve lifelong retention and Rule A→B adaptation over matched `GRU`/`GRU+replay`/`episodic` baselines; equalizing identity binding removes the surface-memorization confound across all neural arms.

---

## 6. Independent `/swarm` Criticism Synthesis

- **`pi-challenger`:** Independently evaluated our saved `082645Z` checkpoints by query type, discovering that `at_region` was 100% unsupervised by `OPEN` feedback (accounting for 100% of seed `101`/`107` errors and half of seed `103`'s drop), flagged the `newly_visible_on_open` vs `direct_inside` nested-container distinction (leading directly to masking `ambiguous_direct_parent=True`), and proposed the key-matched `SharedEntityBinder`.
- **`r123-critic` (blind post-repair audit):** Independently verified `29/29` tests, confirmed R1–R3 completeness (flagging minor code duplication between `world.py` and `runner.py` and catching the `seed103`/`seed107` JSON label mismatch in `run_gate0_diagnostics.py`, which was fixed and re-run cleanly at `33bc4cd`), and independently rendered **Verdict: `FAIL` on Gate 0 learnability (`seed 107 = 0.500`), `PASS` on R1–R3 infrastructure**—recommending NOT waiving the failure and upgrading the shared neural binding/credit-assignment inductive bias before Gate 1.

**Deliverable status:** **READY FOR SCIENTIFIC REVIEW** on PR #23. Gate 1 (`WP-02`/`WP-03`) has NOT been started.
