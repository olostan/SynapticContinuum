# EXP-0006 — Student State Contract, Online T-BPTT/Plasticity, and Fair Baselines

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03; B1/B3 & binding decisions applied).**
Do not select a neural architecture by aesthetics or assume biological fidelity is required. Every learner in EXP-0006 implements the **exact same observable I/O interface**, receives **identical observation and feedback streams**, and exposes its complete durable state for deterministic checkpointing, process restart, and surgical ablation.

## 1. Complete Durable Learner State & Strict Runner Separation (B3)

Every learner maintains an explicit, self-contained state tuple:

```text
S = (h, m, p, E, W, theta_opt, M_ep, B_bptt, P_pending, norm_state, rng, step_meta, schema_version)
```

| Component | Meaning | Evolves When? | Reset-Ablation Target |
|---|---|---|---|
| `h` | Fast working state (active recurrent representation) | Every `observe()` (and Gate-3-only `evolve()`) | `reset_fast_h` |
| `m` | Slow latent state (longer timescale context, `tau_slow`) | Every `observe()` | `reset_slow_m` |
| `p` | Optional local plastic weights (bounded fast associative matrix) | `feedback()` via local three-factor rule (frozen during primary held-out transfer) | `reset_plastic_p_E` |
| `E` | Optional local eligibility traces (decaying with `dt`) | Every `observe()`; consumed by `feedback()` | `reset_plastic_p_E` |
| `W` | Trainable neural network parameters (encoders, recurrence, readout) | `feedback()` via bounded T-BPTT gradient step (`eta_W=0` in `frozen_W`) | `reset_W_only`, `full_reset` |
| `theta_opt` | Online optimizer state (e.g., AdamW moments/step counter) | Every online gradient update to `W` | `reset_opt`, `reset_W_only`, `full_reset` |
| `M_ep` | Bounded explicit episodic store (length-`T` sequences/keys/values, timestamps, `salience`, `lru_counter`, `reservoir_seen_count`, eviction metadata) | `observe()` / `feedback()` in replay/episodic models (`None` otherwise) | Explicitly budgeted in bytes |
| `B_bptt` | Bounded ring buffer of length `T` (`T=8` default; `16` validation alt) storing `(obs_event, dt, detached_pre_state)` | Every `observe()` | **Cleared on any state/weight reset** |
| `P_pending` | Bounded table (`max_pending = 64`, overflow drops logged) of unresolved pre-revelation predictions `(pred_id, t_pred, query_type, entity_refs, pred_logits)` | Recorded before observation reveal; resolved on `feedback()` | **Invalidated on any state/weight reset** |
| `norm_state` | Causal running feature stats `(count, mean, m2)` (`None` if raw bounded features used) | Updated **only** in live `observe()`; strictly frozen in `probe()` & clones | Reset on `full_reset` |
| `rng` | Split deterministic PRNG states `(rng_init, rng_replay, rng_noise)` | Any stochastic init/replay draw | Included in `student.snapshot()` |
| `step_meta` | `(lifetime_obs_count, student_update_count, grad_steps, plastic_steps, replay_draws, total_macs, model_config_hash)` | Monotonically updated | Logged & hashed |

### Strict Separation of Learner Snapshot vs. Runner Checkpoint (B3)
- **`student.snapshot() -> LearnerSnapshot`** serializes **exclusively `S`** (with SHA-256 digest). It **never** contains world state, world RNG, stream cursors, or template cursors.
- **`RunnerCheckpoint`** is owned exclusively by the harness: `{world_state, world_rng, stream_cursor, template_cursor, student_snapshot, pairing_sha256}`. The runner never exposes world truth or cursors to any learner.

### Exact Method Signatures & North-Star Interface Hooks
1. **`observe(obs_event, dt) -> obs_pred_logits`**
   - Consumes a single masked `ObservationEvent` (variable-length `visible_entities`, `visible_action`, `dt_since_last_obs`; **no raw `world_tick`**).
   - Updates `norm_state` (live mode only), `h`, `m`, `E`, and pushes `(obs_event, dt, detach(S_{t-1}))` into `B_bptt` (plus `M_ep` where applicable).
2. **`evolve(delta_ticks, policy) -> None`** *(North-star hook — no-op `k=0` in Gate 0 & Gate 1; activated only in deferred Gate 3)*
   - Preserved cleanly in the API so future endogenous idle-time dynamics can be tested without breaking the state contract.
3. **`probe(query_type, entity_refs) -> belief_logits`** *(Strictly Non-Mutating)*
   - `entity_refs` contains strictly `(appearance_vec, coarse_type)` — **never** `entity_uid`.
   - **MUST NOT mutate** any field of `S` (`sha256(student.snapshot())` identical before and after). Never generates natural-language tokens.
4. **`feedback(signal, dt_info) -> UpdateRecord`**
   - Applies predeclared online gradient (`W`, `theta_opt`) and/or local plasticity (`p`, `E`) updates strictly from observable consequences.
   - Returns `UpdateRecord(loss, grad_norm, delta_W_norm, delta_p_norm, bptt_seq_evals, replay_draws, macs_breakdown, feedback_source, mod_signal=None)`.
   - **North-star observability note:** `err_mod` in `S_persistent` is strictly a **scalar local learning/eligibility control signal** (clipped pre-revelation prediction error), **not** evidence of multidimensional feelings or affect. The optional `mod_signal: Optional[Array] = None` hook in `UpdateRecord` / `S` preserves clean extensibility for future vector modulation without implementing it in Gate 0/1.
5. **`snapshot() -> LearnerSnapshot` and `restore(snapshot) -> None`**
   - Exact serialization/restoration of `S`. Verified via actual OS subprocess crash/restart tests (CPU bit-exact; MLX `max_abs_diff <= 1e-5` across both state and `>= 50` subsequent `observe`/`feedback`/`probe` updates).

## 2. Binding Online T-BPTT=8 Chronology, Delayed Credit & Compute Accounting

Per Binding Decision #2, all online gradient learners (`B3_gru_online`, `B4_gru_replay`, `S_persistent`) use **bounded truncated BPTT with `T = 8`** as the common initial default (locked after validation-only feasibility; `T = 16` allowed only as a documented validation alternative; single-step `T = 1` is diagnostic only and never silently mixed):

1. **Strict Pre-Revelation Loss Chronology (Zero Answer Leakage):**
   At an observed tick `t` where `obs_t` contains an observable consequence (e.g., `OPEN(c)` reveals contents or `X` is re-observed) that resolves a pre-revelation prediction in `P_pending`:
   - **Step A (Pre-revelation prediction):** Evaluate `hat_y_t = readout(S_{t-1}, q_t)` (or retrieve the matched pre-revelation logit from `P_pending`) **before** `observe(obs_t)` mutates `h, m, p, E`. Never compute prediction loss after `obs_t` has already been ingested.
   - **Step B (Online `feedback()` on `S_{t-1}`):** Detach (`stop_gradient`) the state at the start of the `B_bptt` window `(h_{t-T-1}, m_{t-T-1}, p_{t-T-1})`, recompute the forward pass over the `T` stored observations `[t-T .. t-1]` under current `W` (with `stop_gradient` through any local `p`/`E` updates inside the window to avoid second-order hypergradients and ensure CPU/MLX parity), backpropagate loss from `hat_y_t`, clip global grad norm, and step `W` and `theta_opt`. No gradient ever flows through future observations or evaluator-only labels.
   - **Step C (Advance state):** Call `observe(obs_t, dt_t)` using the updated `W` and append `(obs_t, dt_t, detach(S_{t-1}))` to `B_bptt`.
2. **Delayed Credit Assignment (`d > T`):**
   - `W` receives T-BPTT credit over the most recent `T` observations (`[t-T .. t-1]`, training state maintenance and readout).
   - Local plastic state `p` receives delayed credit across `d > T` via `Delta p = clip(eta_p * err_mod * E)` where `E` decays with `dt` and `err_mod` is derived strictly from the pre-revelation prediction error.
3. **Replay Sequences & Matched-Compute Accounting:**
   - `B4_gru_replay` stores **length-`T` subsequences** `(obs_{k-T+1..k}, dt_{k-T+1..k}, detach(S_{k-T}), q_k, y_k)` in `M_ep` (never single frames).
   - Every learner logs `forward_macs_obs`, `forward_macs_bptt`, `backward_macs`, `plastic_macs`, `grad_steps`, and `bptt_seq_evals` (`1` per live feedback for `B3_gru_online`/`S_persistent` vs `1 + B_rep` for `B4_gru_replay`). Compare `B4_gru_replay` on both a **MACs-matched Pareto curve** and a **matched-`bptt_seq_evals` comparator** (`B3_gru_online` given matched update budget or `B_rep` explicitly controlled).

## 3. Entire-Lifetime Continuity & From-Scratch Primary Start (Binding Decision #1)

- **Strictly from scratch:** Primary Gate 1 runs start from random initialization `W` at `t=0`, with **zero** hidden pre-lifetime warmup and **zero** pretrained encoder. Gate 0 debug/sanity runs never seed confirmatory learner states. (Any matched warmup is optional exploratory only if independently motivated.)
- **One continuous learner:** ONE instance persists across all ~10,000 observations (`Phase A → B → C → D1 → D2`) with zero hidden resets between interaction sequences.
- **Variable entity encoding without fixed ID slots:** Shared permutation-equivariant entity encoder `phi_ent(appearance_vec, coarse_type, cell_vec, open_flag) -> R^{d_e}` and order-sensitive relational readout `[q(e_a), q(e_b), h, m, read(p, e_a, e_b)]`. Never expand per-ID one-hot tables for novel entities.

## 4. Core Learners & Parameter-Count Matching Tolerance (B3)

Do **not** match hidden width `d_h` naively: because `S_persistent` carries both fast `h`, slow `m`, and plastic projections, equal `d_h` gives `S_persistent` ~1.5–2.5× more trainable parameters than `B3_gru_online`. Instead, match **total trainable parameter count `|W|`** across `B3_gru_online`, `B4_gru_replay`, and `S_persistent` within **`<= ±5%`** (e.g., sizing `d_h_fast + d_h_slow` of `S_persistent` to match `B3_gru_online` at `d_h = 128`), and report `|W|`, `|p|`, `bytes(h, m, p, E)`, and `bytes(M_ep)` separately.

1. **`B0_oracle` (Privileged Truth Ceiling) & `B_bayes_obs` (Observable-History Bayes Ceiling):** Reported separately as ceilings; never fair learners.
2. **`B1_memoryless` & `B1_time_only`:** `B1_memoryless` = current-frame MLP (`h=m=p=M_ep=None`); `B1_time_only` = validation shortcut detector receiving only `(dt_since_last_obs, observed_region)`.
3. **`B2_symbolic` (Disclosed Privileged-Rule Tracker):** Deterministic exact belief tracker over masked observations with explicitly disclosed hand-coded Rule A laws.
4. **`B3_gru_online` (Primary Strong Neural Baseline) & optional `B3_ssm_online`:** Variable-entity encoder → time-aware GRU → ordered relational readout, trained online with `T-BPTT=8` on identical feedback.
5. **`B4_gru_replay` & `B4_episodic` (Strong Anti-Straw-Man Memory Competitors):**
   - `B4_gru_replay`: `B3_gru_online` + bounded length-`T` sequence replay buffer (`cap = 512` / `2048` sequences, exact bytes logged) using **reservoir or surprise-weighted + recency-stratified eviction** (not FIFO-only).
   - `B4_episodic`: Entity-keyed episodic memory with **top-k sharpened cosine retrieval (`k=8`, calibrated temperature)** and **LRU + surprise eviction** (eliminating EXP-0007's FIFO and dense-softmax-dilution weaknesses).
   - `B4_oracle_replay` (Stage 2 diagnostic ceiling): unbounded class-balanced replay over past live feedback.
6. **`S_persistent` (Candidate Fast/Slow/Plastic Learner) + Focused Ablations:**
   - Fast `h`, slow `m` (`tau_fast : tau_slow = 1:16` pilot default), bounded local plastic weights `p` + eligibility `E`, and online `W`/`theta_opt` (`T-BPTT=8`, `|W|` matched within `±5%` to `B3_gru_online`).
   - Ablations: `S_fast_only` (`m=0`), `S_slow_only` (`h` bypassed), `S_no_plasticity` (`p=0, E=0`), `S_frozen_weights` (`W` frozen at `t=0` random init; optional secondary `S_frozen_W_postA` cloned & frozen at end of Phase A).

## 5. Backend Discipline (M5 Pro MLX + CPU Reference)
- Deterministic NumPy/CPU world, `TraceOracle`, and CPU reference learner first; verify MLX implementation against CPU reference (`max_abs_diff <= 1e-5` across state and updates) before screening/confirmatory runs. Do not import EXP-0003/4 C++ LIF engines.
