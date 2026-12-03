# EXP-0006 — Student State Contract, Online Plasticity, and Fair Baselines

**Status: DESIGN ONLY / NOT RUN (refreshed 2026-12-03 for Gate 0 & Gate 1).**
Do not select a neural architecture by aesthetics or assume biological fidelity is required. Every learner in EXP-0006 implements the **exact same observable I/O interface**, receives **identical observation and feedback streams**, and exposes its full persistent state for deterministic checkpointing and surgical ablation.

## 1. Formal Learner State and API Contract

Every learner (candidate persistent student and neural/episodic baselines alike) maintains an explicit typed state tuple:

```text
S = (h, m, p, W, theta_opt, M_ep, E, rng, step_meta, schema_version)
```

| Component | Meaning | Evolves When? | Reset-Ablation Target |
|---|---|---|---|
| `h` | Fast working state (active recurrent representation) | Every `observe()` (and `evolve()` in Gate 3) | `reset_fast_h_retain_weights` |
| `m` | Slow latent state (longer timescale context / consolidated summary) | Every `observe()` with slower leak/gate rate (`tau_slow`) | `reset_slow_m_retain_weights` |
| `p` | Optional local plastic weights / fast associative matrix (e.g., Hebbian / Oja / gated outer-product) | `observe()` and/or `feedback()` via local three-factor rule | `reset_plastic_opt_retain_memory` |
| `E` | Optional local eligibility traces (decaying pre/post activity traces) | Every `observe()` (decays with `dt`); consumed by `feedback()` | `reset_plastic_opt_retain_memory` |
| `W` | Trainable neural network parameters (encoders, recurrence, readout) | `feedback()` via online gradient step (frozen in `S_frozen_weights`) | `full_reset` |
| `theta_opt` | Online optimizer state (e.g., AdamW `m_t, v_t, step` or SGD momentum) | Every online gradient update to `W` | `reset_plastic_opt_retain_memory` / `full_reset` |
| `M_ep` | Bounded explicit episodic store (keys, values, timestamps, salience/LRU metadata) | `observe()` / `feedback()` in replay/episodic models (`None` otherwise) | Explicitly budgeted in bytes |
| `rng` | Deterministic PRNG state (e.g., NumPy `BitGenerator` / MLX key) | Any stochastic sampling / replay draw | Included in `snapshot()` |
| `step_meta` | `(world_tick, lifetime_obs_count, student_update_count, grad_steps, plastic_steps)` | Monotonically updated | Logged & hashed |

### Exact Method Signatures & Semantics
1. **`observe(obs_event, world_tick) -> obs_pred_logits`**
   - Consumes a single masked `ObservationEvent` (variable-length visible entities, visible action, `dt_since_last_obs`).
   - Updates `h`, `m`, and (if enabled) eligibility trace `E` / local plastic read-write `p` / episodic buffer insertion `M_ep`.
   - Does **not** perform a hidden gradient update unless an explicitly declared self-supervised next-observation online loss is active (and identically active across compared online learners).
2. **`evolve(delta_ticks, policy) -> None`** *(Deferred to Gate 3; no-op / disabled `k=0` in Gate 0 and Gate 1)*
   - In Gate 0 and Gate 1, elapsed time `dt` is passed explicitly as a feature `[dt, log(1+dt)]` (and analytical decay on `m`/`E` where defined) with **zero** unscheduled free-running internal ticks.
3. **`probe(query_type, entity_refs) -> belief_logits`** *(Strictly Non-Mutating)*
   - Queries relational beliefs (`direct_inside(e1, e2)`, `transitive_inside(e1, e2)`, `at_region(e1, r)`, `accessible(e1)`, `next_obs`) given entity appearance references.
   - **MUST NOT mutate** `h`, `m`, `p`, `W`, `theta_opt`, `M_ep`, `E`, or `rng`. Enforced by cryptographic state-hash equality check before and after every probe call in unit tests and evaluation runs.
   - Never generates natural-language tokens.
4. **`feedback(signal, world_tick) -> UpdateRecord`**
   - Applies the predeclared online learning update from an allowed, simulator-grounded training feedback event (e.g., observed outcome when a closed container is opened or a train-stream probe is resolved).
   - **Distinguish two plasticity mechanisms cleanly:**
     - **Online gradient updates (`W`, `theta_opt`):** Bounded truncated-BPTT or single-step online gradient update (gradient norm clipped, fixed or scheduled online LR) applied to `W` and `theta_opt`. **GRU/SSM baselines receive the exact same feedback events and online gradient budget.**
     - **Local plasticity (`p`, `E`):** Three-factor eligibility-gated local update (`Delta p = eta_p * mod_signal * E`, bounded/decayed to prevent runaway norms) without requiring full backpropagation through long histories.
   - Returns an `UpdateRecord` logging `world_tick`, `loss`, `grad_norm`, `delta_W_norm`, `delta_p_norm`, `feedback_source`, and `replay_draws`.
5. **`snapshot() -> Checkpoint` and `restore(checkpoint) -> None`**
   - Serializes the complete state tuple `S` plus world cursor/RNG metadata with SHA-256 digest.
   - Deterministic CPU reference must achieve **bit-exact** parity between an uninterrupted run and a crash+restore run; MLX backend must document and verify parity within a predeclared numerical tolerance (e.g., `max_abs_diff <= 1e-5` on logits).

## 2. Variable Entity Identity & Composition Without Fixed ID Slots

EXP-0006 forbids fixed per-entity-ID one-hot input slots or expanding trainable weight matrices to accommodate held-out entities:
- **Shared entity encoder:** A single shared MLP `phi_ent(appearance_vec, cell_vec, open_flag) -> R^{d_e}` encodes every visible entity in `ObservationEvent`.
- **Relational query readout:** To score `direct_inside(e_a, e_b)` or `at_region(e_a, r)`, the readout takes the ordered pair `[q(e_a), q(e_b), h, m, read(p, e_a, e_b)]` (note order sensitivity so `(e_a, e_b)` != `(e_b, e_a)`).
- **Dynamic entity-keyed working slots (optional shared mechanism):** Where slot memory is used, slots are indexed dynamically by encoded `appearance_vec` via attention/key-matching (bounded capacity `K_slots` with LRU eviction and explicit resident-byte accounting), using identical weights `W` regardless of how many novel entity appearances arrive in Phase C/D or Gate 5.

## 3. Entire-Lifetime Continuity (Anti-Batch-Reset Rule)

Following EXP-0007's finding that 9-step reset episodes cannot test continual learning:
- In Gate 1, **ONE learner instance** is initialized at `t=0` and runs continuously across all ~10,000 observations (`Phase A → B → C → D`).
- There are **no** silent resets of `h`, `m`, `p`, `W`, `theta_opt`, or `M_ep` between interaction sequences.
- Optional brief **Gate 0 / pre-lifetime warmup** (if used to stabilize initial random encoders) must be identically applied to all compared neural learners, strictly separated from Gate 1 lifetime curves, and tested alongside a zero-warmup from-scratch condition.

## 4. Core Learner & Baseline Specifications

All neural learners target matched parameter counts (`d_h = 128` pilot default; screening `[64, 128, 256]`) and report exact parameter bytes, explicit episodic memory bytes, FLOPs/step, and wall time.

1. **`B0_oracle` (Privileged Ceiling):** Reads hidden world truth directly. Never plotted or claimed as a fair learner.
2. **`B1_memoryless`:** Shared entity encoder + pooling + MLP readout operating strictly on the current `ObservationEvent` (`h = m = p = M_ep = None`). Updated online with identical `feedback()` calls.
3. **`B2_symbolic` (Disclosed Privileged-Rule Tracker):** Deterministic exact Bayesian/symbolic belief tracker over visible observations using **explicitly disclosed** hand-coded Rule A transition laws (and optionally a Rule-A/B hypothesis-tracking variant). Clearly labeled as privileged domain knowledge, not a learned neural baseline.
4. **`B3_gru_online` (Primary Strong Neural Baseline) & optional `B3_ssm_online`:**
   - Variable-entity attention-pooled encoder → time-aware GRU (`h_t = GRU(x_t, dt_t, h_{t-1})`) → ordered relational readout.
   - Receives **identical** `observe()` and `feedback()` online gradient updates (`W`, `theta_opt`) across the full lifetime, with matched `d_h` and optimizer budget.
5. **`B4_gru_replay` & `B4_episodic` (Strong Memory & Replay Competitors — Anti-Straw-Man):**
   - Explicitly designed to avoid EXP-0007's FIFO-eviction and dense-softmax-dilution weaknesses:
   - **`B4_gru_replay`:** `B3_gru_online` + bounded replay buffer `M_ep` (e.g., `cap = 512` or `2048` transitions, exact bytes logged) using **reservoir sampling or surprise-weighted + recency-stratified eviction** (not FIFO-only). On each `feedback()`, draws `B_rep` replayed transitions alongside the live feedback event (total gradient budget explicitly logged and compared against matched-update `B3_gru_online`).
   - **`B4_episodic`:** Entity-keyed episodic memory with **top-k sharpened cosine retrieval (`k=8`, learned/calibrated temperature)** and **LRU + surprise eviction** (not FIFO-only, not dense softmax over 1k+ distractors).
   - **`B4_oracle_replay` (Gate 1 upper-bound comparator):** Unbounded/class-balanced replay buffer over all past train feedback, bounding how much A→B→A forgetting is solvable by replay alone.
6. **`S_persistent` (Candidate Fast/Slow/Plastic Learner) + Ablations:**
   - Same variable-entity encoder and ordered relational readout as `B3_gru_online`.
   - **Fast working state `h`:** Gated recurrent update tracking immediate occluded state.
   - **Slow latent state `m`:** Multi-timescale leaky/gated state (`tau_fast : tau_slow = 1:16` pilot default) designed to persist relational context across gaps and phase shifts.
   - **Local plastic state `p` + eligibility `E`:** Bounded low-rank/associative fast weights updated via three-factor rule `Delta p = clip(eta_p * err_mod * E)` with weight decay, read out via entity-conditioned key-value projection.
   - **Online weights `W` + `theta_opt`:** Updated identically to `B3_gru_online` on `feedback()`.
   - **Focused ablations:** `S_fast_only` (`m=0`), `S_slow_only` (`h` bypassed), `S_no_plasticity` (`p=0, E=0`), `S_frozen_weights` (`W` frozen after optional warmup; tests whether `h/m/p` alone can adapt).

## 5. Implementation Backend Discipline (M5 Pro MLX + CPU Reference)

- **Step 1 (Gate 0 & Gate 1 reference):** Pure deterministic Python/NumPy world + oracle, and a minimal CPU reference student/baseline to verify exact math, gradient/plasticity updates, and bit-exact `snapshot()/restore()`.
- **Step 2 (Gate 1 acceleration):** Native **MLX (`mlx.core`, `mlx.nn`)** implementation on Apple Silicon M5 Pro (64 GiB unified RAM), verified against the CPU reference on identical seeds/streams before running multi-seed campaigns.
- **No premature C++ port:** Do **not** import EXP-0003/4 C++ LIF engines; native C++ is unnecessary at `d_h = 128` on M5 Pro MLX and risks importing wrong experimental semantics.
