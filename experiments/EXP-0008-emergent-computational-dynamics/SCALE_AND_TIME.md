# EXP-0008 — Scale, Time, Hardware Budgets & Rare-Event Methodology

**Status:** `DESIGN ONLY — NOT RUN`  
**Primary Host (verified):** Apple M5 Pro — 18 CPU cores, 20 GPU cores (Metal 4), 64 GiB unified RAM (`60%` safety cap = `38.4 GiB`).  
**Secondary Optional Host:** Always-on Linux mini PC — ~16 GiB RAM (CPU-only safe baseline; `60%` preflight cap `~6.8–9.6 GiB`; no Vulkan assumed).

---

## 1. Calibrated Empirical Baseline from EXP-0001–0006

All projections are anchored to measured SynapticContinuum runs (no speculative GPU assumptions):

| Source | Engine / Regime | Measured Throughput / Wall Time | Measured Memory | Empirical Constraint for EXP-0008 |
|---|---|---|---|---|
| **EXP-0001** (PyTorch CPU) | `TraceBank` ($B=8$) vs `TimeAwareGRU` ($N=128$) | `30.1s` vs `6.8s`/seed (**4.4× slower** sparse Python) | `0.041` vs `0.218` MiB weights | Sparse gather/scatter in Python/PyTorch is dispatch-bound; use NumPy/C++ for sparse loops. |
| **EXP-0002** (Python) | Lazy event-driven vs Dense Sync ($dt=0.05$) | `4.31×` faster at $f=0.01$; `0.57×` (slower) at $f=1.0$ | `TraceBank`: `63.8×` less RAM than Ring | Event-driven wins only at low occupancy $f$. |
| **EXP-0003** (C++20 `-O3`) | `cpp_literal` / `cpp_owner` ($N=10^5, 10^6$) | `34.5×–84.4×` pure sim speedup; $N=10^6, f=0.01$: `3.9M ev/s` | $N=10^6, D=16$: `230.4 MB` CSR, `515.8 MB` peak RSS | Matched-fidelity ($dt=0.010$) sparse-vs-dense crossover is **$f^* \approx 0.06\text{–}0.08$** (not 20–25%). |
| **EXP-0004** (C++20 + OpenMP) | `N=10^5..10^7`, `D=4..16`, `metis`/`leiden` | `N=1M` sustained: **`21.54M ev/s`** ($W=6$); `N=10M, D=16`: `15.83M ev/s`; `binary_heap_2ary` best | `N=100k, L=16`: `32.8 MB`; `N=3M, D=16`: `2.08 GB` RSS; `N=10M, D=16`: `6.49 GB` RSS | `metis`/`leiden` cut cross-region events by **85%** (`77.8% → 11.7%`). Relaxation $\epsilon \ge 0.5$ collapses temporal discrimination (`100% → 50%`). |
| **EXP-0006** (M5 Pro) | `B3_gru_online`, batch=1, `d_h=128` | NumPy CPU: **`6,213 obs/s`**; MLX GPU: **`1,616 obs/s`** (**3.85× slower**) | `0.485 GiB` peak RSS | Metal dispatch overhead dominates small batch=1 online stepping; **~96%** of Gate 0 wall time was brute-force Bayesian filtering. |

**Hardware Routing Policy:**
1. **Track A (`N <= 128`, batch=1):** Pure Python/NumPy CPU (exact reference implementation, `0.0` digest parity). Never default to MLX/GPU for batch=1 small models.
2. **Track B Sparse (`N >= 10^3`, active fraction $f < 0.06\text{–}0.08$, $d_{\min} > 0$):** Native C++20 (`-O3`, `binary_heap_2ary`, `csr_direct_flat`, `openmp_epoch` + `metis_kway` partitioning), verified bit-exact against Track A reference at $N \le 128$.
3. **Dense / Batched GPU (MLX) Only If Proven:** Use only when empirical $f \ge 0.08$ or batched dense ops (`batch >= 32`) demonstrate BOTH a measured wall-clock win AND CPU/GPU numerical parity (`max_abs_diff <= 1e-5`).

---

## 2. Two Complementary Tracks & Logarithmic Scale Ladders

- **Track A — Microscopic Mathematical & Mechanistic Validation (`N = 1..128`):** Decisive local falsifiers: exact analytical decay parity (`< 1e-6`), boundedness/conservation invariants (no NaN/Inf, weight/energy/trace caps under silence & burst drive), local plasticity sign/magnitude, causal ordering (`seq_id` tie-break, $d_{\min} > 0$, zero backward-time events), bit-exact non-mutating probe check (`sha256` equality), and live 2-process OS subprocess restart parity. **A Track A failure in local invariants blocks Track B.**
- **Track B — Collective & Developmental Longitudinal Exploration:**
  - **Size Ladder ($N$):** $\{10^2, 10^3, 10^4, 10^5\}$ (with $N=10^6$ gated on M5 Pro 64 GiB *only* if $N=10^5$ passes stability/null gates and stays $< 50\%$ RAM). Degree $D \in \{4, 16, 64\}$ (default `16`).
  - **Event Budget Ladder ($E$, executed causal interactions):** $\{10^4, 10^5, 10^6, 10^7, 10^8\}$ (with $10^9$ strictly conditional on PI approval and C++20 `SEPRS-v2` throughput verification). These are **planning ranges**, never biological analogues or mandatory thresholds (cf. BFF's substrate-specific ~15M).
  - **Population vs. Replicate Separation:** Interacting substrate size $N$ (or site count $|V|$) is scaled independently of independent-seed replicate count $K_{\text{seeds}}$ (never conflate $K$ parallel forks of one checkpoint with $K$ independent seeds).

### 2.1 Four-Level Work Accounting (Never Conflate)
Every substrate defines an **interaction** precisely and logs four distinct counters plus decomposed wall time (`t_build`, `t_init`, `t_sim_pure`, `t_eval`, `t_telemetry_ckpt`):
1. `n_ticks` / `n_epochs`: scheduler synchronization barriers or discrete observation ticks.
2. `n_attempted`: proposed interactions, fan-out edge traversals, or candidate SSA reactions.
3. `n_executed`: causally delivered impulses (`SEPRS-v2`), threshold-passing relaxation updates (`HPF-AE-v2`), or funded VM executions (`C³-local`).
4. `n_plasticity_updates`: nonzero durable weight, phase-shift, modulation-weight, or tape mutations.

### 2.2 Controlling Scaling Confounds & Asynchronous Scheduling Bias
- **Fixed per-element exposure:** Hold degree $D$ and per-node sensory rate $r$ constant while scaling $N$ (total events scale $\propto N \cdot T_{\text{sim}}$).
- **Fixed total compute:** Hold `n_executed` constant across $N$ (isolates capacity/dilution from total experience).
- **Independent duration scaling:** Vary $T_{\text{sim}}$ and $E$ at fixed $(N, D, r)$ to separate waiting-time accumulation from finite-size $N$ effects.
- **Scheduling bias & ordering invariance:** Every Track B engine must pass (a) `W=1` serial vs `W=K` parallel PDES parity (exact when $d_{\min} > 0$), (b) random node-ID and CSR edge-order permutation invariance, and (c) explicit test of any lookahead/relaxation tolerance $\epsilon$ (EXP-0004 proved $\epsilon \ge 0.5$ destroys temporal discrimination).

---

## 3. Realistic Per-Substrate Throughput & Memory Estimates

*Critique-adjusted from EXP-0004's `~20M ev/s` minimal integrate-and-fire ceiling:* Blinded review correctly flagged that EXP-0004 lacked transcendental decay math, phasor rotations, multi-timescale eligibility arrays, inner relaxation loops, and VM execution. Applying realistic slowdown factors (**3–8×** for `SEPRS-v2`, **10–30×** for `HPF-AE-v2`, **50–200×** for `C³-local`):

| Substrate & Regime (`D=16`) | Estimated Throughput (C++20 M5 Pro / Linux 6C) | State + CSR RAM ($N=10^4$ / $10^5$) | Peak RSS ($N=10^5$) | Atomic Ckpt ($N=10^5$) | Wall Time: $E=10^7$ | Wall Time: $E=10^8$ | Wall Time: $E=10^9$ | Host Feasibility |
|---|---|---|---|---|---|---|---|---|
| **EXP-0004 Ref (minimal I&F)** | `~15–21M ev/s` (measured) | `3.3 MB` / `33 MB` | `~120 MB` | `~40 MB` | `~0.5–0.7 s` | `~5–7 s` | `~50–70 s` | Reference ceiling only |
| **`SEPRS-v2` (sparse C++20)** | **`~2.5–6.0M ev/s`** (3–8× slower) | `~12 MB` / `~120 MB` | `~260 MB` | `~130 MB` | `~1.7–4.0 s` | `~17–40 s` | **`~2.8–6.7 min`** | Both hosts easily |
| **`HPF-AE-v2` (sparse C++20, 7 edge arrays + $K_{\text{int}}$)** | **`~0.5–2.0M` edge-ups/s** (10–30× slower) | `~25 MB` / `~250 MB` | `~550 MB` | `~260 MB` | `~5–20 s` | **`~50 s–3.3 min`** | `~8–33 min` (edge-ups; `1–3 hr` full events) | Both hosts up to $10^8$; M5 Pro for $10^9$ |
| **`C³-local` (SSA + bounded VM, C++20)** | **`~100k–400k` int/s** (50–200× slower) | `~5–20 MB` ($|V|\le 10^3$) | `~150 MB` | `~30 MB` | `~25–100 s` | `~4–17 min` | `~0.7–2.8 hr` | Both up to $10^7$; M5 Pro only for $\ge 10^8$ |
| **Python/NumPy Track A (`N <= 128`)** | `~2k–6k` steps/s (measured EXP-0006) | `< 5 MB` | `~0.4–0.5 GB` | `< 2 MB` | `~30–80 min` (don't run $10^7$ in Py) | N/A | N/A | Track A (`<= 10^5` steps) only |
| **Dense `N=10^5` (`N^2` float32)** | Memory-bandwidth bound | `~40 GB` weights | `> 45 GB` | `~40 GB` | **OOM Linux**; exceeds M5 60% cap | Infeasible | Infeasible | **Disallowed** (use sparse!) |

*(All C++20 estimates are marked **PREDICTION** until calibrated in `WP-02` microbenchmarks; single heavy process policy enforced at all times.)*

---

## 4. Persistent Longitudinal Runs, Rare Events & Right-Censoring

### 4.1 Non-Mutating Telemetry, Atomic Checkpoints & Lineage
- **Non-mutating probes:** Bit-exact `sha256(S_before) == sha256(S_after)` is enforced in **Track A** unit/CI tests ($N \le 128$). In **Track B** ($N \ge 10^4$), hot-loop hashing of `100+ MB` states would violate the `10%` telemetry budget; instead, Track B uses `const`-enforced read-only C++ views plus periodic sampled digest spot-checks (`<= 1%` overhead).
- **Bounded streaming summaries:** Fixed-memory Welford mean/variance, P²/t-digest quantiles, and bounded ring buffers — zero $O(T)$ trace arrays in RAM. Telemetry I/O capped at `< 10%` of wall time.
- **Full-state atomic checkpoints:** Written via `tmp` + `os.replace` outside Git (`$SC_ARTIFACT_ROOT/EXP-0008/<run-id>/`), containing substrate state, traces, plasticity/modulation state, scheduler PQ/watermarks, `seq_id`/clock, and `rng.bit_generator.state`, stamped with `schema_version`, `config_hash`, `git_commit_sha` (`git_dirty: false`), and input-stream SHA-256.
- **Branch lineage & matched restarts:** Forks from a shared checkpoint (e.g., matched frozen vs continued plasticity controls) are **correlated trajectories**, never independent seeds. Survival curves and confidence intervals cluster strictly by root seed (`n_independent = n_roots`).

### 4.2 Predeclared Qualitative-Transition Detection & False-Alarm Calibration
To avoid retrospectively cherry-picking visually interesting runs or defining thresholds post hoc:
1. **Two complementary predeclared detectors** (addressing the blinded critic's missed-emergence warning):
   - *Functional Transition Detector:* Joint threshold requiring sustained structural assembly recurrence $P_{\text{asm}} > \theta_1$ **AND** held-out functional gain above trivial/memorization baseline $\Delta_{\text{func}} > \theta_2$ **AND** bounded activity $r \in [r_{\min}, r_{\max}]$ for $\ge W_{\text{persist}}$ consecutive windows.
   - *Latent Reorganization Detector (secondary, exploratory-flagged):* Structural/cross-scale reorganization persisting $\ge W_{\text{persist}}$ windows (or itinerant coalition turnover measured via windowed subspace recurrence) that is subsequently probed by targeted causal perturbation.
2. **Null Calibration & Multiple-Testing Control:** Calibrate $(\theta_1, \theta_2, W_{\text{persist}})$ on four matched nulls—(1) frozen-plasticity, (2) matched-entropy noise, (3) time/order-shuffled input, and (4) size-matched random graph—such that empirical false-alarm rate is $\alpha \le 0.01$ per run-horizon, **with Benjamini-Hochberg FDR control ($q \le 0.05$)** across any $(N, D, \text{regime})$ grid sweep.

### 4.3 Right-Censored Survival Analysis & Mechanism Disambiguation
- **Survival & Censoring:** Model time-to-transition $T_{\text{trans}}$ across $K$ independent seeds up to censoring budget $E_{\max}$ using **Kaplan-Meier** $\hat{S}(E)$ and **Nelson-Aalen** cumulative hazard $\hat{H}(E)$ with bootstrap CIs.
- **Zero-Transition Reporting:** If `0` of $K$ independent seeds transition by $E_{\max}$, report the exact **Clopper-Pearson 95% upper bound** $p_{\text{upper}} = 1 - 0.05^{1/K}$ ($K=5 \implies 0.451$; $K=10 \implies 0.259$; $K=20 \implies 0.139$) conditioned strictly on $(N, D, E_{\max}, \text{regime})$. **Never claim impossibility from a finite censored run.**
- **Disambiguating Transition Types:**
  - *Phase transition:* Transition width narrows with $N$; susceptibility peaks sharpen; post-transition order parameter survives perturbation and nulls.
  - *Finite-size crossover:* Smooth midpoint shift $\propto N^{-\alpha}$ without sharp susceptibility peak.
  - *Rare waiting-time event:* Approximately exponential waiting-time distribution at fixed $N$; rate scales with cumulative interaction attempts $E$, not sharp $N$ threshold.
  - *Saturation / runaway / telemetry artifact:* Hits clipping or $B_{\max}/Q_{\max}$ ceiling, vanishes when readout/telemetry is disabled, or reproduces in noise/frozen controls.

### 4.4 Staged Budgets & Stop Criteria (Stopping a Run vs. Rejecting a Mechanism)
- **Stop a Run (Operational Safety — does NOT reject the mechanism):** Peak RSS $> 60\%$ available RAM (`38.4 GiB` M5 Pro; `6.8–9.6 GiB` Linux) or swap growth $> 256$ MB; any NaN/Inf; PQ backlog $> Q_{\max}$ (runaway cascade); telemetry I/O $> 10\%$ wall time; predeclared wall-clock cap reached (checkpoint and report right-censored).
- **Reject a Mechanism (Scientific Falsification):** Fails Track A analytical/conservation invariants; fails to beat frozen-plasticity, noise, or shuffled nulls across staged budget; fails causal ablation/transplant; or Clopper-Pearson upper bound at $K \ge 10$ falls below predeclared minimum viable rate under verified local correctness.
- **Long-Duration Campaign Policy:** Any run exceeding `30 min` wall time or `E > 10^8` requires **explicit PI approval**, single heavy process only, host thermal/memory guardrails, and exact observed progress accounting.
