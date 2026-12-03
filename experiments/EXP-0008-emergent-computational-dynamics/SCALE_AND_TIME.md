# EXP-0008 — Native C++20 M5 Pro 6–8h Campaign, Scale & Competing-Risk Statistics

**Status:** `DESIGN ONLY — NOT RUN`  
**Target Host (verified at runtime before campaign launch):** Apple M5 Pro — 18 CPU cores (6 super + 12 performance), 20 GPU cores (Metal 4), 64 GiB unified memory, 307 GB/s published unified bandwidth; super core 128 KiB L1D / 192 KiB L1I, 16 MiB shared L2 across 6 super cores; two performance clusters with 8 MiB L2 each ([SPEC CPU2026 disclosure](https://www.spec.org/cpu2026/results/res2026q2/cpu2026-20260422-00247.html); [Apple Newsroom](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)). *Do not assume throughput from specs; calibrate empirically in Phase 1 micro-profiling.*

---

## 1. Native C++20 Engine Architecture & M5 Pro Hardware Strategy

- **Native-First Single Codebase:** Implement `SEPRS-core`, `HPF-AE-v3`, `C³-local`, the `M1` generator, circuit-breaker monitor, and campaign supervisor directly in **C++20** (`-O3`, probed Apple Silicon native flags; **no `-ffast-math`** unless IEEE-754 parity `<= 1e-6` and identical PQ ordering are proven in Preflight). Use tiny scalar C++/Python analytic fixtures (`N <= 32`) solely for unit/reference verification — never maintain a duplicate production Python engine.
- **Cache- & Bandwidth-Aware Data Layouts (64B/128B aligned):**
  - **SoA / AoSoA** for node state (`SEPRS-core`: `a, f, z_re, z_im, r[3], t_last`; `HPF-AE-v3`: `x, x_hat, e, pi, t_last`).
  - **Contiguous CSR** (`row_ptr`, `col_idx`) + **hot/cold edge split** in `HPF-AE-v3` (keep `W, V, R` hot for $K_{\text{int}}$ inference and `E^{(1..4)}` cold for plasticity ticks, halving cache traffic).
  - **Zero-Allocation Hot Loops:** Preallocated event arena + index-based `binary_heap_2ary` PQ (EXP-0004 best); fixed-capacity ring buffers (`<= 256` pre-trigger + `256` post-trigger summary frames) for rare-transition capture; per-trajectory local `xoshiro256**` / `pcg64` seeded via `SplitMix64(root_seed, cond_id, stream_id)`.
  - **ARM64 NEON** vectorization where clean (`HPF-AE-v3` 4-timescale `E^{(s)}` decay & inner relaxation, `SEPRS-core` `K_phi=4` phasors, `C³-local` tag similarity). Accelerate/Metal only if empirically proven faster with `<= 1e-5` parity on dense batched workloads (never GPU-first).
- **Concurrency Strategy (Benchmark `W in {1, 6, 12, 18}` in Phase 1):**
  - **Default: Independent Trajectory Concurrency** (`W_opt` single-threaded workers, expected `6` or `12`). Zero locks, zero super-vs-perf barrier stragglers, L2-resident at $N \le 10^4$ (`~12–25 MB`/trajectory). Note: macOS QoS is **not** hard core affinity.
  - **Exception (`N >= 10^5` single-run scaling):** Within-trajectory epoch parallelism (`metis_kway`, `d_min > 0`, windowed $\mathbf{u}$) *only* if `W > 1` shows measured sustained speedup over single-thread + parity.
- **Single Campaign Supervisor & Host Safety Guardrails:**
  - Launched under `caffeinate -i -s` after verifying AC power and `>= 10 GiB` free disk (no OS sleep-setting modifications or `sudo`).
  - Dynamic guardrails: `sum(RSS) <= 0.60 * free_RAM` (hard ceiling `38.4 GiB`), `swap_growth <= 256 MB`, thermal throttle/pause on macOS `Serious`/`Critical`, `sum(threads) <= 18`, zero unrelated heavy processes, **zero LLM polling loop**.
  - Atomic checkpoints (`tmp` + `rename()`) + append-only `.jsonl` segment logs under `$SC_ARTIFACT_ROOT/EXP-0008/<run-id>/` (small-Git: `<= 1 MiB`/file, `<= 5 MiB`/run in Git).

---

## 2. Substrate-Specific 4-Level Work Accounting (Never Conflate)

Interaction units are substrate-specific; **never claim equal scientific exposure across substrates from raw counts**. Every run logs decomposed wall time (`t_build`, `t_init`, `t_sim_pure`, `t_eval`, `t_ckpt_io`), simulated time $T_{\text{sim}}$, per-node exposure ($E/N$), and four distinct counters:

| Substrate | `n_executed` (Interaction Unit) | `n_ticks` | `n_attempted` | `n_plasticity_updates` |
|---|---|---|---|---|
| **`SEPRS-core`** | 1 causally delivered impulse | External `M1` events / mod epochs | Outgoing fan-out proposals (incl. queue drops) | Nonzero $\Delta w_{ij}$ or $\Delta \mathbf{d}_{ij}$ |
| **`HPF-AE-v3`** | 1 threshold-passing active-edge update | External `M1` macro-steps $dt$ | Inner $K_{\text{int}}$ relaxation evaluations | Nonzero $\Delta W_{ij}$ or $\Delta R_{ij}$ |
| **`C³-local`** | 1 funded SSA reaction + bounded VM exec | External `OBS` arrivals / diffusion ticks | Candidate SSA reaction draws | Nonzero tape/tag mutations (`COPY_SPLIT`/writes) |

**Controlling $(N, D, r, T)$ vs $E$ Coupling:** Holding $N, D, r, T$ fixed determines expected external input count. Therefore, scale sweeps explicitly separate **(i) Fixed-Per-Node-Exposure (`E/N = const`, scaling $T$ or total $E \propto N$)** from **(ii) Fixed-Total-Compute (`E = const`)** and **(iii) Duration Scaling (varying $T, E$ at fixed $N, D, r$)**.

---

## 3. Concrete 6–8 Hour Aggregate Wall-Clock Budget & Priority Table

**Target Aggregate Wall Time:** `7.25 hours` (**Hard Cap `<= 8.0 hours`** including implementation, preflight, profiling, overnight campaign, analysis, and PR packaging; if Phase 1 coding takes longer, shorten Phase 2 proportionally within the 8h cap and report exact elapsed breakdown).

### 3.1 Phase Breakdown
1. **Phase 1 — Native Implementation, Preflight Gate & Micro-Profiling (`60–90 min`):**
   - Build C++20 `SEPRS-core`, `HPF-AE-v3`, `C³-local`, `M1` generator, circuit breakers, and supervisor.
   - Pass **Hard Preflight Gate** (analytic/Lyapunov/conservation parity `< 1e-6`, `M_tot` exact `0` drift, 6 adversarial circuit-breaker fixtures, monitor-disabled parity, atomic OS restart parity).
   - Run 5-minute `W in {1, 6, 12, 18}` micro-profiler $\to$ lock `W_opt` (est. `~10` effective workers) and calibrated `n_executed/s`.
2. **Phase 2 — Unattended Overnight Discovery Campaign (`~330–360 min` = `5.5–6.0h`, `~3,450 worker-min` @ `W_opt=10`):**
   - Allocated **40% `SEPRS-core` / 32% `HPF-AE-v3` / 28% `C³-local`**, including size ladders, matched mechanistic nulls, and **at least one genuinely long uninterrupted lifetime per substrate**:

| Priority | Substrate (Share) | Condition / Scale `(N or |V|, D, E_target)` | Root Seeds (`K`) | Scaling Mode | Est. Worker-Min | Wall @ `W=10` |
|---|---|---|---|---|---:|---:|
| **P1** | **`SEPRS-core` (~40%)** | `N in {10^3, 10^4}`, `D=16`, `E=10^7..10^8` | `K=10` | Fixed `E` & Fixed `E/N=10^4` | `450` | `~45 min` |
| **P2** | **`SEPRS-core`** | `N=10^5`, `D=16`, `E=10^8..10^9` | `K=5` | Fixed `E/N=10^4` | `450` | `~45 min` |
| **P3** | **`SEPRS-core` (Long)** | `N=10^4, D=16, E=10^9..10^{10}` (uninterrupted) | `K=2` | Duration scaling | `180` | `~18 min` (`90m` single-core) |
| **P4** | **`SEPRS-core` Nulls** | Frozen-plasticity, shuffled-`M1`, clamped-mod (`N=10^4`) | `K=5` each | Matched `(N,D,r,T)` | `300` | `~30 min` |
| **P5** | **`HPF-AE-v3` (~32%)** | `N in {10^3, 10^4}`, `D=16`, `E=10^7..10^8` | `K=10` (`10^3`), `K=6` (`10^4`) | Fixed `E` & Fixed `E/N` | `420` | `~42 min` |
| **P6** | **`HPF-AE-v3` (Long)** | `N=10^4, D=16, E=5×10^8` (uninterrupted) | `K=2` | Duration scaling | `240` | `~24 min` (`120m` single-core) |
| **P7** | **`HPF-AE-v3` Nulls** | Frozen, rank-1 scalar mod, passive-decay V1, shuffled | `K=5` each | Matched `(N,D,r,T)` | `440` | `~44 min` |
| **P8** | **`C³-local` (~28%)** | `|V| in {16, 64, 256}` (`P_max=64`), `E=10^6..5×10^7` | `K=10` (`16,64`), `K=4` (`256`) | Fixed `E/|V|` & Fixed `E` | `450` | `~45 min` |
| **P9** | **`C³-local` (Long)** | `|V|=64, P_max=64, E=10^8` (uninterrupted) | `K=2` | Duration scaling | `180` | `~18 min` (`90m` single-core) |
| **P10** | **`C³-local` Nulls** | Random-mutation, frozen-tape, decoupled-mod (`|V|=64`) | `K=5` each | Matched `(|V|,r,T)` | `340` | `~34 min` |
| **Total** | **100%** | **Logarithmic checkpoints `10^4..10^9+`** | — | — | **`3,450`** | **`~345 min (5.75h)`** |

*(All `E_target` values are calibrated to Phase 1 measured `n_executed/s` so wall time stays within budget; flat early trajectories continue cleanly to their predeclared horizon. Dense $N=10^5$ float32 (`> 45 GB`) is disallowed.)*

3. **Phase 3 — Post-Run Analysis, Cloned-Checkpoint Interventions & PR Packaging (`30–40 min`):** Compute Aalen-Johansen CIFs, BH-FDR, Clopper-Pearson bounds, run cloned-checkpoint causal interventions (`I0–I8`) and read-only functional probes on saved pre/post-transition and terminal checkpoints, write `REPORT.md`, and open ONE execution PR.

---

## 4. Circuit-Breaker Budget Reallocation & Competing-Risk Survival Statistics

### 4.1 Preregistered Deterministic Reallocation Policy
When a trajectory terminates early via a certified circuit breaker (`ABSORBING_EXTINCTION`, `PROVEN_FIXED_POINT`, `PROVEN_CYCLE`, `INVALID_NUMERIC`, or `RESOURCE_LIMIT`):
1. Persist full atomic checkpoint, predicate version, canonical witness/certificate, exact counters, and stop reason.
2. Release its worker slot immediately and pull the next item from a **pre-registered deterministic FIFO reallocation queue**: (a) next unstarted independent root seed in the active cell (up to `K_max = 15`), else (b) next planned scale/duration cell in `P1–P10`.
3. **Hard Prohibitions:** **NEVER** terminate `SUSPECTED_STAGNATION` or flat valid trajectories; **NEVER** restart the same `(seed, condition)` from scratch to hide extinction; **NEVER** reallocate selectively to "best apparent score." Log both intended and actual budget allocations in `REPORT.md`.

### 4.2 Two-Tier Null Calibration & Competing-Risk Survival Analysis
- **Two-Tier Null Calibration (Fixing the R5 Sample-Size Trap):**
  - *Tier 1 (Threshold Calibration):* Generate **$n \ge 300$ cheap surrogate/window nulls** (phase-randomized / AR(1) / frozen-window blocks) per substrate so empirical per-window false-alarm rate $\alpha_{\text{cal}} \le 0.01$ has a legitimate one-sided 95% Clopper-Pearson upper bound $\le 0.01$ (`0/299`).
  - *Tier 2 (Full-Scale Dynamic Nulls):* Run `K = 5–10` matched dynamic nulls (`P4, P7, P10`) and report their **exact Clopper-Pearson 95% upper bounds** (`0.451` at `K=5`, `0.259` at `K=10`) — never claiming $\alpha \le 0.01$ from `K=10`.
  - Apply **Benjamini-Hochberg FDR ($q \le 0.05$)** across all `(substrate, N, D, regime)` cells; report raw $p$-values and total family size $M_{\text{tests}}$.
- **Competing-Risk Survival Analysis (Aalen-Johansen):** Because `ABSORBING_EXTINCTION`, `PROVEN_CYCLE`, and `INVALID_OR_RESOURCE` preclude observing a future `TRANSITION`, naive Kaplan-Meier is biased upward. Report **Aalen-Johansen Cumulative Incidence Functions (CIF)** $\hat{F}_k(E)$ and cause-specific hazards across all five mutually exclusive outcomes: `{TRANSITION, ABSORBING_EXTINCTION, PROVEN_CYCLE, INVALID_OR_RESOURCE, ADMINISTRATIVE_CENSOR}`, with 95% CIs via **root-seed cluster bootstrap** (checkpoint forks never count as independent seeds). Nonstationary hazards and long-tailed waiting times are explicitly accommodated; do not assume exponential waiting times or demand narrowing transition widths alone to classify a transition.
