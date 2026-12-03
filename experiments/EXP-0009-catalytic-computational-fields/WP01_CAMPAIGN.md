# EXP-0009 (C³-F) — WP-01 Campaign Matrix, Budgets, Controls & Adaptive Plan

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN`  
**Execution Envelope Proposal:** **7.0 h nominal / 8.0 h hard cap** (Apple M5 Pro, AC power, strictly non-concurrent with active EXP-0008 and non-concurrent with independent K2 MLX pilot).  
**Machine-Readable Config:** [configs/wp01_campaign_manifest.yaml](configs/wp01_campaign_manifest.yaml).

---

## 1. Track A — Microscopic Correctness & Expressibility Gate (0.50 h Preflight)

**Mandatory Gate:** 100% of Track A fixtures (`A1–A7`) must pass before any Track B compute is spent. A biological null is acceptable; a broken law, race, or conservation violation is not.

| Fixture | Target Law | Exact Setup & Controls | Quantitative Pass Criterion |
|---|---|---|---|
| **`A1_BFF_KNOWN_REP`** | F1 (`bff_heads` & `bff_noheads`) | Seed `T_rep` (`[0x80, 0x40, '.', '[', '}', '>', '.', ']', 0x01*55, 0x00]`) paired against 64 random partner tapes ($\mu=0$, `fuel=8192`). | Exact 64-byte daughter copy in 1 encounter (`368` steps); **100% bit-identical** CPU-parallel vs Metal-F1 across 1,000 epochs. |
| **`A2_FUEL_EXHAUST`** | F1 | Seed infinite-loop partial-copy tape (`+.[+.]` exceeding `fuel=8192`). | Clean halt at exactly `8192` steps; exact partial write count matches CPU reference bit-for-bit. |
| **`A3_POISON_RECOVER`** | F1 | All-zero poisoned soup + 1% seeded `T_rep`, $\mu=0$ vs $\mu=1/4096$. | $\mu=0$ preserves exact causal write-origin telemetry; $\mu=1/4096$ logs exact exogenous mutation byte origins. |
| **`A4_DISJOINT_WRITE_RACE`** | F1 & F3 | Run $10^3$ epochs on $64\times 64$ grid across `TILE_CELLS` $\in \{64, 128, 256\}$ and shifted tile origin `(0,0)` vs `(3,5)`. | **Bit-identical** final state for F1; max abs diff $\le 10^{-5}$ for F3 across all tile layouts and threadgroup sizes. |
| **`A5_CONSERVATION_LEDGER`** | F3 + Base C static overlap | $64\times 64$ F3 grid with overlapping $8\times 8$ stride-4 regions (`q_ir`), active `PROJ_LR`/`DIFFUSE_NBR`/`WRITE_BLOCK4` for $10^4$ steps. | $|\Delta R_{\text{total}} - (\text{inflow} - \text{dissipation} - \text{exec\_cost})| < 10^{-5}$ vs CPU-FP64; zero duplicate resource entitlement from overlap; `nan_count == 0`. |
| **`A6_F3_SENSOR_ACTUATOR`** | F3 positive & negative controls | $32\times 32$ grid, 4-cell sensor strip ($x=0$) $\to$ 3-op relay $\to$ 4-cell actuator ($x=3$) vs (i) severed link at $x=2$ and (ii) zero input. | Positive control $>95\%$ delayed stimulus match ($y_{t+4} = s_t$); both negative controls at chance ($50\% \pm 5\%$). |
| **`A7_CHECKPOINT_MONITOR_PARITY`** | F1 & F3 | Save atomic checkpoint mid-run, restart in fresh OS process, compare against continuous run AND compare `ENABLE_TELEMETRY=0` vs `1`. | Bit-identical discrete state (F1); $\le 10^{-5}$ short-horizon FP32 parity (F3); zero RNG consumption by telemetry. |

### Preflight Profiling & Law Calibration (Included in 0.50 h Gate, $\le 10$ min)
1. Discover & log `MTLDevice` limits (`maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, `maxThreadgroupMemoryLength`).
2. Benchmark warm sustained encounters/sec across $N \in \{1024, 16384, 65536, 131072, 1048576\}$ and `TILE_CELLS` $\in \{64, 128, 256\}$ for: (i) inert F1, (ii) **replicator-saturated F1** (`A1` scaled to $N$, worst-case SIMD divergence!), and (iii) active F3 — checking `tape[128]` register spill vs `threadgroup` staging.
3. Apply the **CPU/Metal Crossover Rule** ([WP01_METAL_DESIGN.md](WP01_METAL_DESIGN.md) §6): route each arm (`D1–D4`) to Metal only if $N \ge 65{,}536$ AND sustained Metal encounters/sec $\ge 3\times$ 12-core C++20 CPU at matched law.
4. Run a 2-minute calibration comparing `CPU-sequential (cubff)` vs `CPU-parallel (Feistel)` at $N=16{,}384$ to document exact stochastic law divergence before Track B.

---

## 2. Track B — Protected Deep-Lifetime Campaign Matrix (6.00 h Simulation Budget)

**Statistical Power Justification ([DECISIONS.md](DECISIONS.md) D1):** Two-sided Mann-Whitney U at $\alpha=0.05$ is mathematically impossible at $N=3$ ($p_{\min}=0.10$), and paired sign test is impossible at $N=5$ ($p_{\min}=0.0625$). Therefore, **every inferential Track B arm has $N = 6$ independent root seeds** (`{101, 103, 107, 109, 113, 127}`; predeclared FIFO reserve `{131, 137, 139, 149, 151, 157}`), giving a one-sided 95% Clopper-Pearson upper bound of $0.393$ for $0/6$ events and $p_{\min} = 0.0022$ for two-sided Mann-Whitney U.

**Budget Allocation (Exact 15% / 70% / 15% of 360 min Simulation Budget):**

| Phase / Share | Arm ID | Substrate & Law | Grid / $N$ | Root Seeds ($N$) | Pairing & Controls | Wall Quota | Primary Hypothesis |
|---|---|---|---|---:|---|---:|---|
| **Broad (15%, 54m)** | `B1_F1_INIT` | F1 `bff_heads` vs `bff_noheads` ($\mu=1/4096$, parallel Feistel) | $65{,}536$ | $6 + 6$ | Paired initial random soups | 27 min | H1/H7 (pointer-init sensitivity) |
| **Broad (15%, 54m)** | `B2_F3_FIXED` | F3 Fixed-rule NCA/diffusion (`WRITE_BLOCK4`/`MUTATE_PARAM` off, $\mu=0$) | $256\times 256$ | $6$ | Paired initial $a_i, P_i, r_i$ with `D4` | 27 min | H3 (fixed-law null baseline) |
| **Deep (70%, 252m)** | `D1_F1_WM` | F1 Well-mixed parallel Feistel, `bff_heads`, $\mu=1/4096$, `fuel=8192` | $65{,}536$ | $6$ | Paired initial soups with `D2`, `D3` | **63 min** | H1, H7 |
| **Deep (70%, 252m)** | `D2_F1_SP` | F1 2D Moore spatial + $p_{\text{mig}}=0.01$, `bff_heads`, $\mu=1/4096$ | $256\times 256$ | $6$ | Paired initial soups with `D1`, `D3` | **63 min** | H1, H2, H7 |
| **Deep (70%, 252m)** | `D3_F1_MU0` | F1 2D Moore spatial + $p_{\text{mig}}=0.01$, `bff_heads`, **$\mu=0$** | $256\times 256$ | $6$ | Mutation-free control paired with `D2` | **63 min** | H1, H2 (spontaneous vs mutation) |
| **Deep (70%, 252m)** | `D4_F3_ACT` | F3 Mutable 16-slot operators (`WRITE_BLOCK4`, `PROJ_LR` random bank, $\mu=1/4096$) | $256\times 256$ | $6$ | Paired initial state with `B2_F3_FIXED` | **63 min** | H3, H7 |
| **Interv. (15%, 54m)** | `I1_MU_TOGGLE` | Checkpoint branch from `D2`/`D3` mid-run: toggle $\mu$ ($1/4096 \leftrightarrow 0$) | $256\times 256$ | $6$ paired | Cloned checkpoint + identical RNG stream | 18 min | H1/H2 (mutation dependence) |
| **Interv. (15%, 54m)** | `I2_SPATIAL_SCRAMBLE` | Checkpoint branch from `D2` post-takeover/poison: random spatial permutation vs sham | $256\times 256$ | $6$ paired | Matched composition, destroyed locality | 18 min | H2 (spatial refuge vs mere delay) |
| **Interv. (15%, 54m)** | `I3_F3_ACT_CLAMP` | Checkpoint branch from `D4`: clamp $a_i \leftarrow 0$ or sever `DIFFUSE_NBR` vs sham | $256\times 256$ | $6$ paired | Tests causal role of activations on edits | 18 min | H3 (epiphenomenon falsifier) |

**Total Wall Envelope:**
- Track A Preflight + Profiling + Calibration: **0.50 h** (30 min)
- Track B Simulation (`B1–B2` + `D1–D4` + `I1–I3`): **6.00 h** (360 min)
- Offline Analysis, Functional Fingerprinting & Report Reserve: **0.50 h** (30 min)
- **Nominal Total: 7.00 h** (+ 1.00 h thermal/IO/overhead safety margin $\le$ **8.00 h hard cap**).

---

## 3. Stop-Witness Rules & Budget Supervisor Protocol

- **NO Stagnation Stops:** `stop_on_stagnation: false`. Flat activity, low diversity, or apparent collapse **never** terminates a root early.
- **Valid Stop Reasons Only:**
  1. `certified_absorbing_core` (**strictly $\mu=0$ arms/branches only**, e.g. `D3_F1_MU0`): formally proven that every legal pair encounter yields zero physical state change (RNG factored out, external input $=0$). Mathematically impossible at $\mu > 0$ ([DECISIONS.md](DECISIONS.md) D5).
  2. `proven_physical_cycle` (**strictly $\mu=0$, deterministic schedule only**): exact `memcmp == 0` physical state repeat.
  3. `invalid_numeric`: any `NaN`/`Inf` or conservation residual $> 10^{-5}$ (halts arm immediately for root-cause inspection).
  4. `resource_limit`: disk/RAM/thermal safety cap reached.
  5. `administrative_deadline`: wall quota or 8.0 h hard cap reached (recorded as **right-censored**, not extinction!).
- **Supervisor Continuation & Reallocation:**
  - Enforces exact per-arm wall quotas (scheduling the arm with largest quota shortfall).
  - If a root hits an intermediate segment horizon before its arm quota is spent, the supervisor performs **lawful full-state checkpoint continuation** (zero state reset, same RNG counter).
  - If a $\mu=0$ root terminates via `certified_absorbing_core`, unused arm quota reallocates strictly FIFO to the predeclared reserve seed queue (`{131, 137, ...}`) — never by selecting "exciting" scores.

---

## 4. Observables & Seed-Level Statistical Inference

- **Experimental Unit:** **1 independent root seed** (never pool billions of correlated encounters across cells or epochs; checkpoint forks in `I1–I3` are analyzed strictly as paired within-root contrasts).
- **Primary Observables:**
  1. Causal copy-witness rate & lineage survival depth (distinct from raw `blake3` hash counts).
  2. Isolated functional fingerprint diversity (output $\|\Delta a\|_2$, effective output rank, input-conditional variance on $M=8$ standardized probes).
  3. Effective edit decomposition (`erase_to_zero`, `copy_motif`, `other_mutation`).
  4. Recovery latency after $>95\%$ monomorphic or zero-poisoned episode.
  5. Intervention deltas: `I2` (spatial vs scrambled coexistence) and `I3` (sham vs clamped F3 edit/lineage dynamics).
- **Secondary Observables:** Opcode/operator histograms, fuel-exhaustion rate, `clip_rate` (`>5%` warning), conservation residual, sustained encounters/sec, GPU/CPU wall & duty cycle.
- **Inference:** Report exact per-root summaries (`per_root_summaries.jsonl`), Clopper-Pearson 95% CIs for binary transition rates, two-sided Mann-Whitney U / paired Wilcoxon signed-rank ($N=6$), and Kaplan-Meier right-censored transition curves with explicit $(N, D, E, T)$ conditions.

---

## 5. Dynamic Adaptive If/Then Strategy (WP-01 $\to$ WP-02/WP-03)

*These are predeclared scientific branching hypotheses for subsequent authorized work packages — never online metric-driven edits to a running WP-01 law.*

| WP-01 Observation | Competing Explanations | Next Experiment / Branch (WP-02+) |
|---|---|---|
| `D1_F1_WM` & `D2_F1_SP` show `0/6` replicators (upper bound `0.393`) AND `fuel_exhaust_rate > 50%` | Fuel cap too tight or pointer-init inaccessible | WP-02 branch: `fuel=16384` + `bff_noheads` / pointer-init sweep (retain WP-01 trajectories untouched). |
| `D2_F1_SP` recovers from zero-poisoning while `I2_SPATIAL_SCRAMBLE` collapses ($p<0.05$ paired) | **H2 supported:** spatial refuges enable real succession | Prioritize 2D spatial niches + bounded migration sweep ($p_{\text{mig}} \in \{0, 0.001, 0.01, 0.1\}$) in WP-02/WP-03. |
| `D2_F1_SP` and `I2_SPATIAL_SCRAMBLE` both collapse identically | Spatial locality merely delayed global takeover | Test heterogeneous resource inflows / periodic local turnover in WP-02 instead of uniform torus. |
| `D4_F3_ACT` has `clip_rate > 5%` OR no separation from `B2_F3_FIXED` under `I3_F3_ACT_CLAMP` | F3 activation is unstable or epiphenomenal | Pivot WP-02 primary activation arm to **F2 Register Chemistry** (already locked in `WP01_DESIGN.md` §5) or attenuated F3 gain. |
| `D4_F3_ACT` beats `B2_F3_FIXED` AND `I3_F3_ACT_CLAMP` alters downstream edits ($p<0.05$ paired) | **H3 supported:** mutable operators perform causal signal processing | Advance F3 to WP-03 (Base C adaptive overlapping beats) AND WP-06 (K2 operator seeding if K2 passes standalone gate). |
| Preflight shows `CPU-sequential (cubff)` vs `CPU-parallel` diverge $>1\%$ in takeover rate | Parallel disjoint matching alters evolutionary accessibility | Log parallel matching as distinct law; add matched sequential-order CPU control arm in WP-02. |
| Replicator-saturated Metal F1 is $<3\times$ 12-core CPU | SIMD `[`/`]` divergence defeats GPU parallelism | Run F1 deep lifetimes on 12-core C++20 CPU; dedicate Metal GPU to branchless F3 and future Base C fields. |
