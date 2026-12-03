# EXP-0009 (C³-F) — WP-01 Campaign Matrix, Developmental Depth, Controls & Adaptive Plan

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 2 — Addressing PI Review R1–R6)`  
**Authorization Boundary (R4 Fixed):** Implementation, unit testing, Track A verification, and staged preflight profiling are **pre-campaign authorization** (separate from simulation wall time). Once Track A passes `100%`, the **Track B Simulation Campaign** runs within a single monotonic **7.0 h nominal / 8.0 h hard cap** on AC power (`caffeinate -i -s`), strictly non-concurrent with active EXP-0008 and non-concurrent with the independent K2 MLX pilot.  
**Machine-Readable Config:** [configs/wp01_campaign_manifest.yaml](configs/wp01_campaign_manifest.yaml).

---

## 1. Track A — Microscopic Correctness & Expressibility Gate (Pre-Campaign, 100% Pass Required)

| Fixture | Target Law | Exact Setup & Controls | Quantitative Pass Criterion |
|---|---|---|---|
| **`A1_BFF_KNOWN_REP`** | F1 (`bff_heads` & `bff_noheads`) + F3 (`WRITE_BLOCK4`) | (a) `bff_heads` 64 B witness (`370` steps); (b) `bff_noheads` 64 B witness (`508` steps); (c) F3 4-block witness (`815k <= 1M` micro). Test both orientations and daughter second-generation replication. | Exact bit-for-bit `CPU` $\leftrightarrow$ `Metal` parity and exact match to upstream `cubff@f212e849` golden pair/multi-epoch vectors; daughter functional. |
| **`A2_FUEL_EXHAUST`** | F1 | Stable nonzero tested-byte loops (`['+','[','>','<',']',0..]` / `[0x02,0x40,'[','>','<',']',0..]`) + unmatched `[`/`]`, `h0`/`h1` wrap `0<->127`, self-write, exact `SplitMix64` mutation vector. | Clean halt at `s = 8192`; 100% bit-exact parity across all edge cases vs upstream `cubff`. |
| **`A3_POISON_RECOVER`** | F1 | Explicitly separated: (a) **positive recovery control** (all-zero soup + 1% seeded `T_rep`), and (b) **unseeded spontaneous controls** ($\mu=0$ vs $\mu=1/4096$). | $\mu=0$ unseeded stays quiescent; $\mu=1/4096$ logs exact mutation origin; seeded positive control reproduces. |
| **`A4_DISJOINT_WRITE_RACE`** | F1 & F3 | $64\times 64$ grid, $10^3$ encounter-epochs across `TILE_CELLS` $\in \{64, 128, 256\}$ and shifted tile origin `(0,0)` vs `(3,5)` holding logical schedule fixed. | **Bit-identical** final state for F1; exact bit-identical `r_micro` and $\le 10^{-5}$ FP32 activation diff for F3. |
| **`A5_CONSERVATION_LEDGER`** | F3 + Base C static overlap | $64\times 64$ grid with static $M_{\max}=4$ overlapping windows, active `PROJ_LR`/`DIFFUSE_NBR`/`WRITE_BLOCK4`/`MUTATE_PARAM` for $10^4$ encounter-epochs. | **Exact integer residual `dR == 0`** (`int64_t` sum of `r_micro` accounting inflow, floor dissipation, `C_exec`, overflow); two-cell `DIFFUSE_NBR` attenuates difference and conserves sum before clamp; zero overlap duplication; `nan_fault == 0`. |
| **`A6_F3_SENSOR_ACTUATOR`** | F3 positive & negative controls | $32\times 32$ grid with open boundary at $x=31$ (no torus bypass); 3-cell relay `(0,0)->(1,0)->(2,0)` on balanced held-out binary stimuli $s \in \{-2, +2\}$ vs (i) zero-input ($s=0$) and (ii) severed relay (`NOP` at `(1,0)`). | Positive control: exact latency `2` phases, attenuation `1/16` ($|\pm 0.125| > 0.05$), `100%` sign match. Negative controls: **`0%` false-activation rate** (`|a_(2,0)[0]| < 0.05` on zero-input; `0.0` on severed relay). |
| **`A7_CHECKPOINT_MONITOR_PARITY`** | F1 & F3 | Transactional atomic checkpoint mid-run + fresh OS-process restart + crash-between-rename validation + `ENABLE_TELEMETRY=0` vs `1` (with `safety_flags` always ON). | **100% bit-identical** same-backend restart (F1 & F3, full causal state including telemetry aggregates); bit-identical physics with telemetry on/off. |

### Staged Preflight Profiling & Backend Selection (Pre-Campaign, ~10 min)
1. **Stage 1 Screening (~3 min):** Time `N ∈ {16384, 65536, 131072}` across inert F1, **mixed-divergence F1** (1% long-loop replicators + 99% short/inert), evolutionary snapshot F1, and active F3 (global-phase vs bounded tile-local feasibility).
2. **Stage 2 Warm Sustained Profile (~7 min):** 60s sustained runs on shortlisted `(N, TILE_SIZE)` comparing Metal GPU vs multi-worker C++20 CPU (single-root latency & aggregate throughput). Select the **fastest correct sustained backend** per arm (no arbitrary `3x` dead zone), retaining Metal feasibility telemetry even if CPU wins on divergent F1.

---

## 2. Track B — Protected Deep-Lifetime Campaign Matrix (7.0 h Nominal / 8.0 h Hard Cap)

### 2.1 Normalized Exposure Unit (R4 Fixed — Eliminating 8× Mismatch)
- **1 normalized encounter-epoch** = **1 disjoint pair matching per cell ($N/2$ encounters, 1 mutation pass)**.
- In `D1_F1_CUBFF_REF`: 1 upstream Fisher-Yates epoch = 1 encounter-epoch.
- In `D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG` (8 Moore phases): **1 encounter-epoch executes 1 of the 8 phases** (cycling a Philox-permuted 8-phase order), matching `D1` **1:1** in encounters and mutation hazard! Migration hazard $p_{\text{mig}}$ is defined **per encounter-epoch**.
- Scale: $N = 65{,}536$ (`256×256` torus, explicitly labeled **half-scale reproduction** vs upstream `cubff` `131,072`, or `131,072` if preflight confirms affordable depth).

### 2.2 Two-Tier Developmental Depth Budget (Exact 15% / 70% / 15% of 360 min Simulation Budget)

Rather than slicing `63 min / 6 = 10.5 min` per root (too shallow), Track B protects **genuinely long 45-minute continuous lifetimes** for primary arms alongside **matched-horizon $N=6$ replicates & controls** (with strictly disjoint seed ranges so `B1` never reuses `D1` prefixes):

| Phase / Share | Arm ID | Substrate & Law | Seeds & Tier | Wall Quota | Primary Hypothesis & Matching |
|---|---|---|---|---:|---|
| **Broad / Matched Controls (15%, 54m)** | `B1_F1_INIT` | F1 `bff_heads` vs `bff_noheads` ($\mu=1/4096$, upstream Fisher-Yates) | Disjoint `[201,203,207,209,213,227]` ($N=6$ each) | 18 min | H1/H7 (pointer-init sensitivity, zero overlap with `D1`) |
| **Broad (15%)** | `B2_F3_FIXED` | F3 Fixed-law (`WRITE_BLOCK4`/`MUTATE_PARAM` off, $\mu=0$) | `[101,103,107,109,113,127]` ($N=6$, **matched encounter-epochs** to `D4` prefix) | 12 min | H3 (paired initial $(a, P, \theta, r, \text{bank})$ with `D4`) |
| **Broad (15%)** | `B3_F1_MU0` | F1 2D Moore spatial, $p_{\text{mig}}=0.01$, **$\mu=0$** | `[101,103,107,109,113,127]` ($N=6$, matched horizon) | 12 min | H1/H2 (mutation-free control paired with `D2`) |
| **Broad (15%)** | `B4_F1_NOMIG` | F1 2D Moore spatial, **$p_{\text{mig}}=0.0$**, $\mu=1/4096$ | `[101,103,107,109,113,127]` ($N=6$, matched horizon) | 12 min | H2 (separates spatial locality from migration!) |
| **Protected Deep (70%, 252m)** | `D1_F1_CUBFF_REF` | **Exact upstream `cubff`** Fisher-Yates + `SplitMix64`, `bff_heads`, $\mu=1/4096$ | **2 deep roots (`[101,103]`, 45m each)** *(plus 4 horizon-matched replicates if multi-world batching $\ge 0.7\times$)* | **90 min** | H1, H7 (protected upstream reference!) |
| **Protected Deep (70%)** | `D2_F1_SP` | F1 2D Moore spatial + $p_{\text{mig}}=0.01$, `bff_heads`, $\mu=1/4096$ | **2 deep roots (`[101,103]`, 45m each)** paired initial soups with `D1` | **90 min** | H1, H2, H7 (protected spatial succession) |
| **Protected Deep (70%)** | `D4_F3_ACT` | F3 Mutable 16-slot (`WRITE_BLOCK4`, `PROJ_LR` random bank, $\mu=1/4096$) | **1 deep root (`101`, 45m)** + **3 replicates (`[103,107,109]`, 9m each)** | **72 min** | H3, H7 (bounded activation-operator evolution) |
| **Interventions (15%, 54m)** | `I1_MU_TOGGLE` | Branch from `D2` deep roots at **fixed $t_{\text{ckpt}} = 22.5\text{ m}$**: toggle $\mu \to 0$ vs **sham clone** | 2 deep roots × (interv + sham), cloned Philox stream | 18 min | H1/H2 (mutation maintenance; runs even if no takeover) |
| **Interventions (15%)** | `I2_SPATIAL_SCRAMBLE` | Branch from `D2` at **fixed $t_{\text{ckpt}} = 22.5\text{ m}$**: random spatial permutation vs **sham clone** | 2 deep roots × (interv + sham), cloned Philox stream | 18 min | H2 (spatial refuge vs delay; fallback runs at fixed $t_{\text{ckpt}}$) |
| **Interventions (15%)** | `I3_F3_ACT_CLAMP` | Branch from `D4` at **fixed $t_{\text{ckpt}} = 22.5\text{ m}$**: clamp $a_i \leftarrow 0$ vs **sham clone** + read-only functional probes | Deep root + replicate × (interv + sham), cloned Philox stream | 18 min | H3 (causal effect of activations beyond gate dependency) |

**Total Track B Wall Budget:** `360 min` simulation (`6.00 h`) + `60 min` offline `CheckSelfRep`, functional fingerprinting, and report generation reserve (`1.00 h`) = **7.00 h nominal** (`8.00 h` monotonic hard deadline with thermal/IO safety margin). Reserve seed queue: `[131, 137, 139, 149, 151, 157]`.

---

## 3. Stop-Witness Closure, Recovery Definition & Inference

- **NO Stagnation Stops:** `stop_on_stagnation: false`.
- **Tightened Formal Stop Reasons (R4 Fixed):**
  1. `certified_absorbing_core`: requires **full causal-state closure** — $\mu = 0$, $p_{\text{mig}} = 0$ (or migration swaps only identical states), external input $= 0$, every legal pair encounter yields zero physical state change, AND phase/scheduler state cannot unlock new writes.
  2. `proven_physical_cycle`: requires $\mu = 0$, $p_{\text{mig}} = 0$, deterministic phase schedule, and exact equality of the **full causal state** (not merely `memcmp` of tapes). If not provable for a given arm, disable breaker rather than falsely firing.
  3. `invalid_numeric`: any `NaN`/`Inf` before clamp or `dR != 0` (logged separately from biological extinction!).
  4. `resource_limit` / `administrative_deadline` (recorded as **right-censored**).
- **Operational Recovery Definition:** Recovery after a collapse episode (where functional diversity drops below 5% of baseline or $>95\%$ tapes are inert/zero-poisoned) requires restoration of **both** verified functional-replicator lineage diversity (`CheckSelfRep` positive in both orientations) AND sustained persistence for $\ge 100$ encounter-epochs (not a transient hash spike).
- **Seed-Level Inference:** Unit of analysis = **1 independent root seed** (no pooled correlated windows). Report per-root trajectories, censoring times, exact Clopper-Pearson 95% bounds **strictly at the common observed encounter-epoch horizon**, effect sizes, and uncertainty intervals — descriptive small-$N$ exploratory discovery is explicitly valid without requiring $p < 0.05$.

---

## 4. Dynamic Adaptive If/Then Strategy (WP-01 $\to$ WP-02/WP-03)

| WP-01 Observation | Competing Explanations | Next Experiment / Branch (WP-02+) |
|---|---|---|
| `D1_F1_CUBFF_REF` & `D2_F1_SP` show `0` verified `CheckSelfRep` replicators at common horizon AND `fuel_exhaust > 50%` | Finite-horizon right-censoring or fuel/scale limit | WP-02 branch: `N=131,072` full upstream scale, `fuel=16384`, or longer continuous roots (retain WP-01 trajectories untouched). |
| `D2_F1_SP` recovers while `I2_SPATIAL_SCRAMBLE` and `D1_F1_CUBFF_REF` collapse | **H2 supported:** spatial refuges enable real succession | Sweep $p_{\text{mig}} \in \{0, 0.001, 0.01, 0.1\}$ + heterogeneous resource niches in WP-02/WP-03. |
| `D2_F1_SP` matches `B4_F1_NOMIG` and `I2_SPATIAL_SCRAMBLE` | Locality merely delayed takeover; migration non-essential | Test local turnover / heterogeneous inflows in WP-02 rather than uniform torus. |
| `D4_F3_ACT` shows high `clipped_delta_sum` OR no functional-probe advantage over `B2_F3_FIXED` | F3 activation unstable or epiphenomenal | Pivot WP-02 activation track to **F2 Register Chemistry** (provisional candidate) or attenuated F3 gain. |
| `D4_F3_ACT` shows nontrivial functional-probe diversity & perturbation response beyond `B2_F3_FIXED` | **H3 feasibility supported** | Advance F3 to WP-03 (Base C overlapping rhythms) and WP-06 (K2 integration if K2 passes standalone readiness). |
| Mixed-divergence Metal F1 is slower than multi-worker C++20 CPU | SIMD `[`/`]` divergence defeats GPU parallelism | Run F1 deep lifetimes on C++20 CPU; dedicate Metal GPU to branchless F3 and future Base C fields. |
