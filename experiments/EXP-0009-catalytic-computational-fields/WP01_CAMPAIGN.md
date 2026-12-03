# EXP-0009 (C³-F) — WP-01 Campaign Matrix, Developmental Depth, Controls & Adaptive Plan

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 3 — Focused Closure After Second PI Review)`  
**Authorization Boundary:** Implementation, unit tests, Track A verification, and staged preflight profiling are **pre-campaign authorization** (separate from simulation wall time). Track B runs within one monotonic **7.0 h nominal / 8.0 h hard cap** on AC power (`caffeinate -i -s`), strictly non-concurrent with EXP-0008 and non-concurrent with the independent K2 pilot.  
**Machine-Readable Config:** [configs/wp01_campaign_manifest.yaml](configs/wp01_campaign_manifest.yaml).

---

## 1. Track A — Independently Verified Microscopic Gate (Pre-Campaign, 100% Pass Required)

| Fixture | Target Law | Exact Setup & Controls | Verified Pass Criterion |
|---|---|---|---|
| **`A1_BFF_KNOWN_REP`** | F1 (`bff_heads`, `bff_noheads`) + F3 (`WRITE_BLOCK4`) | (a) `bff_heads` forward (`370` steps exact 2-copy; reverse `626` steps expected 1-copy non-gate fixture); (b) `bff_noheads` forward (`508` steps exact 2-copy; reverse `228` steps expected non-copy fixture); (c) F3 2-gen daughter from `a=0` via `MIX` self-gate (`815,000` micro/gen, `gen2_exact == True`). | Exact bit-for-bit `CPU` $\leftrightarrow$ `Metal` parity; pair-level & multi-epoch golden vectors independently sourced from `cubff@f212e849`. |
| **`A2_FUEL_EXHAUST`** | F1 | Stable nonzero tested-byte loops (`['+','[','>','<',']',0..]` / `[0x02,0x40,'[','>','<',']',0..]`) + unmatched `[`/`]`, `h0`/`h1` wrap `0<->127`, self-write, exact `SplitMix64` / `seed_fn` vectors. | Exact halt at `s = 8192`; 100% bit-exact parity vs upstream `cubff`. |
| **`A3_POISON_RECOVER`** | F1 | Separated: (a) positive recovery control (all-zero soup + 1% seeded `T_heads`) vs (b) unseeded spontaneous controls ($\mu=0$ vs $\mu=1/4096$). | $\mu=0$ unseeded quiescent; $\mu=1/4096$ logs mutation origins; positive control reproduces. |
| **`A4_DISJOINT_WRITE_RACE`** | F1 & F3 | $64\times 64$ grid, $10^3$ encounter-epochs across `TILE_CELLS ∈ {64,128,256}` and shifted tile origin `(0,0)` vs `(3,5)` holding logical schedule fixed. | Bit-identical F1; exact `r_micro` and $\le 10^{-5}$ FP32 activation diff for F3. |
| **`A5_CONSERVATION_LEDGER`** | F3 + Base C static overlap | $64\times 64$ grid (`10^4` epochs) + **multi-slot same-channel `DIFFUSE_NBR` contraction fixture (`A5b`)**: 16 slots/cell at $\alpha_+=1$ on `+2.0` vs `-2.0` contracts to exact `0.000` (`W_eff = 0.5`), sum conserved before clamp, `clipped_delta_sum` logged. | Exact integer **`dR == 0`** (`int64_t` sum with `r_rem / 200` dissipation); zero overlap duplication; `nan_fault == 0`. |
| **`A6_F3_SENSOR_ACTUATOR`** | F3 positive & negative controls | $32\times 32$ grid, open boundary at $x=31$, `a=0` reset per trial, `r_init=1,000,000`; **only** `(0,0)` & `(1,0)` run `DIFFUSE_NBR(src=0, gain_q=255)`, all other cells including actuator `(2,0)` are `NOP`; fixed 2-phase schedule (`E-even`, `E-odd`). | Balanced binary $s \in \{-2,+2\}$: exact attenuation `1/8` (`a_(2,0)[0] = ±0.25`, `|±0.25| > 0.05`, latency `2` phases, `100%` sign match). Zero-input ($s=0$) & severed (`NOP` at `(1,0)`): **`0%` false activation** (`0.0`). |
| **`A7_CHECKPOINT_MONITOR_PARITY`** | F1 & F3 | Transactional atomic `CURRENT_MANIFEST` checkpoint + fresh OS-process restart + crash-between-rename test + `ENABLE_TELEMETRY=0` vs `1` (`safety_flags` & resource counters always ON). | **100% bit-identical** same-backend restart (full causal state + `uint64_t` telemetry); bit-identical physics with telemetry on/off. |

### Staged Preflight Profiling (Pre-Campaign, ~10 min)
1. **Stage 1 Screening (~3 min):** `N ∈ {16384, 65536, 131072}` on inert F1, **mixed-divergence F1** (1% long loops + 99% short/inert), evolutionary snapshot F1, and active F3.
2. **Stage 2 Warm Sustained Profile (~7 min):** 60s sustained runs comparing Metal GPU vs multi-worker C++20 CPU; select fastest correct sustained backend per arm (retaining Metal feasibility telemetry). Lock actual `N` and achievable encounter-epoch horizon in the expanded manifest before launching Track B.

---

## 2. Track B — Protected Deep Lifetimes & Strictly Paired Controls (7.0 h Nominal / 8.0 h Hard Cap)

### 2.1 Exposure Normalization & Exact Pairing Rules
- **Normalized Encounter-Epoch:** `1 encounter-epoch = 1 disjoint pair per cell` ($N/2$ encounters + 1 mutation pass). Spatial F1 cycles 1 of 8 Moore phases/encounter-epoch (randomized pair orientation `0.5` swap), matching `D1` 1:1; `p_mig` is defined per disjoint pair/encounter-epoch. F3 cycles 1 of 4 von Neumann phases/encounter-epoch.
- **Scale & Seed Alignment (Zero Nonexistent Checkpoints):** Every paired control matches the **exact** root seeds of its target deep arm (`D1`/`D2`/`B3`/`B4` share `[101, 103]` initialized from `InitPrograms(seed_fn(0))`; `D4`/`B2` share `[101, 103, 107, 109]` initialized from paired `(a, P, theta, r, bank)`). `B1` uses disjoint seeds `[201..227]` strictly as a **short pointer-init calibration** (`1.5 m`/root, not a deep conclusion). Comparisons report **both** equal-wall and common-prefix encounter-epoch horizons (`T_prefix = min` available across paired roots).

### 2.2 Exact Track B Allocation (`54m + 252m + 54m = 360m` = `15% / 70% / 15%`)

| Phase / Share | Arm ID | Substrate & Law | Exact Paired Roots & Per-Root Duration | Wall Quota | Role |
|---|---|---|---|---:|---|
| **Broad / Controls (15%, 54m)** | `B1_F1_INIT` | F1 `bff_heads` vs `bff_noheads` (upstream `SplitMix64` Fisher-Yates, $\mu=1/4096$) | Disjoint `[201..227]` (`6 + 6` roots × `1.5m`) | 18 min | Short pointer-init calibration (zero overlap with `D1`) |
| **Broad (15%)** | `B2_F3_FIXED` | F3 Fixed-law (`op_id ∈ {6,7}` masked to `NOP`, $\mu=0$) | **4 paired roots** `[101,103,107,109]` × `3.0m` | 12 min | Exact 4-seed matched initial state with `D4_F3_ACT` |
| **Broad (15%)** | `B3_F1_MU0` | F1 2D Moore spatial, $p_{\text{mig}}=0.01$, **$\mu=0$** | **2 paired roots** `[101,103]` × `6.0m` | 12 min | Mutation-free control paired 1:1 with `D2_F1_SP` |
| **Broad (15%)** | `B4_F1_NOMIG` | F1 2D Moore spatial, **$p_{\text{mig}}=0.0$**, $\mu=1/4096$ | **2 paired roots** `[101,103]` × `6.0m` | 12 min | No-migration control paired 1:1 with `D2_F1_SP` |
| **Protected Deep (70%, 252m)** | `D1_F1_CUBFF_REF` | **Exact upstream `cubff`** Fisher-Yates + `SplitMix64`, `bff_heads`, $\mu=1/4096$ | **2 deep roots** `[101,103]` × **`45.0m`** | **90 min** | Protected upstream reference (`N=65,536` half-scale) |
| **Protected Deep (70%)** | `D2_F1_SP` | F1 2D Moore spatial + $p_{\text{mig}}=0.01$, `bff_heads`, $\mu=1/4096$ | **2 deep roots** `[101,103]` × **`45.0m`** | **90 min** | Protected spatial succession (paired with `D1`) |
| **Protected Deep (70%)** | `D4_F3_ACT` | F3 Mutable 16-slot (`WRITE_BLOCK4`, `PROJ_LR`, $\mu=1/4096$) | **1 deep root** `[101]` × **`45.0m`** + **3 replicates** `[103,107,109]` × `9.0m` | **72 min** | Protected bounded activation-operator evolution |
| **Interventions (15%, 54m)** | `I1_MU_TOGGLE` | Branch `D2` `[101,103]` at fixed **`22.5m`**: toggle $\mu \to 0$ vs **sham** | 2 roots × (`4.5m` interv + `4.5m` sham) | 18 min | Mutation maintenance (cloned Philox stream; fallback runs at `22.5m`) |
| **Interventions (15%)** | `I2_SPATIAL_SCRAMBLE` | Branch `D2` `[101,103]` at fixed **`22.5m`**: spatial permute vs **sham** | 2 roots × (`4.5m` interv + `4.5m` sham) | 18 min | Spatial refuge vs delay (fallback runs at `22.5m`) |
| **Interventions (15%)** | `I3_F3_ACT_CLAMP` | Branch `D4` `[101]` at fixed **`22.5m`** (`5m`+`5m`) + `[103]` at fixed **`4.5m` midpoint** (`4m`+`4m`) | 2 valid checkpoints × (clamp + sham) + functional probes | 18 min | Causal effect of activations (zero nonexistent checkpoints!) |

**Total Track B Wall Cap:** `360 min` simulation (`6.00 h`) + `60 min` offline `CheckSelfRep` / causal orientation / functional-probe analysis reserve (`1.00 h`) = **7.00 h nominal** (`8.00 h` monotonic hard deadline).

---

## 3. Supervisor Continuation, Stop-Witness Closure & Descriptive Small-N Inference

- **Supervisor Procedure (`src/supervisor.py`):** Enforces one monotonic `8.0 h` hard deadline (stopping simulation at `<= 7.0 h` to protect the `1.0 h` analysis reserve). Schedules arms by largest remaining quota shortfall; if an ordinary segment finishes before its root's wall quota is exhausted, performs **lawful full-state checkpoint continuation** (no state reset, same RNG counter, no early queue drain). If a root hits a valid formal stop witness, remaining quota reallocates strictly FIFO to predeclared reserve seeds (`[131, 137, 139, 149, 151, 157]`).
- **Valid Stop Reasons (No Stagnation Stops):** `certified_absorbing_core` (requires $\mu=0$, $p_{\text{mig}}=0$, `input=0`, zero change on all legal pairs, scheduler closure), `proven_physical_cycle` (requires $\mu=0$, $p_{\text{mig}}=0$, deterministic schedule, full causal-state equality — disable breaker if not provable), `invalid_numeric` (separate from biological extinction), `resource_limit`, `administrative_deadline` (right-censored).
- **Recovery & Small-N Reporting:** Distinguish **functional recovery** (restoration of $\ge 1$ orientation-specific verified lineage persisting $\ge 100$ encounter-epochs after collapse below 5% of peak functional activity, explicitly defining initial zero-baseline separately) from **diversification** ($\ge 2$ distinct lineages). Lack of detected replication is never conflated with extinction. Report per-root trajectories, censoring horizons, and descriptive small-$N$ paired contrasts with no mandatory $p < 0.05$ gate.

---

## 4. Dynamic Adaptive If/Then Strategy (WP-01 $\to$ WP-02/WP-03)

| WP-01 Observation | Competing Explanations | Next Experiment / Branch (WP-02+) |
|---|---|---|
| `D1_F1_CUBFF_REF` & `D2_F1_SP` show `0` detected replicators at common horizon AND `fuel_exhaust > 50%` | Finite-horizon censoring or scale/fuel limit | WP-02 branch: full upstream `N=131,072`, `fuel=16384`, or longer continuous roots. |
| `D2_F1_SP` shows functional recovery while `I2_SPATIAL_SCRAMBLE` and `D1` collapse | **H2 supported:** spatial refuges enable succession | Sweep $p_{\text{mig}} \in \{0, 0.001, 0.01, 0.1\}$ + heterogeneous niches in WP-02/WP-03. |
| `D2_F1_SP` matches `B4_F1_NOMIG` and `I2_SPATIAL_SCRAMBLE` | Locality merely delayed takeover | Test local turnover / heterogeneous resource inflows in WP-02. |
| `D4_F3_ACT` shows high `clipped_delta_sum` OR no functional-probe separation from `B2_F3_FIXED` | F3 activation unstable or epiphenomenal | Pivot WP-02 activation track to **F2** (provisional candidate) or attenuated F3 gain. |
| `D4_F3_ACT` shows nontrivial functional-probe diversity & perturbation response beyond `B2_F3_FIXED` | **H3 feasibility supported** | Advance F3 to WP-03 (Base C rhythms) and WP-06 (K2 integration if K2 passes standalone readiness). |
