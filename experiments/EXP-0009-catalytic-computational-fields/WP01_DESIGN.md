# EXP-0009 (C³-F) — WP-01 Mathematical Physics & Substrate Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN`  
**Branch:** `research/exp-0009-c3f`  
**Date:** 2026-12-03  
**Charter preserved:** This document extends (and does not overwrite) [SPEC.md](SPEC.md), [FOUNDATIONS.md](FOUNDATIONS.md), [EVOLUTION.md](EVOLUTION.md), and [EXPERIMENTATION.md](EXPERIMENTATION.md). Explicit scope rulings and challenges to PI/owner assumptions are logged in [DECISIONS.md](DECISIONS.md).

---

## 1. Scientific Scope & Explicit Boundaries

### 1.1 Hypotheses Tested in WP-01 (and What WP-01 Does NOT Test)

| Hypothesis (from `SPEC.md`) | Tested in WP-01? | Exact Operational Test & Falsifier |
|---|---|---|
| **H1 (De novo replicators without clone opcode)** | **YES (Primary — F1)** | Reproduce upstream `cubff` BFF (`F1-WM` / `F1-SP`) from uniform random bytes with zero built-in clone opcode. Falsified if `0/6` roots produce verified causal-copy witnesses with functional persistence beyond hash coincidence (reported as right-censored with Clopper-Pearson upper bound $0.393$ at $N=6$). |
| **H2 (Locality + bounded migration enables succession/recovery)** | **YES (Primary — F1)** | Compare `D2_F1_SP` (2D Moore + bounded migration) vs `D1_F1_WM` (well-mixed) AND checkpoint spatial-scramble intervention (`I2_SPATIAL_SCRAMBLE`). Falsified if spatial locality merely delays global takeover with no paired survival/recovery advantage over scrambled checkpoints. |
| **H3 (Mutable local activation operators beat fixed-law controls)** | **YES (Bounded Feasibility — F3)** | Compare `D4_F3_ACT` (mutable 16-slot operator chemistry) against `B2_F3_FIXED` (fixed NCA/diffusion control) and `I3_F3_ACT_CLAMP` (activation clamp / sensor disconnect). Falsified if activation is epiphenomenal, saturates (`clip_rate > 5%`), or fails to separate from fixed-law controls on functional fingerprints. |
| **H4 (Overlapping regions & asynchronous rhythms)** | **DATA LAYOUT & TRACK A ONLY** | WP-01 specifies and verifies static overlap ownership/conservation invariants (`A4`, `A5`) and data layout; dynamic region adaptation and heterogeneous beat clocks are deferred to **WP-03**. |
| **H5 (Closed sensorimotor selection)** | **POSITIVE CONTROL ONLY** | WP-01 verifies a synthetic F3 sensor→operator→actuator positive control vs disconnected negative control (`A6`) to prove channel expressibility; open-ended sensorimotor evolution is deferred to **WP-05**. |
| **H6 (LLM-derived compact operator inheritance & correction)** | **INDEPENDENT PILOT (K2)** | Specified in [WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md); executes in a **decoupled non-concurrent slot** (zero interference with Metal BFF/F3 runs) and is gated on standalone $d=16$ validation before F3 integration. |
| **H7 (Metal-native execution preserves scientific law at scale)** | **YES (Primary — F1 & F3)** | Verify exact bit-parity (`CPU-parallel` $\leftrightarrow$ `Metal` for F1), FP32/FP64 statistical parity (F3), monitor-on/off parity, and sustained developmental throughput vs 12-core C++20 CPU. Falsified if divergence, communication, or precision drift breaks law fidelity or fails the $\ge 3\times$ crossover threshold. |

**Explicit WP-01 Narrowing Ruling ([DECISIONS.md](DECISIONS.md) D1):** WP-01 **executes** `F1` (BFF reference + spatial/migration) and `F3` (bounded operator chemistry) in the 6–8h Metal/CPU campaign, keeping **$N \ge 6$ independent root seeds per inferential arm**. `F2` (Register Chemistry) is **fully specified below** so its law is locked for **WP-02**, but is **not executed** in WP-01 to prevent starving Track B deep lifetimes across three competing substrates.

---

## 2. Prior-Art Pinning & Provenance

| Artifact / Paper | Pinned Revision / Identifier | License | Role in WP-01 |
|---|---|---|---|
| Agüera y Arcas et al., *Computational Life* (arXiv:2406.19108v2) | Upstream repo `paradigms-of-intelligence/cubff`, commit `f212e849027c98fcf4b242eccfb5fed435223e23` (`2025-08-17T08:58:17Z`) | **Apache-2.0** | Exact reference for `F1` opcodes (`bff.inc.h`), `kSingleTapeSize=64`, `mutation_prob=1<<18 / 1<<30`, `bff.cu` vs `bff_noheads.cu`. |
| EXP-0007 (`experiments/EXP-0007-semantic-inheritance/REPORT.md`) | Branch `experiment/exp-0007-semantic-inheritance` (PR #22) | Repo license | Prior negative/qualified evidence against raw residual-stream feature transfer (`0.400` on `Qwen3-0.6B` vs `0.531` factor-random) and non-durable within-episode recall. |
| EXP-0008 (`experiments/EXP-0008-emergent-computational-dynamics/REPORT.md`, `WP_FOLLOWUP_02_PLAN.md`) | PR #25 merged at `5dcb6fd4`; WP-02 live runs **provisional/unverified** | Repo license | Mechanistic lessons: built-in `COPY_SPLIT` saturates `P_max` with zero mortality; zero-register `STORE_PKT` + `0=NOP` creates erasure attractors; passive diffusion inflates raw event counts. |
| Hernandez et al., *Linearity of Relation Decoding in Transformer LMs* (arXiv:2308.09124) | Published reference | Academic | Motivates K2 low-rank affine/gated operator extraction (`K2-LRE` vs `K2-distill`). |

---

## 3. Substrate Family F1 — Tape Chemistry (BFF Reference + Spatial Derivatives)

### 3.1 Exact Local State & Transition Law (`cubff@f212e849`)

- **Population:** $N$ cells indexed $i \in \{0, \dots, N-1\}$. Each cell owns a mutable 64-byte tape $T_i \in \{0, \dots, 255\}^{64}$ (`kSingleTapeSize = 64`), plus read-only provenance metadata `(lineage_id: u64, parent_id: u64, birth_epoch: u32, last_edit_epoch: u32)` that **never** enters VM execution (verified by monitor-on/off parity).
- **Initialization:** Uniform i.i.d. bytes $T_i[b] \sim \text{Uniform}(\{0, \dots, 255\})$ from counter-based Philox-4x32-10 keyed by `(root_seed, 0, i, b)`.
- **Pair Encounter $(i, j)$:**
  1. Concatenate into local 128-byte scratch tape: $M = T_i \mathbin{\Vert} T_j \in \{0, \dots, 255\}^{128}$.
  2. **Exogenous mutation (pre-execution, matching `cubff`):** For each byte $b \in \{0, \dots, 127\}$, with probability $p_{\text{mut}} \in \{0,\; 2^{18}/2^{30} = 1/4096\}$, replace $M[b] \sim \text{Uniform}(\{0,\dots,255\})$ using deterministic Philox counter `(epoch, pair_id, b)`.
  3. **Pointer initialization (two explicit variants):**
     - `bff_heads` (`bff.cu`): $h_0 = M[0] \bmod 128$, $h_1 = M[1] \bmod 128$, $\text{pc} = 2$.
     - `bff_noheads` (`bff_noheads.cu`): $h_0 = 0$, $h_1 = 0$, $\text{pc} = 0$.
  4. **Execution loop** for step $s = 0, \dots, F_{\max}-1$ ($F_{\max} = 8192$):
     - Enforce wrap: $h_0 \leftarrow h_0 \mathbin{\&} 127$, $h_1 \leftarrow h_1 \mathbin{\&} 127$.
     - Decode `op = GetOpKind(M[pc])`:
       - `<` (`0x3C`): $h_0 \leftarrow h_0 - 1$
       - `>` (`0x3E`): $h_0 \leftarrow h_0 + 1$
       - `{` (`0x7B`): $h_1 \leftarrow h_1 - 1$
       - `}` (`0x7D`): $h_1 \leftarrow h_1 + 1$
       - `+` (`0x2B`): $M[h_0] \leftarrow (M[h_0] + 1) \bmod 256$
       - `-` (`0x2D`): $M[h_0] \leftarrow (M[h_0] - 1) \bmod 256$
       - `.` (`0x2E`): $M[h_1] \leftarrow M[h_0]$ (`kCopy01`)
       - `,` (`0x2C`): $M[h_0] \leftarrow M[h_1]$ (`kCopy10`)
       - `[` (`0x5B`): if $M[h_0] == 0$, scan forward $\text{pc} \in [\text{pc}+1, 127]$ tracking nesting depth until matching `]`; if unmatched, set $\text{pc} = 128$ (halt).
       - `]` (`0x5D`): if $M[h_0] \neq 0$, scan backward $\text{pc} \in [\text{pc}-1, 0]$ tracking nesting depth until matching `[`; if unmatched, set $\text{pc} = -1$ (halt).
       - `0x00` (`kNull`) and all other 245 bytes (`kNoop`): no-op (still consumes 1 step of $s$, excluded from `effective_ops = s - nskip`).
     - If $\text{pc} < 0$, halt. Otherwise $\text{pc} \leftarrow \text{pc} + 1$; if $\text{pc} \ge 128$, halt.
  5. **Commit split:** $T_i' = M[0..63]$, $T_j' = M[64..127]$.
  6. **Causal Write Provenance (Read-Only Telemetry):** Track per-half byte masks `written_by_A_to_B` and `written_by_B_to_A` during `.` and `,` execution. If cell $j$ receives $\ge 48/64$ bytes causally copied from cell $i$'s initial tape (and not all-zero), tag $j$'s telemetry `parent_id = lineage_id[i]` and assign a new `lineage_id` (or inherit family ID with incremented `gen_depth`).

### 3.2 Exact Minimal Self-Replicator Witness (Track A Positive Control `A1`)

To verify primitive copy reachability with **zero built-in clone opcode** under $F_{\max} = 8192$:

- **`bff_heads` 64-byte witness:**
  ```text
  T_rep = [0x80, 0x40, '.', '[', '}', '>', '.', ']', 0x01 x 55, 0x00]
  ```
  - Trace on $M = T_{\text{rep}} \mathbin{\Vert} T_{\text{any}}$:
    - $M[0] = 128 \Rightarrow h_0 = 0$; $M[1] = 64 \Rightarrow h_1 = 64$; $\text{pc} = 2$.
    - $\text{pc}=2$: `.` copies $M[0] \to M[64]$ (`1` step).
    - $\text{pc}=3$: `[` enters because $M[0] = 128 \neq 0$ (`1` step).
    - Loop `}>.]` executes $63$ times ($h_0 = 1, \dots, 63$; $h_1 = 65, \dots, 127$), copying $M[1..63] \to M[65..127]$ (`252` steps). At $h_0 = 63$, $M[63] = 0$, so `]` exits cleanly.
    - $\text{pc}$ traverses $55$ `0x01` no-ops + `0x00` (`56` steps), enters the newly copied $T_j'$ at $\text{pc}=64$, executes `.` ($M[63]=0 \to M[127]=0$, `1` step), `[` skips to `]` since $M[63]=0$ (`1` step), traverses $56$ no-ops (`56` steps), halts at $\text{pc}=128$.
    - **Total:** **368 steps** ($256$ active ops $\ll 8192$). Produces an exact 64-byte daughter copy $T_j' = T_{\text{rep}}$ in **1 encounter** for any $T_{\text{any}}$.
- **`bff_noheads` 64-byte witness:**
  `++++++++[}}}}}}}}-]+.[}>.]` followed by `0x01` padding and trailing `0x00` (~450 steps $\ll 8192$, sets $h_1 = 64$ via $8 \times 8$ loop, restores $M[0]=1$, then copies $M[0..63] \to M[64..127]$).

### 3.3 Pair-Selection Laws & Explicit Law Distinction

> [!IMPORTANT]
> **Scientific Law Distinction (Challenge to `METAL.md`):** Upstream `cubff` well-mixed execution draws $N/2$ pairs **sequentially** (allowing intra-epoch causal chaining $(i,j)$ then $(j,k)$ and $\text{Poisson}(1)$ encounter degree per epoch). GPU-native **parallel disjoint matching** (4-round Feistel bijection $\pi$ pairing $(\pi(2m), \pi(2m+1))$, or 2D color-phase checkerboard) enforces **exact degree $= 1$** and **zero intra-phase chaining**. These are **distinct stochastic laws**! WP-01 validates bit-exact parity between `CPU-parallel` and `Metal-parallel`, and separately measures the distributional delta between `CPU-sequential (cubff)` and `CPU-parallel` in preflight.

- **`F1-WM` (Well-Mixed Parallel Disjoint):** At epoch $e$, apply 4-round Feistel cycle-walking permutation $\pi_e$ over $\{0, \dots, N-1\}$ keyed by `(root_seed, e)`; run $N/2$ disjoint pairs $(\pi_e(2m), \pi_e(2m+1))$ simultaneously.
- **`F1-SP` (2D Spatial Moore + Bounded Migration):** $W \times H$ torus ($256 \times 256 = 65{,}536$ cells). Each epoch executes **1 randomly ordered cycle of 8 vertex-disjoint color phases** (4 von Neumann: Even-X, Odd-X, Even-Y, Odd-Y; 4 diagonal: NE/SW even/odd, NW/SE even/odd), with phase permutation drawn from Philox `(root_seed, e, 0xFFFF)` to eliminate directional anisotropy. After each phase, bounded local migration swaps $(T_i, T_j)$ along a disjoint neighbor matching with probability $p_{\text{mig}} = 0.01$ per cell/epoch (and $p_{\text{mig}} = 0$ ablation in WP-02 if needed).

---

## 4. Substrate Family F3 — Operator Chemistry (WP-01 Bounded Feasibility Arm)

`F3` provides a **branchless, SIMD-uniform** continuous activation field with mutable local operator programs and direct ABI compatibility with K2 knowledge inheritance ([WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md)).

### 4.1 Local Cell State (224 Bytes/Cell Hot State)

At each cell $i$ on a $W \times H$ torus ($d = 16$ activation channels, $K = 16$ operator slots):
1. **Fast activation vector:** $a_i \in [-A_{\max}, A_{\max}]^{16}$ (FP32, $A_{\max} = 4.0$, **64 B**). Standardized with K2 ($d=16, A_{\max}=4.0$).
2. **Mutable operator sequence:** $P_i = (o_{i,0}, \dots, o_{i,15})$, 16 packed 32-bit slots (**64 B**):
   - `op_id` (3 bits, 8 ops), `src` (4 bits, channel $0..15$), `dst` (4 bits, channel $0..15$), `param_idx` (8 bits, bank/local index), `gain_q` (8 bits, signed fixed-point $\alpha = (\text{gain\_q} - 128)/64 \in [-2, +1.984]$), `gate` (5 bits: 4-bit channel + 1-bit sign).
3. **Mutable local parameters:** $\theta_i \in [-2, 2]^{16}$ (FP32 local biases/gains, **64 B**).
4. **Metadata & conservation state (`CellMetaF3`, 32 B):**
   - `resource` $r_i \in [0, R_{\max}]$ (FP32, $R_{\max} = 10.0$), `flags` (`uint8`), `pad` (`uint8[3]`), `lineage_id` (`uint64`), `parent_id` (`uint64`), `birth_epoch` (`uint32`), `edit_count` (`uint32`).
5. **Read-only shared coefficient bank (`coeff_bank`):** Optional $M=8$ low-rank operators $(U_b, V_b, b_b, g_b)$ with $d=16, r=4$ ($\|U_b V_b^\top\|_2 \le 1.0$). In spontaneous `D4_F3_ACT`, initialized with spectrum-bounded random orthogonal factors (zero LLM knowledge); in WP-04/WP-06 K2 integration, populated by extracted operators with **no privileged resource/survival rights**.
6. **Base C forward-compatible region table (`RegionMembership`, 32 B cold buffer):** `region_id[4]` (`uint32`), `q[4]` (`float` $\in [0,1]$). Static in WP-01, verified in Track A conservation fixture `A5`.

### 4.2 Bounded 8-Operator Set (No Built-In Whole-Sequence Clone)

During a disjoint pair encounter $(i, j)$ in color phase $\phi$, cell $i$ executes its 16 slots $k = 0 \dots 15$ in order (branchless predicated evaluation), followed symmetrically by $j$ reading $i$'s **pre-phase snapshot** (eliminating order asymmetry within the pair):

| `op_id` | Mnemonic | Exact Transition | Resource Cost | Notes |
|---:|---|---|---:|---|
| `0` | `NOP` | No state change | `0` | Decoupled from `0x00` erasure; `WRITE_BLOCK4` never defaults to zero-fill. |
| `1` | `MIX` | $a_i[\text{dst}] \leftarrow \text{clip}((1 - |\tilde\alpha|) a_i[\text{dst}] + \tilde\alpha a_i[\text{src}] + \theta_i[\text{dst}])$ where $\tilde\alpha = \text{clip}(\alpha, -0.5, 0.5)$ | `0` | Bounded convex/signed mix. |
| `2` | `GATE` | $a_i[\text{dst}] \leftarrow \text{clip}(a_i[\text{dst}] \cdot \sigma(\alpha \cdot a_i[\text{src}]))$ | `0` | Multiplicative contextual gating. |
| `3` | `PROJ_LR` | $a_i \leftarrow \text{clip}(a_i + \beta \cdot \text{clip}(U_b (V_b^\top a_i) + b_b, -2, 2))$ with $\beta = \text{clip}(\alpha, -0.5, 0.5)$ | `c_proj = 0.01` | K2-compatible rank-4 transform ($b = \text{param\_idx} \bmod M$). |
| `4` | `DIFFUSE_NBR` | $\Delta = \text{clip}(0.25\,\alpha\,(a_i[\text{src}] - a_j^{\text{snap}}[\text{dst}]), -1, 1)$; emits $-\Delta$ to $j$'s outbox, adds $+\Delta$ to $a_i[\text{src}]$ | `c_emit = 0.005` | Antisymmetric exchange; deterministic fixed-order `(N,E,S,W)` outbox reduction. |
| `5` | `SUPPRESS` | $a_i[\text{dst}] \leftarrow a_i[\text{dst}] \cdot (1 - 0.5\,\sigma(\alpha \cdot a_i[\text{src}]))$ | `0` | Bounded inhibitory damping. |
| `6` | `WRITE_BLOCK4` | Let `blk = (dst >> 2) & 3` (4-slot block $0..3$). If $r_i \ge 4 c_w$ AND $\text{sign}(\text{gate})\cdot a_i[\text{gate\_ch}] > 0.25$: copy 4 contiguous slots $P_j[4\text{blk}..4\text{blk}+3] \leftarrow P_i[4\text{blk}..4\text{blk}+3]$ and $\theta_j[4\text{blk}..4\text{blk}+3] \leftarrow \theta_i[4\text{blk}..4\text{blk}+3]$, $r_i \leftarrow r_i - 4 c_w$ | `4*c_w = 0.20` | **Bounded 4-slot primitive (swarm cross-critique fix D9):** avoids cross-neighbor cursor spraying; requires 4 `WRITE_BLOCK4` slots for full 16-slot copy (not a 1-op whole clone!), leaving 12 slots for signal processing. |
| `7` | `MUTATE_PARAM` | If $r_i \ge c_m$: $\theta_i[\text{dst}] \leftarrow \text{clip}(\theta_i[\text{dst}] + 0.1\,\eta, -2, 2)$, $r_i \leftarrow r_i - c_m$ ($\eta \sim \mathcal{U}(-1,1)$ via Philox) | `c_m = 0.01` | Local continuous parameter plasticity. |

### 4.3 Strict Resource Conservation & Decoupling from Activation

- **Exact Conservation Law (verified in Track A `A5`):**
  $$\sum_{i=0}^{N-1} r_i(t+1) = \sum_{i=0}^{N-1} r_i(t) + \sum_{i=0}^{N-1} I_i(t) - \sum_{i=0}^{N-1} D_i(t) - \sum_{i=0}^{N-1} C_{\text{exec},i}(t)$$
  where $I_i(t) = I_0 = 0.02$ is uniform baseline inflow (capped so $r_i \le R_{\max}$, excess logged as `overflow_dissipated`), $D_i(t) = \gamma_r r_i(t)$ ($\gamma_r = 0.005$) is passive dissipation, and $C_{\text{exec},i}(t)$ is the exact sum of funded `PROJ_LR`/`DIFFUSE_NBR`/`WRITE_BLOCK4`/`MUTATE_PARAM` costs.
- **Strict Decoupling:** Activation magnitude $\|a_i\|$ **never** manufactures resource $r_i$. Every `clip` event and every non-finite guard (`!isfinite(x)`) increments atomic telemetry counters (`clip_count`, `nan_count`); any `nan_count > 0` triggers immediate `INVALID_NUMERIC` halt, and `clip_rate > 5%` flags an instability warning.
- **Exogenous Mutation:** Independent per-slot mutation $p_{\text{mut}} = 1/4096$ flips a random field of $o_{i,k}$ or perturbs $\theta_{i,k}$; disabled in fixed-law control `B2_F3_FIXED` (where `WRITE_BLOCK4` and `MUTATE_PARAM` are also disabled).

---

## 5. Substrate Family F2 — Register Chemistry (Designed in WP-01, Execution Deferred to WP-02)

To preserve architectural diversity without overloading WP-01's 6–8h budget, `F2` is locked mathematically here for WP-02 execution:

- **Local State (192 B/cell):** 64-byte executable tape $P_i \in \{0..255\}^{64}$, activation vector $a_i \in [-4, 4]^{16}$ (64 B), `CellMetaF2` (32 B: `resource`, `lineage_id`, `regs[4]`, `pc/h0/h1/flags`), and `RegionMembership` (32 B).
- **Ephemeral Encounter Registers (reset per encounter):** $h_0, h_1 \in \{0..127\}$, $\text{pc} \in \mathbb{Z}$, byte register $R_0 \in \{0..255\}$ (initialized to `0xFF`, **not `0x00`**, to prevent EXP-0008 zero-register erasure!), float registers $F_0, F_1 \in [-4, 4]$.
- **16-Op Core (uniformly tiled over 256 byte values with 50% `NOP` density, `0x00` is `NULL` terminator not `STORE`):**
  `INC_H0`, `DEC_H0`, `INC_H1`, `DEC_H1`, `JZ`, `JNZ`, `LOAD_B` ($R_0 \leftarrow M[h_0]$), `STORE_B` ($M[h_1] \leftarrow R_0$, cost $c_w = 0.02$, **requires prior `LOAD_B` flag** to prevent uninitialized erasure), `INC_B`, `DEC_B`, `LOAD_A` ($F_0 \leftarrow a_{\text{pair}}[h_0 \bmod 16]$), `STORE_A` ($a_{\text{pair}}[h_1 \bmod 16] \leftarrow \text{clip}(F_0)$), `FMA_A` ($F_0 \leftarrow \text{clip}(F_0 + 0.25\,F_1)$), `MOD_GATE`, `EMIT_A` (cost $c_e = 0.005$), `NOP`.
- **Fuel Reachability Proof ($F_{\max} = 2048$):** Minimal byte-copy loop (`LOAD_B, STORE_B, INC_H0, INC_H1, JNZ`) takes $5$ ops/byte $\times 64$ bytes $= 320$ ops (+ setup $\approx 330 \ll 2048$), proving primitive self-replication is reachable without a clone opcode.

---

## 6. Base C — Overlapping Rhythmic Fields (Forward-Compatible WP-01 Layout)

WP-01 does **not** run adaptive overlapping rhythms (deferred to WP-03), but enforces **unique physical ownership** from day one so WP-03 requires zero state-schema rewrite:

- Each cell $i$ has **one authoritative physical owner** (`CellState[i]`).
- Up to $M_{\max} = 4$ logical regions may overlap cell $i$ via static `region_id[4]` and membership weights $q_{ir} \in [0, 1]$ (e.g., overlapping $8 \times 8$ windows with stride $4$ on the $256 \times 256$ torus).
- Logical overlap between regions $r, s$ is precomputed over sparse adjacency ($\deg \le 8$):
  $$O_{rs} = \begin{cases} \dfrac{\sum_i \min(q_{ir}, q_{is})}{\sum_i \max(q_{ir}, q_{is})} & \text{if } \sum_i \max(q_{ir}, q_{is}) > 0, \\ 0 & \text{otherwise.} \end{cases}$$
- **Strict Non-Duplication Invariant (verified in `A5`):** Overlapping membership $q_{ir}$ grants **read views only**; resource inflow $I_i(t)$, execution fuel, and write commits belong exclusively to cell $i$'s physical owner. In WP-03, each region $r$ carries a local beat clock $\phi_r(t)$ distinct from pairwise exchange hazard $\lambda_{rs} = \text{clip}(\lambda_0 + k O_{rs}, 0, \lambda_{\max}) \cdot f_{\text{mod}}(m_r, m_s)$.

---

## 7. Minimal Activation / Sensorimotor Positive Control Fixture (`A6`)

To verify that F3's activation and operator machinery can express causal sensor→operator→actuator mapping (without claiming spontaneous emergence):

- **Fixture `A6_F3_SENSOR_ACTUATOR` (Track A):** A $32 \times 32$ F3 grid with a 4-cell sensor strip ($x=0$, injected stimulus $s_t \in \{-1, +1\}$ on channel $0$) and a 4-cell actuator strip ($x=3$, reading channel $1$ sign as binary action $y_t \in \{-1, +1\}$).
- **Positive Control:** Seed a hand-constructed 3-op relay program (`DIFFUSE_NBR` along $+x$ + `MIX` channel $0 \to 1$) across $x \in \{0,1,2,3\}$. Pass criterion: actuator matches delayed stimulus $y_{t+4} = s_t$ with $> 95\%$ accuracy over 200 steps.
- **Negative Controls:** (a) Disconnected actuator (`DIFFUSE_NBR` severed at $x=2$), (b) zero-input stimulus ($s_t = 0$). Pass criterion: both stay at chance ($50\% \pm 5\%$), proving zero hidden sensor→actuator leakage.

---

## 8. Observability: Separating Erasure, Hashing, Copying, and Function

1. **Lineage IDs vs. Tape/Program Hashes:** Hash equality (`blake3(T_i)`) is **not** causal replication (identical all-zero tapes share one hash). Every `WRITE_OP` / BFF `.` `,` commit tracks causal byte/slot transfer provenance (`bytes_copied_from_partner`, `nonzero_bytes_copied`). A **causal copy witness** requires $\ge 75\%$ non-zero byte/slot transfer from partner $i$ into $j$ in a single encounter (F1) or across tracked cursor cycles (F3).
2. **Effective Edit Decomposition:** Decompose every changed byte/slot into `erase_to_zero`, `copy_motif`, and `other_mutation` so zero-poisoning cannot masquerade as high evolutionary activity.
3. **Isolated Functional Fingerprints (Read-Only):** At checkpoints, sample $K=256$ cells and evaluate each program in an isolated sandbox (zero effect on live soup) on $M=8$ standardized orthogonal probe tapes (F1) or probe vectors $x^{(1..8)} \in \mathbb{R}^{16}$ (F3). Measure output displacement $\|\Delta a\|_2$, effective rank, and input-conditional variance to separate inert replicators from nontrivial signal processors.
