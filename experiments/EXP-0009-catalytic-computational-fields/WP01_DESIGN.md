# EXP-0009 (C³-F) — WP-01 Mathematical Physics & Substrate Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 2 — Addressing PI Review R1–R6)`  
**Branch:** `research/exp-0009-c3f`  
**Date:** 2026-12-03  
**Charter preserved:** This document extends (and does not overwrite) [SPEC.md](SPEC.md), [FOUNDATIONS.md](FOUNDATIONS.md), [EVOLUTION.md](EVOLUTION.md), and [EXPERIMENTATION.md](EXPERIMENTATION.md). All design decisions and PI-review corrections are logged in [DECISIONS.md](DECISIONS.md).

---

## 1. Scientific Scope & Explicit Boundaries

| Hypothesis (`SPEC.md`) | Tested in WP-01? | Exact Operational Test & Honest Qualification |
|---|---|---|
| **H1 (De novo replicators without clone opcode)** | **YES (Primary — F1)** | Reproduce upstream `cubff` BFF (`D1_F1_CUBFF_REF`) and 2D spatial/migration derivatives (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`) from uniform random bytes with zero built-in clone opcode. Note: `0/N` transitions at finite exposure is a **right-censored null** with exact Clopper-Pearson upper bound at the common observed horizon, **not** a proof of non-existence. |
| **H2 (Locality + bounded migration enables succession/recovery)** | **YES (Primary — F1)** | Compare `D2_F1_SP` (2D Moore + migration) vs `D1_F1_CUBFF_REF` (well-mixed upstream), `B4_F1_NOMIG` (spatial, $p_{\text{mig}}=0$), and checkpoint `I2_SPATIAL_SCRAMBLE` (paired against sham clone) at **equalized encounter-epochs**. |
| **H3 (Mutable local activation operators beat fixed-law controls)** | **BOUNDED FEASIBILITY (F3)** | Compare free-running `D4_F3_ACT` against exposure- and init-matched `B2_F3_FIXED` plus read-only functional probes on identical novel inputs/histories and `I3_F3_ACT_CLAMP` vs sham. Note: edit-count shifts under activation clamp are expected because `WRITE_BLOCK4` is activation-gated and are **not** by themselves H3 proof; WP-01 tests evolving-operator feasibility and functional diversity, not full adaptive cognition. |
| **H4 (Overlapping regions & asynchronous rhythms)** | **CANDIDATE LAYOUT & TRACK A ONLY** | WP-01 verifies static unique-ownership / non-duplication invariants (`A4`, `A5`) on one candidate layout ($M_{\max}=4$ overlapping windows, not a permanent schema cap). Dynamic region adaptation, independent beat clocks, and exchange hazards are deferred to **WP-03**. |
| **H5 (Closed sensorimotor selection)** | **EXPRESSIBILITY CONTROL ONLY (`A6`)** | `A6` verifies a synthetic F3 sensor→relay→actuator positive control vs zero-input and severed-relay negative controls. Open-ended sensorimotor ecology is deferred to **WP-05**. |
| **H6 (LLM-derived compact operator inheritance & correction)** | **INDEPENDENT PILOT (K2)** | Specified in [WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md); runs in a **decoupled non-concurrent slot** (~2.5–3.5 h) with symmetric observations, shared ABI, and explicit teacher-free online correction protocol. |
| **H7 (Metal-native execution preserves scientific law at scale)** | **YES (Primary — F1 & F3)** | Verify exact bit-parity (`CPU` $\leftrightarrow$ `Metal` for F1), exact fixed-point resource conservation (`dR == 0` for F3), FP32/FP64 short-horizon parity, and sustained developmental throughput vs C++20 CPU. |

**WP-01 Scope Ruling ([DECISIONS.md](DECISIONS.md) D1):** Execute **F1 + F3** in the WP-01 GPU/CPU campaign. **F2** (Register Chemistry) remains a **provisional future candidate** (not mathematically locked) deferred to WP-02.

---

## 2. Prior-Art Pinning & Provenance

| Artifact / Paper | Pinned Revision / Identifier | License / Attribution | Role in WP-01 |
|---|---|---|---|
| Agüera y Arcas et al., *Computational Life* (arXiv:2406.19108v2) | `paradigms-of-intelligence/cubff` commit `f212e849027c98fcf4b242eccfb5fed435223e23` (`2025-08-17T08:58:17Z`), inspected `bff.inc.h`, `common.h`, `common_language.h` | **Apache-2.0** (Google LLC; retain copyright/license notice if any source is adapted) | Exact upstream reference for `F1` (`InitPrograms`, Fisher-Yates `do_shuffle`, `SplitMix64`, `MutateAndRunPrograms`, `CheckSelfRep`). |
| EXP-0007 (`experiments/EXP-0007-semantic-inheritance/REPORT.md`) | PR #22 (`experiment/exp-0007-semantic-inheritance`) | Repo license | Prior negative/qualified evidence on raw residual-stream projections and non-durable within-episode recall. |
| EXP-0008 (`experiments/EXP-0008-emergent-computational-dynamics/REPORT.md`, `WP_FOLLOWUP_02_PLAN.md`) | PR #25 (`5dcb6fd4`); WP-02 live runs **PROVISIONAL / UNVERIFIED** (no final WP-02 PR merged as of 2026-12-03) | Repo license | Mechanistic warnings: built-in `COPY_SPLIT` saturation, zero-register erasure attractors, diffusion counter inflation. |
| Hernandez et al., *Linearity of Relation Decoding in Transformer LMs* (arXiv:2308.09124) | Published reference | Academic | Motivates K2 affine/low-rank operator extraction (`K2-LRE` vs `K2-distill`). |

---

## 3. Substrate Family F1 — Tape Chemistry (Exact Upstream BFF Reference + Spatial Derivatives)

### 3.1 Exact Upstream `cubff@f212e849` Semantics (`common_language.h` & `bff.inc.h`)

> [!IMPORTANT]
> **R1 Correction to D2:** Inspection of `common_language.h:407–493` confirms that upstream `cubff` **already executes parallel disjoint pair matching** (NOT sequential Poisson-degree draws): each epoch resets `s[i] = i`, runs Fisher-Yates `do_shuffle` via `SplitMix64`, and launches `MutateAndRunPrograms` on `N/2` disjoint pairs `(s[2k], s[2k+1])` with ordered orientation (`p1` = first half `0..63`, `p2` = second half `64..127`). Serial CPU evaluation of a precomputed disjoint matching is **mathematically identical** to GPU execution, enabling an exact upstream port on Metal.

- **Population & Scale:** Upstream default is $N = 131{,}072$ (`128 * 1024`) tapes of `kSingleTapeSize = 64` bytes. WP-01 uses $N = 65{,}536$ (`256 × 256` torus, explicitly labeled **half-scale reproduction** vs upstream `131,072`, or `131,072` if preflight confirms affordable sustained depth).
- **Exact Upstream Initialization (`InitPrograms`, `common_language.h:145–155`):**
  For `zero_init = false`, tape `index` byte `i` is `SplitMix64(64 * N * seed + 64 * index + i) % 256`.
- **Exact Upstream Pairing (`common_language.h:418–493`):**
  - Default well-mixed (`permute_programs = true, fixed_shuffle = false`): each epoch $e$ resets `s[0..N-1] = 0..N-1`, then for `i = N-1` down to `0` swaps `s[i]` with `s[SplitMix64(seed_fn(e * N + i)) % (i + 1)]`. Disjoint pairs are `(s[2k], s[2k+1])` for $k \in [0, N/2)$.
  - Upstream spatial (`allowed_interactions` non-empty): shuffles `shuffle_tmp_buf` and greedily matches unused cells `(i, neigh)`; unmatched cells still undergo the mutation pass (`ops = 0`).
  - **Derivative Variants (explicitly labeled non-upstream):**
    - *Philox/Feistel permutation:* optional GPU-only derivative (zero host shuffle upload) benchmarked against upstream Fisher-Yates in preflight.
    - *2D Spatial Moore Color Phases + Migration (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`):* $256 \times 256$ torus. **Normalized encounter-epoch:** 1 encounter-epoch executes **1 of the 8 vertex-disjoint Moore color phases** (cycling through a Philox-permuted 8-phase order), delivering **$N/2$ encounters and 1 mutation pass per encounter-epoch — exact 1:1 exposure parity with `D1_F1_CUBFF_REF`** (fixing the prior 8× mismatch!). Migration swaps $(T_i, T_j)$ along a disjoint neighbor matching with hazard $p_{\text{mig}} \in \{0.0,\; 0.01\}$ **per encounter-epoch**.
- **Exact Upstream Pre-Execution Mutation (`common_language.h:172–180`):**
  For each byte $i \in \{0, \dots, 127\}$ of pair `index` at epoch $e$: `rng = SplitMix64((N * seed_fn(e) + index) * 128 + i)`; `repl = rng & 0xFF`; `prob_rng = (rng >> 8) & ((1ULL << 30) - 1)`; if `prob_rng < mutation_prob` (`1 << 18`, i.e. `1/4096`), set `tape[i] = repl`.
- **Exact VM Execution (`bff.inc.h:274–335`, `stepcount = 8192`):**
  - `bff_heads` (`bff.cu`): `h0 = tape[0] & 127`, `h1 = tape[1] & 127`, `pc = 2`.
  - `bff_noheads` (`bff_noheads.cu`): `h0 = 0`, `h1 = 0`, `pc = 0`.
  - 10 active opcodes (`[ ] + - . , < > { }`), `0x00 = kNull`, 245 `kNoop`s. `h0, h1` wrap `& 127` each step; `pc < 0` or `pc >= 128` halts immediately; `.` is `tape[h1] = tape[h0]`, `,` is `tape[h0] = tape[h1]`.

### 3.2 Exact Verified Track A Witnesses (R1 Corrected)

1. **`A1_heads` (`bff_heads`, exact trace = 370 steps $\ll 8192$):**
   `T_i = [0x80, 0x40, '.', '[', '}', '>', '.', ']', 0x01 x 55, 0x00]` (64 B).
   - Trace: `M[0]=128 -> h0=0`, `M[1]=64 -> h1=64`, `pc=2`. `pc=2` (`.`: 1) + `pc=3` (`[`: 1) + `}>.]` × 63 (`252`, exiting at `h0=63, M[63]=0`) + `pc=8..63` no-ops (`56`) + `T_j'` header `0x80, 0x40` (`2`) + `pc=66` (`.`: 1) + `pc=67` (`[` skips to `pc=72`: 1) + `pc=72..127` no-ops (`56`) = **370 steps**. Produces exact $T_j' = T_i$.
2. **`A1_noheads` (`bff_noheads`, exact trace = 508 steps $\ll 8192$, zero self-clobbering):**
   `T_i = [0x00, '+', '+', '+', '+', '+', '+', '+', '+', '[', '}', '}', '}', '}', '}', '}', '}', '}', '-', ']', '.', '>', '}', '[', '.', '}', '>', ']', '.', 0x01 x 34, 0x00]` (64 B: `1+8+11+3+5+1+34+1`).
   - Trace: `M[0]=0x00` (1) $\to$ `++++++++` sets `M[0]=8` (8) $\to$ `[` (1) $\to$ `}}}}}}}}-]` × 8 sets `h1=64` and restores `M[0]=0` (80) $\to$ `.>}` copies `M[0]->M[64]`, `h0=1, h1=65` (3) $\to$ `[` enters (`M[1]='+'=43 != 0`: 1) $\to$ `.}>]` × 62 copies `M[1..62]->M[65..126]`, exits at `M[63]==0` (248) $\to$ `.` copies `M[63]=0->M[127]` (1) $\to$ 35 no-ops (35) = `378`. On `T_j'` (`pc=64..127`, `h0=63, h1=127, M[63]=0`): `M[64]=0` (1) $\to$ `++++++++` sets `M[63]=8` (8) $\to$ `[` (1) $\to$ `}}}}}}}}-]` × 8 sets `h1=63` and restores `M[63]=0` (80) $\to$ `.>}` sets `h0=64, h1=64` (3) $\to$ `[` skips (`M[64]==0`: 1) $\to$ `.` (1) $\to$ 35 no-ops (35) = `130`. **Total = 508 steps**; $T_i' = T_j' = T_i$.
3. **`A2` Fuel-Exhaustion Fixture (stable nonzero tested byte, unmodified loop):**
   - `bff_noheads`: `T_i = ['+', '[', '>', '<', ']', 0x00 x 59]`, `T_j = [0x00 x 64]` (`M[0]=44 != 0`, `h0` toggles `0 <-> 1`, halts at exact `s = 8192`).
   - `bff_heads`: `T_i = [0x02, 0x40, '[', '>', '<', ']', 0x00 x 58]`, `T_j = [0x00 x 64]` (`h0=2`, `M[2]='['=91 != 0`, `h0` toggles `2 <-> 3`, halts at exact `s = 8192`).
   - Additional `A2` sub-checks: unmatched `[` / `]` halt, `h0`/`h1` wrap at `0 <-> 127`, self-write, and exact `SplitMix64` mutation test vectors against upstream `cubff`.
4. **`A3` Poison & Recovery Fixture:** Clearly separates (a) **positive recovery control** (all-zero poisoned soup + 1% seeded `T_rep`) from (b) **unseeded spontaneous controls** ($\mu=0$ vs $\mu=1/4096$).

### 3.3 Replication & Lineage Verification (Replacing Naïve Write Masks)

- **Upstream `CheckSelfRep` Comparator (`common_language.h:204–275`):** At checkpoints, evaluate sampled candidates ($K=256$ cells, reporting sampling sensitivity) in **both orientations** (`T_cand || T_noise` and `T_noise || T_cand`) over `kNumIters = 13` randomized noise partners and `1 + kNumExtraGens = 5` generations (daughter replaces parent each generation).
- **Sampled Value-Provenance Tracing:** Rather than inferring replication from raw `48/64` write masks or excluding zeros by fiat, trace actual byte-value provenance (including chained reads, overwrites, and exogenous mutations) on a bounded sampled cohort, separating **exact/full self-replication**, **partial/motif propagation**, **zero-poisoning**, and **convergent hash identity**. Record per-root **first verified functional-replication epoch** alongside `blake3` diversity.

---

## 4. Substrate Family F3 — Operator Chemistry (R2 Mathematically Closed)

`F3` is a branchless, SIMD-uniform continuous activation field with mutable 16-slot operator programs and an exact shared ABI with K2 ([WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md)).

### 4.1 Local Cell State (256 Bytes/Cell Total — Outbox Eliminated via Direct Pair Commit)

At each cell $i$ on a $W \times H$ torus ($d = 16$, $K = 16$):
1. **Fast activation vector:** $a_i \in [-4.0, +4.0]^{16}$ (FP32, **64 B**). Init: $a_i \sim \mathcal{U}(-0.5, 0.5)^{16}$.
2. **Mutable operator sequence:** $P_i = (o_{i,0}, \dots, o_{i,15})$, 16 packed `uint32_t` slots (**64 B**). Init: uniform random `uint32_t` via Philox. Exact bit-fields:
   - `[2:0]` `op_id` (`0..7`), `[6:3]` `src` (`0..15`), `[10:7]` `dst` (`0..15`), `[18:11]` `param_idx` (`0..255`, bank index `param_idx & 7`), `[26:19]` `gain_q` (`0..255`; signed $\alpha_s = (\text{gain\_q} - 128)/128 \in [-1, +0.992]$; unsigned $\alpha_+ = \text{gain\_q}/255 \in [0, 1]$), `[30:27]` `gate_ch` (`0..15`), `[31]` `mode_flag` (for `op_id=6`: `0 = WRITE_BLOCK4`, `1 = WRITE_SLOT`; reserved `0` for other ops).
3. **Mutable local parameters:** $\theta_i \in [-2.0, +2.0]^{16}$ (FP32, **64 B**). Init: $\theta_i \sim \mathcal{U}(-0.25, 0.25)^{16}$.
4. **Metadata & Exact Fixed-Point Resource (`alignas(16) CellMetaF3`, 32 B):**
   - `r_micro` (`int32_t`, fixed-point micro-units where `1.0 = 1_000_000`, $r_{\text{init}} = 1{,}000{,}000$, $R_{\max} = 4{,}000{,}000$), `flags` (`uint32_t`), `lineage_id` (`uint64_t`), `parent_id` (`uint64_t`), `birth_epoch` (`uint32_t`), `edit_count` (`uint32_t`). Exact integer accounting eliminates FP32 drift in conservation verification!
5. **Candidate Base C cold table (`alignas(16) RegionMembership`, 32 B):** `region_id[4]` (`uint32_t`), `q[4]` (`float`). Static in WP-01 (`M_max=4` is one candidate hypothesis, not a permanent cap).
6. **Shared Read-Only Operator Bank (`coeff_bank`):** $M=8$ low-rank operators $(U_b, V_b, b_b)$ with $U_b, V_b \in \mathbb{R}^{16 \times 4}$, $b_b \in \mathbb{R}^{16}$, $\|U_b V_b^\top\|_2 \le 0.5$ (`304 B/op` = `2,432 B` FP16 binary ABI, decoded to FP32 at load). In spontaneous `D4_F3_ACT`, initialized with spectrum-bounded random orthogonal factors (zero LLM knowledge).

### 4.2 Symmetric Pre-Phase Snapshot, Direct Pair Commit & Exact 8-Op Table

Because each 2D color phase pairs **strictly vertex-disjoint** cells $(i, j)$, WP-01 uses **symmetric pre-phase snapshots + direct pair commit** (eliminating the 256 B/cell outbox and second dispatch; outboxes are reserved for future inter-tile messaging in WP-03):
1. **Snapshot:** Read $(a_i^{\text{pre}}, P_i^{\text{pre}}, \theta_i^{\text{pre}}, r_i^{\text{pre}})$ and $(a_j^{\text{pre}}, P_j^{\text{pre}}, \theta_j^{\text{pre}}, r_j^{\text{pre}})$ into registers.
2. **Independent Evaluation:** Evaluate $P_i^{\text{pre}}$ (`k=0..15`) producing self activation delta $\Delta a_i^{\text{self}}$, partner diffusion flux $\Delta a_{i\to j}$, local $\theta_i$ edits, and bounded partner code-write intents $W_{i\to j}$; symmetrically evaluate $P_j^{\text{pre}}$ against $i$'s **unmodified snapshot**. Neither cell sees code edits made during the current encounter.
   - **Affordability:** Track `r_rem = r_pre` across `k=0..15`; if `r_rem < cost(op)`, skip slot (`skipped_unaffordable++`), else deduct `cost` and execute.
3. **Deterministic Commit & Conflict Priority:**
   - *Activations:* Check `isfinite` **before** clamping (`!isfinite` triggers immediate `INVALID_NUMERIC` halt). Sum `a_new = a_pre + delta_self + delta_from_partner`, then clamp to `[-4.0, +4.0]` while accumulating `clipped_delta_sum += |a_new - clip(a_new)|` and `clip_count`.
   - *Code/Params:* Incoming partner `WRITE_BLOCK4`/`WRITE_SLOT` intent overrides self `MUTATE_PARAM` on the same slot index $s$; within one cell's pass, higher slot index $k$ wins.
   - *Resource Ledger (exact integer micro-units per encounter-epoch):*
     $$r_i(t+1) = \min\!\Big(R_{\max},\; r_i(t) - C_{\text{exec},i}(t) - \lfloor 0.005\,r_i(t) \rfloor + I_0\Big)$$
     with $I_0 = 20{,}000$ (`0.02`), logging exact integer `overflow_i` whenever capped at $R_{\max}$ so `sum(r(t+1)) == sum(r(t)) + sum(I_0) - sum(dissip) - sum(C_exec) - sum(overflow)` holds with **exact integer residual `0`**!

| `op_id` | Mnemonic | Exact Transition | Cost (micro) | Notes |
|---:|---|---|---:|---|
| `0` | `NOP` | No-op | `0` | Decoupled from erasure. |
| `1` | `MIX` | $a[\text{dst}] \mathrel{+}= 0.5\,\alpha_s\,(a[\text{src}] - a[\text{dst}]) + 0.1\,\theta[\text{dst}]$ | `0` | Bounded linear mixing. |
| `2` | `GATE` | $a[\text{dst}] \leftarrow a[\text{dst}] \cdot \sigma(2\,\alpha_s\,a[\text{src}])$ | `0` | Multiplicative gating. |
| `3` | `PROJ_LR` | $a \leftarrow a + \alpha_+\,U_b(V_b^\top a) + b_b$ (harmonized 1:1 with K2 ABI!) | `10,000` (`0.01`) | $b = \text{param\_idx} \bmod 8$; shared K2/F3 equation. |
| `4` | `DIFFUSE_NBR` | **True diffusion (R2 fix):** $\Delta = 0.25\,\alpha_+\,(a_j^{\text{pre}}[\text{src}] - a_i^{\text{pre}}[\text{src}])$; adds $+\Delta$ to $i$ and $-\Delta$ to $j$ | `5,000` (`0.005`) | Attenuates differences; exact sum conservation before clamp. |
| `5` | `SUPPRESS` | $a[\text{dst}] \leftarrow a[\text{dst}] \cdot (1 - 0.5\,\sigma(2\,\alpha_s\,a[\text{src}]))$ | `0` | Bounded inhibition. |
| `6` | `WRITE_BLOCK4` | Let `blk = (dst >> 2) & 3`. If `r_rem >= 200,000` AND $a_i[\text{gate\_ch}] > 0.0$: emit write intent copying 4 slots `4*blk..4*blk+3` of $(P_i^{\text{pre}}, \theta_i^{\text{pre}})$ to $j$ (`mode_flag=1`: 1-slot `WRITE_SLOT`, cost `50,000`) | `200,000` (`0.20`) | **Designed block-copy primitive** (explicitly NOT BFF-like de novo full-tape copy). |
| `7` | `MUTATE_PARAM` | If `r_rem >= 10,000`: $\theta_i[\text{dst}] \leftarrow \text{clip}(\theta_i[\text{dst}] + 0.1\,\eta, -2, 2)$, $\eta \sim \mathcal{U}(-1,1)$ | `10,000` (`0.01`) | Local continuous parameter plasticity. |

### 4.3 Verified `WRITE_BLOCK4` Copying Witness & `A6` Relay Trace (R2)

- **Verified 4-Block Copying Witness (`A1_F3_REP`):** With $r_i = 1.0$ (`1,000,000` micro) and $a_i[0] = 1.0 > 0.0$:
  - Slots `0..11`: `[PROJ_LR(b=0), DIFFUSE_NBR(src=0, gain_q=255), NOP x 10]` (cost `15,000`).
  - Slots `12..15`: `WRITE_BLOCK4(dst=0, gate_ch=0)`, `(dst=4, gate_ch=0)`, `(dst=8, gate_ch=0)`, `(dst=12, gate_ch=0)` (cost `4 × 200,000 = 800,000`).
  - Total cost `815,000 <= 1,000,000`. Copies all 16 slots and $\theta_i$ to $j$ in 1 encounter; daughter $j$ is verified 100% functional on a second partner.
- **Exact `A6` Sensor→Relay→Actuator Trace (4-Phase von Neumann, No Torus Bypass):**
  - $32 \times 32$ grid with open-boundary mask on column $x=31$ (prevents torus wraparound bypass). Relay chain `(0,0) -> (1,0) -> (2,0)` runs `DIFFUSE_NBR(src=0, gain_q=255)` ($\alpha_+ = 1.0$).
  - Balanced held-out binary stimulus $s \in \{-2.0, +2.0\}$ injected at `(0,0)` channel 0 (`t=0`, cleared elsewhere):
    - Phase `E-even`: $a_{(1,0)}[0] = 0.25 \cdot s = \pm 0.50$.
    - Phase `E-odd`: $a_{(2,0)}[0] = 0.25 \cdot (\pm 0.50) = \pm 0.125$, exceeding actuator threshold $|\theta_{\text{act}}| = 0.05$ at exact causal latency **2 phases** (exact attenuation `1/16`, `100%` sign match).
  - **Negative Controls (R2 fix):** (a) **Zero-input ($s=0$):** verify `false_activation_rate == 0%` (`|a_(2,0)[0]| < 0.05`, NOT "50% accuracy vs zero"); (b) **Severed relay (`NOP` at `(1,0)`):** verify `|a_(2,0)[0]| == 0.0` (`0%` stimulus-linked activation).

---

## 5. Provisional Future Candidates (Not Locked in WP-01)

- **F2 (Register Chemistry):** Deferred to WP-02 as a **provisional candidate** (jump targets, register-load/store funding, and opcode alphabet remain open for WP-02 design rather than locked here).
- **Base C (Overlapping Rhythmic Fields):** Static overlap conservation (`A5`) tests unique physical ownership on one candidate layout ($M_{\max}=4$ windows); dynamic membership $q_{ir}$, independent beat clocks $\phi_r(t)$, pairwise exchange hazards $\lambda_{rs}$, and sparse adjacency remain open hypotheses for WP-03.
