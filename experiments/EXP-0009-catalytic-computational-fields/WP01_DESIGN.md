# EXP-0009 (C³-F) — WP-01 Mathematical Physics & Substrate Design

**Status:** `PROPOSED — DESIGN ONLY / NOT RUN (Rev 3 — Focused Closure After Second PI Review)`  
**Branch:** `research/exp-0009-c3f`  
**Date:** 2026-12-03  
**Charter preserved:** Extends (and does not overwrite) [SPEC.md](SPEC.md), [FOUNDATIONS.md](FOUNDATIONS.md), [EVOLUTION.md](EVOLUTION.md), and [EXPERIMENTATION.md](EXPERIMENTATION.md). Decisions and review resolutions are logged in [DECISIONS.md](DECISIONS.md).

---

## 1. Scientific Scope & Explicit Boundaries

| Hypothesis (`SPEC.md`) | Tested in WP-01? | Exact Operational Test & Honest Qualification |
|---|---|---|
| **H1 (De novo replicators without clone opcode)** | **YES (Primary — F1)** | Reproduce upstream `cubff` BFF (`D1_F1_CUBFF_REF`) and 2D spatial/migration derivatives (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`) from identical uniform random tapes with zero built-in clone opcode. `0/N` transitions at finite exposure is a **right-censored null** at the common horizon, not proof of non-existence. |
| **H2 (Locality + bounded migration enables succession/recovery)** | **YES (Primary — F1)** | Compare `D2_F1_SP` (2D Moore + migration) vs `D1_F1_CUBFF_REF` (well-mixed upstream), `B4_F1_NOMIG` ($p_{\text{mig}}=0$), and checkpoint `I2_SPATIAL_SCRAMBLE` vs sham at **equalized encounter-epochs** and identical initial soups. |
| **H3 (Mutable local activation operators beat fixed-law controls)** | **BOUNDED FEASIBILITY (F3)** | Compare free-running `D4_F3_ACT` against exposure- and init-matched `B2_F3_FIXED` (`4` paired seeds), read-only functional probes on identical novel inputs, and `I3_F3_ACT_CLAMP` vs sham. Edit-count shifts under activation clamp are expected from gated writes and are not alone H3 proof. |
| **H4 (Overlapping regions & asynchronous rhythms)** | **CANDIDATE LAYOUT & TRACK A ONLY** | Static unique-ownership / non-duplication invariants (`A4`, `A5`) on one candidate layout ($M_{\max}=4$, not a permanent cap). Dynamic rhythms deferred to **WP-03**. |
| **H5 (Closed sensorimotor selection)** | **EXPRESSIBILITY CONTROL ONLY (`A6`)** | `A6` verifies a synthetic F3 open-boundary relay positive control vs zero-input and severed-relay negative controls. Open-ended ecology deferred to **WP-05**. |
| **H6 (LLM-derived compact operator inheritance & correction)** | **INDEPENDENT PILOT (K2)** | Specified in [WP01_INHERITANCE_DESIGN.md](WP01_INHERITANCE_DESIGN.md); runs in an explicit owner-authorized independent non-concurrent slot (`K2-distill` priority; mechanistic LRE deferred). |
| **H7 (Metal-native execution preserves scientific law at scale)** | **YES (Primary — F1 & F3)** | Exact bit-parity (`CPU` $\leftrightarrow$ `Metal` for F1), exact `int32_t` fixed-point resource conservation (`dR == 0` for F3), short-horizon FP32/FP64 parity, and sustained throughput vs C++20 CPU. |

**Scope Ruling ([DECISIONS.md](DECISIONS.md) D1):** WP-01 executes **F1 + F3** only. **F2** (Register Chemistry) remains a **provisional future candidate** (not locked) deferred to WP-02.

---

## 2. Prior-Art Pinning & Provenance

| Artifact / Paper | Pinned Revision / Identifier | License / Attribution | Role in WP-01 |
|---|---|---|---|
| Agüera y Arcas et al., *Computational Life* (arXiv:2406.19108v2) | `paradigms-of-intelligence/cubff` commit `f212e849027c98fcf4b242eccfb5fed435223e23` (`2025-08-17T08:58:17Z`), inspected `bff.inc.h`, `common.h`, `common_language.h` | **Apache-2.0** (Google LLC; retain notice if any source adapted) | Exact upstream reference for `F1` (`seed_fn`, `InitPrograms`, Fisher-Yates `do_shuffle`, `SplitMix64`, `MutateAndRunPrograms`, `CheckSelfRep`). |
| EXP-0007 (`experiments/EXP-0007-semantic-inheritance/REPORT.md`) | PR #22 | Repo license | Prior negative/qualified evidence on raw residual projections & within-episode recall. |
| EXP-0008 (`experiments/EXP-0008-emergent-computational-dynamics/REPORT.md`, `WP_FOLLOWUP_02_PLAN.md`) | PR #25 (`5dcb6fd4`); WP-02 live runs **PROVISIONAL / UNVERIFIED** | Repo license | Lessons on built-in `COPY_SPLIT` saturation, zero-register erasure, and diffusion counter inflation. |

---

## 3. Substrate Family F1 — Tape Chemistry (Exact Upstream BFF Reference + Spatial Derivatives)

### 3.1 Exact Upstream `cubff@f212e849` Semantics (`common_language.h` & `bff.inc.h`)

All arithmetic uses unsigned 64-bit modulo arithmetic (`uint64_t`) matching `common_language.h:367–373`:
$$\mathrm{seed\_fn}(x) = \mathrm{SplitMix64}\!\Big(\mathrm{SplitMix64}(\text{params.seed}) \oplus \mathrm{SplitMix64}(x)\Big)$$

- **Exact Upstream Initialization (`InitPrograms`, `common_language.h:145–155, 370`):**
  Uses **`seed_fn(0)`** (not raw `params.seed`!): for tape `index` $\in \{0, \dots, N-1\}$ and byte `i` $\in \{0, \dots, 63\}$,
  `prog[i] = SplitMix64(64 * N * seed_fn(0) + 64 * index + i) % 256`.
  **Paired Spatial Arms (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`):** Initialize from the **exact same `InitPrograms(seed_fn(0))` tape bytes** and **exact same $N$** as `D1_F1_CUBFF_REF` (not Philox init). If preflight changes $N$, lock the chosen $N$ across all matched arms (or label distinct scale and forbid paired inference).
- **Exact Upstream Pairing (`D1_F1_CUBFF_REF`, `B1_F1_INIT` — `common_language.h:418–493`):**
  Each epoch $e$ resets `s[0..N-1] = 0..N-1`, runs Fisher-Yates `do_shuffle` swapping `s[i]` with `s[SplitMix64(seed_fn(e * N + i)) % (i + 1)]` (`i = N-1..0`), and launches `MutateAndRunPrograms` on `N/2` disjoint ordered pairs `(s[2k], s[2k+1])` (`p1` first half `0..63`, `p2` second half `64..127`).
- **Exact Upstream Pre-Execution Mutation (`common_language.h:172–180`):**
  For byte `i` $\in \{0..127\}$ of pair `index` at epoch $e$: `rng = SplitMix64((N * seed_fn(e) + index) * 128 + i)`; `repl = rng & 0xFF`; `prob_rng = (rng >> 8) & ((1ULL << 30) - 1)`; if `prob_rng < mutation_prob` (`1 << 18`, i.e. `1/4096`), `tape[i] = repl`.
- **2D Spatial Moore Derivative (`D2_F1_SP`, `B3_F1_MU0`, `B4_F1_NOMIG`):**
  $256 \times 256$ torus ($N = 65{,}536$, explicitly labeled **half-scale vs upstream `131,072`**). **Normalized encounter-epoch:** 1 encounter-epoch executes **1 of the 8 vertex-disjoint Moore color phases** (Philox-permuted order) = $N/2$ encounters + 1 mutation pass (1:1 parity with `D1`). To eliminate directional BFF axis bias on the 2D grid, each spatial pair `(i, j)` **randomizes orientation** (`(i,j)` vs `(j,i)` with probability `0.5` via Philox). Migration selects a disjoint neighbor matching (next color phase) and swaps `(T_i, T_j)` with probability $p_{\text{mig}} \in \{0.0, 0.01\}$ **per disjoint pair per encounter-epoch** (yielding identical marginal $p_{\text{mig}}$ per cell).
- **Golden Upstream Verification:** Pair-level and multi-epoch golden test vectors are generated independently from pinned upstream `cubff@f212e849` (not from two copies of our own code).

### 3.2 Independently Verified Track A Witnesses (Python-Executed Against Pinned Semantics)

All witnesses below were independently executed against a standalone interpreter of `bff.inc.h` (against `all-1` partner `[0x01]*64`, `fuel = 8192`):

1. **`A1_heads` (`bff_heads`):** `T_i = [0x80, 0x40, '.', '[', '}', '>', '.', ']', 0x01 x 55, 0x00]` (64 B).
   - **Forward `(T_i || all1)`:** Exact 2-copy reproduction (`o0 == o1 == T_i`) in **`370` steps**.
   - **Reverse `(all1 || T_i)` (expected orientation-specific non-2-copy fixture, NOT a gate failure):** `626` steps; `T_i` survives in right half only (`r0 != T_i, r1 == T_i`).
2. **`A1_noheads` (`bff_noheads`):** `T_i = [0x00, '+'*8, '[', '}'*8, '-', ']', '.', '>', '}', '[', '.', '}', '>', ']', '.', 0x01 x 34, 0x00]` (64 B).
   - **Forward `(T_i || all1)`:** Exact 2-copy reproduction (`o0 == o1 == T_i`) in **`508` steps**.
   - **Reverse `(all1 || T_i)` (expected non-reproducing fixture):** `228` steps; neither half equals `T_i`.
3. **`A2` Fuel-Exhaustion & Edge-Case Fixtures:**
   - `bff_noheads`: `T_i = ['+', '[', '>', '<', ']', 0x00 x 59]`, `T_j = [0x00 x 64]` $\to$ halts at exact **`8192` steps**.
   - `bff_heads`: `T_i = [0x02, 0x40, '[', '>', '<', ']', 0x00 x 58]`, `T_j = [0x00 x 64]` $\to$ halts at exact **`8192` steps**.
   - Plus unmatched `[`/`]` halts, `h0`/`h1` wrap at `0 <-> 127`, self-write, and exact `SplitMix64` mutation vector parity.
4. **`A3` Poison & Recovery Fixture:** Separates (a) positive recovery control (all-zero soup + 1% seeded `T_heads`) from (b) unseeded spontaneous controls ($\mu=0$ vs $\mu=1/4096$).

### 3.3 Upstream `CheckSelfRep` Comparator & Orientation-Specific Causal Diagnostic

- **Exact Upstream `CheckSelfRep` Comparator (`common_language.h:204–276`):** Candidate placed **first** (`T_cand || T_noise`), `kNumIters = 13`, `kNumExtraGens = 4` (reusing each noise partner across 5 generations), scoring consensus bytes (`count > kNumIters / 4`).
- **Distinct Stricter Causal Reproduction Diagnostic:** Evaluates sampled candidates ($K=256$ cells at fixed checkpoint intervals) with **fresh randomized partners each generation** and reports **orientation-specific** functional reproduction (`left_only`, `right_only`, `both`), plus sampled value-provenance tracing (separating exact/full copying, partial motif propagation, zero-poisoning, and convergent hash identity).
- **First Detected Event & Recovery:** Report **first detected** epoch (explicitly interval- and sampling-limited, not true first emergence). Recovery permits functional **orientation-specific** lineages (including a single functional lineage restoring function after collapse, distinguished from multi-lineage diversification).

---

## 4. Substrate Family F3 — Operator Chemistry (R2 Fully Closed & Fixture-Verified)

### 4.1 Local Cell State (256 Bytes/Cell Total — Direct Pair Commit, No Outbox)

At each cell $i$ on a $256 \times 256$ torus ($d = 16$, $K = 16$):
1. **Activation $a_i \in [-4.0, +4.0]^{16}$** (FP32, 64 B). Init: $a_i \sim \mathcal{U}(-0.5, 0.5)^{16}$.
2. **Operator sequence $P_i \in (\text{uint32\_t})^{16}$** (64 B). Init: uniform random `uint32_t` via Philox. Exact bit-fields:
   - `[2:0]` `op_id` (`0..7`), `[6:3]` `src` (`0..15`), `[10:7]` `dst` (`0..15`), `[18:11]` `param_idx` (`0..255`, bank index `param_idx & 7`), `[26:19]` `gain_q` (`0..255`; $\alpha_s = (\text{gain\_q}-128)/128 \in [-1, 0.992]$, $\alpha_+ = \text{gain\_q}/255 \in [0, 1]$), `[30:27]` `gate_ch` (`0..15`), `[31]` `mode_flag` (`0 = WRITE_BLOCK4`, `1 = WRITE_SLOT` when `op_id == 6`; **ignored** for `op_id != 6` so uniform random 32-bit init has zero reserved-bit conflict).
3. **Local parameters $\theta_i \in [-2.0, +2.0]^{16}$** (FP32, 64 B). Init: $\theta_i \sim \mathcal{U}(-0.25, 0.25)^{16}$.
4. **Metadata & Exact Integer Resource (`alignas(16) CellMetaF3`, 32 B):** `r_micro` (`int32_t`, `1.0 = 1_000_000`, $r_{\text{init}} = 1{,}000{,}000$, $R_{\max} = 4{,}000{,}000$), `flags` (`uint32_t`), `lineage_id` (`uint64_t`), `parent_id` (`uint64_t`), `birth_epoch` (`uint32_t`), `edit_count` (`uint32_t`). All resource accounting counters are **always-on**.
5. **Candidate Base C cold table (`alignas(16) RegionMembership`, 32 B):** `region_id[4]` (`uint32_t`), `q[4]` (`float`).
6. **Random Operator Bank (`coeff_bank`, `8` ops = `2,432 B` FP16 ABI decoded to FP32):** For each $b \in \{0..7\}$, draw $U_b, V_b \sim \mathcal{N}(0, 1)^{16\times 4}$ via deterministic Philox `(root_seed, b)`, QR-orthonormalize columns, scale singular values uniformly so $\|U_b V_b^\top\|_2 = 0.5$ ($\sigma_1 = \dots = \sigma_4 = 0.5$), set $b_b = 0$, quantize to FP16 ABI (`304 B/op`), then decode to FP32.

### 4.2 Exact Intra-Encounter Order, Bounded Multi-Slot Diffusion & Unified ABI

For each disjoint pair $(i, j)$ in a 4-phase von Neumann color phase (1 phase per encounter-epoch, Philox-permuted order):
1. **Pre-Phase Snapshot:** Read $(a^{\text{pre}}, P^{\text{pre}}, \theta^{\text{pre}}, r^{\text{pre}})$ for both cells. Initialize working state $a_{\text{work}} \leftarrow a^{\text{pre}}$, $\theta_{\text{work}} \leftarrow \theta^{\text{pre}}$, `r_rem` $\leftarrow r^{\text{pre}}$, and per-channel transport accumulator $W[0..15] \leftarrow 0$.
2. **Sequential Local Slot Evaluation ($k = 0 \dots 15$ independently for $i$ and $j$):**
   - Local ops (`MIX`, `GATE`, `PROJ_LR`, `SUPPRESS`, `MUTATE_PARAM`) read/update the cell's own sequential working state $(a_{\text{work}}, \theta_{\text{work}})$. **Intermediate `isfinite` check runs after every arithmetic op** (`!isfinite` sets always-on `safety_flags`).
   - `PROJ_LR` (`op_id = 3`, cost `10,000`): if `r_rem >= 10,000`, deduct `10,000` and apply the **exact unified K2/F3 ABI** with immediate `[-4.0, +4.0]` clamp:
     $$a_{\text{work}} \leftarrow \mathrm{clip}\!\Big(a_{\text{work}} + U_b(V_b^\top a_{\text{work}}) + b_b,\; -4.0,\; +4.0\Big)$$
     (fixed $\alpha = 1$, matching K2 1:1 with zero ABI discrepancy!).
   - `MIX` (`op_id = 1`, cost `0`): $a_{\text{work}}[\text{dst}] \mathrel{+}= 0.5\,\alpha_s\,(a_{\text{work}}[\text{src}] - a_{\text{work}}[\text{dst}]) + 0.1\,\theta_{\text{work}}[\text{dst}]$ (note: negative $\alpha_s$ can amplify differences; bounded only by final/intermediate `[-4.0, +4.0]` clipping).
   - `GATE` (`op_id = 2`, cost `0`): $a_{\text{work}}[\text{dst}] \leftarrow a_{\text{work}}[\text{dst}] \cdot \sigma(2\,\alpha_s\,a_{\text{work}}[\text{src}])$.
   - `SUPPRESS` (`op_id = 5`, cost `0`): $a_{\text{work}}[\text{dst}] \leftarrow a_{\text{work}}[\text{dst}] \cdot (1 - 0.5\,\sigma(2\,\alpha_s\,a_{\text{work}}[\text{src}]))$.
   - `DIFFUSE_NBR` (`op_id = 4`, cost `5,000`): if `r_rem >= 5,000`, deduct `5,000` and accumulate $W[\text{src}] \mathrel{+}= 0.25\,\alpha_+$. **Does not modify $a_{\text{work}}$ during the slot loop** (later gates in the same encounter do not see uncommitted transport flux).
   - `WRITE_BLOCK4` / `WRITE_SLOT` (`op_id = 6`): **check gate FIRST** ($a_{\text{work}}[\text{gate\_ch}] > 0.0$). If gate fails, **zero cost is debited** (no-op). If gate passes and `r_rem >= cost`, deduct `cost` and emit write intent (debited even if target bytes are identical or later overwritten):
     - `mode_flag == 0` (`WRITE_BLOCK4`, cost `200,000`): copy slots `4*blk..4*blk+3` (`blk = (dst >> 2) & 3`) of $(P^{\text{pre}}, \theta^{\text{pre}})$ to partner (designed block-copy primitive).
     - `mode_flag == 1` (`WRITE_SLOT`, cost `50,000`): copy single slot `P_pre[src] -> P_partner[dst]` and `theta_pre[src] -> theta_partner[dst]`.
   - `MUTATE_PARAM` (`op_id = 7`, cost `10,000`): if `r_rem >= 10,000`, deduct `10,000` and set $\theta_{\text{work}}[\text{dst}] \leftarrow \mathrm{clip}(\theta_{\text{work}}[\text{dst}] + 0.1\,\eta, -2, 2)$ ($\eta \sim \mathcal{U}(-1, 1)$ via Philox keyed by `(epoch, phase, cell_id, k, PURPOSE_MUT_PARAM)` so participants never alias).
3. **Bounded Multi-Slot Transport Commit & Conflict Priority (Once After Slot 15):**
   - **Per-Channel Contraction Cap (PI Review #2 Fix):** $W_c^{\text{eff}} = \min(W[c], 0.5)$ for each channel $c \in \{0..15\}$. Transport flux $\Delta_c = W_c^{\text{eff}} \cdot (a_j^{\text{pre}}[c] - a_i^{\text{pre}}[c])$. Commit $a_i' = \mathrm{clip}(a_{\text{work},i} + \Delta, -4, 4)$ and $a_j' = \mathrm{clip}(a_{\text{work},j} - \Delta, -4, 4)$, logging `clip_count` and `clipped_delta_sum += |v - clip(v)|`. Because $W_c^{\text{eff}} \in [0, 0.5]$, pure transport has difference multiplier $1 - 2 W_c^{\text{eff}} \in [0, 1]$ (**guaranteed non-oscillating contraction** and exact sum conservation before clamp even if all 32 slots run `DIFFUSE_NBR`!).
   - **Code/Param Commit:** Incoming partner write intent overrides self `MUTATE_PARAM` on the same slot; within one cell's pass, higher slot index $k$ wins.
   - **Exact Integer Resource Commit (`r_after_exec / 200` dissipation, zero float floor):**
     `dissip = r_rem / 200`, `cand = r_rem - dissip + 20000`, `overflow = max(0, cand - 4000000)`, `r_new = min(4000000, cand)`. Exact `int64_t` conservation `dR == 0` verified at every epoch.
4. **Post-Commit Exogenous Mutation:** At end of each encounter-epoch, each slot $k \in \{0..15\}$ mutates independently with $p_{\text{mut}} = 1/4096$: with prob `0.5` replace 1 uniformly chosen bit-field of `P_i[k]`, with prob `0.5` add $\mathcal{U}(-0.25, +0.25)$ to `theta_i[k]` (clamped `[-2, 2]`). In fixed-law control `B2_F3_FIXED`, $p_{\text{mut}} = 0$ and `op_id ∈ {6, 7}` are masked to `NOP`.

### 4.3 Independently Verified F3 Fixtures (`A1_F3_REP`, Multi-Slot Diffusion, `A6` Relay)

Verified via standalone Python execution (`dR == 0` across all cases):
- **Multi-Slot Diffusion Contraction (`A5b`):** Two cells with `a[0] = +2.0` and `-2.0`, all 16 slots on both cells running `DIFFUSE_NBR(src=0, gain_q=255)` $\implies W_0 = 8.0 \to W_0^{\text{eff}} = 0.5 \implies$ both cells contract to exact **`0.000`** with zero oscillation and `dR == 0`.
- **2-Generation Functional Daughter (`A1_F3_REP`):** Using zero-delta bank op `0`, initial `a = 0` on **all** cells (proving daughter does not depend on copying current activation!), `r_init = 1,000,000`, `P_rep`: slot 0 = `MIX(src=0, dst=0, gain_q=128)` with `theta[0] = +1.0` (lifts `a_work[0]` from `0.0` to `+0.1 > 0` self-gate!), slot 1 = `PROJ_LR(0)` (`10k`), slot 2 = `DIFFUSE_NBR(src=1, gain_q=255)` (`5k`), slots `3..11` = `NOP`, slots `12..15` = 4× `WRITE_BLOCK4(dst=0,4,8,12, gate_ch=0)` (`800k`). Total cost `815,000 <= 1,000,000`. **Gen 1:** `c0` copies all 16 slots + `theta` to inert `c1` (`r_1` unchanged except inflow/dissip = `1,015,000`). **Gen 2:** `c1` (with `a = 0` reset!) paired against inert `c2` copies all 16 slots + `theta` to `c2` (`gen2_exact = True`, cost `815,000`, `dR == 0`).
- **Open-Boundary `A6` Sensor→Relay→Actuator Trace:** $32\times 32$ grid, open boundary at $x=31$, `r_init = 1,000,000`, `a` reset to `0` before each trial. **Only** source `(0,0)` and middle `(1,0)` run `DIFFUSE_NBR(src=0, gain_q=255)` in slot 0; **all other cells including actuator `(2,0)` are `NOP`**. Fixed 2-phase schedule (`E-even` then `E-odd`):
  - Stimulus $s \in \{-2.0, +2.0\}$ at `(0,0)[0]`: Phase `E-even` has both `(0,0)` & `(1,0)` diffusing ($W_0^{\text{eff}} = 0.5$) $\implies a_{(1,0)}[0] = 0.5 \cdot s = \pm 1.0$; Phase `E-odd` has only `(1,0)` diffusing ($W_0^{\text{eff}} = 0.25$) $\implies a_{(2,0)}[0] = \pm 0.25$ (exact attenuation `1/8`, latency `2` phases, `|±0.25| > 0.05` threshold, `100%` sign match).
  - Zero-input ($s = 0$): `a_(2,0)[0] == 0.0` (`0%` false activation). Severed relay (`NOP` at `(1,0)`): `a_(2,0)[0] == 0.0`.

---

## 5. Provisional Future Candidates (Not Locked in WP-01)

- **F2 (Register Chemistry):** Provisional future candidate deferred to WP-02 (not mathematically locked here).
- **Base C (Overlapping Rhythmic Fields):** $M_{\max}=4$ windows and Moore adjacency are one candidate hypothesis (not permanent caps); dynamic memberships, independent beat clocks, and exchange hazards are deferred to WP-03.
