# EXP-0012 SO-10 — Research Agenda & Living Decision DAG

- **Charter:** [Issue #65](https://github.com/olostan/SynapticContinuum/issues/65) — *Can experience shape a continuing life?*
- **Base `main` SHA:** `b03607add3381e6bd71dd43401347b322379d91b` (merged SO-09 PR #63)
- **Branch:** `experiment/exp-0012-so10-continuing-life`
- **Campaign Clock:** `T0 = 2026-12-08T08:13:00-08:00` (`16:13:00Z`) · **Absolute Cutoff (`T0+360m`):** `14:13:00-08:00` (`22:13:00Z`) · **Heavy Stop:** `13:15:00-08:00` (`21:15:00Z`)
- **Fleet at T0:** M5 Pro (18c/64GB, available) · Lenobox (12c/30GB x86_64 GCC 15, available) · Gamian RTX4050 (SSH timeout at T0 — unavailable, continuing on M5 + Lenobox). `$0.00` cloud spend.
- **Disjoint Seed Ranges:** Discovery `19801..19899` · Sealed Epoch 1 `110001..110008` · Sealed Epoch 2 `110101..110108` · Reserve `110201..110208`.

---

## 1. Scientific Diagnosis Inherited from SO-09 (Challenges, Not Mandates)

1. **Open-loop vs. closed-loop life (G2 → G5 gap):** SO-09 `D1` evaluated `W_slow` cosine classification externally; the medium never executed a consequence-producing action whose returned environmental outcome modified its subsequent internal trajectory, priorities, and learning. Moreover, `RR_REST` matched/beat priority on `dec4`, and `GRAPH_WITH_REPLAY` dominated by magnitude.
2. **Replay-list dependency in both HFC and PCField (Substrate gap):** `AutonomousHFC` uses a Hopfield K/V slot bank + hand-coded LP priority table; `PredictiveCodingField` (`D2`, `I17`) removed the K/V target bank but still relied on an explicit `h2_causes` replay list. Can silent consolidation and spontaneous reactivation emerge from **purely continuous local dynamics** (homeostatic excitability + continuous eligibility traces, zero replay list, zero K/V bank), or does an explicit episodic/cause buffer genuinely outperform pure continuous fields?
3. **Lifelong interference & revision (G4 gap):** In SO-09 `C2`, `FRESH_INIT` beat educated lineages on W2 (`+0.1667` vs `+0.0972`), and `ZERO_FEEDBACK` matched `EDU_TSCL` on wrong-prior correction because direct target presentation already gave full supervision. Can **local synaptic metaplasticity / receptivity gating (I01/I02/I10)** reduce W2 interference and allow **targeted revision of a misleading prior** without erasing unrelated memories?
4. **Grounded asynchronous perception (G3 gap):** SO-09 `A2` used paired cached CLIP vectors + synthetic audio. Can the *same named closed-loop medium* operate on **asynchronously arriving, real-feature (public CIFAR-10 CLIP) multi-object scenes** with variable temporal lags, unfamiliar object-context combinations, and delayed naming?
5. **Speculative external relational port (I18/I19 — Stage A cheap probe only if core loop succeeds):** Can a persistent medium decide when to consult an **imperfect, nonlinguistic anchor-relative relational oracle** alongside `{ACT, INSPECT, REST}`, assimilate useful relational hints, **reject/downweight a systematically wrong oracle via real-world consequences**, and keep learning after complete oracle withdrawal?

---

## 2. Ideas Commons Triage (`ideas/README.md`)

| Seed ID | Decision | Rationale |
|---|---|---|
| **I12, I14, I15** | **Selected (baseline/challenger)** | Inherited `AutonomousHFC` & bilinear context binding serve as the primary incumbent to challenge in closed-loop interaction. |
| **I17** | **Selected (primary alternative)** | `PredictiveCodingField` showed strong non-Hopfield promise in D2; bring to C++20 and test head-to-head in closed-loop worlds. |
| **I01, I02, I10, I13** | **Selected (synthesized into new candidate I20: `ContinuousEnergyField`)** | Test whether purely continuous local excitability + synaptic metaplasticity/receptivity (zero K/V bank, zero replay list) can sustain closed-loop quiet consolidation and reduce W2 interference. |
| **I03, I04** | **Retained** | Full reproducibility, checkpoint/resume verification, compact discovery traces. |
| **I08, I09** | **Selected (Branch 2)** | Real public CLIP features in asynchronous event streams with unseen combinations & delayed naming. |
| **I06** | **Reframed (Branch 3)** | Test consequence-driven revision & metaplasticity rather than redundant scalar feedback on fully supervised pairs. |
| **I18, I19** | **Conditional secondary probe (Branch 4, Stage A no-LLM)** | Strictly contingent on Branch 1 establishing a working closed-loop substrate; tests nonlinguistic anchor-relative imperfect-oracle consultation, rejection of misleading hints, and withdrawal autonomy with zero LLM infrastructure bloat. |
| **I05, I07, I11, I16** | **Deferred** | MetaPlasticMLP v3 was null on 2hop_1step; D3 linguistic bridge is premature until native closed-loop agency and asynchronous perception are stronger. |

---

## 3. Live Decision DAG

```text
[N0: T0 Setup & Fleet Preflight] (DONE: M5 + Lenobox live; Gamian SSH timeout)
  │
  ├──► [B1: Closed-Loop Experience–Action–Consequence–Revision] (PRIORITY 1)
  │      ├─ D1a (Discovery, 19801..19816): Build C++20 ClosedLoopContinuumWorld
  │      │   (branching/diamond/context-gated topologies, APPROACH/AVOID/INSPECT/REST,
  │      │    real returned consequences, approach-avoidance trap, mid-life reversals,
  │      │    scarce silence + noisy-TV distractors)
  │      ├─ D1b (Discovery): Head-to-head substrates:
  │      │   1) AutonomousHFC (Hopfield K/V + LP priority)
  │      │   2) PredictiveCodingField-C++ (I17, cause list, no K/V)
  │      │   3) ContinuousEnergyField (NEW I20: ZERO replay list, ZERO K/V,
  │      │      local excitability-driven silent reactivation + synaptic metaplasticity)
  │      │   4) Strong Controls: YOKED_NO_REST, PASSIVE_MATCHED_REST, ROUND_ROBIN_REST,
  │      │      SHUFFLED_CONSEQUENCE, STATE_TRANSPLANT, EXPLICIT_GRAPH_AGENT,
  │      │      LINEAR_DELTA_AGENT, ONLINE_TD_AGENT
  │      └─► [S1: Sealed Epoch 1 (110001..110008, n=8)] — M5 + Lenobox parallel + clean repro
  │
  ├──► [B2: Asynchronous Grounded Perception & Unseen Combinations (G3 Bridge)] (PRIORITY 2)
  │      ├─ D2a: Public CIFAR-10 CLIP visual features (verified hash, zero private cache)
  │      │   in asynchronous event streams (variable lag, unseen object-context combos,
  │      │   delayed naming) + encoder-only / shuffled-lag / linear-probe controls
  │      └─► [S2a: Sealed Epoch 2a (110101..110108, n=8)]
  │
  ├──► [B3: Lifelong Interference & Metaplastic Revision Without Erasure (G4 Bridge)] (PRIORITY 2)
  │      ├─ D3a: Diagnose W2 interference vs FRESH_INIT; test local synaptic stiffness /
  │      │   receptivity gating + consequence-driven wrong-prior revision without
  │      │   erasing unrelated W1 memories
  │      └─► [S2b: Sealed Epoch 2b (110101..110108, n=8)]
  │
  └──► [B4: Cheap Stage-A Probe of I18/I19 Nonlinguistic Imperfect Oracle] (CONDITIONAL)
         ├─ D4a: Anchor-relative relational packet port (RELIABLE / NOISY / WRONG / SHUFFLED)
         │   competing with {ACT, INSPECT, REST}; test assimilation, wrong-oracle rejection
         │   via real consequences, and post-withdrawal autonomy
         └─► [S2c: Sealed Epoch 2c (110101..110108, n=8) if scientifically informative]
```
