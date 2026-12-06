# EXP-0012 SO-03 — Research Navigation Graph (Revisable Reasoning Aid)

*Non-binding, revisable map of hypotheses, tensions, dependencies, alternatives, and back-references. Experiment history lives immutably in `SO03_LEDGER.md`.*

```mermaid
flowchart TD
    B0["Base Main 8244ed96\nPareto: M5 (Utility/Rev) + M1 (Specificity/G2-Replay)"]
    
    P0["P0: Root-Cause & Engine Acceleration\n- Persistent Thread Pool + Metal Eval\n- Exact trace of M5 Aged Probe & Lock-in"]
    
    T1["Core Tension 1:\nEndogenous Persistence vs.\nArbitrary-Phase Responsiveness"]
    T2["Core Tension 2:\nOffline Consolidation vs.\nCycle Lock-in & Specificity"]
    T3["Core Tension 3:\nFixed 4-Assembly Scaffold vs.\nFluid Self-Organizing Ecology"]
    T4["Core Tension 4:\nOrg A Consolidation vs.\nDownstream Org B Utility & Reciprocal Loop"]

    HA["H-A: Local Multidimensional Modulation\n(Temp/Novelty/Boredom + STP Depression)\nBreaks limit cycles without sens_gate"]
    HB["H-B: Heterogeneous Timescales +\nNormalized Tag-Capture (M4+M5 Hybrid)\nClean H_shuf + 100% full-law G4"]
    HC["H-C: Fluid Overlapping Assemblies &\nSender/Recipient Multiscale Ecology\n(Simmball/Careenium-inspired, non-hardwired)"]
    HD["H-D: Cross-Org Reciprocal Coupling &\nAdaptive B-Receptivity\nPropagates Org A consolidation to Org B"]

    B0 --> P0
    P0 --> T1
    P0 --> T2
    P0 --> T3
    P0 --> T4

    T1 --> HA
    T2 --> HA
    T2 --> HB
    T3 --> HC
    T4 --> HD

    HA -. "Compatible?" .-> HB
    HA -. "Enables fluid turnover?" .-> HC
    HB -. "Consolidates fluid assemblies?" .-> HC
    HD -. "Reciprocal closure" .-> HA
```

## Node Status & Back-References
- **P0 (Active):** Diagnosing M5 failures (`diag-auditor`), profiling & accelerating backend (`perf-architect`), scanning literature (`lit-scout`), deriving candidate equations (`substrate-theorist`).
- **T1 -> H-A (Queued):** Highest immediate leverage per PI handoff. Must test arbitrary-phase intact sensory arrival on aged learned substrate AND check whether removing `sens_gate` works!
- **T2 -> H-B (Queued):** Revisit M4 synaptic tagging *with* M5's local homeostatic budget + STP/habituation; test 100% intact (`NONE`) G4 training without `CUT_BG_TO_A` ITIs.
- **T3 -> H-C (Queued):** Crucial step toward the broader SynapticContinuum vision — test whether fluid/overlapping assemblies can self-organize without hardcoded `A0..A3`/`B0..B3` roles and still be causally functional (compared against static-partition baselines).
- **T4 -> H-D (Queued):** Fix G2 replay window bug, investigate why `U_B` failed in M5, and test whether adaptive or reciprocal Org B receptivity turns Org A's offline consolidation into downstream behavioral/readout utility.
