# EXP-0012 SO-05 — Live Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (owner-authorized merges of PR #51 SO-04 `56d121c` and PR #52 Roadmap `7e96869`)
- **Branch:** `experiment/exp-0012-so05-primitive-thinking`
- **Clock & Global Deadline Watchdog:**
  - Campaign Start (`T0`): `2026-12-06T18:02:00-08:00` (`2026-12-07T02:02:00Z`)
  - Hard Heavy-Execution Cutoff (`T0 + 360 min`): `2026-12-07T00:02:00-08:00` (`2026-12-07T08:02:00Z`)
  - Bounded Non-Compute Closeout Cap (`T0 + 375 min`): `2026-12-07T00:17:00-08:00` (`2026-12-07T08:17:00Z`)
  - Watchdog Self-Test (`so05_watchdog.py --self-test`): **PASS** (`runs/so05_disc/watchdog_selftest.json` — descendant killed in `1.539s`, partial output invalidated, admission control verified).
- **Elapsed / Remaining:** `~3 min` elapsed / `~357 min` remaining to heavy cutoff.

## Hardware & Live Health
- **Host:** Apple M5 Pro (`18` CPU cores: `6 + 12`, `20`-core Metal 4 GPU, `64 GiB` unified RAM, `448 GiB` free disk, Apple Clang `21.0.0`).
- **Toolchain note:** `xcrun metal` offline CLI component is not installed, but macOS runtime Metal shader compilation via Objective-C++ (`#import <Metal/Metal.h>`, `newLibraryWithSource:`) is available and already used in `so03_metal_probe.mm`.
- **Memory/Thermal/Swap:** Healthy (`~23 GiB` free + `~18 GiB` inactive, `0` heavy jobs running yet, `<= 40 GiB` cap).

## Stage Gate Alignment (ROADMAP.md)
- **S1 / G1 (Viable adaptive substrate):** `PROVISIONAL` (sufficient to begin S2 investigation; repair only blocking defects).
- **S2 / G2 (Primitive cognitive behavior in simulated worlds):** `OPEN` — primary SO-05 target:
  - **(a/b) Bridge 1 — Internal Thinking (Offline Relational Synthesis):** Experience disjoint premises `A→B`, `B→C` (+ non-transitive controls) in an expanded compositional/multi-pattern world; bounded silent idle interval; demonstrate novel grounded `A→C` synthesis that survives **mediator ablation (`CUT_B`)** and beats no-idle, elapsed-passive, matched-activity sham, 2-hop propagation, and static associative baselines.
  - **(c) Bridge 2 — Initiative / Curiosity / Play:** Continuing medium autonomously selects among Familiar/Predictable, Unfamiliar/Structured-Learnable, Random/Unlearnable ("Noisy TV"), and Rest/Deferral ports via internal dynamics (learning progress / habituation / competition) without hardcoded novelty reward or external controller; demonstrate dynamic shift after learning, causal internal-state intervention, and superiority over random, cyclic, fixed-frequency, and unconditional novelty policies.

## Parallel Workstreams Launching Now (Epoch 0 → Epoch 1)
1. **Workstream M (`metal-arch` + `metal-equiv`, Hydrogen medium-thinking, ~45–60 min initial envelope):**
   - Reuse `so03_metal_probe.mm` runtime Metal compilation; build batched (`B=1..16`) `SO04_DualComp_P2` / `SO04_F12_Quiet` / SO-05 GPU engine with shared CSR graph, independent per-arm state/RNG, multi-step command buffer amortization, and strict CPU-reference equivalence gates (1-step all-field parity, multi-step trained/silent/learning, batched vs unbatched isolation, long-horizon behavioral parity).
2. **Workstream C1 (`think-researcher`, Hydrogen medium-thinking):**
   - Literature check + cheap `N=16,384` CPU discovery probe for offline relational synthesis (`K >= 8` patterns, non-transitive controls, `CUT_B` mediator ablation) on existing `SO04_DualComp_P2`, `SO04_F12_Quiet`, `SO04_Fluid_Unified`, and minimal local mechanism improvements if blocked.
3. **Workstream C2 (`curiosity-researcher`, Hydrogen medium-thinking):**
   - Literature check + cheap `N=16,384` CPU discovery probe for autonomous multi-port selection (Familiar vs Structured-Learnable vs Random Noisy-TV vs Rest) with internal learning-progress / habituation / competition dynamics and causal state intervention.

## Discovery vs. Frozen Evidence
- Discovery: Watchdog self-test PASS (`runs/so05_disc/watchdog_selftest.json`).
- Frozen / Holdout: None yet (targeted freezes after Epoch 1–2 discovery).
- Negative findings: None yet.

## Resume Checkpoint
- Clean branch `experiment/exp-0012-so05-primitive-thinking` based on `7e96869`. Watchdog verified. Next action: spawn `/swarm` Epoch 0–1 workers.
