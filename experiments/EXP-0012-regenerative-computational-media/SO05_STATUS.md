# EXP-0012 SO-05 — Live Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (PR #51 `56d121c` + PR #52 `7e96869`)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / Draft PR `#54`
- **Clock & Global Deadline Watchdog:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00` | Closeout Cap (`+375m`): `2026-12-07T00:17:00-08:00`
  - **Elapsed / Remaining:** `~20 min` elapsed / `~340 min` remaining to heavy cutoff.
  - Watchdog Self-Test: **PASS** (`runs/so05_disc/watchdog_selftest.json`).

## Hardware & Live Health
- **Host:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM, `448 GiB` free disk).
- **Memory / RSS:** Metal engine peak RSS `297.7–396.7 MiB` (`N=16k..65k`, `B=1..4`), `898.9 MiB` (`N=65k, B=16`) — far below `40 GiB` cap, `0` swap pressure.

## Stage Gate Alignment (ROADMAP.md)
- **S1 / G1:** `PROVISIONAL` (sufficient for S2 exploration; no blocking defect found yet).
- **S2 / G2:** `OPEN` — Epoch 1 discovery probes for Bridge 1 (offline relational synthesis beyond 2-hop) and Bridge 2 (endogenous curiosity / Noisy-TV avoidance) authored and running.

## Workstream Progress (20-Minute Checkpoint)

### 1. Prioritized Metal 4 GPU Acceleration (`metal-arch` + `metal-equiv`) — **MAJOR PROGRESS**
- **CPU Baseline Profile (`src/so05_cpu_profile.cpp`, 18-thread `PersistentPool`, idle host):**
  - `N=16,384`: `SO04_DualComp_P2` = `10,343 arm-steps/s`, `SO04_F12_Quiet` = `10,487 arm-steps/s`.
  - `N=65,536`: `SO04_DualComp_P2` = `2,482 arm-steps/s`, `SO04_F12_Quiet` = `2,408 arm-steps/s`.
  - Hotspots: local dynamics + transcendentals (`tanh`/`pow`/`cos`/`sin`/`hypot`) = **71%**, gather = **21–23%**, plasticity = **6–8%**.
- **Batched Metal 4 Engine (`src/so05_metal_engine.hpp/.mm`, commit `2f247e8`, `MTLMathModeSafe` + `FP_CONTRACT OFF`):**
  - End-to-End Throughput (`runs/so05_disc/metal_bench.json`, compile + upload + 1000 steps + readback, `cmd_batch=128`):
    - `N=16,384, B=4`: **`37,542 E2E arm-steps/s`** (**`3.63×`** vs idle 18T CPU, **`4.75×`** vs bench CPU; RSS `297.7 MiB`).
    - `N=65,536, B=2`: **`8,863 E2E arm-steps/s`** (**`3.57×`** vs idle 18T CPU, **`4.64×`** vs bench CPU; RSS `383.4 MiB`); `B=4`: **`8,132 E2E arm-steps/s`** (RSS `396.7 MiB`).
- **Prospective Equivalence Gates 1–4 (`SO05_METAL_EQUIV_SPEC.md`, `runs/so05_disc/metal_equiv_gates1_4.json`):**
  - **Gate 1 (1-step deterministic parity, 20 cases, all 16 node fields + `w_e`):** **PASS** (`max_node <= 2.384e-7`, `max_w <= 3.725e-9`, `non_ek8_w = 0.0`, `nan = 0`).
  - **Gate 2 (multi-step):** **PASS** at `T=100` (all regimes, `<= 2.444e-6`) and `T=1000` active learning / interventions / checkpoint-fork at 16k (`<= 3.728e-5`). **FAIL** on `T=1000..5000` free-running BG oscillators (`6.5e-2..1.7`) due to Lyapunov amplification of 1-ULP transcendental differences.
  - **Gate 3 (`B=4, 8` vs `B=1` & `B=8` cross-arm contamination at `T=1000`):** **PASS — EXACT BITWISE `0.000e+00`**!
  - **Gate 4 (strict single-snapshot `T=5000` paired-root):** **FAIL** (single-step BG burst phase shift on 1/4 roots).
  - **Next (`metal-equiv` running now):** Prospective **Gate 4b** testing time-averaged / event-aggregated distributional & causal-contrast equivalence at `T=5000` across `n=4` roots. Policy: **never mix CPU & GPU arms in the same paired `T>=1000` contrast**; keep CPU reference spot-checks on final SO-05 behavioral endpoints.

### 2. Bridge 1 — Internal Thinking / Offline Relational Synthesis (`think-researcher`)
- `SO05_BRIDGE1_DESIGN.md` and `src/so05_bridge1_probe.cpp` authored; compiling & running Epoch 1 `N=16,384` CPU discovery probe now.

### 3. Bridge 2 — Autonomous Initiative / Curiosity / Play (`curiosity-researcher`)
- `SO05_BRIDGE2_DESIGN.md` and `src/so05_bridge2_probe.cpp` authored; compiling & running Epoch 1 `N=16,384` CPU discovery probe now.

## Discovery vs. Frozen Evidence
- **Discovery:** `watchdog_selftest.json` (PASS), `metal_bench.json` (3.6–4.7× E2E speedup), `metal_equiv_gates1_4.json` (G1 PASS, G2 short PASS / chaotic long FAIL, G3 bitwise 0.0 PASS, G4 snapshot FAIL).
- **Frozen / Holdout:** None yet.
- **Negative findings:** Chaotic BG oscillator Lyapunov divergence at `T>=1000` prevents strict single-step CPU==GPU snapshot parity (documented honestly; motivates Gate 4b distributional equivalence + GPU-only paired arms).

## Next 20–30 Min Plan
1. Complete Gate 4b distributional equivalence (`metal-equiv`).
2. Integrate and analyze Epoch 1 Bridge 1 & Bridge 2 CPU discovery results (`think-researcher`, `curiosity-researcher`).
3. Spawn skeptical auditor (`auditor`) to critique Epoch 1 findings & designs before Epoch 2 iteration / GPU porting of winning SO-05 laws.
