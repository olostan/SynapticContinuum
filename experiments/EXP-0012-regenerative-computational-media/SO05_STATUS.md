# EXP-0012 SO-05 — Live Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (PR #51 `56d121c` + PR #52 `7e96869`)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / Draft PR `#54`
- **Clock & Global Deadline Watchdog:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00` | Closeout Cap (`+375m`): `2026-12-07T00:17:00-08:00`
  - **Elapsed / Remaining:** `~38 min` elapsed / `~322 min` remaining to heavy cutoff.
  - Watchdog Self-Test: **PASS** (`runs/so05_disc/watchdog_selftest.json`); audit log `runs/so05_disc/watchdog_audit.jsonl` active.

## Hardware & Live Health
- **Host:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM, `448 GiB` free disk).
- **Memory / RSS:** Metal engine peak RSS `297.7–396.7 MiB` (`N=16k..65k`, `B=1..4`), `0` swap pressure, well within `40 GiB` cap.

## Stage Gate Alignment (ROADMAP.md)
- **S1 / G1:** `PROVISIONAL` — Bridge 1 Epochs 1–2 uncovered a fundamental physical G1/S2 gap: unpartitioned passive sparse networks obey the Law of Large Numbers (`O(1/sqrt(N_ens))`) during idle and cannot ignite single-assembly sequential `A→B→C` replay without Hebbian cell-assembly self-recurrence + global WTA inhibition. Testing this fix in Epoch 3 now!
- **S2 / G2:** `OPEN` — **G2c (Bridge 2)** achieved strong discovery-level substrate-causal curiosity & Noisy-TV avoidance on BOTH `SO04_DualComp_P2` and `SO04_F12_Quiet`; **G2a/b (Bridge 1)** in Epoch 3 discovery (Hebbian attractor WTA chaining).

## Workstream Progress (40-Minute Checkpoint)

### 1. Prioritized Metal 4 GPU Acceleration (`metal-arch` + `metal-equiv`) — **CERTIFIED FOR DEPLOYMENT**
- **Engine (`src/so05_metal_engine.hpp/.mm`):** `3.63×–4.75×` E2E speedup at `N=16k (B=4)` and `3.57×–4.64×` E2E at `N=65k (B=2..4)`, strict `MTLMathModeSafe` + `FP_CONTRACT OFF`.
- **Equivalence Evidence (`runs/so05_disc/metal_equiv_gates1_4.json`, `metal_equiv_4b.json`):**
  - **Gate 1 (1-step):** **PASS** (`<= 2.384e-7`, `w_e <= 3.725e-9`, `nan=0`).
  - **Gate 2 (multi-step):** **PASS** at `T=100` (`<= 2.444e-6`) and `T=1000` active/intervention/fork at 16k (`<= 3.728e-5`); chaotic BG Lyapunov divergence at `T>=1000` free-running documented honestly.
  - **Gate 3 (`B=4,8` vs `B=1` & cross-arm contamination):** **PASS — EXACT BITWISE `0.000e+00`**.
  - **Gate 4b (`T=5000, n=4`, `N=16,384` & `N=65,536` + `FREEZE_PLASTICITY`):**
    - `FREEZE_PLASTICITY`: **PASS** (`0.0` weight diff CPU & GPU).
    - **`SO04_F12_Quiet`**: **100% PASS (all 7 checks)** at BOTH `N=16,384` and `N=65,536` (`bursts_A/B rel = 0.0000` at 65k, all 3 500-step causal contrasts PASS).
    - **`SO04_DualComp_P2`**: **PASS** on `A`-dynamics, `mean_a/b`, `w_ek8 (0.2517 vs 0.2520)`, and all 3 causal contrasts; `bursts_B`/`dwell_B` differs `10.3–14.6%` on chaotic `n=4`.
- **Active Now (`metal-arch`):** Deploying `So05MetalEngine` on real SO-05 Bridge 2 (`src/so05_bridge2_metal.mm`, batched arms at `N=16k` & `N=65k`, CPU-vs-GPU behavioral equivalence on `4001..4004`).

### 2. Bridge 2 — Autonomous Initiative, Curiosity & Play (`curiosity-researcher`) — **STRONG EPOCH 2 DISCOVERY**
- **Epoch 1 (`26c2ef8`) + Skeptical Audit (`auditor` #18):** Caught external-controller BLOCKERs (`visited[]`, hardcoded `hab[0]=0.65`, `EXP 2` oracle reset).
- **Epoch 2 (`a19c931`, `src/so05_bridge2_v2.cpp`, `runs/so05_disc/bridge2_v2_results.json`, `N=16,384`, seeds `4001..4004`):**
  - Purely continuous EMA (`ZERO visited[]`, `ZERO hardcoded hab`), tested on BOTH `SO04_DualComp_P2` & `SO04_F12_Quiet`:
  - **Noisy-TV Avoidance + Rest:** `DualComp_P2` `L0..15[P1=0.4844, P2(NoisyTV)=0.0313]` (**15.5×**), `P16..39[P3(Rest)=0.6563]`; `F12_Quiet` `L0..15[P1=0.4531, P2=0.2344]`, `P16..39[P3(Rest)=0.7500]`; `nu_nov_only` trapped in Noisy-TV (`0.4688..0.5729`); `ArgmaxNovelty` never rests (`0.000`).
  - **Substrate-Only Causal Interventions (100% identical initial `PortDynState`!):**
    - **`IV_FREEZE_PLAST`:** Collapses Port 1 preference (`DualComp_P2`: `-12.0 pp`; `F12_Quiet`: `+13.0 pp` Rest, `w23: 0.286 -> 0.0008`).
    - **`IV_SUBSTRATE_MEMORY_SWAP` (all-zero `PortDynState`!):** Complete causal reversal purely from 16k-node stored weights — `F12_Quiet`: `MEM_STD [P0=0.2250, P1=0.4000]` → `MEM_SWAP [P0=0.6125, P1=0.1250]` (**`+38.75 pp` P0, `-27.50 pp` P1**)! `DualComp_P2`: `+11.25 pp` P0, `-20.0 pp` P1.
    - **Candid null (`IV_WEIGHT_ABLATE_P0`):** Did not separate once `hab[0]` saturated at `0.65` (documented honestly).

### 3. Bridge 1 — Internal Thinking / Offline Relational Synthesis (`think-researcher`) — **EPOCH 3 ACTIVE**
- **Epoch 1 (`bda1464`, `bridge1_final.json`) & Epoch 2 (`c0126be`, `bridge1_v2_disc.json`):** Candid negative results proving `SO04_DualComp_P2`, `SO04_F12_Quiet`, and `SO04_Fluid_Unified` all fail `CUT_B` offline shortcut synthesis (`+0.0038` vs `NO_IDLE +0.0063`).
- **Root-Cause Physics Discovery:** Passive unpartitioned sparse networks obey `O(1/sqrt(N_ens))` Law of Large Numbers during idle (either sub-threshold or global co-activation).
- **Active Now (`think-researcher`, Epoch 3):** Testing **Hebbian Cell-Assembly Self-Recurrence (`w_{X->X}`) + Global WTA Inhibition + Fatigue Chaining (`A→B→C`) + Slow-Trace (`e_slow`) Offline Consolidation** (`src/so05_bridge1_v3.cpp`) with full `CUT_B`, non-transitive foils (`D→E, G→E`, `H→I, H→J`, `C→A`), dose-matched `SHAM_IDLE`, and `Explicit_2Hop`/`Static_Hebbian`/`Online_SR_TD` baselines.

## Frozen / Holdout Seeds
- **Untouched Sealed Holdout Seeds:** `105001..105008` (strictly reserved; zero runs yet).

## Next 30-Min Plan
1. Evaluate Bridge 1 Epoch 3 (Hebbian attractor WTA chaining) — if breakthrough, port to Metal 4 + audit before freeze!
2. Verify Metal 4 Bridge 2 deployment (`N=16k` & `N=65k` speedup + behavioral equivalence).
3. Run pre-freeze skeptical audit on Epoch 2/3 code, write `SO05_SPEC.md`, and plan Epoch 4 (integrated mixed-lifetime probe or next S2 capability if time allows!).
