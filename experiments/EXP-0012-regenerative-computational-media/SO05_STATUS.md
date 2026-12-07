# EXP-0012 SO-05 — Live Autonomous Research Status

- **Campaign:** `EXP-0012 SO-05 — From viable substrate to primitive internal thinking (6h)`
- **Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (PR #51 `56d121c` + PR #52 `7e96869`)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / Draft PR `#54`
- **Clock & Global Deadline Watchdog:**
  - Start (`T0`): `2026-12-06T18:02:00-08:00` | Heavy Cutoff (`+360m`): `2026-12-07T00:02:00-08:00` | Closeout Cap (`+375m`): `2026-12-07T00:17:00-08:00`
  - **Elapsed / Remaining:** `~58 min` elapsed / `~302 min` remaining to heavy cutoff (`5+` hours left!).
  - Watchdog Self-Test: **PASS**; per-job audit logs in `runs/so05_disc/watchdog_audit*.jsonl`.

## Hardware & Live Health
- **Host:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM, `448 GiB` free disk).
- **Metal 4 Deployment:** Active on real SO-05 Bridge 2 (`13.96×–14.85×` E2E speedup at `N=16k`, **`5.63×–5.72×` E2E speedup at `N=65k`** — beating even the aspirational 4.6–6.1× target!), RSS `<= 400 MiB`, `0` swaps.

## Stage Gate Alignment (ROADMAP.md)
- **S1 / G1:** `PROVISIONAL` — Identified and solved the Law of Large Numbers (`O(1/sqrt(N_ens))`) idle symmetry-breaking barrier via **2D topographic sheet + spatially localized `BG_A` bumps + Romani-Tsodyks presynaptic STP (`x_stp`)**.
- **S2 / G2:** `STRONG DISCOVERY PROGRESS ON BOTH G2a/b AND G2c` (pre-freeze; fresh untouched holdouts `105001..105008` not yet run):
  - **G2a/b (Bridge 1 — Offline Relational Synthesis):** Landmark proof of concept on `seed=4004` (`INTACT_IDLE cutB = +0.1303`, `nt_margin = +0.1375`, `wAC = 0.0208` [23× growth] vs `NO_IDLE 0.0000`, `ELAPSED_PASSIVE 0.0000`, `SHAM_IDLE -0.0001`); Epoch 10 running now to push `4001..4004` from `1/4` to `4/4`!
  - **G2c (Bridge 2 — Autonomous Curiosity & Noisy-TV Avoidance):** Deployed on Metal 4 at `N=16k` & `N=65k` with **exact 4-decimal CPU-vs-GPU behavioral equivalence**, substrate-only causal memory reversal (`+38.75 pp` on `F12_Quiet`), `IV_FREEZE_PLAST` collapse, and **no-oracle-reset dynamic shift (`Exp C`)** at `N=65,536`!

## Workstream Progress (1-Hour Checkpoint)

### 1. Metal 4 GPU Acceleration (`metal-arch` + `metal-equiv`) — **DEPLOYED & VALIDATED**
- **Bridge 2 on Metal 4 (`src/so05_bridge2_metal.mm`, `runs/so05_disc/bridge2_metal_disc.json`):**
  - `N=16,384`: **`13.96×–14.85×` E2E speedup** (`5.33s` vs `79.16s` CPU); **EXACT 4-decimal CPU-vs-GPU behavioral match** on ALL metrics (`LP_Hab`, `nu_nov_only`, `IV_FREEZE_PLAST`, `IV_SUBSTRATE_MEMORY_SWAP`) for both `SO04_DualComp_P2` and `SO04_F12_Quiet`!
  - `N=65,536`: **`5.63×–5.72×` E2E speedup** (`26.56s` vs `152.00s` CPU).
  - **Exp C (No-Oracle-Reset Dynamic Shift, `Port 3: C1→C3` unlocks in Phase B with ZERO reset of `P0..P2`):** `N=65,536 F12_Quiet`: `LP_Hab` discovers & learns `Port 3` (`P3=0.2100`, `w13=0.4082`, `NoisyTV=0.0900`, `Rest=0.6800`), while `nu_nov_only` stays trapped in Noisy-TV (`P2=0.8900, P3=0.0000`).

### 2. Bridge 1 — Internal Thinking / Offline Relational Synthesis (`think-researcher`) — **LANDMARK BREAKTHROUGH (`v9`), SCALING TO 4/4 (`v10`)**
- **Preserved Negative Trajectory (Epochs 1–7, `v1..v7`):** Proved that SO-04 laws and non-spatial uniform-random `Pool_A` fail `CUT_B` offline synthesis due to `O(1/sqrt(N_ens))` symmetry preventing single-assembly replay.
- **Epoch 8–9 Breakthrough (`src/so05_bridge1_v9_2d.cpp`, `runs/so05_disc/bridge1_v9_disc.json`, `N=16,384`, `128×64` 2D torus, `100%` uniform random long-range `k_rec_a=256`, `K=9`, `idle_sw=0`):**
  - `NO_IDLE cutB = 0.0000` (`4/4`), `ELAPSED_PASSIVE cutB = 0.0000 / pa = 0.0000` (`4/4`), `SHAM_IDLE cutB = -0.0001..+0.0003` (`4/4`).
  - `seed=4004 INTACT_IDLE`: **`cutB = +0.1303`**, **`nt_margin = +0.1375`** (`conv=0.0030, div=0.0035, rev=0.0000`), **`wAC = 0.0208` (`23×` growth)** vs `wCA = 0.0027` (`7.7×` directional) and `wF = 0.0058` (`3.6×` over foil).
- **Active Now:** Epoch 10 (`v10`) raising `eta_fast` to push `wAB` above baton threshold (`0.025–0.030`) across all 4 discovery seeds `4001..4004`.

### 3. Next Planned Epochs (with 5 Hours Remaining!)
1. Confirm Bridge 1 Epoch 10 (`4/4` seeds), then **port Bridge 1 2D sheet law to Metal 4** (`N=16k` & `N=65k` + Gates 1–4b equivalence!).
2. **Epoch 11 (Stretch S2 Frontier):** Test **Unseen-Combination Multi-Chain Generalization + Integrated Mixed-Lifetime** (e.g. a single continuing medium that FIRST explores ports via Bridge 2 curiosity to learn disjoint premises `A→B` and `B→C` on its own — avoiding a Noisy-TV port! — THEN enters silent rest/idle and synthesizes `A→C` offline surviving `CUT_B`!!).
3. Skeptical pre-freeze audit (`auditor`), freeze `SO05_SPEC.md`, run targeted sealed holdouts on fresh untouched roots **`105001..105008`** (GPU + CPU reference spot-checks!), programmatic tables, SHA-256 manifest, `SO05_REPORT.md`.
