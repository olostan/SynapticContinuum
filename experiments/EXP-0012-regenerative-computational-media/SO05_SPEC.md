# EXP-0012 SO-05 — Preregistered Specification (`SO05_SPEC.md`, Freeze Checkpoint #1)

- **Campaign Charter:** `olostan/SynapticContinuum#53` (including Metal GPU acceleration amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (PR #51 `56d121c` + PR #52 `7e96869`)
- **Discovery Seeds Used Prior to Freeze:** `4001..4004` (and `99701..99704` in Epoch 1 exploratory baselines only; zero holdout tuning).
- **Fresh Untouched Sealed Holdout Root Seeds:** **`105001, 105002, 105003, 105004, 105005, 105006, 105007, 105008`** (`n = 8` at `N=16,384`; `n = 4` `105001..105004` at `N=65,536` and Integrated S2).
- **Hardware & Frozen Build Flags:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM); Apple Clang C++20 `-std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off`; Metal runtime compilation with `MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`, `#pragma METAL FP_CONTRACT OFF`, zero atomics in step kernels.
- **Global Deadline Watchdog:** Every holdout command is launched via `so05_watchdog.py` anchored to `SO05_DEADLINE.json` (`heavy_cutoff = 2026-12-07T00:02:00-08:00`) with fail-closed timeout invalidation and JSONL audit log (`runs/so05_holdout/watchdog_audit_holdout.jsonl`).

---

## 1. Stage Gate Alignment (`ROADMAP.md`)

- **S1 / G1 (Viable adaptive substrate):** `PROVISIONAL` — SO-05 discovered and repaired a concrete S1/S2 boundary defect: non-spatial uniform-random `Pool_A` obeys `O(1/sqrt(N_ens))` symmetry during idle and cannot ignite single-assembly sequential replay (`v1..v7`). Replacing uniform `BG_A` with a **2D topographic sheet + assembly-blind localized `BG_A` bumps + Romani-Tsodyks presynaptic STP (`x_stp`)** (`SO05_2D_STP_Bridge`) breaks symmetry cleanly (`ELAPSED_PASSIVE pa = 0.0000`) while preserving `100%` uniform random long-range plastic connectivity (`k_rec_a = 256`).
- **S2 / G2 (Primitive cognitive behavior in simulated worlds):** Primary SO-05 target across three complementary, prospectively specified suites:
  - **Claim 1 (G2a + G2b — Offline Relational Synthesis beyond 2-Hop & Replay):** `SO05_2D_STP_Bridge` (`src/so05_bridge1_metal.mm`)
  - **Claim 2 (G2c — Autonomous Curiosity, Noisy-TV Avoidance & Substrate-Causal Initiative):** `SO04_DualComp_P2` & `SO04_F12_Quiet` (`src/so05_bridge2_metal.mm`)
  - **Claim 3 (Integrated Unbroken-Lifetime S2 on One Named Continuous Law):** `SO05_2D_STP` (`src/so05_integrated_s2.cpp`)
  - **Claim 4 (Validated Batched Metal 4 Acceleration & Equivalence):** `So05MetalEngine` & `So05Bridge1Metal` (`SO05_METAL_EQUIV_SPEC.md`, plus direct `--cpu-spotcheck` inside Suites A & B).

---

## 2. Predeclared Claims, Concrete Floors, Controls & Falsifiers

### Claim 1 — Offline Relational Synthesis Surviving Mediator Ablation (`Suite A`: `src/so05_bridge1_metal.mm`)
- **Substrate & World:** `SO05_2D_STP_Bridge` (`128×64` torus at `N=16,384`, `256×128` torus at `N=65,536`, `k_rec_a=256` 100% uniform random long-range plastic synapses, `K=9` patterns: transitive `A→B, B→C`, convergent foil `D→E, G→E`, divergent foil `H→I, H→J`, reverse foil `C→A`).
- **Sub-suites:**
  - **Suite A1:** `N=16,384`, `n=8` fresh roots `105001..105008`, `T_idle=4000`, `B=4` batched `[NO_IDLE, ELAPSED_PASSIVE, SHAM_IDLE, INTACT_IDLE]` + `--cpu-spotcheck` on `105001..105002`.
  - **Suite A2 (Unseen Non-Adjacent Tile Permutation):** `N=16,384`, `n=4` fresh roots `105001..105004`, `T_idle=4000`, `--nonadj-perm` `(7,2,5,0,4,8,1,6,3)` + `--cpu-spotcheck` on `105001..105002`.
  - **Suite A3 (Large Scale):** `N=65,536`, `n=4` fresh roots `105001..105004`, `T_idle=4000`, `B=4` batched.
- **Predeclared Pass Floors & Falsifiers:**
  1. `idle_sw == 0` and `nans == 0` on 100% of roots/arms.
  2. `ELAPSED_PASSIVE` `idle_mean_pa <= 0.001` (zero latching) and `NO_IDLE trans_cut_b <= 0.01` (zero online `A→C` leak and zero `CUT_B` unassigned relay leak under full `pa_b_proj_mask`).
  3. `SHAM_IDLE` (`CUT_INTER_A` during idle, calibrated bump dose) achieves `mean(sham_dose_ratio) in [0.75, 1.30]` and `mean(SHAM_IDLE trans_cut_b) <= 0.02`.
  4. **Primary G2a/b Endpoint:** `INTACT_IDLE` achieves `mean(trans_cut_b) >= +0.08` at `N=16,384` (and `>= +0.04` at `N=65,536`), positive `trans_cut_b` and positive `nt_margin` (`A→C` above `conv D→G`, `div I→J`, `rev C→A`) on `>= 6/8` roots in A1 and `>= 3/4` roots in A2 and A3, beating `NO_IDLE`, `ELAPSED_PASSIVE`, `SHAM_IDLE`, `Explicit_2Hop` (`cutB = 0.0`), and `Static_Hebbian` (`0.0`).
  5. **Direct CPU Spot-Check Parity:** On `105001..105002`, `|gpu_cutB - cpu_cutB| <= 0.02` and `100%` sign agreement.
- **Explicit Scope Disclosures (`@auditor` #44):** Standalone Bridge 1 uses quiet `ELAPSED_PASSIVE` during the 300-step inter-premise training ITI to guarantee `NO_IDLE cutB == 0.0`; unbroken full-law ITI dynamics are tested separately in Suite C (`so05_integrated_s2.cpp`).

### Claim 2 — Autonomous Curiosity, Noisy-TV Avoidance & Substrate-Causal Initiative (`Suite B`: `src/so05_bridge2_metal.mm`)
- **Substrates:** `SO04_DualComp_P2` and `SO04_F12_Quiet` (100% Gate-4b Metal-certified at `N=16k` & `N=65k`), purely continuous `PortDynStateK<K>` (zero `visited[]`, zero hardcoded `hab[0]`).
- **Sub-suites:**
  - **Suite B1:** `N=16,384`, `n=8` fresh roots `105001..105008` + `--cpu-spotcheck` on `105001..105002`.
  - **Suite B2:** `N=65,536`, `n=4` fresh roots `105001..105004`.
- **Predeclared Pass Floors & Falsifiers:**
  1. **Exp A (Learning + Noisy-TV Avoidance + Rest):** `LP_Hab` achieves `mean(L0..15 P1) > mean(L0..15 P2)` and `mean(P16..39 Rest) >= 0.50` while avoiding Noisy-TV (`mean(P16..39 P2) < mean(nu_nov_only P16..39 P2)`), and learns stronger `w23` than `UniformRandom`.
  2. **Exp B (Substrate-Only Causal Interventions — 100% Identical All-Zero Initial `PortDynState`):**
     - `IV_FREEZE_PLAST` reduces `w23` to `< 0.01` and reduces `P1` selection or increases `Rest` vs `INTACT`.
     - `IV_SUBSTRATE_MEMORY_SWAP` reverses port preference purely from stored 16k/65k synaptic weights: `mean(MEM_SWAP P0 - MEM_STD P0) >= +0.10` and `mean(MEM_SWAP P1 - MEM_STD P1) <= -0.10` on both `DualComp_P2` and `F12_Quiet`.
  3. **Exp C (No-Oracle-Reset Dynamic Shift to Newly Available `Port 3`):** On `F12_Quiet` and `DualComp_P2`, `LP_Hab` discovers and learns `Port 3` (`mean(PhB P3) >= 0.15`, `mean(w13) >= 0.25`) without resetting `P0..P2`, beating `nu_nov_only` (`PhB P3 <= 0.05`).
  4. **Direct CPU Spot-Check Parity:** `105001..105002` GPU matches CPU within `<= 0.01` on `P1, P2, P3, w23`.
- **Explicit Scope Disclosures (`@auditor` #44):** `PortDynStateK<K>` is a minimal continuous port-gating readout/actuator layer coupled to `So04State`'s local `nu_nov` and synaptic weights `w_e`; `Exp C` tests adapting to a newly unlocked 4th port rather than dishabituating an already-habituated port; `ArgmaxNovelty` is reported honestly alongside `nu_nov_only`.

### Claim 3 — Integrated Unbroken-Lifetime S2 on One Named Continuous Law (`Suite C`: `src/so05_integrated_s2.cpp`)
- **Substrate:** `SO05_2D_STP` (`N=16,384`, `n=4` fresh roots `105001..105004`, ZERO resets, ZERO `ELAPSED_PASSIVE` ITIs).
- **Predeclared Pass Floors & Falsifiers:**
  1. `INTACT` autonomously concentrates on structured premises `A→B` & `B→C` (`mean(struct_share) >= 0.55`, `ep_fam == 0`) and self-initiates Rest (`self_rest == true` on `>= 3/4` roots).
  2. `IV_FREEZE_PLAST` collapses premise learning (`w_ab, w_bc < 0.015`) and downstream `cutB` (`<= 0.02`); `NU_NOV_ONLY` fails to self-rest (`0/4`) and traps in Noisy-TV (`mean(noisytv_share) >= 0.35`).
  3. `SHAM_IDLE` matches `INTACT` idle activity (`mean(sham_dose_ratio) in [0.80, 1.25]`) with `mean(SHAM_IDLE cutB) <= 0.02`.
  4. Report honest per-root `INTACT` vs `NO_IDLE` `cutB` outcomes (including any natural autonomous order-effect roots where `B→C` precedes `A→B`!).

### Claim 4 — Validated Batched Metal 4 Acceleration (`Suite D`)
- **Frozen Evidence:** `runs/so05_disc/metal_bench.json`, `metal_equiv_gates1_4.json`, `metal_equiv_4b.json`, `bridge1_metal_disc.json`, `bridge2_metal_disc.json`, plus direct CPU spot-checks inside sealed Suites A & B.
- **Honest Scope:** Certified for GPU-only batched arms (`B=4` cross-arm diff = `0.000e+00`, 1-step diff `<= 2.38e-7`, `SO04_F12_Quiet` 100% Gate-4b pass at 16k & 65k, `SO05_2D_STP_Bridge` direct CPU endpoint parity `<= 0.005`); never mix CPU and GPU arms in the same `T>=1000` chaotic BG contrast.
