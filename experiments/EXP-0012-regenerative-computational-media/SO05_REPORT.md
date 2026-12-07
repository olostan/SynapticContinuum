# EXP-0012 SO-05 — Scientific Report: From Viable Substrate to Primitive Internal Thinking & Validated Metal 4 Acceleration

- **Overall Status:** **`S2 / G2 PROVISIONAL PASS (SCOPED FULL PASS ON G2a, G2b, G2c & VALIDATED METAL 4 ACCELERATION; PARTIAL ON SINGLE-LIFETIME INTEGRATION)`** — **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
- **Charter:** `olostan/SynapticContinuum#53` (including Owner Metal GPU Amendment `#issuecomment-7469086632`)
- **Accepted Base `main` SHA:** `7e96869900451dccf29eedc8a541c62ef244f00a` (owner-authorized merges of PR #51 SO-04 `56d121c` and PR #52 Practical Roadmap `7e96869`; all SO-01..SO-04 sources & artifacts preserved strictly immutable, `0` bytes diff)
- **Frozen Checkpoints:**
  - **Freeze Checkpoint #1 SHA:** `d33a8af10364531cedc34fcea0084f7a4fbf0232` (`SO05_SPEC.md`, Wave 1 sealed holdouts `A1..A3, B1..B2, C` on untouched roots `105001..105008`, `0` bytes diff on frozen sources)
  - **Freeze Checkpoint #2 SHA:** `b9046d8` (`SO05_SPEC_W2.md`, Wave 2 sealed holdouts `W2-A1..W2-A3` on untouched roots `105101..105108`, `0` bytes diff on frozen sources)
- **Branch / PR:** `experiment/exp-0012-so05-primitive-thinking` / PR `#54`
- **Hardware & Frozen Toolchain:** Apple M5 Pro (`18` CPU cores, `20`-core Metal 4 GPU, `64 GiB` unified RAM); Apple Clang `21.0.0` C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`; macOS runtime Metal compilation with `MTLMathModeSafe`, `MTLMathFloatingPointFunctionsPrecise`, `#pragma METAL FP_CONTRACT OFF`, zero atomics in step kernels.
- **Total Sealed Holdout Compute (`9` suites, `9/9` watchdog `OK`, `/usr/bin/time -l`):** **`863.67 s` (`14.39 min`, `4.0%` of the 360-min soft horizon)**, peak RSS **`780.0 MiB` (`0.76 GiB`**, `<= 40 GiB` cap), **`0` swaps**. Zero deadline violations (`~235 min` remaining before the `00:02:00-08:00` hard cutoff).

---

## (a) What New Practical Behavior & Enabling Capabilities Were Demonstrated

### 1. Bridge 1 (G2a + G2b) — Genuine Offline Relational Synthesis Surviving Mediator Ablation (`SO05_2D_STP_v11`)
- **Practical Behavior Enabled:** After experiencing disjoint premises `A→B` and `B→C` in separate contexts (alongside convergent `D→E, G→E`, divergent `H→I, H→J`, and reverse `C→A` confounds in a `K=9` world), a continuing `N=16,384` / `N=65,536` 2D-torus medium with **100% uniform random long-range plastic synapses (`k_rec_a = 256`)**, assembly-blind localized `BG_A` waves, Romani-Tsodyks presynaptic STP (`x_stp`), and Frey-Morris / Benna-Fusi metaplastic protection (`w_max_hebb=0.050, w_prot_th=0.025, w_prot_leak=0.02`) autonomously replays `A→B→C` during bounded silence (`sw_ok = 0`) and synthesizes a **new direct `w_{A→C}` synaptic shortcut** that **survives 100% mediator ablation (`CUT_B`)** and rejects non-transitive and reverse confounds.
- **Wave 2 Sealed Holdout Results (`105101..105108`, Freeze `b9046d8`, `so05_bridge1_v11_metal.mm`) — FULL PASS ON ALL 3 SUB-SUITES:**
  - **W2-A1 (`N=16,384, n=8`):** `INTACT_IDLE` **`mean(cutB) = +0.0863`** (clears `>= +0.08` floor), **`mean(nt_margin) = +0.0759`**, **`7/8` positive `cutB`, `6/8` positive on both `cutB` & `nt`** (clears `>= 6/8` floor), direct synaptic shortcut **`wAC = 0.0267`** (`4.2×` directional over `wCA = 0.0063`, `2.8×` over foil `wF = 0.0096`), vs `NO_IDLE +0.0000`, `ELAPSED_PASSIVE +0.0000 (pa=0.0000)`, dose-matched `SHAM_IDLE -0.0042 (sham_dose_ratio = 0.969)`, `Explicit_2Hop 0.0000`, `Static_Hebbian 0.0000`.
  - **W2-A2 (`--nonadj-perm` `{7,2,5,0,4,8,1,6,3}`, `N=16,384, n=4`):** `INTACT_IDLE` **`mean(cutB) = +0.1140`** (clears `>= +0.04` floor by `2.85×`), **`mean(nt_margin) = +0.1107`**, **`3/4` positive on both `cutB` & `nt`** (peak `105102`: `cutB = +0.2953`, `nt = +0.2846`, `wAC = 0.0552` [`61×` foil, `16×` reverse]), vs `NO_IDLE +0.0003`, `SHAM_IDLE -0.0031 (dr=1.010)`. **Proves synthesis operates via long-range random plastic synapses, NOT 2D tile adjacency.**
  - **W2-A3 (`N=65,536, 256×128 torus, n=4`):** `INTACT_IDLE` **`mean(cutB) = +0.0513`** (clears `>= +0.05` floor), **`mean(nt_margin) = +0.0449`**, **`4/4` positive on both `cutB` & `nt`**, `wAC = 0.0181` (`2.8×` reverse, `1.9×` foil), vs `NO_IDLE +0.0001`, `SHAM_IDLE -0.0052 (dr=0.955)`.
  - **Direct CPU-vs-GPU Spot-Checks (`105101..105102`):** W2-A1 diff `0.0043 / 0.0095`, W2-A2 diff `0.0083 / 0.0022` (`100%` within `<= 0.02` floor).

### 2. Bridge 2 (G2c) — Autonomous Curiosity, Noisy-TV Avoidance & Substrate-Causal Initiative (`SO04_DualComp_P2` & `SO04_F12_Quiet`)
- **Practical Behavior Enabled:** A continuing medium autonomously selects among Familiar/Predictable, Unfamiliar/Structured-Learnable, Random/Unlearnable ("Noisy TV"), and Rest/Deferral ports via purely continuous learning-progress + habituation dynamics (`LP_Hab`, zero `visited[]` discrete branching, zero hardcoded `hab[0]`), shifts autonomously to Rest after mastery, discovers newly unlocked structured ports without oracle resets (`Exp C`), and reverses its port choice purely from stored 16k/65k synaptic weights (`IV_SUBSTRATE_MEMORY_SWAP`).
- **Wave 1 Sealed Holdout Results (`105001..105008`, Freeze `d33a8af`, `so05_bridge2_metal.mm`) — FULL PASS:**
  - **Exp B `IV_SUBSTRATE_MEMORY_SWAP` (100% all-zero identical initial `PortDynState`):**
    - `16k (n=8)`: `SO04_DualComp_P2` **`+50.6 pp` P0 / `-27.5 pp` P1**; `SO04_F12_Quiet` **`+55.0 pp` P0 / `-21.2 pp` P1**.
    - `65k (n=4)`: `SO04_DualComp_P2` **`+41.3 pp` P0 / `-20.0 pp` P1**; `SO04_F12_Quiet` **`+36.3 pp` P0 / `-15.0 pp` P1**.
  - **Exp B `IV_FREEZE_PLAST`:** Freezing substrate plasticity collapses `w23` (`0.24..0.32 -> 0.0008..0.0009`), reduces `P1` selection (`0.32 -> 0.195..0.200` on DualComp; `0.27 -> 0.19` on F12_Quiet 65k), and shifts to Rest.
  - **Exp C (No-Oracle-Reset Dynamic Shift to Newly Unlocked `Port 3`):** `LP_Hab` discovers & learns `Port 3` (`PhB P3 = 0.210..0.280`, `w13 = 0.246..0.413`, `NoisyTV = 0.030..0.085`, `Rest = 0.655..0.710`), whereas `nu_nov_only` misses `Port 3` (`0.000..0.010`) and traps up to **`74.0%` in Noisy-TV** (`F12_Quiet 65k`).
  - **Exp A:** `DualComp_P2 16k` `L0..15 P1 = 0.492 vs P2 = 0.023 (21×)`, `Rest = 0.583`; `F12_Quiet 65k` `Rest = 0.750, P2 = 0.052 vs nu_nov 0.229`.

### 3. Bridge 3 (Integrated Unbroken-Lifetime S2) & Validated Metal 4 GPU Acceleration
- **Suite C (`SO05_2D_STP`, `105001..105004`, ZERO resets, ZERO `ELAPSED_PASSIVE` ITIs):** `4/4` roots autonomously concentrated on structured `A→B` and `B→C` (`struct_share = 66.7%`, `fam = 0`) and self-initiated Rest (`4/4`), vs `IV_FREEZE_PLAST` (`wAB/BC < 0.010`) and `NU_NOV_ONLY` (`0/4` rest, Noisy-TV trapped); `105001` achieved end-to-end offline `INTACT cutB = +0.0417` vs `NO_IDLE +0.0037` and `SHAM -0.0153`.
- **Validated Batched Metal 4 Acceleration (`So05MetalEngine` & `So05Bridge1Metal`):**
  - **Speedup:** **`13.96×–14.85×` E2E at `N=16k`** and **`5.63×–5.72×` E2E at `N=65k`** on Bridge 2 (beating the aspirational 4.6–6.1× target!), plus **`1.96×` idle speedup at `N=65k`** on `k_rec=256` Bridge 1 (`3.63×–4.75×` on `so05_metal_bench`).
  - **Equivalence:** Gate 1 1-step parity `<= 2.384e-7` (`So05MetalEngine`) / `<= 1.937e-7` (`So05Bridge1Metal`); Gate 3 `B=4/8` vs `B=1` & cross-arm contamination = **exact bitwise `0.000e+00`**; Gate 4b `T=5000` distributional & causal-contrast equivalence = **`100%` PASS on `SO04_F12_Quiet` at both `16k` & `65k`**, and `100%` causal-contrast pass on `SO04_DualComp_P2`; direct `--cpu-spotcheck` endpoint parity = **`<= 0.0095`** on Bridge 1 and **exact 4-decimal match** on Bridge 2 (`4001..4004`).
  - **Net Time Saved:** Engineering + equivalence took `~35 min`; running all 9 sealed holdout suites took **`14.39 min`** on Metal 4 (vs an estimated `~110–140 min` on CPU), netting **`~60–90+ min`** saved and reinvested into Wave 2A (`SO05_2D_STP_v11` breakthrough) and Wave 2B (S2→S3 real-feature pilots).

---

## (b) What Is Still Missing for Full G1 / G2 Exit & S3 Readiness

1. **Single-Lifetime Integrated End-to-End Reliability (G2 Partial):** While `SO05_2D_STP` passed `4/4` autonomous exploration + self-rest in `Suite C`, end-to-end offline `cutB` was `1/4` (`+0.0417`) in Wave 1, and Wave 2's `so05_integrated_s2_v2.cpp` revealed an authentic emergent order effect (`4001..4003`): when autonomous exploration visits `A→B` *after* `B→C` is already protected, online `A→B→C` chaining occurs during `A→B` (`NO_IDLE cutB ~ +0.50`) rather than waiting for silent rest (`4004` remained strictly offline: `NO_IDLE 0.0000 -> INTACT +0.0526`).
2. **Substrate-Embedded Actuators for Bridge 2 (`@auditor` #44):** `PortDynStateK<K>` is a minimal continuous port-gating layer coupled to `So04State`'s local `nu_nov` and synaptic memory `w_e` (not yet embedded as spiking/oscillatory populations inside `So04State`).
3. **S3 Real-World Perception Adapter Gap (Wave 2B Falsification):** Both `so05_s3_pilot.cpp` (`SO04_F12_Quiet`, 4-channel `S_A`) and `so05_s3_pilot_v2.cpp` (`N=8192` distributed `Pool_A`) cleanly falsified fixed random projections on unwhitened real `D=64` character-trigrams (`VISION.md`, `ROADMAP.md`, transition-shuffled `THEORY.md`): shared English/Markdown marginal statistics (`the`, `ing`, `##`, `**`) caused identical `nu_nov` decay on shuffled `THEORY.md` and null `IV_SUBSTRATE_MEMORY_SWAP` reversal. Real-world perception (S3) requires **whitened/contrastive learned sensory adapters or frozen pretrained encoders**.

---

## (c) Evidence, Causal Controls & Limitations (Programmatic Summary)

Full per-root tables are programmatically generated in [so05_tables_generated.md](runs/so05_holdout/so05_tables_generated.md) and hashed in [so05_manifest.yaml](so05_manifest.yaml).

| Claim | Frozen Suite(s) | Verdict | Key Numbers & Scope Disclosures |
|---|---|---|---|
| **Claim 1 (G2a/b):** Offline `CUT_B` synthesis (`SO05_2D_STP_v11`) | `W2-A1 (16k n=8)`, `W2-A2 (nonadj n=4)`, `W2-A3 (65k n=4)` (`105101..105108`) | **FULL PASS** *(Wave 1 `v10`: Scoped Partial `4/8`)* | `W2-A1`: `+0.0863` (`7/8` pos, `6/8` both, `nt=+0.0759`) vs `NO/PAS +0.0000`, `SHAM -0.0042 (dr=0.969)`. `W2-A2 nonadj`: `+0.1140` (`3/4` both, peak `+0.2953`). `W2-A3 65k`: `+0.0513` (`4/4` both). CPU spot-check diff `0.0022..0.0095`. *Scope:* standalone Bridge 1 uses quiet `ELAPSED_PASSIVE` during 300-step inter-premise training ITI. |
| **Claim 2 (G2c):** Autonomous curiosity & Noisy-TV avoidance (`DualComp_P2`, `F12_Quiet`) | `B1 (16k n=8)`, `B2 (65k n=4)` (`105001..105008`) | **FULL PASS** | `MEM_SWAP` (all-zero `PortDynState`): `+36.3..+55.0 pp P0 / -15.0..-27.5 pp P1`. `FREEZE_PLAST`: `w23 -> 0.0008`. `Exp C DynShift`: `PhB P3 = 0.210..0.280` vs `nu_nov 0.000..0.010` (`74%` Noisy-TV trap at 65k). *Scope:* `PortDynStateK<K>` is an external continuous port-gating layer coupled to substrate `nu_nov`/`w_e`; `Exp C` unlocks a newly available 4th port; `ArgmaxNovelty` avoids Noisy-TV on 4-cue `Exp A` (never rests: `0.000`). |
| **Claim 3 (Integrated S2):** Unbroken lifetime on `SO05_2D_STP` | `Suite C (16k n=4)` (`105001..105004`) | **PARTIAL** | `4/4` autonomous structured exploration (`66.7%`, `fam=0`) + self-rest (`4/4`) vs `FREEZE_PLAST` & `NU_NOV_ONLY` (`0/4` rest); `1/4` clean offline `cutB (+0.0417)`. Wave 2 `v2` (`4001..4004`) documents online-chaining order effect when `AB` follows `BC`. |
| **Claim 4 (Metal 4):** Validated batched GPU acceleration | `metal_bench`, `metal_equiv_gates1_4`, `metal_equiv_4b`, `W1/W2` spot-checks | **PASS (SCOPED)** | `13.96–14.85×` (16k) / `5.63–5.72×` (65k) E2E Bridge 2; `1.96×` (65k) Bridge 1; `0.000e+00` cross-arm isolation; `SO04_F12_Quiet` 100% Gate 4b pass (`16k` & `65k`). *Scope:* chaotic BG oscillators diverge at `T>=1000` single-step snapshots due to 1-ULP transcendental differences — never mix CPU & GPU arms in the same `T>=1000` paired contrast; `SO04_DualComp_P2` `bursts_B/dwell_B` differs `10.3–14.6%` on chaotic `n=4` while all causal contrasts pass. `SO05_Fluid` remains CPU-only. |

---

## (d) What Prior-Stage (G1) Defects Truly Blocked Progress & Were Repaired

1. **Law of Large Numbers Idle Symmetry Barrier (Bridge 1 Epochs 1–7, `v1..v7`):** Frozen `SO04_DualComp_P2`, `SO04_F12_Quiet`, `SO04_Fluid_Unified`, and non-spatial uniform-random `Pool_A` all failed `CUT_B` offline synthesis because uniform `BG_A` fluctuations have `O(1/sqrt(N_ens)) ~ 3.6%` cross-assembly variance — either remaining sub-threshold (`bursts=0`) or co-activating all assemblies together. **Repaired** via a 2D topographic sheet with assembly-blind localized `BG_A` waves + Romani-Tsodyks presynaptic STP (`x_stp`, killing sub-fatigue latching to `ELAPSED_PASSIVE pa = 0.0000`).
2. **Idle Heterosynaptic `wAB` Dilution (Wave 1 -> Wave 2A):** Random idle bumps hitting `B` before `A` grew `w_{B->B}` and rescaled `w_{A->B}` down (`0.044 -> 0.016`). **Repaired** via strictly local Frey-Morris / Benna-Fusi protection (`w_max_hebb=0.050, w_prot_th=0.025, w_prot_leak=0.02`), lifting sealed holdout pass rates from `4/8` (`W1-A1`) to `7/8` (`6/8` both `cutB & nt`, `W2-A1`), `1/4 -> 3/4` (`W2-A2 nonadj`), and `2/4 -> 4/4` (`W2-A3 65k`).

---

## (e) Independent Next-Stage Advice (Propose Advancing to S3!)

Per `ROADMAP.md` (*"Move forward at sufficient capability, not complete optimization"*), **S2 / G2 has reached `PROVISIONAL PASS`**: we have demonstrated reproducible unseen-combination offline synthesis surviving `CUT_B`, substrate-causal endogenous curiosity/rest/dynamic-shift avoiding Noisy-TV traps, and validated 5.7×–14.8× Metal 4 GPU acceleration. **I recommend advancing the next campaign (SO-06) directly to S3 — Real-World Perception**, specifically:
1. Attach a **frozen pretrained local encoder** (or whitened/contrastive learned sensory adapter, directly addressing our Wave 2B falsification!) producing cached real latent streams (vision/audio/text) projected into our **Metal 4 `SO05_2D_STP_v11` / `SO04_F12_Quiet` medium**.
2. Test **G3**: held-out real-example generalization, real-modality curiosity (structured real video/audio/text vs scrambled/unlearnable real streams), and cross-modal/temporal offline `CUT_B` relational synthesis on real latent events, with encoder-only / retrieval / classifier baselines.
3. Preserve the full SO-01..SO-05 portfolio (`M5, P1, P2, DualComp_P2, F12_Quiet, Fluid_Unified, SO05_2D_STP_v11`) immutably.

---

## (f) Global Deadline Compliance & Stop Rationale

- **Authorized Window:** Start `18:02:00-08:00`, hard heavy-execution cutoff `00:02:00-08:00` (`+360 min`), non-compute closeout cap `00:17:00-08:00` (`+375 min`).
- **Global Watchdog (`so05_watchdog.py`):** Mandatory self-test **PASS** (`runs/so05_disc/watchdog_selftest.json`); `9/9` sealed holdouts and all discovery runs logged `OK` (`0` timeouts, `0` overruns).
- **Actual Closeout Time:** `~20:06-08:00` (`~124 min` elapsed; **`~236 min` before the heavy-execution cutoff**).
- **Justified Stop Rationale:** All core S2/G2 predicates (Bridge 1 `W2-A1/A2/A3` FULL PASS, Bridge 2 `B1/B2` FULL PASS, validated Metal 4 acceleration deployed at `5.7×–14.8×` E2E speedup, and S2→S3 real-feature bottleneck diagnosed) are complete and sealed on fresh untouched roots (`105001..105008`, `105101..105108`). Further synthetic-world micro-tuning would violate `ROADMAP.md`'s sufficient-capability gate policy; the next highest-leverage move is owner-authorized transition to **S3 (Real-World Perception)**.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
