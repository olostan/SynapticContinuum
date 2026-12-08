# EXP-0012 SO-08 — Scientific Report: Grow the Rules, Sensory-Integrated Fluid Organization, Optimizer Withdrawal & Live Asynchronous Expression

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (PR `#61` updated, **NOT merged**)
- **Charter:** [`olostan/SynapticContinuum#60`](https://github.com/olostan/SynapticContinuum/issues/60) · PI Reviews [`#61#issuecomment-7503060884`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884) & [`#61#issuecomment-7503283461`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503283461)
- **Accepted Base `main` SHA:** `19ce9f21a56e375a5e363db7ba01670730511d28` (plus PI docs `034d2ea` fast-forwarded; **0 bytes diff** across all frozen SO-01..SO-07 and Epoch 1–3 `ac66a397` / `runs/so08_holdout/` files)
- **Branch:** `experiment/exp-0012-so08-grow-the-rules`
- **Two Separate Prospective Freeze Checkpoints (zero cross-contamination):**
  1. **Epoch 1–3 Freeze (`ac66a397d1a58810d59c6d46f7aa50c208bea1bd`, sealed `108001..108008`):** Structured-ensemble developmental rule-growth laboratory (`SO08_EvoContinuum`, `configs/so08_frozen_genomes/`, `runs/so08_holdout/` — **100% preserved untouched**).
  2. **Epoch 4 Continuation Freeze (`e67ef3569544f2c0091cf7bbd0aa054830605101`, sealed `108101..108108`):** 100% continuous sensory-driven competing substrates (`SO08_FluidField` vs `SO08_HeteroRecurrent` vs 4 non-continuum baselines), optimizer-withdrawal to unseen CLIP World 2, parameter-group causal ablations, and actual live persistent C++ IPC → frozen `Qwen3-0.6B` L22 expression ([SO08_SPEC_E4_SENSORY_FLUID_LIVE.md](SO08_SPEC_E4_SENSORY_FLUID_LIVE.md), [configs/so08_e4_frozen_genomes/](configs/so08_e4_frozen_genomes/), [runs/so08_e4_holdout/](runs/so08_e4_holdout/)).
- **Clock & Budget (Within ORIGINAL Cutoff — NO Extension, `$0.00` Cloud Spend):**
  - `T0 = 2026-12-07T15:56:00 PST` · **Original Hard Heavy Cutoff:** `2026-12-07T21:56:00 PST` (`360 min`)
  - Final Epoch 4 heavy holdout completed at `19:46:44 PST` (`~231 / 360 min` elapsed; **`~129 min` under the original cutoff**, zero deadline overruns)
  - Total cloud spend: **`$0.00`** (100% local 3-node fleet: M5 Pro 64GB, Gamian RTX 4050 6GB `sm_89`, Lenobox Ryzen 5650GE 12T)
- **Programmatic Verification & Provenance:**
  - Epoch 1–3 fail-closed tables (`52` files): [runs/so08_holdout/so08_tables_generated.md](runs/so08_holdout/so08_tables_generated.md) via [so08_analyze.py](so08_analyze.py)
  - Epoch 4 fail-closed tables (`28` audited JSON files, `0` errors, `PASS`): [runs/so08_e4_holdout/so08_e4_tables_generated.md](runs/so08_e4_holdout/so08_e4_tables_generated.md) via [src/so08_e4_analyze.py](src/so08_e4_analyze.py)
  - Zero-drift SHA-256 manifest: [so08_manifest.yaml](so08_manifest.yaml)
  - Agendas & handoff: [SO08_AGENDA.md](SO08_AGENDA.md) · [SO08_AGENDA_E4.md](SO08_AGENDA_E4.md) · [SO08_LITERATURE_SYNTHESIS.md](SO08_LITERATURE_SYNTHESIS.md) · [SO09_HANDOFF.md](SO09_HANDOFF.md) · [ideas/README.md](../../ideas/README.md)

---

## 1. Executive Summary & PI-Reconciled Candidate-Specific Gate Verdicts (`ROADMAP.md`)

Following PI Scientific Objective Review [`#61#issuecomment-7503060884`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884), we explicitly reconcile the scope of Epoch 1–3 **without altering any frozen `ac66a397` artifact**, and integrate the new Epoch 4 (`e67ef356`, `108101..108108`) sealed evidence:

- **Scope Correction on Epoch 1–3 (`SO08_EvoContinuum`, `108001..108008`):** In `src/so08_evo_continuum.cpp` and `src/so08_cuda_evo_continuum.cu`, core associative probes (`cutB`, `pre_b1c1`, `s2_rev`, `s2_a2c2`, `endo_ctx`, `tx`) drove structured ensemble indices via `set_ens`, while `alpha` and cached frozen CLIP features entered only the separate `compute_cont_f1` readout. Accordingly, Epoch 1–3 results are **scoped to structured-ensemble rule-coefficient search & zero-shot cross-scale transfer**, NOT end-to-end continuous sensory composition.
- **What Epoch 4 (`e67ef356`, `108101..108108`) Newly Tested & Found:**
  1. **True 100% Continuous Sensory Integration (ZERO `set_ens`, real cached frozen CLIP `vision_clip_zca.bin` & synthetic latents):** Under pure continuous CLIP, evolved `SO08_FluidField` (`fluid_clip_cmaes`) achieves strong online revision (`disc_rev = +0.2433` at `N=512`, `+0.1913` at `N=1024`, vs unmodified default `-0.0385 / -0.0274`) and `1.000` quiet / `1.000` hazard selectivity, and **beats every structural ablation** including capacity-matched 48-d global modulation (`GLOBAL_MOD_MATCHED +0.1488`, `quiet 0.750`), `NO_FEEDBACK_M (+0.0355)`, `HARD_PARTITION (+0.0416)`, `FIXED_PROTO (+0.0296)`, and `NO_PROTO (+0.1242, quiet 0.000)`.
  2. **Head-to-Head vs Competing Non-Region Substrate (`SO08_HeteroRecurrent`, ZERO regions, ZERO prototypes):** `SO08_FluidField` decisively outperforms `SO08_HeteroRecurrent` on sealed CLIP revision (`+0.2433` vs `-0.0020`), World 2 withdrawal (`+0.2247` vs `-0.0053`), hazard selectivity (`1.000` vs `0.000`), and evolved-vs-default gain (`+0.7390` vs `+0.0106`).
  3. **True Persistent Development + Optimizer Withdrawal to Disjoint Unseen CLIP World 2:** After freezing `theta` and withdrawing the optimizer completely, `SO08_FluidField` retains its revision capability on brand-new unseen CLIP World 2 (`world2_withdrawal_persistent disc_rev = +0.2247`, `world2_withdrawal_fresh = +0.2233`, `quiet = 1.000`, `hazard = 1.000`), beating both its unmodified default sibling (`-0.0462 / +0.0052`) and a gradient-trained PyTorch GRU (`GATED_RECURRENT`), which memorizes World 1 (`disc_2hop = +0.2755`, `disc_ctx_min = +0.8702`) but collapses on unseen World 2 after withdrawal (`disc_2hop = -0.1048`, `disc_ctx_min = -0.0177`, `disc_rev = +0.0793`).
  4. **Parameter-Group Causal Ablations (PI `#7503060884` §2):** Reverting individual evolved parameter groups on `fluid_clip_cmaes` (`108101..108108`) proves that **three groups are individually causally necessary** — `REVERT_RECEPTIVE_REC` (`-0.2508`), `REVERT_RADIAL_PROTOS` (`-0.1566`), and `REVERT_FLUID_REGIONS` (`-0.0798`) — while `REVERT_REGIONAL_MOD` (`+0.0440`), `REVERT_PLASTICITY_RULES` (`+0.0154`), and `REVERT_TIMESCALES_GATE` (`+0.0556`) are NOT individually degraded by single-group reversion.
  5. **Honest Sealed Negatives & Open Gaps:**
     - Under 100% continuous frozen CLIP (ZERO `set_ens`), **multi-hop composition (`disc_2hop = -0.0106`) and dual-context bifurcation (`disc_ctx_min = -0.1247`) remain OPEN** (only Synth→CLIP transfer reaches `disc_2hop = +0.0247`, and synthetic latents reach `+0.0218` / `+0.0517`). This directly validates PI `#7503060884`'s critique that Epoch 1–3's `set_ens` masked the true difficulty of sensory-driven composition.
     - Matched silent controls (`ELAPSED_PASSIVE +0.2290`, `FREEZE_PLAST_SILENT +0.2290`, `B_LESION +0.2217`) stay within `0.014–0.022` of `INTACT (+0.2433)` on `fluid_clip_cmaes`, showing that the revision gain is driven by active local updates rather than silent-window replay.
     - **Actual Live Asynchronous Linguistic Expression (`so08_e4_live_express.py`, persistent C++ IPC + saved `.pt` frozen `Qwen3-0.6B` L22):** The real persistent IPC + saved `.pt` + concurrent-tick runtime (`idle_sw == 0`, `qwen_invoked_quiet == 0`, `225.2` concurrent C++ ticks during generation on default `FluidField`, and `0.90` overall / `0.75` alert in v1 discovery smoke) works cleanly, **but ALL THREE sealed v2 holdout runs (`108105..108108`) scored `alert_exact_acc = 0.000` (`overall = 0.600 = SHUFFLED_STATE`, below `FACTORED_LINEAR 0.725 / alert 0.3125`)** because v2 `live_server` kept `poolg_mode == "Rest"` during probe ticks (even though the trained L22 gate `p_speak` cleanly separated alerts `0.566–1.000` from quiet `0.014` on `fluid_cmaes`).

| Roadmap Stage / Gate | Reconciled SO-08 Verdict (PI-Aligned, Candidate-Specific) | Frozen Evidence (`E1–E3: ac66a397` + `E4: e67ef356`) | Remaining Causal Gap & Honest Limits |
|---|---|---|---|
| **S1 / G1** | **`PROVISIONAL PASS`** *(stability & bit-exact resume verified; cross-backend parity open)* | E1–E3: `finite=1, idle_sw=0` (`4k–16k`), bit-exact CPU resume (`0.0` diff), CUDA `memcheck: 0 errors`. E4: `28/28` sealed JSONs `finite=1, idle_sw=0` across `N=512, 1024`. | `4k CPU vs 4k CUDA` behavioral divergence (`max_abs_diff=0.359`); E4 `SO08_FluidField` & `SO08_HeteroRecurrent` have no CUDA port yet. |
| **S2 / G2** | **`OPEN`** *(provisional structured-ensemble rule-growth in E1–E3; sensory-driven revision + regional/proto superiority + W2 withdrawal in E4, but sensory 2-hop/ctx & silent replay remain open)* | E1–E3 (`set_ens` lab): `theta_sym_cold_cmaes` `cutB=+0.2127` (7.1× `NO_IDLE`), `tx=+0.6306`; `hybrid_viable` `s2_rev=+0.1058`; SPSA-PBT `+1.027` (`4/4`). E4 (100% CLIP): `fluid_clip_cmaes` `disc_rev=+0.2433` (W1) / `+0.2247` (unseen W2), beats `GLOBAL_MOD_MATCHED (+0.1488)`, `HARD_PARTITION (+0.0416)`, `NO_PROTO (+0.1242)`, `HeteroRecurrent (-0.0020)`, & withdrawn GRU (`+0.0793`). | Single-genome Pareto unification open in E1–E3; under 100% continuous CLIP in E4, `disc_2hop (-0.011)` and `disc_ctx_min (-0.125)` are still negative and `ELAPSED_PASSIVE (+0.229)` is close to `INTACT (+0.243)`. |
| **S3 / G3** | **`PROVISIONAL PASS`** *(scoped to single-modality cached frozen CLIP readout & E4 sensory revision)* | E1–E3: `theta_diff_v2` `N=256 -> 16k` CUDA `f1=0.6126` (3.76× `hand_default`). E4: 100% CLIP sensory revision scales `N=512 (+0.2433)` → `N=1024 (+0.1913)` vs default (`-0.0385 / -0.0274`). | Single-modality CLIP only (no simultaneous multimodal audio+vision+text lifetime); sensory 2-hop/ctx composition not yet positive on pure CLIP. |
| **S4 / G4** | **`OPEN`** *(E1–E3 surrogate education only; TSCL vs shuffled null)* | E1–E3 `FastSimContinuum`: `EDU_TSCL ret=0.6354 > TEACHER_FREE 0.5364`, beats 5-NN on `post_2hop=0.5625`, `post_rev=0.8958`, `wrong_prior_corr=1.000`. | **Honest Null:** `EDU_TSCL (0.6354)` did not beat `EDU_SHUFFLED_FB (0.6406)`; education ran on 64-d `FastSimContinuum` rather than live 4k/FluidField substrate. |
| **S5 / G5** | **`OPEN`** *(E1–E3 offline disjoint readout partial; E4 live persistent IPC + `.pt` runtime built, but sealed v2 alert accuracy failed)* | E1–E3 offline disjoint: `cold_cmaes` `overall=0.594, alert=0.458, quiet=1.000, SWAP=0.236`; `diff_v2` `alert=0.472, SWAP=0.389`. E4 live IPC (`108105..108108`): `qwen_invoked_quiet=0`, `quiet=1.000`, `225.2` concurrent C++ ticks during generation (`fluid_default`), `p_speak` separates alerts (`0.57–1.00`) vs quiet (`0.014`) on `fluid_cmaes`. | **Honest Failure on E4 Sealed Holdout:** `alert_exact_acc=0.000` (`overall=0.600 = SHUFFLED`) across all 3 sealed v2 live runs (`poolg_mode == "Rest"` suppressed Qwen on `fluid_cmaes`; weak sensory state separation on `fluid_default` produced degenerate text). `FACTORED_LINEAR` (`0.725 / 0.3125`) beat live Qwen. |
| **S6 / G6** | **`NOT ASSESSED`** | Multi-root disk resume verified (`0.0` diff); W1→W2 optimizer withdrawal verified on `SO08_FluidField`. | Multi-session open-world autonomous lifetime deferred to SO-09. |

---

## 2. Epoch 4 Sealed Holdout Evidence (`108101..108108`, `E4_FREEZE_SHA = e67ef356`)

All numbers below are programmatically audited by [src/so08_e4_analyze.py](src/so08_e4_analyze.py) (`28/28` files `PASS`, `0` errors) and reproduced in full in [runs/so08_e4_holdout/so08_e4_tables_generated.md](runs/so08_e4_holdout/so08_e4_tables_generated.md).

### 2.1 Competing 100% Sensory-Driven Substrates vs Non-Continuum Baselines (Real CLIP, `n=8`)

| Candidate / Baseline (`108101..108108`, Real CLIP) | `disc_2hop` | `disc_ctx_min` | `pre_b1c1` | `disc_rev` | `disc_ret` | `quiet` | `hazard` | `m_swap_flip` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SO08_FluidField` CMA-ES (`N=512`, `INTACT`)** | `-0.0106` | `-0.1247` | `-0.0100` | **`+0.2433`** | `-0.0630` | **`1.000`** | **`1.000`** | **`+0.0226`** |
| `SO08_FluidField` Default (`N=512`, `INTACT`) | `-0.0940` | `-0.0170` | `-0.0117` | `-0.0385` | `-0.0020` | `0.928` | `1.000` | `+0.0370` |
| `SO08_FluidField` SPSA-PBT (`N=512`, `INTACT`) | `-0.0656` | `-0.0928` | `-0.0412` | `+0.1193` | `-0.1039` | `1.000` | `0.000` | `+0.0063` |
| `SO08_FluidField` Synth→CLIP Xfer (`N=512`, `INTACT`) | **`+0.0247`** | `-0.1254` | `+0.0046` | `+0.1222` | `-0.0771` | `1.000` | `1.000` | `+0.0007` |
| **`SO08_FluidField` CMA-ES (`N=1024`, Gamian)** | `-0.0276` | `-0.1246` | `+0.0468` | **`+0.1913`** | `-0.0210` | `0.875` | `1.000` | `+0.0055` |
| `SO08_HeteroRecurrent` CMA-ES (`N=512`, Lenobox) | `-0.0715` | `-0.0495` | `+0.0023` | `-0.0020` | `-0.0343` | `1.000` | `0.000` | `+0.0035` |
| `SO08_HeteroRecurrent` Default (`N=512`, Lenobox) | `-0.0218` | `-0.0352` | `+0.4454` | `-0.1817` | `-0.2284` | `1.000` | `0.000` | `+0.0197` |
| `ENCODER_CENTROID` (Baseline) | `-0.4189` | `-0.2811` | `+1.0721` | `-0.3523` | `-0.2564` | `1.000` | `0.000` | n/a |
| `RANDOM_PROJ_CENTROID` (Baseline) | `-0.1020` | `-0.1512` | `+0.9887` | `-0.4792` | `-0.2277` | `1.000` | `0.000` | n/a |
| `GATED_RECURRENT_W1` (PyTorch GRU, World 1) | **`+0.2755`** | **`+0.8702`** | `+0.7857` | `-0.7857` | **`+0.2399`** | `1.000` | `0.000` | n/a |
| `COMPOSING_GRAPH_MEMORY` (Explicit Graph Baseline) | `+0.0298` | `-0.2673` | `+1.0094` | **`+0.3109`** | `-0.2396` | `1.000` | `0.000` | n/a |

### 2.2 Structural Ablations of `SO08_FluidField` CMA-ES (`108101..108108`, Real CLIP)

| Arm (`fluid_clip_cmaes.json`, `N=512`) | `disc_rev` | `quiet` | `disc_2hop` | `disc_ctx_min` | `disc_ret` | Causal Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`INTACT` (Localized `m_r`, Fluid `U_ir`, Drifting `c_r`)** | **`+0.2433`** | **`1.000`** | `-0.0106` | `-0.1247` | `-0.0630` | Best revision + quiet selectivity + `m_swap_flip=+0.0226` |
| `GLOBAL_MOD_D` (Global 4-d modulation) | `+0.0455` | `0.997` | `-0.0370` | `-0.0953` | `-0.0412` | `-0.1978` revision drop vs localized `m_r` |
| `GLOBAL_MOD_MATCHED` (Capacity-matched 48-d global) | `+0.1488` | `0.750` | `-0.0315` | `-0.0965` | `-0.0583` | Localized `m_r` beats capacity-matched global (`+0.0945` rev, `+0.250` quiet) |
| `NO_FEEDBACK_M` (Open-loop modulation) | `+0.0355` | `0.487` | `-0.0251` | `-0.0921` | `-0.0183` | Reciprocal feedback into `m_r` is causally essential |
| `HARD_PARTITION` (Non-overlapping regions) | `+0.0416` | `0.466` | `-0.0225` | `-0.2098` | `-0.0256` | Overlapping fluid regions `U_ir` beat hard partition |
| `FIXED_PROTO` (No radial prototype drift) | `+0.0296` | `0.000` | `-0.0245` | `-0.0423` | `-0.0445` | Prototype drift is required for both revision & quiet abstention |
| `NO_PROTO` (Remove radial prototypes) | `+0.1242` | `0.000` | `-0.0156` | `-0.1914` | `-0.1076` | Quiet abstention collapses to `0.000` without radial prototypes |
| `ELAPSED_PASSIVE` / `FREEZE_PLAST_SILENT` / `B_LESION` | `+0.2290 / +0.2290 / +0.2217` | `1.000` | `+0.0059 / -0.0243` | `-0.1421 / -0.1292` | `-0.0618 / -0.0648` | **Honest Null:** Silent replay adds `<= +0.022`; gain is online-local |

### 2.3 Persistent Development + Optimizer Withdrawal to Disjoint Unseen CLIP World 2 (`108101..108108`)

| Model (Optimizer Withdrawn, Frozen `theta`/Weights) | World 1 `disc_rev` | **Unseen World 2 Persistent `disc_rev`** | **Unseen World 2 Fresh `disc_rev`** | W2 `quiet` / `hazard` |
|---|---:|---:|---:|---:|
| **`SO08_FluidField` CMA-ES (withdrawn)** | **`+0.2433`** | **`+0.2247`** | **`+0.2233`** | **`1.000 / 1.000`** |
| `SO08_FluidField` Unmodified Default Sibling | `-0.0385` | `-0.0462` | `+0.0052` | `0.991 / 1.000` |
| `SO08_FluidField` SPSA-PBT (withdrawn) | `+0.1193` | `+0.0073` | `+0.1277` | `1.000 / 0.000` |
| `SO08_HeteroRecurrent` CMA-ES (withdrawn) | `-0.0020` | `-0.0053` | `-0.0385` | `1.000 / 0.000` |
| `GATED_RECURRENT` (PyTorch GRU, withdrawn) | `-0.7857` *(2hop `+0.276`, ctx `+0.870`)* | **`+0.0793`** *(2hop `-0.105`, ctx `-0.018`)* | n/a | `1.000 / 0.000` |

### 2.4 Parameter-Group Causal Ablations (`fluid_param_ablation_cmaes.json`, `108101..108108`)

Reverting one evolved parameter group at a time to default on paired sealed roots (`INTACT_EVOLVED = +0.8160` vs `ALL_DEFAULT = +0.0769`, total delta `-0.7390`):
- **Individually causally necessary:** `REVERT_RECEPTIVE_REC` (`-0.2508`, `disc_rev` `+0.2433 -> +0.0282`), `REVERT_RADIAL_PROTOS` (`-0.1566`, `disc_rev -> +0.0722`), `REVERT_FLUID_REGIONS` (`-0.0798`, `disc_rev -> +0.1717`).
- **Not individually degraded on single-group reversion:** `REVERT_REGIONAL_MOD` (`+0.0440`), `REVERT_PLASTICITY_RULES` (`+0.0154`), `REVERT_TIMESCALES_GATE` (`+0.0556`).

### 2.5 Actual Live Asynchronous Linguistic Expression (`Qwen3-0.6B` L22 `.pt` + Persistent C++ IPC, `108105..108108`)

- **Infrastructure verified:** Real persistent C++ `--mode live_server` IPC + saved `.pt` frozen `Qwen3-0.6B` L22 adapter checkpoints (`transductive=False`, `cpp_finite=1`, `torch_isfinite=1`, `idle_sw_all_zero=1`), `0` Qwen calls on quiet (`quiet_abstention_rate = 1.000`), and real concurrent C++ stepping during generation (`mean_ticks_elapsed_during_gen = 225.2` on `live_express_fluid_default`).
- **Honest sealed holdout failure:** Across `live_express_fluid_cmaes.json`, `live_express_fluid_default.json`, and `live_express_hetero_cmaes.json`, `INTACT_LIVE_ASYNC` scored **`alert_exact_acc = 0.000`** (`overall_exact_acc = 0.600 = SHUFFLED_STATE`, below `FACTORED_LINEAR = 0.725 / alert 0.3125` on `FluidField`). Root cause from `sample_utterances`: in `v2`, C++ `poolg_mode` remained `"Rest"` during probe ticks (gating off Qwen even when the trained L22 gate `p_speak` cleanly separated alerts `0.566–1.000` from quiet `0.014`), and when Qwen fired on `fluid_default` (`mode=Replay`, `260` ticks), weak sensory cue separation caused degenerate decoding (`"ALERT B100000000000000"`).

---

## 3. Preserved Epoch 1–3 Summary (`ac66a397`, `108001..108008` — Structured-Ensemble Laboratory)

All 52 frozen Epoch 1–3 holdout files (`runs/so08_holdout/`) and 7 frozen genomes (`configs/so08_frozen_genomes/`) remain untouched and audited by [so08_analyze.py](so08_analyze.py):
- **Convergent 18-parameter rule laws (structured `set_ens` lab):** `m_slow_self > 1.07`, elevated `mod_gain_scale` (`1.54–2.90` vs `1.25`), stronger `eta_reconsol` (`1.10–2.16`) with lower `pe_reconsol_th` (`0.005–0.007`), and `3.5×` faster `poolg_hab` (`~0.053`).
- **Key sealed Epoch 1–3 results:** Bit-exact CPU disk resume (`0.0` diff, CUDA `4.71e-7`, `compute-sanitizer: 0 errors`); Persistent SPSA-PBT beats unmodified disk-forked sibling `4/4` roots (`mean delta +1.0270`); `theta_diff_v2` (`N=256` Backpropamine surrogate) transfers zero-shot `64×` to `16k` CUDA (`compute_cont_f1 = 0.6126` vs `hand_default 0.1631`); **Honest Nulls:** Gradual Homotopy trailed cold CMA-ES on `endo_ctx/tx`, and surrogate `EDU_TSCL (0.6354)` did not beat `EDU_SHUFFLED_FB (0.6406)`.

---

## 4. Fleet Telemetry, Hygiene & Justified Closeout

- **Time & Spend:** Completed at `~20:05 PST` (`~249 / 360 min` elapsed, **`~111 min` ahead of original `21:56 PST` cutoff**), **`$0.00`** cloud spend.
- **Integrity:** `0` diffs on frozen SO-01..SO-07 or Epoch 1–3 `runs/so08_holdout/` files; `0` files `> 1 MiB`; all 3 node leases `FREE`; `0` orphan processes; durable idea index updated in [ideas/README.md](../../ideas/README.md).

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
