# EXP-0012 SO-08 — Scientific Report: Grow the Rules, Sensory Fluid Organization, Matched Reversal Diagnostics & Live Asynchronous Measurement

- **Overall Status:** **`READY TO MERGE`** (PR `#61` reconciled & updated; **NOT merged** by agent)
- **Charter & PI Reviews:** [`olostan/SynapticContinuum#60`](https://github.com/olostan/SynapticContinuum/issues/60) · [`#61#issuecomment-7503060884`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503060884) · [`#61#issuecomment-7503283461`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7503283461) · [`#61#issuecomment-7505324054`](https://github.com/olostan/SynapticContinuum/pull/61#issuecomment-7505324054)
- **Accepted Base `main` SHA:** `19ce9f21a56e375a5e363db7ba01670730511d28` (plus PI docs `034d2ea` fast-forwarded; **0 bytes diff** across all frozen SO-01..SO-07, Epoch 1–3 `runs/so08_holdout/`, and Epoch 4 `runs/so08_e4_holdout/` files)
- **Branch:** `experiment/exp-0012-so08-grow-the-rules`
- **Three Separate Prospective Freeze Checkpoints (strict root isolation, zero retuning of earlier holdouts):**
  1. **Epoch 1–3 Freeze (`ac66a397d1a58810d59c6d46f7aa50c208bea1bd`, sealed `108001..108008`):** Structured-ensemble developmental rule-growth laboratory (`SO08_EvoContinuum`, `configs/so08_frozen_genomes/`, `runs/so08_holdout/` — **52 files preserved untouched**).
  2. **Epoch 4 Freeze (`e67ef3569544f2c0091cf7bbd0aa054830605101`, sealed `108101..108108`):** Engineered CLIP-derived sensory-driven substrates (`SO08_FluidField`, `SO08_HeteroRecurrent`, nonmatched reference baselines, W1→W2 fixed-`theta` transfer, parameter-group reversion toward search reference defaults, and initial live IPC bridge — **28 files preserved untouched**).
  3. **Epoch 5 Diagnostic Freeze (`612a9b747669d67231fa10466419ee78c338f166`, fresh sealed `108201..108208`):** ONE common serialized CLIP-derived world (`clip_bin_sha256=b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`, `used_clip=true`, `max_world1_world2_cosine=0.041–0.061 <= 0.30`), genuine paired pre/post preference reversal + `NO_SHIFT`/`NEVER_OLD`/`UNTOUCHED_A2C2`/`READOUT_ONLY` controls + matched baselines (`ADAPTIVE_LINEAR_W2`, `COMPOSING_GRAPH_MEMORY`, `RECENCY_PROTOTYPE_ONLY`, `GATED_RECURRENT`), and exact before/after decode-tick live async measurement ([SO08_SPEC_E5_DIAGNOSTIC.md](SO08_SPEC_E5_DIAGNOSTIC.md), [runs/so08_e5_diagnostic/](runs/so08_e5_diagnostic/) — **7/7 strict per-root audited `PASS`**).
- **Verified Campaign Clock & Budget (ORIGINAL CUTOFF — NO EXTENSION, `$0.00` Cloud Spend):**
  - `T0 = 2026-12-07T15:56:00 PST` · **Original Hard Cutoff:** `2026-12-07T21:56:00 PST` (`360 min`)
  - Verified timestamps: E1–E3 heavy finish `17:47:34 PST` · E4 heavy finish `19:46:44 PST` · E5 sealed diagnostic finish `20:10:55 PST` (`~255 / 360 min` elapsed; **`~105 min` under the original cutoff**)
  - Total cloud spend: **`$0.00`** (100% local 3-node fleet: M5 Pro 64GB, Gamian RTX 4050 6GB `sm_89`, Lenobox Ryzen 5650GE 12T)
- **Auditors, Manifests & Handoff:**
  - E1–E3 (`52` files): [runs/so08_holdout/so08_tables_generated.md](runs/so08_holdout/so08_tables_generated.md) via [so08_analyze.py](so08_analyze.py)
  - E4 (`28` files, artifact-level JSON/SHA checks — see §4 audit limitations): [runs/so08_e4_holdout/so08_e4_tables_generated.md](runs/so08_e4_holdout/so08_e4_tables_generated.md) via [src/so08_e4_analyze.py](src/so08_e4_analyze.py)
  - E5 (`7` files, strict exact-8-root + `per_root` + `clip_bin_sha256` + `is_finite_all` + `idle_sw_calls==0` + `bg_tick_errors==0`): [runs/so08_e5_diagnostic/so08_e5_tables_generated.md](runs/so08_e5_diagnostic/so08_e5_tables_generated.md) via [src/so08_e5_analyze.py](src/so08_e5_analyze.py)
  - Zero-drift SHA-256 manifest: [so08_manifest.yaml](so08_manifest.yaml) · Dataset provenance & regeneration index: [configs/datasets/README.md](configs/datasets/README.md) · Living idea commons: [ideas/README.md](../../ideas/README.md) · Handoff: [SO09_HANDOFF.md](SO09_HANDOFF.md)

---

## 1. Executive Summary & Reconciled Candidate-Specific Gate Verdicts (`ROADMAP.md`)

All verdicts below are strictly aligned with PI Reviews `#7503060884` and `#7505324054`:

| Roadmap Stage / Gate | Final SO-08 Verdict (PI-Aligned) | Verified Frozen Evidence (`E1–E3: ac66a397`, `E4: e67ef356`, `E5: 612a9b74`) | Remaining Causal Gaps & Verification Limits |
|---|---|---|---|
| **S1 / G1** | **`PROVISIONAL PASS`** *(stability & selected-state CPU resume; cross-backend parity & E4 resume open)* | E1–E3: `finite=1, idle_sw=0` (`4k–16k`), bit-exact CPU resume (`0.0` diff on selected state), CUDA `memcheck: 0 errors`. E5: `is_finite_all=true` over all `(a,z,e,m,W,U,R,C)` arrays & runtime-incremented `idle_sw_calls=0` across exact `108201..108208`. | E1–E3 `4k CPU vs 4k CUDA` behavioral divergence (`max_abs_diff=0.359`); E4 `FluidField`/`HeteroRecurrent` have no CUDA port or disk resume; E4 `is_finite` checked only end-state `a,z,e,m` and `idle_sw` was architectural (unincremented). |
| **S2 / G2** | **`OPEN`** *(structured-ensemble rule growth in E1–E3; E4 post-shift discrimination & E5 genuine `7/8` paired reversal on common world, but composition/ctx/silent replay/untouched retention remain open)* | E1–E3 (`set_ens` lab): `cold_cmaes` `cutB=+0.2127` (7.1× `NO_IDLE`), `tx=+0.6306`; `hybrid_viable` `s2_rev=+0.1058`; E1–E3 forked SPSA-PBT `+1.027` (`4/4`). E4 (`FluidField` fixed-`theta` ablations): post-shift target discrimination `+0.2433` vs native default `-0.0385` (`N=1024 +0.1913`), `GLOBAL_MOD_D +0.0455`, `GLOBAL_MOD_MATCHED +0.1488`, `HARD_PARTITION +0.0416`, `FIXED_PROTO +0.0296`, `NO_PROTO +0.1242`. **E5 common serialized CLIP world (`108201..108208`, `max_w1_w2_cos <= 0.061`):** `SO08_FluidField` achieves **`7/8` (`0.875`) genuine paired pre/post preference reversal** (`pre=+0.0511 -> post=+0.2546`, `no_shift=+0.2734`), **`6/8` (`0.750`) W2 withdrawal paired reversal** (`+0.0425 -> +0.1790`), beats `READOUT_ONLY_ABLATION` (`0.125`, `post=-0.0310`), native default (`0.125`), and `SO08_HeteroRecurrent` (`0.000`). | On the identical E5 common world, `COMPOSING_GRAPH_MEMORY` (`1.000`, `2hop=+0.449`, `ctx=+0.381`, `a2c2_post=+0.430`) and `ADAPTIVE_LINEAR_W2` (`1.000`, `w2_paired=1.000`) outperform `SO08_FluidField` by magnitude; `SO08_FluidField` `disc_2hop (-0.158)`, `disc_ctx_min (-0.129)`, and `untouched_a2c2_pre (-0.036)` remain negative; silent-window replay benefit was null in E4 (`ELAPSED_PASSIVE +0.229` vs `INTACT +0.243`). |
| **S3 / G3** | **`PROVISIONAL / PARTIAL`** *(scoped to engineered CLIP-derived sensory interface & post-shift/reversal transfer, NOT compositional)* | E1–E3: `theta_diff_v2` `N=256 -> 16k` CUDA `compute_cont_f1=0.6126` (3.76× `hand_default`). E4: `N=512 (+0.2433)` → `N=1024 (+0.1913)` post-shift discrimination. E5: verified `used_clip=true`, `clip_bin_sha256=b1c69e94...`, orthogonalized W1/W2 (`max_cos <= 0.061`). | Inputs are engineered CLIP-derived exemplars (class-filtered sampling + Gram-Schmidt), not raw continuous real-world perception; single-modality only; no held-out relation topology; sensory 2-hop/ctx composition remains negative. |
| **S4 / G4** | **`OPEN`** *(E1–E3 surrogate education only; TSCL vs shuffled null)* | E1–E3 `FastSimContinuum`: `EDU_TSCL ret=0.6354 > TEACHER_FREE 0.5364`, beats 5-NN on `post_2hop=0.5625`, `post_rev=0.8958`, `wrong_prior_corr=1.000`. | **Honest Null:** `EDU_TSCL (0.6354)` did not beat `EDU_SHUFFLED_FB (0.6406)`; ran on 64-d surrogate rather than live substrate. |
| **S5 / G5** | **`OPEN`** *(E1–E3 offline disjoint readout partial; E4 live alert exactness 0.000; E5 exact before/after ticks 4.20 & alert exactness 0.375, still below linear baseline & 25% quiet FA)* | E1–E3 offline disjoint: `cold_cmaes` `alert=0.458, quiet=1.000, SWAP=0.236`. E5 live audit (`108201..108204 -> 108205..108208`, matched cue-only training, `ckpt_sha256=556af850...`): **exact before/after decode ticks `mean_ticks_during_gen=4.20`** (min 2, max 8; `queue_delay=0.75`, `bg_tick_errors=0`), `GATED_LIVE_ASYNC` & `FORCED_READOUT` `overall=0.5625, alert=0.3750` (`alert_c_acc=0.625`, `b1_pre_vs_post_flip=0.75`) vs `DECODER_ONLY (0.000)` & `SHUFFLED_STATE (0.000)`. | Removing `"Rest"` guard introduced `4/16` quiet false alarms (`quiet_abst=0.750`); `FACTORED_LINEAR` (`overall=0.7188, alert=0.4375, quiet=1.000`) still beats L22 Qwen; `same_cue_b1_exact_c1_to_c1new=0.0` and `same_cue_x_ctxA_vs_ctxB=0.0`; scheduled probe readout (not unsolicited event-driven speech). |
| **S6 / G6** | **`NOT ASSESSED`** | E1–E3 CPU disk resume verified (`0.0` diff); E5 W1→W2 fixed-`theta` rule transfer (`6/8` W2 paired reversal). | Multi-session open-world autonomy deferred to SO-09. |

---

## 2. Epoch 5 Sealed Diagnostic Results (`108201..108208`, `E5_FREEZE_SHA = 612a9b74`, `7/7 PASS`)

Directly answering PI `#7505324054` §6 without retuning any E4 genome:

### 2.1 Common Serialized CLIP World — Paired Pre/Post Preference Reversal & Controls (`n=8`)

Every model below received the **EXACT SAME serialized CLIP-derived world** (`clip_bin_sha256 = b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`, `used_clip = true`, verified `max_world1_world2_cosine = 0.0405..0.0607 <= 0.30`), identical episode schedule, and per-root serialization (`runs/so08_e5_diagnostic/so08_e5_tables_generated.md`):

| Candidate / Arm (`108201..108208`, Identical World) | `pre_b1c1` | `post_rev` | **`paired_rev`** | `no_shift` | `never_old` | `a2c2_pre` | `a2c2_post` | `2hop` | `ctx_min` | `w2_pre` | `w2_rev` | **`w2_paired`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `COMPOSING_GRAPH_MEMORY` | `+0.9982` | `+0.9690` | **`1.000`** | `+1.0122` | `+0.9690` | `+0.4295` | `+0.4295` | `+0.4485` | `+0.3809` | `+1.0010` | `+0.9718` | **`1.000`** |
| `ADAPTIVE_LINEAR_W2` *(matched online W2 updates)* | `+1.0006` | `+0.8942` | **`1.000`** | `+1.0104` | `+0.9690` | `-0.2370` | `-0.2392` | `-0.1036` | `+0.1599` | `+1.0051` | `+0.9039` | **`1.000`** |
| `RECENCY_PROTOTYPE_ONLY` *(pure EMA recency)* | `+0.6476` | `+0.9204` | `1.000` | `+1.0136` | `+0.9645` | `+0.2292` | **`-0.9323`** | `-0.2750` | `-0.2292` | `+0.5399` | `+0.9175` | `1.000` |
| `GATED_RECURRENT` *(`frozen_weights_w2 = true`)* | `+0.9986` | `+0.9155` | `1.000` | `+0.9991` | `+0.9804` | `+0.9668` | `+0.8231` | `+0.9926` | `+0.9633` | `+0.0090` | `-0.0090` | `0.000` |
| **`SO08_FluidField` CMA-ES (`intact`)** | **`+0.0511`** | **`+0.2546`** | **`0.875`** *(7/8)* | **`+0.2734`** | `+0.2747` | `-0.0357` | `-0.0269` | `-0.1582` | `-0.1294` | **`+0.0425`** | **`+0.1790`** | **`0.750`** *(6/8)* |
| `SO08_FluidField` CMA-ES (`no_proto`) | `+0.0357` | `+0.2128` | `0.625` *(5/8)* | `+0.1820` | `+0.1445` | `+0.0410` | `-0.0895` | `-0.1572` | `-0.1270` | `+0.0615` | `+0.1158` | `0.625` *(5/8)* |
| **`SO08_FluidField` CMA-ES (`readout_only`)** | `+0.0172` | **`-0.0310`** | **`0.125`** *(1/8)* | `+0.0375` | `-0.0391` | `-0.0405` | `-0.0353` | `-0.0959` | `-0.0440` | `+0.0198` | `-0.0026` | `0.375` *(3/8)* |
| `SO08_FluidField` Native Default (`intact`) | `+0.0927` | `-0.1041` | `0.125` *(1/8)* | `+0.1416` | `+0.1315` | `+0.0030` | `-0.0449` | `-0.0932` | `-0.0702` | `+0.0798` | `-0.0106` | `0.125` *(1/8)* |
| `SO08_HeteroRecurrent` CMA-ES (`intact`) | `-0.0145` | `+0.0191` | `0.000` *(0/8)* | `-0.0135` | `-0.0385` | `-0.0877` | `-0.0882` | `-0.0452` | `-0.0608` | `-0.0417` | `+0.0434` | `0.000` *(0/8)* |

**Key E5 Mechanistic Takeaways (No Spin):**
1. **Genuine Paired Preference Reversal Exists & Depends on Combined Plasticity (`W, R, U`):** On the common serialized world, `SO08_FluidField` (`fluid_cmaes_clip_theta.json`) reverses an established `B1->C1` preference (`+0.0511`) to `B1->C1_NEW` (`+0.2546`) in **`7/8` roots (`0.875`)** and maintains `+0.2734` in `NO_SHIFT`, and transfers to orthogonalized unseen World 2 (`6/8`, `0.750`) — beating native default (`1/8`) and `SO08_HeteroRecurrent` (`0/8`) on identical inputs. The `READOUT_ONLY_ABLATION` arm (which freezes `W`, `R`, and `U` plasticity jointly while keeping `C_proto` drift active) collapses reversal to **`1/8` (`post=-0.0310`)**, showing that reversal requires this combined internal plasticity rather than prototype readout drift alone (attributed to the combined `W+R+U` intervention, not solely recurrent `W`).
2. **Radial Prototypes Reduce Untouched-Association Interference:** Removing prototypes (`no_proto`) degrades `a2c2` by `-0.1305` (`+0.0410 -> -0.0895`), whereas `intact` keeps `a2c2` flat (`+0.0088`), though `a2c2_pre` was not positively established (`-0.0357`). By contrast, `RECENCY_PROTOTYPE_ONLY` destroys untouched `A2->C2` (`+0.2292 -> -0.9323`, delta `-1.1615`).
3. **Strong Baselines Still Win by Magnitude:** Both `COMPOSING_GRAPH_MEMORY` and `ADAPTIVE_LINEAR_W2` achieve `1.000` reversal in W1 and W2, and `SO08_FluidField` still fails 2-hop (`-0.158`) and dual-context (`-0.129`) composition.

### 2.2 Accurate Live Asynchronous Measurement (`108201..108204 -> 108205..108208`)

- **Exact Before/After `model.generate()` Tick Counter (`live_audit_fluid_cmaes_e5.json`, `ckpt_sha256=556af850...`):**
  - **`mean_ticks_during_gen = 4.20`** (min `2`, max `8`), `mean_queue_delay_ticks = 0.75` (min `0`, max `1`), `mean_gen_wall_ms = 134.62 ms`, `bg_tick_success_count = 106`, **`bg_tick_errors = 0`** (fail-closed; no silent break).
- **Diagnostic Forced Readout vs State-Sensitive Gate (`FORCED_READOUT` vs `GATED_LIVE_ASYNC`, matched cue-only training & same-state dual-context schedule):**
  - `GATED_LIVE_ASYNC` & `FORCED_READOUT`: `overall_exact_acc = 0.5625`, **`alert_exact_acc = 0.3750`** (`alert_c_acc = 0.6250`, `alert_p_acc = 0.4375`, `same_cue_b1_pre_vs_post_flip_rate = 0.75`) — clearly beating `DECODER_ONLY (0.000)` and `SHUFFLED_STATE (0.000)`.
  - **Honest Limits:** Removing `"Rest"` suppression produced `4/16` quiet false alarms (`quiet_abst = 0.750`); `FACTORED_LINEAR` (`overall = 0.7188`, `alert = 0.4375`, `quiet = 1.000`) still outperforms L22 Qwen; `same_cue_b1_exact_c1_to_c1new_rate = 0.0` and `same_cue_x_ctxA_vs_ctxB_flip_rate = 0.0`. Note: the E5 live diagnostic uses the frozen E4 `build/so08_e4_fluid_field --mode live_server` world constructor (NOT the E5 `common_world.json` serialized world), and that frozen binary does not echo `used_clip`, while `so08_e5_live_audit.py` fail-closed verified `clip_bin_sha256` before launch.

---

## 3. Reconciled Epoch 4 (`e67ef356`, `108101..108108`) & Epoch 1–3 (`ac66a397`, `108001..108008`) Scope Corrections

Per PI Review `#7505324054` §§2–5 (preserving ALL frozen raw files untouched):
1. **E4 `disc_rev` is *Positive Post-Shift Target Discrimination*, NOT Consolidated Revision:** In E4 `fluid_clip_cmaes.json`, `pre_shift_b1c1_disc = -0.0100`, `disc_rev = +0.2433`, `disc_ret = -0.0630` (W2 persistent `pre = +0.0005`, `ret = -0.0603`). Genuine paired pre/post preference reversal is instead established by E5 (`0.875` W1, `0.750` W2).
2. **E4 Predeclared H4.3 Separation Failure:** E4 `FluidField` `max_world1_world2_cosine = 0.5416` exceeded the predeclared `<= 0.30` threshold (disjoint source classes, not orthogonal subspaces); E5 fixed this via Gram-Schmidt orthogonalization (`0.041–0.061 <= 0.30`).
3. **E4 Cross-Model Results Are Nonmatched References:** E4 `FluidField`, `HeteroRecurrent`, and `so08_e4_baselines.py` used different exemplar blends, role counts (`12` vs `11`), and schedules, and `GATED_RECURRENT` had frozen W2 weights while `FluidField` updated online in W2. E4 cross-model comparisons are nonmatched references only (no ranking by magnitude); E5 provides the matched common-world comparison.
4. **E4 SPSA & Parameter Reversion Scope:** E4 `spsa_pbt` invoked fresh `eval_suite` calls without checkpoint/fork — it is **SPSA parameter search**, not persistent PBT (E1–E3 SPSA-PBT was genuine disk-forked lineage optimization). E4 `fluid_param_ablation_cmaes.json` reverted evolved parameters toward **search reference defaults** (`ALL_DEFAULT = +0.0769`), which differ from native `FluidTheta`; deltas (`-0.2508`, `-0.1566`, `-0.0798`) report composite drops under that configuration, not universal mechanism necessity.
5. **E4 Structural Ablations & Shared-Unit Metrics:** `NO_FEEDBACK_M`, `GLOBAL_MOD_MATCHED`, `HARD_PARTITION`, `FIXED_PROTO`, and `NO_PROTO` are composite interventions at fixed evolved `theta` (not matched-optimized competitors). `shared_m_swap_flip` (`0.022603`) is L2 output perturbation from clamping one top shared unit post-step, and `shared_vs_nonshared_ablation_delta` (`0.022391`) is an un-matched entropy lesion drop difference — reported strictly as those exact metrics.
6. **E4 Audit Limitations (Explicitly Recorded):** E4 `FluidField` `eval_suite`/`eval_withdrawal` and `HeteroRecurrent` `eval_suite` serialized pooled means only (no `roots` or `per_root` arrays), E4 `FluidField` omitted `used_clip`, E4 `idle_sw` was architectural (never runtime-incremented), E4 `is_finite` checked end-state `a,z,e,m` only, and E4 `225.2` live ticks included scripted phase + queue delay. **E5 resolves all of these on fresh `108201..108208`**, while E4 files remain preserved untouched and labeled pooled-only / artifact-level audited.
7. **E1–E3 (`ac66a397`, `108001..108008`) Preserved Scope:** Structured-ensemble (`set_ens`) developmental rule-growth laboratory (7 lineages, 4 convergent laws, `0.0` selected-state CPU resume diff, `0` CUDA sanitizer errors, `N=256 -> 16k` `compute_cont_f1=0.6126`, `4/4` forked SPSA-PBT wins, honest nulls on gradual homotopy and surrogate TSCL vs shuffled).

---

## 4. Fleet Hygiene & Closeout Verification

- **Verified Finish:** `20:10:55 PST` (E5 heavy finish), reconciled & pushed well before the original `21:56:00 PST` cutoff (**`$0.00`** cloud spend).
- **Hygiene:** `0` bytes diff on all frozen SO-01..SO-07, E1–E3 (`runs/so08_holdout/`), and E4 (`runs/so08_e4_holdout/`) artifacts; `0` files `> 1 MiB` under `runs/`; all 3 node leases `FREE`; Gamian GPU `0 MiB / 0%`; `0` orphan processes; PR `#61` body updated; **NOT merged**.

**Closeout Status:** **`READY TO MERGE`**
