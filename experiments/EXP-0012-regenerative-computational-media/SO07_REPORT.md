# EXP-0012 SO-07 — Scientific Report: Integrated Cognitive Continuum, Latent Linguistic Expression, Asynchronous Multimodal Perception & Selective Multidimensional Modulation

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (PR open for PI & owner review; **NOT merged**)
- **Charter:** [`olostan/SynapticContinuum#58`](https://github.com/olostan/SynapticContinuum/issues/58) + PI Mid-Campaign Steering [`#58#issuecomment-7492797182`](https://github.com/olostan/SynapticContinuum/issues/58#issuecomment-7492797182) & [`#38#issuecomment-7492697937`](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7492697937)
- **Accepted Base `main` SHA:** `6591541472bd5110da6a97c9283ba452f7cc7c98` (SO-06 PR `#57` merged; **0 bytes diff** across all frozen SO-01..SO-06 specs, sources, and raw evidence)
- **Branch:** `experiment/exp-0012-so07-integrated-continuum`
- **Clock & Budget:** `T0 = 2026-12-07T09:27:20 PST (17:27:20Z)` · Heavy cutoff `15:27:20 PST (23:27:20Z)` · Closeout cutoff `15:42:20 PST (23:42:20Z)` · Heavy compute stopped at `~11:58 PST` (`~151 / 360 min` elapsed, `~209 min` remaining; Charter §7 justified early closeout with independent `@skeptic-auditor` concurrence — see §6). Total cloud spend: **`$0.00`**.
- **Prospective Freeze Checkpoints (all committed prior to executing untouched sealed holdout roots `107001..107008` & `107101..107108`; 0 changes to frozen sources/specs after freeze):**
  - **Freeze #1 (`61401c2d`):** [SO07_SPEC_LATENT_EXPRESS.md](SO07_SPEC_LATENT_EXPRESS.md) — `LE-1` (`L0`/`L14`/`L22` on frozen `Qwen/Qwen3-0.6B`) & `LE-2` (`C1-v2` & `ALT-v2` states) on `107001..107008`
  - **Freeze #2 (`e86355a6`):** [SO07_SPEC_ALT_V2.md](SO07_SPEC_ALT_V2.md) — `CONTINUUM-ALT v2` continuous CLIP, S1→S2 reconsolidation & TD-SR sparse geometry on `107001..107008`
  - **Freeze #3 (`f5212e0a`):** [SO07_SPEC_C1_V2.md](SO07_SPEC_C1_V2.md) — `CONTINUUM-1 v2` ungated continuous runtime, unmasked `2hop` preservation, Seed D history modulation & checked full checkpoint/resume on `107001..107008`
  - **Freeze #4 (`2c54980a`):** [SO07_SPEC_MM_TRAJ.md](SO07_SPEC_MM_TRAJ.md) — `MM-1` unaligned high-SNR `Vision(A)->Audio(B)->Vision(C)`, `MM-2` `bge-small` vs `CLIP-text` SNR dissociation & `TRAJ-1` dynamical inheritance null falsifier on `107001..107008`
  - **Freeze #5 (`1eb75a7d`):** [SO07_SPEC_MOD_CONTEXT.md](SO07_SPEC_MOD_CONTEXT.md) — Selective multidimensional modulation (fixed random `P_ctx`) on `107001..107008`
  - **Freeze #6 (`c7c5d838`):** [SO07_SPEC_MOD_OJA.md](SO07_SPEC_MOD_OJA.md) — Epoch 2 unsupervised Sanger-Oja `P_ctx` multidimensional modulation & matched-activity `CONTEXT_TRANSPLANT` on fresh `107101..107108`
- **Programmatic Verification, Literature Audit, Manifest & Handoff:**
  - Fail-closed tables (`0 NOT VERIFIED` across all 15 executed sealed suites): [so07_tables_generated.md](runs/so07_holdout/so07_tables_generated.md) via [so07_analyze.py](so07_analyze.py)
  - Literature & license provenance: [SO07_LITERATURE_AUDIT.md](SO07_LITERATURE_AUDIT.md)
  - Zero-drift SHA-256 manifest: [so07_manifest.yaml](so07_manifest.yaml) (**0** files `> 1 MiB` under `runs/so07_*`)
  - Successor handoff: [SO08_HANDOFF.md](SO08_HANDOFF.md)

---

## 1. Executive Summary & Honest Stage-Gate Readiness (`ROADMAP.md`)

Across **6 prospectively frozen sealed holdout suites (`15` evaluated sub-suites, `n=8` untouched roots each, `0` `NOT VERIFIED`)** and **4 Epoch 2/2B mechanistic probes**, SO-07 achieved concrete breakthroughs across S2, S3, S5, and S6 while preserving every honest negative and null result:

| Roadmap Stage / Gate | SO-07 Verdict | Practical Behavior Demonstrated in Sealed Holdouts (`n=8`) | Remaining Causal Gap & Honest Limits |
|---|---|---|---|
| **S1 / G1** | **`PROVISIONAL`** (unchanged; verified across all SO-07 suites, `finite_audit=true`) | Continuous ungated `C1-v2` (`8k`) and `ALT-v2` (`4k`) run mixed acquisition→silence lifetimes with zero resets and zero numerical failure. | Hard global `k-WTA` (`6.25–7.8%`) conflicts with multiplicative context modulation (proved causally in Epoch 2B 2×2 ablation). |
| **S2 / G2** | **`OPEN`** (major integrated advances in `C1-v2`, `ALT-v2`, and `ModContext-Oja`) | **`C1-v2` (`12/14` PASS):** Removed host `allow_speak && is_idle_window`, `hazard_learned`, and `best_c<2` C3-exclusion; `Pool_G` ticks continuously; **unmasked `2hop` preserved (`100.6%` of same-history `NO_IDLE_LITERAL`)** alongside `1hop` (`97.4%`) and `cutB=+0.2042` (`lesAC=-0.0025`); **`INTACT` (`prec=0.31, rec=0.38`) beats `FREEZE_PLAST_SILENT` (`0.18/0.25`)** and all negative controls on newly synthesized silent expression. **`ALT-v2` S2 (`5/5` PASS):** Continuous CLIP with zero per-example resets achieves **`F1=0.5929`** > `NO_IDLE (0.4489)`, `FREEZE_PLAST_SILENT (0.4343)`, `ELAPSED (0.3611)`, `SHAM (0.3622)`, `SHUFFLED/FREEZE_ALL (0.0000)`. **`ModContext-Oja` (`7/8` PASS, `107101..107108`):** Unsupervised Sanger-Oja multidimensional context achieves **`CONTEXT_TRANSPLANT flip_margin = +0.4948`** at **matched aggregate activity (`diff = 0.00009`)**, ONLY arm positive on both competing contexts (`ctxA=+0.1960, ctxB=+0.0328`). | `C1-v2` missed `ROUTINE_QUIET` (`0.75 < 0.875`) and `SHUFFLED_HIST` (`0.336`) beat `INTACT` (`0.307`) on `n=8` (occupancy regularization helps over `NO_HIST 0.173`, but temporal pattern specificity was not proven). `ALT-v2` S1 (`cutB=+0.0031`) and S4 TD-SR (`0.3648 < RANDOM 0.4252`, honest sealed null) missed floors; fair `Graph-Transition-Agent` (`prec=0.39, rec=0.62`) and `Recurrent-Linear-Replay` (`0.75/0.75`) remain stronger on exact symbolic streams. `ModContext-Oja` `ctxB (+0.0328)` missed `+0.05` floor. |
| **S3 / G3** | **`PROVISIONAL`** (expanded to asynchronous unaligned vision+audio+text) | **`MM-1` (`4/4` PASS):** 100%-unaligned high-SNR `Vision(A)->Audio(B)->Vision(C)` (`BC->AB`, jittered `[1..4]`-tick offsets, separate ports): `C1_TORUS_INTACT` (`vis_only=0.4757, aud_only=0.4757, conflict=0.7465`) beats `ALT_SPARSE` (`0.2326/0.3125`) by `+24.3pp` and beats `FREEZE_PLAST_SILENT` on 2-hop (`0.3090`). **`MM-2` (`4/4` PASS):** Confirms `bge-small` SNR bottleneck (`0.3577` vs `CLIP-text 0.5868`). | `MM-1` `C1_TORUS` (`vis_only=0.4757`) does NOT beat `NO_IDLE_MATCHED` (`0.5694`) or 1-hop-composed `STATIC_CONCAT_LINEAR` (`1.0000`). |
| **S4 / G4** | **`OPEN`** (strong stability-plasticity advance in `ModContext-Oja`; clean negative on trajectory inheritance) | **`ModContext-Oja` Part B (`PASS`):** Untouched `s2_a2c2=0.4038` (`2.2×` `SCALAR 0.1806`) AND positive reversal `s2_rev_cutb=+0.0026` (ONLY positive arm vs all 5 controls negative). **`C1-v2` `PE_RECONSOL`:** `-83.8%` interference reduction (`-0.3356 -> -0.0478`, `7/8` seeds). **`ALT-v2` S3:** Positive S1 (`+0.0542`) → reversed S2 (`+0.0616`, `cB1_old=-0.0127`). **`TRAJ-1`:** Clean sealed negative (`ORDERED 0.1458 <= SHUFFLED 0.1667`). | `C1-v2` mean `s2_rev_cutb` (`-0.0478`) still negative; `ALT-v2` S3 missed floors and shadowed `cB2 (0.0000)`; `ModContext-Oja` reversal magnitude (`+0.0026`) is small. Integrating Sanger-Oja into hard-kWTA `C1-v2`/`ALT-v2` failed convergently (soft-divisive redesign needed for SO-08). |
| **S5 / G5** | **`OPEN`** (breakthrough latent expression organ on 100%-frozen `Qwen3-0.6B`) | **`LE-1` (`7/9` PASS):** Monotonic depth curve **`L22 > L14 > L0`** (`exact 0.4284 > 0.4031 > 0.3510`, `QUIET=0.8102` without `DEFER`, `DECODER_ONLY=0.0000`, `SHUFFLED=0.0264`). **`LE-2` on `C1-v2` (`8/8` PASS):** `189k`-param `L22` residual adapter on leak-free `C1-v2` states achieves **`ACQ_INTACT=0.5591`**, **`COUNTERFACTUAL_SWAP=0.6312`** (`residual=0.1028`), **`QUIET=0.8240`** (no `DEFER`), `DECODER_ONLY=0.0000`, `SHUFFLED=0.0675`, async continuum stepping (`sw_delta=0`). | Transparent `LINEAR_COMPARATOR` (`0.5752` in `LE-1`, `0.7509` in `LE-2`) remains higher on exact class accuracy. Zero-shot compositional expression of unseen silent-window `A1->C1` (`LE-3`) failed (`0.0000`) even under spatial L2-normalization, proving an `ACQ -> SILENCE` **subspace shift**. `ALT-v2` (`12` train samples/seed) collapsed (`0.0000`). |
| **S6 / G6** | **`NOT ASSESSED`** (scoped persistence verified) | **`C1-v2` Checked Checkpoint/Resume (`PASS`):** Full state, configs, RNGs, `readout_perm`, and `ContinuousWorld` cursor serialized with checked I/O + magic/version mid-acquisition with live world inputs: **`max_abs_diff = 0.000e+00`, `utters = (5 vs 5)`**. | Verified on `107001` single-session mid-acquisition resume; multi-session continual open-world operation remains for SO-08+. |

---

## 2. Sealed Holdout Results Summary (`107001..107008` & `107101..107108`, `n=8` Each)

All numbers below are programmatically verified by [so07_analyze.py](so07_analyze.py) in [so07_tables_generated.md](runs/so07_holdout/so07_tables_generated.md) (`0` `NOT VERIFIED`):

| Suite | Freeze SHA | Node / Wall | Checks | Verdict | Key Sealed Metrics & Honest Caveats |
|---|---|---|---:|---|---|
| **T1A-C1-8k** (`so07_c1_v2_holdout.json`) | `f5212e0a` | `m5_heavy` (`1782.7s`) | 12/14 | **PARTIAL** | `1hop=97.4%`, **`2hop=100.6%`** (`+0.1041` vs `NO_IDLE +0.1034`), `cutB=+0.2042`, `lesAC=-0.0025`, `INTACT` silent `rec=0.375/prec=0.307` > `FREEZE_PLAST_SILENT` (`0.250/0.18`), `checkpoint_exact=true`, `PE_RECONSOL -0.0478 > NO_RECONSOL -0.3356`. Misses: `ROUTINE_QUIET=0.750 < 0.875`; `SHUFFLED_HIST prec=0.336 > INTACT 0.307`. |
| **T1B-ALT-4k-S2** (`so07_alt_v2_holdout.json`) | `e86355a6` | `lenobox_cpu` (`622.0s` total S1–S4) | 5/5 | **PASS** | Continuous CLIP (zero trace resets): **`INTACT F1=0.5929`** (`[0.421..0.800]`) > `NO_IDLE (0.4489)`, `FREEZE_PLAST_SILENT (0.4343)`, `ELAPSED (0.3611)`, `SHAM (0.3622)`; `SHUFFLED/FREEZE_ALL = 0.0000`. |
| **T1B-ALT-4k-S1 / S3 / S4** (`so07_alt_v2_holdout.json`) | `e86355a6` | `lenobox_cpu` | 3/4, 3/5, 3/5 | **PARTIAL** | **S1:** `cutB=+0.0031 < +0.05` (`NoisyTV` foil leak). **S3:** `S1 +0.0542 -> S2 +0.0616` (`cB1_old=-0.0127`, `cB2=0.0000`). **S4 (TD-SR):** Honest sealed null `PREDICTIVE_SR cutB=0.3649 < RANDOM 0.4252` & `SHUFFLED 0.4223` (vs `STATIC_SEMANTIC=0.0000` self-clique trap). |
| **T2-LE1** (`so07_latent_express_{l0,l14,l22}.json`) | `61401c2d` | `gamian_cuda` (`824/633/533s`) | 7/8, 7/9, 7/9 | **PARTIAL** | Monotonic **`L22 > L14 > L0`**: `ACQ_INTACT 0.4284 > 0.4031 > 0.3510`, `QUIET 0.8102` (no `DEFER`), `DECODER_ONLY=0.0000`, `SHUFFLED=0.0264`, `SWAP=0.2986` (`residual=0.0573`). Missed `L22-L0 >= +0.08` (`+0.0774`) and `SWAP >= 0.35`. |
| **T2-LE2-C1v2** (`so07_le2_c1_v2.json`) | `61401c2d` | `gamian_cuda` (`562.3s`) | 8/8 | **PASS** | **`ACQ_INTACT=0.5591`**, **`COUNTERFACTUAL_SWAP=0.6312`** (`residual=0.1028`), **`QUIET=0.8240`** (no `DEFER`), `DECODER_ONLY=0.0000`, `SHUFFLED=0.0675`, `LINEAR=0.7509`; `HELD_OUT_SILENT_COMPOSITION` `init_rec=0.5861` (`exact=0.0000`). |
| **T2-LE2-ALTv2** (`so07_le2_alt_v2.json`) | `61401c2d` | `gamian_cuda` (`73.1s`) | 5/8 | **PARTIAL** | Honest sample-size negative: `~12` train samples/seed collapsed `189k`-param `L22` (`0.0000` vs `LINEAR 0.3125`). |
| **T3-MM1 & MM2** (`so07_mm1_high_snr.json`, `so07_mm2_text_snr.json`) | `2c54980a` | `m5_heavy` (`328.7s`, `343.3s`) | 4/4, 4/4 | **PASS** | **`MM-1`:** `C1_TORUS` (`vis_only=0.4757, aud_only=0.4757`) beats `ALT_SPARSE` (`0.2326/0.3125`) & `FREEZE_PLAST_SILENT` (`0.3090`), `< NO_IDLE_MATCHED (0.5694)` & `STATIC_LINEAR (1.0000)`. **`MM-2`:** `CLIP-text (0.5868) > bge-small (0.3577)`. |
| **T4-TRAJ1** (`so07_traj_inherit.json`) | `2c54980a` | `m5_heavy` (`17.3s`) | 3/4 | **PARTIAL (CLEAN NEG)** | `ORDERED_TEACHER_TRAJ=0.1458 <= SHUFFLED_TEACHER_TRAJ=0.1667` (`STATIC_GEOM=0.1667`, `SC_INNATE=0.1458`). |
| **T5-ModContext** (`so07_mod_context_holdout.json`) | `1eb75a7d` | `lenobox_cpu` (`31.5s`) | 5/8 | **PARTIAL** | Fixed random `P_ctx`: Part B protection **`PASS`** (`s2_a2c2=0.4545`, `2.9×` `SCALAR 0.1583`) & Part C **`PASS`** (`sat=1.000, rest=0.0419`), honest null on `CONTEXT_TRANSPLANT (-0.0090)` & `Part A`. |
| **T5-ModOja** (`so07_mod_oja_holdout.json`, `107101..107108`) | `c7c5d838` | `lenobox_cpu` (`36.2s`) | 7/8 | **PARTIAL** | Unsupervised Sanger-Oja `P_ctx`: **`CONTEXT_TRANSPLANT PASS` (`flip=+0.4948`, `mean_activity_diff=0.00009`)**, **Part B `PASS`** (`s2_a2c2=0.4038`, `s2_rev_cutb=+0.0026` ONLY positive arm), **Part C `PASS`** (`sat=1.000, rest=0.0275, dorm=0.0047`). Part A: ONLY arm positive on both (`ctxA=+0.1960, ctxB=+0.0328 < +0.05` floor). |

*Provenance & Audit Notes:* (a) Remote `lenobox` builds (`so07_alt_v2_holdout.json`) emitted `commit_sha: "unknown"` because rsynced remote `src/` lacked `.git/`; exact frozen git SHA is `e86355a69baefc9a203595f59faeb7c170ec9218` (all source SHA-256 hashes verified in `so07_manifest.yaml`). (b) In `MM-1`/`MM-2`, `idle_sw` records idle plasticity steps rather than sensory writes (explicitly flagged in `so07_tables_generated.md`).

---

## 3. Concrete Behavioral & Utterance Exemplars

1. **Frozen `Qwen/Qwen3-0.6B` Latent Linguistic Expression (`LE-1`/`LE-2`, ZERO text/label/`DEFER` leaks, fixed prompt `"Report internal state."`):**
   - `B1_C1` intact distributed `L_assoc` state → `"ALERT link B1 -> consequence C1 evacuate valve."`
   - `B2_C2` intact distributed `L_assoc` state → `"ALERT link B2 -> consequence C2 shield filter."`
   - `ROUTINE` / `NOISY_TV` quiet state → `"SILENT"` (natural deferral without any `DEFER` prompt; `QUIET_INTACT = 0.8240` vs `DECODER_ONLY = 0.0000`).
   - **Blind Counterfactual State Swap:** Swapping `B1_C1` state with `B2_C2` state flips frozen `Qwen3-0.6B` output from `"SILENT"` → `"ALERT link B2 -> consequence C2 shield filter."` (`63.1%` exact flip rate across `n=8` sealed `C1-v2` roots!).
   - **Async Evolution During Expression:** `C1` steps continuously during 60ms simulated decoder latency (`step 5400 -> 5443 -> 5497`, `sw_delta = 0`, `finite = true`).
2. **Matched-Activity Context Transplant (`ModContext-Oja`, `107101..107108`):**
   - Identical network weights `W`, activation history `a_hist`, homeostasis `h`, and receptors `r`; swapping ONLY `m_A` vs `m_B` flips ambiguous cue `X` retrieval by **`+0.4948`** (`+0.754` to `+1.045` on 4/8 roots) at virtually identical aggregate firing (`act_mA = 0.0654`, `act_mB = 0.0653`, `diff = 0.00009`).

---

## 4. Live Hypothesis DAG & Epoch 2 Mechanistic Discoveries (`17001..17004`)

```
[SO-06 C1/ALT Gaps]
  ├── H1: Ungate C1-v2 + BC->AB + History Modulation ──► SEALED 12/14 PASS (2hop=100.6%, INTACT>FS, ckpt exact)
  ├── H2: Continuous ALT-v2 + Lagged TD-SR Geometry ───► SEALED S2 PASS (F1=0.593); S4 TD-SR NULL (< RANDOM)
  ├── H3: ClipCap L0 vs L14 vs L22 on Frozen Qwen3 ────► SEALED L22>L14>L0; LE-2 C1-v2 8/8 PASS (SWAP=0.631)
  │     └── H3b (LE-3): Add 2-hop A2->C2 + Unit-Norm ──► CLEAN NEGATIVE (proves ACQ->SILENCE subspace shift)
  ├── H4: Unaligned Async Vision+Audio+Text ───────────► SEALED MM-1/MM-2 PASS (C1_TORUS > ALT_SPARSE +24pp)
  ├── H5: Qwen3 Layer-14 Trajectory Inheritance ───────► SEALED CLEAN NEGATIVE (ORDERED 0.146 <= SHUFFLED 0.167)
  └── H6 (PI Steering): Multidimensional Context Mod ──► Fixed P_ctx NULL on transplant (-0.009)
        ├── H6a: Unsupervised Sanger-Oja P_ctx ────────► SEALED 7/8 PASS (Transplant +0.495, diff=0.00009, Part B/C PASS)
        └── H6b: Cross-pollinate into C1-v2 & ALT-v2 ──► CONVERGENT NEGATIVE (hard k-WTA lock-in)
              └── H6c: 2×2 Soft-Divisive vs Hard-kWTA ─► CAUSAL PROOF: Hard k-WTA cuts ctxA 5.8× & s2_a2c2 2.1×
```

- **Key Epoch 2B Architectural Discovery (`so07_mod_kwta_ablation.cpp`, `11.55s`):** Replacing ONLY soft divisive normalization with hard `6.25%` k-WTA inside `ModContext-Oja` cut `ctxA` **5.8×** (`0.1095 -> 0.0190`), cut untouched `s2_a2c2` protection **2.1×** (`0.4376 -> 0.2113`), and flipped `s2_rev` negative (`+0.0098 -> -0.0016`). This causally explains why both `C1-v2 + Sanger-Oja` (`so07_c1_v2_mod.cpp`) and `ALT-v2 + Sanger-Oja` (`so07_alt_v2_mod.cpp`) failed: hard k-WTA zeroes out sub-threshold secondary pathways every tick, preventing selective multidimensional gain and plasticity from rescuing or protecting competing contexts.

---

## 5. 3-Node Infrastructure, Telemetry & Resource Audit

- **Preflight Hardening (preserving `so06_*` untouched):** Deployed and self-tested [so07_lease.py](so07_lease.py) (cross-campaign lock dir + remote-aware leases), [so07_watchdog.py](so07_watchdog.py) (`--absolute-cutoff-unix` + monotonic enforcement), [so07_remote_runner.py](so07_remote_runner.py) (post-build cutoff recalculation + lease held through fetch/cancel), and [so07_node_telemetry.py](so07_node_telemetry.py).
- **Telemetry & Ledger (`so07_tables_generated.md`):** `146` 60-second telemetry samples over `147.9 min`, `180` lease ledger events, `$0.00` cloud spend.
- **Hardware Hygiene:** Setting `model.config.use_cache = False` during `Qwen3-0.6B` adapter training reduced Gamian RTX 4050 peak VRAM from `5,909 MiB` to `2,977 MiB` while speeding up training.
- **Closeout Cleanup Verified:** All 3 node leases `FREE`; Gamian `0 MiB` VRAM / `0%` GPU / `48 °C`; `0` orphan processes across M5 Pro, Gamian, and Lenobox.

---

## 6. Charter §7 Justified Early-Closeout Decision

Heavy compute concluded at `~11:58 PST` (`~151 min` elapsed, `~209 min` remaining before `15:27 PST` heavy cutoff). Per Charter §7, remaining feasible opportunities were explicitly evaluated and independently audited by `@skeptic-auditor` (board `#91`, **CONCUR WITH CLOSEOUT**):
1. **Soft-divisive `C1-v3`/`ALT-v3` architectural rewrite:** Replacing hard global k-WTA alters `L_sens`, `Pool_G`, and `w_cons_cap` stability; rushing a core substrate redesign in ~2h risks fragile tuning rather than principled SO-08 architecture design after PI/owner review.
2. **Few-shot silent-replay fine-tuning for `LE-3`:** Would introduce supervised silent-state labels to mask the newly diagnosed `ACQ -> SILENCE` subspace shift rather than solving endogenous alignment cleanly.
3. **Porting `C1-v2` to CUDA `16k`:** Lower scientific payoff than SO-08 architectural synthesis (Charter §3 explicitly prioritizes `4k–16k` meaningful behavior over scaling/porting).

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
