# EXP-0012 SO-07 — Scientific Report: Integrated Cognitive Continuum, Latent Linguistic Expression, Asynchronous Multimodal Perception & Foundational Multidimensional Modulation

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (PR `#59` updated with Epoch 3 & complete PI Review `#7495244221` reconciliation; **NOT merged**)
- **Charter & Steering:** [`olostan/SynapticContinuum#58`](https://github.com/olostan/SynapticContinuum/issues/58), PI Mid-Campaign Steering [`#58#issuecomment-7492797182`](https://github.com/olostan/SynapticContinuum/issues/58#issuecomment-7492797182) & [`#38#issuecomment-7492697937`](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7492697937), PI Review [`#59#issuecomment-7495244221`](https://github.com/olostan/SynapticContinuum/pull/59#issuecomment-7495244221) + Owner Epoch 3 Continuation within original deadline.
- **Accepted Base `main` SHA:** `6591541472bd5110da6a97c9283ba452f7cc7c98` (SO-06 PR `#57` merged; **0 bytes diff** across all frozen SO-01..SO-06 specs, sources, and raw evidence)
- **Branch / PR:** `experiment/exp-0012-so07-integrated-continuum` / PR `#59` (**NOT merged**)
- **Clock & Budget:** `T0 = 2026-12-07T09:27:20 PST (17:27:20Z)` · Heavy cutoff `15:27:20 PST (23:27:20Z)` · Closeout cutoff `15:42:20 PST (23:42:20Z)` · Final heavy job completed at `15:05 PST` (`~338 / 360 min` elapsed, zero deadline overruns). Total cloud spend: **`$0.00`**.
- **Prospective Freeze Checkpoints (all committed prior to executing untouched sealed holdout roots `107001..107008`, `107101..107108`, `107301..107308`; 0 changes to frozen sources/specs after freeze):**
  - **Freeze #1 (`61401c2d`):** [SO07_SPEC_LATENT_EXPRESS.md](SO07_SPEC_LATENT_EXPRESS.md) — `LE-1` (`L0`/`L14`/`L22` on frozen `Qwen/Qwen3-0.6B`) & `LE-2` (`C1-v2`/`ALT-v2`) on `107001..107008`
  - **Freeze #2 (`e86355a6`):** [SO07_SPEC_ALT_V2.md](SO07_SPEC_ALT_V2.md) — `CONTINUUM-ALT v2` Suites 1–4 on `107001..107008`
  - **Freeze #3 (`f5212e0a`):** [SO07_SPEC_C1_V2.md](SO07_SPEC_C1_V2.md) — `CONTINUUM-1 v2` ungated continuous runtime, `2hop` preservation, Seed D history & checked checkpoint/resume on `107001..107008`
  - **Freeze #4 (`2c54980a`):** [SO07_SPEC_MM_TRAJ.md](SO07_SPEC_MM_TRAJ.md) — `MM-1`, `MM-2` & `TRAJ-1` on `107001..107008`
  - **Freeze #5 (`1eb75a7d`):** [SO07_SPEC_MOD_CONTEXT.md](SO07_SPEC_MOD_CONTEXT.md) — Multidimensional modulation (fixed random `P_ctx`) on `107001..107008`
  - **Freeze #6 (`c7c5d838`):** [SO07_SPEC_MOD_OJA.md](SO07_SPEC_MOD_OJA.md) — Unsupervised Sanger-Oja `P_ctx` multidimensional modulation on `107101..107108`
  - **Freeze #7 (`d6a3d943`):** [SO07_SPEC_E3_COMP_MOD.md](SO07_SPEC_E3_COMP_MOD.md) — Paired-fork 4-law competition factorial (`SOFT_DIVISIVE`, `LOCAL_COLUMN_SOFTMAX`, `LEAKY_SOFT_KWTA`, exact-K `HARD_GLOBAL_KWTA`), natural vs matched `CONTEXT_TRANSPLANT` & `P_ctx × receptor` synergy on `107301..107308`
  - **Freeze #8 (`ccb777d6`):** [SO07_SPEC_E3_MOD_CONTINUUM.md](SO07_SPEC_E3_MOD_CONTINUUM.md) — Foundational `ModContinuum` (`64×64` micro-column divisive normalization + Sanger-Oja `m(t)`) on `107301..107308`
  - **Freeze #9 (`967efcee`):** [SO07_SPEC_E3_SILENT_EXPRESS.md](SO07_SPEC_E3_SILENT_EXPRESS.md) — 4-hypothesis silent articulation lab (`H-Rep`, `H-Bridge`, `H-Interface`, `H-Education`) + fixed-label `ALT-v2` on `107301..107308`
- **Verification, PI Reconciliation, Literature & Handoff:**
  - Hardened fail-closed tables (PI §5 compliant: exact root-ID checks, `PROVENANCE_GAP` for `commit_sha=unknown`, no silent skips): [so07_tables_generated.md](runs/so07_holdout/so07_tables_generated.md) via [so07_analyze.py](so07_analyze.py)
  - Complete PI Review `#7495244221` reconciliation matrix: [SO07_PI_RECONCILIATION.md](SO07_PI_RECONCILIATION.md)
  - Literature & license provenance: [SO07_LITERATURE_AUDIT.md](SO07_LITERATURE_AUDIT.md)
  - Zero-drift SHA-256 manifest: [so07_manifest.yaml](so07_manifest.yaml) (**0** files `> 1 MiB` under `runs/so07_*`)
  - Successor handoff: [SO08_HANDOFF.md](SO08_HANDOFF.md)

---

## 1. Executive Summary & Honest Stage-Gate Readiness (`ROADMAP.md`)

Across **9 prospectively frozen sealed holdout suites (`n=8` untouched roots each)** and **5 mechanistic discovery probes** spanning Epochs 1–3, SO-07 achieved substantial scoped advances across S2, S3, S5, and S6, reconciled every PI `#7495244221` audit finding without altering frozen artifacts, and resolved the two core Epoch 3 questions with clean paired-fork and representational evidence:

| Roadmap Stage / Gate | SO-07 Verdict | Practical Behavior Demonstrated (Scoped Sealed `n=8` Evidence) | Remaining Causal Gap & PI-Reconciled Limits |
|---|---|---|---|
| **S1 / G1** | **`PROVISIONAL`** | Continuous ungated `C1-v2` (`8k`), `ALT-v2` (`4k`), and `ModContinuum` (`4k`) run mixed acquisition→silence lifetimes with zero numerical failure. | Competition law matters: paired-fork `E3-CompMod` proves `SOFT_DIVISIVE > LEAKY_SOFT_KWTA > HARD_GLOBAL_KWTA` at matched training activity (`0.0229–0.0244`). |
| **S2 / G2** | **`OPEN`** (strong integrated partial across 3 retained candidates) | **`E3-CompMod` (`PASS` `5/5`, `0 PROVENANCE_GAP`, `107301..107308`):** Paired forks (identical initial graph/weights/RNG, matched `mean_train_act`, exact `kept<=256`) confirm **`SOFT_DIVISIVE` NATURAL (unrescaled) `CONTEXT_TRANSPLANT = +0.3750` (`6/8` both signs correct)** vs matched `+0.4061` (`6/8`), refuting external-rescaling artifacts; proves **`4–5×` `P_ctx × receptor` synergy** (`s2_a2c2=0.3519` vs `0.0711`/`0.0930`); `LEAKY_SOFT_KWTA` beats `HARD_GLOBAL_KWTA` on all metrics; `LOCAL_COLUMN_SOFTMAX` achieves `5/8` jointly positive cued retrieval. **`C1-v2` (`PARTIAL` `12/14`):** Removed `allow_speak && is_idle_window`, `hazard_learned`, `best_c<2`; unmasked `2hop` preserved (`+0.1041` vs `NO_IDLE +0.1034`, within new test), `cutB=+0.2042`, `lesAC=-0.0025`, root-hit `0.375` vs `FREEZE_PLAST_SILENT 0.250`. **`ALT-v2` S2 (`NUMERIC_PASS / PROVENANCE_GAP`):** Continuous CLIP with zero live resets between held-out A cues achieves `F1=0.5929` > controls. | `C1-v2` still uses fixed acquisition→forced silence, ignores `Pool_G` choice during silence, equates `event_recall` to `root_hit` (`3/8` vs `2/8` silent-freeze is promising, not conclusive proof of new silent learning), missed `ROUTINE_QUIET` (`0.75 < 0.875`), and `SHUFFLED_HIST (0.336) > INTACT (0.307)`. `ALT-v2` S2 uses `1.35` vs `0.85` hazard sensory gain and counts any emission on cued blocks; S4 TD-SR null (`0.3649 < RANDOM 0.4252`). `E3-ModContinuum` (`107301..107308`) was an honest negative (`cutB=-0.0437`, `flip=-0.0004`): rapid `Pool_G` CLIP-ZCA port switching washes out slow `m(t)` separation in `64×64` micro-columns. Fair baselines (`GTA`, `Recurrent-Linear`) remain stronger on pure cueing. |
| **S3 / G3** | **`PROVISIONAL`** (scoped perceptual bridge) | **`MM-1`/`MM-2` (`NUMERIC_PASS / PROVENANCE_GAP`):** Unaligned `CLIP-image` + deterministic synthesized log-mel acoustic frames (`BC->AB`, jittered offsets): `C1_TORUS` (`0.4757`) beats `ALT_SPARSE` (`0.2326`) & `FREEZE_PLAST_SILENT` (`0.3090`); `CLIP-text (0.5868) > bge-small (0.3577)`. | Not a single simultaneous 3-modality persistent lifetime or pretrained audio encoder; `MM-1` trails `NO_IDLE_MATCHED (0.5694)` & composed `STATIC_CONCAT_LINEAR (1.0000)`; `idle_sw` in `MM/TRAJ` counts plasticity steps, not sensory writes. |
| **S4 / G4** | **`OPEN`** | **`E3-CompMod` & `ModContext-Oja`:** Untouched `s2_a2c2=0.3519–0.4038` (`2.2–4.5×` scalar/ablated controls) with `P_ctx × receptor` synergy. **`C1-v2` `PE_RECONSOL`:** `-83.8%` interference reduction (`-0.3356 -> -0.0478`). **`TRAJ-1`:** Honest negative (`ORDERED 0.1458 <= SHUFFLED 0.1667`). | Consolidated reversal remains weak (`ModContext-Oja +0.0026`, `E3-CompMod -0.0008..-0.0040`, `C1-v2 -0.0478`, `E3-ModContinuum -0.0543`). |
| **S5 / G5** | **`OPEN`** (strong acquisition interface; silent articulation diagnosed) | **`LE-1` (`PARTIAL`):** Selected-depth `L22 (0.4284) > L14 (0.4031) > L0 (0.3510)` on 100%-frozen `Qwen3-0.6B`, `QUIET=0.8102` (no `DEFER`), `DECODER_ONLY=0.0000`. **`LE-2` on `C1-v2` (`NUMERIC_PASS / PROVENANCE_GAP`, actual `adapter_params=130,688`, `feat_dim=136`, `L22`):** `ACQ_INTACT=0.5591`, donor-target swap `0.6312` (`orig=0.1028`), `QUIET=0.8240`. **`E3-SilentExpress` (`Freeze #9`, `967efcee`, `non_finite=0`):** Sealed `n=8` `H-Rep` proves silent `(pre, con)` IS linearly decodable within-regime (`C1-v2 exact=0.4468, zscore quiet=0.950`; `ModContinuum exact=0.4082`, `107307 exact=0.5625`), and fixed-label `ALT-v2` restores `FACTORED_LINEAR exact=0.4062` (vs `L22 0.0000` on 12 samples/seed). | Within-seed individualized adapter fit; `LINEAR_COMPARATOR (0.7509)` remains higher than `L22 (0.5591)`. `LE-2` converter was added post-Freeze #1 (exploratory provenance) and used hardcoded static audit booleans (`E3-SilentExpress` replaces these with real runtime `torch.isfinite`). Zero-shot `acq -> sil` & disjoint-family `A1->C1` transfer failed (`0.0000`) even for linear probes on sealed `n=8`, while discovery `H-Bridge` (`ZSCORE`/`CORAL`, zero silent labels) broke `0.0000` on 3/4 seeds (up to `0.5000` factored `SIL_Z`) and `H-Education` doubled `precursor_acc` (`0.143 -> 0.286`). |
| **S6 / G6** | **`NOT ASSESSED`** | **`C1-v2` & `ModContinuum` Checked Checkpoint/Resume:** Verified checked I/O + config + world cursor + RNG (`max_abs_diff=0.0` on tested arrays, utterance count & RNG/step on 1 root). | Not complete bytewise state/content proof or multi-session open-world autonomy. |

---

## 2. Epoch 3 Deep-Dive: Resolving the Two Fundamental Architectural Questions

### 2a. Hard Competition vs Foundational Multidimensional Modulation (`E3-CompMod` & `E3-ModContinuum`)
1. **Paired-Fork 4-Law Competition Factorial (`so07_e3_comp_mod_holdout.json`, Freeze `#7` `d6a3d943`, `107301..107308`, `n=8`, **`PASS` `5/5`**, `0 PROVENANCE_GAP`, `wall=46.38s`):**
   - Eliminated all Epoch 2 confounds: single `Medium base(seed)` copied across all 18 arms (zero `seed^arm`), matched `mean_train_act` (`SOFT_DIVISIVE=0.0229`, `LEAKY_SOFT_KWTA=0.0244`, `HARD_GLOBAL_KWTA=0.0231`), exact `K_WTA=256` tie-capping (`kwta_max_kept <= 256`), and real `commit_sha=d6a3d943`.
   - **Natural (unrescaled) vs Matched `CONTEXT_TRANSPLANT`:** `SOFT_DIVISIVE` achieved **`+0.3750` (`6/8` both signs correct) NATURAL** vs **`+0.4061` (`6/8`) MATCHED**, proving selective context routing is **not** an artifact of external activity rescaling!
   - **Matched-Activity Competition Hierarchy:** `SOFT_DIVISIVE` (`flip=0.4061`, `s2_a2c2=0.3519`) > `LEAKY_SOFT_KWTA` (`0.15×` leak: `flip=0.3316`, `s2_a2c2=0.3152`, `ctxA=0.2196`, `3/8` joint) > `HARD_GLOBAL_KWTA` (`flip=0.2658`, `s2_a2c2=0.2637`, `ctxA=0.0978`, `0/8` joint). `LOCAL_COLUMN_SOFTMAX` (`64×64`) uniquely achieved **`5/8` jointly positive cued retrieval** (`ctxA=+0.0115, ctxB=+0.1470`) with lower transplant (`0.0588`) and retention (`0.1126`).
   - **`P_ctx × Receptor` Causal Synergy (`n=8`):** On `SOFT_DIVISIVE`, `BOTH_LEARNED` (`s2_a2c2=0.3519, ctxA=0.1353`) vastly outperformed `FIXED_RECEPTORS_LEARNED_PCTX` (`0.0711, 0.0288`), `LEARNED_RECEPTORS_FIXED_PCTX` (`0.0930, 0.0068`), and `BOTH_FIXED` (`0.0908, 0.0041`) — and identically on `LEAKY_SOFT_KWTA` (`0.3152` vs `0.0844`/`0.0632`/`0.0520`).
2. **Evolving `ModContext-Oja` into `ModContinuum` (`so07_e3_mod_continuum_holdout.json`, Freeze `#8` `ccb777d6`, `107301..107308`, `n=8`, `wall=363.78s` — Honest Negative/Partial):**
   - Embedding `m(t) ∈ R^6` + `64×64` local micro-column divisive normalization into a continuous `Pool_G` CLIP-ZCA mixed stream stayed numerically clean (`fin=1`, `idle_sw=0`, `ckpt=1`), **but** rapid `Pool_G` port switching and high-dimensional CLIP-ZCA sensory interference washed out slow `m(t)` separation (`cutB=-0.0437`, `s2_rev=-0.0543`, `COMP_CTX_TRANSPLANT=-0.0004`). Combined with `E3-CompMod`, this pinpoints **`LEAKY_SOFT_KWTA` (`0.15×` leak) + timescale-separated `m(t)`** as the cleanest SO-08 architectural bridge.

### 2b. Diagnosing Silent Thought Articulation (`E3-SilentExpress`, Freeze `#9` `967efcee`)
1. **Sealed `n=8` Representation Ceiling (`so07_e3_silent_hrep_holdout.json`, `1.28s`):**
   - Silent `(precursor, consequence)` identity **IS linearly decodable within the silent regime**: `C1-v2` (`107001..107008`, `n=87`) `pooled_sil_loo_raw exact=0.4468, init=0.7872, quiet=0.775` (`zscore quiet=0.950`); `ModContinuum` (`107301..107308`, `n=89`) `pooled_sil_loo_raw init=0.8980, pre=0.5102, con=0.6327, exact=0.4082` (`best_seed 107307 exact=0.5625`).
   - **However**, zero-shot `acq -> sil` transfer (`raw`/`zscore`/`coral`) and disjoint-family `disjoint_sil_edu_to_a1c1` both scored **`exact=0.0000` even for a transparent factored linear probe** on `n=8` — proving the primary bottleneck is **cross-regime representational geometry (`ACQ` vs `SILENT` manifold mismatch)**, not merely frozen `Qwen3-0.6B` capacity.
2. **Sealed `n=8` Fixed-Label `ALT-v2` (`so07_e3_silent_alt_holdout.json`, `107301..107308`, `66.8s`, `non_finite=0`, `layer_idx=22`, `adapter_params=126,528`):**
   - Fixing the PI-caught Epoch 2 converter bug (`ch0=A1_C1, ch1=A2_C2, ch2=A3_C3 ROUTINE`) restored **`FACTORED_LINEAR exact=0.4062±0.2480`** (above 3-way chance), while `L22` frozen `Qwen3-0.6B` (`126,528` params on `12` train samples/seed) still collapsed to `0.0000` — cleanly separating the Epoch 2 label bug from the small-sample adapter collapse.
3. **4-Hypothesis LLM Discovery (`so07_e3_silent_express_disc.json`, `1,087.5s` on `gamian_cuda`):**
   - Unsupervised `ZSCORE`/`CORAL` (`H-Bridge`, zero silent labels) broke `0.0000` on `C1-v2` (`17001` `SIL_Z init/con=1.0`; `17003` `SIL_CORAL pre=0.5`; `17004` factored `SIL_Z exact=0.5000, quiet=0.625`), and disjoint-family silent education (`H-Education`, holding out silent `A1->C1`) doubled `precursor_acc` (`0.1429 -> 0.2857`), while `exact` remained `0.0000`.

---

## 3. Complete Sealed Holdout Ledger (Epochs 1–3, Hardened `so07_analyze.py`)

Full per-suite floor checks, dispersions, exact root-ID verifications, and `PROVENANCE_GAP` flags live in [so07_tables_generated.md](runs/so07_holdout/so07_tables_generated.md) and [SO07_PI_RECONCILIATION.md](SO07_PI_RECONCILIATION.md):

| Suite | Freeze SHA | Roots (`n=8`) | Hardened Verdict (`so07_analyze.py`) | Headline Evidence |
|---|---|---|---|---|
| **E3-CompMod** | `d6a3d943` | `107301..107308` | **`PASS` (`5/5`, `0 GAP`)** | `SOFT_DIVISIVE` natural transplant `+0.3750 (6/8)` vs matched `+0.4061 (6/8)`; `SOFT > LEAKY > HARD` at matched `train_act`; `4–5×` `P_ctx × receptor` synergy. |
| **E3-ModContinuum** | `ccb777d6` | `107301..107308` | **`NUMERIC_PASS / AUDIT`** (sci. negative) | `fin=1`, `idle_sw=0`, `ckpt=1`; rapid `Pool_G` CLIP stream washes out slow `m(t)` (`cutB=-0.0437`, `flip=-0.0004`). |
| **E3-SilentExpress (H-Rep & ALT-Fixed)** | `967efcee` | `107301..107308` | **Scoped Sealed Holdout** (`non_finite=0`) | Within-regime silent LOO `0.4468` (`C1-v2`) / `0.4082` (`ModContinuum`, `107307=0.5625`), `acq->sil` linear `0.0000`; fixed `ALT-v2` `LINEAR=0.4062` vs `L22=0.0000`. |
| **T1A-C1-8k** | `f5212e0a` | `107001..107008` | **`PARTIAL` (`12/14`, `0 GAP`)** | `2hop=100.6%` of `NO_IDLE`, `1hop=97.4%`, `cutB=+0.2042`, `INTACT > FREEZE_PLAST_SILENT`, `ckpt=true`, `PE_RECONSOL -83.8%`. Misses: `ROUTINE_QUIET=0.75`, `SHUFFLED_HIST > INTACT`. |
| **T1B-ALT-4k (S1–S4)** | `e86355a6` | `107001..107008` | **S2 `NUMERIC_PASS (PROVENANCE_GAP)`**; S1/S3/S4 `PARTIAL` | S2 continuous CLIP `F1=0.5929` (with `1.35`/`0.85` hazard gain caveat); S4 TD-SR honest null (`0.3649 < RANDOM 0.4252`). |
| **T2-LE1 & LE2** | `61401c2d` | `107001..107008` | **LE2-C1v2 `NUMERIC_PASS (PROVENANCE_GAP)`**; LE1/ALT `PARTIAL` | `L22 (0.4284) > L14 (0.4031) > L0 (0.3510)`; `LE-2 C1-v2` (`130,688` params, `136d`, `L22`): `ACQ=0.5591`, donor-target swap `0.6312`, `QUIET=0.8240`. |
| **T3-MM1/MM2 & T4-TRAJ1** | `2c54980a` | `107001..107008` | **MM1/2 `NUMERIC_PASS (PROVENANCE_GAP)`**; TRAJ1 `PARTIAL` (neg) | `C1_TORUS (0.4757) > ALT_SPARSE (0.2326)` on unaligned `Vision->Audio->Vision`; `TRAJ-1` clean negative (`0.1458 <= 0.1667`). |
| **T5-ModContext & ModOja** | `1eb75a7d`, `c7c5d838` | `107001..08`, `107101..08` | **`PARTIAL` (`6/10`, `8/10`, `1 GAP`)** | Fixed `P_ctx` null on transplant (`-0.0090`); Sanger-Oja `P_ctx` `+0.4948` (`4/8` both signs, externally matched), `s2_a2c2=0.4038`. |

---

## 4. 3-Node Fleet, Telemetry & Closeout Cleanup Audit

- **Telemetry & Ledger (`so07_tables_generated.md`):** **`278`** 60-second telemetry samples over **`335.5 min`**, **`212`** lease ledger events, **`$0.00`** cloud spend.
- **Failed / Timed-Out Jobs Disclosed:** `so07_e3_silent_express_mod_disc1` timed out at `600s` (`PER_JOB_MAX_WALL_EXCEEDED`, `exit_code=124`), cleanly killed and invalidated by `so07_watchdog.py`.
- **Closeout Verification:** All 3 node leases `FREE` (`m5_heavy`, `gamian_cuda`, `lenobox_cpu`); Gamian `0 MiB` VRAM / `0%` GPU / `40 °C`; `0` orphan processes across all 3 nodes; heavy compute concluded cleanly ahead of `15:27:20 PST`.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
