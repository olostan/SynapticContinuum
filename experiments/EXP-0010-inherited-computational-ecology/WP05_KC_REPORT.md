# EXP-0010 WP05-KC — Context-Dependent Computational Laws & Knowledge Inheritance (Audited Closeout Report)

**Status / Verdict:** `READY TO MERGE (CLOSEOUT RECORD — H1 NEGATIVE/NULL; PA-XOR POSITIVE FOR COMMUNICATION NECESSITY ABOVE CORRECTED 81.25% CEILING; H2/H3 EXPLORATORY/INCONCLUSIVE DUE TO CROSS-PROCESS WITHIN-CLASS EVIDENCE ALIGNMENT BUG; INTERNAL-ONLY REVERSAL NEGATIVE — DO NOT SCALE)`  
**Clean Launch Commit:** `9549da26ff5d53fbd84bbd9117460b47d174d49e` (`git_dirty = false`; historical run preserved unmodified; post-audit deterministic generator fix + `PYTHONHASHSEED` regression test added in closeout commit with `18/18` unit tests passing).  
**Run ID:** `wp05_kc_20261205_044648`  
**Total Wall / Peak Metal:** **`13.55 min` (`813.12 s`)** (safely within `60 min` compute / `90 min` wall cap; peak **`14.48 GB`** Metal during compile-time extraction only, `< 0.2 GB` during C++20 compilation & runtime). *Operational disclosure:* `src/wp05_kc_run.py` saved completed-job JSON checkpoints under `run_id/checkpoints/` (not mid-job optimizer/RNG resume) and gated optional `B1_PCSO` at `elapsed < 55 min` rather than a mid-stage hard wall-clock kill.

### Exact Provenance, Forensic Audit & Artifact Scope ([src/wp05_kc_audit.py](src/wp05_kc_audit.py) → [results/wp05_kc_raw_audit.json](results/wp05_kc_raw_audit.json))
- **Raw JSONL (host-local):** `/Users/olostan/c3f_artifacts/exp0010_wp05_kc/wp05_kc_20261205_044648/episodes.jsonl` — **`166,528` rows** (intact evals with `probs`, frozen lesions without `probs`, `PA-XOR` with `probs`, per-feedback-step + post-test reversal without `probs`); SHA-256 `d6f804e35c50cc657f80f7b0fe3daa1a26c2807e29639ea0cf15deedb29c9662` independently verified.
- **Historical Launch Dataset SHA-256 Hashes (`9549da2`, preserved unmodified):** `CDMR = 265f560c590f2e05...`, `PA-XOR = 13a46aa198ea5a9b...`, `B3_ETBC = 4c181940a1e2355e...`, `B1_PCSO = 542621931dcf8eb2...`. *(Note: the post-audit `sorted()` determinism fix in `src/wp05_kc_grounded_tasks.py` changes future dataset hashes relative to the historical `9549da2` run.)*
- **Saved Artifact Inventory & Certification Scope:** **`170 / 170`** saved native-law seeds on disk (`70` Part A + `100` Part C `B3_ETBC`) passed isolated teacher-free Python subprocess certification + standalone zero-Python C++20 CLI (`build/wp05_kc_cli`) shared-episode parity (`max_cli_probs_diff = 1.42e-6`, `max_cli_state_l2_diff = 1.43e-6`). **Exclusions & scope:** `50` `PA-XOR` seeds and conventional baselines (`A7_GRU`, `A8_NONLINEAR_POOLED`, `A9_LEARNED_FULLSEQ_MLP`) were NOT serialized or certified; Part A trained-lesion artifacts (`L0/L1/L2_NO_REC`, `L0_NO_SLOW`) were certified under default intact law reload rather than lesioned replay.

---

## 1. Critical Forensic Finding: Cross-Process Within-Class Evidence Alignment Bug (`B3_ETBC` Part C)

Forensic inspection of `episodes.jsonl` across all `120` `C_B3_ETBC` jobs (`12` arms × `10` seeds) under macOS default `multiprocessing` `spawn` with unset `PYTHONHASHSEED` established:
- **Exact root cause:** In launch commit `9549da2`, `build_grounded_task_splits` populated `train_pool[cls]` and `ood_pool[cls]` by iterating Python `set` objects (`train_gids`, `ood_gids`) without `sorted()`.
- **Measured forensic footprint (`results/wp05_kc_raw_audit.json`):**
  - Across the `120` jobs run in `ProcessPoolExecutor(max_workers=10)`, there were **exactly `10` distinct `episode_id -> (canonical_group_id, combo_key)` mappings** (multiplicity `[13, 13, 13, 12, 12, 12, 12, 11, 11, 11]` — one per spawned worker process), differing on `~108/128` episodes between workers.
  - Positional `oracle_y` had **`0` mismatches** across all `120` jobs (because `make_split` loops `for cls in range(4)`), and the **SET** of `27` OOD `canonical_group_id`s was **identical** across all `120` jobs (`distinct_ood_canonical_group_sets = 1`, zero train/OOD leakage).
  - **Material impact on Part C:** Because the `B3_ETBC` teacher was `100.0%` accurate (`mean_margin = 4.31`), `teacher_probs` remained class-aligned, **but `internal_traj` (`AlignedCKA`) was unintentionally shuffled within-class relative to worker `compile_train` sensory streams!**
- **Scientific Reclassification:** **H2 and H3 are strictly reclassified as `EXPLORATORY / INCONCLUSIVE (INVALIDATED BY WITHIN-CLASS CROSS-PROCESS ALIGNMENT BUG)` — NOT a clean null.** Original results are preserved intact as a historical record (no rerun). For future runs, `src/wp05_kc_grounded_tasks.py` now uses `sorted(train_gids)`/`sorted(ood_gids)`, `src/wp05_kc_run.py` asserts exact `grounded_splits_sha256 == bundle.dataset_sha256` inside every worker, and `tests/test_wp05_kc.py` verifies cross-`PYTHONHASHSEED` (`1`, `2`, `42`) subprocess determinism.

---

## 2. Part A — Native Computational Laws on Fresh `CDMR` (H1: NEGATIVE / NULL)

`10` paired root seeds (`201..210`) × `400` gens (`pop=24`, C++20, `183.0 s`; unaffected by the grounded-task set bug):

| Arm (`10` seeds) | Params | `dev` | `id_short` | `id_long` (`8,12`) | **`ood_all` (PRIMARY)** | `ood_short` (`0,4`) | `ood_long` (`8,12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_ANALYTIC_ORACLE` (ceiling) | — | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `A9_LEARNED_FULLSEQ_MLP` (privileged `[0,1,-2,-1]`) | `4,144` | `100.0%` | `99.9%` | `100.0%` | `46.02%` | `67.34%` | `24.69%` |
| `L0_NO_REC_TRAINED` | `4,116` | `99.5%` | `99.8%` | `46.3%` | **`48.36%`** | **`76.72%`** | `20.00%` |
| `L0_ARF_ADD` | `4,116` | `98.8%` | `99.0%` | `46.4%` | `42.50%` | `68.91%` | `16.09%` |
| **`L2_ARF_BILINEAR`** | `4,073` | `99.4%` | `99.1%` | `43.6%` | **`41.88%`** | `70.94%` | `12.81%` |
| `L0_NO_SLOW_TRAINED` | `4,116` | `98.8%` | `99.0%` | `46.6%` | `41.33%` | `69.06%` | `13.59%` |
| `L1_NO_REC_TRAINED` | `4,288` | `99.8%` | `100.0%` | `45.6%` | `40.39%` | `66.72%` | `14.06%` |
| `L1_ARF_DYN_REC` | `4,288` | `98.0%` | `98.4%` | `44.5%` | `40.23%` | `62.03%` | `18.44%` |
| `L2_NO_REC_TRAINED` | `4,073` | `99.8%` | `99.4%` | `47.4%` | `38.20%` | `60.31%` | `16.09%` |
| `A7_GRU` (`H=29`) | `4,122` | `98.6%` | `98.8%` | `43.8%` | `35.00%` | `54.37%` | `15.62%` |
| `A8_NONLINEAR_POOLED` | `4,144` | `94.8%` | `94.4%` | `60.6%` | `17.50%` | `33.28%` | `1.72%` |

- **Prespecified H1 Contrasts (`10` seeds × `8` OOD combos):** `L2 vs L0 = -0.63 pp [-14.53, +13.28]` (`family_id`: `[-10.24, +8.98]`) — **H1 FAILED**; `L1 vs L0 = -2.27 pp [-18.83, +14.61]`; `L2 vs L2_NO_REC = +3.67 pp [-10.63, +21.65]`; `L0 vs L0_NO_REC = -5.86 pp [-22.97, +11.25]`; `L2 vs A8_POOLED = +24.38 pp [+10.08, +40.47]`; `L2 vs A9_FULLSEQ = -4.14 pp [-26.26, +14.77]`.
- **Confound & Scope Disclosure:** Forensic audit of `locked_conf_ood` revealed that `gcd(8 combos, 4 delays) = 4` paired each of the 8 OOD combos with a single fixed delay (`idle=0`: 2 combos; `idle=4`: 2 combos; `idle=8`: 2 combos; `idle=12`: 2 combos). Thus `ood_short` vs `ood_long` is confounded with combo identity (explaining why privileged `A9_FULLSEQ` scored `67.34%` `ood_short` vs `24.69%` `ood_long` despite `100.0%` `id_long`). Furthermore, `id_long` degradation (`~44–47%`, similar across intact and `L0_NO_SLOW_TRAINED`) reflects unseen timing-shift failure rather than uniquely proven slow-trace decay.

---

## 3. Secondary Diagnostic — Partial Sensory Aperture `PA-XOR` (POSITIVE ABOVE CORRECTED `81.25%` CEILING)

`10` paired seeds × `300` gens (`31.3 s`), `aperture_mode=1` (subgroup A sees ONLY `obs[:, 0:8]` encoding `x_A` at `t=0`; subgroup B sees ONLY `obs[:, 8:16]` encoding `x_B` at `t=2+idle`, masked before mixing).
- **Corrected Theoretical Ceiling (`81.25%`):** Across the 4 test families (`64` eps/seed), the delay × quadrant count matrix is `idle=0: {00:8, 01:4, 10:4, 11:8}`, `idle=2: {00:4, 01:8, 10:4, 11:4}`, `idle=4: {00:4, 01:4, 10:8, 11:4}`. Because delay is observable to both subgroups, an ideal noiseless delay-conditioned additive model achieves `52/64 = 81.25%` (not `75.0%`).

| Arm (`10` seeds, `n=64` test eps/seed) | Test Acc (Mean ± SD) | Seeds `> 81.25%` Corrected Ceiling | Paired Contrast vs `REC_OFF` (`family_id`) |
|---|---:|---:|---|
| **`L2_PA_REC_ON`** | **`98.44% ± 3.70%`** | **`10 / 10`** (min `87.5%`) | **`+39.84 pp` `[+36.41, +43.28]`** |
| `L2_PA_REC_OFF` (trained no reception) | `58.59% ± 3.44%` | `0 / 10` (max `64.1%`) | Reference |
| `L2_PA_SHUF_PACKET` (deterministic cyclic shift) | `98.12% ± 2.95%` | `10 / 10` (min `92.2%`) | `REC_ON vs SHUF = +0.31 pp [-1.88, +2.66]` |
| **`L0_PA_REC_ON`** | **`95.00% ± 7.71%`** | **`9 / 10`** (1 seed `75.0%`) | **`+38.12 pp` `[+32.66, +43.12]`** |
| `L0_PA_REC_OFF` (trained no reception) | `56.88% ± 6.22%` | `0 / 10` (max `68.8%`) | Reference |

- **Scoped Conclusion:** Robustly demonstrates that **cross-subgroup communication is physically necessary and learned under partial aperture** (`+39.84 pp` / `+38.12 pp`, `10/10` and `9/10` seeds exceeding the corrected `81.25%` delay-conditioned ceiling vs `0/10` without reception). Does **not** establish fine receptor-ligand selectivity because the fixed deterministic cyclic shift (`L2_PA_SHUF_PACKET`) still transmits cross-subgroup information and is learnable by ES.

---

## 4. Part B & C — Teacher Gates, Exploratory `B3_ETBC` Record & Reversal vs Frozen

- **Part B Enforced Teacher Gates (`Qwen3.5-27B-4bit`, `B=1`):** `B3_ETBC` **PASSED** (`compile=100.0%`, `dev=100.0% [64/64]`, `min_cls=100.0%`, `top1=1.000`, paired `real - anon = +48.44 pp [+37.50, +60.94]`, post-lock OOD `94.53% [121/128]`). `B1_PCSO` **FAILED** (`dev=89.06%`, `min_cls=68.75% [11/16] < 70%` floor) and was hard-stopped.
- **Part C `B3_ETBC` Historical Record (`EXPLORATORY / INCONCLUSIVE` due to §1 alignment bug):** Raw episode OOD accuracy (unweighted across `128` eps) vs equal-canonical-group-weighted bootstrap (`27` groups, `4/6/3/14` per class): `A8_POOLED 96.64%`, `A7_GRU 93.91%`, `L2_Oracle_ShufCKA 92.73%`, `L2_Oracle_AlignedCKA 91.88%`, `L2_Teacher_ClassShufCKA 91.33%`, `L2_Oracle_None 89.77%`, `L2_Teacher_AlignedCKA 89.77%`, `L2_Teacher_None 89.69%`, `L2_Teacher_ShufCKA 88.28%`, `L0_Teacher_AlignedCKA 85.08%`, `L0_Teacher_None 85.00%`, `L0_Teacher_ShufCKA 81.33%`. Equal-group-weighted contrasts (`L2_TAligned vs TNone = +0.18 pp [-4.74, +5.57]`, `vs TShuf = +1.91 pp [-2.83, +6.69]`, `H3 DiD = -0.45 pp [-7.31, +6.26]`) cannot be interpreted as a clean H2/H3 null because `AlignedCKA` was unintentionally shuffled within-class across the 10 worker processes.
- **Disjoint Online Reversal on `B3_ETBC` (Compared Directly vs `frozen` on Identical `post` Test Episodes):**
  - *Protocol scope:* Artificial changed electrical-conductor coupling with unchanged sensory observations (no physical treatment cue); fixed affected-first 3-pass stream (`192` steps, not randomized); the 4 affected electrical conductor combos repeat across disjoint sensor families (not novel causal combos); state reset per episode.
  - **`readout_only` vs `frozen` (paired `post` test):** affected gain **`+52.50` to `+73.75 pp`** (all 95% CIs > 0; `post_affected = 55.0%–81.2%`), unaffected drop vs frozen **`-0.21` to `+2.50 pp`** (all CIs span 0).
  - **`full_local` vs `frozen`:** affected gain **`+53.75` to `+75.62 pp`** (`post_affected = 57.5%–83.1%`), unaffected drop vs frozen **`+0.21` to `+3.12 pp`** (all CIs span 0).
  - **`internal_only` vs `frozen` (readout `V_out`/`b_out` verified 100% byte-exact frozen):** affected gain **`-6.25` to `+3.75 pp`** (all CIs span 0; `post_affected = 4.4%–8.8%`) while causing a **statistically reliable degradation on unaffected items (`+6.04` to `+15.42 pp` drop vs frozen, all CIs > 0)** despite `3.39–4.56` cumulative post-clip parameter change norm. Demonstrates that the tested three-factor bias/gain update fails to revise internal causal rules without readout plasticity (not a general impossibility of internal plasticity).

---

## 5. Closeout Decision
Accept engineering delivery and audited historical record (**do NOT scale**). Preserve `PA-XOR` communication necessity lead, Track B agenda, and all existing artifacts. Next recommended direction per PI review: move to LMD (Issue #35) discovery-only feasibility after merge, keeping future PA selective-routing and long-delay retention tests independent.
