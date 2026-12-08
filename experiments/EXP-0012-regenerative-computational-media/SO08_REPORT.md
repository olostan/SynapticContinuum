# EXP-0012 SO-08 — Scientific Report: Grow the Rules — Developmental Optimization, Zero-Shot Cross-Scale Transfer, Adaptive Education & Honest Silent Expression

- **Overall Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`** (Branch open, **NOT merged**)
- **Charter:** [`olostan/SynapticContinuum#60`](https://github.com/olostan/SynapticContinuum/issues/60) · Owner developmental seed [`#38#issuecomment-7499882945`](https://github.com/olostan/SynapticContinuum/issues/38#issuecomment-7499882945)
- **Accepted Base `main` SHA:** `19ce9f21a56e375a5e363db7ba01670730511d28` (SO-07 PR `#59` merged; **0 bytes diff** across all frozen SO-01..SO-07 specs, sources, and raw evidence)
- **Branch:** `experiment/exp-0012-so08-grow-the-rules`
- **Prospective Freeze Checkpoint (committed BEFORE touching ANY `108001..108008` holdout root):** `ac66a397d1a58810d59c6d46f7aa50c208bea1bd`
  - [SO08_SPEC_E3_HOLDOUT_RULES.md](SO08_SPEC_E3_HOLDOUT_RULES.md)
  - [SO08_SPEC_E3_HOLDOUT_SCALE_EDU_EXPRESS.md](SO08_SPEC_E3_HOLDOUT_SCALE_EDU_EXPRESS.md)
  - Frozen rule genomes (`7` distinct developmental lineages): [configs/so08_frozen_genomes/](configs/so08_frozen_genomes/)
- **Clock & Budget (Justified Early Closeout per Charter §7 & Independent Skeptic Audit):**
  - `T0 = 2026-12-07T15:56:00 PST (23:56:00Z)` · Authorized Heavy Cutoff `21:56:00 PST (05:56:00Z)`
  - Final heavy holdout completed at `17:47:34 PST` (`~111.5 / 360 min` elapsed; `~248.5 min` under budget, zero deadline overruns)
  - Total cloud spend: **`$0.00`** (100% local 3-node fleet: M5 Pro 64GB, Gamian RTX 4050 6GB `sm_89`, Lenobox Ryzen 5650GE 12T)
- **Programmatic Verification & Provenance:**
  - Fail-closed tables: [runs/so08_holdout/so08_tables_generated.md](runs/so08_holdout/so08_tables_generated.md) via [so08_analyze.py](so08_analyze.py) (**0** `PROVENANCE_GAP`, **0** `PENDING / NOT VERIFIED`, **0** files `> 1 MiB`)
  - Zero-drift SHA-256 manifest: [so08_manifest.yaml](so08_manifest.yaml)
  - Primary literature synthesis & provenance: [SO08_LITERATURE_SYNTHESIS.md](SO08_LITERATURE_SYNTHESIS.md)
  - Adaptive agenda & hypothesis DAG: [SO08_AGENDA.md](SO08_AGENDA.md)
  - Successor handoff: [SO09_HANDOFF.md](SO09_HANDOFF.md)

---

## 1. Executive Summary & Candidate-Specific Stage-Gate Verdicts (`ROADMAP.md`)

SO-08 tested the owner's core thesis: **"Grow rules instead of defining and testing them."** Rather than hand-engineering another fixed continuum variant, we:
1. Diagnosed the exact code-level mechanisms behind SO-07's integration failure (`E3-ModContinuum` had 4.67× weaker `mod_gain_scale`, 7.5× lower `pe_reconsol` threshold erasing `w_cons`; `E3-CompMod` had dead `Edge::trace`, skipped `B1->C1` unlearning, and fast `m` decay `0.68^10` with no `m_slow` attractor persistence).
2. Built an evolvable 18-parameter local regulatory & plasticity rule substrate (`src/so08_evo_continuum.cpp` 4k CPU + `src/so08_cuda_evo_continuum.cu` `sm_89` 4k/8k/16k CUDA) with verified bit-exact disk checkpoint/fork/resume (`worst_max_abs_diff = 0.0` on CPU, `4.71e-7` on CUDA, **`compute-sanitizer --tool memcheck`: `0 errors`**).
3. Grew **7 genuinely distinct rule genomes** on discovery roots `18001..18004` via four distinct developmental paradigms — **Outer-Gradient Differentiable Plasticity (Backpropamine/TBPTT `N=256` on M5 MPS)**, **Cold-Start & Hybrid Constrained CMA-ES**, **Constrained Quality-Diversity (MAP-Elites)**, **Gradual Homotopy Annealing (`alpha: 0->0.5->1`)**, and **Persistent Online SPSA-PBT vs Disk-Forked Control Siblings** — and evaluated ALL 7 + `hand_default` + `random` prospectively on untouched `n=8` sealed holdout roots (`108001..108008`) at `alpha=1.0` (pure cached frozen CLIP features, zero structured prototype scaffold).

| Roadmap Stage / Gate | SO-08 Verdict (Candidate-Specific — No Composite Merging) | Sealed Evidence (`108001..108008`, `FREEZE_SHA=ac66a397`) | Remaining Causal Gap & Honest Limits |
|---|---|---|---|
| **S1 / G1** | **`PASS`** *(scoped to `SO08_EvoContinuum` `4k–16k`)* | `finite=1, idle_sw=0` across all 9 genomes × 5 arms × 8 roots (CPU) & 5 genomes × 3 scales × 8 roots (CUDA); bit-exact disk resume (`0.0` diff on `108001..108004`); `compute-sanitizer: 0 errors`. | `4k CPU vs 4k CUDA` behavioral parity shows `max_abs_diff=0.359` (floating-point/parallel reduction divergence across nonlinear dynamics; no bit-exact cross-backend claim). |
| **S2 / G2** | **`PROVISIONAL PASS`** *(split across distinct grown genomes; NO single genome clears all Pareto floors simultaneously)* | **`theta_sym_cold_cmaes` (`4k` CPU):** `cutB=+0.2127` (**7.1× `NO_IDLE +0.030`**), `pre_b1c1=0.1273`, `s2_a2c2=0.4279` (**5.7× `hand_default`**), **both `endo_ctxA=+0.060 & endo_ctxB=+0.130` positive**, **`transplant_nat=+0.6306`** (vs `hand +0.120`). **`theta_sym_hybrid_viable`:** `cutB=+0.1662` (3.3× `NO_IDLE`), `pre_b1c1=0.1416`, **`s2_rev=+0.1058`** (positive consolidated revision!), `s2_a2c2=0.1477`, `tx=+0.2164`, `hspk=0.596`, `f1=0.5265`. **Persistent SPSA-PBT (`108001..108004`, `n=4`):** beats unmodified disk-forked sibling **`4/4` roots (mean delta `+1.0270`)**. | **Single-genome Pareto unification remains open:** `theta_sym_cold_cmaes` has small `s2_rev (+0.0035)`, `quiet=0.584`, and `1/8` per-root `joint>0` endogenous roots (`2/8` on CUDA 4k/8k); `theta_sym_hybrid_viable` has `endo_ctxB=+0.007` and `quiet=0.631`. **Honest Null #1:** Gradual Homotopy (`0->0.5->1`) trailed ab initio `cold_cmaes` on `endo_ctx`/`tx` (though higher `quiet=0.819`). PBT fork-and-mutate is NOT uninterrupted single-lineage identity. |
| **S3 / G3** | **`PASS`** *(scoped to single-modality cached frozen CLIP `alpha=1.0`, zero structured scaffold)* | Zero-shot cross-scale transfer (`108001..108008`): `theta_sym_hybrid_viable` `f1=0.5265` (`4k` CPU), `theta_sym_cold_cmaes` `0.5221` (`4k` CUDA) / **`0.5947`** (`8k` CUDA), **`theta_diff_v2` (`N=256` surrogate -> 64× larger `16k` CUDA):** **`f1=0.6126`** (3.76× `hand_default 16k 0.1631`, rising `0.510 -> 0.579 -> 0.613` with scale!). | Single-modality CLIP only in `SO08_EvoContinuum` (multimodal audio+vision+text simultaneous lifetime deferred to SO-09); `8k/16k` hold `k_rec=48` fixed (decreasing density `48/N`). |
| **S4 / G4** | **`PROVISIONAL PASS`** *(scoped to `FastSimContinuum` parameterized by verified C++ `RuleGenome`)* | `108001..108008` (`n=8`, `teacher_calls_test=0`, `all_finite=True`): `theta_sym_cold_cmaes` `EDU_TSCL` `ret=0.6354 > TEACHER_FREE 0.5364` (`+0.099`), and beats honest 5-NN `PASSIVE_STORE` on **`post_2hop=0.5625 vs 0.0000`**, **`post_rev=0.8958 vs 0.0000`**, with `wrong_prior_corr=1.0000`. | **Honest Null #2 (Kravchenko & Cusack 2024 myopia):** `EDU_TSCL (0.6354)` did not beat `EDU_SHUFFLED_FB (0.6406)`, and `PASSIVE_STORE` dominates 1-hop `ret (0.9375)` & `post_new (1.0000)`. Scope: `so08_edu_world.py --backend continuum` verifies C++ `persistent_step` `finite=1` per root then steps 64-d `FastSimContinuum` (not 4k C++ per-episode stepping). |
| **S5 / G5** | **`PROVISIONAL PASS`** *(disjoint silent readout)* / **`PARTIAL`** *(live async uncued)* | Strictly disjoint `108001..108004 -> 108005..108008`, `train_only_zscore` (`transductive=False`), `world_truth` labels, frozen `Qwen3-0.6B` L22 (`torch_isfinite=1`): **`theta_sym_cold_cmaes`** `overall=0.5938`, `alert=0.4583`, **`quiet_abst=1.0000`** (`0/24` Qwen calls on quiet!), `PAIRED_SWAP both=0.2361` (`donor=0.4167`); **`theta_diff_v2`** `overall=0.5729`, `alert=0.4722`, `quiet_abst=0.8750`, **`PAIRED_SWAP both=0.3889`** (`donor=0.6111`) — vs `hand_default (alert=0.097, SWAP=0.000)`, `DECODER_ONLY (0.000)`, `SHUFFLED (0.028–0.042)`, `MAJORITY (0.333)`. | `FACTORED_LINEAR` (`alert=0.7917` on `cold_cmaes`) still beats L22 Qwen (`0.4583`) on 3-class alert exactness. In live async C++ holdout (`108005`), uncued stepping legitimately abstained (`abst=1.0, idle_sw=0`); cued live async (`exact=0.8333`, `8` concurrent ticks, `'ALERT A2 laser arc -> C2 shield filter'`) was verified on discovery root `18005` only. |
| **S6 / G6** | **`NOT ASSESSED`** | Multi-root disk resume verified (`0.0` diff); persistent SPSA-PBT lineage verified `4/4` roots. | Multi-session open-world autonomy deferred to SO-09. |

---

## 2. How the Rules Changed and Why (Mechanistic Analysis of the 18-Parameter Genome)

Comparing `hand_default` against our 7 independently grown rule genomes (`configs/so08_frozen_genomes/`) reveals **four convergent regulatory laws** AND **genuine degeneracy/pleiotropy** (Goaillard & Marder 2021; Confavreux et al. 2025):

| Rule Parameter | `hand_default` | `theta_diff_v2` (Backpropamine `N=256`) | `theta_sym_hybrid_viable` | `theta_sym_homotopy` | `theta_sym_cold_cmaes` | Mechanistic Interpretation |
|---|---:|---:|---:|---:|---:|---|
| `m_slow_self` | `0.960` | **`1.258`** | **`1.091`** | `0.715` | **`1.273`** | **Convergent Law #1:** High-context genomes independently drove slow attractor self-persistence `> 1.07` to bridge 4–10 step cue→probe gaps without freezing `m`. |
| `mod_gain_scale` | `1.250` | **`2.185`** | **`2.193`** | **`2.901`** | **`1.535`** | **Convergent Law #2:** ALL 7 optimizers increased receptor gain well above SO-07 `E3-ModContinuum` (`0.30`) and `hand_default` (`1.25`). |
| `eta_reconsol` | `0.950` | **`1.780`** | **`2.161`** | **`1.316`** | **`1.097`** | **Convergent Law #3:** Stronger PE-gated reconsolidation coupled with lower `pe_reconsol_th` (`0.005–0.007` vs `0.022`) unlocks positive `s2_rev` while keeping `s2_a2c2` intact. |
| `pe_reconsol_th` | `0.022` | **`0.007`** | **`0.005`** | `0.052` | **`0.005`** | Lower threshold triggers mismatch unlearning on `B1->C1_NEW` without firing in quiet. |
| `poolg_hab` | `0.015` | **`0.054`** | **`0.063`** | **`0.053`** | **`0.052`** | **Convergent Law #4:** 5/7 independent optimizers converged to `3.5×` faster `Pool_G` habituation (`~0.053`), enabling dynamic Explore/Replay/Rest cycling. |
| `eta_hebb` / `eta_oja` | `0.070 / 1.15` | `0.071 / 0.72` | `0.080 / 0.68` | `0.075 / 1.01` | **`0.185 / 1.96`** | **Degeneracy:** `cold_cmaes` found a high-Hebbian/high-Oja fast-m (`alpha_m_fast=0.736`) basin, whereas `hybrid_viable` found a moderate-Hebbian/high-leak (`comp_leak=0.514`) basin. |

---

## 3. Concrete Behavioral Examples & Causal Verification

- **Bit-Exact Disk Checkpoint / Fork / Resume (`so08_holdout_resume_verify.json`, `108001..108004`):** `worst_max_abs_diff = 0.0` across all 4 holdout roots (CPU) and `4.71e-7` on CUDA (`compute-sanitizer`: `0 errors`).
- **Persistent Online SPSA-PBT vs Unmodified Disk-Forked Control Sibling (`108001..108004`, `n=4`):**
  - `108001`: `evo=+2.4179` (`cutB=+0.1490, s2_rev=+0.6144`) vs `ctrl=+0.2292` (`cutB=+0.0069, s2_rev=-0.0033`), **`delta=+2.1888`**
  - `108002`: `evo=+1.6326` vs `ctrl=+1.1825`, **`delta=+0.4501`**
  - `108003`: `evo=+2.3254` (`s2_rev=+0.7362`) vs `ctrl=+1.3764` (`s2_rev=+0.0055`), **`delta=+0.9490`**
  - `108004`: `evo=+1.6534` (`tx=+0.4299`) vs `ctrl=+1.1333` (`tx=+0.0018`), **`delta=+0.5201`**
  - **Mean delta: `+1.0270` (`4/4` positive).**
- **Live Async Frozen `Qwen3-0.6B` L22 Concrete Utterances (Discovery `18005` cued; Holdout `108005` uncued abstention):**
  - Cued discovery (`theta_diff_v2`, `8` concurrent C++ ticks elapsed during generation, `idle_sw_quiet=0`):
    - `A2_C2 (p_speak=0.7949)` → `'ALERT A2 laser arc -> C2 shield filter'`
    - `A3_C3 (p_speak=0.8151)` → `'ALERT A3 sonar tremor -> C3 seal dome'`
    - `DECODER_ONLY` → `'**Internal State Report** ...'` (`exact=0.0`)
    - `QUIET_ROUTINE` → `[ABSTAINED]` (`qwen_invoked=0`, `idle_sw=0`)
  - Holdout `108005` uncued live stepping (`theta_diff_v2`, `theta_sym_cold_cmaes`, `theta_sym_hybrid_cmaes`): `abstention_rate = 1.000`, `qwen_invoked = 0`, `idle_sw = 0`, `torch_isfinite = 1`.

---

## 4. Charter §7 Justified Early Closeout & Fleet Telemetry Audit

- **Why Early Closeout (`111.5 / 360 min`) Is Scientifically Justified (Reviewed by Independent Swarm Skeptic):**
  - All 4 prospectively frozen `n=8` sealed holdout suites (`108001..108008`) plus `n=4` persistent SPSA-PBT holdouts (`108001..108004`) completed with `0` `PROVENANCE_GAP`, `0` sanitizer errors, and clear empirical answers (including honest nulls on gradual homotopy and TSCL feedback-order myopia).
  - Remaining feasible directions (single-genome Pareto unification of `s2_rev + endo_ctxB + quiet`, 4k C++ per-episode education stepping, cued live async holdout on `108005..108008`, and simultaneous multimodal audio+vision+text lifetimes) belong to clean SO-09 charters rather than post-hoc tuning on `108xxx`.
- **Telemetry & Cleanup (`so08_tables_generated.md` Table 6):**
  - `100+` 60-second telemetry samples across M5 Pro, Gamian, and Lenobox; `63+` lease ledger events; **`$0.00`** cloud spend.
  - Closeout verification: All 3 node leases `FREE`; Gamian `0 MiB` VRAM / `0%` GPU / `41 °C`; **`0`** orphan processes across all 3 nodes; **`0`** frozen SO-01..SO-07 files modified; **`0`** files `> 1 MiB` under `runs/so08_*`.

**Closeout Status:** **`READY FOR SCIENTIFIC OBJECTIVE REVIEW`**
