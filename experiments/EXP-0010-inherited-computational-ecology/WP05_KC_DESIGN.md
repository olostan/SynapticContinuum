# EXP-0010 WP05-KC — Context-Dependent Computational Laws and Knowledge Inheritance (Design & Bounded Discovery Preflight)

**Status:** `READY FOR WP05-KC DESIGN REVIEW` (Scientific design, versioned manifest, extended C++20 native laws engine + pure-NumPy references, `16/16` unit tests passing, and bounded `94.32 s` discovery-only preflight complete; locked confirmation & full pilot **NOT yet executed**, awaiting PI scientific review and owner compute release; zero model downloads/deletions; Track B agenda and frozen WP04-KC results preserved independently).  
**Branch:** `experiment/exp-0010-wp05-kc` (branched cleanly from merged `main@cf344b3`).  
**Teacher (Compile-Time Only):** Cached `mlx-community/Qwen3.5-27B-4bit` (`45797d2985a12c55e6473686e9ea91b95e959553`, `B=1`). **Zero runtime teacher dependence** (certified in isolated subprocess blocking `mlx`/`mlx_lm`/`torch`/`transformers`/`huggingface_hub` AND standalone zero-Python C++20 CLI `build/wp05_kc_cli` on a real shared episode).  
**Proposed Full Pilot Budget:** **`<= 60 min` compute / `<= 90 min` wall** on Apple M5 Pro 64 GB, single coordinated heavy workload (profiled C++20 projection: **`~13.6 min` wall / `~14–18 min` conservative** including `10` paired seeds × `400` gens across Parts A, B, and C, all-seed artifact certification, and raw JSONL audit; peak Metal **`14.45 GB`** during compile-time extraction only, `< 0.2 GB` during compilation & runtime).

---

## 1. Separation of Hypotheses & Challenging Assumptions

WP04-KC (PR #33, merged at `cf344b3`) delivered a reusable C++20 engine and compact offline evidence contract, but yielded a **mixed/inconclusive** scientific pilot: the teacher failed its `>= 80%` dev competence gate (`76.56%`), HMCR supplied task rules in prose (`+34.38 pp` vs `no_rules`), parameter-matched `GRU` (`64.6%`) beat synchronous additive `ARF` (`41.2%`) on compositional OOD, and `A6b` confounded depth-geometry CKA with counterfactual contrasts.

**WP05-KC cleanly separates three hypotheses** so task, substrate, supervision, and auxiliary objective are never confounded:

- **H1 (Native Computational Laws — Teacher-Free, Part A):** Purely additive `ARF` (`L0_ARF_ADD`) restricts useful context-dependent compositional interactions. Test independently under **oracle environment supervision** (zero teacher confound) on a fresh mechanism panel (`CDMR`) with parameter-matched expressive native laws (`L1_ARF_DYN_REC`, `L2_ARF_BILINEAR`, `L3_ARF_HYBRID`), `GRU`, non-recurrent `NonlinearPooledMLP`, and both *post-training lesions* and *trained-without-mechanism* ablations.
- **H2 (Internal Teacher Geometry — Matched Student & Supervision, Part C):** On a **grounded pretrained-knowledge task** (zero rule tables in prompts) with a **genuinely competent teacher** (`>= 80%` locked dev, target `>= 90%`, per-class floor `>= 70%`, anonymized-entity drop `>= 20 pp`), does coordinate-free multi-layer teacher depth geometry (`CKA`) carry transferable relational structure beyond output labels and generic regularization? Test via an exact **`2 × 3` factorial** (`Oracle` vs `Teacher` supervision × `None` vs `Aligned_CKA` vs `Exact Geometry-Only Shuffled_CKA`, plus `Within-Class Shuffled_CKA` to separate class-cluster info from relational geometry).
- **H3 (Secondary Interaction — H1 × H2):** Does a more expressive context-dependent native field exploit inherited teacher geometry more effectively than additive `ARF`? Tested only conditionally if Part A selects an expressive law and Part B passes the enforced teacher competence gate.

### Independent Challenges to Project Assumptions
1. **Challenge 1 — Does inter-unit reception actually help when every unit sees the full observation?** Our Part A discovery screen explicitly tested `L0_NO_REC_TRAINED` (independent units trained with reception disabled) and found it **outperformed intact `L0_ARF_ADD`** (`19.8%` vs `12.5%` discovery OOD, `76.0%` vs `70.3%` dev)! When every unit receives the full `16D` vector `o_t` via `U_sens_i`, static additive reception can act as optimization drag rather than a necessity. Conversely, dynamic reception (`L1`) and bilinear transitions (`L2`) showed *positive* frozen-lesion reception dependence (`+8.33 pp` and `+3.12 pp`). Locked confirmation therefore **retains `NO_REC_TRAINED` on both `L0` and selected expressive laws**, and we propose a future *partial-sensory-aperture* assay where units observe disjoint sensory channels so cross-unit reception is physically necessary.
2. **Challenge 2 — Proxy synchrony vs genuine asynchronous scheduling:** All `L0`–`L3` laws remain **synchronous discrete-time proxies** (matching WP04-KC). Genuine asynchronous event-driven scheduling, dormant compute savings, and persistent multi-episode lifetimes remain distinct research variables and are **not** silently conflated here.
3. **Challenge 3 — Inherited object priors vs observable sensory attributes:** Arbitrary random entity IDs cannot test world-knowledge transfer to unseen objects. In Part B, the teacher sees natural-language object/material names with **zero rule tables** (relying on pretrained property priors), while the native student receives independently generated continuous observable sensory cues (orthogonal-rotated, zero outcome leakage). We explicitly audit this boundary via an **anonymized-entity teacher ablation** proving the teacher drops by `43.8–62.5 pp` without its pretrained priors.

---

## 2. Part A — Expressive Native Computational Laws & Fresh Mechanism Panel

Implemented in C++20 ([src/native/wp05_kc_laws.hpp](src/native/wp05_kc_laws.hpp), [src/native/wp05_kc_laws_lib.cpp](src/native/wp05_kc_laws_lib.cpp)) and pure-NumPy reference ([src/wp05_kc_laws.py](src/wp05_kc_laws.py)). All laws preserve indirect top-$K$ ($K=4$) emission/reception, heterogeneous timescales ($\tau_a \in [0.8, 3.0]$, $\tau_r \in [1.5, 24.0]$ ticks, $\tau_m=4$, $\tau_z=6$), bounded states ($[-4,4]$), bounded params ($[-3,3]$), zero layers, zero concept nodes, and zero answer-routing rules.

### Exact Mathematical Specifications (Matched Parameter Budget `~4,073–4,348`)

| Law | Mechanism Added to `L0` | $N$ ($d=d_s=8$) | Params | Measured C++20 `s/gen` (`128` eps, `pop=24`) |
|---|---|---:|---:|---:|
| **`L0_ARF_ADD`** | Baseline WP04 additive transition: $W_j(a_j + u^{\text{rec}}_j + 0.5 r_j) + U^{\text{sens}}_j o_t + b_j$ | `16` | `4,116` | `0.0598 s` |
| **`L1_ARF_DYN_REC`** | Context-conditioned dynamic receptor + receptive gain ($r_q=2$) | `14` | `4,288` | `0.0899 s` |
| **`L2_ARF_BILINEAR`** | Compact rank-$2$ + Hadamard bilinear local transition ($r_b=2$) | `13` | `4,073` | `0.0755 s` |
| **`L3_ARF_HYBRID`** | Combined `L1` dynamic reception + `L2` bilinear transition | `12` | `4,348` | `0.1000 s` |
| **`A7_GRU`** | Conventional synchronous GRU (`H=29`, matched ES optimizer) | — | `4,122` | `0.0207 s` |
| **`A8_NONLINEAR_POOLED`** | Non-recurrent 2-layer MLP on `[mean, max, first, last]` (`64 -> 60 -> 4`) | — | `4,144` | `0.0054 s` |

- **Shared Context Vector ($c_j(t) \in (-1,1)^d$):** $c_j(t) = \tanh(r_j(t) + 0.5 a_j(t))$ (with $r_j \equiv 0$ under `no_slow_trace`).
- **`L1_ARF_DYN_REC` (Dynamic Reception):**
  - Context-shifted effective receptor: $q^{\text{eff}}_j(t) = q_j + Q^{\text{ctx},u}_j \tanh(Q^{\text{ctx},v}_j c_j(t))$, normalized to $\hat{q}^{\text{eff}}_j(t)$ before top-$K$ affinity matching $\kappa_{j,i}(t) = \max(0, \hat{q}^{\text{eff}}_j(t)^\top \hat{s}_i - 0.05)$.
  - Context- and modulation-conditioned receptive gain: $g^{\text{rec}}_j(t) = 2\,\sigma(g^{\text{rec},w}_j \odot c_j(t) + g^{\text{rec},b}_j + g^{\text{rec},m}_j m_{j,0}) \in (0,2)^d$, scaling accepted reception $\tilde{u}^{\text{rec}}_j = g^{\text{rec}}_j(t) \odot u^{\text{rec}}_j$.
- **`L2_ARF_BILINEAR` (Multiplicative Local Transition):**
  - Bounded incoming signal: $v^{\text{in}}_j(t) = \tanh(u^{\text{rec}}_j(t) + U^{\text{sens}}_j o_t) \in (-1,1)^d$.
  - Compact rank-$r_b$ + Hadamard bilinear drive added to local pre-activation:
    $$u^{\text{bi}}_j(t) = B^{\text{out}}_j\!\big(\tanh(B^{\text{ctx}}_j c_j(t)) \odot \tanh(B^{\text{in}}_j v^{\text{in}}_j(t))\big) + w^{\text{had}}_j \odot (c_j(t) \odot v^{\text{in}}_j(t)).$$
- **Exact C++20 vs Python Parity (Stage 1 Preflight, all 4 laws × all 4 lesion modes):** `probs_max_abs_diff <= 2.98e-8`, `state_max_abs_diff <= 1.01e-7`, `emissions_diff = 0`.

### Fresh Mechanism Panel (`CDMR`, [src/wp05_kc_mech_task.py](src/wp05_kc_mech_task.py))
- WP04 HMCR holdout is **frozen and never reused**. `CDMR` is a fresh 48-state factorized compositional relay (`D ∈ {0..3}`, `C ∈ {0,1}`, `R ∈ {0,1,2}`, `P ∈ {0,1}`, exact `12/12/12/12` class balance) with **overlapping temporal channels** (`C` at `t=0` and `P` at `t=2+idle` share polarity channels `0:2`, defeating non-recurrent time-pooling).
- Disjoint partitions: `TRAIN_COMBOS` (`32` states, `8`/class), `DISC_OOD_COMBOS` (`8` states, discovery only), `LOCKED_CONF_OOD_COMBOS` (`8` states, strictly untouched in discovery). Independent scenario families (`8` compile, `4` dev, `4` disc OOD, `8` locked conf ID, `8` locked conf OOD with unseen `idle ∈ {8, 12}`).

---

## 3. Part B — Grounded Pretrained-Knowledge Task Candidate Audit

Implemented in [src/wp05_kc_grounded_tasks.py](src/wp05_kc_grounded_tasks.py). All 3 candidates use unambiguous objective physics/material relations, **zero rule tables in prompts**, 2 alternative verbal realizations, delayed idle intervals, disjoint OOD combinations, and independently generated orthogonal-rotated observable sensory streams.

### Discovery-Only Teacher Competence Screen (`Qwen3.5-27B-4bit`, `B=1`, `45.62 s`, `14.45 GB` Peak Metal)

| Candidate Task Family | Grounded Pretrained Relations | `real_acc` (`n=24`) | `min_class_acc` | `global_top1` | `mass` | `anon_acc` (`n=16`) | Pretrained $\Delta$ | Gate (`>=80%`, `min>=70%`, `top1>=0.98`, $\Delta\ge20\text{pp}$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`B3_ETBC`** (Light/Electricity Barrier) | Cross-domain optics & electricity: glass transmits light / insulates current; copper conducts current / blocks light; mirror reflects. | **`100.0%`** | **`100.0%`** | `1.000` | `0.9993` | `56.2%` | **`+43.8 pp`** | **PASS (Primary Selected)** |
| **`B1_PCSO`** (Containment/Support/Obstruction) | Gravity, sealed vs open vs wire-mesh containment, liquid/sand vs large solid, wall obstruction. | **`95.8%`** | **`83.3%`** | `1.000` | `0.9987` | `37.5%` | **`+58.3 pp`** | **PASS (Secondary Backup)** |
| **`B2_EMTA`** (Material/Thermal/Impact) | Buoyancy, brittle fracture on concrete vs cushion, thermal melting on stove. | `87.5%` | `66.7%` (B) | `1.000` | `0.9965` | `25.0%` | `+62.5 pp` | **FAIL** (class B floor `< 70%`) |

- **Selection:** **`B3_ETBC`** is selected as the primary Part C grounded task (`100.0%` discovery competence, `100.0%` per-class floor, strong cross-domain context-dependent material inversion between optical and electrical contexts, and `+43.8 pp` drop under entity anonymization; note `25%` of items are source-OFF which remains observable in `anon_prompt`, so the non-trivial active items drop from `100%` to `~42%`). **`B1_PCSO`** (`95.8%`) is retained as an optional secondary replication if authorized.
- **Hard Stop Rule in Locked Pilot:** On full locked `dev_val` (`64` eps) of `B3_ETBC`, the runner **MUST halt** and abort teacher arms if `dev_acc < 80%`, `min_class_acc < 70%`, `global_top1 < 0.98`, or `anon_delta < 20 pp` (zero silent bypass!).

---

## 4. Part C — Compilation Factorial, Evidence Contract v2 & Online Adaptation

### Exact `2 × 3` Factorial + Within-Class Shuffle Control (Matched Capacity, Stream, Optimizer, Paired Seeds)
- **Supervision Factor:** `Oracle` (environment ground-truth labels) vs `Teacher` (`p_teacher` soft distributions).
- **Auxiliary Geometry Factor (`w_traj = 0.35`, zero CF confound):**
  - `None` (behavioral/oracle CE only)
  - `Aligned_CKA` (linear CKA to compile-only PCA depth trajectory at quantiles `[0.25, 0.50, 0.75, 0.90]`, layers `[16, 32, 47, 57]`)
  - `Shuffled_CKA` (**exact geometry-only shuffle**: permutes episode rows of teacher trajectory, preserving marginal geometry and Gram Frobenius norm to `0.0` diff while destroying episode alignment)
  - `ClassShuf_CKA` (secondary control under `Teacher` supervision: permutes trajectory rows strictly *within* episodes sharing `teacher_pred`, isolating richer relational geometry from class centroids; Gram Frobenius norm diff `3.6e-12`).
- **Evidence Contract v2 (`kc_evidence_bundle_v2`, [src/wp05_kc_evidence.py](src/wp05_kc_evidence.py)):** Persists actual compile-only `pca_means` (`[4, 5120]`) and `pca_bases` (`[4, 5120, 16]`), `pca_fit_split="compile_train"`, `pca_recon_rel_l2` (`0.0946` on discovery `B3_ETBC`), and per-file SHA-256 hashes.
- **Disjoint Online Reversal Adaptation (Isolating Internal vs Readout Plasticity):** Compares `frozen`, `readout_only`, **`internal_only` (fixed readout!)**, and `full_local` teacher-free unit-local adaptation on disjoint reversal episodes, logging **per-feedback-step raw JSONL rows** and unaffected-relation retention.

---

## 5. Bounded Discovery-Only Preflight Results (`94.32 s`, Zero Holdout Touched)

Recorded in [results/wp05_kc_preflight_summary.json](results/wp05_kc_preflight_summary.json) (`16/16` unit tests passing; `holdout_touched = false`, `locked_confirmation_touched = false`):

- **Stage 1 (C++20 vs Python Parity across `L0`–`L3` × 4 lesions):** **ALL PASSED** (`probs_max_abs_diff <= 2.98e-8`, `state_max_abs_diff <= 1.01e-7`, `emissions_diff = 0`).
- **Stage 2 (Part A Discovery on Fresh `CDMR`, `3` paired seeds × `250` gens, `47.70 s`):**
  - `L2_ARF_BILINEAR` (`4,073` params): `dev = 69.3%`, **`disc_ood = 21.9%`** (best overall, lowest OOD NLL `2.689`; frozen `no_reception` drop `+3.12 pp`).
  - `L1_ARF_DYN_REC` (`4,288` params): `dev = 66.7%`, **`disc_ood = 17.2%`** (`+4.7 pp` vs `L0`; frozen `no_reception` drop `+8.33 pp`, `no_modulation` drop `+10.42 pp`).
  - `L0_NO_REC_TRAINED` (`4,116` params): `dev = 76.0%`, `disc_ood = 19.8%` (critical finding: static additive reception hurt `L0` when full `o_t` is fed to all units!).
  - `A7_GRU` (`4,122` params): `dev = 87.0%`, `disc_ood = 15.6%` (OOD NLL `4.902`).
  - `L0_ARF_ADD` (`4,116` params): `dev = 70.3%`, `disc_ood = 12.5%` (frozen `no_reception` drop `-8.85 pp`).
  - `L3_ARF_HYBRID` (`4,348` params): `dev = 69.8%`, `disc_ood = 6.2%` (**pruned in discovery**).
  - `A8_NONLINEAR_POOLED` (`4,144` params): `dev = 71.4%`, **`disc_ood = 2.1%`** (defeated by overlapping temporal channels).
  - **Discovery Selection Rule Applied:** Advance **at most two** expressive laws — **`L2_ARF_BILINEAR`** and **`L1_ARF_DYN_REC`** — to locked Part A confirmation alongside `L0_ARF_ADD`, `NO_REC_TRAINED`, `NO_SLOW_TRAINED`, `A7_GRU`, and `A8_NONLINEAR_POOLED`.
- **Stage 3 (Part B Teacher Screen):** `B3_ETBC` (`100.0%`) and `B1_PCSO` (`95.8%`) pass; `B2_EMTA` (`87.5%`, class B `66.7%`) fails.
- **Stage 4 (Portable Artifact v2 & Standalone C++20 CLI Certification):** All 4 laws (`16.3–17.4 KB` `weights.bin`) pass isolated teacher-free Python subprocess certification AND standalone zero-Python `build/wp05_kc_cli` shared-episode parity (`probs_max_abs_diff <= 1.08e-7`, `state_l2_diff <= 7.27e-7`, `adapt_norm_internal_only = 0.031–0.042`).

---

## 6. Locked Full Pilot Plan, Endpoints, Power & Budget (`<= 60 min` Compute / `<= 90 min` Wall)

### Locked Arm Matrix & Statistical Design (`10` Paired Root Seeds `201..210`, `8` Independent Holdout Scenario Groups)
- **Part A (H1 — Locked Fresh `CDMR`, `8` arms × `10` seeds × `400` gens):** `L0_ARF_ADD`, `L1_ARF_DYN_REC`, `L2_ARF_BILINEAR`, `L0_NO_REC_TRAINED`, `L2_NO_REC_TRAINED`, `L0_NO_SLOW_TRAINED`, `A7_GRU`, `A8_NONLINEAR_POOLED`.
- **Part B (Locked Evidence Extraction on `B3_ETBC`, `B=1`):** `128` `compile_train` + `64` `dev_val` + `64` anonymized ablation (`256` forwards). Hard stop if competence gate fails.
- **Part C (H2 & H3 — Locked `B3_ETBC`, `12` arms × `10` seeds × `400` gens):**
  - On `L2_ARF_BILINEAR` (primary expressive law): `Oracle_None`, `Oracle_AlignedCKA`, `Oracle_ShuffledCKA`, `Teacher_None`, `Teacher_AlignedCKA`, `Teacher_ShuffledCKA`, `Teacher_ClassShufCKA`.
  - On `L0_ARF_ADD` (H3 interaction contrast): `Teacher_None`, `Teacher_AlignedCKA`, `Teacher_ShuffledCKA`.
  - Grounded baselines: `A7_GRU (Oracle)`, `A8_NONLINEAR_POOLED (Oracle)`, plus `A0_Analytic_Oracle`.
- **Effective Independence & Statistics:** `10` paired compiler root seeds × `8` independent scenario groups (distinct orthogonal sensor perturbations & object/combo instantiations, not mere paraphrases) evaluated via hierarchical `seed × group` paired bootstrap 95% CIs. With `10` seeds × `8` groups (`128` locked OOD eps/seed = `1,280` evals/arm), paired contrast SE is `~1.5–2.2 pp`, giving `>80%` power for `>= 5.0 pp` effects.

### Prespecified Primary Endpoints & Stop Rules
1. **H1 Primary Gate (Part A):** `L2_ARF_BILINEAR` or `L1_ARF_DYN_REC` beats `L0_ARF_ADD` by `>= +5.0 pp` (95% CI > 0) on `locked_conf_ood`, with positive `no_reception` lesion dependence (also reported directly against `NO_REC_TRAINED` and `A7_GRU`).
2. **H2 Primary Gate (Part C):** `Aligned_CKA` beats **both** `None` AND `Shuffled_CKA` under the same supervision (`Teacher` and/or `Oracle`) by `>= +3.5 pp` (95% CI > 0) on `locked_holdout_ood`.
3. **Negative / Inconclusive Rule:** If H1 fails (e.g., `NO_REC_TRAINED` or `GRU` dominates) or H2 fails (aligned CKA does not beat exact geometry-only shuffle), report honestly and **do not** escalate to an overnight campaign.
4. **Operational Guarantees in Pilot Runner (to be implemented after design approval):** Enforced teacher competence gate hard-stop, hard wall-time watchdog (`80 min`), per-job checkpoint/resume, raw JSONL logging for intact + frozen lesions + per-step reversal, all-seed artifact serialization + teacher-free subprocess & C++20 CLI certification, and independent offline audit (`src/wp05_kc_audit.py`).

### Profiled Full Pilot Budget (`<= 60 min` Compute / `<= 90 min` Wall)
| Phase | Workload | Profiled Projection (`10` parallel C++20 workers) | Peak Metal |
|---|---|---:|---:|
| Part A (H1 Locked `CDMR`) | `8` arms × `10` seeds × `400` gens (`80` jobs) | `~2.8 min` wall (`25.6` core-min) | `< 0.2 GB` |
| Part B (Locked `B3_ETBC` Extraction) | `256` forwards (`Qwen3.5-27B-4bit`, `B=1`) | `~1.8 min` wall | `~14.5 GB` |
| Part C (H2/H3 Locked `B3_ETBC`) | `12` arms × `10` seeds × `400` gens (`120` jobs) | `~6.0 min` wall (`56.0` core-min) | `< 0.2 GB` |
| Eval, Raw JSONL, Lesions, Reversal, All-Seed Cert | `200` saved models + offline audit | `~3.0 min` wall | `< 0.2 GB` |
| **Total Projected Full Pilot** | **Single coordinated heavy workload** | **`~13.6 min` wall (`14–18 min` conservative)** | **`~14.5 GB`** |

---

## 7. Open Questions for PI Design Review
1. **Part C grounded task scope:** Both `B3_ETBC` (`100.0%` acc) and `B1_PCSO` (`95.8%` acc) passed discovery cleanly, and our profiled pilot takes only `~14–18 min` wall (well below `60 min` compute / `90 min` wall). Should we keep Part C strictly focused on `B3_ETBC` (higher generation budget, e.g. `500` gens), or run `B3_ETBC` + `B1_PCSO` (`~26 min` total wall) to test cross-task replication of H2?
2. **Partial-sensory-aperture diagnostic for Part A:** Given our discovery finding that `L0_NO_REC_TRAINED` (`19.8%`) beat intact `L0_ARF_ADD` (`12.5%`) when every unit receives the full `16D` observation, should we add a small `partial_aperture` control arm in Part A (half the units observe `t=0` context channels, half observe `t=2+idle` signal channels) to test when inter-unit reception becomes physically necessary?
