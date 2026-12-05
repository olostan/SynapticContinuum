# EXP-0010 WP05-KC — Context-Dependent Computational Laws & Knowledge Inheritance (Audited Pilot Report)

**Status / Verdict:** `READY FOR SCIENTIFIC REVIEW (CLEAN NEGATIVE FOR H1/H2/H3; STRONG POSITIVE FOR PA-XOR PARTIAL-APERTURE COMMUNICATION NECESSITY; ENFORCED COMPETENCE GATES & 170/170 CERTIFIED SEEDS — DO NOT SCALE)`  
**Clean Launch Commit:** `9549da26ff5d53fbd84bbd9117460b47d174d49e` (`git_dirty = false`; `17/17` unit tests passing).  
**Run ID:** `wp05_kc_20261205_044648`  
**Total Wall / Peak Metal:** **`13.55 min` (`813.12 s`)** (comfortably within `60 min` compute / `90 min` wall cap; Part A `183.0 s`, PA-XOR `31.3 s`, Teacher load + `B3_ETBC` + `B1_PCSO` extraction `209.1 s`, Part C `B3_ETBC` `324.7 s`, post-lock teacher OOD `53.5 s`, all-seed certification `11.3 s`); peak **`14.48 GB`** Metal during compile-time extraction only (`< 0.2 GB` during C++20 compilation & runtime).

### Exact Provenance, Raw Audit & All-Seed Certification ([src/wp05_kc_audit.py](src/wp05_kc_audit.py) → [results/wp05_kc_raw_audit.json](results/wp05_kc_raw_audit.json))
- **Raw JSONL (host-local):** `/Users/olostan/c3f_artifacts/exp0010_wp05_kc/wp05_kc_20261205_044648/episodes.jsonl` — **`166,528` rows** covering intact evals, frozen lesions, `PA-XOR`, and per-feedback-step + post-test online reversal; full SHA-256 `d6f804e35c50cc657f80f7b0fe3daa1a26c2807e29639ea0cf15deedb29c9662` independently verified.
- **Dataset SHA-256 Hashes (full prompts + anon prompts + features + oracle):** `CDMR = 265f560c590f2e05...`, `PA-XOR = 13a46aa198ea5a9b...`, `B3_ETBC = 4c181940a1e2355e...` (`0` canonical feature-equivalence overlap between train `57` groups and OOD `27` groups), `B1_PCSO = 542621931dcf8eb2...`.
- **Evidence Bundle v2 (`B3_ETBC`, host-local):** `1,319,138 B` (`evidence_tensors_v2.npz` SHA-256 `8b02671bd5687051681db0ff945188627528abc6c17585d026da1d9cfaebf63d`); compile-only PCA `means` `[4, 5120]` & `bases` `[4, 5120, 16]` persisted (`recon_rel_l2 = 0.21399`; within-class shuffle fixed points `5/128`).
- **All-Seed Teacher-Free & C++20 CLI Certification:** **`170 / 170` (`100%`)** saved native-law seeds across Part A (`70` seeds) and Part C `B3_ETBC` (`100` seeds) passed isolated teacher-free Python subprocess certification (`mlx`/`mlx_lm`/`torch`/`transformers`/`huggingface_hub` blocked) AND standalone zero-Python C++20 CLI (`build/wp05_kc_cli`) shared-episode parity (`max_cli_probs_diff = 1.42e-6`, `max_cli_state_l2_diff = 1.43e-6`).

---

## 1. Part A — Native Computational Laws on Fresh `CDMR` (H1: NEGATIVE / NULL)

`10` paired root seeds (`201..210`) × `400` gens (`pop=24`) in C++20 (`10` workers, `183.0 s`). Crosses `id_short` (`idle ∈ {0,2,4}`), `id_long` (`idle ∈ {8,12}`), `ood_short` (`idle ∈ {0,4}`), and `ood_long` (`idle ∈ {8,12}`):

| Arm (`10` seeds) | Params | `dev` | `id_short` | `id_long` (`idle=8,12`) | **`ood_all` (PRIMARY)** | `ood_short` (`0,4`) | `ood_long` (`8,12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_ANALYTIC_ORACLE` (ceiling) | — | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |
| `A9_LEARNED_FULLSEQ_MLP` | `4,144` | `100.0%` | `99.9%` | `100.0%` | `46.02%` | `67.34%` | `24.69%` |
| `L0_NO_REC_TRAINED` | `4,116` | `99.5%` | `99.8%` | `46.3%` | **`48.36%`** | **`76.72%`** | `20.00%` |
| `L0_ARF_ADD` | `4,116` | `98.8%` | `99.0%` | `46.4%` | `42.50%` | `68.91%` | `16.09%` |
| **`L2_ARF_BILINEAR`** | `4,073` | `99.4%` | `99.1%` | `43.6%` | **`41.88%`** | `70.94%` | `12.81%` |
| `L0_NO_SLOW_TRAINED` | `4,116` | `98.8%` | `99.0%` | `46.6%` | `41.33%` | `69.06%` | `13.59%` |
| `L1_NO_REC_TRAINED` | `4,288` | `99.8%` | `100.0%` | `45.6%` | `40.39%` | `66.72%` | `14.06%` |
| `L1_ARF_DYN_REC` | `4,288` | `98.0%` | `98.4%` | `44.5%` | `40.23%` | `62.03%` | `18.44%` |
| `L2_NO_REC_TRAINED` | `4,073` | `99.8%` | `99.4%` | `47.4%` | `38.20%` | `60.31%` | `16.09%` |
| `A7_GRU` (`H=29`) | `4,122` | `98.6%` | `98.8%` | `43.8%` | `35.00%` | `54.37%` | `15.62%` |
| `A8_NONLINEAR_POOLED` | `4,144` | `94.8%` | `94.4%` | `60.6%` | `17.50%` | `33.28%` | `1.72%` |

- **Prespecified H1 Contrasts (`10` seeds × `8` OOD combos, hierarchical bootstrap):**
  - **H1 Primary (`L2_ARF_BILINEAR vs L0_ARF_ADD`):** **`-0.63 pp` `[-14.53, +13.28]`** (`family_id`: `[-10.24, +8.98]`) — **H1 FAILED** (`< +5.0 pp`, CI spans zero).
  - **H1 Secondary (`L1_ARF_DYN_REC vs L0_ARF_ADD`):** **`-2.27 pp` `[-18.83, +14.61]`**.
  - **Trained-without-reception controls:** `L2 vs L2_NO_REC = +3.67 pp [-10.63, +21.65]`; `L1 vs L1_NO_REC = -0.16 pp [-16.41, +16.96]`; `L0 vs L0_NO_REC = -5.86 pp [-22.97, +11.25]`.
  - **Vs baselines:** `L2 vs A7_GRU = +6.88 pp [-11.49, +24.54]`; `L2 vs A8_POOLED = +24.38 pp [+10.08, +40.47]` (CI > 0); `L2 vs A9_FULLSEQ = -4.14 pp [-26.26, +14.77]`.
- **Key Mechanistic Diagnosis:** Deconfounding delay from composition shows that ALL recurrent/receptive models generalize well above `25%` chance on `ood_short` (`62%–77%`), **but collapse across unseen long delays** (`id_long ~44–47%`, `ood_long ~13–20%`). Under full-observation `U_sens`, independent units (`L0_NO_REC_TRAINED`) match or beat intact receptive fields. Frozen-artifact lesion CIs on `CDMR` all span zero (`L1 no_reception +6.80 pp [-8.99, +21.96]`; `L2 no_reception +4.06 pp [-10.55, +18.91]`; `L0 no_reception -0.47 pp [-17.03, +15.55]`).

---

## 2. Secondary Diagnostic — Partial Sensory Aperture `PA-XOR` (STRONG POSITIVE FOR COMMUNICATION NECESSITY, SELECTIVITY CAVEAT)

`10` paired seeds × `300` gens (`31.3 s`), `aperture_mode=1` (subgroup A sees ONLY `obs[:, 0:8]` encoding `x_A` at `t=0`; subgroup B sees ONLY `obs[:, 8:16]` encoding `x_B` at `t=2+idle`, masked BEFORE orthogonal mixing). Exact analytical ceiling for ANY additive readout over independent units on balanced binary XOR = **`75.0%`**:

| Arm (`10` seeds, `n=64` test eps/seed) | Test Acc (Mean ± SD) | Seeds `> 75%` Analytical Ceiling | Paired Contrast vs `REC_OFF` |
|---|---:|---:|---|
| **`L2_PA_REC_ON`** | **`98.44% ± 3.70%`** | **`10 / 10`** | **`+39.84 pp` `[+36.41, +43.28]`** |
| `L2_PA_REC_OFF` (trained no reception) | `58.59% ± 3.44%` | `0 / 10` | Reference |
| `L2_PA_SHUF_PACKET` (deterministic cyclic shift) | `98.12% ± 2.95%` | `10 / 10` | `REC_ON vs SHUF = +0.31 pp [-1.88, +2.66]` |
| **`L0_PA_REC_ON`** | **`95.00% ± 7.71%`** | **`9 / 10`** | **`+38.12 pp` `[+32.66, +43.12]`** |
| `L0_PA_REC_OFF` (trained no reception) | `56.88% ± 6.22%` | `0 / 10` | Reference |

- **Interpretation & Scoped Caveat:** When sensory information is physically split across unit subgroups, **receptive communication is mathematically necessary and reliably learned** (`95.0%–98.4%` vs `56.9%–58.6%` without reception, `0/10` no-rec seeds exceeding the `75%` barrier). **Honest caveat:** Because `L2_PA_SHUF_PACKET` (a fixed deterministic cyclic emitter shift) also achieved `98.12%`, this confirms *cross-subgroup signaling* rather than fine-grained receptor-ligand selectivity (ES adapted to the deterministic permutation).

---

## 3. Part B — Enforced Teacher Competence Gates (`Qwen3.5-27B-4bit`, `B=1`)

- **`B3_ETBC` (Primary — Light, Dry Low-Voltage Electricity & Fluid Barrier): GATE PASSED.**
  - `compile_128 = 100.0%`, locked `dev_64 = 100.0%` (`min_class = 100.0%`, `active_only = 100.0%`, `global_top1 = 1.000`, `restricted_mass = 0.9991`, `mean_margin = 4.31`).
  - Exact paired `dev_64` real vs anonymized-entity ablation: `100.0% vs 51.56%` → **`+48.44 pp` `[+37.50, +60.94]`**.
  - Post-lock Teacher OOD (`n=128`, evaluated strictly after all students froze): **`94.53%`** (`A 87.5%, B 96.9%, C 93.8%, D 100.0%`, `global_top1 = 1.000`).
- **`B1_PCSO` (Independent Secondary Replication): GATE FAILED — HARD-STOPPED.**
  - Locked `dev_64 = 89.06%`, `global_top1 = 1.000`, paired `real - anon = +50.00 pp [+34.38, +64.06]`, **but `min_class_acc = 68.75%` (Class A) `< 70.0%` prespecified floor**. Runner enforced the hard stop and skipped `B1_PCSO` compilation rather than bypassing the gate.

---

## 4. Part C — `B3_ETBC` Locked Geometry Factorial & Online Reversal (H2 & H3: CLEAN NEGATIVE / NULL)

`12` arms × `10` paired seeds × `400` gens (`324.7 s`, zero canonical feature-equivalence overlap between train `57` groups and OOD `27` groups):

| Arm (`10` seeds) | Supervision | Aux Geometry | `dev` | `holdout_id` | **`holdout_ood` (PRIMARY)** |
|---|---|---|---:|---:|---:|
| `A8_NONLINEAR_POOLED_Oracle` | Oracle | None | `100.0%` | `100.0%` | **`96.64%`** |
| `A7_GRU_Oracle` | Oracle | None | `100.0%` | `99.8%` | `93.91%` |
| `L2_Oracle_ShuffledCKA` | Oracle | Exact Shuffled CKA | `99.4%` | `99.3%` | `92.73%` |
| `L2_Oracle_AlignedCKA` | Oracle | Aligned Depth CKA | `99.7%` | `99.6%` | `91.88%` |
| `L2_Teacher_ClassShufCKA` | Teacher `p` | Within-Class Shuf CKA | `99.1%` | `99.3%` | `91.33%` |
| `L2_Oracle_None` | Oracle | None | `99.5%` | `99.5%` | `89.77%` |
| **`L2_Teacher_AlignedCKA`** | Teacher `p` | Aligned Depth CKA | `98.3%` | `98.5%` | **`89.77%`** |
| `L2_Teacher_None` | Teacher `p` | None | `99.2%` | `98.8%` | `89.69%` |
| `L2_Teacher_ShuffledCKA` | Teacher `p` | Exact Shuffled CKA | `98.6%` | `98.8%` | `88.28%` |
| `L0_Teacher_AlignedCKA` | Teacher `p` | Aligned Depth CKA | `98.4%` | `98.0%` | `85.08%` |
| `L0_Teacher_None` | Teacher `p` | None | `98.3%` | `98.8%` | `85.00%` |
| `L0_Teacher_ShuffledCKA` | Teacher `p` | Exact Shuffled CKA | `98.1%` | `97.9%` | `81.33%` |

- **Prespecified H2 & H3 Contrasts (`10` seeds × `27` canonical groups, hierarchical bootstrap):**
  - **H2 Primary (`L2_Teacher_AlignedCKA vs L2_Teacher_None`):** **`+0.18 pp` `[-4.74, +5.57]`** (`family_id`: `+0.08 pp [-4.46, +4.30]`) — **FAILED**.
  - **H2 Primary (`L2_Teacher_AlignedCKA vs L2_Teacher_ShuffledCKA`):** **`+1.91 pp` `[-2.83, +6.69]`** (`family_id`: `+1.48 pp [-1.88, +4.61]`) — **FAILED**.
  - **H2 Secondary (`L2_Teacher_AlignedCKA vs L2_Teacher_ClassShufCKA`):** **`-1.87 pp` `[-6.78, +3.67]`**.
  - **H2 Co-Primary (`L2_Oracle_AlignedCKA vs L2_Oracle_None` / `L2_Oracle_ShuffledCKA`):** **`+0.72 pp` `[-5.45, +7.04]`** / **`-2.09 pp` `[-6.81, +2.15]`** — **FAILED** (even with zero teacher label error, aligned CKA did not outperform exact shuffled CKA!).
  - **H3 Secondary Interaction DiD (`(L2_TAligned - L2_TShuf) - (L0_TAligned - L0_TShuf)`):** **`-0.45 pp` `[-7.31, +6.26]`** — **NULL**.
  - *(Scope note: `B3_ETBC` sensory features encode physical properties directly, so `A8_NONLINEAR_POOLED` reached `96.64%` and `L2` reached `~90%` from behavior alone — leaving little headroom for auxiliary depth-geometry CKA to add compositional structure.)*
- **Frozen-Artifact Lesions on `B3_ETBC` (`locked_holdout_ood`, 95% CIs):** All tested arms showed **large, statistically reliable reception dependence** (`no_reception` drop: `L2_Teacher_None +25.59 pp [+15.83, +35.28]`, `L2_Teacher_AlignedCKA +19.31 pp [+9.94, +29.03]`, `L2_Oracle_None +14.32 pp [+7.55, +21.97]`, `L0_Teacher_AlignedCKA +14.29 pp [+6.02, +23.48]`) and positive slow-trace dependence (`+5.86` to `+8.59 pp` on teacher arms, CIs > 0).
- **Disjoint Online Reversal on `B3_ETBC` (`192` feedback steps/seed, `4` adaptation modes, state reset per episode):**
  - `frozen`: `post_affected = 2.5%–13.1%` (`pre_affected = 93.1%–97.5%`).
  - `readout_only`: recovers `post_affected` to **`55.0%–81.2%`** with unaffected drop `-0.83 to +2.29 pp`.
  - `full_local`: recovers `post_affected` to **`57.5%–83.1%`** (unaffected drop `-0.62 to +1.46 pp`).
  - **`internal_only` (readout `V_out`/`b_out` verified 100% byte-exact frozen across all seeds!):** `post_affected = 4.4%–8.8%` (essentially zero recovery despite `3.39–4.56` cumulative post-clip internal update norm) while degrading unaffected accuracy from `95%–98%` to `78.8%–92.1%`. **Conclusion:** Current three-factor `local_adapt_step` relies almost exclusively on readout plasticity, not internal rule revision.

---

## 5. Closeout Decision & Scientific Implications

- **Decision:** Clean, fully audited pilot (**`13.55 min` wall, `166,528` verified raw rows, `170/170` teacher-free & C++20 CLI certified seeds, enforced teacher competence gate**). **H1, H2, and H3 are clean NEGATIVE / NULL results** under the tested regimes — **do NOT scale to an overnight campaign**.
- **Actionable Scientific Findings for Future Work:**
  1. **Long-delay state retention is the dominant temporal bottleneck** on `CDMR` (`id_long` `~45%` vs `id_short` `~99%`), not additive vs bilinear local drive.
  2. **Partial sensory aperture (`PA-XOR`) cleanly demonstrates physically necessary inter-unit communication** (`98.4%` vs `58.6%`, `10/10` vs `0/10` above the `75%` analytical barrier); future work should test *dynamic multi-channel binding* with per-tick random packet permutation to isolate true receptor-ligand selectivity.
  3. **Static final-token depth-profile CKA from a 100%-competent teacher did not improve OOD generalization** beyond behavior-only distillation or exact geometry-only shuffles on `B3_ETBC` (`+0.18 pp` / `+1.91 pp`, CIs spanning 0).
  4. **Local internal plasticity without readout updates (`internal_only`) failed to revise local causal rules** (`4.4%–8.8%` vs `55.0%–81.2%` `readout_only`), pointing directly to the need for genuine internal credit-assignment or structural/attractor plasticity mechanisms rather than simple eligibility-gated bias shifts.
