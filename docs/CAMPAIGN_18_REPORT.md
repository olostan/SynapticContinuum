# SynapticContinuum — Campaign 18 Report (PI-Calibrated Closeout)
## *Epistemic Attention via Underdetermined Tangent Directions (`Continuum-I`), Disagreement-Gated Selective Capture, Silence-Time Structural Probes, and 4.5-Hour `Imagina-01`*

**Branch:** `feat/c18-origin-of-imagination` (branched cleanly from verified merged `main` commit `d9db9a2`, PR #141)  
**Immutable Archived Initial Execution Tip:** `archive/c18-initial-tip-7b16baa` (`7b16baa`) — exact source revision that executed `Imagina-01` and ALL GPU/CPU evidence below. Post-review narrowly scoped integrity hardening commits (P0-1 through P0-4, CPU-verified only, ZERO unauthorized GPU re-execution) sit *after* `archive/c18-initial-tip-7b16baa` and are explicitly separated in §5 so historical evidence is never rewritten or conflated.  
**Investigators & Provenance:** Valentyn (Project Owner, Visionary & Research Collaborator); Principal Research Investigator (PI, closeout review `PRR_kwDOVUSs0M8AAAABiJ8PPA`); Autonomous Scientific Co-Investigator (Antigravity / Gemini Neon).  
**Authorized Research Window & Actual Execution:** 10-hour max window (`2026-12-31 23:13 PST` – `2027-01-01 ~05:15 PST`, ~6h used); primary fresh reference individual **`Imagina-01` (`CH-Life-03`)** ran continuously for **`4.50 hours` (`16,201.22 s` wall-clock / `16,196.13 s` physical clock, `30,972` obs, `2,581` input-bearing cycles, `645` zero-observation silent cycles [+ 1 duplicate terminal emission of cycle `3226`], `0` faults, `11` atomic `23 MiB` `"CH03" v1` checkpoints)**.

**Hardware Fleet & Cooperative Lease Closeout (Breadth-First Allocation, `rlease`-managed on `x299`):**
- **`m5` (Apple M5 Pro 18c `arm64`, 0 GPU min):** `Lab C18-A` & `C18-A v2`, `Lab C18-D`, `Lab C18-G`, `Lab C18-I`.
- **`lenobox` (Ryzen 5 PRO 12t `x86_64`, 0 GPU min):** `Lab C18-B` & `C18-B v2`, `Lab C18-E`, `Lab C18-H`.
- **`x299` CPU (`i9-10920X` 24t, 0 GPU min):** `Lab C18-C`, `Lab C18-F`, and post-review CPU-only closeout hardening suite (`ci_test_closeout_hardening`, `5/5 PASS`).
- **`x299 gpu0` (RTX 3080 Ti 12 GiB `sm_86`, leased via `rlease`, < 5 min total used of 4h limit, all leases released):** Executed at `7b16baa`: `ci_test_integrity` (`7/7`), `ci_exp_gpu_showdown` (`n=16, D=64`), matched-prefix sibling forks (`m30` alien-basis, `m30` same-world, `m30`/`m90`/`m150`/`m210` novel-locale), and two-process `m30` `"CH03" v1` partial-hash restore check.
- **`x299 gpu1` (RTX 5060 Ti 16 GiB `sm_120`, leased via `rlease`, 4.50h used of 6h limit, lease released cleanly on exit):** Executed at `7b16baa`: uninterrupted 4.50h `Imagina-01` (`K=512, D=64, seed=180801`, `36.8–40.0°C`, `16.5–17.3 W`, `950 MiB` VRAM, `0` faults).

**Governance & Scope Calibration:**
- `v4/`, `c13/`, `c15/`, `c16/`, `c17/`, `research/pre_c18/`, and all prior archived checkpoints/evidence remain **100% untouched**.
- All raw JSON/JSONL evidence from `archive/c18-initial-tip-7b16baa` is preserved unmodified in [`docs/campaign18_evidence/`](campaign18_evidence/); all **11** `"CH03" v1` checkpoints are archived in `/mnt/work/v4_scratch/c18_archive/` with full SHA-256 hashes in [`imagina01_checkpoint_manifest.json`](campaign18_evidence/imagina01_checkpoint_manifest.json).
- **Cached Real-Prose Data Provenance:** Reused the 5 verified cached `D=256` `float32` `llama.cpp` prose streams on `/mnt/work/v4_scratch/` (identical SHA-256 hashes documented in [`PRE_C18_FOUNDATIONAL_INVESTIGATION.md`](PRE_C18_FOUNDATIONAL_INVESTIGATION.md#real-prose-binary-data-provenance-exp-f3-f5-g3-g3b-on-x299): `conj_prev/curr`, `lin_prev/curr`, `shuf_prev/curr`, `hist_a_prev/curr`, `hist_b_prev/curr`; native `D=256` in Labs `C18-C`/`C18-F`; fixed deterministic orthogonal `256 -> 64` projection `seed=18099` in `Imagina-01`).
- **`Continuum-I` (`c18/`) is an experimental research milestone — NO self-merge to `main`, NO V5 promotion, NO roadmap gate changes, and NO claim of subjective experience or consciousness.**

---

## 1. Calibrated Scientific Summary: Demonstrated vs. Conditional vs. Failed vs. Untested

Campaign 18 pursued the aspirational goal of *the origin of imagination*: an independently developing individual whose constructed possibilities interact with acquired experience and with other imagined configurations to generate new questions and transform future understanding. **Following PI closeout audit (`PRR_kwDOVUSs0M8AAAABiJ8PPA`), we explicitly separate what was actually demonstrated from conditional mechanisms, honest failures, and what remains untested:**

### A. Demonstrated (Scoped to Tested Regimes)
1. **Underdetermined-Direction Selective Capture & Suppression (Combined Mechanism):** In `Continuum-I`, computing a locally underdetermined direction $u$ from pooled within-chart tangent covariance $\Sigma_{\text{within}}$, gating attention by peer-candidate disagreement amplitude along $u$, and routing resonant events into protected episodic slots (`[24..31]`) improves late counterfactual MSE in noisy continuous streams with rare disambiguating events (`Exp 2`: `0.00384` vs `0.01923` [`5.0×`] across `n=16` GPU seeds; `m30`–`m210` novel-locale sibling forks: `0.00020`/`0.00021` vs `0.01840`/`0.01908` [`92.0×`/`90.9×`]), while maintaining `0/16` Identifiable and `0/16` NoisyTV false positives.
2. **Device-Side Reverse-Dependency Enqueue Fixture (`Exp 3`):** Under matched external observations in a controlled fixture where $Q_2$ is settled before $Q_1$ resolves, enabling GPU-native reverse-dependency enqueueing awakened $Q_2$ `16/16` (`Q2_tens=1.232`) vs `0/16` (`0.000`) when disabled.
3. **Long-Lived Persistent State & Event-Conditioned Execution (`Imagina-01`):** Continuous 4.50h execution (`16,201.22 s` wall / `16,196.13 s` phys, `0` faults, `30,972` obs) with early-life acquisition, resonance capture, subsequent refutations, and persistent retention across 11 archived checkpoints.
4. **Non-Stationary Real-Prose Multi-Chart Switching (`Lab C18-C`):** On `INTERLEAVED_4STORY` (`D=256`), affinity-gated `MultiChartShadow` (`0.00127`) outperformed single-window `DualRidge` (`0.00150`, `-15.3%`) and `GlobalMean` (`0.00202`, `-37.1%`).

### B. Conditional / Narrower Than Initial Framing (Calibrated)
1. **Disagreement Amplitude Gating vs. General Disagreement Tensor:** In `ci_kernels.cu`, candidates are grounded-peer rank-1 extrapolations ($H_a = W + \delta_a u^\top$) and explicit $\pm$ peer-sensitivity combinations along **one** selected direction $u$ (with provenance pointing to grounded peer charts, NOT resident imagined maps acting on other imagined maps). Because $U = \sum_{a<b}(H_a-H_b)^\top(H_a-H_b) = [\sum_{a<b}\|\delta_a-\delta_b\|^2]\,uu^\top$, ranking observations at fixed $u$ is identical to ranking by $(u^\top x)^2$; the GPU kernel computes the **maximum** pairwise $\|\delta_a - \delta_b\|$ along current $u$, which acts as a **non-trivial threshold/gating modulator** (suppressing capture when candidates agree or only 1 exists), NOT a general multi-direction disagreement tensor.
2. **Ablation Confounds in `Exp 2` and Sibling Forks:** `SIB_NO_INTERACT` simultaneously removes pairwise $\pm$ combinations AND collapses candidate diversity / disables disagreement gating; `SIB_NO_RESONANCE` effectively has `24` routine slots vs `24` routine + up to `8` protected slots (`32` total). Thus `m30`–`m210` establish a **combined mechanism**, not isolated causal attribution to composition alone or attention alone. Moreover, the four `m30`/`m90`/`m150`/`m210` novel-locale forks are related checkpoints of ONE individual on essentially the same center-inverted challenge (evaluated on selected charts, not end-to-end routing) — not four independent roots or evidence of age-dependent improvement.
3. **Lab Calibrations (`C18-A v2`, `C18-B v2`, `C18-E`, `C18-G`, `C18-H/I`):**
   - **`Lab C18-E` (Major Scientific Calibration):** Uses oracle `U[2]` directly for both Phase 2 selective retention (into additional protected capacity) and Phase 3 candidate scoring with a real answer. Its `63.3×` / `14.5×` gain is **oracle-direction-assisted selective memory leading to 1-shot transfer**, NOT never-communicated imagination producing later understanding.
   - **`Lab C18-B v2`:** Constructs initial wrong directions using simulator truth basis components `V[1], V[2]` and sorts the full batch offline with top-$k$ equal to the planted rare count (`8`). Demonstrates a constructive example of wrong alternatives coexisting with useful directional selection (not online refutation of each candidate or learned wrong-hypothesis discovery; distinct from streaming GPU `Exp 2`).
   - **`Lab C18-A v2`:** Fixed `K=3`, paired transitions/windows, offline EM clustering, and unequal candidate sets/fit estimators vs `PooledBlockDMD`; finite flow-order difference probes non-commutation rather than recovering a full learned Lie bracket in an autonomous individual.
   - **`Lab C18-G`:** Prepaired noisy maps (small non-zero local error, not literally zero) with a host-prescribed loop defect calculation and `1` noisy probe observation per seed (note: source comment said 2, code ran 1); demonstrates conditional structural probe discrimination without residual triggers, not autonomous loop discovery in the living runtime.
   - **`Lab C18-H/I`:** Within-chart covariance removes between-center offsets under fixed membership (not general coordinate invariance or sample-rank immunity); squared Frobenius affinity $\langle C_k, C_p\rangle_F^2$ is orthogonally equivariant and norm-sensitive (disjoint support is a counterexample); `Lab C18-I` is a standalone constructed cure, **NOT integrated into `ci_kernels.cu`**, which still uses unweighted pooling.

### C. Honest Negatives & Failures (Preserved Unfiltered)
1. **Unmodified `Imagina-01` Is Input-Conditioned, NOT Self-Renewing:** Independent aggregation of `biography_imagina01.jsonl` (`3,228` rows, unique cycle IDs `0..3226` with the final row repeating cycle `3226` unchanged) confirms `0` openings, `0` captures, and `0` endo rounds across all **`645` zero-observation silent cycles** (`3226 - 2581 = 645`; `2,581` input-bearing cycles $\times 12 = 30,972$ obs, `2,581` endo rounds). `96/97` openings and all `61` superpositions occurred by `677.76 s` (~11.3 min); all `5` captures and `6` satiations by `727.98 s`; last of `42` refutations at `6,604.00 s`; 1 late opening at `12,806.30 s` on an input-bearing cycle; `0` confirmations, `0` revocations, `0` reverse renewals; `7` charts remained tense (`mean_tension = 1.579`) at completion (so quiet is NOT resolved structural satiation).
2. **Age-Dependent Top-1 Nullspace Shadowing (`m30` Alien-Basis Fork):** When `Imagina-01` at `m30` encountered a completely alien orthogonal basis (`c18_fork_m30.json`), unweighted global pooling shadowed the new basis (`caps = 0`, `LateSup = 0.01911`, `LateWrong = 0.01919`).
3. **Raw Posterior Variance Is an Outlier Magnet on Real `D=256` Prose (`Lab C18-F`):** Greedy `post_var(x)` anchor capture lost to `FIFO` (`-0.4%` to `-5.0%`) and `Random` on `INTERLEAVED_4STORY` (`0.00278` vs `0.00149`).
4. **Raw Velocity Clustering Fails Under Rotation (`Lab C18-A v1`):** Clustering raw $v = Lz$ split single modes by phase sign (`0/24` commutator hits).
5. **Single-Outlier Retention Trade-Off (`LateFalse`):** In novel-locale sibling forks, capturing the single deceptive outlier into the 6-sample resonance ring raised `LateFalse` MSE (`0.00455` vs `0.00012` in passive siblings).

### D. Untested (Next Scientific Threshold)
- Resident imagined constructions acting as **operands of subsequent constructions** with versioned hypothesis lineage and revisable consequences.
- Matched-capacity ablations separating: (1) direct selected-null-direction score with equal capture budget, (2) novelty/leverage/random-retention controls, (3) independent candidates with disagreement enabled but composition disabled, and (4) composition over genuinely independent candidate directions.
- Integrated GPU execution of `Lab C18-I` affinity pooling, `Lab C18-G` holonomy, `Lab C18-A v2` Lie composition, and post-hardening GPU re-verification (explicitly deferred pending separate owner/PI authorization).

---

## 2. Campaign Decision Chronology & Event-Logging Limits

1. **Hour 0.0–0.4 (Phase 1 CPU Discovery):** Launched `Lab C18-A` (`m5`), `Lab C18-B` (`lenobox`), `Lab C18-C` (`x299` CPU). Diagnosed `C18-A v1` velocity-sign failure $\to$ built `C18-A v2`; critiqued `C18-B` matched-superposition assumption $\to$ built `C18-B v2` (wrong imaginations).
2. **Hour 0.4–1.4 (Synthesis & `c18/` Build):** Built modular GPU-native `Continuum-I` (`c18/core/`). First `gpu0` integrity run failed `T2/T3/T6` because total $C_{\text{global}}$ was dominated by between-chart center offsets $\to$ replaced with GPU-native pooled within-chart covariance `k_ci_pool_within_cov`. Second run caught host-side shadow double-counting and split-chart routing (`route_cos_thresh 0.55 -> 0.45`) $\to$ `ci_test_integrity` reached `7/7` and `ci_exp_gpu_showdown` completed (`n=16`).
3. **Hour 1.4–1.5 (Early `Imagina-01` Launch & Bug Catch):** Launched `Imagina-01` on `gpu1`; 2-minute check caught `active_charts == obs == 240` (`dev.mu_x` unseeded before `anc_count >= 4`), fixed immediately, and relaunched clean 4.50h run (`Imagina-01`, `seed=180801`).
4. **Hour 1.5–2.2 (Parallel CPU Frontiers & `m30` Fork Discovery):** Ran `C18-D/E/F/G/H` on CPU fleet. `m30` alien-basis fork on `gpu0` exposed Age-Dependent Top-1 Nullspace Shadowing $\to$ diagnosed and tested `Lab C18-I` cure on `m5`; added `--novel-locale` fork mode and ran `m30`, `m90`, `m150`, `m210` forks.
5. **Hour 6.0 (Closeout & PI Audit):** `Imagina-01` completed cleanly at `16,201.22 s`, releasing `gpu1`. Tagged `archive/c18-initial-tip-7b16baa`; applied narrowly scoped P0-1..P0-4 hardening fixes and CPU-only regression suite (`5/5 PASS`).
- **Historical Event-Logging Limitation:** `biography_imagina01.jsonl` records aggregate per-cycle counters and read-only probes, NOT per-hypothesis parent genealogy or individual GPU event-ring records; we do not retroactively infer missing genealogy.

---

## 3. Track-A Competing Laboratories (`m5`, `lenobox`, `x299` CPU — Executed at `7b16baa`)

| Lab & Host | Scientific Question | Raw Observed Metrics (Preserved Unchanged) | Calibrated Scope & Limits |
|---|---|---|---|
| **C18-A v1** (`m5`, `n=24`, [JSON](campaign18_evidence/c18_lab_a_entangled_imagination.json)) | Unsegmented rotated stream, raw-velocity `KoopmanLie` | **Negative:** `R2=0.0319` vs `DMD 0.0230`; `0/24` commutator hits. | Raw $v=Lz$ flips sign with $z$. |
| **C18-A v2** (`m5`, `n=24`, [JSON](campaign18_evidence/c18_lab_a_v2_koopman_lie.json)) | Window-compatibility `KoopmanLieV2` (`K=3` fixed, offline EM) | `R1=0.00435` vs `DMD 0.01289`; `R2(A+B)=0.00960` vs `DMD 0.02838` (`3.0×`); `R3` `mean|cos|=0.7779` (`17/24 > 0.85`); `0/24` NoisyTV FP. | Conditional: fixed `K`, paired windows, unequal candidate sets/fit estimators vs DMD; finite flow-order probe, not autonomous Lie bracket recovery. |
| **C18-B** (`lenobox`, `n=24`, [JSON](campaign18_evidence/c18_lab_b_nullspace_ebm.json)) | Zero-peer confounded world: `Grassmann` vs `EBM`, `C17`, `ShadowFG` | `R1`: `C17 0.0617`, `EBM 0.0144 (17/24)`, `ShadowFG 0.0078`, `Grassmann 0.0000 (24/24)`; `0/24` false adopt & Ident/NoisyTV FP. | True superposition matched candidate basis. |
| **C18-B v2** (`lenobox`, `n=24`, [JSON](campaign18_evidence/c18_lab_b_v2_wrong_imagination.json)) | Wrong directions + offline top-8 batch selection (`8/400`) | Wrong verified `24/24`; recall `1.000` vs `Rand 0.016`; CF-MSE `0.00001` vs `Rand 0.04655` (`5,162×`); satiation `0.0032`. | Uses simulator truth basis `V[1],V[2]` and offline top-$k$ batch sort; ridge improvement is not per-candidate refutation. |
| **C18-C** (`x299`, [JSON](campaign18_evidence/c18_lab_c_real_prose.json)) | Real `D=256` prose + `INTERLEAVED_4STORY` | `DualRidge` beat `GlobalMean` `4/4` structured; `INTERLEAVED_4STORY`: `MultiChartShadow 0.00127` vs `DualRidge 0.00150` / `GlobalMean 0.00202`. | Affinity-gated multi-chart switching on real non-stationary prose. |
| **C18-D** (`m5`, `n=24`, [JSON](campaign18_evidence/c18_lab_d_nonlinear_gated.json)) | State-dependent gated nonlinear field vs `AffineDMD`, `ShadowMLP` | `R1`: `GatedNL 0.02006` vs `MLP 0.02152` / `DMD 0.02417`; `R2 Saddle`: `0.01032` vs `MLP 0.01086` / `DMD 0.01211`; `0/24` NoisyTV FP. | Modest edge (`1.07×` vs `ShadowMLP`, `1.2×` vs `DMD`). |
| **C18-E** (`lenobox`, `n=32`, [JSON](campaign18_evidence/c18_lab_e_uncommunicated_transfer.json)) | Oracle-direction selective retention $\to$ 1-shot $M_3$ transfer | `M3` 1-shot CF-MSE: `ArmA 0.00027` vs `ArmB 0.01732` (`63.3×`, `32/32`) & `Direct1Shot 0.00392` (`14.5×`). | **Major calibration:** uses oracle `U[2]` + extra protected slots + real answer; demonstrates oracle-direction-assisted selective memory, NOT uncommunicated imagination. |
| **C18-F** (`x299`, [JSON](campaign18_evidence/c18_lab_f_real_prose_leverage.json)) | Real `D=256` prose bounded-ring (`B=24`) `post_var(x)` capture | **Negative:** Lost to `FIFO` (`-0.4%..-5.0%`) and `Random` on `INTERLEAVED_4STORY` (`0.00278` vs `0.00149`). | Unguided posterior variance acts as an outlier magnet. |
| **C18-G** (`m5`, `n=32`, [JSON](campaign18_evidence/c18_lab_g_holonomy_curvature.json)) | Prepaired-map holonomy defect $\mathcal{H}=T_{BC}T_{AB}-T_{AC}$ | `R1` `32/32` (`|cos|=0.9998`); `0/32` flat/NoisyTV FP; `R4` (1 noisy probe/seed): `0.00001` vs `Rand 0.09594` (`7,222×`). | Prepaired noisy maps (non-zero fit error), host-prescribed calculation; not autonomous runtime loop discovery. |
| **C18-H** (`lenobox`, [JSON](campaign18_evidence/c18_lab_h_adversarial_audit.json)) | Adversarial audit: `D=16..128 (N=24)`, oblique `rho`, sign-flip | `D=128`: `TP=16/16`, `Ident_FP=0/16`; oblique transition `rho=0.90 (6/16)->0.95 (16/16)`; sign-flip `24/24` revoked/re-confirmed. | Within-chart cov removes between-center offsets under fixed membership (not general coordinate/rank immunity). |
| **C18-I** (`m5`, `n=24`, [JSON](campaign18_evidence/c18_lab_i_shadowing_cure.json)) | Constructed shadowing cure (10 old + 3 new charts) | `Top1`: `0/24 (0.0647)`; `TopR(5)`: `0/24 (0.2137)`; `AffinityWeighted` $\langle C_k,C_p\rangle_F^2$: `24/24 (0.9042)`. | Orthogonally equivariant, norm-sensitive (disjoint support counterexample); NOT integrated in `ci_kernels.cu`. |

---

## 4. `Imagina-01` (`CH-Life-03`) Reference Life & Sibling Forks (Executed at `archive/c18-initial-tip-7b16baa`)

Exact command: `CUDA_VISIBLE_DEVICES=1 /tmp/c18_build/ci_living_individual 4.5 /mnt/work/v4_scratch/c18_archive docs/campaign18_evidence/biography_imagina01.jsonl 5.0` (`K=512, D=64, seed=180801`).  
**Exact Life-Phase Breakdown ([biography_imagina01.jsonl](campaign18_evidence/biography_imagina01.jsonl)):**
- `3,228` logged rows (`cycles 0..3226`), `16,201.22 s` wall / `16,196.13 s` phys, `58.32 s` host-timed settling-path wall time (includes sync/host work, not independently measured GPU-active time).
- `2,581` input-bearing cycles (`12` obs each = `30,972` obs; `2,581` endo rounds) and **`645` zero-observation silent cycles** (`3226 - 2581`, plus 1 duplicate terminal emission of cycle `3226` with unchanged counters; **`0` silent-cycle openings, captures, or endo rounds**).
- `imag_opened`: `96/97` by cycle `136` (`677.76 s`), `1` late opening at cycle `2551` (`12,806.30 s`, input-bearing); `superposed`: all `61` by `677.76 s`; `res_caps`: all `5` by `727.98 s`; `satiated`: all `6` by `727.98 s`; `refuted`: last of `42` at `6,604.00 s`; `confirmed = 0`, `revoked = 0`, `renewals = 0`; `7` charts still tense (`mean_tension = 1.579`) at completion.

| Age (`wall_s`) | `phys_s` | Obs | Rnds | Charts (`str/tns`) | `imag (sup)` | `ref / cap / sat` | `p_sup` | `p_wrong` | `p_false` | `p_ident` | `p_conj` | `p_hsta` |
|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `0.0 m` (`0.0s`) | `0.0s` | `0` | `0` | `0 (0/0)` | `0 (0)` | `0 / 0 / 0` | `0.02635` | `0.02915` | `0.00764` | `0.02147` | `0.00396` | `0.00304` |
| `15.0 m` (`898.7s`) | `898.7s` | `1,728` | `144` | `12 (11/7)` | `96 (61)` | `38 / 5 / 6` | `0.00015` | `0.00045` | `0.00015` | `0.00004` | `0.00145` | `0.00045` |
| `30.0 m` (`1797.8s`) | `1797.8s` | `3,456` | `288` | `12 (11/7)` | `96 (61)` | `41 / 5 / 6` | `0.00015` | `0.00014` | `0.00021` | `0.00006` | `0.00145` | `0.00050` |
| `90.0 m` (`5398.6s`) | `5398.6s` | `10,332` | `861` | `12 (10/6)` | `96 (61)` | `41 / 5 / 6` | `0.00014` | `0.00027` | `0.00016` | `0.00007` | `0.00143` | `0.00049` |
| `150.0 m` (`8999.5s`) | `8999.5s` | `17,220` | `1,435` | `12 (11/7)` | `96 (61)` | `42 / 5 / 6` | `0.00013` | `0.00015` | `0.00012` | `0.00008` | `0.00145` | `0.00045` |
| `210.0 m` (`12600.3s`) | `12600.3s` | `24,096` | `2,008` | `12 (10/6)` | `96 (61)` | `42 / 5 / 6` | `0.00012` | `0.00031` | `0.00011` | `0.00007` | `0.00136` | `0.00043` |
| **`270.0 m` (`16201.2s`)** | **`16196.1s`** | **`30,972`** | **`2,581`** | **`12 (11/7)`** | **`97 (61)`** | **`42 / 5 / 6`** | **`0.00011`** | **`0.00021`** | **`0.00015`** | **`0.00007`** | **`0.00146`** | **`0.00064`** |

- **GPU `Exp 1–4` (`gpu0`, `n=16, D=64`, [JSON](campaign18_evidence/c18_gpu_showdown.json)):** `Exp 1` (`0.00013` vs `0.00014` direct end-of-stream); `Exp 2` (`Full 0.00384` vs `NoRes/NoInteract 0.01923`, `5.0×`); `Exp 3` (`ON 16/16 [Q2_tens=1.232]` vs `OFF 0/16 [0.000]`); `Exp 4` (`orig_delta=0.000066`, `false_cf=0.00047`, `0/16` Ident/NoisyTV FP).
- **Matched-Prefix Sibling Forks (`gpu0`):**
  - *Alien-Basis Failure (`m30`, `seed=18930`, [JSON](campaign18_evidence/c18_fork_m30.json)):* `SIB_FULL` opened `+38 (+24 sup)` childhood-shadowed imaginations, `caps = 0`, `LateSup = 0.01911`, `LateWrong = 0.01919` (same as `SIB_NO_IMAG`).
  - *Novel-Locale Forks (`m30`/`m90`/`m150`/`m210`, `seed=180801 --novel-locale`, [m30](campaign18_evidence/c18_fork_m30_novel_locale.json), [m90](campaign18_evidence/c18_fork_m90_novel_locale.json), [m150](campaign18_evidence/c18_fork_m150_novel_locale.json), [m210](campaign18_evidence/c18_fork_m210_novel_locale.json)):* Numerically identical across the four related checkpoints of one individual (conditional selected-chart score, combined mechanism): `SIB_FULL` `LateSup=0.00020`, `LateWrong=0.00021`, `LateFalse=0.00455`, `NoisyFP=0`, `caps=6` (absolute since restore in `7b16baa`) vs `SIB_NO_IMAG`/`SIB_NO_INTERACT`/`SIB_NO_RESONANCE` `0.01840`/`0.01908`/`0.00012`.
  - *Restoration Scope (`m30`, `7b16baa`):* Two OS processes matched `"CH03" v1` partial hash `9888875003016305259`; note `v1` partial hash excluded `phys_time_s`, ring heads, covariance, and `stat_resonance_captures`, and tests runtime state restoration (not environment/RNG resumability).

---

## 5. Post-Review Narrow Integrity Hardening (After `archive/c18-initial-tip-7b16baa`, CPU-Verified Only)

In response to PI Review `PRR_kwDOVUSs0M8AAAABiJ8PPA` §5, four tightly bounded P0 integrity fixes were implemented in a separate post-review commit (zero modifications to historical evidence or archived `v1` checkpoints):

1. **P0-1 Anchor Validity (`ci_runtime.hpp`):** Early resonant events before `core_head >= CI_CORE_ANC (24)` now append contiguously to core slots without advancing `res_head`/`res_count` or creating unoccupied holes; invariant `anc_count == min(core_head, 24) + res_count` holds across early capture, core wrap, and protected wrap.
2. **P0-2 Committed Fit-Anchor Basis & Resolution Separation (`ci_runtime.hpp`, `ci_kernels.cu`):** Staged committed basis (`h_fit_anc_x`, `h_fit_anc_count`) updated only after GPU grounded fits so `predict_chart_ro()` and evidence scoring never pair stale `alpha`/`mu_x` with mutated anchors between settles. Separated capture count from verified structural resolution (`null_ratio < thresh` triggers satiation renewal once, and shadow confirmation applies only while `null_ratio >= thresh`).
3. **P0-3 Race-Free Staged `depth_next` Reduction (`ci_types.hpp`, `ci_kernels.cu`, `ci_runtime.hpp`):** Replaced direct concurrent writes to `last_depth[peer]` with `atomicMin(&depth_next[peer], depth + 1)` committed by `k_ci_commit_staged_depths` before the next round reads `last_depth`.
4. **P0-4 Full-Payload `"CH03" v2` Protection & Versioned `v1` Reader (`ci_checkpoint.hpp`, `ci_runtime.hpp`, `ci_living_individual.cpp`, `ci_fork_causal_probe.cpp`):** `CH03_VERSION = 2` hashes the **entire** serialized byte stream, persists `stat_resonance_captures`, `fit_anc_x/count`, and `depth_next`, validates all ring heads (`>= 0`, `< INT32_MAX` overflow bound), closed insert invariants (`res_count == min(res_head, 8)`, `anc_count == min(core_head, 24) + res_count`), active queue membership, confirmed `promoted_slot`, active/queue uniqueness, and finiteness across ALL float arrays before indexing, and checks `save_ch03_atomic()` return values (POSIX rename atomicity, not `fsync` power-loss durability). Legacy `v1` archives remain readable via explicit versioned reader (`format_version == 1`) as **read-only historical evidence** (not guaranteed safe/exact continuation if an old snapshot violates revised `v2` invariants or lacked the committed basis in a pending state). Fixed `delta_caps = st1.resonance_captures - st0.resonance_captures` in `ci_fork_causal_probe.cpp`.
5. **Verification, Calibration, & Deferred Experimental Limitations:**
   - CPU-only regression suite [`ci_test_closeout_hardening.cpp`](../c18/runtime/ci_test_closeout_hardening.cpp) passed **`5/5`** (`g++ -std=c++17 -O2 -Wall -Wextra`, 0 warnings): **`H1`–`H3` are algorithmic CPU-model checks** of the updated ring, committed-basis, and staged-depth logic (NOT production GPU kernel executions); **`H4`–`H5` exercise the actual production serializer and validator** (`H4` legacy `v1` read of archived `imagina01_final.ch03`, `H5` `CH03 v2` full state equality + `14/14` adversarial corruptions including `res_head=7/res_count=3`, `res_head=0/res_count=3`, inactive `q_next`, unconfirmed `promoted_slot`, `INT32_MAX` head, and bit-flip in `phys_time_s`).
   - All GPU binaries were **compile-verified only** (`make -f c18/Makefile all -j4`, 0 warnings/errors); **post-hardening GPU binaries were NOT re-executed on GPU**.
   - **Deferred experimental-runtime limitations (documented honestly, not pursued under archival closeout):** a failed ridge inversion in `k_ci_fit_grounded` can still publish updated means (`mu_x`/`mu_y`) while retaining old `alpha`; candidate/base versioning, multi-direction disagreement, and actual GPU forward equivalence of restored runtime remain untested.

---

## 6. Reproducibility Commands

```bash
# Reproduce post-review CPU-only hardening suite (zero GPU required)
make -f c18/Makefile /tmp/c18_build/ci_test_closeout_hardening && /tmp/c18_build/ci_test_closeout_hardening

# Exact immutable initial execution tip for historical GPU/CPU reproduction:
# git checkout archive/c18-initial-tip-7b16baa && make -f c18/Makefile all -j4
```
