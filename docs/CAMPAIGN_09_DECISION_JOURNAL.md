# SynapticContinuum V4 — Campaign 09 Decision Journal ("The Growing Individual")

**Issue:** [#122](https://github.com/olostan/SynapticContinuum/issues/122)  
**Branch:** `feat/v4-dev-campaign-09` (from `main` @ `cc37856f778f466799bd0cdad9524cbf5507af12`)  
**Started:** 2026-12-27 18:30 PST (4-hour authorized research window → hard closeout budget ~22:30 PST)  
**Co-Investigator:** Autonomous Scientific Co-Investigator (Antigravity / Gemini Neon, delegating parallel Track A/B/C experiments to Gemini Helium workers where helpful)  
**Hardware Fleet Verified at Launch:**
- `x299` (`i9-10920X` 12c/24t, 62 GiB RAM):
  - `cuda:0` — RTX 3080 Ti (`sm_86`, 12 GiB VRAM, completely free, 37°C)
  - `cuda:1` — RTX 5060 Ti (`sm_120`, 16 GiB VRAM, 32 MiB L2, ~12.5 GiB free; external hearthmind worker ~396 MiB untouched)
- `m5` (`mac.lan`, Apple M5 Pro, 18 cores, 64 GiB unified) — reachable
- `lenobox` (Ryzen 5 PRO 5650GE, 12t CPU) — reachable

---

## D001 — Forensic Diagnosis of Post-C08 Live Runtime & Real Corpus Geometry (`2026-12-27 18:37 PST`)

### 1. Code-Level Diagnosis (`v4/runtime/significance_field.cpp`, `continuum_engine.cpp`)
Inspecting `V4SF v11` (`cc37856`) revealed **why** C08's impressive silence counters (`104` durable slots, `8` chained discoveries, `126` meta-ops, `LawTV = 0.323`) produced **zero live forecast improvement** on unseen `storyworld_c05` (`FORK_SELF_30M 0.3891` vs `FORK_SHAM2SELF_30M 0.3892`, both trailing `COLD_FRESH_C05 0.3585`):

1. **Epistemic-Perceptual Disconnect (Write-Only Silence Structures):**
   - `durable_bank[128]`, `op_nodes[6]`, `asm_subspaces[12]`, and `mitosis_axes[6]` are **never read** by `query_interpretation`, `eval_basis_ops_locked`, `build_cond_vec_locked`, `query_frontier_priority`, or `update_assemblies_locked`.
   - Assembly recruitment (`significance_field.cpp:901`) still uses raw isotropic cosine `dot_n(xf, proto)`.
   - The sole bridge from silence to foreground inference is a single Frobenius-capped linear `256×64` matrix `W_endo_256`, which suffers linear interference across 100+ silent associations and degrades unseen-world predictions.
2. **Empirical Geometry of Real Story Corpora (`c08_clean_multistory`, `storyworld_c05`, `storyworld_c06`):**
   - Measured within-episode transitions directly on real 256D embeddings:
     - **Constant additive shift** (`C08 OpNode` model $x \mapsto x + u$): holdout cosine is nearly zero (`0.0240` on `c08_clean_multistory`, `0.0570` on `storyworld_c05`, `0.1142` on `storyworld_c06`).
     - **Mean reversion** (`-x_prev`): `0.429–0.493` (trivial spherical normalization artifact).
     - **Pure tangential state-dependent (bilinear) transitions** ($x_{\text{prev}} \mapsto \Delta^\perp$): holdout cosine jumps **`~10×`** to **`0.2378`** (`c08_clean_multistory`), **`0.2197`** (`storyworld_c05`), and **`0.2644`** (`storyworld_c06`)!
     - **Cross-corpus structural transfer (`c08_clean_multistory` → 100% unseen `storyworld_c05`):** Top-6 tangential operator subspace captures **`4.99×`** more unseen transition energy than random (`0.1169` vs `0.0234`), and direct bilinear `S → D_orth` achieves **`+0.1071` zero-shot cosine** across completely disjoint stories!
3. **Global-Nap Suppression of Asynchronous Regional Dynamics:**
   - Bank-global `m_sat` hysteresis still pauses all regions simultaneously (~76% of ticks), keeping cross-region waking sparse (`3` in 15m live, `1` in 24h).

### 2. Core Mathematical Invention to Test in Wave 1: *Active Functional Geometry* (`I76`–`I78` candidates)
Instead of constant vector shifts $p \mapsto p + u_m$ that sit in a write-only silence museum:
1. **Bilinear Domain-Coupled Transformation Operators ($A_m = u_m v_m^\top$):** Each operator couples a **receptive domain / applicability direction** $v_m \in \mathbb{R}^D$ (what kinds of states undergo this transformation) with a **tangential effect direction** $u_m \in \mathbb{R}^D$ (orthogonalized against trivial mean-reversion $-x$), extracted during silence via Marchenko-Pastur-gated cross-covariance SVD of $(x_t, \Delta_t^\perp)$.
2. **Acquired Functional Coordinates ("The Operator Lens", $\Phi(x) \in \mathbb{R}^{2M}$):**
   $$\phi_m^{\text{app}}(x) = \langle v_m, x \rangle, \qquad \phi_m^{\text{eff}}(x) = \langle u_m, x \rangle$$
   - Dimension is `0` at birth and **grows** as silence discovers operators and contrastive splits.
   - Enables **functional perception** (grouping unfamiliar states with shared causal affordances even when raw sensory cosine is ~0, and separating superficially similar states that undergo different transformations).
   - Enables **fast, interference-free few-shot adaptation on unfamiliar worlds** via online weighting in low-dimensional $\Phi$-space + sparse content-addressed `durable_bank` readout.
3. **The Operator-Affordance Commutator ($\mathbf{J}_{m,n} = \langle v_n, u_m \rangle$):**
   - Measures during silence whether applying operator $T_m$ moves states **into** ($J_{m,n} > 0$, precondition/unlocker) or **out of** ($J_{m,n} < 0$, inhibitor/resolver) the receptive domain of operator $T_n$.
   - Unlocks unobserved multi-hop causal chains ($T_m \to T_n$) in $O(M^2)$ without brute-force search or symbolic rules, and is **surgically ablatable** (removing $T_m$ or $J_{m,n}$ removes only the dependent capability).

### 3. Wave 1 Fleet Breadth-First Allocation
- **`x299 cuda:0` (RTX 3080 Ti) — Track A (`wave1a_bilinear_commutator.json`):** Controlled $O(64)$-rotated synthetic crucible testing bilinear operators + $\Phi(x)$ functional separation + commutator $\mathbf{J}$ unobserved 2-hop/3-hop unlocking + surgical ablation + unseen-world transfer + isotropic null world vs. `C08_ADDITIVE_OP`, `ONLINE_RIDGE_RAW`, `ONLINE_MLP_2LAYER`, `EPISODIC_KNN`, `SHAM_OP`, `NO_SILENCE`.
- **`x299` CPU / `cuda:1` (RTX 5060 Ti) — Track B (`wave1b_real_phi_transfer.json`):** Real-corpus transfer test (`c08_clean_multistory` → 100% unseen `storyworld_c05` AND reverse `storyworld_c05` → `c08_clean_multistory`): does bilinear silence development + $\Phi$-space online adaptation + sparse durable readout beat `C08_ADDITIVE`, `SHAM_SILENCE`, `NO_SILENCE`, `COLD_FRESH`, and `ONLINE_RIDGE` on real narrative embeddings?
- **`lenobox` (12t CPU) — Track C (`wave1c_async_hetero_phi.json`):** Asynchronous local-rest heterogeneous regions (zero bank-global naps) + $\Phi(x)$-modulated perception + redundant-region merge (`I75` live candidate) — testing cross-region waking, functional separation of superficially similar cues, and null-world earned quiet.

---

## D002 — Wave 1 Parallel Fleet Discovery Synthesis (`2026-12-27 18:45 PST`)

All three Wave 1 tracks completed cleanly across `x299 cuda:0` (RTX 3080 Ti), `x299` (real corpora), and `lenobox` (12t CPU):

1. **Track A (`x299 cuda:0`, RTX 3080 Ti, `n=32`, 74.15 ms GPU kernel time, [`wave1a_bilinear_commutator.json`](campaign09_evidence/wave1a_bilinear_commutator.json)):**
   - MP-gated bilinear SVD recovered **`3.00 ± 0.00`** operators per seed (`|J_12| = 0.791`, `|J_23| = 0.785` vs. true `0.800`) and **`0.00`** spurious operators on isotropic null worlds (`NullQuiet = 1.000`).
   - **Gauge-invariance mathematical insight:** SVD sign flips $(u_m, v_m) \to (-u_m, -v_m)$ leave the chained operator $A_n A_m = J_{m,n} u_n v_m^\top$ (`|J_{m,n}| > 0.40`) strictly sign-invariant!
   - `BILINEAR_PHI_COMM` achieved **`FuncAUROC = 1.000`**, **`Hop2Acc = 0.960`**, **`Hop3Acc = 0.671`**, **`Hop2/3 dCos = 0.993 / 0.987`**, **`WB_5shot = +0.959 ± 0.009`** — crushing `C08_ADDITIVE_OP` (`0.323 / 0.157 / -0.005`), `ONLINE_MLP_2LAYER` (`0.651 / 0.128 / +0.113`), `EPISODIC_KNN` (`0.053 / 0.000 / +0.613`), `SHAM_OP`, and `NO_SILENCE`, while also beating dense `ONLINE_RIDGE_RAW` on `Hop3Acc` (`0.671` vs `0.637`), `WB_5shot` (`+0.959` vs `+0.828`, 7× lower std), and surgical ablability (`AblDrop = 0.960`, `T3Keep = 1.000`).

2. **Track B (`x299`, real corpora `c08_clean_multistory` $\leftrightarrow$ 100% unseen `storyworld_c05`, [`wave1b_real_phi_transfer.json`](campaign09_evidence/wave1b_real_phi_transfer.json)):**
   - **Falsified C08 additive transfer on real stories:** `PRIOR_ADDITIVE_C08` actively *hurt* in every direction (`dcos1 = -0.1513` in 256D, `-0.1557` in 64D — worse than pure persistence!).
   - **Confirmed genuine real-corpus bilinear transfer (`c08 → c05`):** `BILINEAR_PHI_ADAPT` beat `SHAM_PHI_ADAPT` by **`7.0×`** in 256D (`+0.1913` vs `+0.0274`) and **`2.2×`** in 64D (`+0.1707` vs `+0.0763`), and beat `PRIOR_W_ENDO_C08` in 64D Hadamard space on both 1-step (`0.2975` vs `0.3002`) and 2-step (`0.3375` vs `0.3529`).
   - **Key surprise — breaking C08's negative-transfer ceiling:** Combining the source tangential bilinear prior with online full-space adaptation (`WARM_RIDGE_ONLINE`) **beat `COLD_RIDGE_ONLINE` on 100% unseen `storyworld_c05`** (`err1 0.2603 vs 0.2705`, `dcos1 +0.3378 vs +0.2993`; `err2 0.2845 vs 0.2959`).
   - **Honest boundary:** Reverse direction (`c05 → c08`, only 65 source transitions) was weak/null (`+0.0489` vs `+0.0492` sham in 64D), confirming that live bilinear priors must be **online-gated** so mismatched priors attenuate cleanly rather than causing negative transfer. In 64D Hadamard space, the null-world control extracted **`0.00` false operators**.

3. **Track C (`lenobox`, `n=32`, 2.57 us/tick, [`wave1c_async_hetero_phi.json`](campaign09_evidence/wave1c_async_hetero_phi.json)):**
   - Removing bank-global naps + refractory-damped cross-region waking lifted targeted wakes **`0.00 → 6.66 ± 1.43`** (100% precision, `0.000` runaway vs. `34.4%` runaway without refractory) and boosted `LawTV_AB` **`19.5×`** (`0.027 → 0.521`).
   - $\Phi$-modulated local perception lifted `ConfusedCueSep` (`raw_cos = 0.84`) from `0.628` (`RAW_PERCEPT_ONLY`) / `0.608` (`GLOBAL_NAP_V11`) to **`0.875 ± 0.093`** (vs. `0.362` `SHAM_PHI_REGIONS`).
   - Dual-gated merge consolidated `5.94 ± 0.24` redundant regions (`14 → 8.06`) with `1.000` role retention and `0.000` null FP / `1.000` null rest.

### Decision: Wave 2 — Live `V4SF v12 + V12C9` Integration + GPU Scale Bench
Integrate all three empirically validated principles into live `SignificanceField` (`V4SF v12 + V12C9`, `--c09-func-geom`, `--c09-op-sham`, plus `--world-reset-cursor` for clean full-corpus unseen-world counterfactual forks):
1. **Bilinear Domain-Coupled Operators (`BilinearOpNode[8]`, `is_observed = 0`)** extracted during silence via null-gated cross-covariance SVD of $(x_{\text{prev}}, \Delta^\perp)$, plus **gauge-invariant Commutator $\mathbf{J}[8][8]$** chaining & surgical ablation API (`ablate_bilinear_op`).
2. **Active Functional Geometry at Perception & Inference Time:**
   - $\Phi$-modulated assembly recruitment in `update_assemblies_locked` (growing dimension $2M$ from `0` at birth).
   - Online-gated bilinear operator forecast (`w_phi[8]`, fast interference-free adaptation!) + sparse content-addressed `durable_bank[128]` readout directly inside `eval_basis_ops_locked`!
3. **Asynchronous Local-Rest Heterogeneous Regions + Refractory Cross-Region Waking + Dual-Gated Redundant-Region Merge** (removing bank-global naps when `--c09-func-geom` is active).
4. **Parallel GPU Scaling Study (`x299 cuda:1`, RTX 5060 Ti `sm_120`, 32 MiB L2):** Benchmark L2-resident `K=64/256` regions × `M=512` durable bank + bilinear $\Phi$-lens + commutator kernel (`v4_eval_c09_wave2_gpu_scale.cu`).

---

## D003 — Wave 2 Live `V4SF v12 + V2C9` Verification, Blackwell GPU Scale & Wave 3C `I79` Meta-$\Phi$ Breakthrough (`2026-12-27 19:00 PST`)

### 1. Live `V4SF v12 + V2C9` Integration & Integrity Audit
- Integrated `I76–I78` into `v4/runtime/significance_field.hpp/.cpp`, `v4/runtime/continuum_engine.hpp/.cpp`, `v4/runtime/continuum_engine_learn.cpp`, `v4/world_organs/dev_world_c02.hpp`, and `v4/apps/continuum_v4_run.cpp` (`--c09-func-geom`, `--c09-op-sham`, `--world-reset-cursor`).
- **ASan+UBSan Integrity (`v4_test_c09_integrity`):** **`34/34 PASS`** (`0` failures): byte-exact `V4SF v12 + V2C9 + V4RI v3` round-trip (after fixing `obs_trans_cursor % 64` and `anchor_cursor_ % anchors_.size()` serialization normalization), bit-for-bit 20-sweep post-restore continuation parity, fail-closed rejection of `v11` headers / corrupted `V2C9` / `bo.is_observed == 1` / `NaN`, surgical `ablate_bilinear_op()` & `BILIN_OPS_ONLY` transplant, foreground `bilin_hits = 20/20`, and `0` isotropic null-world FP.
- **24-Hour Live `SignificanceField` Stress Test (`wave2_v12_24h_day.json`, `864,000` ticks @ 10 Hz):**
  - Real 165-item corpus: `bilin_ops = 4 (phi_dim = 8)`, `comm_links = 2`, `cross_wakes = 19` (vs `1` in C08 v11), `LawTV = 0.468` (`+45%` over C08 v11's `0.323`), flat $O(1)$ `41.6 → 44.5 us/tick`, bounded `w_endo_frob = 1.93`, `all_finite = true`.
  - Pure Isotropic Null World (`864,000` ticks): **exact `0` FP** (`ops=0, bops=0, comm=0, slots=0, nov=0, xwk=0, mrg=0, lawTV=0.000, rest=98.92%`).
- **Human-Readable Live Trace (`v4_eval_c09_live_trace`):** Zero labels, zero LLM — `BilinOp #0` (`1.92×` Ginibre edge, `support = 27`) linked upstream hollow-willow / paw-print clues to *Rufus the terrier's* reaction across separate episodes (`RB08` and `RB13`); commutator `J[0,2] = +0.323` unlocked settling while `J[1,2] = -0.292` (squall) opposed it.

### 2. Blackwell (`RTX 5060 Ti`, `sm_120`, 32 MiB L2) GPU Scaling (`wave2_gpu_scale.json`)
- Verified exact **CPU↔GPU parity** (`max_abs_diff = 2.98e-7`, `0` discrete mismatches after double-buffering `asm_wake_cooldown`).
- **Strictly $O(1)$ lifetime-independent scaling** across 16× durable-bank growth (`M_dur = 128 → 2048`) with `probe_k = 64`: **`12.19–12.27 us/tick`** at `K=64` (`8,200×` RT, `8.66×` over full scan) and **`29.49–29.93 us/tick`** at `K=256` (`3,341×` RT, `11.75×` over full scan, `1.17 MiB` = 3.7% of L2).

### 3. Wave 3C (`lenobox`, `n=32`): `I79` Meta-$\Phi$ Self-Referential Second-Order Unlock (`wave3c_meta_phi_unlock.json`)
- **Scientific breakthrough:** Using Stage-1 acquired functional coordinates $\Phi^{(1)}(x) \in \mathbb{R}^{2M}$ (`M=2 -> 4D`) as a new perceptual surface whose pairwise products $\Phi^{(1)} \otimes \Phi^{(1)}$ (`10D` vs `2,080D` raw $x \otimes x$) feed the identical Ginibre-gated cross-covariance SVD on Gen-1 residuals unlocked a nonlinear conjunctive XOR-product transformation law (`u_meta * <v1,x><v2,x>`) during zero-input silence:
  - **`META_PHI_I79`:** `32/32` exact rank recovery (`S1=2.00, S2=1.00`), **`MetaOpCos = 0.9853 ± 0.0054`**, **`ConjContCos = 0.6989 ± 0.0497`**, **`ConjPredCos = 0.4469 ± 0.0443`** (`70.2%` of $2/\pi$ ceiling), **`FullTransCos = 0.6507`**, `8.6 ms` wall time.
  - **Crushed strong nonlinear baselines at `N_obs=240, D=64`:** `RAW_QUADRATIC_RIDGE (2080D)` collapsed to `ConjContCos = 0.0473` (`14.8×` worse) and `ONLINE_MLP_2LAYER` (180-epoch Adam) collapsed to `ConjContCos = 0.0370` (`18.9×` worse, `1,733×` slower!).
  - **Causal necessity & zero over-triggering:** `SHAM_PHI_STAGE2` scored `0.0000` (`S2=0.00`); `LINEAR_ONLY_WORLD` triggered `SpurS2 = 0.0000`; `NULL_ISOTROPIC` triggered `SpurS1 = 0.0000, SpurS2 = 0.0000`.

---

## D004 — Wave 3A/3B Live Vivarium Findings, Independent Review Fixes & Wave 4A Pure-Read `P1` Isolation (`2026-12-27 19:25 PST`)

### 1. Wave 3A (`x299 cuda:0`, `n=3` matched seeds `9911–9913`, `wave3a_live_multistory_3seed.json`)
- On clean 165-item `c08_clean_multistory` (`41.25s` reading + `48.75s` genuine silence, `0` leaks):
  - `C09_FUNC_GEOM` (`V4SF v12`) vs `C08_V11_BASE` (`V4SF v11`) vs `C09_OP_SHAM`:
    - `xwk` (cross-region wakes): **`5.7`** (`5, 5, 7`) vs **`0.0`** (`V11`) vs **`0.0`** (`SHAM`).
    - `slots` (durable bank): **`110.3`** (`2.24×` `V11`'s `49.3`, `10.3×` `SHAM`'s `10.7`).
    - `lawTV`: **`0.036`** (`2.06×` `V11`'s `0.017`, vs `0.000` `SHAM`).
    - `durHits` (live foreground reads from `durable_bank`): **`7.7`** vs **`0.0`** (`V11` and `SHAM`).
    - `win / hyp`: **`11/51` (`3.7/run`)** vs `8/32` (`V11`) vs **`0/21` (`SHAM`)**.
    - `sel_err / p2_err` during initial reading: identical (`0.4560` vs `0.4557` vs `0.4547`) because operators mature during silence.

### 2. Wave 3B Forensic Catch (`wave3b_vivarium_twins_unseen_c05.json`)
- Discovered TWO critical confounds in Wave 3B (independently confirmed by the Independent Scientific Reviewer):
  1. `REF_ANCESTOR` ran without `--c04-sig-inhibit-silence`, so it already extracted `bops=3, slots=71` during inter-packet gaps before Stage 2 silence began.
  2. Under `--pred-law P2b`, `selected_policy_cos_error` (`0.421–0.432` vs `0.386` cold) is computed from `P2b`'s isolated `LearnerRidge` (`SampleStore`, retaining prior `c08` samples) and **never reads `SignificanceField`'s `p1_candidates`**.
- **Action:** Relegated Wave 3B to diagnostic-only (disclosed transparently) and ran clean Wave 4A under `--c04-sig-inhibit-silence` + `--pred-law P1`.

### 3. Independent Scientific Reviewer Audit (`Gemini Helium High`, read-only)
- **Fixed Blocker #1:** Guarded `last != pick_k` during swap-remove assembly merge (`significance_field.cpp`) and cleared tail `asm_phase`/`asm_omega`/`asm_fatigue` so `rk_m` can never point to a zeroed tail slot.
- **Fixed Blocker #2:** Invalidated/remapped `synth_pool[si].src_a` on swap-remove assembly merge.
- **Fixed API hygiene:** Added `bank_version_` bumps in `ablate_bilinear_op` and `transplant_part(BILIN_OPS_ONLY)`.
- **Re-verified:** `v4_test_c09_integrity` **`34/34 PASS`** under ASan+UBSan.

### 4. Wave 4A Pure-Read Ancestor (`bops=0, slots=0`) → 120s Silence → `P1` Unseen `storyworld_c05` (`wave4a_causal_p1_transfer.json`)
- `REF_PURE_READ`: exact `bops=0, slots=0` at end of reading (`165` items).
- Over 120s pure zero-input silence (`sil_obs=0`): `SIB_C09` grew **`bops=3 (phiD=6), slots=103, chn=7, xwk=5, lawTV=0.030, win=3/9`** vs `SIB_SHAM` (`slots=18, chn=0, xwk=0, lawTV=0.000`) and `SIB_C08` (`bops=0, slots=46, chn=5, xwk=1, lawTV=0.023`).
- On 100% unseen `storyworld_c05` (`61` items, identical `--pred-law P1 --c09-func-geom`, `0` leaks):
  - **`XFER_C09_P1` vs pure-history `XFER_SHAM2C09_P1`:** **`7` vs `0`** live foreground `durable_bank` reads, **`+6` vs `+1` (`6×`)** new cross-region wakes (`11` vs `1` total), **`128` vs `29` (`4.4×`)** durable slots.
  - **Honest architectural boundary uncovered:** Even under `--pred-law P1`, all forked arms scored `p1_err = 0.3890–0.3894` (essentially tied with `p0_err = 0.3899`) while `XFER_COLD_P1` scored `0.3587` (`-0.0308` vs `p0_err`). Reason: `ContinuumEngine`'s `RdvIndex`/`A3`/`SlabStore` still holds `165` prior-world entries that outscore `SignificanceField`'s single `p1_candidates` slot (`0.55 + 0.30*sig_bias`). Closing this `ContinuumEngine` candidate-integration bottleneck (and porting `I79` Meta-$\Phi$ into live `V4SF`) is preserved as the clearest next scientific door for Campaign 10.
  - *(Note: `XFER_BILIN_TX_P1` was rejected fail-closed by `ContinuumEngine`'s cross-prefix watermark guard because `SIB_C09` advanced `max_public_rel_seq` on internal silence ticks; surgical `BILIN_OPS_ONLY` transplant is unit-verified in `v4_test_c09_integrity`.)*

### Closeout Decision
A clear, honest scientific boundary has been reached with all reviewer blockers resolved, `34/34` ASan+UBSan checks passing, and comprehensive Track A, GPU scale, and live Vivarium evidence preserved. Proceeding to final report, verification, commit, and reviewable PR (no self-merge, no automatic gate promotion).

---

## D005 — Campaign 09 Authorized Continuation (3-Hour Window, 20:09–23:09 PST): Three Deep Frontiers (`I80`–`I81` + Live `ContinuumEngine` Fix)

### Forensic Catch on Wave 4A's `p1_err = 0.3893`
Inspecting `v4/backends/cpu_backend.cpp:416-426` and `v4/runtime/significance_field.cpp` revealed **why** Wave 4A's `XFER_C09_P1` (`0.3893`) sat within `0.0006` of `p0_err` (`0.3899`):
- `SignificanceField`'s `p1_candidates` slot **was** winning `P1` selection — *but* `MetaLawRouter`'s `route_meta_locked` routed `67.4%` to `OP 0 (INERT = z_head)` and `29.9%` to `OP 1 (ROUTINE)`, leaving only `0.7%` each for `OP 2 (ASSOC, bilinear prior)` and `OP 3 (RETRO, sparse durable bank)`! Thus ~97% of `sig_zs` was literally `z_head` (pure persistence).

### Wave 5 Parallel Fleet Breadth-First Plan
1. **Wave 5A (`x299 cuda:0` RTX 3080 Ti) — `I80` Covariant Parallel Transport & Lifelong Meaning Continuity:** Test how acquired Stage-2 Meta-$\Phi$ representations remain meaningful when Stage-1 bilinear organization evolves/rotates/expands across Era 1 → Era 2 → Era 3 (comparing `COVARIANT_TRANSPORT_I80` $Q_{\text{new}} = (R^+)^\top Q_{\text{old}} R^+$ + load-bearing protection vs `FREEZE_AND_APPEND`, `ANCHOR_REGROUND`, `NAIVE_NO_TRANSPORT`, and `ONLINE_MLP_EWC`).
2. **Wave 5B (`lenobox` 12t CPU) — `I81` Recursive Developmental Ladder (`Phi^(1) → Phi^(2) → Phi^(3)`) & Cross-Level Commutators $J^{(1 \to 2)}$:** Test whether promoting an acquired Stage-2 coordinate $\phi^{(2)}(x)$ into $\Phi_{\text{cum}}(x)$ unlocks a 3-way cubic law ($D^3 = 262,144$ raw dims!) in $O(M)$ dims AND discovers cross-level commutators (Stage-1 operators unlocking Stage-2 nonlinear regimes), vs `DEPTH2_ONLY`, `SHAM_PHI_DEPTH3`, `ONLINE_MLP_3LAYER`, `DEPTH2_ONLY_WORLD`, and `NULL_ISOTROPIC`.
3. **Wave 5C (`x299` CPU/GPU) — Real-Corpus Meta-$\Phi$ Probe & Live `SignificanceField` Output Calibration:** Test (a) whether real `c08_clean_multistory` / `storyworld_c05` transitions exhibit genuine Ginibre-excess Stage-2 Meta-$\Phi$ structure, and (b) directly measure live `sig_zs` prediction error on unseen `storyworld_c05` once the `97% INERT` routing bottleneck is removed!

---

## D006 — Waves 5–9 (`I80–I83`), Live `V4SF v13.1 + V3C9` Polar Isometric Integration & Round-2 Independent Review (`2026-12-27 20:10–21:10 PST`)

### 1. Wave 5A (`x299 cuda:0`, `n=32`): `I80` Covariant Parallel Transport (`wave5a_covariant_transport.json`)
- With **zero Era-1 raw replay** across Era-2 $35^\circ$ Stage-1 rotation (`M_cap=3`): `COVARIANT_TRANSPORT_I80` ($Q_{\text{new}} = (R^+)^\top Q_{\text{old}} R^+$) achieved `Era1_Retain = 0.7464`, `CrossEra_Unlock = 0.7308`, `Evict_Era1Retain = 0.7676`, `Evict_NewCap = 0.8891` (`100%` idle recycle, `13.2×` load-bearing vs idle separation `0.3293 vs 0.0250`), beating `FREEZE_AND_APPEND` (`Evict_NewCap = 0.0788` ossified), `ANCHOR_REGROUND` (`0.4901 ± 0.2059`), `NAIVE_NO_TRANSPORT` (`-0.0643`), and `ONLINE_MLP_EWC` (`0.0155`).

### 2. Wave 5B (`lenobox`, `n=32`): `I81` Recursive Depth-3 Ladder & Cross-Level Commutator (`wave5b_recursive_depth3.json`)
- `32/32` exact rank (`S1=3, S2=1, S3=1`), `D2_AxisCos = 0.9862`, `D3_AxisCos = 0.9511`, **`D3_PredCos = 0.6618 ± 0.0836`** (`15.6×` `SHAM_PHI_DEPTH3 = 0.0423`, **`67.5×`** 3-layer Adam MLP `0.0098`, `104×` faster), **`CrossComm_Top1Acc = 1.0000`** (`32/32`), with exact `0.0000` spurious detections on both `DEPTH2_ONLY_WORLD` and `NULL_ISOTROPIC`.

### 3. Wave 6A Honest Negative Catch & `V4SF v13.1` Refinement (`20:20–20:35 PST`)
- Initial `V4SF v13` (adding a forced post-hoc `alpha_fg = 0.16..0.28` unit step in raw uncentered 256D) **overshot** unseen `storyworld_c05` transitions (`0.3890 → 0.4037`, `XFER_COLD 0.3587 → 0.3754`) because raw 256D embeddings sit in a narrow cone around corpus mean $\mu$, AND missing `sensory_drive_ema < 0.25f` caused `xport = 81` mid-reading re-extractions.
- **Refined to `V4SF v13.1`:** Removed forced `alpha_fg` step, folded Meta-$\Phi$ cleanly into `eval_basis_ops_locked` `OP 2`, strictly gated Stage-1/Stage-2 re-extraction to genuine silence (`sensory_drive_ema < 0.25f`), and tightened Stage-2 gate to `1.50 * rect_gin, sup2 >= 5`.

### 4. Wave 7A/7B Live `V4SF v13.1` (`x299 gpu0 + gpu1` via `rlease`, `wave7a_v13_1_g0.json`, `wave7a_v13_1_g1.json`, `wave7b_v13_1_multiera.json`)
- **Wave 7A (`n=3` seeds `9921–9923`, pure-read ancestor `bops=0, slots=0` → 90s silence → unseen `storyworld_c05` under `--pred-law P1`, `0` leaks):**
  - Eliminated both Wave 6A bugs completely (`xport = 0` during reading; `sel_err = 0.3890`, `gain = -0.0010` vs `p0`, zero overshoot).
  - Structural/developmental causal transfer: `XFER_V13` achieved **`durHits = 9.67`** (`5.8×` pure-history `XFER_SHAM2V13 = 1.67`, `9.7×` `XFER_NOSIL = 1.00`, `0.00` `XFER_C08`), **`xwk = 7.67`** (`23.0×` `SHAM2V13 = 0.33`), **`slots = 128.0`** (`7.5×` `SHAM2V13 = 17.0`).
  - **Honest scope boundary preserved:** Forked arms remained tied on raw uncentered 256D `P1 sel_err` (`0.386–0.389`; `XFER_COLD = 0.359` evaluated fewer events `108–110` vs `141–147`), and the conservative `1.50 * rect_gin` gate safely abstained (`mphi = 0, xport = 0`) on real prose embeddings.
- **Wave 7B (`multiera_transport` `c08 → c05 → c08`):** `ERA1_C08` (`sel=0.4368 vs p0=0.4515`, `bops=3, slots=119, xwk=7`) and `ERA2_C05` (`sel=0.3891 vs p0=0.3933`, `bilHits=778, durHits=20, slots=128, xwk=25`) succeeded cleanly; `ERA3_C08_RETURN` logged `obs=0` (due to omitted `--c02-split all`, fixed in script for future runs) and is reported strictly as a 60s silence continuation (`xwk 25→30, chn 76→91`).

### 5. Wave 8 (`I82` Recursive Gauge Shield & Holonomy, `lenobox`, `n=32`) & Wave 9 (`I83` Polar/Procrustes 20-Era Marathon, `lenobox`, `n=32`)
- **Wave 8 (`wave8_gauge_shield_holonomy.json`):** Proved the **Recursive Gauge Shield Theorem** across 4 eras (`105°` L1 + `35°` L2, zero Era-1 replay): transporting $Q^{(2)}$ via $R^{(1)+}$ shielded untouched $Q^{(3)}$ in Era 2 (`D3_Retain = 0.3674` = **85.9%** of Era-1 ceiling); recursive $R^{(2)+}$ in Era 3 retained `0.3591` (**`24.8×`** `L2_ONLY_NO_L3_XPORT = 0.0145`). **Crucial surprise failure mode discovered:** iterated raw pseudoinverse `R^+` suffered **exponential scale blowup (`7.69×` in 5 noisy steps; $O(\sigma^{-2T})$)** under finite-sample SVD attenuation ($\sigma \approx 0.81$).
- **Wave 9 (`wave9_polar_isometric_20era.json`):** Solved raw `R^+` blowup with **Polar/Procrustes Partial-Isometry Transport (`I83`, $P_t = U_{\text{keep}} V_{\text{keep}}^\top$, $Q_{\text{new}} = P_t Q_{\text{old}} P_t^\top$)** across a **20-Era Lifelong Marathon ($665^\circ$ L1 + $105^\circ$ L2 + Era-20 `v_new` arrival under `M_cap=4`, ZERO Era-1 replay)**:
  - `ScaleRatio_Q2`: **`9,776.94×` (`RAW_PINV_I80`) → `1.0000` (E1–E19) / `0.9497` (E20)** (`ScaleRatio_Q3`: `98.41× → 0.9462`).
  - Retained **94.3%** of Era-1 `D2` (`0.6892` vs `0.3639`, **`1.89×`** `RAW_PINV`) and **82.0%** of Era-1 degree-4 `D3` (`0.3011` vs `0.1178`, **`2.56×`** `RAW_PINV`), capturing `NewCap_E20 = 0.8248` (`IdleRec_E20 = 0.8438` vs `0.0970` `FREEZE_AND_APPEND`).
  - 20-Era Closed-Loop Holonomy (`700°`): `DirHol = 0.2179` (`2.0×` better), `ScaleRatio = 1.0000` (vs `7,659.56×`), `D2_drop = 0.0181` (`4.0×` smaller), `D3_drop = 0.0318` (`3.5×` smaller).
  - Self-monitored Grassmannian curvature $\tau_{\text{grass}}$ (zero Era-1 data): `r = -0.8267` with unobservable `D2_Retain`, `0/32` FP on both `DEPTH2_ONLY_WORLD` and `PURE_NULL`.
- **Upgraded Live `V4SF v13.1` Runtime:** Replaced `invert_sym_small` (`R^+`) in `v4/runtime/significance_field.cpp` with `polar_partial_isometry_small` (`I83`) + Grassmannian $\tau_{\text{grass}}$ (zero wire-format break).

### 6. Round-2 Independent Scientific Review (`Gemini Helium High`, read-only) — `PASS WITH MINOR FINDINGS`
- Verified exact math of `polar_partial_isometry_small`, `Q_new = P Q_old P^T`, Jacobi eigensolver, `"V3C9"` wire format, and zero-replay isolation across Waves 5A, 5B, 8, and 9.
- **Fixed all 3 live-code edge cases caught by Reviewer:** (1) clear/invalidate `mo.Q_form` (`active=0, trans_loss=1.0`) when `kept == 0` or `old_cnt < 2`; (2) guard `!std::isfinite(G[k][k]) || G[k][k] <= max(cut2, 1e-12)`; (3) clear recipient `meta_phi_ops` on `transplant_part(BILIN_OPS_ONLY)` so Meta-Phi is never orphaned against a donor basis.
- **Expanded `v4_test_c09_integrity`:** Added non-empty `V3C9` byte-exact round-trip, truncated `V3C9` fail-closed check, and `tau_grass in [0, 1]` bounds check.
- **All scope boundaries transparently documented** in `CAMPAIGN_09_REPORT.md` (including uncentered live Stage-2 eval vs centered Track A labs, `mphi = 0` on real prose at `1.50×`, `P1 sel_err` parity, and `ERA3_C08_RETURN obs = 0`). Proceeding to final closeout and PR #123 update well ahead of the 23:09 PST deadline.

---

## D007 — Wave 10 (`I84`): Living-Medium Real-Prose Higher-Order Autopsy, Four-Cause Fix & GPU Utilization Diagnosis (`2026-12-27 21:21–21:45 PST`)

### Question Challenged
*"Why does our living individual still not acquire higher-order representations (`mphi = 0`) from its real experiences — and why is GPU utilization low during live runs?"*

### 1. Controlled Autopsy Across Existing Corpora (`c08`, `c05`, `c06`, `rb05`) & New Real `llama.cpp` Prose Worlds
- **Duplicate/Silence Hygiene Catch:** Raw `storyworld_c05` (`88` `is_silence=1` items) and `storyworld_c06` (`77` `is_silence=1` items) artificially inflated naive pooled Stage-2 scores; once filtered to strictly clean, zero-silence, zero-duplicate prose (`c08 + c05`, `N = 194` transitions, `54` short vignettes), Stage-1 was strong (`S1/gin = 11.00×` in 256D) while Stage-2 was genuinely absent (`s2/p99 = 0.67–0.72×`, `EpOOF = +0.011..+0.034`).
- **Controlled Real-Prose Test (`llama.cpp` `embed` endpoint via `rlease`, `||mu|| = 0.830` narrow cone):** Embedded 3 controlled real-English prose worlds (`N = 240` transitions each, zero duplicate sentences): `REAL_CONJ_PROSE` (Weather × Tide harbour dynamics), `REAL_LIN_PROSE` (exact same inputs & cone, linear-only consequences), and `REAL_SHUF_PROSE` (shuffled transitions).
- **Four Interlocking Root Causes Identified & Resolved Without Lowering Thresholds (`1.50 * rect_gin` UNCHANGED):**
  1. **Buffer Starvation (`kMaxObsTransitions = 64 → 256`):** At `N = 64`, even `REAL_CONJ_PROSE` stayed blind (`s2/gin = 1.09×, mphi = 0`); at `N = 240`, it unlocked cleanly (`s2/gin = 2.53×, OOF = +0.1699`).
  2. **Stage-1 `sigma_m` Under-Subtraction Bug:** Live `dor -= sigma_m * phi_i * u_m` only subtracted ~10% of Stage-1's linear signal on narrow cones (`E[phi^2] << 1`), leaking linear signal into Stage-2 (`REAL_LIN_PROSE` false-triggered `mphi = 2`). Replaced with **exact Modified Gram-Schmidt OLS residualization (`R_res ⊥ span(1, Phi^(1))`)** + compact `M_s1 <= 4` (`P <= 10`).
  3. **Spherical `center_256` Cone Distortion + Eval Coordinate Mismatch:** `center_256` (`normalize(z - mu256)`) distorted narrow cones by `1/||z - mu||`, collapsing Stage-2 OOF `4.4×` (`+0.1699 → +0.0388`). Switched `ObsTransition`, `eval_basis_ops_locked`, and online `phi_w` updates to **stationary unwarped Hadamard-64 coordinates**.
  4. **Anisotropy-Invariant Prospective Temporal Split-Half OOF (`I84`):** Replaced period-2-aliased even/odd split with prospective temporal split `[0..N/2) → [N/2..N)` (`t_oof >= 2.5`; yielded `+8.89 σ` on `REAL_CONJ_PROSE` vs `+1.40 σ` on `REAL_LIN_PROSE` and `-0.24 σ` on `REAL_SHUF_PROSE`).
  5. *(Bonus live-medium observation)* Campaign-04 retrograde cue queue (`maybe_retrograde_sweep` early return when `best_prio >= priority_threshold`) delayed C08/C09 silence extraction for ~200 sweeps after dense experience — a clear Campaign 10 scheduling improvement.

### 2. Live C++ `SignificanceField` Result (`wave10_real_prose_meta_phi.json`) — 7/7 Clean
- `REAL_CONJ_PROSE_N240`: **`bops = 3, mphi = 1, mpHits = 13`**
- `REAL_CONJ_PROSE_ERA1_TO_ERA2_POLAR_I83` ($35^\circ$ Era-2 sensory rotation): **`bops = 4, mphi = 1, xport = 1, tau_grass = 0.0000, mpHits = 54`**
- All 5 controls (`REAL_CONJ_PROSE_N64_STARVED`, `REAL_LIN_PROSE_N240`, `REAL_SHUF_PROSE_N240`, `C08_CLEAN_MULTISTORY_N164`, `ISOTROPIC_NULL_N240`): **exact `mphi = 0, mpHits = 0`**.
- Re-verified `v4_test_c09_integrity` **`41 passed, 0 failed`** under ASan+UBSan and `make -C v4 check-headers` **OK** on `sm_86` and `sm_120`.

### 3. Low GPU Utilization Diagnosis (`continuum_v4_run.cpp:667–669`) & Wave 11A/11B Closing Proofs (`21:48–21:55 PST`)
- Wall-clock pacing (`--world-step-ms 250`, 10 Hz ticks = `100,000 µs/tick`) sleeps on CPU (`sleep_for(1ms)`) for **>99.8%** of wall time while Wave 2's Blackwell GPU kernel finishes a tick in **`12.19 µs`** (**`0.012%` GPU duty cycle**), AND `SignificanceField` runs on host CPU.
- **Wave 11A (`wave11a_real_prose_heldout_behavior.json`):** Closed the behavioral loop on 48 100% unseen real `llama.cpp` prose transitions (`N_train=192`): `LIVE_V14_FULL_N192` (`mphi=1, hoMpHt=36/48`) achieved `HO_Err=0.17464` (`-45.5%` vs persistence `0.32051`, `DeltaCos=+0.6752`), beating `N64_STARVED` (`0.17913`) and `OP_SHAM` (`0.20101`); after 35° Era-2 rotation + `I83` Polar Transport (`xport=1, tau_grass=0.0000`), `LIVE_V14_ERA2_ROT35_POLAR_I83` fired `20/48` post-transport held-out Meta-$\Phi$ hits (`HO_Err=0.17846`, still beating `N64_STARVED` and `OP_SHAM`).
- **Wave 11B (`wave11b_gpu_cohort_throughput.json`, `x299 gpu1` RTX 5060 Ti `sm_120` via `rlease`):** Proved batched multi-individual GPU cohorts (`B=1..64, K=64, M_dur=512/2048, probe_k=64`): exact CPU↔GPU parity (`3.58e-7..4.77e-7`, `0` mismatches, `0.000e+00` vs isolated `B=1` GPU), cutting amortized tick latency **`4.69×`** (`12.26 → 2.62 µs/indiv/tick` at `B=64`) to **`382,193` individual-ticks/s = `10.62` simulated individual-hours per wall-second** at 10 Hz.
- **Campaign 10 Next Steps:** `--sim-clock` fast-time mode, batched `B=16–64` GPU cohort driver, device-resident `SignificanceField`, and decoupling C08/C09 silence extraction from C04 cue-queue drainage. All scientific milestones for Campaign 09 achieved cleanly well before 23:09 PST.

---

## D008 — Waves 12–15 (`I85–I87` + 7-Day Live Longevity Proof, `22:15–22:35 PST`)
- **Wave 12 (`I85` Retroactive Re-Interpretation, `lenobox`, `n=32`):** `32/32` retroactive unlock of invisible Era-1 conjunctive law via Era-2 lens during zero-input silence (`RetroPredCos = 0.7224` vs `0.0000` forward-only, `0.0180` sham, `0.2199` raw quad, `-0.0032` MLP), `32/32` never-observed Era-1↔Era-2 bridge (`ChainCos = 0.6901`), `0/32` FP on `LINEAR_ONLY_ERA1` and `PURE_NULL_ERA1`.
- **Wave 13 (`I86` Inter-Individual Polar Grafting & Developmental Readiness, `x299` CPU, `n=32`):** Zero-memory Polar grafting gave Recipient B `100.3%` of Teacher A's held-out cosine (`0.7910` vs `0.7884`) on `1_READY_ROT40` vs `0.347` `RAW_PINV` (`5–85×` blowup) and `-0.020` naive; pre-graft `Readiness_smooth` predicted mastery at `r = 0.9693, AUROC = 0.9997` (`tau_grass_050` clean `F1 = 1.0000`).
- **Wave 14 (`I87` Autonomous Spectral Blind-Spot Discovery, `x299` CPU, `n=32`):** Defeated both Noisy TV (`32/32`, `0/32` TV FP, `27,222×` selectivity vs `NAIVE_MSE 0/32`) and Adversarial Rank-1 Flickering TV (`32/32`, `0/32` TV FP vs `MP_ONLY 0/32, 32/32 FP`), `0/64` pure-null FP, emergently recovering hidden gating cue `v3` at cos `0.877` (`AUROC = 0.925` on unseen test states).
- **Wave 15 v2 (7-Day / `12,096,000`-Tick Live `V4SF v14` Longevity Proof After Day-7 Thrash Fix, `wave15_7day_longevity.json`, `526.5s` wall):** Aging `durable_bank` strengths (`*= 0.995f`) only on real incoming observations and refusing circular silence overwrites when `min_s >= 0.99f` cut Day-7 `xwk` **`7,875×` (`23,625 → 3`)** and `chn` **`54,796×` (`54,796 → 1`)**, holding flat `40.5–49.4 µs/tick` across all 7 simulated days with zero held-out drift across 48h silence (`0.17466 → 0.17466`), live `I83` Polar Transport (`xport=3, mphi=2`), Day-7 rotated `HO_Err=0.17968`, and **exact `0` FP (`98.96%` rest)** across 7 days (`6.05M` ticks) in the null world.
- **Wave 16 (Integrated Live `V4SF v14` Multi-Scale Test of `I85 + I86 + I87` + Round-4 Independent Review, `wave16_integrated_multiscale.json`):** Verified scale-dependent emergence of live `I85` (`N=64/160 → 0`, `N=240 → retro_unlocks=1`, `0` null FP) and live `I86` real-prose readiness gating (`REAL_LIN_PROSE accepted=true, tau050=0.0000, mpHits 0→32` vs `C08_DISJOINT accepted=false, tau050=1.0000`; honest `-0.00024` `HO_Err` delta), while Round-4's `C08_SHUFFLED_N164` control caught an honest live `I87` limitation (isotropic $\chi^2_D$ false-triggers on anisotropic shuffled real prose `score=12.063` — motivating a permutation/whitened-cue null in Campaign 10). Bumped `kV4SFVersion = 14u`, verified `41/41` ASan+UBSan PASS + `sm_86`/`sm_120` headers OK. Campaign 09 closes cleanly on `feat/v4-dev-campaign-09` (PR #123).
