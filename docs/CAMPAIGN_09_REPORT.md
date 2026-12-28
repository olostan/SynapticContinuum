# SynapticContinuum V4 — Campaign 09 Scientific & Developmental Report ("The Growing Individual")

**Issue:** [#122](https://github.com/olostan/SynapticContinuum/issues/122)  
**Branch:** `feat/v4-dev-campaign-09`  
**Starting `main`:** `cc37856f778f466799bd0cdad9524cbf5507af12` (merged Campaign 08, PR #121)  
**Durable Idea Paper:** [`ideas/active-functional-geometry-and-operator-commutator.md`](../ideas/active-functional-geometry-and-operator-commutator.md) (`I76–I79`)  
**Decision Journal:** [`docs/CAMPAIGN_09_DECISION_JOURNAL.md`](CAMPAIGN_09_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign09_evidence/`](campaign09_evidence/)  
**Roadmap Alignment:** Primarily **G2** (useful endogenous development) and **G4** (revisable experience-grounded organization). **No self-merge; no automatic gate promotion.** No claim of subjective experience, consciousness, or human-equivalent understanding.

---

## Part I — In Ordinary Terms: What We Discovered and What the Individual Can Now Do

### Why Campaign 08's Silence Didn't Yet Change Unfamiliar Understanding
When we inspected the live post-Campaign-08 runtime (`V4SF v11`) and measured the actual geometry of our real story corpora, we uncovered **two concrete reasons** why an individual could develop `104` durable slots and `126` meta-ops during silence yet show identical forecast errors on an unfamiliar storyworld:

1. **Silence was a write-only museum:** `op_nodes`, `durable_bank[128]`, `asm_subspaces`, and `mitosis_axes` were written during silence and **never read** when new sensory experiences arrived. Assembly perception still used raw sensory cosine, and the only bridge back to foreground inference was a single smeared linear matrix (`W_endo_256`).
2. **Real stories are state-dependent, not constant shifts:** Trying to apply a constant additive shift ($x \mapsto x + u$, C08's `OpNode`) to real unseen stories actually made predictions *worse* than doing nothing (`dcos1 = -0.151` to `-0.156`). Once we stripped out trivial spherical mean-reversion, **state-dependent tangential transitions** ($x_{\text{prev}} \mapsto \Delta^\perp$) were **~10× stronger** (`cos = 0.22–0.26`) and transferred **`4.99×`** above random across completely disjoint storyworlds.

### The Core Advance: Active Functional Geometry (`V4SF v12`, `--c09-func-geom`)
Instead of storing passive vector shifts in a write-only silence bank, the living individual now develops an **acquired, nonlinguistic coordinate system** — **Active Functional Geometry**:
- **Bilinear Domain-Coupled Operators ($A_m = u_m v_m^\top$):** During silence, the individual extracts operators that couple *where* a transformation applies ($v_m$) with *how* it tangentially transforms states ($u_m$), gated by the exact finite-sample Ginibre noise edge ($\sigma_{\text{null}} = 2/\sqrt{ND}$) so pure isotropic noise produces **zero** false operators across 24 simulated hours (`864,000` ticks).
- **Growing Functional Coordinates ($\Phi(x) \in \mathbb{R}^{2M}$):** Dimension is `0` at birth and grows as silence extracts operators. New sensory experiences are now perceived and routed partly through *which transformations apply to them* ($\Phi(x)$), separating superficially similar cues with different causal affordances.
- **Gauge-Invariant Operator-Affordance Commutator ($J_{m,n} = \langle v_n, u_m \rangle$):** Measures during silence whether applying operator $T_m$ moves states *into* ($J_{m,n} > 0$, precondition/unlocker) or *out of* ($J_{m,n} < 0$, inhibitor/resolver) the domain of operator $T_n$ — unlocking unobserved multi-hop causal chains without symbols or brute-force search.
- **Asynchronous Local-Rest Regions & Live Foreground Readout:** Removing bank-global naps (`m_sat`) and adding refractory-damped cross-region waking unlocked **`5.7` vs `0.0`** live cross-region wakes (`n=3` seeds) and **`1,683`** targeted wakes over 24h (vs `1` in C08 v11), while foreground inference now actively reads both the online-gated bilinear prior and sparse `durable_bank`.

### The Surprise Neither the Owner Nor PI Had Imagined: **Meta-$\Phi$ (`I79`)**
In Wave 3C (Track A lab on `lenobox`, `n=32`), we asked: *can the individual's own Stage-1 functional coordinates $\Phi^{(1)}(x)$ become a new perceptual surface that unlocks nonlinear laws mathematically inaccessible in raw sensory space?*
- In a 64D world with `N=240` observations and a nonlinear conjunctive XOR-product law $u_{\text{meta}} \cdot (\langle v_1, x\rangle \langle v_2, x\rangle)$ (zero marginal linear correlation!), **both** an exact 2,080D raw quadratic ridge regression (`0.0473`) and a 180-epoch Adam 2-layer MLP (`0.0370`) collapsed.
- Because Stage-1 silence compressed causal structure into a compact `4D` $\Phi^{(1)}(x)$, its pairwise interaction tensor $\Phi^{(1)} \otimes \Phi^{(1)}$ was only `10D`. Running the **exact same Ginibre-gated SVD** on Gen-1 residuals in silence unlocked the conjunctive law on **`32/32` seeds (`MetaOpCos = 0.9853`, `ConjContCos = 0.6989`, `18.9×` above MLP and `1,733×` faster)** with **`0.0000`** false triggers on linear-only or isotropic null worlds!

### The Honest Architectural Barrier We Uncovered in the Live Engine
Even with `V4SF v12` producing strong pure-history causal effects on 100% unseen `storyworld_c05` (`7 vs 0` live foreground `durable_bank` reads, `6×` new cross-region wakes, `4.4×` durable slots vs pure-history sham), **live 1-step `selected_policy_cos_error` in `ContinuumEngine` remained tied across forked arms (`0.3893` vs `0.3894` sham) and still trailed a cold-start individual (`0.3587`)**.
- **Forensic root cause:** Under `--pred-law P2b`, `ContinuumEngine`'s `LearnerRidge` (`SampleStore`) is completely isolated from `SignificanceField`; and even under `--pred-law P1`, stale prior-world `RdvIndex`/`A3` candidates in `SlabStore` outscore `SignificanceField`'s single `p1_candidates` slot (`0.55 + 0.30*sig_bias`), masking the genuine bilinear transfer proven in our standalone real-corpus lab (`7.0×` sham in 256D, `WARM_RIDGE` beating `COLD_RIDGE` `0.2603 vs 0.2705`). Connecting `SignificanceField`'s functional geometry directly into `ContinuumEngine`'s `P1`/`P2b` candidate selection is the clearest next door for Campaign 10.

---

## Part II — Scientific Evidence Taxonomy & Empirical Results

### 1. Live Integrated Runtime Capabilities (`V4SF v12 + V2C9 + V4RI v3`, `--c09-func-geom`)

#### A. 3-Seed Live Multi-Story + Genuine Zero-Input Silence (`Wave 3A`, `RTX 3080 Ti`, `seeds 9911–9913`, [`wave3a`](campaign09_evidence/wave3a_live_multistory_3seed.json))
Clean 165-item corpus (`41.25s` reading + `48.75s` genuine zero-input silence, `0` leaks):

| Arm (`n=3` live CUDA seeds) | `bops / phiD` | `bilHits` | `durHits` | `xwk` (wakes) | `slots` | `lawTV` | `win / hyp` | `silC` | `sel_err / p2_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C09_FUNC_GEOM` (`V4SF v12`)** | **3.0 / 6.0** | **9,458** | **7.7** | **5.7** (`5, 5, 7`) | **110.3** (`2.24×` V11) | **0.036** (`2.06×` V11) | **3.7 / 17.0** (`11/51`) | **2,223** | `0.4560 / 0.4183` |
| `C08_V11_BASE` (`V4SF v11`) | 0.0 / 0.0 | 0 | 0.0 | 0.0 | 49.3 | 0.017 | 2.7 / 10.7 (`8/32`) | 1,668 | `0.4557 / 0.4182` |
| `C09_OP_SHAM` (equal-compute) | 3.0 / 6.0 | 5,186 | 0.0 | 0.0 | 10.7 | 0.000 | 0.0 / 7.0 (`0/21`) | 1,129 | `0.4547 / 0.4170` |

#### B. Pure-Read Ancestor (`bops=0, slots=0`) → 120s Silence → 100% Unseen `storyworld_c05` under `--pred-law P1` (`Wave 4A`, `RTX 5060 Ti`, `seed=9902`, [`wave4a`](campaign09_evidence/wave4a_causal_p1_transfer.json))
- **Stage 1 (`REF_PURE_READ`, `--c04-sig-inhibit-silence`):** `obs=165`, exact `bops=0, slots=0`, `sel_err=0.4375`.
- **Stage 2 (120s pure zero-input silence, `sil_obs=0`):** `SIB_C09` grew **`bops=3 (phiD=6), slots=103, chn=7, xwk=5, lawTV=0.030, win=3/9`** vs `SIB_SHAM` (`slots=18, chn=0, xwk=0, lawTV=0.000`) and `SIB_C08` (`bops=0, slots=46, chn=5, xwk=1, lawTV=0.023`).
- **Stage 3 (Full-corpus 100% unseen `storyworld_c05`, `61` items, `--world-reset-cursor`, `0` leaks):**

| Arm (`--pred-law P1`) | Prior 120s Silence | Post-Fork Law | `durHits` | `xwk` (total) | `slots` | `phiRec` | `sel_err` (`p1_err`) | `p0_err` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`XFER_C09_P1`** | 120s `V4SF v12` | `--c09-func-geom` | **`7`** | **`11`** (`+6` new) | **`128`** | **`47`** | `0.3893` | `0.3899` |
| **`XFER_SHAM2C09_P1`** *(pure-history)* | 120s `SHAM` | `--c09-func-geom` | `0` | `1` (`+1` new) | `29` | `46` | `0.3894` | `0.3899` |
| `XFER_NOSIL_P1` *(no-silence)* | `0s` silence | `--c09-func-geom` | `1` | `1` (`+1` new) | `49` | `28` | `0.3890` | `0.3942` |
| `XFER_C08_P1` | 120s `V4SF v11` | `--c08-self-dev` | `0` | `1` (`+0` new) | `57` | `0` | `0.3891` | `0.3899` |
| `XFER_COLD_P1` *(cold fresh)* | None | `--c09-func-geom` | `1` | `2` | `48` | `28` | `0.3587` | `0.3895` |

#### C. 24-Hour Live `SignificanceField` Stress Test & Human-Readable Trace (`Wave 2`, [`wave2_v12_24h`](campaign09_evidence/wave2_v12_24h_day.json))
- **Real 165-item corpus (`864,000` ticks @ 10 Hz):** `bops=4 (phiD=8)`, `comm_links=2`, `cross_wakes=19`, `LawTV=0.468` (`+45%` vs C08 v11's `0.323`), flat `41.6 → 44.5 us/tick`, bounded `w_endo_frob=1.93`, `all_finite=true`.
- **24-Hour Pure Isotropic Null World (`864,000` ticks):** **exact `0` FP** across every mechanism (`ops=0, bops=0, comm=0, slots=0, nov=0, xwk=0, mrg=0, lawTV=0.000, rest=98.92%`).
- **Human-Readable Vignette (`v4_eval_c09_live_trace`, zero labels, zero LLM):** `BilinOp #0` (`1.92×` Ginibre edge, `support=27`) extracted *"upstream hollow-willow / paw-print clue → Rufus the terrier reacts/reveals"* across separate episodes (`RB08` & `RB13`), with commutator `J[0,2] = +0.323` unlocking settling (`BilinOp #2`) while squall/disturbance (`BilinOp #1`) opposed it (`J[1,2] = -0.292`).
- **Integrity (`v4_test_c09_integrity`):** **`34/34 PASS` under ASan+UBSan** (byte-exact `V4SF v12 + V2C9 + V4RI v3` round-trip, 20-sweep continuation parity, fail-closed `v11`/`V2C9`/`is_observed==1`/`NaN` rejection, surgical `ablate_bilinear_op` & `BILIN_OPS_ONLY` transplant, `0` null-world FP).

---

### 2. Controlled Track A Labs & GPU Scaling Microbenchmark (Clearly Separated from Live Runtime)

| Lab / Host | Scope & Mechanism | Key Result | Honest Baselines & Boundaries |
|---|---|---|---|
| **Wave 1A (`x299 cuda:0`, RTX 3080 Ti, `n=32`, $O(64)$-rotated)** [`wave1a`](campaign09_evidence/wave1a_bilinear_commutator.json) | Bilinear SVD + $\Phi(x)$ + gauge-invariant commutator $A_n A_m = J_{m,n} u_n v_m^\top$ (`74.15 ms` GPU kernel) | `Ops=3.00`, `FuncAUROC=1.000`, `Hop2=0.960`, **`Hop3=0.671`**, **`WB_5shot=+0.959±0.009`**, **`AblDrop=0.960 / T3Keep=1.000`**, `NullQuiet=1.000` | Crushes `C08_ADDITIVE` (`Hop2=0.323, WB=-0.005`), `MLP` (`0.651, +0.113`), `k-NN` (`0.053, +0.613`), `SHAM`/`NO_SIL`. `ONLINE_RIDGE_RAW` led `Hop2` (`1.000`) & `FuncMarg` (`0.996 vs 0.917`) when `N>D`, but trailed `Hop3` (`0.637`), `WB_5shot` (`+0.828±0.070`), and surgical ablability (`0.000`). |
| **Wave 1B (`x299`, real corpora `c08` $\leftrightarrow$ `c05`, 0 text/ep overlap)** [`wave1b`](campaign09_evidence/wave1b_real_phi_transfer.json) | Strictly prospective real-story transfer (256D & V4 64D Hadamard) | `c08→c05`: `BILINEAR_PHI_ADAPT` **`7.0×`** sham in 256D (`+0.191 vs +0.027`), **`2.2×`** in 64D (`+0.171 vs +0.076`); **`WARM_RIDGE_ONLINE` beat `COLD_RIDGE_ONLINE` (`0.2603 vs 0.2705`, `err2 0.2845 vs 0.2959`)**; `Null64D = 0.00` ops | `PRIOR_ADDITIVE_C08` actively hurt (`dcos1 = -0.151/-0.156`). Low-rank `BILINEAR_PHI_ADAPT` trailed full-space `COLD_RIDGE` (`0.2816 vs 0.2705`). Reverse `c05→c08` (65 source trans) was null (`+0.0489 vs +0.0492` sham in 64D). Commutator `J` on real stories was marginal (`±0.0009`). |
| **Wave 1C (`lenobox`, `n=32`, $O(64)$-rotated)** [`wave1c`](campaign09_evidence/wave1c_async_hetero_phi.json) | Async local rest + refractory waking + $\Phi$-perception + dual-gated merge | `CrossWake=6.66` (`100%` targeted, **`0.000` runaway** vs `34.4%` without refractory), **`LawTV_AB=0.521` (`19.5×` V11)**, **`ConfusedCueSep=0.875`** (`raw_cos=0.84` vs `0.628` raw / `0.362` sham), `Merge=5.94`, `RoleRet=1.000`, `NullFP=0.000` | `RAW_PERCEPT_ONLY` slightly edged `LawTV_AB` (`0.547`) at `15.3×` lower CPU cost (`0.319 vs 4.880 us/tick`); $\Phi$'s specific causal win is `ConfusedCueSep` (`+0.247`). |
| **Wave 2 GPU Scale (`x299 cuda:1`, RTX 5060 Ti `sm_120`, 32 MiB L2)** [`wave2_gpu`](campaign09_evidence/wave2_gpu_scale.json) | Fused L2-resident `V4SF v12` kernel (`K=16/64/256 × M_dur=128..2048`) | **CPU↔GPU parity `2.98e-7` (`0` mismatches)**; bounded `probe_k=64` flat **$O(1)$** across `16×` bank growth: **`12.19 us/tick`** (`K=64`, `8.66×` vs full scan, `8,200×` RT) and **`29.93 us/tick`** (`K=256`, `11.75×`, `3,341×` RT, `1.17 MiB` = 3.7% L2) | Standalone CUDA microbenchmark (not full `ContinuumEngine`); recall trade-off of `probe_k=64` vs `full_scan` at `M_dur=2048` not yet measured. |
| **Wave 3C (`lenobox`, `n=32`, `I79` Meta-$\Phi$)** [`wave3c`](campaign09_evidence/wave3c_meta_phi_unlock.json) | Self-referential Stage-2 SVD on $\Phi^{(1)} \otimes \Phi^{(1)}$ (`10D` vs `2080D`) | **`32/32` exact rank (`S1=2, S2=1`)**, **`MetaOpCos=0.9853`**, **`ConjContCos=0.6989`**, `ConjPredCos=0.4469`, `8.6 ms` (`1,733×` faster than MLP); **`0.0000`** spur on `LINEAR_ONLY` & `NULL` | Crushes `RAW_QUADRATIC_RIDGE` (`0.0473`, `14.8×`↓), `ONLINE_MLP_2LAYER` (`0.0370`, `18.9×`↓), and `SHAM_PHI_STAGE2` (`0.0000`). Standalone Track A lab (not yet integrated in live `V4SF v12`); exact bilinear+product generative match. |

---

## Part III — Independent Scientific Review & Transparent Disclosures

An independent read-only adversarial audit (`Gemini Helium High`) reviewed the entire `V4SF v12` diff and all Wave 1–3 evidence JSONs:
1. **Blockers Caught & Fixed Before PR:**
   - **Blocker #1 (swap-remove `pick_k == last` aliasing):** Guarded `last != pick_k` during redundant-region merge and cleared tail `asm_phase`/`asm_omega`/`asm_fatigue`.
   - **Blocker #2 (`synth_pool[si].src_a` staleness on merge):** Invalidated/remapped `synth_pool` entries referencing `dd`/`last` during merge.
   - **Blocker #3 (Wave 3B ancestor contamination):** Wave 3B (`wave3b_vivarium_twins_unseen_c05.json`) is explicitly classified **diagnostic only** (because `REF_ANCESTOR` ran without `--c04-sig-inhibit-silence` and under `--pred-law P2b`); clean silence-causality claims rest on **Wave 4A** (`REF_PURE_READ`, `bops=0, slots=0`, `--pred-law P1`).
   - Re-verified **`34/34 PASS`** under ASan+UBSan after all fixes.
2. **Additional Transparent Disclosures:**
   - **Live `c09_region_merges == 0`:** Dual-gated merge is validated in Wave 1C (`5.94/6` merges, `1.000` role retention), but real-story assembly prototypes in `Wave 2/3A/4A` did not cross the strict `0.88` cosine + `0.12` TV gate.
   - **Online `phi_w` reset on re-extraction & stale retention:** New transitions mark `bilin_dirty=1`, resetting `phi_w=1.0` upon re-extraction; if a structured world shifts to pure noise (`new_cnt == 0`), previously extracted `bilin_ops` are retained (stationary null worlds remain `0` FP).
   - **Asymmetric `--c09-op-sham`:** Freezes `phi_w=1.0` and disables wakes/merges, while `durable_bank` reads in `eval_basis_ops_locked` are gated by `durable_count` (naturally `0` hits in Wave 3A/4A sham).
   - **Surgical `XFER_BILIN_TX_P1` live guard:** `ContinuumEngine`'s cross-prefix watermark check rejected transplanting `SIB_C09` into `REF_PURE_READ` because `SIB_C09` advanced `max_public_rel_seq` on internal silence ticks; surgical `BILIN_OPS_ONLY` transplant is unit-verified in `v4_test_c09_integrity`.
   - **Fleet Allocation:** `x299 cuda:0` (RTX 3080 Ti: Wave 1A, Wave 3A 3-seed), `x299 cuda:1` (RTX 5060 Ti: Wave 2 Blackwell GPU scale, Wave 3B diagnostic, Wave 4A pure-read P1), `x299` CPU (Wave 1B real corpora, 24h stress, ASan integrity), `lenobox` 12t CPU (Wave 1C async hetero $\Phi$, Wave 3C `I79` Meta-$\Phi$).

---

## Part IV — Next Doors (Campaign 10 Opportunities)

1. **Unify `SignificanceField` Functional Geometry with `ContinuumEngine` `P1`/`P2b` Selection:** Replace stale prior-world `SampleStore`/`RdvIndex` dominance with confidence-gated bilinear + sparse-durable candidate scoring so Wave 1B's real-corpus transfer (`WARM_RIDGE` beating `COLD_RIDGE`) translates directly into live `selected_policy_cos_error` gains on unseen storyworlds.
2. **Integrate `I79` Meta-$\Phi$ ($\Phi^{(1)} \otimes \Phi^{(1)}$) into Live `V4SF v13`:** Turn acquired bilinear coordinates into a live second-order perceptual surface for discovering nonlinear conjunctive rules in silence.
3. **Device-Resident `V4SF v12` Kernel Integration:** Connect Wave 2's Blackwell `12.19 us/tick` (`K=64, M_dur=2048`) kernel into live `ContinuumEngine` and measure `probe_k` recall vs latency at multi-day scale.

---

## 7. Part II (Authorized Continuation, Waves 5–9): Recursive Understanding, Gauge Shielding & Polar Isometric Lifelong Continuity (`I80–I83`)

Following Valentyn's continuation question — *"Can an acquired way of understanding become the foundation for developing another way of understanding, and how might its acquired representations remain meaningful as its organization itself changes?"* — we pursued four successive theoretical and empirical breakthroughs (**`I80–I83`**) alongside live `V4SF v13.1 + V3C9` integration and a Round-2 Independent Scientific Review.

### 7.1 Wave 5A (`I80`): Covariant Parallel Transport (`x299 cuda:0`, `n=32`, Zero Era-1 Replay)
- **Evidence:** [wave5a_covariant_transport.json](campaign09_evidence/wave5a_covariant_transport.json), [v4_eval_c09_wave5a_covariant_transport.cu](../v4/apps/v4_eval_c09_wave5a_covariant_transport.cu).
- When Stage-1 $\Phi^{(1)}$ rotates $35^\circ$ in Era 2 under `M_cap=3` with **zero Era-1 raw replay**, covariant parallel transport $Q_{\text{new}} = (R^+)^\top Q_{\text{old}} R^+$ achieved `Era1_Retain = 0.7464`, `CrossEra_Unlock = 0.7308`, `Evict_Era1Retain = 0.7676`, `Evict_NewCap = 0.8891` (`100%` idle recycle, `13.2×` load-bearing vs idle separation `0.3293 vs 0.0250`), outperforming `FREEZE_AND_APPEND` (`Evict_NewCap = 0.0788` ossified), `ANCHOR_REGROUND` (`0.4901 ± 0.2059`), `NAIVE_NO_TRANSPORT` (`-0.0643`), and `ONLINE_MLP_EWC` (`0.0155`). *(Scope note: `SlotEvict_Protect` seeded true `v_idle` into `V_cap[:,2]`; Waves 8–9 closed this by discovering `v_idle` end-to-end.)*

### 7.2 Wave 5B (`I81`): Recursive Depth-3 Ladder & Cross-Level Commutator (`lenobox`, `n=32`)
- **Evidence:** [wave5b_recursive_depth3.json](campaign09_evidence/wave5b_recursive_depth3.json), [v4_eval_c09_wave5b_recursive_depth3.cpp](../v4/apps/v4_eval_c09_wave5b_recursive_depth3.cpp).
- Promoting Stage-2 $\phi^{(2)}$ back into the observable substrate unlocked a 3-way cubic law ($D^3 = 262,144$ raw dims) in $O(M)$ dims with `32/32` exact rank (`S1=3, S2=1, S3=1`), `D2_AxisCos = 0.9862`, `D3_AxisCos = 0.9511`, **`D3_PredCos = 0.6618 ± 0.0836`** (`15.6×` `SHAM_PHI_DEPTH3 = 0.0423`, **`67.5×`** 3-layer Adam MLP `0.0098`, `104×` faster), and **`CrossComm_Top1Acc = 1.0000`** (`32/32`), with exact `0.0000` spurious detections on both `DEPTH2_ONLY_WORLD` and `NULL_ISOTROPIC`.

### 7.3 Wave 8 (`I82`): Recursive Gauge-Shielded Covariant Tower & Holonomy (`lenobox`, `n=32`)
- **Evidence:** [wave8_gauge_shield_holonomy.json](campaign09_evidence/wave8_gauge_shield_holonomy.json), [v4_eval_c09_wave8_gauge_shield_holonomy.cpp](../v4/apps/v4_eval_c09_wave8_gauge_shield_holonomy.cpp).
- **Recursive Gauge Shield Theorem:** Across 4 eras (`105°` cumulative L1 rotation + `35°` L2 rotation + novel `v_new` under `M_cap=4`, **zero Era-1 replay**):
  - **Era 2 (`Q^(3)` untouched):** Transporting $Q^{(2)}$ via $R^{(1)+}$ automatically shielded Level-3 (`D3_Retain_E2 = 0.3674` = **85.9%** of Era-1 ceiling `0.4277`), whereas `NO_TRANSPORT_NAIVE` collapsed (`D2 = -0.0272, D3 = 0.0316`).
  - **Era 3 (L2 rotates $+35^\circ$):** Recursive $R^{(2)+}$ retained **`D3_Retain_E3 = 0.3591`** (**`24.8×`** `L2_ONLY_NO_L3_XPORT = 0.0145`).
  - **Closed-Loop Holonomy (`+35°, +35°, -35°, -35°`):** Exact `0.0000 ± 0.0000` (invertible) vs `0.7357 ± 0.0753` (1D lossy); internal $\tau_{\text{cum}}$ correlated with unobservable Era-1 retention at `r = -0.6301` (exact) / `-0.6205` (noisy-SVD).
- **Surprise Lifelong Failure Mode Discovered:** Iterated raw pseudoinverse $(R_t^+)^\top Q R_t^+$ suffered **exponential scale inflation (`7.69×` in 5 noisy steps; $O(\sigma^{-2T})$)** under finite-sample SVD attenuation ($\sigma \approx 0.81$), and `DEPTH2_ONLY_WORLD` showed `1/32` (`0.0312`) Stage-3 FP at `z_OOF_S3 = 4.5`.

### 7.4 Wave 9 (`I83`): Polar/Procrustes Partial-Isometry Transport Across 20 Consecutive Eras (`lenobox`, `n=32`)
- **Evidence:** [wave9_polar_isometric_20era.json](campaign09_evidence/wave9_polar_isometric_20era.json), [v4_eval_c09_wave9_polar_isometric_20era.cpp](../v4/apps/v4_eval_c09_wave9_polar_isometric_20era.cpp).
- Replacing raw $R_t^+$ with the **Polar/Procrustes Partial Isometry** $P_t = U_{\text{keep}} V_{\text{keep}}^\top$ ($\sigma_k > 0.25$, $Q_{\text{new}} = P_t Q_{\text{old}} P_t^\top$) across a **20-Era Lifelong Marathon ($665^\circ$ L1 + $105^\circ$ L2 + Era-20 `v_new` arrival under `M_cap=4`, ZERO Era-1 replay)**:

| Arm (`n=32`, Zero Era-1 Replay) | `D2_Retain` (`E1 → E20`) | `D3_Retain` (`E1 → E20`) | `ScaleRatio_Q2` (`E20`) | `ScaleRatio_Q3` (`E20`) | `NewCap_E20` | `IdleRec_E20` |
|---|---|---|---|---|---|---|
| **`POLAR_ISOMETRIC_I83`** | **`0.7309 → 0.6892`** (**94.3%**) | **`0.3671 → 0.3011`** (**82.0%**) | **`0.9497×`** (`1.0000` E1–E19) | **`0.9462×`** | **`0.8248`** | **`0.8438`** |
| `RAW_PINV_I80` | `0.7309 → 0.3639` | `0.3671 → 0.1178` | `9,776.94×` (blowup) | `98.41×` | `0.8166` | `0.7188` |
| `NO_TRANSPORT_NAIVE` | `0.7309 → 0.0582` | `0.3671 → -0.0061` | `1.0000×` | `1.0000×` | `0.9079` | `0.0000` |
| `FREEZE_AND_APPEND` | `0.7309 → 0.7309` | `0.3671 → 0.3671` | `1.0000×` | `1.0000×` | `0.0970` (ossified) | `0.0000` |

- **20-Era Closed-Loop Holonomy (`700°`):** `POLAR_ISOMETRIC_I83` cut directional holonomy **`2.0×`** (`0.2179 vs 0.4354`), `D2_drop` **`4.0×`** (`0.0181 vs 0.0728`), and `D3_drop` **`3.5×`** (`0.0318 vs 0.1099`), at exact `ScaleRatio = 1.0000 ± 0.0000` (vs `7,659.56×`).
- **Grassmannian Self-Monitored Curvature ($\tau_{\text{grass}}$, zero Era-1 data):** Cleanly detects rank-dropping subspace loss (`invertible_20era = 0.0000`, `drop_1d = 0.4660`, `drop_2d = 0.8450`; Pearson `r(tau_grass, D2_Retain) = -0.8267` vs `-0.4422` for `tau_raw`).
- **Null Controls (`z_OOF_S3 = 4.8`):** Exact **`0/32` FP** on both `DEPTH2_ONLY_WORLD` (`SpurS3 = 0.0000`) and `PURE_NULL` (`SpurS1/S2/S3 = 0.0000`).

### 7.5 Live `V4SF v13.1 + V3C9 + I83` Integration, Wave 6A/7A/7B Evidence & Round-2 Audit
- **Runtime Upgrade:** Integrated live `I79` `MetaPhiNode[4]` (`is_observed=0`), fail-closed `"V3C9"` (`0x39433356u`) trailer, and `I83` **`polar_partial_isometry_small`** + Grassmannian $\tau_{\text{grass}}$ into [significance_field.hpp](../v4/runtime/significance_field.hpp) and [significance_field.cpp](../v4/runtime/significance_field.cpp).
- **Wave 6A Honest Negative & Fix:** Initial `V4SF v13` with forced post-hoc `alpha_fg` unit steps in raw uncentered 256D overshot unseen `c05` transitions (`0.3890 → 0.4037`) and churned `xport = 81` during reading. `V4SF v13.1` removed `alpha_fg`, folded Meta-$\Phi$ into `eval_basis_ops_locked` `OP 2`, gated extraction to `sensory_drive_ema < 0.25f`, and tightened Stage-2 gating to `1.50 * rect_gin, sup2 >= 5`.
- **Wave 7A (`n=3` seeds `9921–9923`, `x299 gpu0 + gpu1` via `rlease`, [wave7a_v13_1_g0.json](campaign09_evidence/wave7a_v13_1_g0.json), [wave7a_v13_1_g1.json](campaign09_evidence/wave7a_v13_1_g1.json)):**
  - Pure-read ancestor (`bops=0, slots=0`) → 90s silence → 100% unseen `storyworld_c05` under `--pred-law P1` (`0` leaks across all 15 runs):
  - `XFER_V13` achieved **`durHits = 9.67`** (`5.8×` pure-history `XFER_SHAM2V13 = 1.67`, `9.7×` `XFER_NOSIL = 1.00`, `0.00` `XFER_C08`), **`xwk = 7.67`** (`23.0×` `SHAM2V13 = 0.33`), and **`slots = 128.0`** (`7.5×` `SHAM2V13 = 17.0`), with zero overshoot (`sel_err = 0.3890, gain = -0.0010`) and `xport = 0` during reading.
- **Explicit Scope Boundaries (Aligned with Round-2 Independent Scientific Review — `PASS WITH MINOR FINDINGS`, `Gemini Helium High`):**
  1. **Live `mphi = 0` on real prose at `1.50 * rect_gin`:** Live `I79`/`I83` Meta-$\Phi$ and Polar transport are verified in `v4_test_c09_integrity` synthetic Era-1→Era-2 tests (and Track A Waves 5A/5B/8/9), NOT exercised on real prose corpora yet (where `1.50×` safely abstained). Live Stage-2 eval is also uncentered/approximate vs centered Track A labs.
  2. **Foreground `P1 sel_err` parity:** Forked arms remained tied on raw uncentered 256D `P1 sel_err` (`0.386–0.389`; `XFER_COLD = 0.359` evaluated `108–110` vs `141–147` events and is not directly comparable). Closing the `MetaLawRouter` (`97.3%` `OP 0/1`) + centered-residual foreground gap remains the primary Campaign 10 target.
  3. **Wave 7B (`wave7b_v13_1_multiera.json`):** `ERA1_C08` (`sel=0.4368 vs p0=0.4515`) and `ERA2_C05` (`sel=0.3891 vs p0=0.3933, bilHits=778, durHits=20, xwk=25`) succeeded cleanly; `ERA3_C08_RETURN` recorded `obs = 0` (omitted `--c02-split all`, now fixed in script) and is reported strictly as a 60s silence continuation (`xwk 25→30`).
  4. **All Round-2 Reviewer Edge-Case Fixes Landed & Verified:** Cleared stale `Q_form` when `kept == 0` or `old_cnt < 2`; guarded NaN/zero `sigma_cut` in `polar_partial_isometry_small`; cleared recipient `meta_phi_ops` on `BILIN_OPS_ONLY` transplant; added non-empty `V3C9` byte-exact round-trip + truncated `V3C9` fail-closed + `tau_grass ∈ [0, 1]` checks to `v4_test_c09_integrity`.

---

## 8. Part III (Wave 10 / `I84`): Solving Real-Embedding Higher-Order Acquisition in the Living Medium & GPU Utilization Diagnosis

Following Valentyn's follow-up challenge — *"Why does our individual still not acquire higher-order representations from its real experiences, and why is GPU utilization low?"* — we audited the live `SignificanceField` against both existing corpora (`c08`, `c05`, `c06`, `rb05`) and three controlled natural-English prose worlds embedded via the live local `llama.cpp` `embed` server (`||mu|| = 0.830` narrow cone).

### 8.1 Four Interlocking Root Causes Uncovered & Fixed (Zero Threshold Lowering)
1. **Experience Structure (`c08`):** After stripping `is_silence=1` duplicates from `c05`/`c06`, clean `c08 + c05` (`N=194` short descriptive vignettes) has strong Stage-1 (`11.00×` Ginibre) but genuinely zero Stage-2 (`s2/p99 = 0.67–0.72×`). Staying quiet on `c08` was scientifically right.
2. **Buffer Starvation (`kMaxObsTransitions = 64 → 256`):** Even on conjunctive real `llama.cpp` prose (`REAL_CONJ_PROSE`, Weather × Tide), `N = 64` starved Stage-2 (`s2/gin = 1.09×, mphi = 0`), whereas `N = 240` unlocked it (`s2/gin = 2.53×, OOF = +0.1699`).
3. **Stage-1 `sigma_m` Under-Subtraction Bug:** Live `dor -= sigma_m * phi_i * u_m` only subtracted ~10% of Stage-1's linear signal on narrow cones, leaking linear signal into Stage-2 (`REAL_LIN_PROSE` false-triggered `mphi = 2`). Replaced with **exact Modified Gram-Schmidt OLS residualization (`R_res ⊥ span(1, Phi^(1))`)** + compact `M_s1 <= 4` (`P <= 10`).
4. **Spherical `center_256` Distortion + Prospective Temporal Split-Half OOF (`I84`):** `center_256` (`normalize(z - mu256)`) warped narrow cones by `1/||z - mu||` and collapsed Stage-2 OOF `4.4×` (`+0.1699 → +0.0388`). Switching `ObsTransition`, `eval_basis_ops_locked`, and online `phi_w` updates to **stationary unwarped Hadamard-64 coordinates** and adding an anisotropy-invariant **prospective temporal split-half OOF gate (`[0..N/2) → [N/2..N)`, `t_oof >= 2.5`)** alongside unchanged `1.50 * rect_gin` delivered **7/7 clean separation directly inside the live C++ `SignificanceField`** ([v4_eval_c09_wave10_real_prose_meta_phi.cpp](../v4/apps/v4_eval_c09_wave10_real_prose_meta_phi.cpp), [wave10_real_prose_meta_phi.json](campaign09_evidence/wave10_real_prose_meta_phi.json)):

| Live C++ `SignificanceField` on Real `llama.cpp` 256D Prose | `N` | `bops` | `mphi` | `xport` | `tau_grass` | `mpHits` | Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| **`REAL_CONJ_PROSE_N240`** (Weather × Tide) | 240 | 3 | **1** | 0 | `0.0000` | **13** | **Live Meta-$\Phi$ unlocked!** |
| `REAL_CONJ_PROSE_N64_STARVED` (old 64-slot cap) | 64 | 2 | **0** | 0 | `0.0000` | 0 | Confirms `N=64` starvation |
| `REAL_LIN_PROSE_N240` (same inputs/cone, linear) | 240 | 5 | **0** | 0 | `0.0000` | 0 | **0 FP** |
| `REAL_SHUF_PROSE_N240` (shuffled transitions) | 240 | 3 | **0** | 0 | `0.0000` | 0 | **0 FP** |
| `C08_CLEAN_MULTISTORY_N164` (vignettes) | 164 | 2 | **0** | 0 | `0.0000` | 0 | Honest abstention |
| `ISOTROPIC_NULL_N240` (Gaussian noise) | 240 | 0 | **0** | 0 | `0.0000` | 0 | **0 FP** |
| **`REAL_CONJ_PROSE_ERA1_TO_ERA2_POLAR_I83`** ($35^\circ$ Era-2 shift) | 240 | 4 | **1** | **1** | **`0.0000`** | **54** | **Live `I83` Polar Transport on real prose!** |

*(Round-3 Independent Scientific Review (`Gemini Helium High`, `PASS WITH MINOR FINDINGS`) scope notes & fixes: (1) `REAL_CONJ_PROSE` is a controlled natural-English prose world embedded via real `llama.cpp` `embed`, not an uncurated web stream (`lin_curr` has `16` unique outcomes vs `137` for `conj_curr`/`shuf_curr`, paired with exact-marginal `REAL_SHUF_PROSE`); (2) `mpHits` measures live Stage-2 operator activations inside `eval_basis_ops_locked`, not held-out cosine error or end-to-end `P1 sel_err` gain — and `41` of the `54` Era-2 `mpHits` accrued during Era-2 ingestion prior to Era-2 transport; (3) the pairwise `(2d, 2d+1)` 35° Era-2 rotation commutes with the 4-fold Hadamard projection, cleanly verifying the isometric transport path (`tau_grass = 0.0000`) rather than rank-dropping projection loss; (4) `v_dom`, `Q_lin`, and `p_mean/p_std` are computed on the full valid buffer prior to the `[0..N/2) → [N/2..N)` internal temporal stability check; (5) both Round-3 runtime findings — isolating stationary Hadamard-64 `c09_raw_obs` from `proj_c`-frame `obs_transitions` so `op_nodes`/`W_endo_256`/awakening/mitosis stay 100% frame-pure, and deflating `C2_A` with an independent seed for `k == 1` — are fixed and re-verified under ASan+UBSan.)*

### 8.2 Wave 11A: Prospective Held-Out Behavioral Verification on Real `llama.cpp` Prose (`48` Unseen Transitions)
- **Evidence:** [v4_eval_c09_wave11a_real_prose_heldout.cpp](../v4/apps/v4_eval_c09_wave11a_real_prose_heldout.cpp), [wave11a_real_prose_heldout_behavior.json](campaign09_evidence/wave11a_real_prose_heldout_behavior.json).
- Training strictly on the first `192` real prose transitions → silence → evaluating on the last `48` **100% unseen** real prose transitions (zero learning during eval):
  - **`LIVE_V14_FULL_N192` (`mphi = 1`, `hoMpHt = 36/48`):** `HO_Err = 0.17464` (**`-45.5%`** vs persistence `0.32051`, `DeltaCos = +0.6752`), beating `LIVE_V14_N64_STARVED` (`mphi = 0`, `HO_Err = 0.17913`, `DeltaCos = +0.6638`) and `LIVE_V14_OP_SHAM` (`HO_Err = 0.20101`, `DeltaCos = +0.6125`).
  - **`LIVE_V14_ERA2_ROT35_POLAR_I83` (`mphi = 1, xport = 1, tau_grass = 0.0000`):** Fires **`20/48` post-transport held-out Meta-$\Phi$ hits** on the 48 unseen $35^\circ$-rotated transitions, achieving `HO_Err = 0.17846` (**`-44.3%`** vs persistence, `DeltaCos = +0.6660`), still outperforming both `N64_STARVED` and `OP_SHAM`.

### 8.3 Low GPU Utilization Diagnosis & Wave 11B Blackwell Batched Cohort Solution
- **Diagnosis:** Live `continuum_v4_run` ([continuum_v4_run.cpp:667-669](../v4/apps/continuum_v4_run.cpp#L667-L669)) paces `elapsed_ms` against wall-clock `steady_clock` (`100,000 µs/tick` at 10 Hz) and sleeps on CPU (`sleep_for(1ms)`) for **>99.8%** of wall time while Wave 2's Blackwell kernel completes a tick in `12.19 µs` (`0.012%` GPU duty cycle), and `SignificanceField` still runs on host CPU.
- **Wave 11B Empirical Proof (`x299 gpu1` RTX 5060 Ti `sm_120` via `rlease`, [v4_eval_c09_wave11b_gpu_cohort_throughput.cu](../v4/apps/v4_eval_c09_wave11b_gpu_cohort_throughput.cu), [wave11b_gpu_cohort_throughput.json](campaign09_evidence/wave11b_gpu_cohort_throughput.json)):**
  - 2D grid `(K=64, B)` with `blockIdx.y = individual_id`, zero `sleep_for`, independent per-individual state:
  - **Exact parity & isolation (`B=4`):** `max_abs_diff = 3.58e-7` (`M=512`) / `4.77e-7` (`M=2048`), `0` discrete mismatches vs CPU, and **`0.000e+00`** diff vs isolated `B=1` GPU (zero cross-individual leakage).
  - **Throughput (`B=64, M_dur=2048, probe_k=64`):** **`2.6165 µs/individual/tick`** (**`4.69×`** faster per individual than `B=1`'s `12.26 µs`), delivering **`382,193` individual-ticks/s = `10.62` simulated individual-hours per wall-second** at 10 Hz (a 64-individual × 24h cohort finishes in `~2.4 min` vs `1,536` wall-hours at 10 Hz).
- **Campaign 10 Integration Path:** (1) `--sim-clock` fast-time mode in `continuum_v4_run`; (2) batched `B = 16–64` GPU cohort driver; (3) device-resident `SignificanceField` kernel + decoupling C08/C09 silence extraction from C04 retrograde cue-queue drainage.

---

## 9. Part IV (Waves 12–15, `I85–I87` + 7-Day Live Longevity): Retroactive Re-Interpretation, Inter-Individual Grafting, Blind-Spot Curiosity & Multi-Day Endurance

### 9.1 Wave 12 (`I85`): Retroactive Re-Interpretation of Past Experience (`lenobox`, `n=32`)
- **Evidence:** [v4_eval_c09_wave12_retro_reinterp.cpp](../v4/apps/v4_eval_c09_wave12_retro_reinterp.cpp), [wave12_retro_reinterp.json](campaign09_evidence/wave12_retro_reinterp.json).
- Era 1 alone finds `S1=1, S2=0` (hidden `u_retro * p1 * p2` invisible without `v2`); Era 2 acquires `{v2, v3}` with zero occurrences of `u_retro`. Re-projecting stored Era-1 memories through the newly expanded Era-2 lens `{v1, v2, v3}` during zero-input Era-2 silence unlocked `u_retro * p1 * p2` on **`32/32` seeds** (`t_oof = 7.15`, `RetroAxisCos = 0.9891`, **`RetroPredCos = 0.7224`** = 98.5% of finite-sample ceiling `0.7335`) vs `FORWARD_ONLY_NO_RETRO` (`0.0000`), `SHAM_ERA2_LENS` (`0.0180`, `40×` lower), `RAW_QUADRATIC_ERA1` (`0.2199`, `3.3×` lower), and `ONLINE_MLP_SEQUENTIAL` (`-0.0032`), AND synthesized a **never-observed Era-1↔Era-2 2-hop commutator bridge** on **`32/32` (`100%`)** of seeds (`ChainCos = 0.6901`), with **`0/32` FP** on both `LINEAR_ONLY_ERA1` and `PURE_NULL_ERA1`.

### 9.2 Wave 13 (`I86`): Inter-Individual Polar Grafting & Geometric Developmental Readiness (`x299` CPU, `n=32`)
- **Evidence:** [v4_eval_c09_wave13_inter_indiv_graft.cpp](../v4/apps/v4_eval_c09_wave13_inter_indiv_graft.cpp), [wave13_inter_indiv_graft.json](campaign09_evidence/wave13_inter_indiv_graft.json).
- With **zero shared raw memories** and **zero conjunctive training** in Recipient B (shared ambient $\mathbb{R}^{64}$ sensor space), zero-shot `POLAR_GRAFT_I86` ($Q^{(2)}_B = P_{B \leftarrow A} Q^{(2)}_A P_{B \leftarrow A}^\top$) achieved **`100.3%`** of Teacher A's own held-out cosine (`0.7910` vs `0.7884`, `R² = 0.5942` vs `0.5982`) on `1_READY_ROT40` ($40^\circ$ rotated frame), crushing `RAW_PINV_GRAFT` (`0.347`, `5.0–84.6×` scale blowup, `R² = -15.14`), `NAIVE_RAW_TRANSPLANT` (`-0.020`), `SHAM_GRAFT` (`0.089`), and 5-shot `ColdB` (`0.4726` even with oracle `u_meta,A`).
- Pre-graft **`Readiness_smooth`** predicted post-graft functional mastery across all `160` recipients at **Pearson `r = 0.9693`, AUROC = `0.9997`**, and `tau_grass_050 <= 0.35` admitted ready vs unready recipients at **`AUROC = 1.0000, F1 = 1.0000`** (`64/64` vs `64/64`; all-5 `AUROC = 0.9909, F1 = 0.9846`).

### 9.3 Wave 14 (`I87`): Autonomous Spectral Blind-Spot Discovery vs Noisy TV (`x299` CPU, `n=32`)
- **Evidence:** [v4_eval_c09_wave14_blind_spot_discovery.cpp](../v4/apps/v4_eval_c09_wave14_blind_spot_discovery.cpp), [wave14_blind_spot_discovery.json](campaign09_evidence/wave14_blind_spot_discovery.json).
- Combining Marchenko-Pastur spectral excess (`mp_ratio > 1.25`) with cue-to-residual coherence (`k`-NN Moran's $I$ + 1st/2nd-moment cue-energy on $\log(r_i^2 + \epsilon)$, `z_coh_full > 3.72`) achieved **`0/32` FP** on irreducible noise (`WORLD_A`) and **`0/64` FP** on pure null (`WORLD_D`), detected localized blind spots `32/32` (`u_blind` cos `0.988`, emergently recovering hidden gating cue `v3` at cos `0.877`, unseen test `AUROC = 0.925`) and signed blind spots `31/32` (`u_blind` cos `0.994`, hidden cue `v4` cos `0.878`, unseen `AUROC = 0.823`).
- Defeated both **Noisy TV** (`MSE 35.72 vs 1.58`: `I87_FULL` **`32/32`, `0/32` TV FP, `27,222×` selectivity** vs `NAIVE_MSE 0/32`) and **Adversarial Rank-1 Flickering TV** (`I87_FULL` **`32/32`, `0/32` TV FP** vs `MP_ONLY 0/32, 32/32 FP`). *(Scope limit: isotropic 64D symmetric degree-3 `p1*p2*p3` detected `14/32` in `B2` / `21/32` in `C2` with `0/32` TV FP.)*

### 9.4 Wave 15 v2: 7-Day (`12,096,000` Live Ticks @ 10 Hz) Live `V4SF v14` Longevity & Day-7 Thrash Fix Verification
- **Evidence:** [v4_eval_c09_wave15_7day_longevity.cpp](../v4/apps/v4_eval_c09_wave15_7day_longevity.cpp), [wave15_7day_longevity.json](campaign09_evidence/wave15_7day_longevity.json) (`526.49 s` wall time for `14` simulated days = `12.1M` live ticks).
- **Initial Day-7 Discovery & Surgical Fix:** Our initial 7-day run (`1289d5b`) uncovered a genuine long-horizon failure mode invisible on short runs: once `durable_bank[128]` filled on Day 7's rotated era, `consolidate_durable` overwrote `strength=1.0` slots in an endless circular loop (`xwk = 23,625`, `chn = 54,796`, `us/tick: 43.4 → 61.3`). Gently aging `durable_bank` strengths (`*= 0.995f`) *only* on real incoming observations and refusing circular silence overwrites when `min_s >= 0.99f` **completely eliminated the Day-7 surge**:
  - **Arm A (7-Day Multi-Era Real Prose + Multi-Day Silence, `6,048,000` ticks):** Flat `40.51–49.37 µs/tick` across all 7 days (`xwk` cut **`7,875×`: `23,625 → 3`**, `chn` cut **`54,796×`: `54,796 → 1`**), `lawTV` remained alive (`0.033 → 0.005`), **zero held-out drift across 48h continuous pure silence (`0.17466 → 0.17467 → 0.17466` vs `0.32051` persistence)**, and live `I83` Polar Transport (`xport = 3, mphi = 2`) recovered **`HO_Err = 0.17968`** (`-43.9%` vs persistence) on Day-7 rotated real prose.
  - **Arm B (7-Day Pure Isotropic Null World, `6,048,000` ticks):** **Exact `0` false positives** (`bops=0, mphi=0, xport=0, slots=0, xwk=0, lawTV=0.0000`) and **`98.96%` legitimate quiet rest** at `41.46 µs/tick`.

### 9.5 Wave 16: Integrated Live `V4SF v14` Multi-Scale Verification (`I85 + I86 + I87`) & Honest Real-Prose Limits
- **Evidence:** [v4_eval_c09_wave16_integrated_i85_i86_i87_multiscale.cpp](../v4/apps/v4_eval_c09_wave16_integrated_i85_i86_i87_multiscale.cpp), [wave16_integrated_multiscale.json](campaign09_evidence/wave16_integrated_multiscale.json); **Round-4 Independent Scientific Review (`Gemini Helium High`, read-only): `PASS WITH MINOR FINDINGS`** (`V4SF` bumped to `v14`, ASan+UBSan `41/41 PASS`, `sm_86`/`sm_120` headers OK).
- **Part A (Live `I85` Retroactive Re-Interpretation — Scale-Dependent Emergence):** On synthetic 4-fold Hadamard-invariant Era-1→Era-2 worlds, `N=64` and `N=160` abstained (`retro_unlocks=0`) while **`N=240` unlocked cleanly (`mphi=1, retro_unlocks=1`)**, with **`0` FP** on `LINEAR_ONLY_N240` & `PURE_NULL_N240`. *(Scope note: Wave 16 tests unlock counter rather than Era-1 held-out error; `c09_retro_archive` checkpoint persistence was subsequently added & verified at PI closeout, see §10.)*
- **Part B (Live `I86` Zero-Memory Inter-Individual Polar Grafting on Real `llama.cpp` Prose):** Donor A (`REAL_CONJ_PROSE`, `mphi=1, HO_Err=0.17464`) → Recipient B1 (`REAL_LIN_PROSE`, linear Weather & Tide only, zero conjunctive exposure): **`accepted=true, tau_grass_050=0.0000, readiness_smooth=0.8431, mpHits 0 → 32`** vs disjoint `C08_CLEAN_MULTISTORY`: **`accepted=false, tau_grass_050=1.0000, readiness_smooth=0.0000`**. *(Honest integrated limit: B1's `HO_Err` moved only `-0.00024` (`0.32352 → 0.32328`) because B1's own linear-world `bilin_ops`/`W_fwd`/`MetaLawRouter` still dominate its forecast.)*
- **Part C (Live `I87` Spectral Blind-Spot Monitor — Crucial Real-Prose Falsification Caught!):** On synthetic isotropic worlds, `BLIND_SPOT_LOC` showed clean scale emergence (`N=64/160 → 0`, **`N=240 → active=1, score=6.056`**) with `PURE_NULL_N240 → 0`. **However, running the Round-4 reviewer's `C08_SHUFFLED_N164` control caught a genuine integrated limitation:** while `C08_CLEAN_N164` scored `active=1, score=2.984` (and `REAL_CONJ_PROSE_N240` scored `0`), **`C08_SHUFFLED_N164` ALSO fired (`active=1, score=12.063`)** because live `I87`'s isotropic $\chi^2_D$ 1st-moment gate is miscalibrated on anisotropic real-prose cones (and live `R_res` excludes Stage-1 only, not Stage-2 `meta_phi_ops`). Upgrading live `I87` to a **permutation-calibrated / whitened-cue null** is preserved as a clean Campaign 10 target.

---

## 10. Holistic Evidence Tier Taxonomy, PI Integrity Closeout & Reproducibility Index

To keep every claim strictly bounded to what its experiment actually establishes, all Campaign 09 evidence is separated into **four non-overlapping tiers**:

| Evidence Tier | Waves Included | What It Establishes | What It Does **NOT** Establish |
|---|---|---|---|
| **Tier 1: Mathematical / Track A Synthetic Labs** | W1A (`I76–I77`), W1C (`I78`), W3C (`I79`), W5A (`I80`), W5B (`I81`), W8 (`I82`), W9 (`I83`), W12 (`I85`), W13 (`I86`), W14 (`I87`) | Exact algebraic & statistical mechanism validity under $O(64)$-rotated Gaussian/nonlinear worlds with honest baselines & null controls (`n=32`). | Real-prose cone robustness or full end-to-end `ContinuumEngine` coupling. |
| **Tier 2: Isolated Live `SignificanceField` (`V4SF v14`)** | W1B (real-corpus transfer), W2 (24h `864k`), W10 (`I84` real prose), W11A (held-out real prose), W15 v2 (7-day `12.1M` ticks), W16 (integrated `I85–I87` multi-scale) | Live C++ runtime stability, real `Qwen3-Embedding-0.6B` prose Meta-$\Phi$ unlock (`-45.5%` `HO_Err`), live `I83` Polar Transport, 7-day zero-drift silence & `0` null FP, restart continuity, and honest `I87` real-prose limit (`C08_SHUFFLED`). | End-to-end `ContinuumEngine` `P1` foreground `sel_err` gain (still gated by `MetaLawRouter`). |
| **Tier 3: GPU Microbenchmarks (`sm_120`)** | W2 (`K=64/256, M_dur=128..2048`), W11B (`B=1..64` cohorts) | Exact CPU↔GPU parity (`2.98e-7..4.77e-7`), $O(1)$ bounded probing (`12.19 µs/tick`), and `B=64` batched throughput (`2.62 µs/indiv/tick`, `10.62` sim-h/wall-s). | Live `ContinuumEngine` host-to-device integration (deferred to Campaign 10). |
| **Tier 4: Full Living `ContinuumEngine` (`continuum_v4_run`)** | W3A (`n=3`), W3B (*diagnostic only*), W4A (`P1` pure-read), W6A (*honest negative*), W7A (`n=3` `V4SF v13.1`), W7B (`ERA3 obs=0` disclosed) | Causal structural/developmental transfer on unseen `storyworld_c05` (`5.8×` `durHits`, `23.0×` `xwk`, `7.5×` `slots`, `0` leaks). | Foreground `P1 sel_err` improvement over `SHAM2V13` (remained tied `~0.386–0.389`) or live real-prose `mphi > 0` inside `continuum_v4_run` on `c08` vignettes. |

### PI Closeout Integrity Verifications
1. **Developmental Continuity Across Restart (`V4SF v14`):** `c09_raw_obs`, `c09_raw_cursor`, `c09_retro_archive`, and `c09_retro_cursor` are now serialized & fail-closed validated inside `"V3C9"` (`is_observed == 1u`, `std::isfinite`, cursor normalized `% 256`). Verified in `v4_test_c09_integrity` Test 8: an individual experiencing Era 1 (`bops=1, mphi=0`), checkpointed and restored into a fresh `SignificanceField`, then experiencing Era 2 **retroactively unlocks Era-1 Meta-$\Phi$ (`retro_unlocks >= 1, mphi >= 1`) across the restart boundary**!
2. **Chronological Temporal Validation After Ring-Buffer Rollover:** Both `c09_raw_obs` and `c09_retro_archive` now iterate in strict oldest-to-newest FIFO order `(start + k) % Ntr` when wrapped (`Ntr == 256`). Verified in `v4_test_c09_integrity` Test 9 (`320` transitions, `cursor = 64`): stationary conjunctive law unlocks cleanly (`mphi >= 1`) while a non-stationary sign-flipped law at the retained-window midpoint (`t = 192`) is cleanly rejected (`mphi == 0`).
3. **Full Reproducibility of Real-Prose Worlds:** Deterministic generator committed at [generate_c09_real_prose_worlds.py](../v4/tools/generate_c09_real_prose_worlds.py) with exact model identity (`Qwen3-Embedding-0.6B-Q8_0.gguf`), preprocessing, SHA-256 hashes, and execution commands in [real_prose_worlds_manifest.json](campaign09_evidence/real_prose_worlds_manifest.json).
4. **Durable Future-Work Record:** Unresolved questions and Campaign 10 hypotheses (internally directed precision-weighted routing, permutation-calibrated blind-spot recognition + intrinsic motivation, stratified lifelong episodic reservoirs, accelerated `--sim-clock` / `B=64` vivarium populations, and cross-organ `I86` grafting) are recorded in [notes/2026-12-28-campaign-09-open-questions-and-c10-seeds.md](../notes/2026-12-28-campaign-09-open-questions-and-c10-seeds.md).
