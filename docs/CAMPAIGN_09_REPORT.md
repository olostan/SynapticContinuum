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
