# SynapticContinuum V4 — Campaign 10 Scientific & Developmental Report ("The Inquiring Individual")

**Issue:** [#124](https://github.com/olostan/SynapticContinuum/issues/124)  
**Branch:** `feat/v4-dev-campaign-10`  
**Pinned Starting `main`:** `e84bcf737ba938bd65bdfb2a3ffb8e5d3d1553d8` (post-Campaign 09 PR #123 `a913749` + `AGENTS.md` update)  
**Format / ABI:** `V4SF v15` + fail-closed `"VC10"` (`0x30314356u`) trailer (explicitly rejecting legacy `v14` / `"V3C9"`)  
**Durable Idea Paper:** [`ideas/inquiring-individual-blindspot-disambiguation-and-peer-trust.md`](../ideas/inquiring-individual-blindspot-disambiguation-and-peer-trust.md) (`I88–I98`)  
**Decision Journal:** [`docs/CAMPAIGN_10_DECISION_JOURNAL.md`](CAMPAIGN_10_DECISION_JOURNAL.md)  
**Compact Evidence:** [`docs/campaign10_evidence/`](campaign10_evidence/)  
**Roadmap Alignment:** Primarily exploratory **G2** (endogenous useful development), **G4** (revisable experience-grounded understanding), and **G5** (native information-seeking and initiative). **No self-merge; no automatic gate promotion.** No claim of subjective experience, consciousness, or human-equivalent cognition.

---

## Part I — In Ordinary Terms: What We Discovered and What the Individual Can Now Do

### Closing the Reciprocal Loop: From Passive Understanding to Internally Originated Inquiry
Campaigns 08 and 09 gave the living Continuum an acquired, nonlinguistic coordinate system (**Active Functional Geometry** $\Phi^{(1)}, \Phi^{(2)}$), covariant parallel transport (`I83`), retroactive re-interpretation (`I85`), and a first spectral blind-spot monitor (`I87`). Yet two walls remained:
1. The individual's inquiry system (`query_native_inquiry`, from Campaign 05) was completely disconnected from its acquired functional geometry — it only reacted to 1-step surprise in `ConcernSlot`, and Campaign 09's `I87` blind-spot detector false-triggered on anisotropic shuffled real prose (`C08_SHUFFLED_N164`, `score = 12.063`).
2. Full-engine `continuum_v4_run` slept >99.8% of wall time at 10 Hz (`steady_clock`), making multi-hour or 24-hour full-engine lives impractical inside a research window, while `I85`'s fixed 256-slot FIFO archive forgot Era 1 after a single rollover.

In Campaign 10, we confronted these barriers head-on across five iterative experimental waves and an independent adversarial scientific audit:

1. **Anisotropy- & Autocorrelation-Invariant Blind-Spot Recognition (`I88`, Live `V4SF v15`):**
   - We diagnosed why C09's `I87` failed on real prose: it assumed isotropic cue covariance ($2D$), whereas real `Qwen3-Embedding-0.6B` prose lives in a correlated cone where $2\,\text{tr}(C_x^2) \gg 2D$, AND temporal autocorrelation creates spurious cue-energy alignment.
   - Combining **Full-Tower Residualization** ($R_{\text{res}} \perp \text{span}(1, \Phi^{(1)}, \Phi^{(2)})$), **exact anisotropic trace-moment variance** $\sqrt{2\,\text{tr}(C_x^2)}$, a **circular-shift temporal permutation null**, and an **exact 4-fold Hadamard lift** eliminated false positives across isotropic nulls, Noisy TV, Rank-1 Flickering TV, AR(1) temporally autocorrelated noise (`rho=0.85`), solved real prose, and **`C08_SHUFFLED_N164` (`12.063 -> 0.000` directly inside live `V4SF v15`)**.
   - **Closed-Loop Live Mastery (Wave 5C):** Inside live `V4SF v15` (`n=16` $O(64)$-rotated roots, zero labels, zero oracle sign flip), when a localized hidden-factor blind spot occurred, the individual natively detected it (`81.2%`, vs `0.0%` on Noisy TV), originated a nonlinguistic request (`query_native_inquiry()` `origin == 1`, signed cue cosine **`+0.696`**), received targeted observations from a bounded world channel, and reduced held-out error **`2.37×`** more than a matched-budget yoked passive twin (`+0.0109` vs `+0.0046`, silence-only `+0.0000`).

2. **Geometric Inquiry, Silence-First Resolution & Defeating Surface Echo Traps (`I89`, Track A + Real Prose):**
   - On the continuous "Two Cats" / Missing-Relation world (Wave 1B, `n=32`), individuals with acquired functional geometry resolved ambiguity **in silence first** via the commutator $J$ (`4×` fewer external asks when an earlier clue sufficed), originated targeted disambiguating queries when silence could not settle it (`AmbCos = 0.792` = `95.3%` of oracle, `4.4×` matched-budget yoked random), stayed `99.3%` quiet on Noisy TV (`0.000` trap rate), and produced **`94.1%` orthogonal queries** across divergent-history twins given the exact same observation.
   - On real `Qwen3-Embedding-0.6B` natural-English prose (Waves 2A & 5A), divergent-history individuals (Pets vs Harbor) chose `100%` different views on identical scenes. Under an adversarial **surface-similar echo distractor** (Wave 5A), naive raw-observation queries fell into the echo trap **`100.0%`** (`0.0%` hits, `+0.0049` margin), whereas orthogonalizing the individual's acquired manifold against what it already observed (`mu_perp` / `q_ortho`) escaped the echo trap **`100.0%`** (`32/32` hits, `+0.1151` margin, even on the unmodified `pick_raw` server — with our ablation honestly showing `mu_perp` carried the real-prose signal while `v0_perp` alone scored `3.1%`).

3. **Multi-Era Memory Without Growing RAM (`I91`, Live `V4SF v15`):**
   - Replacing FIFO eviction in `c09_retro_archive` with a bounded `O(1)`-RAM **Stratified Leverage-Preserving Reservoir** (`224` high-residual anchors + `32` recent sliding window + 5% diversity turnover, sorted chronologically by `dst_seq`) raised Era-1 retroactive unlock rate after **5× full rollover (`1,280` transitions)** from **`0.0%` (FIFO)** and **`3.1%` (Vitter uniform)** to **`78.1%` (`25/32`, `uCos = 0.998`)** with **`0.0%` FP** on linear and null worlds.

4. **Inter-Individual Epistemic Inquiry Without Parameter Grafting (`I93`, Track A):**
   - Without copying weights or sharing raw memories, an individual querying a mixed pool of 4 peers (Expert, Disjoint, Ignorant, Adversarial) learned whom to trust purely from prospective world outcomes (`I50`), focusing `81.0%` of queries on the Expert (`Trust = +3.80`), rejecting the Adversarial peer (`4.0%`, `Trust = -0.42`), beating isolation online (`0.787 vs 0.693`), and retaining `0.997` post-withdrawal mastery (vs `0.457` naive trust-all).

5. **24-Hour Full-Engine Accelerated CUDA Lives (`I92`, Live `ContinuumEngine`):**
   - Adding `--sim-clock` to `continuum_v4_run` eliminated >99.8% wall-clock sleep without altering 10 Hz causal laws, achieving **`1,031–1,223×` real-time speedup** on RTX 3080 Ti (`gpu0` via `rlease`) and completing a **full 24-hour (`864,000`-tick) live CUDA `ContinuumEngine` longevity run in `70.6s`** (`0` leaks, `0` nonfinites, `5` bounded native inquiries with `3/5` target hits and genuine rest thereafter).

6. **Honest Negatives & Unresolved Barriers Preserved:**
   - **`I90` Foreground `P1 sel_err` Negative:** In Wave 4A Exp 4A-1 (`n=3`, unseen `storyworld_c05`), `V15` (`0.46391`) beat `NOSIL` (`0.47408`) and `C08` (`0.47963`), **but lost to `SHAM` (`0.45456`, `+0.00935` worse)**, and in Exp 4A-2/4A-3 (`riverbend_c05_long`), high `bilHits` spikes correlated with `sel_err` regressions (`0.40845` vs `0.31186` `OFF`). Short-window (`120s`) C04 cue-queue starvation (`slots = 0`) and `MetaLawRouter` coupling remain open Campaign 11 targets.
   - **Live `C08_CLEAN_N164` Trade-Off:** Making live `V4SF v15` `I88` anisotropy- & AR(1)-invariant cleanly killed `C08_SHUFFLED_N164` (`12.063 -> 0.000`), and also caused live `C08_CLEAN_N164` (`bops=2`) to drop from `1 (2.984) -> 0 (0.000)`.

---

## Part II — Four-Tier Scientific Evidence Taxonomy

| Tier | Experiments & Evidence Files | What It Establishes | Explicit Scope Boundary |
|---|---|---|---|
| **Tier 1: Track A Synthetic Labs (`D=64`, $O(64)$-rotated)** | W1A ([`wave1a`](campaign10_evidence/wave1a_aniso_blindspot.json)), W1B ([`wave1b`](campaign10_evidence/wave1b_geom_inquiry.json)), W2B ([`wave2b`](campaign10_evidence/wave2b_stratified_reservoir.json)), W4B ([`wave4b`](campaign10_evidence/wave4b_inter_indiv_inquiry.json)) | Exact algebraic/statistical validity of `I88` (`0%` FP on AR(1)/Noisy-TV/null), `I89` (`AmbCos=0.792`, `TwinDiv=0.941`, `4×` silence-first ask reduction), `I91` (`78.1%` vs `0%` FIFO across 5× rollover), and `I93` (`81%` Expert focus, `0.997` post-withdrawal vs `0.457` naive). | Synthetic orthogonal subspaces; `I89` Two-Cats & `I93` peer trust are not yet wired into live `ContinuumEngine`; `ISOLATED` catches up to `0.999` post-withdrawal in W4B at 24 steps. |
| **Tier 2: Real `Qwen3-Embedding-0.6B` Prose Inquiry** | W2A ([`wave2a`](campaign10_evidence/wave2a_real_prose_inquiry.json)), W5A ([`wave5a`](campaign10_evidence/wave5a_adversarial_prose_inquiry.json)), Manifest ([`manifest`](campaign10_evidence/real_prose_inquiry_manifest.json)) | `100%` divergent-history view choice on identical unseen scenes; `100.0%` hit / `0.0%` echo-trap (`+0.1151` margin) on unmodified `pick_raw` server under adversarial echo distractors vs `0.0%` (`+0.0049`) for `RAW_OBS_PICK_RAW`. | W2A/W5A query construction uses harness-side 256D SVD / Python centroid (`mu_perp = 100%`, `v0_perp = 3.1%`), not live `SignificanceField::query_native_inquiry()`. |
| **Tier 3: Isolated Live C++ `SignificanceField` (`V4SF v15`)** | W3 Recheck ([`wave3_v15`](campaign10_evidence/wave3_v15_wave16_recheck.json)), W5C ([`wave5c`](campaign10_evidence/wave5c_closed_loop_blindspot_inquiry.json)), W13C ([`wave13c`](campaign10_evidence/wave13c_real_prose_cf_inquiry.json)), Integrity (`v4_test_c10_integrity`) | Live `C08_SHUFFLED_N164` FP fixed (`12.063 -> 0.000`); closed-loop `I88` blind-spot inquiry (`81.2%` det/inq, signed `qCosV = +0.696`, `0.0%` Noisy TV, **`2.37×`** held-out gain over matched-budget yoked random, zero oracle sign flip); live `I96` counterfactual hole inquiry (`100%` unvisited-corner retrieval on real Coastal Harbor prose vs `0%` FP); live `I94` epistemic stance adaptation (`P(ASK) 0.985 -> 0.030`); **`37/37 PASS` ASan+UBSan** (byte-exact `V4SF v15 + VC10` round-trip, fail-closed `v14`/`V3C9`/NaN/neg-leverage rejection, empty-concerns inquiry, single-consumption `WAIT_INTERNAL` credit, & `3×`-rollover `I91` retro unlock across restart). | Live `C08_CLEAN_N164` dropped `1 -> 0`; W5C held-out error drop is modest (`0.4104 -> 0.3995`, `-2.6%` relative, `bops 3 -> 3`); W13C single-ask `storm+high` error trailed yoked random (`0.7530 vs 0.7216`); `I89` Two-Cats, `I93`/`I97` peer trust, `I95`, and `I98` are not yet wired into live `ContinuumEngine`. |
| **Tier 4: Full Live CUDA `ContinuumEngine` (`continuum_v4_run`)** | W4A ([`wave4a`](campaign10_evidence/wave4a_live_engine_simclock.json)), W5B ([`wave5b`](campaign10_evidence/wave5b_24h_full_engine_longevity.json)) | `--sim-clock` delivers **`1,031–1,223×` RT** on RTX 3080 Ti; **24-hour (`864k`-tick) live CUDA `ContinuumEngine`** finishes in `70.6s` with `0` leaks, `0` nonfinites, `slots=128`, `5` bounded inquiries (`3/5` hits) and genuine rest; `riverbend_c05_long` `n=3` hits `8/13 (61.5%)` target inquiries. | **Honest negative:** `I90` lost to sham in Exp 4A-1 (`0.46391 vs 0.45456`), `bilHits` spikes regressed `sel_err` in Exp 4A-2/4A-3, `120s` runs hit C04 cue-queue starvation (`slots=0`), and 24h run had `108` obs (mostly silence, `n=1`). |

---

## Part III — Fleet Allocation, Independent Review & Reproducibility

### Breadth-First Fleet Allocation (Zero Redundant Parity)
- **`x299` `gpu0` (RTX 3080 Ti, via `~/.local/bin/rlease`):** Wave 4A (`n=3` P1 causal transfer, `n=3` `riverbend_c05_long` inquiry, 1h accelerated life) & Wave 5B (24h `864k`-tick full-engine CUDA longevity). All leases acquired cleanly with `--wait` and released via `try/finally`.
- **`x299` CPU + local `embed` (`Qwen3-Embedding-0.6B-Q8_0.gguf`):** Wave 1A (`I88`), Wave 2A & Wave 5A (real-prose inquiry & adversarial echo distractor), Wave 3 (`V4SF v15` recheck & ASan+UBSan integrity), Wave 5C (closed-loop live `I88` inquiry).
- **`lenobox` (12t Ryzen 5 PRO 5650GE):** Wave 1B (`I89` Two-Cats disambiguation, `n=32`), Wave 2B (`I91` 5×-rollover stratified reservoir, `n=32`), Wave 4B (`I93` inter-individual peer trust, `n=32`).
- **`gpu1` (RTX 5060 Ti):** Respected concurrent `hearthmind` leases via `rlease`; zero contention. **`mac.lan`:** Offline during window.

### Independent Adversarial Scientific Review & Resolution
An independent read-only adversarial audit (`Gemini Pro` subagent) reviewed the full `git diff main`, all 10 evidence JSONs, and every harness, returning initial **`FAIL` (6 blockers)** — ALL 6 were fixed and re-verified before closeout:
1. Restored frozen `docs/campaign09_evidence/wave16_integrated_multiscale.json` from `main` and saved C10's live recheck to `docs/campaign10_evidence/wave3_v15_wave16_recheck.json` with explicit `C08_CLEAN_N164: 1 -> 0` disclosure.
2. Fixed `significance_field.cpp:4751` so empty `concerns` falls through to `I88_BLIND_SPOT` (`origin == 1`); added empty-concerns regression test.
3. Corrected Wave 4A `SHAM` mean (`0.45456`, not `0.4612`) and explicitly disclosed Exp 4A-2/4A-3 `bilHits`-correlated `sel_err` regressions.
4. Expanded `v4_test_c10_integrity.cpp` to verify `"V3C9"` magic rejection, negative/`NaN` leverage rejection, empty-concerns `I88` inquiry, and `3×`-rollover (`752` transitions) exercising `I91` stratified eviction; moved `ro.leverage` computation to archiving time with 5% diversity turnover and fixed `c10_bs_revisits` reset to novel blind spots only; exported `c09_blind_spot_*` & `c10_geom_inquiries` into `continuum_engine` telemetry JSON.
5. Re-ran Wave 5A with strictly matched `pick_raw` and `pick_ortho` ablations (`mu_perp` vs `v0_perp`) and fixed Wave 1B Type E/D fairness.
6. Removed Wave 5C's oracle sign flip (`q64` passed directly, signed `qCosV = +0.696` confirmed natively).

---

## Part IV — Continuation Waves 6–9: Closing Live-Engine Regressions, Learning to Wait (`I94`), Live Real-Prose Peer Inquiry, 5-Era Life & LLM Expressive Organ

Following Valentyn's push to keep investigating unresolved difficulties within our authorized 6-hour window, Waves 6–9 tackled every open barrier directly:

1. **Wave 6A — Live Full-Engine `I90` & C04 Starvation Fix (`gpu0` RTX 3080 Ti, [`wave6a_live_engine_post_fix.json`](campaign10_evidence/wave6a_live_engine_post_fix.json)):**
   - **Root-Cause Diagnosis:** `eval_basis_ops_locked` was blending `z_bil` into `out_ops[1] (ROUTINE)` (corrupting `MetaLawRouter`'s conservative fallback), and `maybe_retrograde_sweep` starved C08/C09 behind C04 cue drainage.
   - **BEFORE vs AFTER Fix (`n=3` live CUDA seeds, exact JSON means):**
     - Unseen `storyworld_c05` `P1 sel_err`: `V15` reversed from **`0.46391 vs SHAM 0.45456` (loss)** to **`0.47322 vs SHAM 0.48556` (`-0.01234` win!)**, also beating `NOSIL` (`0.48784`) and `C08` (`0.51270`).
     - `riverbend_c05_long` `n=3`: all `bilHits` `sel_err` spikes vanished (`NAT = 0.30947` beating `OFF = 0.31034` and `RAND = 0.31031`, with `9/15 = 60%` target hits; honest note: `reactive = 0.30785` was lowest overall).
     - 1h accelerated life (`1,153.8×` RT): `slots` rose `113 -> 128`, `xwk` rose `3 -> 10` (`3.3×`), `sel_err` improved `0.3263 -> 0.31223` (honest note: 1h `off = 0.30743` remained slightly lower than `native = 0.31223`).

2. **Wave 6B — `I94` Learning When to Ask vs Wait vs Abstain (`lenobox`, `n=32`, [`wave6b_meta_inquiry_wait.json`](campaign10_evidence/wave6b_meta_inquiry_wait.json)):**
   - Initial REINFORCE policy gradient suffered softmax lock-in (`WaitB = 22%`, `AbstC = 16%`). Replacing it with decoupled contextual value heads + **LC–NE surprise-modulated Boltzmann temperature** solved lock-in completely:
     - **Non-stationary regime shifts (`A: Helpful -> B: Self-Resolving -> C: Hostile -> A2`):** **`AskA = 91%`, `WaitB = 73%`, `AbstC = 60%`, `RecA2 = 90%`**, `ShUtil = +0.4427` vs `ALWAYS_ASK_FIXED (+0.374)`, `ALWAYS_WAIT (+0.175)`, `RANDOM (+0.188)` *(honest note: `SHAM_CONTEXT_I94` scored `ShUtil = +0.4515, WaitB = 80.2%` on Exp 1 as expected, since Exp 1 uses a constant context feature `{1,0,0,0,0.5}`)*.
     - **Interleaved 3-context world:** **`CtxAcc = 70.4%`, `CtxUtil = +0.433`, `CtxTV = 0.620`** vs `SHAM_CONTEXT` (`33.5%`, `+0.200`, `0.122`).

3. **Wave 7A — Five LIVE C++ `V4SF v15` Real-Prose Individuals with Quarantine-Before-Trust (`x299`, `n=16`, [`wave7a_live_i93_prose_peers.json`](campaign10_evidence/wave7a_live_i93_prose_peers.json)):**
   - Connected 5 live `V4SF v15` individuals (`EXPERT_PETS`, `DISJOINT_HARBOR`, `IGNORANT`, `ADVERSARIAL`, and `LEARNER`) on real `Qwen3-Embedding-0.6B` prose (`180` train / `60` strictly held out; zero weight sharing, zero raw memory sharing, zero oracle labels).
   - Adding **Quarantine-Before-Trust** (`w_use = 0` until `trust[p] > self_trust`) cut `HO_Err` `3.28×` (`0.2178 -> 0.0664`): **`LIVE_I93_PROSP_TRUST` (`0.0664`, `DeltaCos = +0.8951`) beat `ISOLATED_NO_PEER` (`0.0730`, `-9.0%` error)**, `RANDOM_PEER` (`0.3710`, `5.6×` lower error), and `NAIVE_TRUST_ALL` (`0.3856`, `5.8×` lower error), approaching `ORACLE_EXPERT_ONLY` (`0.0508`) while focusing **`84.7%`** on `EXPERT_PETS` (`Trust = +0.93`) and rejecting `ADVERSARIAL` (`4.1%`, `Trust = -0.28`).

4. **Wave 8 — Initial 5-Era Continuous Full-Engine CUDA Life (`gpu0` via `rlease`, `n=1`, [`wave8_multiera_full_engine.json`](campaign10_evidence/wave8_multiera_full_engine.json)):**
   - Single continuous individual living across *Alderbrook* (`120s`, `slots = 90, xwk = 3` — proving C04 starvation fix!) → *Meadowbrook* (`9` live inquiries, `5` ep commits) → *Willowcreek* (`8` live inquiries) → *Riverbend* silence bridge (`obs=0` disclosed: `split="all"` vs `"holdout_c05"`, fixed in Wave 14) → return to *Alderbrook* (`30m` sim): **`E5_Return_E1 sel_err = 0.6411` vs `COLD_START_ERA5_ONLY = 0.8125` (`-21.1%` lower error)**, `slots = 159`, `xwk = 28` (vs sham `46 / 0`), `0` leaks, `0` nonfinites. *(Honest negative: `MULTIERRA_V15_SHAM` with `inq_mode="off"` beat `MULTIERRA_V15_NATIVE` on all 4 active eras in Wave 8: `E1 0.6687 vs 0.7360`, `E2 0.4473 vs 0.4831`, `E3 0.4064 vs 0.4581`, `E5 0.5522 vs 0.6411`, `n=1` — reversed on E2–E5 once E4 Riverbend was fixed in Wave 14.)*

5. **Wave 9 — Grounded Local LLM Expressive Organ Causal Probe (`llm` via `rlease`, model `qwen3`, [`wave9_llm_expressive_organ.json`](campaign10_evidence/wave9_llm_expressive_organ.json)):**
   - Strictly non-executive local `qwen3` organ translating native $q_\perp$ top-2 experienced memory anchors into 15-word questions on 8 unseen episodes, evaluated objectively by `Qwen3-Embedding-0.6B` cosine (zero LLM-as-judge):
     - **`NATIVE_PAYLOAD`**: `Cos(TrueView) = 0.6158, Cos(OppView) = 0.3459, DomainMargin = +0.2699` (**`+28.2%`** above `ORGAN_ONLY` LLM prior `+0.2105`, **`2.25×`** `SHUFFLED_PAYLOAD = +0.1202`, and flipping sign completely vs `DIVERGENT_HISTORY = -0.1531`). *(Honest provenance caveat: the script saved only `records[:4]`—the 4 Pet episodes, where `ORGAN_ONLY` beat `NATIVE_PAYLOAD` `4/4`—omitting the 4 Harbor episodes that produced the aggregate `+0.2699 vs +0.2105` margin from the persisted JSON sample.)*

---

## Part V — Out-of-the-Box Native Questioning & Long-Horizon Microscope Waves 10–14 (`I94–I98`)

Pushing beyond prescribed `if (score > threshold)` triggers, Waves 10–14 explored **how questioning can be a native geometric property of the continuum itself**, tested across synthetic $O(64)$, real `Qwen3-Embedding-0.6B` prose, live `V4SF v15`, Apple M5 Pro, and live CUDA `ContinuumEngine` with Microscope captures:

1. **Wave 10A — `I95` Standing-Wave Dipole Questioning (`proposed` toy dynamical illustration, `lenobox`, `n=32`, [`wave10a_standing_wave_inquiry.json`](campaign10_evidence/wave10a_standing_wave_inquiry.json)):**
   - **Status: `proposed` (toy dynamical sketch, NOT an empirical benchmark comparison):** Illustrates how coupled outgoing ($\psi_+$) and return ($\psi_-$) waves annihilate during closed silence (`SilRad = 0.000, SilCos = 1.000`) while radiating an antisymmetric dipole on unresolved ambiguity (`AmbCos = 1.000`, `TV_Rad = 0.100`, `PhysClosureContrast = +1.4281`). *Honest caveat caught by Round-2 review:* Wave 10A initialized waves along oracle `±B[1]` and used analytical baseline constants rather than executed competing algorithms; full non-oracle PDE implementation is deferred to Campaign 11.

2. **Waves 10B, 11A & 13C — `I96` Pure-Silence Counterfactual Support-Hole Inquiry (`inquiry_origin = 2`, LIVE `V4SF v15` `"VC10"`, [`wave10b_counterfactual_silence_inquiry.json`](campaign10_evidence/wave10b_counterfactual_silence_inquiry.json), [`wave13c_real_prose_cf_inquiry.json`](campaign10_evidence/wave13c_real_prose_cf_inquiry.json)):**
   - **Zero-error curiosity:** Even when passive prediction error is **identically zero** (so both `I88` and error-driven curiosity fire `0%`), scanning acquired Stage-1 operator pairs $(m, n)$ during silence discovers never-co-observed factor combinations and emits a targeted counterfactual query (`inquiry_origin = 2`).
   - **Wave 10B (Harness-side oracle-axis `B[0], B[1]` counterfactual probe into live `V4SF v15`, `x299`, `n=16`):** Confirmed the underlying counterfactual mechanism (`SupRat = 0.002`, unlocking Stage-2 `Meta-Phi` `25.0%` vs `0.0%` `I88_RESIDUAL_ONLY`, `6.2%` `YOKED_RANDOM_EXPLORE`, with held-out gain `+0.0061` vs `I88_RESIDUAL_ONLY = +0.0000` and `YOKED_RANDOM_EXPLORE = +0.000357` [`17.2×` unrounded], `0%` FP on `ALREADY_EXPLORED_LINEAR` `SupRat = 0.979`). *(Honest separation: Wave 10B probed `B[0], B[1]` in the harness; live native `I96` inside `SignificanceField` was subsequently wired in Wave 11A and verified in `v4_test_c10_integrity` `T4` and Wave 13C.)*
   - **Wave 13C (Live `V4SF v15` `I96` on Real `Qwen3-Embedding-0.6B` Coastal Harbor *Weather × Tide* Prose, `x299`, `n=8`):** Initial axis-aligned uncentered `I96` failed (`0%`) on real prose cones; upgrading live `V4SF v15` to **centered, whitened, 6-angle rotation-invariant angular scanning** achieved **`100.0%` hole detection, `100.0%` native `I96` inquiry emission, and `100.0%` unvisited-corner retrieval** (`8/8` seeds retrieved an unvisited *Weather×Tide* corner like `storm+low`) vs **`0.0%` FP** on `ALL_CORNERS_EXPLORED_CTRL`. *(Honest limits: because all 4 corners are symmetrically unvisited and `storm_high_hit_rate = 0%` on a single ask, `storm+high`-specific error dropped only `0.7591 -> 0.7530`, trailing yoked random `0.7216` [`6×` larger drop] which sampled `storm+high` by chance; additionally, `i88_bs_rate = 100%` on both conditions due to residual location-word coupling.)*

3. **Wave 13A — Live `I94` Learned Epistemic Disposition Wired into `V4SF v15` (`"VC10"`, `v4_test_c10_integrity` `T5`, ASan+UBSan `37/37 PASS`):**
   - Wired the plastic 3-stance epistemic disposition (`ASK_NOW / WAIT_INTERNAL / ABSTAIN_QUIET`, LC–NE surprise-modulated temperature, opt-in via `cfg.c10_learned_epist_disp`, respecting `cfg.freeze_disposition`, with single-consumption `WAIT_INTERNAL` credit in `maybe_retrograde_sweep()`) directly into `SignificanceField` and fail-closed `"VC10"` serialization: `P(ASK_NOW)` rose to **`0.985`** in a helpful era, dropped to **`0.030`** (`19` learned waits, `12` learned abstains) when outcomes turned unhelpful (unit-tested with `InfoGainLaw::ORACLE_EXTERNAL`), verified single-consumption `WAIT_INTERNAL` credit, and round-tripped byte-exact under **ASan+UBSan (`37 PASS, 0 FAIL`)**.

4. **Wave 11B — `I97` 20-Individual 8-Domain Inquiring Society (`m5` Apple Silicon, [`wave11b_inquiring_society.json`](campaign10_evidence/wave11b_inquiring_society.json)):**
   - Scaled Quarantine-Before-Trust peer inquiry (`I93`) to `20` individuals (`16` honest specialists + `4` adversarial liars) across `8` domains under scarce `12.5%` feedback: `UNVERIFIED_GOSSIP` collapsed to negative cosine (`-0.106` online, `-0.286` foreign), while `INQUIRING_SOCIETY_I97` stayed completely immune and edged `ISOLATED` on all-8 (`0.619 vs 0.600`) and foreign (`0.565 vs 0.542`) domains. *(Honest limits: `I97` slightly trailed `ISOLATED` online [`0.5081 vs 0.5091`], had `late_adv_ask_frac = 16.0%` [vs `UNVERIFIED_GOSSIP 17.1%`, random `21.1%`], and `recip_mutual_frac = 0.0%` due to slow trust warm-up across 19 peers under 12.5% feedback.)*

5. **Wave 13B — `I98` Path-Holonomy / Non-Commutativity Native Curiosity on Real `Qwen3-Embedding-0.6B` Prose (`m5` Apple Silicon, [`wave13b_holonomy_curiosity.json`](campaign10_evidence/wave13b_holonomy_curiosity.json)):**
   - Measured loop holonomy $h_{AB} = x_{AB} - x_{BA}$ weighted by leave-one-out directional coherence $\max(0, \text{LOO-cos}(h_{AB}))$ across 5 real-world action pairs (12 distinct objects each, 8 train / 4 held-out):
     - **Non-commuting pairs:** `NONCOMM_LOCK_OPEN` (`I98 = 0.5980`, `LOO_Coh = +0.9695`, held-out unseen-object dipole cosine **`+0.9724`**) and `NONCOMM_FREEZE_POUR` (`I98 = 0.2665`, `LOO_Coh = +0.9656`, held-out cosine **`+0.9622`**).
     - **Commuting pairs:** `COMM_PAINT_WEIGH` (`0.0189`) and `COMM_DIM_CELLO` (`0.0262`) — **`10×–31×` smaller**!
     - **`NOISY_TV_STATIC`:** Huge raw loop energy (`0.4623`), **but `LOO_Coh = -1.0000` $\implies$ `I98 = 0.0000`** (exact zero false positive!).
     - *(Honest limit: zero-loop linear commutator extrapolation `PredCommE` could not separate nonlinear phase-change `Freeze×Pour = 0.299` from `Dim×Cello = 0.289`, showing loop probing is necessary for nonlinear holonomy.)*

6. **Waves 12 & 14 — 6-Hour & Fixed 5-Era Live CUDA `ContinuumEngine` Lives with Microscope Vignette (`gpu0` via `rlease`, `n=1`, [`wave12_microscope_6h_life.json`](campaign10_evidence/wave12_microscope_6h_life.json), [`wave14_multiera_microscope_vignette.json`](campaign10_evidence/wave14_multiera_microscope_vignette.json)):**
   - **Wave 12 (6h `216k`-tick live CUDA life):** `LIFE_6H_V15_INQUIRY` ran in `17.76s` (`1,216.0×` RT, `61` Microscope captures in primary log, `slots=128, xwk=7, lawTV=0.0301, inq=5(3), ep=3, leaks=0, nf=0`), vs `LIFE_6H_V15_SILENCE` (`77.37s`, `279.2×` RT, `sel_err = 0.31146`, `slots=128, xwk=8, lawTV=0.0267, leaks=0, nf=0`), stabilizing cleanly by hour 1 with zero drift across hours 1–6.
   - **Wave 14 (Fixed 5-Era Continuous Life, `n=1`, `E4_Riverbend` `split="all"` fixed `obs=108`):** Across all 4 post-Era-1 worlds, **BOTH `V15_NATIVE_INQ` and `V15_NATIVE_SILENCE` beat `V15_SHAM`** *(honest notes: `V15_SHAM` had lower error on initial `E1_Alderbrook` [`0.67263 vs 0.70112 / 0.72765`] and produced `mphi = 1` on E4/E5; `E4_Riverbend` had `inq_live = 0`; Microscope ran on `V15_NATIVE_INQ`)*:
     - `E2_Meadowbrook`: `0.4831` / `0.4496` vs `SHAM 0.4997`.
     - `E3_Willowcreek`: **`V15_NATIVE_INQ 0.4240`** (best!) vs `SILENCE 0.4596` vs `SHAM 0.4629`.
     - `E4_Riverbend`: **`V15_NATIVE_INQ 0.3142`** (best!) vs `SILENCE 0.3175` vs `SHAM 0.3219`.
     - `E5_Return_E1 (~1,850s)`: `SILENCE 0.5385` & `INQ 0.5458` vs **`SHAM 0.5945`** (`-8.2%` to `-9.4%` lower error than SHAM, `-33%` lower than Wave 8 `COLD_START 0.8125`), growing `157–159` durable slots, `27–29` cross-region wakes, and `lawTV = 0.0824–0.1166` (vs `SHAM 68 / 0 / 0.0000`), with **`278` live Microscope captures** (`21` live `cmod_endo_retro` revivals, `68` `organ_events`, `0` leaks, `0` nonfinites).

---

## Part VI — Recommendations for Campaign 11

1. **Wire `I95` Standing-Wave Dipoles & `I98` Path-Holonomy into Live `ContinuumEngine`:** Bring continuous zero-threshold wave closure (`I95`) and order-sensitive non-commutativity probing (`I98`) into the live GPU substrate alongside `I88`/`I94`/`I96`.
2. **Wire `I93`/`I97` Quarantine-Before-Trust Peer Organ & Multi-Individual GPU Cohorts:** Run `B=16..64` live `ContinuumEngine` individuals exchanging nonlinguistic queries across heterogeneous worlds on `gpu1` (RTX 5060 Ti).
3. **Sim-Clock Microscope Sampling (`--microscope-sim-interval-sec`):** Decouple Microscope capture cadence from wall-clock intervals so `1,200×` RT accelerated lives capture dense inner-state trajectories across both reading and silence phases.
