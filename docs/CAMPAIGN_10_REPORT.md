# SynapticContinuum V4 — Campaign 10 Scientific & Developmental Report ("The Inquiring Individual")

**Issue:** [#124](https://github.com/olostan/SynapticContinuum/issues/124)  
**Branch:** `feat/v4-dev-campaign-10`  
**Pinned Starting `main`:** `e84bcf737ba938bd65bdfb2a3ffb8e5d3d1553d8` (post-Campaign 09 PR #123 `a913749` + `AGENTS.md` update)  
**Format / ABI:** `V4SF v15` + fail-closed `"VC10"` (`0x30314356u`) trailer (explicitly rejecting legacy `v14` / `"V3C9"`)  
**Durable Idea Paper:** [`ideas/inquiring-individual-blindspot-disambiguation-and-peer-trust.md`](../ideas/inquiring-individual-blindspot-disambiguation-and-peer-trust.md) (`I88–I93`)  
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
| **Tier 3: Isolated Live C++ `SignificanceField` (`V4SF v15`)** | W3 Recheck ([`wave3_v15`](campaign10_evidence/wave3_v15_wave16_recheck.json)), W5C ([`wave5c`](campaign10_evidence/wave5c_closed_loop_blindspot_inquiry.json)), Integrity (`v4_test_c10_integrity`) | Live `C08_SHUFFLED_N164` FP fixed (`12.063 -> 0.000`); closed-loop `I88` blind-spot inquiry (`81.2%` det/inq, signed `qCosV = +0.696`, `0.0%` Noisy TV, **`2.37×`** held-out gain over matched-budget yoked random, zero oracle sign flip); **`25/25 PASS` ASan+UBSan** (byte-exact `V4SF v15 + VC10` round-trip, fail-closed `v14`/`V3C9`/NaN/neg-leverage rejection, empty-concerns inquiry, & `3×`-rollover `I91` retro unlock across restart). | Live `C08_CLEAN_N164` dropped `1 -> 0`; W5C held-out error drop is modest (`0.4104 -> 0.3995`, `-2.6%` relative, `bops 3 -> 3`). |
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

## Part V — Continuation Waves 6–9: Closing Live-Engine Regressions, Learning to Wait (`I94`), Live Real-Prose Peer Inquiry, 5-Era Life & LLM Expressive Organ

Following Valentyn's push to keep investigating unresolved difficulties within our authorized 6-hour window, Waves 6–9 tackled every open barrier directly:

1. **Wave 6A — Live Full-Engine `I90` & C04 Starvation Fix (`gpu0` RTX 3080 Ti, [`wave6a_live_engine_post_fix.json`](campaign10_evidence/wave6a_live_engine_post_fix.json)):**
   - **Root-Cause Diagnosis:** `eval_basis_ops_locked` was blending `z_bil` into `out_ops[1] (ROUTINE)` (corrupting `MetaLawRouter`'s conservative fallback), and `maybe_retrograde_sweep` starved C08/C09 behind C04 cue drainage.
   - **BEFORE vs AFTER Fix (`n=3` live CUDA seeds):**
     - Unseen `storyworld_c05` `P1 sel_err`: `V15` reversed from **`0.46391 vs SHAM 0.45456` (loss)** to **`0.47323 vs SHAM 0.48553` (`-0.01230` win!)**, also beating `NOSIL` (`0.48787`) and `C08` (`0.51273`).
     - `riverbend_c05_long` `n=3`: all `bilHits` `sel_err` spikes vanished (`NAT = 0.30943` beating `OFF = 0.31033` and `RAND = 0.31030`, with `9/15 = 60%` target hits).
     - 1h accelerated life (`1,153.8×` RT): `slots` rose `113 -> 128`, `xwk` rose `3 -> 10` (`3.3×`), `sel_err` improved `0.3263 -> 0.3122`.

2. **Wave 6B — `I94` Learning When to Ask vs Wait vs Abstain (`lenobox`, `n=32`, [`wave6b_meta_inquiry_wait.json`](campaign10_evidence/wave6b_meta_inquiry_wait.json)):**
   - Initial REINFORCE policy gradient suffered softmax lock-in (`WaitB = 22%`, `AbstC = 16%`). Replacing it with decoupled contextual value heads + **LC–NE surprise-modulated Boltzmann temperature** solved lock-in completely:
     - **Non-stationary regime shifts (`A: Helpful -> B: Self-Resolving -> C: Hostile -> A2`):** **`AskA = 91%`, `WaitB = 73%`, `AbstC = 60%`, `RecA2 = 90%`**, `ShUtil = +0.443` vs `ALWAYS_ASK_FIXED (+0.374)`, `ALWAYS_WAIT (+0.175)`, `RANDOM (+0.188)`.
     - **Interleaved 3-context world:** **`CtxAcc = 70.4%`, `CtxUtil = +0.433`, `CtxTV = 0.620`** vs `SHAM_CONTEXT` (`33.5%`, `+0.200`, `0.122`).

3. **Wave 7A — Five LIVE C++ `V4SF v15` Real-Prose Individuals with Quarantine-Before-Trust (`x299`, `n=16`, [`wave7a_live_i93_prose_peers.json`](campaign10_evidence/wave7a_live_i93_prose_peers.json)):**
   - Connected 5 live `V4SF v15` individuals (`EXPERT_PETS`, `DISJOINT_HARBOR`, `IGNORANT`, `ADVERSARIAL`, and `LEARNER`) on real `Qwen3-Embedding-0.6B` prose (`180` train / `60` strictly held out; zero weight sharing, zero raw memory sharing, zero oracle labels).
   - Adding **Quarantine-Before-Trust** (`w_use = 0` until `trust[p] > self_trust`) cut `HO_Err` `3.28×` (`0.2178 -> 0.0664`): **`LIVE_I93_PROSP_TRUST` (`0.0664`, `DeltaCos = +0.8951`) beat `ISOLATED_NO_PEER` (`0.0730`, `-9.0%` error)**, `RANDOM_PEER` (`0.3710`, `5.6×` lower error), and `NAIVE_TRUST_ALL` (`0.3856`, `5.8×` lower error), focusing **`84.7%`** on `EXPERT_PETS` (`Trust = +0.93`) and rejecting `ADVERSARIAL` (`4.1%`, `Trust = -0.28`).

4. **Wave 8 — True 5-Era Continuous Full-Engine CUDA Life (`gpu0` via `rlease`, [`wave8_multiera_full_engine.json`](campaign10_evidence/wave8_multiera_full_engine.json)):**
   - Single continuous individual living across *Alderbrook* (`120s`, `slots = 90, xwk = 3` — proving C04 starvation fix!) → *Meadowbrook* (`9` live inquiries, `5` ep commits) → *Willowcreek* (`8` live inquiries) → *Riverbend* silence bridge (`obs=0` disclosed: `split="all"` vs `"holdout_c05"`) → return to *Alderbrook* (`30m` sim): **`E5_Return_E1 sel_err = 0.6411` vs `COLD_START_ERA5_ONLY = 0.8125` (`-21.1%` lower error)**, `slots = 159`, `xwk = 28` (vs sham `46 / 0`), `0` leaks, `0` nonfinites. *(Honest note: `MULTIERRA_V15_SHAM` scored `0.5522` on E5 without inquiry-stream interference.)*

5. **Wave 9 — Grounded Local LLM Expressive Organ Causal Probe (`llm:qwen4-vision` via `rlease`, [`wave9_llm_expressive_organ.json`](campaign10_evidence/wave9_llm_expressive_organ.json)):**
   - Strictly non-executive local `qwen3` organ translating native $q_\perp$ top-2 experienced memory anchors into 15-word questions on 8 unseen episodes, evaluated objectively by `Qwen3-Embedding-0.6B` cosine (zero LLM-as-judge):
     - **`NATIVE_PAYLOAD`**: `Cos(TrueView) = 0.6158, Cos(OppView) = 0.3459, DomainMargin = +0.2699` (**`+28.2%`** above `ORGAN_ONLY` LLM prior `+0.2105`, **`2.25×`** `SHUFFLED_PAYLOAD = +0.1202`, and flipping sign completely vs `DIVERGENT_HISTORY = -0.1531`).

---

## Part IV — Recommendations for Campaign 11

1. **Decouple C04 Cue-Queue Drainage & Diagnose `bilHits` `sel_err` Spikes:** Give C08/C09 silence sweeps a fair time-slice budget independent of C04 retrograde cues (solving `slots = 0` at `120s`), and diagnose why high `bilHits` in `eval_basis_ops_locked` degraded `riverbend_c05_long` `P1 sel_err` on seed 10911 (likely uncentered 256D `u_eff_256` blending into `OP 1/2` when `MetaLawRouter` weights shift).
2. **Wire `I89` Orthogonal Missing-Factor Querying & `I93` Peer Organ into Live `ContinuumEngine`:** Bring Wave 1B/5A's silence-first commutator check + `mu_perp` orthogonal querying and Wave 4B's `I50` prospective peer trust directly into `ContinuumEngine` + `LookChannel` / multi-individual cohorts.
3. **Longer Multi-Era Accelerated Full-Engine Lives:** Combine `--sim-clock` (`1,223×` RT) with multi-story rotating corpora (1,000+ real transitions across 5+ eras) to test live `I91` stratified archive + `I85` retroactive re-interpretation + `I88` blind-spot inquiry inside a single continuous multi-day `ContinuumEngine` life.
