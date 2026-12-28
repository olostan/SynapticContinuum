# SynapticContinuum V4 — Campaign 10 Decision Journal ("The Inquiring Individual")

- **Charter:** [Issue #124](https://github.com/olostan/SynapticContinuum/issues/124)
- **Branch:** `feat/v4-dev-campaign-10`
- **Pinned Starting `main`:** `e84bcf737ba938bd65bdfb2a3ffb8e5d3d1553d8` (post-Campaign 09 PR #123 `a913749` + `AGENTS.md` update)
- **Research Window:** 6 hours (`2026-12-28 02:10 PST` – `08:10 PST`)
- **Co-Investigator:** Gemini Neon (Medium)
- **Hardware Fleet Verified at Launch:**
  - `x299`: i9-10920X (12c/24t, 62 GiB RAM), `gpu0` RTX 3080 Ti (`sm_86`, 12 GiB), `gpu1` RTX 5060 Ti (`sm_120`, 16 GiB, 32 MiB L2), local `embed` (`Qwen3-Embedding-0.6B-Q8_0.gguf`, CPU), all coordinated via `~/.local/bin/rlease`.
  - `lenobox`: Ryzen 5 PRO 5650GE (12t, 30 GiB RAM), reachable via SSH, idle (`load 0.05`).
  - `mac.lan`: offline (SSH connection refused).
- **Roadmap Alignment:** Primarily exploratory **G2** (endogenous useful development), **G4** (revisable experience-grounded understanding), and **G5** (native information-seeking and initiative). No automatic gate promotion; no claim of subjective experience or consciousness.

---

## Entry 001 — Scientific Diagnosis at Launch & Initial Hypotheses (`2026-12-28 02:18 PST`)

### Audit of Existing Inquiry vs. Acquired Functional Geometry
1. **C05 `query_native_inquiry()` (`significance_field.cpp:4601`):** Operates purely on `ConcernSlot` (1-step prediction surprise / contradiction tension) and static 4-location `LookChannel`. It is completely disconnected from C09's acquired functional geometry (`bilin_ops`, `MetaPhiNode`, `J` commutator, `I85` retro archive, `I87` blind-spot monitor).
2. **C09 `I87` Live Blind-Spot Falsification (`significance_field.cpp:3174`):** Wave 16 caught `C08_SHUFFLED_N164` false-triggering (`score = 12.063`). **Mathematical root cause identified:** `z_cue` used the isotropic variance denominator $\sqrt{2D}$, assuming $C_x = I_D$. On an anisotropic real-prose cone (`||mu|| ≈ 0.83`), $\text{tr}(C_x^2) \gg D$, inflating `z_cue` by $\sqrt{\text{tr}(C_x^2)/D} \approx 3$–$4\times$! Furthermore, live `R_res` only projected out Stage-1 (`M_s1 <= 4`), NOT active Stage-2 `meta_phi_ops`.
3. **Foreground `ContinuumEngine` Coupling Gap (`continuum_engine.cpp:3294`):** `SignificanceField`'s `P1` candidate gets `score = 0.55 + 0.30 * sig_bias` while `MetaLawRouter` puts `97.3%` weight on `OP 0/1`, preventing acquired functional geometry (and future inquiry discoveries) from improving full-engine prospective predictions.
4. **FIFO Archive Forgetting (`c09_retro_archive`):** Fixed 256-slot FIFO overwrites early eras across multi-era lifetimes.
5. **Wall-Clock Starvation (`continuum_v4_run.cpp:667`):** `steady_clock` 10 Hz pacing sleeps >99.8% of wall time, preventing multi-day full-engine life experiments.

### Original Hypotheses Formulated for Campaign 10 (`I88–I92`)
- **`I88` (Anisotropy-Invariant Blind-Spot Recognition):** Exact trace-moment variance $\sigma_0 = \sqrt{2\,\text{tr}(C_x^2)}$ (Welch-Satterthwaite generalized $\chi^2$) + circular-shift temporal permutation null (`B=32`, defeating AR(1) temporal autocorrelation!) + full-tower residualization ($R_{\text{res}} \perp \text{span}(1, \Phi^{(1)}, \Phi^{(2)})$).
- **`I89` (Geometric Inquiry & Active Hypothesis Disambiguation):** Distinguish four epistemic regimes: (1) irreducible noise/Noisy TV → abstain; (2) internally resolvable via `J`/silence/`I85` → resolve internally without asking; (3) structured blind spot (`I88`) → request cue along $(v_{\text{cue}}, u_{\text{bs}})$; (4) active competing-hypothesis bifurcation (Valentyn's "Two Cats" problem) → compute the geometric disambiguating axis separating competing continuations in $\Phi$-space and originate a targeted query only when internal silence cannot collapse the bifurcation.
- **`I90` (Precision-Weighted Functional Routing):** Close the `ContinuumEngine` foreground gap cleanly without unit-norm overshoot.
- **`I91` (Stratified Leverage-Preserving Episodic Reservoir):** $O(1)$-RAM archive retaining rare/high-residual early-era anchors across 5+ intervening eras.
- **`I92` (Accelerated `--sim-clock` Full-Engine Lives & Inter-Individual Inquiry):** Decouple simulation time from wall-clock sleep while preserving exact causal order, enabling multi-hour/multi-day living `ContinuumEngine` experiments and experience-exchange inquiry between divergent individuals.

### Wave 1 Fleet Allocation (Breadth-First, Zero Redundant Parity)
- **`x299` CPU:** Wave 1A (`I88` Anisotropy-Invariant Blind-Spot calibration on synthetic + AR(1) + real `Qwen3-Embedding-0.6B` prose including `C08_SHUFFLED_N164`).
- **`lenobox` 12t CPU:** Wave 1B (`I89` Track A Geometric Inquiry & Active Hypothesis Disambiguation lab, `n=32` $O(64)$-rotated roots with yoked-passive, silence-only, divergent-history, Noisy-TV, denied, and contradictory-report controls).
- **`x299` forensic audit:** Inspect `ContinuumEngine` `P1` candidate scoring & `MetaLawRouter` for `I90`.

---

## Entry 002 — Wave 1 & Wave 2B Empirical Findings (`2026-12-28 02:25 PST`)

### 1. Wave 1A (`I88` Anisotropy-Invariant Blind-Spot Recognition — `x299` CPU, [`wave1a_aniso_blindspot.json`](campaign10_evidence/wave1a_aniso_blindspot.json))
- **Exact Trace-Moment + Circular-Shift Temporal Permutation Discovery:**
  - On `SYN_AR1_AUTOCORR_NOISE` (`rho=0.85` temporal autocorrelation, zero cross-law), C09's `z_iso` failed **100%** (`21.25`) AND static `z_aniso_trace` alone still failed (`13.36`), while **`I88`'s circular-shift temporal permutation (`z_circ = 0.34`) crushed it to `0%` FP**!
  - On real `Qwen3-Embedding-0.6B` prose, **`I88` achieved `0%` FP on ALL 4 real-prose null/solved controls**: `REAL_CONJ_PROSE_N240` (`0%` vs `C09 100%`), `REAL_LIN_PROSE_N240` (`0%` vs `C09 100%`), `REAL_SHUF_PROSE_N240` (`0%`), AND C09 Wave 16's exact falsifier **`C08_SHUFFLED_N164` (`0%`, `z_anis=1.47, z_circ=1.36`)** — while still detecting genuine unmodeled structure in `C08_CLEAN_N164` (`100%`, `z_anis=23.03, z_circ=6.69`) and `SYN_BLIND_SPOT_LOC` (`66%` at `N=240`, `uCos=0.999, vCos=0.677`) with `0%` FP on `ISOTROPIC_NULL`, `NOISY_TV`, `RANK1_FLICKER_TV`, and `ANISO_CONE_NULL`.
  - **Honest trade-off discovered:** Adding 2nd-moment spectral cue-energy (`z_q2c`) raised symmetric-parity `SYN_BLIND_SPOT_SIGN` detection (`0% -> 22%`), but introduced `22%` residual leakage on `SYN_SOLVED_STAGE2`. Therefore, **1st-moment `I88` (`mp_ratio > 1.25 && z_aniso_trace > 3.2 && z_circ_perm > 3.0`) + full-tower residualization** is the clean, zero-FP law for live `V4SF v15`.

### 2. Wave 1B (`I89` Geometric Inquiry & Active Hypothesis Disambiguation — `lenobox` 12t CPU, `n=32` $O(64)$, [`wave1b_geom_inquiry.json`](campaign10_evidence/wave1b_geom_inquiry.json))
- On the continuous "Two Cats" / Missing-Relation world (zero labels, zero slots, 6 bounded views including Noisy TV & Denied):
  - **`NATIVE_GEOM_INQUIRY`**: `AmbCos = 0.792` (**`95.3%`** of `YOKED_PASSIVE_EXACT` oracle `0.831`, **`4.4×`** `YOKED_PASSIVE_RAND = 0.179` at exact matched ask budget `0.835`, **`6.2×`** `ERROR_THRESH_NAIVE = 0.127`, vs `SILENCE_ONLY = -0.002`), `HitRt = 0.802 / 0.835 = 96.0%`.
  - **Silence-First Internal Resolution:** On Type B episodes resolvable via commutator `J`, `NATIVE` achieved `IntCos = 0.538` while cutting external asks `4×` (`0.247` vs `ERROR_THRESH_NAIVE 1.000`).
  - **Noisy TV Avoidance:** `TVAsk = 0.007, TVTrap = 0.000` (vs `ERROR_THRESH_NAIVE TVAsk = 1.000, TVTrap = 1.012`).
  - **Divergent-History Twins:** `TwinDiv = 0.941` on identical observation & channel.
  - **Fallible Report Robustness:** `FallibCos = +0.493` vs `ERROR_THRESH_NAIVE = -0.151`.

### 3. Wave 2B (`I91` Stratified Leverage-Preserving Episodic Reservoir — `lenobox` 12t CPU, `n=32`, 5× Rollover = 1,280 transitions, [`wave2b_stratified_reservoir.json`](campaign10_evidence/wave2b_stratified_reservoir.json))
- `FIFO_RING_256`: `0.0%` unlock (`0.0%` Era-1 kept).
- `UNIFORM_RESERVOIR_256` (Vitter Alg. R): `3.1%` unlock (`20.3%` Era-1 kept).
- **`I91_STRATIFIED_LEV_256`**: **`78.1%` unlock (`25/32` seeds, `68.6%` Era-1 kept, `uCos = 0.998`, `t_OOF = 3.47`)** at exact `O(1)` memory (`256` slots), with **`0.0%` (`0/32`) FP** on BOTH `LINEAR_ONLY_6ERA` and `PURE_NULL_6ERA`!

---

## Entry 003 — Real-Prose Inquiry (Waves 2A & 5A), Live `V4SF v15` Integration (Wave 3) & Accelerated Live Engine (Wave 4A) (`2026-12-28 02:36 PST`)

### 1. Wave 2A & Wave 5A: Real `Qwen3-Embedding-0.6B` Natural-English Prose Inquiry ([`wave2a_real_prose_inquiry.json`](campaign10_evidence/wave2a_real_prose_inquiry.json), [`wave5a_adversarial_prose_inquiry.json`](campaign10_evidence/wave5a_adversarial_prose_inquiry.json))
- **Initial Wave 2A Bug Caught & Fixed:** In our first Wave 2A run, `pick_channel_view` centered candidate views using the individual's private `mu256` (causing `Indiv_B_Harbor` to anti-select its own familiar domain, `12.5%` hit rate), and `SHAM_OP_CONTROL` leaked `indS.mu256` into `qS`. Fixing world-side channel matching (`dot256(q, views[v])`) and true random sham queries delivered:
  - `Indiv_A_Pets`: **`100.0%`** Pet-View hits (`0.0%` TV traps, `100.0%` silence-first abstention).
  - `Indiv_B_Harbor`: **`100.0%`** Harbor-View hits (`0.0%` TV traps, `75.0%` silence-first abstention).
  - **Divergent-History Choice Difference:** **`100.0%` (`32/32`)** on identical `x_obs` and identical 5-view channel.
  - **Prospective Outcome Margin:** `NATIVE_GEOM_INQUIRY = +0.1509` (`5.6×` matched-budget `YOKED_PASSIVE_RAND = +0.0269`, `11.9×` `SILENCE_ONLY = +0.0127`, `12.2×` `SHAM_OP = +0.0124`).
- **Wave 5A Adversarial Stress Test (Surface-Similar Echo Distractor):** Because `RAW_OBS_QUERY` also scored `+0.1458` in Wave 2A (due to surface word overlap in `x_obs`), we built an adversarial 5-view channel where View 2 is a **surface-similar echo distractor** (same place/dog/fog phrasing as `x_obs`, zero disambiguating info).
  - `RAW_OBS_QUERY` & `NAIVE_MU_PLUS_XOBS`: **`0.0%` hits, `100.0%` echo traps, `+0.0049` margin**.
  - **`NATIVE_ORTHO_MISSING` ($q_\perp = \text{unit}(v_{\text{target}} - \langle v_{\text{target}}, x_{\text{obs}}\rangle x_{\text{obs}})$):** **`100.0%` hits (`32/32`), `0.0%` echo traps, `+0.1151` margin** (**`23.5×`** `RAW_OBS_QUERY`, **`3.1×`** `YOKED_PASSIVE_RAND = +0.0366`)!

### 2. Wave 3: Live `V4SF v15 + VC10` Integration (`significance_field.{hpp,cpp}`, `continuum_engine.cpp`, `continuum_v4_run.cpp`)
- Integrated `I88` (full-tower residualization + anisotropic trace-moment + circular-shift temporal permutation + exact 4-fold Hadamard lift), `I89` (`query_native_inquiry` `inquiry_origin = 1` blind-spot inquiry with bounded satiation), `I90` (calibrated tangential step magnitude + precision-weighted `P1` score), `I91` (stratified leverage-preserving 256-slot archive sorted chronologically by `dst_seq`), and `I92` (`--sim-clock`).
- Live Wave 16 recheck on `V4SF v15`: **`C08_SHUFFLED_N164` dropped from `active=1, score=12.063` → `active=0, score=0.000`**; `BLIND_SPOT_LOC_N240` fired cleanly (`active=1, score=6.756`); `ACTIVE_NOISY_TV_BOPS2`, `PURE_NULL_N240`, `REAL_CONJ_PROSE_N240` all `0.000`.
- ASan+UBSan `v4_test_c10_integrity`: **`19/19 PASS`** (including byte-exact `V4SF v15 + VC10` round-trip, fail-closed `v14`/truncated rejection, 20-sweep post-restore parity, bounded `I88` inquiry satiation, and `I91` retroactive unlock across restart).

### 3. Wave 4A & Wave 5B: Accelerated Full-Engine CUDA Lives on `gpu0` RTX 3080 Ti via `rlease` ([`wave4a_live_engine_simclock.json`](campaign10_evidence/wave4a_live_engine_simclock.json), [`wave5b_24h_full_engine_longevity.json`](campaign10_evidence/wave5b_24h_full_engine_longevity.json))
- **Initial Wave 4A Config Bugs Caught & Fixed:** First run omitted `--c06-disp-law multiscale` (leaving `asm_count = 0 -> slots = 0`) and used `--c02-split all` on `riverbend_c05_long_ledger.json` (which only defines `holdout_c05`, preventing `LookChannel::load()`). Fixing both unlocked full live dynamics.
- **`I90` Honest Negative on Full-Engine `P1 sel_err` (Exp 4A-1, `n=3` seeds, unseen `storyworld_c05`):** `V15` (`0.4639`) beat `NOSIL` (`0.4741`) and `C08` (`0.4803`) without overshoot, but remained tied with `SHAM` (`0.4612`); `slots = 0` at `120s` confirms C04 cue-queue starvation persists in short windows.
- **Live Full-Engine `riverbend_c05_long` Inquiry (Exp 4A-2, `n=3`, `180s` sim):** `V15_NATIVE_INQ` achieved **`8/13` (`61.5%`)** target hits (`8` coexisting epistemic stream commits, `6` reciprocal `xrdv` hits on seed 10911), with honest mixed `sel_err` (`0.3428` vs `OFF 0.3141`).
- **Full 24-Hour (`86,400s` = `864,000` ticks @ 10 Hz) Live CUDA `ContinuumEngine` Longevity (Wave 5B):**
  - `24H_native`: **`70.622s` wall (`1,223.4×` RT)**, `sel_err = 0.3101`, `inq = 5, hit = 3 (60%), ep = 3, slots = 128, xwk = 3, leaks = 0, nf = 0`.
  - `24H_off`: **`72.660s` wall (`1,189.1×` RT)**, `sel_err = 0.3115`, `inq = 0, slots = 128, xwk = 12, leaks = 0, nf = 0`.

---

## Entry 004 — Closed-Loop Live Blind-Spot Inquiry (Wave 5C) & Inter-Individual Peer Trust (Wave 4B) (`2026-12-28 02:41 PST`)

### 1. Wave 4B (`I93` Inter-Individual Epistemic Inquiry — `lenobox`, `n=32`, [`wave4b_inter_indiv_inquiry.json`](campaign10_evidence/wave4b_inter_indiv_inquiry.json))
- Initial `N_INTERACT = 64` run saturated `ISOLATED_NO_PEER = 1.000` (honest catch: too much direct world feedback). Tightening to `N_INTERACT = 24` with sparse `50%` world feedback (`I50` prospective verification):
  - `NATIVE_PEER_INQ_I93`: `OnlCos = 0.787` (`+0.094` vs `ISOLATED = 0.693`, `3.8×` `NAIVE_TRUST_ALL = 0.208`, `13.1×` `RANDOM_PEER = 0.060`), `ExpAsk = 81.0%` (`TrustExp = +3.80`), `AdvAsk = 4.0%` (`TrustAdv = -0.42`), `PostWDCos = 0.997` after permanent peer withdrawal (vs `0.457` `NAIVE_TRUST_ALL`).

### 2. Wave 5C (Closed-Loop Live `V4SF v15` Blind-Spot Inquiry — `x299` CPU, `n=16`, [`wave5c_closed_loop_blindspot_inquiry.json`](campaign10_evidence/wave5c_closed_loop_blindspot_inquiry.json))
- **Critical Live Bug Caught & Fixed:** First run of Wave 5C v2 showed `BSDet = 81.2%` but `qCosV = 0.172` because `significance_field.cpp:3373` called `lift_to_256(b, b.c10_bs_v, ...)` (`proj_c`'s `L_up`) on a stationary Hadamard-64 vector! Replacing it with the exact 4-fold Hadamard lift immediately lifted **`qCosV = 0.172 -> +0.696` (`4.05×`, signed, zero oracle sign flip)** and doubled **`HO_Gain = +0.0060 -> +0.0109`** (**`2.37×`** matched-budget `YOKED_PASSIVE_RANDOM = +0.0046`, vs `SILENCE_ONLY = +0.0000`), with **`0.0%` (`0/16`) FP** on `NOISY_TV_ABSTENTION`! Re-verified `25/25 PASS` under ASan+UBSan and rebuilt `continuum_v4_run`.

---

## Entry 005 — Continuation Waves 6–9: Reversing Live `I90` Negative, Learning to Wait (`I94`), Live Real-Prose Peer Trust, 5-Era Life & LLM Expressive Organ (`2026-12-28 03:05 PST`)

1. **Wave 6A (`OP 1`-Pure + Fair 50/50 C08/C09 Time-Slice — `gpu0` RTX 3080 Ti, [`wave6a_live_engine_post_fix.json`](campaign10_evidence/wave6a_live_engine_post_fix.json)):**
   - Keeping `out_ops[1] (ROUTINE)` pure reversed Wave 4A's `P1 sel_err` negative on unseen `storyworld_c05` (`V15 0.47323` now beats `SHAM 0.48553` by `-0.01230`, `NOSIL 0.48787`, and `C08 0.51273`), eliminated all `bilHits` `sel_err` spikes on `riverbend_c05_long` (`NAT 0.30943` beating `OFF 0.31033`, `9/15 = 60%` hits), and lifted 1h `slots` `113 -> 128`, `xwk` `3 -> 10`.
2. **Wave 6B (`I94` Learned Epistemic Disposition — `lenobox`, `n=32`, [`wave6b_meta_inquiry_wait.json`](campaign10_evidence/wave6b_meta_inquiry_wait.json)):**
   - Diagnosed naive REINFORCE softmax lock-in (`WaitB = 22%`) and cured it with decoupled contextual Q-heads + LC–NE surprise-modulated temperature: **`AskA = 91%, WaitB = 73%, AbstC = 60%, RecA2 = 90%`** (`ShUtil = +0.443` vs `ALWAYS_ASK +0.374`) and interleaved **`CtxAcc = 70.4%, CtxUtil = +0.433, CtxTV = 0.620`** vs `SHAM_CONTEXT (33.5%, +0.200, 0.122)`.
3. **Wave 7A (5 LIVE C++ `V4SF v15` Real-Prose Peers — `x299`, `n=16`, [`wave7a_live_i93_prose_peers.json`](campaign10_evidence/wave7a_live_i93_prose_peers.json)):**
   - Adding Quarantine-Before-Trust (`w_use = 0` until `trust[p] > self_trust`) cut `HO_Err` `3.28×` (`0.2178 -> 0.0664`), beating `ISOLATED_NO_PEER (0.0730, -9.0%)`, `RANDOM_PEER (0.3710)`, and `NAIVE_TRUST_ALL (0.3856)` while focusing `84.7%` on `EXPERT_PETS` (`Trust = +0.93`) and rejecting `ADVERSARIAL` (`4.1%`, `-0.28`).
4. **Wave 8 (5-Era Continuous Full-Engine CUDA Life — `gpu0`, [`wave8_multiera_full_engine.json`](campaign10_evidence/wave8_multiera_full_engine.json)):**
   - Fair time-slice cured Era-1 `120s` starvation (`slots = 90, xwk = 3`), growing to `slots = 159, xwk = 28` across 5 eras (`0` leaks, `0` nonfinites), returning to Era 1 at `0.6411` vs `COLD_START = 0.8125` (`-21.1%` error).
5. **Wave 9 (Local `qwen3` Expressive Organ Causal Probe — `llm` via `rlease`, [`wave9_llm_expressive_organ.json`](campaign10_evidence/wave9_llm_expressive_organ.json)):**
   - `NATIVE_PAYLOAD` (`+0.2699` domain margin) beat `ORGAN_ONLY` LLM prior (`+0.2105`, `+28.2%`), `SHUFFLED_PAYLOAD` (`+0.1202`, `2.25×`), and flipped sign vs `DIVERGENT_HISTORY` (`-0.1531`).



---

## Entry 006 — Creative Native-Questioning & Long-Horizon Microscope Waves 10–14 (`2026-12-28 05:10 PST`)

1. **Wave 10A (`I95` Standing-Wave Dipole Questioning — `proposed` toy dynamical illustration, `lenobox`, `n=32`, [`wave10a_standing_wave_inquiry.json`](campaign10_evidence/wave10a_standing_wave_inquiry.json)):**
   - Toy dynamical sketch (`SilRad = 0.000, AmbCos = 1.000, TV_Rad = 0.100`); Round-2 review flagged oracle `±B[1]` wave init & analytical baseline constants, so status is explicitly `proposed` (non-oracle PDE deferred to Campaign 11).
2. **Waves 10B, 11A & 13C (`I96` Pure-Silence Counterfactual Support-Hole Inquiry — LIVE `V4SF v15` `"VC10"`, [`wave10b_counterfactual_silence_inquiry.json`](campaign10_evidence/wave10b_counterfactual_silence_inquiry.json), [`wave13c_real_prose_cf_inquiry.json`](campaign10_evidence/wave13c_real_prose_cf_inquiry.json)):**
   - Harness-side oracle-axis (`B[0], B[1]`) probe into live `V4SF v15` (Wave 10B, `n=16`, zero passive error): `SupRat=0.002`, held-out gain `+0.0061` vs `I88_RESIDUAL_ONLY = +0.0000` and `YOKED_RANDOM_EXPLORE = +0.000357` (`17.2×` unrounded), `0%` FP on `ALREADY_EXPLORED`.
   - Live native `I96` on real `Qwen3-Embedding-0.6B` Coastal Harbor prose (Wave 13C, `n=8`): initial uncentered axis-aligned `I96` failed (`0%`) on real prose cones; upgrading to **centered, whitened, 6-angle rotation-invariant angular scanning** achieved **`100.0%` hole detection, `100.0%` native `I96` inquiry (`origin == 2`), and `100.0%` unvisited-corner retrieval** (`8/8` seeds) vs **`0.0%` FP** on `ALL_CORNERS_EXPLORED_CTRL` (honest limit: single-ask `storm+high` error `0.7530` trailed yoked random `0.7216`).
3. **Wave 11B (`I97` 20-Individual 8-Domain Inquiring Society — `m5` Apple Silicon, [`wave11b_inquiring_society.json`](campaign10_evidence/wave11b_inquiring_society.json)):**
   - Confirmed `ssh m5` (Apple M5 Pro, 18c, 64 GiB) available; `INQUIRING_SOCIETY_I97` stayed completely immune to 4 adversaries (`0.619 vs 0.600` all-8 `ISOLATED`, `0.565 vs 0.542` foreign) while `UNVERIFIED_GOSSIP` collapsed (`-0.106`), with honest limits (`0.5081 vs 0.5091` online, `late_adv_ask_frac = 16.0%`, `recip_mutual_frac = 0.0%`).
4. **Wave 13A (Live `I94` Learned Epistemic Disposition wired into `V4SF v15` `"VC10"`):**
   - `T5` verified under **ASan+UBSan (`37 PASS, 0 FAIL`)** including Round-2 fix consuming `c10_last_stance = 255u` once on `maybe_retrograde_sweep()`, respecting `freeze_disposition`, and `c10_cf_hole_score <= 1.01f` deserialization check: `P(ASK_NOW) = 0.985` (helpful) `-> 0.030` (unhelpful, `19` learned waits, `12` learned abstains), byte-exact `"VC10"` round-trip; `make -C v4 check-headers` OK.
5. **Wave 13B (`I98` Path-Holonomy / Non-Commutativity Native Curiosity — `m5`, Real `Qwen3-Embedding-0.6B` Prose, [`wave13b_holonomy_curiosity.json`](campaign10_evidence/wave13b_holonomy_curiosity.json)):**
   - `NONCOMM_LOCK_OPEN` (`0.5980`, held-out unseen-object cosine `+0.9724`) and `NONCOMM_FREEZE_POUR` (`0.2665`, `+0.9622`) cleanly separated `10×–31×` above commuting pairs (`0.0189`, `0.0262`) and exact **`0.0000`** on `NOISY_TV_STATIC` (`LOO_Coh = -1.0000`).
6. **Waves 12 & 14 (6h & Fixed 5-Era Live CUDA Lives with Microscope Vignette — `gpu0` via `rlease`, [`wave12_microscope_6h_life.json`](campaign10_evidence/wave12_microscope_6h_life.json), [`wave14_multiera_microscope_vignette.json`](campaign10_evidence/wave14_multiera_microscope_vignette.json)):**
   - Wave 12: 6h (`216k` ticks) in `17.76s` (`1,216×` RT, `61` Microscope captures, `0` leaks/nf).
   - Wave 14: Fixed `E4_Riverbend` (`obs=108`), captured `278` Microscope snapshots (`21` live `cmod_endo_retro` revivals, `68` `organ_events`); BOTH `V15_NATIVE_INQ` (`E3=0.4240, E4=0.3142, E5=0.5458`) and `V15_NATIVE_SILENCE` (`E5=0.5385`) beat `V15_SHAM` (`E2=0.4997, E3=0.4629, E4=0.3219, E5=0.5945`) on every post-E1 era!

---

## Entry 007 — Deep-Challenge Waves 15–18: Non-Oracle `I95` PDE, Inverse-Whitened `I96`, `I99` Sybil Referral, `I100` 2-Hop Chaining & Dual-GPU Lives (`2026-12-28 05:31 PST`)

1. **Wave 15A (True Non-Oracle `I95` Standing-Wave Dipole PDE — `lenobox`, `n=32`, [`wave15a_non_oracle_i95_pde.json`](campaign10_evidence/wave15a_non_oracle_i95_pde.json)):**
   - Resolved Round-2's `I95` toy-sketch blocker completely: zero oracle `B[1]`, zero oracle `s_true`, all 5 arms genuinely executed on the same 4-view world channel. `I95_STANDING_WAVE_PDE`: `AmbCos = 0.991` (`100%` hit, `4.9×` yoked random `0.202`), `SilCos = 0.991` at `SilAsk = 0.000` (vs `EXECUTED_IG1_THRESH 1.000`), `TV_Ask = 0.000`, `ClosureContrast = +0.9786`.
2. **Wave 15B (Inverse-Whitened Emptiest-Quadrant Live `I96` — `x299`, `n=8` real Harbor prose, [`wave15b_multicorner_real_prose_cf.json`](campaign10_evidence/wave15b_multicorner_real_prose_cf.json)):**
   - Gated on `jsr_tot < 0.25f` + exact inverse whitening toward the emptiest quadrant: **`0.0%` FP** on `ALL_CORNERS_EXPLORED_CTRL`, `1.00 / 1.00` unvisited-corner precision (`2.63×` yoked random `0.38`), `AllCornersErr = 0.6318` beating both `BEFORE_INQUIRY (0.7226)` and `YOKED_RANDOM (0.6347)`. Verified `37/37 PASS` under ASan+UBSan.
3. **Wave 16 (`I99` Quarantined Transitive Referral Under 4-Adversary Sybil Collusion — `m5`, `n=16`, [`wave16_i99_quarantined_referral.json`](campaign10_evidence/wave16_i99_quarantined_referral.json), [`wave16b_i99_long_society.json`](campaign10_evidence/wave16b_i99_long_society.json)):**
   - At 48 scarce-feedback rounds: `I99` beat `ISOLATED` on `OnlCos (+0.391 vs +0.379)`, `All8 (+0.598 vs +0.574)`, and `Foreign (+0.541 vs +0.514)` while `UNVERIFIED_GOSSIP` collapsed (`+0.074`). At 160 rounds: crushed Sybil `LateAdv` `5.6×` (`2.0%` vs `I97 11.2%` / `GOSSIP 20.7%`), raised `ExpAsk` `1.48×` (`22.8% vs 15.4%`).
4. **Wave 18 (`I100` Emergent 2-Hop Conditional Inquiry Chaining — `lenobox`, `n=32`, [`wave18_i100_multihop_inquiry.json`](campaign10_evidence/wave18_i100_multihop_inquiry.json)):**
   - Zero tree/planner: `TermH2Ask = 0.0%` (`TermCos = +0.998`), `BifH2Ask = 100.0%` (`BifCos = +0.973` vs `ONE_HOP_ONLY +0.374`, `YOKED_RANDOM +0.186`), highest `NetUtil = +0.8058`.
5. **Waves 17A & 17B (Dual-GPU Live CUDA Lives on `gpu0` + `gpu1` via `rlease`, [`wave17a_48h_live_cuda_life.json`](campaign10_evidence/wave17a_48h_live_cuda_life.json), [`wave17b_divergent_cohort_gpu1.json`](campaign10_evidence/wave17b_divergent_cohort_gpu1.json)):**
   - `gpu0`: 48-hour (`1.728M`-tick) live CUDA lives in `141.1s` (`1,224.5×` RT) and `138.7s` (`1,245.6×` RT), `0` leaks, `0` nonfinites (`slots=128, inq=5(3), ep=3`).
   - `gpu1` (RTX 5060 Ti `sm_120`): `n=3` matched triplets (`18` live CUDA runs in `23s`) proved causal divergent-history individuality on identical unseen *Riverbend* (`slot_diff = 16.0` vs `0.0` same-history ctrl; `lawTV_diff = 0.0255` = `12.8×` ctrl `0.0020`; `sel_diff = 0.0053` = `4.1×` ctrl `0.0013`).

---

## Entry 008 — Final Deep-Verification Waves 19 & 22 + 5-Arm Sybil Control (`2026-12-28 05:40 PST`)

1. **5-Arm Wave 16 (`GOSSIP_UNVERIFIED_REF` Sybil Hijack Control — `m5`, `n=16`):** Adding the unquarantined-referral control proved that without verified-only referral gating, the 4-adversary Sybil ring (`+5.0` endorsements) **hijacked `100.0%` of all inquiries** (`LateAdv = 100.0%, ExpAsk = 0.0%, OnlCos = -0.748, Foreign = -0.760`). Under the identical attack at 160 rounds, `I99_QUARANTINED_REFERRAL` beat every competitor (`OnlCos +0.681, All8 +0.930, Foreign +0.920, ExpAsk 25.7%, LateAdv 2.0%, RecipMut 2.9%`).
2. **Wave 19 (`I100` 2-Hop Conditional Inquiry on Real `Qwen3-Embedding-0.6B` Prose — `x299`, 4-Fold CV, `n=64` eps, [`wave19_i100_real_prose_2hop.json`](campaign10_evidence/wave19_i100_real_prose_2hop.json)):** `H1Hit = 100.0%`, `EchoTp = 0.0%` (vs `RAW_OBS_ECHO_TRAP 100.0%`), `TermH2 = 0.0%`, `BifH2 = 100.0%`, **`BifDisc = 100.0%`** (`32/32` unseen estate locations discriminated Greenhouse vs Boathouse vs `50.0%` `ONE_HOP_ONLY` and `53.1%` `YOKED_RANDOM_2HOP`).
3. **Wave 22 (`gpu1` RTX 5060 Ti, `n=3` triplets, *Meadowbrook* `61` obs vs *Willowcreek* `83` obs, BOTH inquiry-OFF → unseen *Riverbend*, [`wave22_matched_vol_cohort_gpu1.json`](campaign10_evidence/wave22_matched_vol_cohort_gpu1.json)):** Eliminated the childhood inquiry-ledger confound and matched `slots = 128`: `lawTV` still diverged `2.36×` more between divergent-history twins (`0.02153`) than same-history controls (`0.00910`), with `0` leaks and `0` nonfinites across all 18 runs.

---

## Entry 009 — Waves 23, 24A & 24B: Zero-Stimulus Social Vivarium (`I101`), `118.3×` Batched GPU Kernel (`gpu1`) & Closed Strange-Loop Modulation (`I102`) (`2026-12-28 06:05 PST`)

1. **Wave 23 (`I101` Autonomous Zero-External-Stimulus Social Vivarium — `m5`, `n=32`, [`wave23_social_vivarium.json`](campaign10_evidence/wave23_social_vivarium.json)):**
   - `UNGROUNDED_GOSSIP_VIV` suffered total adversarial poisoning (`HomeRet = -0.962, ForeignAcq = -0.967, ConjSynth = -0.965`).
   - `QUARANTINED_ZERO_WORLD` (home-domain cross-examination) crushed `AdvAsk` to `0.4%`, preserved `HomeRet = +0.993`, acquired `ForeignAcq = +0.978`, and synthesized `ConjSynth = +0.978` with zero external world input; `SPARSE_ANCHORED_5PCT` achieved `+0.993 / +0.664 / +0.664` (`AdvAsk = 0.6%`) and handles two-faced adversaries.
2. **Wave 24A (Branchless Eventual-Consistency Batched GPU Kernel — `gpu1` RTX 5060 Ti `sm_120`, [`wave24a_gpu_batch_efficiency.json`](campaign10_evidence/wave24a_gpu_batch_efficiency.json)):**
   - Eliminating per-tick PCIe-3 `cudaStreamSynchronize` + warp branches and batching `B = 512` independent individuals L2-resident achieved **`118.3×` speedup per individual (`21.30 us -> 0.180 us/tick/indiv`, `92.16 us/tick` total = `1,085×` RT for a 512-individual society!)**.
3. **Wave 24B (`I102` Closed Strange-Loop Modulation-Coupled Inquiry — `lenobox`, `n=32`, [`wave24b_i102_strange_loop.json`](campaign10_evidence/wave24b_i102_strange_loop.json)):**
   - Closed loop (`MeanUtil = +0.2177`, `ModRange = 0.6640`) beat `OPEN_LOOP_FROZEN_MOD (+0.1436)`, `FIXED_FOCUSED_ONLY (+0.1733)`, `FIXED_COUNTERFACT_ONLY (-0.0028)`, and `RANDOM_MODE (+0.0982)`, shifting smoothly across `Era1Foc=66.8% -> Era2CF=59.8% -> Era3Quiet=59.8%` (`12×` `OPEN_LOOP` quiet).

---

## Entry 010 — Wave 25 (`I103` Homeostatic Synaptic Downscaling — Curing 15m Silence Freezing Across 6h Multi-Book Zero-Stimulus Silence) (`2026-12-28 06:22 PST`)

1. **Wave 25A (Baseline Diagnosis — `gpu0`, 4 Books `417` obs → `15m / 30m / 1h / 6h` pure zero-stimulus silence, [`wave25a_multibook_silence_diag.json`](campaign10_evidence/wave25a_multibook_silence_diag.json)):**
   - Confirmed Valentyn's saturation concern: `durable_bank[128]` locked permanently at minute 15 (`if (min_s >= 0.99f) return false;`), freezing `chain = 36 -> 36 -> 36 -> 36`, `xwk = 18 -> 18 -> 18 -> 18`, `lawTV = 0.0503`, `mic = 0`.
2. **Wave 25B (`I103` Live Fix — `gpu0`, ASan+UBSan `37/37 PASS`, [`wave25b_i103_multibook_silence.json`](campaign10_evidence/wave25b_i103_multibook_silence.json)):**
   - Gentle homeostatic downscaling (`* 0.985f` every 16th grounded silence tick) + mean regional modulation export unlocked sustained, bounded, non-runaway thinking across 6 full simulated hours (`5.5` min wall time of active thinking): `chain: 39 -> 50 (15m) -> 51 (30m) -> 58 (1h) -> 93 (6h)`, `xwk: 22 -> 38`, `lawTV: 0.0537 -> 0.1559` (`3.1×` baseline), `sat = 0.49–0.57` (`5–9` async resting regions), **`590` live Microscope captures** (vs `0`), and `RETURN_B1_6H sel = 0.5546` (vs `0.7277` initial, `0` leaks, `0` nonfinites).
3. **Owner Architectural Directive Recorded (2026-12-28 06:27 PST):** Remove `--sim-clock` in Campaign 11; keep temporal awareness anchored to real elapsed wall-clock time without sleeping, and adjust internal decay/plasticity formulas so faster Vivarium hardware translates directly into higher cognitive/metabolic throughput (more activations, structures, and consolidation per real second).

---

## Entry 011 — Waves 26 & 27: Staged 5m → 11.7m → 15.2m → 1-Week (15.6m) → 22.7m → 40.7m Wall-Clock 3-Host Longevity (`2026-12-28 07:48 PST`)

- Completed Valentyn's staged wall-clock verification across all 3 hosts (`m5`, `gpu0`, `gpu1`) with **zero saturation, zero fading, zero runaway, `0` leaks, and `0` nonfinites**:
  - `Wave 26C` (`m5`, `5.1m` wall, `1.7M` live `V4SF v15` ticks, 10 indiv): `HomeErr 0.1701 -> 0.1094`, `ForErr 1.0058 -> 0.8174`, `AdvAsk = 0.0%`.
  - `Wave 26B` (`gpu1`, `11.7m` wall, interleaved silence + live inquiry): `SIL1 chain=106 -> LIVE_INQ 6(4) -> SIL2 chain=124, mic=1,200`, `RET_B1 = 0.5443` (vs `0.7154`).
  - `Wave 26A` (`gpu0`, `15.2m` wall, `10h` sim): `chain=299, xwk=89, lawTV=0.2332, sat=0.53, mic=640, RET_B1=0.5465`.
  - `Wave 27C` (`gpu0`, `15.57m` wall, **`1 FULL SIMULATED WEEK = 168h = 6.048M` ticks**): active thinking Days 1–5 (`chain 52 -> 728, xwk 16 -> 217, lawTV 0.1149 -> 0.3296`) → graceful metastable equilibrium Days 6–7 (`sat = 0.45–0.49`), dual retention `RET_B1 = 0.5565` (`-20.9%`), `RET_B4 = 0.3202` (`-12.1%`).
  - `Wave 27A` (`gpu1`, `22.74m` wall, `15h` sim): `chain=362, xwk=107, lawTV=0.2378, sat=0.49, mic=618, RET_B1=0.6297, RET_B4=0.3204`.
  - `Wave 27D` (`gpu0`, `40.67m` real wall time, `25.02h` sim): `244` telemetry snapshots, `649` Microscope captures, `chain=755, xwk=223, lawTV=0.27827, sat=0.5396, leaks=0, nf=0`.

---

## PI Review Integrity Closeout (PR #125 Comment `8156020883`)

- **B1 — `I91` Reservoir Eviction Phase Preservation (`significance_field.cpp`, `V4SF v16` + `"VC10" v2`):**
  - Preserved full 64-bit `c09_retro_cursor` across serialize/deserialize (keeping `c09_raw_cursor % 256` FIFO contract untouched), eliminating the `% 256` wrap discontinuity on `% 20` diversity turnover and `% 32` recent-slot placement.
  - Bumped `kV4SFVersion = 16u` and added `vc10_ver = 2u` fail-closed validation (rejecting legacy `v14`/`"V3C9"`, pre-closeout `v15`/`vc10_ver=1`, and non-zero `c09_retro_cursor` when `c09_retro_archive.size() < 256`).
  - Added regression `T6` in `v4_test_c10_integrity.cpp`: fills `c09_raw_obs` (256) + `c09_retro_archive` (256) + 256 replacements (`cursor == 256`, `256 % 20 == 16`), forks uninterrupted vs checkpoint/restored, delivers 40 identical low-leverage transitions through actual replacement, and verifies exact state/record identity (`blob_unint == blob_rest`).
- **B2 — `I88`/`I96` Native Inquiry Causality, `seq_cap`, Scope & Invalidation (`significance_field.hpp/.cpp`):**
  - Added `c10_geom_basis_gen`, `c10_bs_source_seq`, `c10_bs_basis_gen`, `c10_cf_source_seq`, and `c10_cf_basis_gen` (persisted and fail-closed validated in `"VC10" v2`).
  - Both `I88` (`origin = 1`) and `I96` (`origin = 2`) now activate ONLY on `DIRECT_OBSERVED` (`scope_bucket == 1u`) banks with exact `max_eligible_seq > 0ULL`, invalidate on Stage-1 basis replacement or when `c09_raw_obs` changes (`else if (b.bilin_op_count >= 2u) b.meta_phi_dirty = 1u;` — caught directly by `T7b`!), and enforce `sb == 1u`, `source_seq <= seq_cap`, and `basis_gen == c10_geom_basis_gen` BEFORE `check_i94_stance` / revisit counters so rejected calls cause zero budget or stance mutation. `query_native_inquiry` also strictly excludes `DEPICTED_MEDIA`/`FICTIONAL_WORLD` (`sb == 3u`).
  - Added regression `T7` (`T7a` for `I88`, `T7b` for `I96`) covering positive control, smaller `seq_cap`, depicted/fictional/reported scopes, zero budget/stance mutation on rejection, checkpoint/restore, and basis-change invalidation.
  - **Verification:** `v4_test_c10_integrity` **`69 PASS, 0 FAIL` under ASan + UBSan** (`T6` verified non-vacuous at `orig_tcur=298` with `%256`-wrap negative control diverging; `T7` verified `I88`/`I96` causality, scope, ablation/basis invalidation, and zero budget/stance mutation); `make -C v4 check-headers` **OK**; `make -C v4 run` (CUDA) **OK**.
- **S1–S3 — Claim & Evidence Calibration:**
  - **S1:** Reported Wave 6A per-root `V15` vs `SHAM` (`1/3` paired wins, unequal `prosp` and `sim_ms`) as an exploratory positive hypothesis; explicitly noted Wave 14 `geom_inq = 0` (C05 LookChannel inquiries), Wave 5C exact `~2.35×` isolated-field scope, and Track A contextual vs live per-bank `I94`.
  - **S2:** Clarified `I103` `chain = 728/755` as sustained consolidation/turnover (including eviction/re-admission against `durable_bank[128]`), not globally distinct novel concepts, and scoped Wave 27 `RET_B1`/`RET_B4` as return/relearning performance.
  - **S3:** Scoped Wave 26C as an orchestrated live-field laboratory (script-scheduled peer exchanges every 20 ticks, explicit home-domain map, corpus probes, no matched isolation arm); narrowed Sybil-resistance phrasing (explicitly citing the two-faced adversary counterexample); added full 8-episode closeout reproduction `wave9b_llm_expressive_organ_full8.json` (all 8 episodes, exact anchors, questions, prompts, resolved `qwen3` metadata, per-domain Pet vs Harbor + aggregate scores) while preserving historical `wave9_llm_expressive_organ.json` untouched.
