# Ideas `I88–I93` — The Inquiring Individual: Anisotropy-Invariant Blind Spots, Geometric Disambiguation, Stratified Memory & Experience-First Peer Inquiry (`2026-12-28`)

- **Campaign:** V4 Developmental Campaign 10 ([Issue #124](https://github.com/olostan/SynapticContinuum/issues/124), branch `feat/v4-dev-campaign-10`)
- **Roadmap Alignment:** Exploratory **G2** (endogenous useful development), **G4** (revisable experience-grounded understanding), and **G5** (native information-seeking and initiative). No automatic gate promotion; no claim of subjective experience or consciousness.
- **Evidence Directory:** [`docs/campaign10_evidence/`](../docs/campaign10_evidence/)

---

## `I88` — Anisotropy- & Autocorrelation-Invariant Blind-Spot Recognition with Full-Tower Residualization

- **Question:** Why did Campaign 09's live `I87` blind-spot monitor false-trigger on anisotropic shuffled real prose (`C08_SHUFFLED_N164`, `score = 12.063`) and temporally autocorrelated noise?
- **Mathematical Mechanism:**
  1. **Full-Tower Residualization:** Before testing residuals for unexplained structure, project $R_{\text{res}}$ orthogonal to **both** Stage-1 $\Phi^{(1)}$ and all active Stage-2 `MetaPhiNode` quadratic forms via Modified Gram-Schmidt OLS, ensuring already-solved nonlinear laws never re-trigger blind spots.
  2. **Exact Anisotropic Trace-Moment Calibration:** For standardized cue matrix $\tilde{X} \in \mathbb{R}^{N \times D}$ with empirical covariance $C_x = \frac{1}{N} \tilde{X}^\top \tilde{X}$ and standardized log-residual energy $q_i = \text{std}(\log(r_i^2 + \epsilon_q))$ ($\epsilon_q = \max(10^{-4}, 0.15\,\text{Var}(r))$), under independence $g = \frac{1}{\sqrt{N}} \tilde{X}^\top q \sim (0, C_x)$, so $\|g\|_2^2$ has exact mean $\text{tr}(C_x)$ and exact variance $2\,\text{tr}(C_x^2)$ (not $2D$!). On anisotropic real-prose cones ($r_{\text{eff}} \approx 20$), $2\,\text{tr}(C_x^2) \gg 2D$. Thus $z_{\text{aniso}} = (\|g\|_2^2 - \text{tr}(C_x)) / \sqrt{2\,\text{tr}(C_x^2)}$.
  3. **Circular-Shift Temporal Permutation Null (`B = 24..32` shifts):** Circularly shifting $q_{(i+s) \bmod N}$ preserves *both* exact spatial anisotropy of $\tilde{X}$ and exact temporal autocorrelation of $\tilde{X}$ and $q$, yielding $z_{\text{circ}}$ that defeats AR(1) temporal drift (`rho = 0.85`).
  4. **Exact 4-Fold Hadamard Lift:** Lifts recovered cue axis $v_{\text{bs}} \in \mathbb{R}^{64}$ back into $\mathbb{R}^{256}$ in stationary Hadamard-64 coordinates (`c10_bs_cue_256`) for native inquiry.
- **Nearest Prior Art:** Welch–Satterthwaite generalized $\chi^2$ trace-moment approximation; Marchenko–Pastur random matrix bulk edge; circular-shift surrogate tests in time-series analysis.
- **Status:** **`reproduced` (Track A + Live `V4SF v16`)** — Wave 1A (`0%` FP on `ISOTROPIC_NULL`, `NOISY_TV`, `RANK1_FLICKER_TV`, `AR1_AUTOCORR_NOISE`, `ANISO_CONE_NULL`, `REAL_CONJ_PROSE`, `REAL_LIN_PROSE`, `REAL_SHUF_PROSE`, and `C08_SHUFFLED_N164`); live `V4SF` Wave 16 recheck (`C08_SHUFFLED_N164`: `12.063 -> 0.000`, `BLIND_SPOT_LOC_N240`: `active=1, score=6.756`); isolated-field closed-loop Wave 5C (`81.2%` detection, `0.0%` Noisy TV, `qCosV = 0.696`, `~2.35×` held-out error reduction over matched-budget yoked passive random, `0.010869 vs 0.004632`).
- **Honest Limit:** 1st-moment `I88` targets localized/asymmetric blind spots; symmetric even-parity blind spots (`ph * (p1^2 - 1)`) require 2nd-moment spectral cue-energy (`z_q2c`), which showed a `22%` sensitivity vs `22%` finite-sample Stage-2 residual-leakage trade-off in Wave 1A and was therefore kept out of live `V4SF v15`.

---

## `I89` — Geometric Inquiry & Active Hypothesis Disambiguation (Silence-First & Orthogonal Missing-Factor Querying)

- **Question:** How can a nonlinguistic individual originate a targeted information request from its own acquired functional geometry when facing a partial/ambiguous situation (the "Two Cats" problem), resolve internally in silence when possible, and avoid surface-similar echo distractors and Noisy TVs?
- **Mathematical Mechanism:**
  1. **Silence-First Internal Resolution:** Check whether an earlier memory $x_{\text{mem}}$ activates an acquired operator $k$ whose gauge-invariant commutator $J_{k,m} = \langle v_m, u_k \rangle$ resolves the missing factor $v_m$. If yes, settle internally in silence (`0` external requests).
  2. **Orthogonal Missing-Factor Querying:** When internal silence cannot collapse the bifurcation, project the individual's acquired functional target orthogonal to the current observation $x_{\text{obs}}$:
     $$q_{\perp} = \text{unit}\!\left(v_{\text{target}} - \langle v_{\text{target}}, x_{\text{obs}}\rangle x_{\text{obs}}\right)$$
     asking specifically for *what is missing from $x_{\text{obs}}$* rather than repeating surface features of $x_{\text{obs}}$.
  3. **Live `V4SF v15` Integration:** `SignificanceField::query_native_inquiry()` now originates `inquiry_origin = 1 (I88_BLIND_SPOT)` queries from active `I88` blind spots with bounded revisit satiation (`<= 3`), alongside C05's concern-driven inquiry (`origin = 0`).
- **Status:** **`reproduced` (Track A + Real Prose + Live `V4SF v15`)** — Wave 1B (`n=32`, `AmbCos = 0.792`, `96.0%` hit precision, `4.4×` matched-budget yoked random, `TwinDiv = 0.941`, `TVTrap = 0.000`, `4×` fewer asks on internally resolvable episodes); Wave 2A (`Qwen3-Embedding-0.6B` real prose: `100%` Pet & Harbor hit rates, `100%` divergent-history choice difference, `+0.1509` margin vs `+0.0269` yoked random); Wave 5A (adversarial surface-similar echo distractor: `NATIVE_ORTHO_MISSING = 100.0%` hits / `0.0%` echo trap / `+0.1151` margin vs `RAW_OBS_QUERY = 0.0%` hits / `100.0%` echo trap / `+0.0049` margin).

---

## `I90` — Precision-Weighted Calibrated Functional Routing & Fair Silence Time-Slicing

- **Question:** Why did Wave 4A's initial `V15` lose to `SHAM` on full-engine `P1 sel_err` (`0.46391 vs 0.45456`) and suffer `bilHits`-correlated `sel_err` spikes on `riverbend_c05_long`, while starving `durable_slots = 0` at `120s`?
- **Root-Cause Fix (Wave 6A):**
  1. Kept `OP 1 (ROUTINE)` 100% pure (removed the `0.50 * blend` bilinear injection into `out_ops[1]` so `MetaLawRouter` retains a clean conservative fallback when bilinear extrapolation overshoots).
  2. Added a fair 50/50 alternating time-slice (`(stats_.retro_checks & 1ULL) == 0ULL`) in `maybe_retrograde_sweep` so C04 retrograde cue drainage never starves C08/C09 silence consolidation.
- **Status:** **`reproduced` (Live Full-Engine CUDA `ContinuumEngine`, Wave 6A `wave6a_live_engine_post_fix.json`):** Reversed Wave 4A's negative: on unseen `storyworld_c05` (`n=3`), `V15` (`0.47323`) now beats `SHAM` (`0.48553`, **`-0.01230`**), `NOSIL` (`0.48787`, `-0.01464`), and `C08` (`0.51273`, `-0.03950`). On `riverbend_c05_long` (`n=3`), all `bilHits` spikes vanished (`NAT = 0.30943` beating `OFF = 0.31033` and `RAND = 0.31030`, with `9/15 = 60%` target hits). On 1h accelerated life, `slots` rose `113 -> 128` and `xwk` rose `3 -> 10` (`3.3×`).

---

## `I94` — Learned Epistemic Disposition (Learning When to Ask vs Wait vs Abstain)

- **Question:** Can an individual autonomously learn *from experience* when to **ask** (helpful channel), when to **wait** (self-resolving world where waiting reveals the answer for free), and when to **abstain** (hostile/Noisy-TV), and adapt across non-stationary regime shifts without oracle regime labels?
- **Mathematical Mechanism:** Decoupled 3-head contextual value predictors $\hat{q}_a(f) = \langle w_a, f \rangle$ over `[ASK_NOW, WAIT_INTERNAL, ABSTAIN_QUIET]` paired with **LC–NE surprise-modulated Boltzmann temperature** (`temp = clamp(0.14 + 0.55 * surprise_ema, 0.14, 0.70)` + 6% exploration floor), curing the softmax lock-in observed with naive REINFORCE (`WaitB: 22% -> 73%`).
- **Status:** **`reproduced` (Track A `lenobox`, `n=32`, `wave6b_meta_inquiry_wait.json`):** Non-stationary shifts `A -> B -> C -> A2`: `AskA = 91%`, **`WaitB = 73%`**, **`AbstC = 60%`**, `RecA2 = 90%`, `ShUtil = +0.443` vs `ALWAYS_ASK_FIXED (+0.374)`, `ALWAYS_WAIT (+0.175)`, `RANDOM (+0.188)`. Interleaved 3-context world: `CtxAcc = 70.4%`, `CtxUtil = +0.433`, `CtxTV = 0.620` vs `SHAM_CONTEXT` (`33.5%`, `+0.200`, `0.122`).

---

## `I91` — Stratified Leverage-Preserving Episodic Reservoir ($O(1)$ RAM)

- **Question:** How can `I85` retroactive re-interpretation still unlock Era-1 structure after 5+ intervening eras (`> 1,200` transitions) without growing archive memory beyond $O(1)$?
- **Mechanism:** Partition the fixed `256`-slot `c09_retro_archive` into `224` **leverage-preserving long-term slots** (evicting the lowest unexplained-residual-norm slot only when a displaced transition has higher residual leverage) plus `32` **recent sliding-window slots**, sorted chronologically by `dst_seq` before temporal split-half OOF validation.
- **Status:** **`reproduced` (Track A + Live `V4SF v15`)** — Wave 2B (`n=32`, 5× full rollover = 1,280 transitions): **`78.1%` unlock (`25/32`, `uCos = 0.998`)** vs `0.0%` `FIFO_RING_256` and `3.1%` Vitter `UNIFORM_RESERVOIR_256`, with **`0.0%` FP** on `LINEAR_ONLY_6ERA` and `PURE_NULL_6ERA`. Integrated into live `V4SF v15` and verified across checkpoint/restart in `v4_test_c10_integrity` Test 3 (`19/19 PASS` under ASan+UBSan).

---

## `I92` — Accelerated Simulation Clock (`--sim-clock`) for Full-Engine Longitudinal Lives

- **Question:** Can decoupling `elapsed_ms` from wall-clock `steady_clock` sleep in `continuum_v4_run` enable multi-hour and 24-hour full-engine CUDA lives without altering 10 Hz developmental laws or causal order?
- **Status:** **`reproduced` (Live Full-Engine CUDA `ContinuumEngine`)** — Wave 4A Exp 4A-3 (`1h` sim in `3.12–3.49s` = `1,031–1,153×` RT) and Wave 5B (**full 24-hour `864,000`-tick live CUDA `ContinuumEngine`** in `~70.6s` = **`1,223×` RT**, `0` leaks, `0` nonfinites, `5` bounded native inquiries with `3/5` target hits and genuine rest thereafter).

---

## `I93` — Inter-Individual Epistemic Inquiry & Experience-First Peer Trust (`I50`)

- **Question:** Can an individual with a missing distinction query a pool of diverse peers (Expert, Disjoint, Ignorant, Adversarial) purely via nonlinguistic vectors — with ZERO parameter grafting, ZERO raw memory sharing, and ZERO oracle labels — and learn whom to trust purely from prospective world outcomes?
- **Mechanism:** Softmax peer selection over `I50` prospective trust `trust[p]` updated strictly by `cos(r_peer, y_actual)` when subsequent real world outcomes arrive; internalization gated by earned trust (`trust[p] > 0.45`).
- **Status:** **`reproduced` (Track A `n=32` $O(64)$)** — Wave 4B v2 (`lenobox`, sparse 50% world feedback): `NATIVE_PEER_INQ_I93` achieved `OnlCos = 0.787` (`+0.094` vs `ISOLATED_NO_PEER = 0.693`, `3.8×` `NAIVE_TRUST_ALL = 0.208`, `13.1×` `RANDOM_PEER = 0.060`), focused `81.0%` of queries on `Peer_Expert` (`TrustExp = +3.80`), rejected `Peer_Adversarial` (`AdvAsk = 4.0%`, `TrustAdv = -0.42`), and retained `PostWDCos = 0.997` after all peers were permanently withdrawn (vs `0.457` `NAIVE_TRUST_ALL` and `0.108` `RANDOM_PEER`).


---

## I94 — Learned Contextual Epistemic Disposition (Learn-to-Ask / Learn-to-Wait / Learn-to-Abstain with LC–NE Surprise Modulation)

- **Question:** Can an individual *learn from experience* when to ask the world (`ASK_NOW`), when to wait and let internal silence resolve a question (`WAIT_INTERNAL`), and when to abstain quietly (`ABSTAIN_QUIET`) — adapting across non-stationary regime shifts without softmax lock-in?
- **Proposed mechanism:** Decoupled 3-stance epistemic value estimates $Q_{\text{epist}} = [Q_{\text{ask}}, Q_{\text{wait}}, Q_{\text{abstain}}]$ updated from actual inquiry outcomes (`record_inquiry_outcome`) and silence revivals (`maybe_retrograde_sweep`), gated by an **LC–NE phasic surprise-modulated Boltzmann temperature** $\beta = \text{clip}(6 / (1 + 5 \cdot \text{EMA}(|\delta|)), 1, 6)$ so unexpected regime shifts automatically raise exploration temperature and break softmax lock-in.
- **Nearest prior art:** Locus coeruleus–norepinephrine (LC–NE) adaptive gain theory (Aston-Jones & Cohen, 2005); epistemic vs. pragmatic value arbitration.
- **Falsifier:** Fails if `I94` locks into `ASK_NOW` during a self-resolving or hostile/Noisy-TV era, fails to recover asking when the world becomes helpful again, or cannot outperform `ALWAYS_ASK` and `SHAM_CONTEXT` baselines.
- **Status:** **`reproduced` (Track A `n=32` + Live `V4SF v15` `"VC10"` integration, ASan+UBSan 36/36 PASS)** —
  - Wave 6B (`lenobox`, `n=32`, `wave6b_meta_inquiry_wait.json`): naive REINFORCE suffered softmax lock-in (`WaitB = 22%`); decoupled Q-heads + LC–NE surprise modulation achieved `AskA=91%, WaitB=73%, AbstC=60%, RecA2=90%` (`+0.443` utility vs `ALWAYS_ASK +0.374`) and interleaved 3-context `CtxAcc=70.4%, CtxUtil=+0.433, CtxTV=0.620` vs `SHAM_CONTEXT (33.5%, +0.200, 0.122)`.
  - Wave 13A (`v4_test_c10_integrity` `T5` under ASan+UBSan): live `V4SF v15` (`c10_learned_epist_disp = true`) rose to `P(ASK_NOW) = 0.985` in a helpful era, dropped to `0.030` (`19` learned waits, `12` learned abstains) when outcomes turned unhelpful, and persisted byte-exact in `"VC10"`.

---

## I95 — Standing-Wave Dipole Questioning (Zero-Threshold Native Field Inquiry)

- **Question:** Must questioning be an `if (score > threshold)` software trigger, or can a question emerge *natively from continuum field dynamics* as an unclosed standing-wave dipole?
- **Proposed mechanism:** Two coupled continuous fields — an **outgoing expectation wave** $\psi_+$ and an **incoming return wave** $\psi_-$ — evolve with phase-coupled commutator damping $J$. When internal closure succeeds (commutator $J$ resolves the branch in silence), destructive interference annihilates the standing dipole (`SilRad = 0.000`). When genuine unresolved ambiguity persists, the two waves fail to close and **radiate an antisymmetric standing-wave dipole** $\psi_+ - \psi_-$ pointing directly along the disambiguating direction — with zero `if`-threshold and zero scalar `IG1` formula.
- **Falsifier:** Fails if the field radiates during self-resolving silence, radiates on Noisy TV, or produces a dipole misaligned with the true disambiguating direction.
- **Status:** **`reproduced` (Track A `n=32` $O(64)$, Wave 15A `wave15a_non_oracle_i95_pde.json`)** — Wave 10A was an initial toy illustration (`proposed`); Wave 15A replaced it with a **100% non-oracle** coupled standing-wave PDE learning `(u_branch, v_cue, j_prev)` strictly from raw transitions and executing all 5 arms on the exact same 4-view continuous world channel: `AmbCos = 0.991` (`100.0%` view hit rate, `4.9×` matched-budget `EXECUTED_YOKED_RANDOM = 0.202`, `17.7×` `EXECUTED_ERROR_THRESH = 0.056`), `SilCos = 0.991` at `SilAsk = 0.000` (vs `EXECUTED_IG1_THRESH 1.000`), `TV_Ask = 0.000`, `ClosureContrast = +0.9786`. Open next step: multi-branch continuous PDE coupling inside live `ContinuumEngine`.

---

## I96 — Pure-Silence Counterfactual Support-Hole Inquiry (Zero-Error Curiosity)

- **Question:** Can an individual originate a targeted question **when its passive prediction error is identically zero** — solely by noticing during silence that two learned factors/operators have never been experienced *together*?
- **Proposed mechanism:** During silence, scan pairs of active Stage-1 bilinear operators $(m, n)$ in whitened, centered $\Phi^{(1)}$ coordinates across a 6-angle rotation-invariant sweep $\theta \in [0, \pi/2)$ for a **covariant support hole**:
  $$\text{jsr}^* = \min_{\theta \in [0, \pi/2)} E[(u_\theta w_\theta)^2] < 0.25$$
  When a hole is found, emit a native geometric inquiry (`inquiry_origin = 2`) along the unvisited diagonal $\cos(\theta^* + \pi/4)\,v_m + \sin(\theta^* + \pi/4)\,v_n$ lifted via exact 4-fold Hadamard to 256D.
- **Falsifier:** Fails if `I96` fires when all factor combinations have already been explored (`ALREADY_EXPLORED` control), fails to lift real-prose cones (which caught an initial uncentered/axis-aligned bug in Wave 13C!), or fails to retrieve unvisited combinations on real semantic embeddings.
- **Status:** **`reproduced` (Live `V4SF v15` `"VC10"`, synthetic + real `Qwen3-Embedding-0.6B` prose, ASan+UBSan 37/37 PASS)** —
  - Wave 10B (`x299`, `n=16`, harness-side oracle-axis `B[0], B[1]` counterfactual probe into live `V4SF v15`, `wave10b_counterfactual_silence_inquiry.json`): with zero passive error, detected holes (`SupRat=0.002`), unlocked Stage-2 `Meta-Phi` (`25.0%` vs `0.0%` `I88_RESIDUAL_ONLY`, `6.2%` `YOKED_RANDOM_EXPLORE`) with held-out gain `+0.0061` vs `I88_RESIDUAL_ONLY = +0.0000` and `YOKED_RANDOM_EXPLORE = +0.000357` (`17.2×` unrounded), while staying `0%` quiet on `ALREADY_EXPLORED_LINEAR` (`SupRat=0.979`).
  - Wave 13C (`x299`, `n=8`, live native `I96` in `V4SF v15` on real `Qwen3-Embedding-0.6B` Coastal Harbor *Weather × Tide* prose, `wave13c_real_prose_cf_inquiry.json`): initial axis-aligned uncentered `I96` failed (`0%`) on real prose cones; upgrading to **centered, whitened, rotation-invariant angular scanning** achieved **`100.0%` hole detection, `100.0%` native inquiry emission, and `100.0%` unvisited-corner retrieval** (`8/8` seeds retrieved an unvisited Weather×Tide corner like `storm+low`) vs **`0.0%` false positives** on `ALL_CORNERS_EXPLORED_CTRL` (honest limit: single-ask `storm+high` error `0.7530` trailed yoked random `0.7216`).

---

## I97 — 20-Individual 8-Domain Inquiring Society under Scarce Feedback

- **Question:** Does Quarantine-Before-Trust peer inquiry (`I93`) scale beyond 5 individuals to a **20-individual, 8-domain society** (16 honest specialists + 4 adversarial liars) under scarce 12.5% world feedback?
- **Proposed mechanism:** Each individual maintains per-peer prospective trust $T_{ij}$, keeps $w_{\text{use}} = 0$ until $T_{ij} > T_{\text{self}}$ (quarantine-before-trust), and routes domain-specific inquiries toward trusted specialists without copying weights or memories.
- **Falsifier:** Fails if adversarial liars poison the society (as in `UNVERIFIED_GOSSIP`) or if `I97` underperforms `ISOLATED` individuals on foreign domains.
- **Status:** **`reproduced` (Track A `m5` Apple Silicon, `wave11b_inquiring_society.json`)** — `UNVERIFIED_GOSSIP` collapsed to negative cosine (`-0.106` online, `-0.286` foreign), while `INQUIRING_SOCIETY_I97` remained completely immune and edged `ISOLATED` (`0.619 vs 0.600` all-8, `0.565 vs 0.542` foreign). Honest limit: under 12.5% feedback across 19 peers, trust warm-up is slow so foreign gain over `ISOLATED` is modest (`+0.023`).

---

## I98 — Path-Holonomy / Non-Commutativity Native Curiosity

- **Question:** Can **geometric curvature / non-commutativity** ($A \circ B \neq B \circ A$) serve as a native, language-free, error-threshold-free source of curiosity that distinguishes genuinely order-sensitive physical/causal laws from commuting independent attributes and Noisy TV?
- **Proposed mechanism:** Measure the loop holonomy defect $h_{AB}^{(s)} = x_{AB}^{(s)} - x_{BA}^{(s)}$ normalized by single-step energy, multiplied by **leave-one-out directional coherence** $\max(0, \text{LOO-cos}(h_{AB}))$. On commuting pairs, $\|h_{AB}\|^2 \approx 0$; on Noisy TV, $\|h_{AB}\|^2$ is large but $\text{LOO-cos} \le 0$; only genuinely non-commuting causal laws produce large, directionally coherent holonomy dipoles!
- **Falsifier:** Fails if `I98` fires on Noisy TV static, fails to separate non-commuting pairs (*Lock Door × Push Open*, *Freeze Water × Pour*) from commuting pairs (*Paint Crate Red × Weigh*, *Dim Lamps × Play Cello*) on real prose embeddings, or fails to generalize the holonomy dipole to unseen objects.
- **Status:** **`reproduced` (Real `Qwen3-Embedding-0.6B` prose on `m5` Apple Silicon, `wave13b_holonomy_curiosity.json`)** —
  - `NONCOMM_LOCK_OPEN`: `I98 = 0.5980`, `LOO_Coh = +0.9695`, held-out unseen-object dipole cosine **`+0.9724`**!
  - `NONCOMM_FREEZE_POUR`: `I98 = 0.2665`, `LOO_Coh = +0.9656`, held-out cosine **`+0.9622`**!
  - `COMM_PAINT_WEIGH` (`0.0189`) & `COMM_DIM_CELLO` (`0.0262`): **10×–31× smaller**!
  - `NOISY_TV_STATIC`: huge raw loop energy (`0.4623`), **BUT `LOO_Coh = -1.0000` $\implies$ `I98 = 0.0000`** (exact zero false positive!).
  - Honest limit: zero-loop linear operator extrapolation (`PredCommE`) could not cleanly separate nonlinear phase-change non-commutativity (`Freeze × Pour = 0.299`) from commuting prose (`Dim × Cello = 0.289`), showing that probing actual order-swapped loops is necessary for nonlinear holonomy.


---

## I99 — Quarantined Transitive Referral (Sybil-Resistant Second-Order Epistemic Routing)

- **Question:** How can a large society of inquiring individuals (`20` individuals, `8` domains, `12.5%` scarce feedback) overcome the $O(N_{\text{peers}})$ trust warm-up bottleneck of direct peer verification (`I97`) **without** falling prey to adversarial Sybil collusion?
- **Proposed mechanism:** Strictly separate **belief adoption** (Quarantine-Before-Trust: $w_{\text{use}} = 0$ until direct prospective verification $T_{ik} > T_{\text{self}}$, `I50`) from **inquiry routing** (whom to ask next): aggregate referrals **only from already prospectively verified peers** $j$ ($\max_d T_{ij,d} > 0.40$). Because adversaries are never prospectively verified, their `+5.0` mutual Sybil endorsements are excluded from honest individuals' routing!
- **Falsifier:** Fails if a 4-adversary Sybil collusion ring poisons honest beliefs or routing, or if `I99` fails to beat `I97` and `ISOLATED` under scarce feedback.
- **Status:** **`reproduced` (Track A `m5` Apple Silicon, `n=16`, `wave16_i99_quarantined_referral.json` & `wave16b_i99_long_society.json`)** — At 48 scarce-feedback rounds, `I99` beat `ISOLATED` on every accuracy metric (`OnlCos +0.391 vs +0.379`, `All8 +0.598 vs +0.574`, `Foreign +0.541 vs +0.514`; `GOSSIP +0.074`). At 160 rounds, `I99` crushed Sybil `LateAdv` **`5.6×`** (`2.0%` vs `I97 11.2%` / `GOSSIP 20.7%`), lifted `ExpAsk` `1.48×` (`22.8% vs 15.4%`), and nearly doubled `RecipMut` (`2.1% vs 1.1%`).

---

## I100 — Emergent Multi-Hop Conditional Inquiry Chaining via Operator Geometry

- **Question:** Can a nonlinguistic individual autonomously chain a **2-hop conditional sequence of questions** — where Question 2 is only originated if the answer to Question 1 activates a conditional Stage-2 bifurcation, and otherwise stops in earned quiet — with zero hand-coded decision tree or planner?
- **Proposed mechanism:** Learn Hop-1 bilinear operator $(u_1, v_1)$ and conditional Stage-2 operator strength conditioned on the acquired internal coordinate $\phi_1 = \langle u_1, \hat{z}_1 \rangle$. After Hop-1 query $q_1 \perp x_{\text{obs}}$ updates $\hat{z}_1$, high conditional Stage-2 strength triggers a targeted Hop-2 query $q_2 \perp x_{\text{obs}}$, whereas low conditional strength terminates in quiet.
- **Falsifier:** Fails if the individual asks unnecessary Hop-2 questions on terminal branches, misses Hop-2 on bifurcating branches, or fails to beat `ONE_HOP_ONLY`, `ALWAYS_2HOP_BLIND`, and `YOKED_RANDOM_2HOP`.
- **Status:** **`reproduced` (Track A `lenobox`, `n=32` $O(64)$, `wave18_i100_multihop_inquiry.json`)** — `TermH2Ask = 0.0%` (`TermCos = +0.998`), `BifH2Ask = 100.0%` (`BifCos = +0.973` vs `ONE_HOP_ONLY +0.374`, `YOKED_RANDOM_2HOP +0.186`), highest `NetUtil = +0.8058` vs `ALWAYS_2HOP_BLIND (+0.7458)` and `ONE_HOP_ONLY (+0.5663)`.


---

## I101 — Autonomous Zero-Stimulus Social Vivarium & Home-Domain Cross-Examination

- **Question:** If external sensory stimuli are turned OFF completely, can a society of individuals with disjoint childhood knowledge spontaneously synthesize new compositional knowledge via pure peer inquiry without collapsing into echo-chamber hallucination?
- **Proposed mechanism:** Each individual cross-examines peers against its own grounded childhood home-domain knowledge (`home-domain consistency check`), quarantining any peer that fails, while optionally anchoring with 5% rare `I50` external reality checks for two-faced adversaries.
- **Status:** **`reproduced` (Track A `m5` Apple Silicon, `n=32`, `wave23_social_vivarium.json`)** — `UNGROUNDED_GOSSIP_VIV` collapsed (`HomeRet = -0.962, ConjSynth = -0.965`), while `QUARANTINED_ZERO_WORLD` achieved `HomeRet = +0.993, ForeignAcq = +0.978, ConjSynth = +0.978, AdvAsk = 0.4%`, and `SPARSE_ANCHORED_5PCT` achieved `+0.993 / +0.664 / +0.664 (AdvAsk = 0.6%)`.

---

## I102 — Closed Strange-Loop Modulation-Coupled Inquiry

- **Question:** Does closing the reciprocal loop between internal activity, 3D modulation `[tension, aperture, fatigue]`, and inquiry mode `[FOCUSED_VERIFICATION, BROAD_COUNTERFACTUAL, QUIET_REST]` self-regulate across shifting epistemic regimes?
- **Proposed mechanism:** Coherent unexplained error raises `tension` (driving focused verification); low `tension` + support-hole signal raises `aperture` (driving broad counterfactual exploration); uninformative/Noisy-TV asks raise `fatigue` (driving earned quiet rest); plastic 3-factor weights adapt online.
- **Status:** **`reproduced` (Track A `lenobox`, `n=32`, `wave24b_i102_strange_loop.json`)** — `I102_STRANGE_LOOP` (`MeanUtil = +0.2177, ModRange = 0.6640`) beat `OPEN_LOOP_FROZEN_MOD (+0.1436, +51.6%)`, `FIXED_FOCUSED_ONLY (+0.1733)`, and `RANDOM_MODE (+0.0982)`, shifting smoothly across `Era1Foc = 66.8% -> Era2CF = 59.8% -> Era3Quiet = 59.8%` (`12×` `OPEN_LOOP` quiet).


---

## I103 — Homeostatic Synaptic Downscaling (SHY) for Sustained Multi-Hour Zero-Stimulus Thinking

- **Question:** Why did live `V4SF v15` freeze into static rest ~15 minutes after ingesting 4 complex storyworlds, and how can a continuum sustain bounded, non-runaway endogenous thinking across hours without external stimulus while staying quiet on empty/null worlds?
- **Proposed mechanism:** Gently downscale un-reinforced `durable_bank` trace strengths (`* 0.985f` every 16th silence tick, floored at `0.15f`) strictly when grounded structure exists (`has_struct > 0.5f`), keeping reinforced core memories (`strength 2–10`) protected while freeing slots for new higher-order cross-book syntheses and cross-region wakes; export mean regional `asm_m_endo[k]` as `[ten, lp, sat, ap]`.
- **Status:** **`reproduced` (Live CUDA `ContinuumEngine` `V4SF v15` runs / `V4SF v16` closeout ABI, ASan+UBSan `69/69 PASS`, `wave25a_multibook_silence_diag.json` vs `wave25b_i103_multibook_silence.json`, `wave27c/d`)** — After 4 real books (`417` transitions) + 6h pure zero-stimulus silence: sustained consolidation/turnover `chain` grew `39 -> 50 (15m) -> 51 (30m) -> 58 (1h) -> 93 (6h)` (vs frozen `36`; note: `consolidate_durable` checks similarity only against the currently retained `durable_bank[128]`, so `chain` tracks sustained consolidation/turnover including eviction/re-admission rather than globally distinct novel concepts), `xwk` grew `22 -> 38` (vs frozen `18`), `lawTV` deepened `3.1×` (`0.0537 -> 0.1559` vs `0.0503`), `sat` self-regulated at `0.49–0.57`, Microscope captured `590` live inner-state snapshots (vs `0`), and return/relearning `RETURN_B1_6H` reached `0.5546` (vs `0.7277` initial, `0` leaks/nf).
