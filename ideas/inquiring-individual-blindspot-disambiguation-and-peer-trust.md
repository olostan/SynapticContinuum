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
- **Status:** **`reproduced` (Track A + Live `V4SF v15`)** — Wave 1A (`0%` FP on `ISOTROPIC_NULL`, `NOISY_TV`, `RANK1_FLICKER_TV`, `AR1_AUTOCORR_NOISE`, `ANISO_CONE_NULL`, `REAL_CONJ_PROSE`, `REAL_LIN_PROSE`, `REAL_SHUF_PROSE`, and `C08_SHUFFLED_N164`); live `V4SF v15` Wave 16 recheck (`C08_SHUFFLED_N164`: `12.063 -> 0.000`, `BLIND_SPOT_LOC_N240`: `active=1, score=6.756`); live closed-loop Wave 5C (`81.2%` detection, `0.0%` Noisy TV, `qCosV = 0.696`, `2.37×` held-out error reduction over matched-budget yoked passive random).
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

## `I90` — Precision-Weighted Calibrated Functional Routing

- **Question:** Can removing fixed unit-norm step inflation (`0.55f * (d_bilin / dn)`) in `eval_basis_ops_locked` and adding functional-precision weighting to `ContinuumEngine`'s `P1` candidate score close Campaign 09's full-engine `P1 sel_err` tie?
- **Mechanism:** `step_mag = clamp(0.42f * dn, 0.0f, 0.55f)` in `SignificanceField::eval_basis_ops_locked` and `pc.score = clamp(0.55 + 0.30*sig_bias + 0.22*sig_str, 0.55, 0.90)` in `ContinuumEngine`.
- **Status:** **`partial` (honest negative on full-engine `P1 sel_err` vs sham)** — In Wave 4A Exp 4A-1 (`n=3` seeds on unseen `storyworld_c05`), `V15` (`0.46391`) beat `NOSIL` (`0.47408`) and `C08` (`0.47963`) without overshoot, **but lost to `SHAM` (`0.45456`, `+0.00935` worse)**. Furthermore, in Exp 4A-2/4A-3 (`riverbend_c05_long`), `bilHits` spikes correlated with `sel_err` regressions (`0.40845` vs `0.31186` `OFF`), confirming that short-window (`120s`) C04 cue-queue starvation and `MetaLawRouter`'s `OP 0/1` dominance remain open Campaign 11 targets.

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
