# EXP-0012 SO-16 — Wave 4 Prospective Scientific Specification (Endogenous Self-Directed Inquiry)

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter Vector:** Vector B (*"Could the continuum develop its own reasons to investigate an experience?"*)
- **Sealed Confirmation Seeds:** `W4A`: `125201..125216` (`n=16`, M5 Pro).

## Suite W4A — Endogenous Self-Directed Epistemic Curriculum on Real CIFAR-100 Photographs (`M5 Pro`, `n=16`, `125201..125216`)
- **Design:** ZERO external reward scalar! Across `T = 560` scarce investigation steps over 4 disjoint real-photo domains (`DINOv2-ViT-S/14`):
  - `D0` (Trivial 2 coarse superclasses), `D1` (25 fine classes — rich learnable frontier), `D2` (Noisy TV — 25-class unpredictable random outcomes), `D3` (Delayed-unlock 25 fine classes: random noise for `t < 280`, structured learnable frontier for `t >= 280`).
- **Mechanism:** `ENDOGENOUS_LP_CURRICULUM` computes internal normalized Learning Progress `LP_d = max(0, (E_slow[d] - E_fast[d]) / (E_slow[d] + 1e-4))` + mild saturating staleness re-check (`0.025 * tanh(age / 45)`).
- **Prospective Hypotheses:**
  - `H-W4A.1` (Noisy TV Avoidance): `ENDOGENOUS_LP_CURRICULUM` spends `<= 12%` of steps on `D2` (Noisy TV), whereas `NAIVE_SURPRISE_SEEKER` gets trapped at `>= 45%`.
  - `H-W4A.2` (Endogenous Curriculum Beats All Baselines): `mean_learnable_acc` across `(D0, D1, D3)` beats `UNIFORM_RANDOM_EXPLORER` and `FIXED_ROUND_ROBIN` by `>= +0.03` AND beats `NAIVE_SURPRISE_SEEKER` by `>= +0.10`.
  - `H-W4A.3` (Delayed Unlock Rediscovery & Causal LP Transplant): `D3` investigation share at least doubles after unlock (`D3_P2 >= 2.0 * D3_P1`), AND swapping `(E_fast, E_slow)` ONLY (holding `age` fixed) between the active learnable frontier and `D2` produces `lp_transplant_delta >= +0.10`.
