# Continuous Excitability & Metaplastic Energy Field (I20)

**Status:** proposed candidate substrate for SO-10 discovery & validation (2026-12-08). Related: I01/I02 (local modulation & overlapping regions), I10 (history-sensitive diversity), I14 (fast/slow bilinear delta-rule), I17 (`PredictiveCodingField`).

## Motivation & Challenge to SO-09 Substrates

Both SO-09 positive substrates relied on an explicit host-managed discrete memory list for silent consolidation:
- `AutonomousHFC` (I14) stores explicit `(key, value)` pairs in a 64-slot Modern Hopfield bank and iterates them via a priority/LP table.
- `PredictiveCodingField` (I17) removed the K/V target bank, **but** still maintained an explicit list of up to 48 stored `h2` latent causes (`h2_causes`) and rolled them out explicitly during silence.

**Scientific question:** Can silent multi-hop consolidation, priority allocation under scarce silence, and resistance to lifelong interference emerge from a **purely continuous dynamical field with ZERO Hopfield K/V bank and ZERO explicit replay list** — or does an explicit episodic/cause buffer genuinely beat pure continuous fields?

## Proposed Mathematical Law (`ContinuousEnergyField`, CEF)

A single persistent $D$-dimensional continuous field with state $s(t) \in \mathbb{R}^D$, context trace $c(t) \in \mathbb{R}^D$, fast/slow bilinear transition weights $W_{\text{fast}}, W_{\text{slow}} \in \mathbb{R}^{D \times D}$, and **two local continuous fields**:
1. **Per-unit residual excitability & habituation** $u(t), h(t) \in \mathbb{R}^D$:
   - When an observation $x_t$ produces local prediction error $e_t = x_t - \hat{x}_t$, units active in the *antecedent* state $s_{t-1}$ and error $e_t$ accumulate continuous excitability $u_i \leftarrow (1 - \lambda_u) u_i + \alpha_u |e_{t,i}| \cdot |s_{t-1,i}|$ and low-pass trace $r_t \in \mathbb{R}^D$ (residual attractor bias).
   - During **silence** ($x_t = 0$, `idle_sw_calls = 0`), there is **no replay list**. Instead, the continuous field evolves under its own local excitability drive, soft normalization, and lateral competition:
     $$s_{\tau+1} = \tanh\Big((1-\gamma) s_\tau + \gamma (W_{\text{fast}} + W_{\text{slow}}) (s_\tau \odot g(c_\tau)) + \beta_u (u \odot r_\tau) - \beta_h (h \odot s_\tau)\Big)$$
     As a high-excitability pattern reactivates and rolls forward one step via $W_{\text{fast}}$ ($s^{(0)} \to s^{(1)} \to s^{(2)}$), local delta-rule plasticity consolidates the resulting transition into $W_{\text{slow}}$ while habituation $h_i$ rises on active units—naturally shifting silent dynamics away from already-consolidated modes toward other unresolved residuals, or settling into quiescence when $u$ is depleted.
2. **Local synaptic metaplasticity / stiffness** $K_{ij} \in [0, K_{\max}]$ (inspired by Benna-Fusi cascade / Synaptic Intelligence):
   - Consolidated synapses accumulate stiffness $K_{ij}$ proportional to repeated low-error confirmation, reducing their learning rate $\eta_{ij} = \eta_{\text{slow}} / (1 + \kappa K_{ij})$ so new sessions (W2) preferentially recruit lower-stiffness pathways instead of overwriting consolidated W1 structure, while **sustained high-error contradiction** (e.g., mid-life contingency reversal or aversive consequence) softens $K_{ij}$ locally to permit targeted revision without global erasure.

## Nearest Published Antecedents
- Benna & Fusi (2016), *Computational principles of synaptic memory consolidation*, Nature Neuroscience.
- Zenke, Poole & Ganguli (2017), *Continual Learning Through Synaptic Intelligence*, ICML.
- Hopfield (1982) / Ramsauer et al. (2020) for attractor vs explicit slot-bank contrast; Whittington & Bogacz (2017) for predictive coding.
No claim of novelty from naming; value is strictly empirical against `AutonomousHFC`, `PCField`, and explicit graph/TD baselines.

## Falsifiers
1. **Attractor collapse / single-mode dominance:** During silence without an explicit list, `CEF` may collapse onto a single dominant attractor or smear multiple patterns into a useless average, failing 2-hop novel consequence actions (`APPROACH`/`AVOID`) where `AutonomousHFC` or `PCField` succeed.
2. **No silent advantage:** If `CEF` with silence fails to beat `YOKED_NO_REST` on unseen multi-hop consequences, the excitability-driven reactivation hypothesis is falsified at tested scale.
3. **No interference reduction:** If metaplastic stiffness $K_{ij}$ fails to improve W2 retention+plasticity over uniform `W_slow` (or blocks mid-life reversal), the metaplasticity hypothesis is falsified.
