# Endogenous Cortical Itinerancy, Functional Mood & Self-Initiated Volition (I22)

**Provenance:** 2026-12-08, EXP-0012 SO-11 neurobiology & SO-10 primitive synthesis.
**Status:** Proposed candidate substrate hypothesis (not yet executed or validated).
**Related:** [I01/I02](modulation-overlapping-regions-and-radial-prototypes.md), [I10/I11](receptive-geometry-and-dynamical-inheritance.md), [I12](intrinsic-exploration-and-practical-vision.md), [I20](continuous-excitability-metaplastic-field.md), [I23](targeted-neurogenesis-and-silent-stc.md), [`so10_e41_inner_life_silence.cpp`](../experiments/EXP-0012-regenerative-computational-media/src/so10_e41_inner_life_silence.cpp).

---

## 1. Scientific Question & E41 Diagnostic

Can a persistent continuous field generate **structured spontaneous itinerancy**, **multi-timescale outcome-momentum modulation ("functional mood")**, and **endogenous self-initiated action or abstention** without global $k$-WTA sorting, scripted phase resets, labeled emotion slots, or host-scheduled triggers?

**Observed limits of SO-10 E41 (`so10_e41_inner_life_silence.cpp`):**
1. **Non-local global $k$-WTA & synchronous cleanup:** `InnerLifeCEF` relied on global `std::nth_element` (`K_SP = 20` of `D_SP = 512`, `L157–170`), $L_2$-renormalization, and 3 synchronous cleanup passes (`L435–444`) because dense `W_attr`/`W_lat`/`W_back` lacked local E/I balance or divisive normalization. Fixed $K=20$ also prevented genuine subthreshold quiescence.
2. **Scripted phase reset:** `enter_silence()` (`L325–329`) explicitly zeroed `z_curr`, `z_trace`, and `h_hab` at $t=250$.
3. **Readout flip $\neq$ volition:** `unprompted_intention_flip` (`1.0000`, `L642–644`) measured only a frozen linear readout rank reversal (`v_lat_650 > v_safe_650`) driven by magnitude-asymmetric silent credit flow (`L473–487`), not an autonomous action-selection or abstention process.

---

## 2. Biological Inspiration vs. Operational Abstraction

| Primitive | Biological Inspiration (Exact Mechanism) | Operational Abstraction in Continuous Field |
|---|---|---|
| **Spontaneous itinerancy without $k$-WTA** | **Luczak, Barthó & Harris (2009)**, *Neuron* 62(3):413–425 (spontaneous cortical population packets span the sensory-evoked manifold); **Rabinovich, Huerta, Varona & Afraimovich (2008)**, *PLoS Comput. Biol.* 4(5):e1000072 & **Rabinovich, Huerta & Laurent (2008)**, *Science* 321:48–50 (stable heteroclinic channels: asymmetric inhibition converts fixed points into saddles joined by unstable separatrices). | Continuous rate units with local neighborhood inhibition, divisive normalization, spike-frequency adaptation, and asymmetric causal transition couplings $W_{\text{asym}}$. No biophysical conductances or PV/SST/VIP cell-type diversity claimed. |
| **Functional mood & adaptive gain** | **Eldar, Rutledge, Dolan & Niv (2016)**, *Trends Cogn. Sci.* 20(1):15–24 (mood as leaky integral of reward prediction errors tracking environmental momentum, biasing subsequent outcome valuation); **Aston-Jones & Cohen (2005)**, *Annu. Rev. Neurosci.* 28:403–450 (LC–NE adaptive gain: phasic exploitation vs. tonic exploration/interrupt); **Frey & Morris (1997)**, *Nature* 385:533–536 (PRP gating, bridged to I23). | Low-dimensional unlabeled neuromodulatory state $\mathbf{m}(t) = (m_{\text{mom}}, m_{\text{tonic}}, p)$ computed from running prediction errors and uncertainty. Purely functional gain/bias dynamics; **zero claim of subjective feelings or affective phenomenology**. |
| **Self-initiated action & abstention** | **Schurger, Sitt & Dehaene (2012)**, *PNAS* 109(42):E2904–E2913 (self-initiated movement occurs when a leaky stochastic accumulator driven by spontaneous fluctuations + weak drift crosses threshold); **Lisman & Grace (2005)**, *Neuron* 46(5):703–713 (hippocampal–VTA loop: CA1/subiculum mismatch novelty drives VTA DA to gate memory entry and exploration). | Competing leaky stochastic accumulators $A_k(t)$ integrating trajectory readout value, $m_{\text{mom}}$, and mismatch novelty $N_t$. Silence/abstention is the default whenever $\forall k, A_k(t) < \theta_{\text{act}}$. |

---

## 3. Proposed Dynamical Equations

### 3.1 Local E/I + Adaptation Heteroclinic Field (Replacing Global $k$-WTA)
For continuous unit rates $r_i(t) \ge 0$, local inhibitory pool $I_{\mathcal{N}(i)}(t)$ over topographic neighborhood $\mathcal{N}(i)$ (or overlapping region $R$ from I01/I02), and slow intrinsic adaptation $a_i(t)$:
$$\tau_r \dot{r}_i = -r_i + \phi_{\text{div}}\!\Big(g(t)\big[\big(W_{\text{sym}} + W_{\text{asym}}\big) r\big]_i - \gamma_I I_{\mathcal{N}(i)} - \beta_a a_i + b_i^{\text{homeo}} + x_i(t) + \sigma_\xi \xi_i(t),\; I_{\mathcal{N}(i)}\Big)$$
$$\tau_I \dot{I}_{\mathcal{N}(i)} = -I_{\mathcal{N}(i)} + \frac{1}{|\mathcal{N}(i)|}\sum_{j \in \mathcal{N}(i)} r_j, \qquad \tau_a \dot{a}_i = -a_i + r_i$$
with divisive threshold-linear activation $\phi_{\text{div}}(u, I) = \frac{\max(0, u)}{1 + \kappa_{\text{div}} I + \epsilon_u \max(0, u)}$. Here $W_{\text{sym}}$ supports transient pattern-packet recall (Luczak et al., 2009), causal asymmetric $W_{\text{asym}}$ encodes directional transitions, and $\beta_a a_i$ fatigues the active saddle so dynamics exit along $W_{\text{asym}}$ separatrices (Rabinovich et al., 2008) without global sorting or forced nonzero activity. Homeostasis tunes $b_i^{\text{homeo}}$ slowly toward target mean rate $\bar{r}_{\text{target}}$ ($\tau_b \gg \tau_a$).

### 3.2 Unlabeled Multi-Timescale Appraisal ("Functional Mood")
Given observed/predicted outcome discrepancy $\delta_t = v_t - \hat{v}_t$ and sensory mismatch novelty $N_t = \|x_t - \hat{x}_t\|_2$ (zero when $x_t$ is absent):
- **Outcome momentum (Eldar et al., 2016):**
  $$m_{\text{mom}}(t+1) = (1 - \alpha_m) m_{\text{mom}}(t) + \alpha_m \delta_t, \qquad \tilde{v}_t = v_t \cdot \big(1 + \lambda_m \tanh(m_{\text{mom}}(t))\big)$$
  Positive momentum strengthens valuation of consistent options under autocorrelated reward regimes; negative momentum dampens commitment.
- **LC–NE adaptive gain & tonic interrupt (Aston-Jones & Cohen, 2005):**
  Let $u_{\text{def}}(t)$ be an EMA of recent prediction error / declining reward rate. High task utility keeps tonic drive low and phasic gain high; sustained utility deficit raises tonic mode $m_{\text{tonic}}(t)$ and flattens phasic gain $g(t)$:
  $$g(t) = g_{\min} + \frac{g_{\max} - g_{\min}}{1 + \exp\big(\kappa_g (m_{\text{tonic}}(t) - \theta_g)\big)}, \qquad \text{baseline bias } \propto m_{\text{tonic}}(t)$$
  Low $g(t)$ + elevated baseline flattens attractor wells so itinerant search escapes perseverative saddles.
- **Novelty/PRP gate (Lisman & Grace, 2005; Frey & Morris, 1997):**
  $p(t+1) = (1 - \lambda_p) p(t) + \alpha_p \max(0, N_t - \theta_N) + \alpha_{\text{lp}} \text{LP}_t$ gates late-phase consolidation in I23.

### 3.3 Stochastic Accumulator for Action & Abstention
For candidate actions $k \in \{\text{APPROACH}, \text{AVOID}, \text{INSPECT/QUERY}\}$ driven continuously by $r(t)$ without phase flags:
$$A_k(t+1) = \max\!\Big(0,\; (1 - \lambda_A) A_k(t) + \mu_k\big(r(t), m_{\text{mom}}(t), N_t\big) + \sigma_A \eta_{k,t}\Big)$$
Action $k^*$ executes only if $A_{k^*}(t) \ge \theta_{\text{act}}(m_{\text{tonic}}(t))$ (resetting $A$ post-execution with refractory $\tau_{\text{ref}}$); otherwise the system **abstains** (remains silent or continues internal itinerancy).

---

## 4. Strong Baselines & Falsifiers

**Required baselines:**
1. **E41 Global $k$-WTA CEF:** Tests whether local E/I + adaptation matches or beats non-local `nth_element` without collapse.
2. **Standard GRU/LSTM + scalar TD actor-critic:** Matched parameter count and experience stream, with $\epsilon$-greedy / softmax action sampling.
3. **No-momentum ($\lambda_m = 0$) & Fixed-gain ($\dot{g} = 0$) ablations:** Isolates Eldar momentum and Aston-Jones–Cohen adaptive gain.
4. **Deterministic accumulator ($\sigma_A = 0$) & Poisson spontaneous baseline:** Tests Schurger et al. (2012) noise-assisted accumulation vs. pure random triggering.

**Falsifiers (any of the following refutes the corresponding hypothesis):**
- **F1 (Local E/I instability):** Local E/I + divisive normalization fails to maintain bounded sparse itinerancy ($0 < \bar{r} < 0.25$, zero seizure, positive transition entropy) across $T \ge 10{,}000$ ticks without global $k$-WTA.
- **F2 (Momentum dissociation test from Eldar et al., 2016):** $m_{\text{mom}}$ must *improve* adaptation in autocorrelated changing reward blocks AND *degrade* (or show predictable bias cost) under anti-correlated / purely i.i.d. rewards; if no modulation-by-autocorrelation interaction exists, the momentum hypothesis is falsified.
- **F3 (Abstention collapse):** Under complete silence ($x_t = 0$) vs. high-novelty ambiguous cues ($N_t > \theta_N$), accumulator $A_k$ either fires incessantly (false-alarm spam) or stays silent (`0%` epistemic `INSPECT`).
- **F4 (Baseline parity/loss):** A simple GRU + scalar TD critic outperforms the itinerant E/I + neuromodulated accumulator on both novel multi-hop choice and regime-shift sample efficiency at matched compute.
