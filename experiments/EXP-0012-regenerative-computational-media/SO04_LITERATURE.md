# EXP-0012 SO-04 — Literature Synthesis & Candidate Mathematical Laws (`lit-theorist`, Epoch 0)

This document grounds SO-04's **four genuinely distinct, strictly local mechanism families** in primary, peer-reviewed neuroscience, dynamical-systems, and computational-cognition literature. Every mechanism is explicitly designed to break the SO-03 **persistence–responsiveness–consolidation–diversity tradeoff** **without** `sens_gate` or `sens_ff_inh`, while directly addressing the known failure modes of `M5_REF`, `SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, `SO03_A6_VIPDisinh`, and `Family C` (`C2_v4`).

---

## 0. Critical Diagnosis: Challenging the SO-03 "STP Tradeoff" Framing

In SO-03, `SO03_P1_ModSTP` (global `e_slow`-gated short-term depression `x_stp[e]` on `ek==8`) partially rescued `Aged_INTACT` (`0.781` at `65k`, `0.875` at `256k`) and reduced `H_shuf` directional lock-in by `23×`, **but** collapsed G4 offline transitive consolidation (`X->Y->Z`). Conversely, `SO03_P2_BGAdapt` preserved G4 consolidation (`UA=+0.424, UB=+0.174`) **but** failed `Aged_INTACT` at `t_wait=0` and suffered `false_alarm_w > first_move_z` on Track D. Meanwhile, `SO03_A6_VIPDisinh` broke `H_shuf` lock-in (`|D|=0.037`) **but** collapsed G4 `S_InUA` (`+0.554 -> +0.078`) because `v_vip` fired during `X->Y` paired training and suppressed `X`.

**Core Theoretical Critique:**
SO-03 treated persistence-vs-responsiveness as a single scalar **transmission amplitude** problem on `ek==8`. In reality, `Aged_INTACT` fails for **two distinct physical reasons**:
1. **Self-refractoriness** (`br == k_last`, high somatic fatigue `q[br]` / depleted recovery `v[br]` when the sensory cue arrives).
2. **Rival preemption** (`k_win != br` is mid-burst or about to fire via `endo_in + inter_drive`).

Depressing `ek==8` globally (`P1`) is a blunt instrument that weakens silent `X->Y->Z` replay even when there is **zero sensory competition**. Below are four distinct, strictly local mathematical families that separate these mechanisms cleanly.

---

## 1. Mechanism Family 1: Heterogeneous Functional Subpopulations & Dual-Compartment Dendritic Buffering

### Primary Peer-Reviewed Literature
1. **Larkum, M. E. (2013).** *A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex.* **Trends in Neurosciences**, 36(3), 141–151. DOI: [`10.1016/j.tins.2012.11.006`](https://doi.org/10.1016/j.tins.2012.11.006)
   - **Mechanism:** Layer 5 pyramidal neurons possess an electrotonically segregated apical dendritic compartment capable of generating long-lasting ($\sim 20\text{--}50\text{ ms}$) calcium plateau potentials (BAC firing) when feedforward sensory input coincides with or precedes somatic recovery, decoupling dendritic cue integration from immediate somatic refractoriness.
   - **Limitations:** Single-cell biophysics; does not by itself specify network-level competitive yielding when a rival assembly is already bursting.
2. **Urbanczik, R., & Senn, W. (2014).** *Learning by the dendritic prediction of somatic spiking.* **Neuron**, 81(3), 521–528. DOI: [`10.1016/j.neuron.2013.11.030`](https://doi.org/10.1016/j.neuron.2013.11.030)
   - **Equations:** Two-compartment rate/spiking model with somatic potential $U_i$ and dendritic potential $V_i^w = \sum_j w_{ij} x_j$:
     $$\tau_s \dot{U}_i = -U_i + g_L^{-1} g_D (V_i^w - U_i) + I_i^{\text{som}}, \qquad \Delta w_{ij} \propto \big(S_i - \phi(g_D(V_i^w - U_i))\big) x_j$$
   - **Limitations:** Assumes dendritic prediction error drives plasticity; requires bounded dendritic conductance $g_D$ so silent replay is not drowned by dendritic noise.
3. **Sacramento, J., Costa, R. P., Bengio, Y., & Senn, W. (2018).** *Dendritic cortical microcircuits approximate the backpropagation algorithm.* **Advances in Neural Information Processing Systems (NeurIPS 31)**, 8721–8732. DOI: [`10.48550/arXiv.1810.11393`](https://doi.org/10.48550/arXiv.1810.11393)
   - **Mechanism:** Compartmental separation between basal/sensory-predictive and apical/feedback compartments allows local error signals without globally gating somatic activity.
4. **Perez-Nieves, N., Leung, V. C. H., Dragotti, P. L., & Goodman, D. F. M. (2021).** *Neural heterogeneity promotes robust learning.* **Nature Communications**, 12, 5791. DOI: [`10.1038/s41467-021-26022-3`](https://doi.org/10.1038/s41467-021-26022-3)
   - **Mechanism:** Heterogeneity in membrane and adaptation time constants ($\tau_m, \tau_q$) within a functional population prevents synchronized whole-population refractoriness, ensuring a subset of neurons remains excitable at any phase.
5. **Chaudhuri, R., Knoblauch, K., Gariel, M.-A., Kennedy, H., & Wang, X.-J. (2015).** *A Large-Scale Circuit Mechanism for Hierarchical Dynamical Processing in the Primate Cortex.* **Neuron**, 88(2), 419–431. DOI: [`10.1016/j.neuron.2015.09.008`](https://doi.org/10.1016/j.neuron.2015.09.008)
   - **Mechanism:** Fast-timescale sensory-receptive circuits coexist with slow-integrating recurrent circuits, enabling rapid transient tracking alongside slow consolidation.

### Actionable SO-04 Mathematical Law (`M_F1_DualCompHet`)
Eliminates `sens_gate` and `sens_ff_inh`. Combines **two strictly local mechanisms**:
1. **Local Dendritic Plateau Buffer $d_i(t) \in [0, 1]$** (immune to somatic fatigue $q_i$):
   $$d_i(t+1) = \text{clamp}\!\left(\lambda_d\, d_i(t) + \eta_d\, s_{\text{raw},i}(t) - \gamma_d\, a_i(t) d_i(t),\; 0,\; 1\right)$$
   with $\lambda_d \approx 0.94$ ($\tau_d \approx 16\text{--}25$ steps). When a 16-step sensory cue arrives while `br` is somatically fatigued ($q_i$ high, $v_i$ low), $d_i$ **buffers the cue locally** across the refractory tail and discharges into somatic drive as $a_i$ recovers:
   $$I_i^{\text{dend}}(t) = g_d\, d_i(t)\, (1 - q_i(t))$$
   In silence ($s_{\text{raw}} = 0$), $d_i \to 0$, so **`X->Y->Z` silent replay is 100% untouched**.
2. **Intra-Assembly Fast/Slow Subpopulation Heterogeneity:** Partition nodes within each assembly (via node-intrinsic $\tau_{q,i}$ drawn from a bimodal/log-normal distribution, without hardcoding assembly IDs) into fast-recovering sensory-receptive units ($\tau_{q,\text{fast}} \approx 0.3\,\tau_{q,\text{base}}$) and slow-consolidating recurrent units ($\tau_{q,\text{slow}} \approx 1.2\,\tau_{q,\text{base}}$). Fast units ignite immediately on `t_wait=0` probes and recruit slow units as they recover.

- **Falsification:** If `Aged_INTACT` failures are >80% *rival preemption* rather than *self-refractoriness*, $d_i(t)$ alone will rescue `br == k_last` cells but still lose to an active rival $k_{\text{win}} \neq \text{br}$ unless paired with competitive yielding (Family 2) or saddle metastability (Family 3).

---

## 2. Mechanism Family 2: Mismatch-Gated Local Disinhibition & Competitive Yielding (Fixing `A6_VIPDisinh`)

### Primary Peer-Reviewed Literature
1. **Hertäg, L., & Sprekeler, H. (2020).** *Learning prediction error neurons in a canonical interneuron circuit.* **eLife**, 9: e57541. DOI: [`10.7554/eLife.57541`](https://doi.org/10.7554/eLife.57541)
   - **Equations:** Canonical E–PV–SST–VIP microcircuit where excitatory rate $r_E$ and interneurons follow:
     $$\tau_E \dot{r}_E = -r_E + \big[I_{\text{sens}} + W_{EE} r_E - W_{EP} r_P - W_{ES} r_S\big]_+, \qquad r_V = \big[I_{\text{mod/sens}} - W_{VS} r_S\big]_+, \qquad r_S = \big[I_{\text{pred}} - W_{SV} r_V\big]_+$$
     Crucially, **matched predictions** balance excitation and SST/PV inhibition so prediction error $\delta \approx 0$; only **unpredicted** sensory input triggers VIP-mediated disinhibition.
   - **Limitations:** Requires balanced inhibitory calibration; if VIP fires unconditionally on *all* sensory inputs (as in SO-03 `A6`), it suppresses paired training cues.
2. **Millman, D. J., Ocker, G. K., Caldejon, S., Kato, I., Larkin, J. D., Lee, E. K., ... & de Vries, S. E. (2020).** *VIP interneurons in mouse primary visual cortex selectively enhance responses to weak but specific stimuli.* **eLife**, 9: e55130. DOI: [`10.7554/eLife.55130`](https://doi.org/10.7554/eLife.55130)
   - **Mechanism:** VIP disinhibition acts as a contrast-dependent gain amplifier specifically for weak/non-dominant inputs, rather than a blanket suppressor of ongoing associative plasticity.
3. **Yu, A. J., & Dayan, P. (2005).** *Uncertainty, neuromodulation, and attention.* **Neuron**, 46(4), 681–692. DOI: [`10.1016/j.neuron.2005.04.026`](https://doi.org/10.1016/j.neuron.2005.04.026)
   - **Mechanism:** Separates **expected uncertainty** (ACh, within-context cue reliability) from **unexpected uncertainty** (NE, unpredicted context/state switch). Only *unexpected* uncertainty triggers a fast interrupt/reset of the currently dominant internal belief.

### Why `SO03_A6_VIPDisinh` Failed & Actionable SO-04 Mathematical Law (`M_F2_PredMismatchVIP`)
In `so03_a6_vip.hpp`, `v_vip[i]` was driven by `nu_nov_n`, which fired during G4 `X->Y` training whenever `Y` received a sensory cue, broadcasting `v_vip_nbr` over `ek==2` and suppressing `X`'s `endo_in`, `plastic_in`, and `drive` (`-vip_inh * v_vip_nbr`), erasing `X` before `X->Y` consolidated.

**Three-part strictly local fix:**
1. **True Predictive-Mismatch Gate (Suppress VIP when `Y` is already predicted by `ek==8` or when no rival is in an endogenous plateau):**
   Define local prediction-match $\hat{p}_i(t) = \text{clamp}(\alpha_p\, \text{inter\_drive}_i(t), 0, 1)$. Unexpected sensory mismatch is:
   $$\mu_i(t) = \big[s_{\text{raw},i}(t) - \theta_s\big]_+ \cdot \big(1 - \hat{p}_i(t)\big) \cdot \big(1 - a_i(t)\big)$$
   During `X->Y` training, once `X->Y` begins forming, $\text{inter\_drive}_Y$ rises ($\hat{p}_Y > 0$), attenuating $\mu_Y$; more importantly:
2. **Endogenous-Only Yielding (Never Suppress `plastic_in` or Eligibility Traces!):**
   Lateral mismatch broadcast $v_{\text{vip,nbr}}[i]$ over `ek==2` **must NOT** suppress `plastic_in` or `e_fast`/`e_slow`! Instead, it suppresses *only* `endo_in` (endogenous background self-drive) on nodes that have **no local sensory input** ($s_{\text{raw},i} = 0$) and are **currently in an endogenous burst** ($a_i > \theta_{\text{burst}}$):
   $$\text{endo\_in}_i^{\text{mod}} = \frac{\text{endo\_in}_i}{1 + g_{\text{vip}}\, v_{\text{vip,nbr}}[i]\, \mathbb{I}[s_{\text{raw},i} < \theta_s]}$$
   Thus, during `X->Y` training, `X`'s `e_fast`/`e_slow` eligibility and `ek==8` synaptic drive are **preserved**, while during `Aged_INTACT` `t_wait=0`, an endogenously bursting rival $k_{\text{win}} \neq \text{br}$ yields immediately!

- **Falsification:** If `U_A` / `U_B` on 100% full-law G4 still drops below `P2_no_bg_adapt` when `X` and `Y` are trained with `v_vip` active, then lateral inhibition of `X` during `Y` onset is fundamentally incompatible with `X->Y` overlap without a separate dendritic eligibility buffer (Family 1 / Family 4).

---

## 3. Mechanism Family 3: Metastable / Winnerless Competition (WLC) & Heteroclinic Dynamics

### Primary Peer-Reviewed Literature
1. **Rabinovich, M. I., Huerta, R., Varona, P., & Afraimovich, V. S. (2008).** *Transient Cognitive Dynamics, Metastability, and Decision Making.* **PLoS Computational Biology**, 4(5): e1000072. DOI: [`10.1371/journal.pcbi.1000072`](https://doi.org/10.1371/journal.pcbi.1000072)
   - **Equations:** Generalized Lotka–Volterra (GLV) Winnerless Competition (WLC):
     $$\tau_x \dot{x}_i = x_i \left(\sigma_i(S) - x_i - \sum_{j \neq i} \rho_{ij} x_j\right) + \xi_i(t)$$
     where asymmetric inhibition ($\rho_{ij} \neq \rho_{ji}$) creates a **Stable Heteroclinic Channel (SHC)** of saddle equilibria. Dwell time near saddle $i$ scales logarithmically with perturbation/noise $\epsilon$: $T_i \sim \frac{1}{\lambda_i^u}\ln(1/\epsilon)$, making transitions **non-rigid** and **input-redirectable** at saddles.
   - **Limitations:** Requires asymmetric $\rho_{ij}$ satisfying saddle-value conditions ($\nu_i = |\lambda_i^s| / \lambda_i^u > 1$); if $\rho_{ij}$ is symmetric or too strong, the system collapses to Winner-Take-All (WTA) or a rigid limit cycle.
2. **Bick, C., & Rabinovich, M. I. (2010).** *On the occurrence of stable heteroclinic channels in Lotka–Volterra models.* **Dynamical Systems**, 25(1), 97–110. DOI: [`10.1080/14689360903322227`](https://doi.org/10.1080/14689360903322227)
   - **Mechanism:** Proves exact algebraic conditions on the inhibitory coupling matrix $\rho_{ij}$ for SHCs to exist without collapsing into fixed points or periodic limit cycles.
3. **Mazzucato, L., La Camera, G., & Fontanini, A. (2019).** *Expectation-induced modulation of metastable activity underlies faster coding of sensory stimuli.* **Nature Neuroscience**, 22(5), 787–796. DOI: [`10.1038/s41593-019-0364-9`](https://doi.org/10.1038/s41593-019-0364-9)
   - **Mechanism:** In clustered cortical networks, lowering effective barrier heights (metastable regime) accelerates stimulus-evoked state transitions without erasing spontaneous itinerancy.
4. **Deco, G., & Kringelbach, M. L. (2016).** *Metastability and Coherence: Extending the Communication through Coherence Hypothesis Using A Whole-Brain Computational Perspective.* **Trends in Neurosciences**, 39(3), 125–135. DOI: [`10.1016/j.tins.2016.01.001`](https://doi.org/10.1016/j.tins.2016.01.001)
   - **Mechanism:** Quantifies metastability via the standard deviation of the Kuramoto order parameter / phase-locking variability, distinguishing rigid synchronization (low metastability) from flexible transient coupling.

### Actionable SO-04 Mathematical Law (`M_F3_WLC_Heteroclinic`)
In `M5_REF`, uniform `ek==2` lateral inhibition + uniform fatigue `q` creates a **rigid 4-cycle** (deep limit cycle, low `H_shuf`, `false_alarm_w > first_move_z` on Track D because the system blindly cycles through all 4 states).
**Strictly local WLC / Heteroclinic modification:**
1. **Asymmetric / Inhomogeneous `ek==2` Lateral Inhibition** ($\rho_e = \rho_0 (1 + \delta_e)$, with $\delta_e \sim \mathcal{U}[-\Delta_\rho, +\Delta_\rho]$ or slow activity-dependent inhibitory plasticity) + **Multiplicative Soft-Saddle Adaptation**:
   $$\text{lat\_inh}_i = \sum_{e \in \text{in}_2(i)} w_{2,e}\, a_{\text{src}(e)}, \qquad \Delta w_{2,e} = \eta_{\text{iSTDP}}\, \big(a_i\, a_{\text{src}(e)} - \theta_{\text{iso}}\, a_{\text{src}(e)}\big)$$
   combined with **weak intrinsic noise / threshold jitter** $\sigma_\xi \xi_i(t)$ and **multiplicative gain saturation** near $a_i \approx 0$ (preventing deep negative hyperpolarization so trajectories linger near saddles rather than slamming into hard refractory floors).
2. **Why this solves `50k` & `Track D`:** Near a saddle, `dwell_mean` is finite and non-rigid (`dwell_sd / dwell_mean > 0.35`), `H_shuf` transition entropy stays high without collapsing to a 4-cycle, and a weak sensory cue can redirect the trajectory at the saddle instead of waiting for a full 4-cycle (`first_move_z > false_alarm_w`).

- **Falsification:** If `H_shuf` still locks into a deterministic 4-cycle (`|D_dir| > 0.3`) or stalls at a single fixed point (`latched_count > 0`) over `50k` steps, then the inhibitory asymmetry / iSTDP balance is outside the Bick–Rabinovich SHC existence cone.

---

## 4. Mechanism Family 4: Causal Fluid Assemblies, Three-Factor Eligibility & Self-Organizing Receptive Fields

### Primary Peer-Reviewed Literature
1. **Oja, E. (1982).** *A simplified neuron model as a principal component analyzer.* **Journal of Mathematical Biology**, 15(3), 267–273. DOI: [`10.1007/BF00275687`](https://doi.org/10.1007/BF00275687)
   - **Equation:** $\Delta w_i = \eta\, y (x_i - y\, w_i)$, stabilizing receptive field norms $\|w\|_2 \to 1$ locally without global weight clipping.
2. **Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982).** *Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex.* **Journal of Neuroscience**, 2(1), 32–48. DOI: [`10.1523/JNEUROSCI.02-01-00032.1982`](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982)
   - **Equations:** Sliding modification threshold $\theta_M(t) = \langle y^2 \rangle_{\tau_\theta}$:
     $$\Delta w_{ij} = \eta\, y_i \big(y_i - \theta_M(t)\big)\, x_j, \qquad \tau_\theta \dot{\theta}_M = -\theta_M + \frac{y_i^2}{y_0}$$
   - **Mechanism:** Self-stabilizes selective receptive fields without runaway percolation (directly addressing SO-03 `C4`'s sharp percolation collapse at `endo_bg_gain = 0.34`).
3. **Litwin-Kumar, A., & Doiron, B. (2014).** *Formation and maintenance of neuronal assemblies through synaptic plasticity.* **Nature Communications**, 5, 5319. DOI: [`10.1038/ncomms6319`](https://doi.org/10.1038/ncomms6319)
   - **Mechanism:** Combines triplet/Hebbian plasticity with **homeostatic inhibitory plasticity** (iSTDP) and **synaptic scaling** to maintain stable, non-percolating, overlapping assemblies over long continuous lifetimes without resets.
4. **Zenke, F., Agnes, E. J., & Gerstner, W. (2015).** *Diverse synaptic plasticity mechanisms orchestrated to form and retrieve memories in spiking neural networks.* **Nature Communications**, 6, 6922. DOI: [`10.1038/ncomms7922`](https://doi.org/10.1038/ncomms7922)
   - **Mechanism:** Orchestrates fast Hebbian induction, rapid heterosynaptic LTD, and slow homeostatic consolidation so assemblies remain responsive to new inputs while preserving old associations.
5. **Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D., & Brea, J. (2018).** *Eligibility Traces and Plasticity on Behavioral Time Scales: Experimental Support of NeoHebbian Three-Factor Learning Rules.* **Frontiers in Neural Circuits**, 12, 53. DOI: [`10.3389/fncir.2018.00053`](https://doi.org/10.3389/fncir.2018.00053)
   - **Equations:** $\tau_e \dot{e}_{ij} = -e_{ij} + H(\text{pre}_j, \text{post}_i)$, $\dot{w}_{ij} = \eta\, M(t)\, e_{ij}(t)$ where $M(t)$ is a local third factor (novelty/reward/surprise). Decouples coincidence detection from weight commitment.
6. **Rule, M. E., O'Leary, T., & Harvey, C. D. (2019).** *Causes and consequences of representational drift.* **Current Opinion in Neurobiology**, 58, 141–147. DOI: [`10.1016/j.conb.2019.08.005`](https://doi.org/10.1016/j.conb.2019.08.005)
   - **Mechanism:** Overlapping fluid assemblies can continuously drift/reorganize in membership while preserving downstream readout invariance via coordinated Oja/homeostatic readout plasticity.

### Actionable SO-04 Mathematical Law (`M_F4_FluidBCM_Oja`)
For `Family C` (`Pool_A` + `Pool_B`) continuous no-reset lifetime (`>= 2000` steps) and causal assembly testing:
1. **BCM Sliding Threshold + Homeostatic Scaling in `Pool_A`:**
   $$\theta_{M,i}(t+1) = (1 - \alpha_\theta)\theta_{M,i}(t) + \alpha_\theta \frac{a_i(t)^2}{a_0}, \qquad \Delta w_{ij}^{\text{rec}} = \eta_A\, a_i (a_i - \theta_{M,i}) a_j - \gamma_{\text{scale}} (r_{\text{avg},i} - r_{\text{target}}) w_{ij}^{\text{rec}}$$
   Prevents `Pool_A` from either dying out or percolating into a single global attractor during continuous no-reset lifetimes.
2. **Isolated `Pool_B` Oja + Decorrelating Anti-Hebbian Lateral Plasticity:**
   $$\Delta r_{i,d} = \eta_{\text{oja},B}\, y_i \big(E_{A,d} - y_i\, r_{i,d}\big)$$
   Decoupled from `Pool_A` plasticity so `Oja_OFF` (`eta_oja_b = 0`) cleanly isolates `Pool_B`'s causal contribution to recipient amplification and temporal-transform selectivity.

- **Falsification:** In `so04_fluid_probe`, if selectively silencing the top-responding emergent `Pool_A` assembly for stimulus $k$ produces no greater downstream `Pool_B` deficit than silencing a matched-size off-assembly sham set, then `Pool_A`'s emergent assemblies are merely diagnostic rather than causally functional.

---

## Summary Comparison Matrix (SO-04 Design Targets)

| Family | Primary Failure Mode Targeted | Key Local Variable / Law | Preserves Silent `X->Y->Z`? | Zero `sens_gate`/`sens_ff_inh`? |
|---|---|---|---|---|
| **F1: Dual-Comp + Het** | Self-refractoriness (`br == k_last`) | Dendritic buffer $d_i$ + heterogeneous $\tau_{q,i}$ | Yes ($d_i = 0$ in silence) | Yes |
| **F2: Pred-Mismatch VIP** | Rival preemption (`k_win != br`) & `A6` training collapse | $\mu_i$ gated by $(1-\hat{p}_i)$; suppresses `endo_in` only (never `plastic_in`) | Yes ($\mu_i = 0$ in silence; `X` eligibility preserved) | Yes |
| **F3: WLC Heteroclinic** | Rigid 4-cycle lock-in (`H_shuf`, Track D `fW > fZ`) | Asymmetric `ek==2` ($\rho_{ij} \neq \rho_{ji}$) + iSTDP + saddle noise | Yes (input-redirectable saddles) | Yes |
| **F4: Fluid BCM + Oja** | `Pool_A` percolation & `Pool_B` causal attribution | Sliding $\theta_{M,i}$ + homeostatic scaling + isolated Oja | N/A (Fluid Ecology) | Yes |
