# EXP-0012 SO-03 — Literature Synthesis & Provenance (`lit-scout`, Phase 0)

Retrieved during Phase 0 (`2026-12-06T00:07-08:00`) to ground SO-03's competing local mechanism families. Every entry distinguishes published prior art from our adapted SO-03 computational implementations and records known failure modes.

---

## Challenge 1: Endogenous Persistence vs. Arbitrary-Phase Responsiveness & Limit-Cycle Escape

### 1. Tsodyks-Markram Short-Term Plasticity (STD + STF) & Synaptic Latching
- **Primary Citations:**
  - Mongillo, G., Barak, O., & Tsodyks, M. (2008). *Synaptic Theory of Working Memory*. **Science**, 319(5869), 1543–1546.
  - Treves, A., Russo, E., & Kropff, E. (latching dynamics with short-term synaptic depression and neuronal adaptation in Potts/attractor networks).
- **Published Mechanism:** Per-synapse available resource $x \in [0,1]$ (depression, $\tau_D \sim 200\text{ ms}$) and release utilization $u \in [0,1]$ (facilitation, $\tau_F \sim 1000\text{--}1500\text{ ms}$):
  $$\frac{dx}{dt} = \frac{1-x}{\tau_D} - u x \sum_k \delta(t-t_k), \qquad \frac{du}{dt} = \frac{U-u}{\tau_F} + U(1-u)\sum_k \delta(t-t_k), \qquad J_{\text{eff}} = J \cdot u(t^-) \cdot x(t^-)$$
- **SO-03 Adoption & Evidence:** Adapted into `e_slow`-gated local short-term depression `x_stp[e]` (`SO03_P1_ModSTP`) and reserve-pool/RRP two-pool STP (`SO03_P3_TwoPoolGen`). Confirmed strong partial responsiveness gain at `65k`/`256k` without `sens_gate` and `23×` `H_shuf` directional-bias reduction, while reproducing the predicted **attractor/replay suppression failure mode** (depleting `x_stp` suppressed G4 offline transitive consolidation in `P1`).

### 2. Winnerless Competition (WLC) & Stable Heteroclinic Channels (SHC)
- **Primary Citations:**
  - Rabinovich, M. I., Huerta, R., Varona, P., & Afraimovich, V. S. (2008). *Transient Cognitive Dynamics, Metastability, and Decision Making*. **PLoS Comput. Biol.**, 4(5): e1000072 (`https://doi.org/10.1371/journal.pcbi.1000072`).
  - Afraimovich, V. S., Zhigulin, V. P., & Rabinovich, M. I. (2004). *On the origin of reproducible sequential activity in neural circuits*. **Chaos** / **IJBC**.
- **Published Mechanism:** Generalized Lotka-Volterra dynamics $\dot{x}_i = x_i(r_i - \sum_j a_{ij} x_j)$ with asymmetric inhibition forming a heteroclinic contour of saddles where dwell times scale logarithmically with perturbation and trajectories remain input-redirectable at saddles rather than phase-locked.
- **SO-03 Status:** Used as theoretical lens distinguishing redirectable metastable trajectories from M5's rigid phase-locked limit cycles; explicit asymmetric inhibitory GLV law left as an untested candidate for successor campaigns.

### 3. Spike-Frequency Adaptation (SFA) + Predictive/Compartmental Disinhibition (VIP–SST–PV)
- **Primary Citations:**
  - Hertäg, L., & Sprekeler, H. (2020). *Learning prediction error neurons in a canonical interneuron circuit*. **eLife**, 9: e57541.
  - Letzkus, J. J., Wolff, S. B., & Lüthi, A. (2015). *Disinhibition, a circuit mechanism for associative learning and memory*. **Neuron**, 88(2), 264–276.
- **Published Mechanism:** Coupled excitatory rate $r_E$, slow adaptation $a_i$, and canonical disinhibitory interneuron motif ($\text{VIP} \dashv \text{SST} \dashv \text{PC}_{\text{dendrite}}$, $\text{PV} \dashv \text{PC}_{\text{soma}}$) allowing mismatch-driven local dendritic disinhibition without globally erasing somatic/recurrent state elsewhere.
- **SO-03 Adoption & Evidence:** Adapted into `SO03_A6_VIPDisinh` (`src/so03_a6_vip.hpp`, Phase 6A discovery). Eliminated `H_shuf` lock-in (`|D|=0.037`) and achieved `T5_S2=-0.986` in discovery, **but** revealed an honest training-interference failure mode: `v_vip` fired during G4 `X->Y` sensory cues and suppressed `X`, dropping `S_InUA` from `+0.554` to `+0.078`.

---

## Challenge 2: Multidimensional Local Modulation & Fluid Self-Organizing Assemblies

### 4. Orchestrated Multi-Timescale Plasticity (Triplet STDP + Rapid Heterosynaptic + Homeostatic Scaling)
- **Primary Citations:**
  - Litwin-Kumar, A., & Doiron, B. (2014). *Formation and maintenance of neuronal assemblies through synaptic plasticity*. **Nature Communications**, 5: 5319 (`https://doi.org/10.1038/ncomms6319`).
  - Litwin-Kumar, A., & Doiron, B. (2012). *Slow dynamics and high variability in balanced cortical networks with clustered connections*. **Nature Neuroscience**, 15(11), 1498–1505.
  - Zenke, F., Agnes, E. J., & Gerstner, W. (2015). *Diverse synaptic plasticity mechanisms orchestrated to form and retrieve memories in spiking neural networks*. **Nature Communications**, 6: 6922 (`https://www.nature.com/articles/ncomms7922`).
- **Published Mechanism:** Four-timescale weight evolution combining Hebbian learning, rapid non-Hebbian heterosynaptic LTD, homeostatic scaling, and slow consolidation.
- **SO-03 Adoption & Evidence:** Motivated Family B / `AB_Hybrid` (revisiting SO-02's failed unnormalized `M4` with joint postsynaptic L1 homeostatic normalization, fixing saturation and reaching `19.6×–42.5×` `w_xz/w_xw` in discovery) and Family C4 (testing subthreshold BG + clustered WTA in unpartitioned `Pool_A`, which mapped a sharp first-order percolation bifurcation at `endo_bg_gain = 0.34`).

### 5. Diffusive Volume Transmission / Local Neuromodulatory Vector Fields (GasNets)
- **Primary Citations:**
  - Husbands, P., Smith, T., Jakobi, N., & O'Shea, M. (1998). *Better Living Through Chemistry: Evolving GasNets for Robot Control*. **Connection Science**, 10(3–4), 185–210 (`https://doi.org/10.1080/095400998116404`).
  - Philippides, A., Husbands, P., & O'Shea, M. (1998). *Four-Dimensional Neuronal Signaling by Nitric Oxide: A Computational Analysis*. **ICANN 98**.
- **Published Mechanism:** Non-wired spatio-temporal diffusive fields $G_g(j,t) = \sum_i C_i(d_{ij}, t)$ modulating local transfer gain $k_i^t$ asynchronously across overlapping populations without all-to-all synaptic wiring.
- **SO-03 Status:** Motivated local lateral novelty broadcast `nu_nbr[i]` over `ek==2` edges (`Family A`) and spatial 2D torus locality (`C5_SpatialSheet`); true multi-channel diffusive volume transmission remains an open successor seed.

### 6. Fluid Assemblies & Temperature-Modulated Slipnet (Copycat / Careenium–Simmballs)
- **Primary Citations:**
  - Hofstadter, D. R., & Mitchell, M. (1994). *The Copycat Project: A Model of Mental Fluidity and Analogy-Making*.
  - Hofstadter, D. R. (2007). *I Am a Strange Loop* (Careenium / Simmballs thought experiment).
- **Published Mechanism:** Overlapping probabilistic clusters ("simmballs") with closed-loop temperature coupling exploration vs. exploitation to local structural coherence.
- **SO-03 Adoption & Evidence:** Motivated `Family C` (`C1..C5` + `Track C-Hybrid`, eliminating fixed `A0..A3`/`B0..B3` module IDs and hardcoded `kCos4`/`b_base_ang` carrier angles in favor of random 4D `c_j` emission and local Oja `r_i` reception). Demonstrated overlapping stimulus responses (`Jaccard=0.255`) and recipient amplification (`4.15×`), while highlighting that true freely migrating/dissolving functional regions remain an open research frontier.
