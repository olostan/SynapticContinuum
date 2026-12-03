# EXP-0008 — Primary Literature & Prior-Art Grounding

**Status:** `DESIGN ONLY — NOT RUN`  
**Discipline:** Practical, primary-source-verified grounding (complements [SOURCES.md](../../SOURCES.md) and [RESEARCH_LANDSCAPE.md](../../RESEARCH_LANDSCAPE.md)). Strictly separates **Published Empirical Finding**, **Analogy**, and **Speculation/Framing**, and states concrete limits and counterexamples.

---

## 1. Blaise Agüera y Arcas — *What Is Intelligence?* (MIT Press / Antikythera, 2025)

- **Primary Source:** [https://whatisintelligence.antikythera.org/](https://whatisintelligence.antikythera.org/)
- **Relevant Chapters & Arguments:**
  - *Ch. 1 (Origins)* & *Ch. 2 (Life as Computation):* Abiogenesis, symbiogenesis, artificial life, thermodynamics, dynamic stability, complexification, compression, survival, and latent-variable modeling; frames survival/homeostasis as temporal prediction.
  - *Ch. 3 (Cybernetics):* Negative feedback, teleology, and purposive control loops.
  - *Ch. 4 (Learning):* *Neuromodulators* and *Beyond Reward* — frames neuromodulators as long-timescale hidden-state variables regulating plasticity and behavioral regimes beyond scalar reward.
  - *Ch. 5 (Other Minds), Ch. 8 (Transformers), Ch. 9 (Generality):* Recursive modeling of other predictors, critique of dismissing LLMs as "merely next-word prediction," and streaming continuity.
- **Empirical vs. Framing / Speculation:** Synthesizes BFF/ALife results (§2) and standard neuroscience/ML findings, while equating general intelligence with temporal prediction and framing symbiogenesis as a universal complexification engine are **philosophical framing/speculation**, not a proved autonomous architecture.
- **Relevance & Boundary for EXP-0008:** Motivates multi-dimensional modulation (`SEPRS-core`, `HPF-AE-v3`) and longitudinal developmental trajectories, while EXP-0008 explicitly **rejects** assuming "all computation is prediction" or equating self-replication with cognition.

---

## 2. *Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction* (2024)

- **Primary Source:** Agüera y Arcas, B., Alakuijala, J., Evans, J., Laurie, B., Mordvintsev, A., Niklasson, E., Randazzo, E., & Versari, L. (2024). [arXiv:2406.19108v2](https://arxiv.org/html/2406.19108v2) (v1: 2024-06-27; v2: 2024-08-02).
- **Verified Setup & Quantitative Results (R6-Audited):**
  - **Primary substrate:** **BFF** (extended Brainfuck: 10 commands, shared code/data memory, 2 heads). Pairwise interaction concatenates two 64-byte tapes into 128 bytes, executes up to **8,192 character-read steps** (not necessarily meaningful ops), and splits back into two 64-byte tapes. Default background mutation rate $\approx 0.024\%$ (also tested at $0\%$).
  - **Transition Statistics (Distinct Units Preserved):** Across a **1,000-run distribution**, **~40%** of runs underwent a sharp state transition within **16,000 epochs**, marked by collapse of unique ancestor tokens, jump in operations/interaction, and jump in **high-order entropy** (Shannon entropy minus normalized Kolmogorov complexity approximated via `brotli -q2`). In the **$2^{17} = 131,072$-tape case study**, the first self-replicator appeared around **epoch ~2354/2355**. The book's **~15M interactions** figure is a separate illustrative trajectory example — **do not** conflate these units or treat ~15M as a universal threshold.
  - **Zero-Mutation & Cross-Substrate Results:** Transitions still occur at $0\%$ background mutation via program-to-program interaction and self-modification alone (distinguishing interaction-generated novelty from random mutation). Spontaneous replicators also emerged in restricted **Forth**, **Zilog Z80**, and **Intel 8080** emulators.
  - **Finite Counterexamples & Limits:** Standard **SUBLEQ** showed **no spontaneous replicator emergence** across billions of executed instructions (finite observed result; the longer minimal handcrafted replicator is a *proposed explanation*, not a mathematical impossibility proof — indeed, the paper notes a 25-byte `RSUBLEQ4` replicator and seeded takeover). A high-mutation **error threshold** is a theoretical limit explicitly **not reached** in the reported BFF mutation ablation.
- **Relevance & Boundary for EXP-0008:**
  - *Replicators $\neq$ Cognition:* BFF replicators perform ungrounded syntactic self-copying without sensory-motor coupling, credit assignment, or world grounding; imposed infrastructure includes a fixed Turing-complete ISA, deterministic pairing/split, fixed tape length, and zero energetic cost.
  - *Methodological Inspiration:* Motivates (i) **bounded structural ancestry/lineage tracing** (`MEASUREMENT.md` §1e), (ii) allowing flat early traces to run to predeclared horizon without premature performance gating, and (iii) **right-censored / competing-risk survival reporting** rather than claiming impossibility from finite nulls.

---

## 3. Core Literature Across EXP-0008 Substrate & Control Families

### 3.1 Local Credit Assignment & Online Plasticity
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **e-prop** — Bellec et al. (2020), *Nature Comm.* 11:3625 ([link](https://www.nature.com/articles/s41467-020-17236-y)) | Factorizes recurrent gradients into local eligibility traces + broadcast learning signals. | Precedent for three-factor local credit in `HPF-AE-v3` and `SEPRS-core`. | Truncates non-local RTRL dependencies; degrades vs offline BPTT on very long distractor-heavy horizons. |
| **Predictive Coding (PC)** — Rao & Ballard (1999); Millidge et al. (2021/2022) ([arXiv:2006.04182](https://arxiv.org/abs/2006.04182)) | Hierarchical local error minimization; equivalence to backprop/EP at infinitesimal inference limit. | Foundation for `HPF-AE-v3` exact gradient-flow reference ($\dot{\mathcal{F}} \le 0$). | Slow inner relaxation loops ($K_{\text{int}}$); precision/$dt$ sensitivity; strict gradient flow freezes without asymmetric/stochastic terms. |
| **Equilibrium Propagation (EP)** — Scellier & Bengio (2017) ([link](https://www.frontiersin.org/articles/10.3389/fncom.2017.00024/full)) | Local contrastive update between free and nudged fixed points in energy-based models. | Energy/Lyapunov precedent for local credit. | Assumes fixed-point settling (awkward for nonstationary autonomous trajectories) and symmetric weights unless relaxed. |
| **Fast Weights & Differentiable Plasticity** — Schmidhuber (1992); Miconi et al. (2018; 2020 *Backpropamine*, [arXiv:2002.10585](https://arxiv.org/abs/2002.10585)) | Neuromodulated fast Hebbian weights solve meta-learning and continual adaptation tasks. | Precedent for asymmetric fast-weight relational traces $R_{ij}$ in `HPF-AE-v3`. | Plasticity rules are trained via **outer-loop global BPTT/RL**; does not prove autonomous local meta-learning. |

### 3.2 Neuromodulation & Multi-Timescale Dynamics
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **Marder (2012)**, *Neuron* 76(1):1–11 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/23040882/)) | Neuromodulators dynamically reconfigure circuits on a fixed connectome; parameter degeneracy yields equivalent outputs. | Shows fixed sparse topology can support multiple regimes via modulation. | Biological CPG observation; provides no artificial credit-assignment law. |
| **Doya (2002)**, *Neural Networks* 15:495–506 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/12371507/)) | Maps neuromodulators to RL meta-parameters (DA, 5-HT, NA, ACh). | Taxonomy for multi-dimensional modulation. | Conceptual synthesis; does not prove multi-dimensional superiority over scalar control (tested via `I3_scalar_mod`). |
| **Continuous Thought Machines (CTM)** — Darlow et al. (Sakana AI, 2025), [arXiv:2505.05522](https://arxiv.org/abs/2505.05522) | Neuron-Level Models + population synchrony across internal ticks solve 2D mazes, ImageNet-1K, parity/sorting, and RL. | Modern precedent for neural time and synchrony readout. | Trained with global backprop over finite task-conditioned ticks; NLM overhead; RL parity with LSTM; not asynchronous persistent autonomous dynamics. |

### 3.3 Complex Systems, ALife & Strong Conventional Controls
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **Algorithmic Chemistry & Autocatalytic Sets** — Fontana & Buss (1994, *PNAS*); Kauffman (1986/1993) | $\lambda$-calculus AlChemy and polymer graphs form self-maintaining closed organizations without explicit fitness selection. | Precedent for organizational closure in `C³-local`. | Thermodynamics-free; dilution collapse without compartments; rigid closed sets resist open-ended evolution. |
| **Edge of Chaos Refutation** — Langton (1990); **Mitchell, Hraber, & Crutchfield (1993)**, *Complex Systems* 7:89–130 | Refuted claim that evolved CAs converge to critical $\lambda$; $\lambda$ fails to predict computational capability. | **Guardrail:** Never treat entropy, criticality, or chaos metrics alone as cognitive success. | High activity/complexity is trivial to produce without functional computation (`H_monoculture_or_chaos`). |
| **Minimally Cognitive Behavior (CTRNNs)** — Beer (1996, 2003) & **Copycat / Strange Loops** — Hofstadter & Mitchell (1995); Hofstadter (2007) | Phase-portrait analysis of 3–5 neuron CTRNNs; Copycat stochastic codelets + dynamic temperature. | Dynamical observability standard; precedent for decentralized temperature/salience steering. | Phase portraits do not scale to $N=10^5$; Copycat uses a hand-crafted microdomain; "downward causation" is philosophical framing for macro-attractor feedback. |
| **SSMs (S4 / Mamba)** — Gu et al. (2021); Gu & Dao (2023) & **Modern Hopfield** — Ramsauer et al. (2020) | Linear-time state-space recurrences; exponential-capacity continuous associative memory. | Optional disambiguating controls (`B3_ssm`, `B5_hopfield_dynamic_slot`) on secondary mechanism probes. | Fixed state compression bottleneck (SSM); non-parametric growth & static retrieval (Hopfield). |
| **Active Inference / FEP Critiques** — Friston (2010/2022); **Aguilera et al. (2022)**, *Phys. Life Rev.* 40:24–50 | Proves FEP does not hold for general random dynamical systems without restrictive symmetry and mean-field assumptions. | Prevents claiming free-energy minimization emerges "for free" in arbitrary dynamical substrates. | Narrows FEP to a definitional criterion for specific steady-state systems. |
