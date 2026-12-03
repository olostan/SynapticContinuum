# EXP-0008 — Primary Literature & Prior-Art Grounding

**Status:** `DESIGN ONLY — NOT RUN`  
**Discipline:** Practical, primary-source-verified grounding (complements, without duplicating, [SOURCES.md](../../SOURCES.md) and [RESEARCH_LANDSCAPE.md](../../RESEARCH_LANDSCAPE.md)). Every entry strictly separates **Published Empirical Finding**, **Analogy**, and **Speculation/Framing**, and states concrete limits and counterexamples.

---

## 1. Blaise Agüera y Arcas — *What Is Intelligence?* (MIT Press / Antikythera, 2025)

- **Primary Source:** [https://whatisintelligence.antikythera.org/](https://whatisintelligence.antikythera.org/)
- **Key Relevant Chapters & Arguments:**
  - *Ch. 1 (Origins)* & *Ch. 2 (Life as Computation):* Abiogenesis, symbiogenesis, artificial life, thermodynamics, dynamic stability, complexification, compression, survival, and latent-variable modeling. Frames biological survival and homeostasis as temporal prediction of environmental interaction.
  - *Ch. 3 (Cybernetics):* Negative feedback, teleology, and purposive control loops.
  - *Ch. 4 (Learning):* *Neuromodulators* and *Beyond Reward* — frames neuromodulators (e.g., dopamine, serotonin) as long-timescale hidden-state variables regulating plasticity and behavioral regimes beyond a single scalar reward.
  - *Ch. 5 (Other Minds), Ch. 8 (Transformers), Ch. 9 (Generality):* Recursive modeling of other predictors, critique of dismissing LLMs as "merely next-word prediction," and streaming continuity.
- **Empirical vs. Framing / Speculation:**
  - *Published Empirical:* Synthesizes BFF/ALife experiments (§2 below) and established neuroscience/ML findings.
  - *Framing / Speculation:* Equating general intelligence with temporal prediction, treating symbiogenesis as a universal computational complexification mechanism, and analogizing LLM streaming/in-context behavior to biological minds. The book does **not** prove a new general learning algorithm or autonomous cognitive architecture.
- **Relevance & Boundary for EXP-0008:** Directly motivates multi-dimensional, multi-timescale modulation (`HPF-AE-v2`, `SEPRS-v2`) and persistent temporal dynamics, while EXP-0008 explicitly **rejects** treating "all computation is prediction" as an axiom ([SPEC.md](SPEC.md) §2).

---

## 2. *Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction* (2024)

- **Primary Source:** Agüera y Arcas, B., Alakuijala, J., Evans, J., Laurie, B., Mordvintsev, A., Niklasson, E., Randazzo, E., & Versari, L. (2024). [arXiv:2406.19108](https://arxiv.org/abs/2406.19108) (v1: 2024-06-27; v2: 2024-08-02).
- **Verified Experimental Setup (Imposed Infrastructure):**
  - **Primary substrate:** **BFF** (extended Brainfuck: 10 commands, shared code/data memory, 2 heads).
  - **Soup & Interaction Rule:** $2^{17} = 131,072$ random 64-byte programs (plus 65,536-byte long-tape variants). Pairwise interaction: randomly pair two 64-byte tapes $\to$ concatenate to 128 bytes $\to$ execute up to **8,192 steps** $\to$ split back into two 64-byte tapes. Default background mutation rate $\approx 0.024\%$ (also tested at $0\%$).
- **Verified Quantitative Findings:**
  - **Transition Rate & Signature:** **~40%** of independent BFF runs undergo a sharp state transition within **16,000 epochs** (~15M interactions in illustrative standard runs), marked by collapse of unique ancestor tokens, a spike in operations/interaction, and a jump in **high-order entropy** (Shannon entropy minus normalized Kolmogorov complexity approximated via `brotli -q2`).
  - **Zero-Mutation Ablation:** Transitions still occur at $0\%$ background mutation via program-to-program self-modification alone.
  - **Cross-Substrate Generality & Counterexamples:** Spontaneous replicators also emerged in restricted **Forth**, **Zilog Z80**, and **Intel 8080** emulators. Crucially, **SUBLEQ** (a Turing-complete one-instruction-set computer) **failed** to produce spontaneous replicators from random noise because its minimal replicator requires ~60+ bytes (combinatorially unreachable by random nucleation). High mutation rates cross the **error threshold** and collapse replicator populations.
- **Why BFF Replicators $\neq$ Cognition & Why ~15M Is Not Universal:**
  - *Replicators $\neq$ Cognition:* BFF replicators perform ungrounded syntactic self-copying; they have no sensory-motor coupling, no world model, no credit assignment, and no functional adaptation.
  - *Imposed Rules:* Fixed Turing-complete ISA/interpreter, deterministic pairing/concatenation/split, 8,192-step execution cap, fixed tape length, and zero energetic cost.
  - *~15M Is Substrate-Specific:* Waiting-time distributions depend strongly on soup size, tape length, and short-replicator combinatoric density (proven by SUBLEQ's failure). EXP-0008 therefore uses **right-censored survival analysis** across substrate-calibrated ladders ([SCALE_AND_TIME.md](SCALE_AND_TIME.md)), never a magic 15M target.

---

## 3. Core Literature Across EXP-0008 Substrate & Control Families

### 3.1 Local Credit Assignment & Online Plasticity
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **e-prop** — Bellec et al. (2020), *Nature Comm.* 11:3625 ([link](https://www.nature.com/articles/s41467-020-17236-y)) | Factorizes recurrent gradients into local synaptic eligibility traces $e_{ij,t}$ + broadcast learning signals; approaches BPTT on several temporal/RL benchmarks. | Direct precedent for three-factor local credit in `HPF-AE-v2` and `SEPRS-v2`. | Truncates non-local RTRL dependencies; degrades vs full offline BPTT on very long, distractor-heavy credit horizons. |
| **Predictive Coding (PC)** — Rao & Ballard (1999), *Nature Neurosci.*; Millidge et al. (2021/2022) ([arXiv:2006.04182](https://arxiv.org/abs/2006.04182)) | Hierarchical local error minimization; Millidge et al. prove equivalence to backprop/EP at the infinitesimal inference limit. | Mathematical foundation for `HPF-AE-v2` local relaxation and error variables. | Slow inner relaxation loops ($K_{\text{int}}$); severe precision/$dt$ sensitivity; bias-vs-SNR trade-off; scaling to deep temporal credit remains hard. |
| **Equilibrium Propagation (EP)** — Scellier & Bengio (2017), *Front. Comput. Neurosci.* ([link](https://www.frontiersin.org/articles/10.3389/fncom.2017.00024/full)) | Local contrastive update between free and nudged fixed points in energy-based models. | Energy/Lyapunov precedent for local credit without backward tapes. | Requires fixed-point settling (awkward for non-stationary autonomous trajectories) and symmetric weights unless relaxed. |
| **Fast Weights & Differentiable Plasticity** — Schmidhuber (1992); Miconi et al. (2018; 2020 *Backpropamine*, [arXiv:2002.10585](https://arxiv.org/abs/2002.10585)) | Neuromodulated fast Hebbian weights solve meta-learning and continual adaptation tasks. | Precedent for asymmetric fast-weight relational traces $R_{ij}$ in `HPF-AE-v2`. | **Critical limit:** Plasticity rules are trained via **outer-loop global BPTT/RL**; does not prove autonomous local meta-learning. |

### 3.2 Neuromodulation & Multi-Timescale Dynamics
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **Marder (2012)**, *Neuron* 76(1):1–11 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/23040882/)) | Neuromodulators dynamically reconfigure functional circuits on a fixed biological connectome; parameter degeneracy yields multiple equivalent solutions. | Demonstrates fixed sparse topology can support multiple regimes via modulation. | Biological CPG observation; provides no artificial credit-assignment or representation-learning law. |
| **Doya (2002)**, *Neural Networks* 15:495–506 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/12371507/)) | Maps neuromodulators to RL meta-parameters (DA=RPE, 5-HT=timescale/discount, NA=gain/exploration, ACh=learning rate). | Principled taxonomy for multi-dimensional modulation (`HPF-AE-v2`, `SEPRS-v2`). | Conceptual synthesis; does not prove multi-dimensional superiority over scalar control in compact worlds (tested via `I3_scalar_mod`). |
| **Continuous Thought Machines (CTM)** — Darlow et al. (Sakana AI, 2025), [arXiv:2505.05522](https://arxiv.org/abs/2505.05522) | Neuron-Level Models (private activation histories) + synchrony readout across internal ticks solve 2D mazes, ImageNet-1K, parity/sorting, and RL. | Closest modern precedent for neural time and synchrony-based computation. | Trained with global backprop over finite task-conditioned ticks; NLM parameter overhead; RL parity with LSTM; **not** asynchronous persistent autonomous dynamics. |

### 3.3 Complex Systems, ALife & Emergent Computation
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **Algorithmic Chemistry & Autocatalytic Sets** — Fontana & Buss (1994, *PNAS*); Kauffman (1986/1993) | $\lambda$-calculus AlChemy and polymer graphs form self-maintaining closed organizations without explicit fitness selection. | Precedent for organizational closure in `C³`. | Thermodynamics-free; dilution collapse without spatial compartments; rigid closed sets resist open-ended evolution. |
| **Edge of Chaos Refutation** — Langton (1990); **Mitchell, Hraber, & Crutchfield (1993)**, *Complex Systems* 7:89–130 | Mitchell et al. **refuted** the claim that evolved cellular automata converge to critical $\lambda$; $\lambda$ fails to predict computational capability. | **Direct guardrail:** EXP-0008 never treats entropy, criticality, or chaos metrics as success criteria. | High activity/complexity is easy to produce without any functional computation (`H_oscillation_chaos`). |
| **Minimally Cognitive Behavior (CTRNNs)** — Beer (1996, 2003, *Adap. Behav.*) | Evolved 3–5 neuron CTRNNs exhibit active categorical perception, completely analyzed via phase portraits and bifurcations. | Gold standard for Track A dynamical-systems mechanistic observability. | Phase-portrait tractability collapses at large $N$; evolutionary search can exploit simulator quirks. |
| **Copycat & Strange Loops** — Hofstadter & Mitchell (1995); Hofstadter (2007, *I Am a Strange Loop*) | Copycat solves letter-string analogies via stochastic codelets, slipnet, and dynamic temperature; *Strange Loop* frames selfhood as self-referential macro-attractors. | Precedent for temperature/salience steering (`C³`) and cross-level feedback analysis. | Copycat relies on a hand-crafted microdomain; "downward causation" in *Strange Loop* is philosophical framing for **ordinary macro-attractor feedback**, not a new physical law. |

### 3.4 Strong Conventional Controls & Theoretical Boundaries
| Primary Source | Demonstrated Finding | Relevance to EXP-0008 | Concrete Limits / Counterexamples |
|---|---|---|---|
| **SSMs (S4 / Mamba)** — Gu et al. (2021, [arXiv:2111.00396](https://arxiv.org/abs/2111.00396)); Gu & Dao (2023, [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)) | Continuous-time / input-selective state-space recurrences with linear-time sequence scaling. | Mandatory compute-matched baseline (`B3_ssm_or_gru_online`). | Fixed hidden state $h(t) \in \mathbb{R}^N$ creates a compression bottleneck; no autonomous idle plasticity. |
| **Modern Hopfield Networks** — Ramsauer et al. (2020, [arXiv:2008.02217](https://arxiv.org/abs/2008.02217)) | Continuous associative memory with exponential capacity $e^{O(N)}$ and 1-step retrieval, equivalent to attention. | Mandatory dynamic-slot / associative control (`B5_hopfield_dynamic_slot`). | Non-parametric storage grows with items; static retrieval rather than online developmental dynamics. |
| **Active Inference / FEP Critiques** — Friston (2010/2022); **Biehl et al. (2021)**; **Aguilera, Millidge, Tschantz, & Buckley (2022)**, *Phys. Life Rev.* 40:24–50 | Aguilera et al. prove FEP does **not** hold for general random dynamical systems (requires restrictive solenoidal-flow / perception-action symmetry and mean-field assumptions). | Prevents claiming variational free-energy minimization emerges "for free" in arbitrary dynamical substrates. | Narrows FEP to a definitional criterion for specific steady-state systems, not a universal law of emergence. |
