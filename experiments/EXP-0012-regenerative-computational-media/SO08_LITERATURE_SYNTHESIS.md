# EXP-0012 SO-08 — Primary Literature & Mathematical Rule-Family Synthesis

- **Author:** `lit-scout` (Primary Literature & Mathematical Rule-Family Scout)
- **Date:** 2026-12-07
- **Scope:** Primary literature synthesis, compact parameterizations ($\theta \in \mathbb{R}^{16}$), outer-loop optimization protocols for our 3-node fleet (M5 Pro MPS/PyTorch + C++, Lenobox 12T CPU, Gamian RTX 4050 CUDA), and literature-grounded failure modes for EXP-0012 SO-08 (*"Grow the rules: developmental optimization, adaptive education and integrated continuum"*).
- **Provenance Boundary:** No frozen SO-01..SO-07 files were modified. Citations strictly separate **Faithful Reproduction**, **Inspired Modification**, and **New Hypothesis** per `AGENTS.md`.

---

## 1. Primary Literature Audit & Exact Mathematical Forms

| Reference | Year | Venue / Identifier | Exact Core Equation / Mechanism | Classification & SO-08 Relevance |
| :--- | :--- | :--- | :--- | :--- |
| **Miconi** (*Learning to acquire novel cognitive tasks with evolution, plasticity and meta-meta-learning*) | 2023 | PMLR v202 ([mlr.press/v202/miconi23a.html](https://proceedings.mlr.press/v202/miconi23a.html), arXiv:2302.07855) | $\tau \dot{\mathbf{x}}(t) = (W + \Pi \odot \mathbf{P}(t))\mathbf{r}(t) - \mathbf{x}(t)$; $\mathbf{P}(t)$ initialized to $0$ per lifetime, updated via $\mathbf{P}(t) \leftarrow \mathbf{P}(t) + \eta \mathbf{R}\mathbf{H}(t)$. | **Inspired Modification:** Outer evolution of innate weights/plasticity coefficients $(W,\Pi)$ and meta-meta-learning of the *plasticity rule* itself, tested on *novel* unseen tasks. |
| **Confavreux et al.** (*A meta-learning approach to (re)discover plasticity rules...*) | 2020 | NeurIPS 2020 ([neurips.cc](https://proceedings.neurips.cc/paper/2020/hash/634c887d39b963d51953f59907d57713-Abstract.html) / bioRxiv) | Truncated Volterra/polynomial basis: $\Delta w_{ij} = \sum_{\alpha,\beta,\delta} A_{\alpha\beta\delta} x_j^\alpha y_i^\beta w_{ij}^\delta$ with $L_1$ sparsity; recovers Oja's rule $\Delta w_{ij} \propto y_i(x_j - y_i w_{ij})$ & iSTDP. | **Faithful Basis / Inspired Mod:** Direct inspiration for our compact polynomial/Volterra local rule basis $\theta$ with $L_1$ parsimony. |
| **Bell, Duffy & Fairhall** (*Discovering plasticity rules that organize and maintain neural circuits*) | 2024 | NeurIPS 2024 / bioRxiv ([PMC11601609](https://pmc.ncbi.nlm.nih.gov/articles/PMC11601609/), doi:10.1101/2024.11.18.623688) | Basis over pre/post activity, weight $w_{ij}$, and **tunable time constants**; discovers temporally asymmetric Oja rule (fast $\sim 1\text{ ms}$ normalization) + homeostatic terms under synaptic turnover. | **Inspired Modification:** Demonstrates necessity of co-evolving *timescale* parameters alongside Hebbian/Oja coefficients for persistent sequence maintenance. |
| **Confavreux et al.** (*Balancing complexity, performance and plausibility to meta learn plasticity rules in RSNNs*) | 2025 | *PLOS Comput. Biol.* ([PMC12021293](https://pmc.ncbi.nlm.nih.gov/articles/PMC12021293/)) | **CMA-ES** over polynomial vs. MLP local rules across E-E, E-I, I-E, I-I synapses in RSNNs. Reveals **rule degeneracy** and covariance structure of $\theta$. | **Methodological Anchor:** Validates CMA-ES for $d \approx 10\text{--}25$ rule parameters; warns single-solution ES misses degenerate rule families. |
| **Miconi et al.** (*Differentiable Plasticity*) | 2018 | ICML 2018 (arXiv:1804.02464) | $W_{ij}(t) = W^s_{ij} + \alpha_{ij} H_{ij}(t)$, $H_{ij}(t) = \eta H_{ij}(t-1) + \text{LocalRule}(y_i, y_j)$. | **Inspired Modification:** Enables gradient-based M5 MPS differentiable surrogate to optimize $\theta$ via truncated BPTT. |
| **Miconi et al.** (*Backpropamine*) | 2019 / 2020 | ICLR 2019 / arXiv:2002.10585 | Two-state retroactive neuromodulation: $E_{ij}(t+1) = (1-\eta)E_{ij}(t) + \eta x_i(t-1)x_j(t)$; $H_{ij}(t+1) = \text{Clip}(H_{ij}(t) + M(t)E_{ij}(t))$. | **Faithful Mechanism:** Directly grounds multi-timescale eligibility $e(t)$ gated by signed/bounded neuromodulator $m(t)$ and weight clipping. |
| **Bellec et al.** (*e-prop*) | 2020 | *Nat. Commun.* 11:3625 (`s41467-020-17236-y`) | $\frac{\partial \mathcal{L}}{\partial w_{ij}} \approx \sum_t L_i(t) e_{ij}(t)$, factorizing global/broadcast learning signal $L_i(t)$ from local synaptic eligibility $e_{ij}(t) = \frac{\partial h_i(t)}{\partial w_{ij}}$. | **Inspired Modification:** Already audited in SO-07; grounds broadcast $m(t)$ × local $e(t)$ credit assignment without global BPTT. |
| **Jaderberg et al.** (*Population Based Training — PBT*) | 2017 | arXiv:1711.09846 | Asynchronous population: *exploit* (copy weights + $\theta$ from top quantile) + *explore* (perturb $\theta \leftarrow \theta \cdot \xi$). | **Inspired Modification (Strict Control):** Useful for slow developmental tuning, *provided* unmodified control siblings are kept to separate identity from state-copying. |
| **Pugh, Soros & Stanley** (*Quality Diversity*) / **MAP-Elites** | 2016 / 2015 | *Front. Robot. AI* (`10.3389/frobt.2016.00040`) / arXiv:1504.04909 | Maintain grid archive indexed by behavioral descriptors $\mathbf{b}(\theta)$; retain highest-quality viable elite per cell. | **New Hypothesis for SO-08:** Constrained QD solves Confavreux (2025) degeneracy & avoids scalar reward hacking by enforcing multi-objective viability floors. |
| **Laje & Buonomano** (*Innate Training*) | 2013 | *Nat. Neurosci.* (`nn.3405`) | Stabilize RNN's own self-generated ("innate") dynamical trajectories rather than forcing arbitrary external targets. | **Inspired Modification:** Grounds endogenous manifold stabilization and homotopy coupling from structured to continuous sensory inputs. |
| **Goaillard & Marder**; **Yang & Prescott** (*Homeostatic regulation, degeneracy & pleiotropy*) | 2021 / 2023 | *Annu. Rev. Neurosci.* / *PLOS Comput. Biol.* ([PMC10272428](https://pmc.ncbi.nlm.nih.gov/articles/PMC10272428/)) | **Degeneracy** (many-to-one) confers robustness; **pleiotropy** (one-to-many) causes single-knob homeostatic fixes to destabilize other properties unless co-regulated. | **Diagnostic Principle:** Explains why tuning one scalar gain/LR breaks `s2_rev` or `quiet` in SO-07; motivates joint optimization of co-regulated $\theta$. |
| **Matiisen et al.** (*Teacher-Student Curriculum Learning — TSCL*) | 2017 / 2020 | *IEEE TNNLS* 2020 (arXiv:1707.00183) | Non-stationary bandit over subtasks $i$ using learning-curve slope $s_i$: Boltzmann $p_i \propto \exp(\beta |s_i|)$ (revisits negative-slope forgotten tasks) or Thompson buffer sampling. | **Inspired Modification:** Candidate adaptive education policy for SO-08 teacher, contrasted against fixed & random schedules. |
| **Kravchenko & Cusack** (*Limitations of automatically generated curricula*) | 2024 | *PLOS ONE* ([PMC11020929](https://pmc.ncbi.nlm.nih.gov/articles/PMC11020929/)) | Real-time progress-slope metrics are **myopic**: early foundational utility is often only visible in hindsight; switching adds interference overhead. | **Critical Falsifier:** Prevents assuming TSCL automatically beats hand-crafted or hindsight-aware curricula; mandates teacher-withdrawn generalization tests. |

---

## 2. Compact Parameterizations Implementable Today (3-Node Fleet)

### 2.1 Shared 16-Parameter Local Plasticity & Modulation Rule Basis ($\theta \in \mathbb{R}^{16}$)

Designed to drop directly into `E3-CompMod` / `C1-v2` / `SO08_EvoContinuum` for synapse $j \to i$ with pre-activity $x_j(t)$, post-activity $y_i(t)$, moving-average rate $\bar{y}_i(t)$, weight $w_{ij}(t)$, fast/slow eligibility traces $e^{(f)}_{ij}, e^{(s)}_{ij}$, dual-timescale modulators $m_{\text{fast}}(t), m_{\text{slow}}(t)$, sensory coherence $\text{coh}(t)$, and prediction error $\text{PE}(t)$:

1. **Eligibility & Modulator Timescales ($\theta_1..\theta_4$):**
   - $e^{(f)}_{ij}(t+1) = (1 - \sigma(\theta_1)) e^{(f)}_{ij}(t) + \sigma(\theta_1)\, x_j(t) y_i(t)$  *(fast trace decay)*
   - $e^{(s)}_{ij}(t+1) = (1 - \sigma(\theta_2)) e^{(s)}_{ij}(t) + \sigma(\theta_2)\, e^{(f)}_{ij}(t)$  *(slow consolidation trace)*
   - $m_{\text{fast}}(t+1) = (1 - \sigma(\theta_3)) m_{\text{fast}}(t) + \sigma(\theta_3)\, u_m(t)$  *(sensory/surprise modulator)*
   - $m_{\text{slow}}(t+1) = (1 - \sigma(\theta_4)) m_{\text{slow}}(t) + \sigma(\theta_4)\, \langle \text{P}_{\text{ctx}}, y_i \rangle$  *(contextual receptor modulator)*

2. **Local Volterra / Hebbian + Oja + Covariance Terms ($\theta_5..\theta_8$):**
   $$\Delta w^{\text{loc}}_{ij} = \theta_5\, \max(0, x_j - \theta_6)(y_i - \bar{y}_i) + \theta_7\, x_j y_i - \theta_8\, y_i^2 w_{ij}$$
   *(where $\theta_5$: covariance/BCM-like plasticity, $\theta_6$: pre-quiet threshold, $\theta_7$: pure Hebbian, $\theta_8$: Oja multiplicative normalization preventing runaway weights).*

3. **Modulated Eligibility & Reconsolidation / Reversal Gating ($\theta_9..\theta_{11}$):**
   $$\Delta w^{\text{mod}}_{ij} = \theta_9\, m_{\text{fast}}(t)\, e^{(f)}_{ij}(t) + \theta_{10}\, m_{\text{slow}}(t)\, e^{(s)}_{ij}(t) - \theta_{11}\, \text{PE}(t)\,\mathbb{I}[\text{coh}(t) > 0.35]\, \max(0, e^{(f)}_{ij}(t) - 0.14)\, w_{ij}$$
   *(directly unifies Backpropamine/e-prop eligibility gating with `C1-v2`'s PE-mismatch reconsolidation for regime-shift revision `s2_rev > 0`).*

4. **Homeostasis, Weight Decay, Context & `Pool_G` ($\theta_{12}..\theta_{16}$):**
   - $\Delta w^{\text{homeo}}_{ij} = \theta_{12}\,(r^* - \bar{y}_i)\, w_{ij} - \theta_{13}\, w_{ij}$  *(homeostatic scaling toward target rate $r^*$ + linear decay; $r^*$ can be fixed e.g. $0.08$ or $\theta_{12}$ co-regulated)*
   - $\theta_{14}$: $\eta_p$ Sanger-Oja context projection learning rate (`P_ctx` update)
   - $\theta_{15}$: Receptor gain scale $\text{clip}(\exp(\theta_{15} \cdot \text{dot}_p), 0.05, 3.0)$
   - $\theta_{16}$: `Pool_G` habituation / dishabituation coupling rate (governing autonomous entry/exit of silence)
   - **Hard local safety:** $w_{ij}(t+1) = \text{clip}(w_{ij}(t) + \Delta w^{\text{loc}}_{ij} + \Delta w^{\text{mod}}_{ij} + \Delta w^{\text{homeo}}_{ij},\, 0,\, w_{\max})$ (or $[-w_{\max}, w_{\max}]$ for signed weights).

### 2.2 Three Fleet-Ready Outer-Loop Optimization Methods

1. **(a) Differentiable Surrogate (Backpropamine / TBPTT) on M5 Pro PyTorch/MPS $\to$ C++ Transfer:**
   - **Setup:** Build a compact differentiable PyTorch/MPS continuum ($N = 256\text{--}1024$) implementing the exact $\theta \in \mathbb{R}^{16}$ update above.
   - **Optimization:** Unroll lifetimes with truncated BPTT ($K = 32\text{--}64$ steps), optimizing $\theta$ via AdamW ($\text{lr}=10^{-3}$) on a composite loss:
     $$\mathcal{L}(\theta) = \mathcal{L}_{\text{2hop}} + \lambda_{\text{rev}}\mathcal{L}_{\text{rev}} + \lambda_{\text{quiet}}\mathcal{L}_{\text{quiet}} + \lambda_1 \|\theta\|_1$$
   - **Transfer:** Export $\theta^*$ to C++ `SO08_EvoContinuum` ($4\text{k}\text{--}16\text{k}$) and evaluate **zero-gradient** on fresh prospective holdout roots (`108001..108008`).

2. **(b) Black-Box Evolution Strategies on C++ Continuum (Lenobox 12T CPU / Gamian RTX 4050 CUDA):**
   - **CMA-ES / Sep-CMA-ES** (Confavreux 2025): Ideal for $d = 16$ parameters; default population $\lambda = 4 + \lfloor 3 \ln 16 \rfloor = 12$ candidates/gen across 12 CPU threads on Lenobox. Covariance matrix $\mathbf{C} \in \mathbb{R}^{16 \times 16}$ explicitly captures **pleiotropic parameter couplings** (Goaillard & Marder 2021).
   - **Antithetic OpenAI-ES** (Salimans et al. 2017): Sample $\epsilon_k \sim \mathcal{N}(0, I)$, evaluate $\theta \pm \sigma \epsilon_k$ ($\sigma=0.05$, $N_{\text{pairs}}=8\text{--}12$), rank-normalize fitness, update $\theta$ with Adam.
   - **SPSA** (Spall 1992): 2 evaluations per step ($\theta \pm c_k \Delta_k$ with Rademacher $\Delta_k \in \{\pm 1\}^{16}$) — best when evaluating very long persistent checkpointed lineages where $\lambda=12$ is too costly.

3. **(c) Constrained Quality-Diversity (MAP-Elites) & Controlled PBT:**
   - **Constrained MAP-Elites** (Pugh et al. 2016): Replace scalar reward with **hard viability floors** (e.g., `quiet >= 0.75`, `s2_rev > 0.0`, `s2_a2c2 >= 0.25`, `finite == True`) and archive elites across a $4 \times 4$ behavioral grid $\mathbf{b}(\theta) = (\text{transplant\_flip},\, \text{active\_sparsity})$ or $(\text{quiet\_rate},\, \text{rev\_score})$. Directly resolves Confavreux (2025) degeneracy without scalar reward hacking.
   - **PBT with Unmodified Control Siblings** (Jaderberg et al. 2017): Whenever a lineage forks/copies state+$\theta$ from a top-performing peer, retain an **unmodified control sibling** forked from the same pre-intervention checkpoint so PBT state-copying is never conflated with continuous individual identity.

---

## 3. Known Pitfalls & Failure Modes to Guard Against

1. **Runaway Weights & Homeostatic Instability** (Confavreux 2020; Bell 2024; Yang & Prescott 2023): Positive Hebbian feedback without Oja normalization ($\theta_8$) or homeostatic target ($\theta_{12}$) explodes weights; conversely, pleiotropic coupling means raising $\theta_{12}$ to fix firing rate can crush `cutB` or `s2_rev`. *Guard:* Enforce hard weight clipping + joint multi-objective viability floors.
2. **Modulation Collapse & Trivial Quietness** (Miconi 2019/2023; SO-07 `E3-ModContinuum`): $m(t) \to 0$ (plasticity freezes) or $m(t)$ saturates, or scalar fitness rewards suppressing all activity (`quiet=1.0`, `cutB=0`). *Guard:* Log `var(m_fast)`, `var(m_slow)`, and `active_fraction` per phase; require `cutB > 0` and `quiet >= 0.75` simultaneously.
3. **Overfitting $\theta$ to Training Roots / Task IDs** (Miconi 2023; Confavreux 2025): $\theta^*$ memorizes specific seed dynamics or task sequences. *Guard:* Evaluate frozen $\theta^*$ on fresh `108001..108008` holdout roots and unseen experience families.
4. **Degeneracy Blind Spot of Local ES** (Confavreux 2025; Goaillard & Marder 2021): CMA-ES returns one solution, hiding whether nearby rules fail under perturbation. *Guard:* Use constrained MAP-Elites to map multiple viable rule basins and test perturbation resilience.
5. **Curriculum Progress-Slope Myopia** (Kravchenko & Cusack 2024; Matiisen 2020): Noisy short-window progress slopes in TSCL cause task-switching thrashing and under-select foundational experiences whose payoff only appears in hindsight. *Guard:* Smooth progress windows, compare TSCL against fixed/random curricula, and test **teacher-withdrawn** generalization to new experience families.
6. **TBPTT Horizon Bias in Backpropamine Surrogates** (Bellec 2020; Miconi 2019): Short TBPTT windows ($K=32\text{--}64$) under-credit slow consolidation/reconsolidation ($>200$ steps). *Guard:* Use M5 MPS TBPTT only as a warm-start/proposal generator, then validate and refine with C++ CMA-ES / MAP-Elites over full lifetimes.
