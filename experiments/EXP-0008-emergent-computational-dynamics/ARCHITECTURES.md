# EXP-0008 — First-Principles Substrate Alternatives, Comparison & Dissent

**Status:** `DESIGN ONLY — NOT RUN`  
**Origin:** Three genuinely independent `/swarm` researchers derived Families A, B, and C without anchoring on the PI's illustrative equations (`dx/dt = F[x,r,g,o;p]`), followed by a blinded adversarial critic. All defects caught during blinded review are preserved transparently alongside pre-execution mathematical repairs (`-v2`).

---

## 1. Family A — `SEPRS-v2`: Sparse Excitable Phase-Coupled Relational Substrate

*(Minimal adaptive interaction substrate: no global backprop, no predefined entity slots, true event-driven quiescence.)*

### 1.1 Core Causal Organization
An asynchronous, event-driven excitable directed graph $G=(V,E)$ ($|V|=N$, sparse $|E|=kN$, $k \ll N$; 80% excitatory $\sigma_i=+1$, 20% inhibitory $\sigma_i=-1$). External observations $o(t)$ and internal delayed events $e=(u \to v, t_{\text{arr}}, \hat{\mathbf{z}}_u)$ share a **single continuous-time priority queue** $Q$ ordered by $(t_{\text{arr}}, \text{seq\_id})$. Units compute only upon event arrival; during silence, state decays analytically at **$O(0)$ compute**.

### 1.2 State Variables & Equations
- **Fast Activity (unit $i$):** excitation $a_i \in [0,1]$, refractory fatigue $f_i \in [0,1]$, and $K_\phi$-band phase-binding phasor $\mathbf{z}_i \in (\mathbb{R}^2)^{K_\phi}$ with $\|\mathbf{z}_{i,b}\| \le 1$ ($K_\phi=1$ minimal; $K_\phi=4$ multi-band repair for simultaneous relations).
- **Residual Traces:** multi-timescale unit eligibility $\mathbf{r}_i \in [0,1]^3$ ($\tau_{r,1} < \tau_{r,2} < \tau_{r,3}$); edge coincidence eligibility $c_{ij} \in [0,1]$ and relative-phase trace $\mathbf{q}_{ij} \in (\mathbb{R}^2)^{K_\phi}$.
- **Durable Structure:** synaptic weight $w_{ij} \in [0, w_{\max}]$, learned directional phase-shift $\mathbf{d}_{ij} \in (\mathbb{S}^1)^{K_\phi}$, metaplastic stiffness $\kappa_{ij} \in [0,1]$, homeostatic threshold $\theta_i^0$, fixed conduction delay $\tau_{ij} \ge d_{\min} > 0$, and local firing-rate expectation $\bar{a}_i \in [0,1]$.
- **Modulation ($\mathbf{u}(t) \in [0,1]^3$ minimal orthogonalized basis, or $[0,1]^5$ full):**
  - *Blinded-critic repair:* Original 5D $\mathbf{u}=(u_{\text{gain}}, u_{\text{tau}}, u_{\text{inh}}, u_{\text{cad}}, u_{\text{plast}})$ had collinearity across $(u_{\text{gain}}, u_{\text{inh}}, u_{\text{cad}})$. `SEPRS-v2` tests a **minimal orthogonal 3D core** $(u_{\text{excite}}, u_{\text{tau}}, u_{\text{plast}})$ alongside the 5D variant and a **rank-1 scalar** control.

**Event-Arrival Update at unit $j$ at time $t$ ($\Delta t = t - t_j^{\text{last}}$):**
1. *Analytical decay:*
   $$a_j \leftarrow a_j e^{-\Delta t / \tau_a(u_{\text{tau}})}, \quad f_j \leftarrow f_j e^{-\Delta t / \tau_f}, \quad r_{j,k} \leftarrow r_{j,k} e^{-\Delta t / (\tau_{r,k}\gamma_\tau(u_{\text{tau}}))}, \quad \mathbf{z}_{j,b} \leftarrow R(\omega_b \Delta t)\mathbf{z}_{j,b} e^{-\Delta t/\tau_z}$$
2. *Phase-coherent integration:*
   $$\chi_{ij}(t) = \frac{1}{K_\phi}\sum_{b=1}^{K_\phi}\frac{1}{2}\Big(1 + \langle \text{norm}(\mathbf{z}_{j,b}),\, R(\delta_{ij,b})\hat{\mathbf{z}}_{i,b}\rangle\Big) \in [0,1]$$
   $$\Delta a_j = \sigma_i g_i(\mathbf{u}) w_{ij} \chi_{ij}(t)(1 - f_j), \qquad a_j \leftarrow \text{clip}(a_j + \Delta a_j + I_j^{\text{ext}}(t), 0, 1)$$
   Phasor update preserves amplitude weighting (*blinded-critic repair*): $\mathbf{z}_{j,b} \leftarrow \text{clip\_norm}\big(\mathbf{z}_{j,b} + |\Delta a_j| R(\delta_{ij,b})\hat{\mathbf{z}}_{i,b},\, 1\big)$.
3. *Firing & enqueueing:* If $a_j \ge \theta_j(\mathbf{u}) + \alpha_f f_j$, fire: increment $f_j$, update $r_{j,k}$, reset $a_j \leftarrow \lambda_{\text{reset}} a_j$, and enqueue $(j \to m, t + \tau_{jm}, \mathbf{z}_j)$ for $m \in \mathcal{N}_{\text{out}}(j)$ (capped by global rate budget $B_{\max}$).
4. *Local three-factor plasticity (closed definition — blinded-critic repair):*
   - Eligibility: $c_{ij} \leftarrow \text{clip}(c_{ij} + \eta_c \max_k r_{i,k}(t) a_j(t), 0, 1)$.
   - **Explicit local mismatch $s_j^{\text{eff}}$:** On sensory/outcome ports $j \in V_{\text{in}}$, $s_j^{\text{eff}} = \text{clip}(I_j^{\text{ext}}(t) - \bar{a}_j^{\text{pred}}(t), -1, 1)$ where $\bar{a}_j^{\text{pred}}$ is the unit's pre-arrival recurrent drive; on internal units $j \notin V_{\text{in}}$, $s_j^{\text{eff}}$ is a locally diffused mismatch trace $\tilde{s}_j$ propagating over sparse feedback edges (strictly zero during ungrounded endogenous silence).
   - Weight & phase update:
     $$\Delta w_{ij} = \eta_w u_{\text{plast}}(1-\kappa_{ij})\big[s_j^{\text{eff}} c_{ij} - \gamma_{\text{decay}} w_{ij}\big], \qquad \sum_{i:\sigma_i=+1} w_{ij} \le W_{\max}$$
     $$\mathbf{d}_{ij,b} \leftarrow \text{norm}\big(\mathbf{d}_{ij,b} + \eta_\delta u_{\text{plast}} c_{ij} \mathbf{q}_{ij,b}\big)$$
5. *Modulation evolution & explicit $\mathbf{W}_u$ rule (blinded-critic repair):*
   $$\tau_u \frac{d\mathbf{u}}{dt} = -(\mathbf{u} - \mathbf{u}_{\text{base}}) + \sigma_{\text{mod}}\big(\mathbf{M}_{\text{sens}}\mathbf{s}_{\text{nov}} + \mathbf{M}_{\text{err}}\bar{s} + \mathbf{W}_u \mathbf{a}_{\text{pool}}\big)$$
   $\mathbf{W}_u$ is updated via bounded local correlation $\Delta \mathbf{W}_u = \eta_u (\bar{s}_{\text{post}} - \bar{s}_{\text{pre}}) \mathbf{e}_{\text{pool}}^\top - \lambda_u \mathbf{W}_u$ (with a fixed-$\mathbf{W}_u$ ablation to verify whether learned feedback actually helps).

### 1.3 Fixed vs. Learned vs. Emergent & Tractability
- **Fixed:** Topology $E$, delays $\tau_{ij} \ge d_{\min}$, E/I signs $\sigma_i$, timescales $\tau_{r,k}$, bounds $W_{\max}, B_{\max}$. **Learned:** $w_{ij}, \mathbf{d}_{ij}, \kappa_{ij}, \theta_i^0, \mathbf{W}_u$. **Emergent:** Phase-coherent recurrent assemblies $\mathcal{A}$ exhibiting partial-cue completion.
- **Bifurcations & Complexity:** Quiescent fixed point $\mathbf{a}=0$ is stable for effective spectral radius $\rho_{\text{eff}} < \theta_{\text{eff}}$; critical cascades occur near $\rho_{\text{eff}} \approx 1$; supercritical reverberation is bounded by $f_j, u_{\text{inh}}, W_{\max}$. Sparse cost is $O(k + \log|Q|)$ per firing event, $O(N+kN)$ RAM, $O(0)$ during quiescence.
- **Strongest Objections:** (1) Even with $K_\phi=4$ phase bands, a single unit sharing $\ge 2$ simultaneous relations still risks phase interference; (2) locally diffused $s_j^{\text{eff}}$ has weak multi-hop credit precision compared to BPTT; (3) criticality tuning ($\rho_{\text{eff}} \approx 1$) can be brittle.

---

## 2. Family B — `HPF-AE-v2`: Heterogeneous-Timescale Precision-Weighted Predictive Field with Asymmetric Fast-Weight & Multi-Timescale Eligibility

*(Predictive / local-credit substrate: no global BPTT, no entity slots, explicit epistemic boundary between observation and endogenous rollout.)*

### 2.1 Core Causal Organization & Limits of "Prediction"
A sparse directed graph $\mathcal{G}=(\mathcal{V},\mathcal{E})$ ($|\mathcal{V}|=N$, $d_{\text{in}}, d_{\text{out}} \ll N$) with log-spaced baseline time constants $\tau_i^{(0)} \in [\tau_{\min}, \tau_{\max}]$.
- **Epistemic boundary:** During external observations, sensory ports $i \in \mathcal{S}$ are clamped (`provenance = OBSERVED`) and can gate durable weight plasticity $W$. Between observations (`provenance = ENDOGENOUS`), sensory ports evolve freely via $\hat{x}_i + \sigma_i(m)\eta_i$; endogenous rollouts may update transient $x, R, m$ but **never** durable $W$ without subsequent grounded evidence.
- **Where prediction stops:** Homeostatic bounds ($B_x, C_W, \pi_{\min/\max}$), modulatory resource allocation ($\mathbf{m}$), exploratory noise ($\sigma\eta$), and thresholded quiescence ($|\xi_i| \le \theta_{\text{act}}$) are **control/stability mechanisms**, not predictions about the world.

### 2.2 State Variables & Equations (with Blinded-Critic Mathematical Repairs)
- **Fast state:** $x_i \in [-B_x, B_x]$, local prediction $\hat{x}_i = B_x \tanh\big(\frac{1}{B_x}\sum_{j\in\mathcal{N}_{\text{in}}(i)}(W_{ij}+R_{ij})x_j\big)$, raw error $e_i = x_i - \hat{x}_i$.
- **Precision & surprise (BLINDED-CRITIC SIGN-INVERSION REPAIR):**
  Original Eq. 1 had $+ \alpha_\pi(e_i^2 - \pi_i^{-1})$, causing positive-feedback explosion to $\pi_{\max}$ when error rose. Flipping the sign alone creates the opposite trap (high error drives $\pi_i \to \pi_{\min}$, killing learning). `HPF-AE-v2` decouples **inverse-variance precision** $\pi_i$ (correct negative sign) from **surprise-weighted plasticity**:
  $$\tau_\pi \frac{d\log \pi_i}{dt} = -(\log \pi_i - \log \pi_0) - \alpha_\pi \big(e_i^2 - \pi_i^{-1}\big), \qquad \pi_i \in [\pi_{\min}, \pi_{\max}]$$
  $$\xi_i(t) = \pi_i^{\text{eff}}(m)\cdot e_i(t) \quad (\text{inference}), \qquad \xi_i^{\text{plast}}(t) = \text{clip}\big(e_i(t) \cdot \sqrt{\pi_i(t)}, -B_\xi, B_\xi\big) \quad (\text{bounded SNR plasticity})$$
- **Active relaxation & fast-weight-aware feedback (BLINDED-CRITIC REPAIR):**
  Original `V_ik` aligned only toward durable $W$, making error propagation blind to fast weights $R_{ij}$. `HPF-AE-v2` explicitly includes the local transpose $R_{ki}$ (purely local to edge $(i,k)$ when bidirectional memory is maintained on the edge record):
  $$\tau_i^{\text{eff}}(m)\frac{dx_i}{dt} = -x_i + \hat{x}_i + \sum_{k\in\mathcal{N}_{\text{out}}(i)} \big(V_{ik} + \gamma_R R_{ki}(t)\big)\,\xi_k(t) + \sigma_i(m)\eta_i(t)$$
- **Asymmetric fast-weight relational trace:**
  $$\tau_R \frac{dR_{ij}}{dt} = -R_{ij} + g_R(m)\big[\phi(x_i)\psi(\bar{x}_j^{\text{pre}}) - \psi(\bar{x}_i^{\text{pre}})\phi(x_j)\big], \qquad R_{ij} \in [-B_R, B_R]$$
  Because $\Delta R$ is antisymmetric under pre-before-post order, $R$ represents directed relations (`A inside B ≠ B inside A`) in distributed superposition.
- **Multi-timescale eligibility & local three-factor durable plasticity:**
  $$\tau_E^{(s)}\frac{dE_{ij}^{(s)}}{dt} = -E_{ij}^{(s)} + \xi_i^{\text{plast}}(t)\, x_j(t), \quad s \in \{1..4\},\ \tau_E \in \{2, 8, 24, 64\}$$
  $$\frac{dW_{ij}}{dt} = \eta_W g_{\text{plast}}(m)\,\delta_{\text{obs}}(t)\sum_{s=1}^4 w_s E_{ij}^{(s)}(t) - \lambda_W W_{ij}, \qquad \|W_{i,\cdot}\|_2 \le C_W$$
  with local Kolen-Pollack decay alignment $dV_{ji}/dt = \eta_V(W_{ij} - V_{ji})$ (or exact $V_{ji} = W_{ij}$ symmetric control in Track A).
- **Modulation ($\mathbf{m}(t) \in [0,1]^5$: `[unc, nov, urg, cost, hab]`):** Driven by bounded statistics of $\bar{\xi}$, rollout divergence, and step cost via fixed interpretable basis $U_0$ in Track A (and optionally locally adapted $U$ in Track B via eligibility correlation, tested against fixed-$U_0$ and rank-1 scalar controls). Controls $\pi^{\text{eff}}$, $\tau^{\text{eff}}$, internal sub-steps $K_{\text{int}}(m) \in [0, K_{\max}]$, activation threshold $\theta_{\text{act}}(m)$, and plasticity gates $g_{\text{plast}}(m), g_R(m)$.

### 2.3 Tractability, Complexity & Strongest Objections
- **Lyapunov Limit:** At $\sigma=0$, fixed $m, R, W$, and symmetric $V = W^\top$, $\mathcal{F}(x) = \frac{1}{2}\sum_i \pi_i (x_i - \hat{x}_i)^2$ decreases monotonically ($\dot{\mathcal{F}} \le 0$). Asymmetric $W, R$, noise $\sigma\eta$, and time-varying $m$ break strict monotonicity, enabling metastable trajectories.
- **Complexity:** Per-event $O(|\mathcal{E}_{\text{active}}| \cdot K_{\text{int}}(m) \cdot S)$; total RAM $O(N + |\mathcal{E}| S)$, strictly $O(1)$ in lifetime $L$. Note: 7 edge arrays ($W, V, R, E^{(1..4)}$) + $K_{\text{int}}$ inner iterations make it **10–30× slower** than a minimal scalar event kernel ([SCALE_AND_TIME.md](SCALE_AND_TIME.md)).
- **Strongest Objections:** (1) Superposition crosstalk in sparse $R_{ij}$ limits concurrent bindings to $O(d_{\text{eff}}/\log N)$ and only binds units sharing direct edges in fixed $\mathcal{E}$; (2) global scalar $\delta_{\text{obs}}$ suffers $O(1/\sqrt{d_{\text{interf}}})$ distractor contamination; (3) dark-room/quiescence trap if cost dominates uncertainty/novelty.

---

## 3. Family C — `C³`: Conservation-Bounded Catalytic Codelet Chemistry (Radical Alternative)

*(Non-connectionist programmatic ecology: mutable executable rewrite-rules, strict mass conservation, Gillespie SSA, VM-enforced epistemic provenance.)*

### 3.1 Core Causal Organization
A finite spatial graph $G=(V,E)$ of local compartments. Each site $v$ holds bounded executable processes ("codelet-molecules") $p_i = (\kappa_i, \tau_i, \sigma_i, \rho_i, e_i, a_i)$ (instruction tape $\kappa_i \in \Sigma^{L_i}$, heritable affinity tag $\tau_i \in \{0,1\}^d$, conserved mass $\sigma_i$, lifetime-only decaying scratchpad $\rho_i$, energy $e_i$, age $a_i$), typed signal packets $s_j = (\mathbf{z}_j, \pi_j, t_j, \sigma_j, e_j)$ with VM-enforced non-forgeable provenance $\pi_j \in \{\text{OBS, PRED, HYP, ACT}\}$, an inert monomer pool $u_v$, and a 4D diffusing modulatory field $\mathbf{m}_v \in [0,1]^4$ (binding breadth/temperature, mutation/self-mod rate, Gillespie cadence $\Lambda_0$, trace retention).

- **Six-way separation (critiquing BFF):** Explicitly separates *replication* (tape copy), *selection* (energy survival), *program interaction* (catalytic rewrite), *self-modification* (surcharged self-edit), *open-ended novelty* (emergent cross-catalytic cycles absent at $t=0$), and *imposed physics* (bounded VM, exact mass conservation $\sum_v (u_v + \sum \sigma_p + \sum \sigma_s) = M_{\text{tot}}$, energy dissipation).
- **Dynamics:** Continuous-time Gillespie SSA with affinity-weighted propensity $\lambda_{ij}(v) = \Lambda_0(\mathbf{m}_v)\exp(\beta(\mathbf{m}_v)\text{sim}(\tau_i,\tau_j))\mathbb{I}[e_i \ge c_{\min}]$. Zero funded reactions $\implies$ exact quiescence ($0$ compute). Bounded execution $T_{\text{exec}} \le T_{\max}$ avoids halting problems.

### 3.2 Blinded-Critic Findings & Required Redesign (`C³-local`) Before Any Pilot
Our blinded critic uncovered three blocking issues in the initial `C³` specification that explain why `C³` is **not** recommended for initial execution:
1. **Smuggled external loss oracle & credit tracer:** Granting energy $\Delta E = \eta \max(0, \text{skill}(s_{\text{PRED}}, o_{t+\Delta}))$ above a climatology baseline and distributing it to "causal contributors" smuggles in an external supervised loss function and external dependency tracer. Without them, site-level reward collapses into Tragedy-of-the-Commons parasite hijacking.
2. **Covert 2-ary slot smuggling:** Specifying paired packet fields `(role_A, z_1, role_B, z_2)` hardcodes 2-ary relational slots rather than letting binding emerge.
3. **Throughput & sample-efficiency wall:** Gillespie $O(|\mathcal{P}_v|^2)$ propensities + VM execution run **50–200× slower** than EXP-0004 (`~100k–400k` int/s in C++), and unseeded soups risk burning $10^7\text{–}10^8$ interactions before discovering non-trivial relational operators (Eigen error-threshold / parasite collapse).

A future gated micro-pilot (`WP-04`) would first require a redesigned **`C³-local`** using strictly local sensory-match energy harvest (e.g., direct packet-key resonance with incoming `OBS` at $V_{\text{in}}$ without an external baseline oracle) and flat, slot-free byte/vector payloads.

---

## 4. Mandatory Strong Conventional Controls

Every experimental stage benchmarks candidate substrates against equal-information, resource-logged conventional baselines (never straw men):
- **`B0_oracle`:** Independent environment ground-truth ceiling (never hardcoded `1.0`).
- **`B1_memoryless` / `B1_time_only`:** Detects stimulus shortcuts and EXP-0001 timestamp leakage.
- **`B2_bayes_or_symbolic`:** Exact or particle Bayesian filter / explicit symbolic tracker where low-dimensional structure is known.
- **`B3_ssm_or_gru_online`:** Time-aware GRU (at matched $T$-BPTT) and continuous-time SSM (S4/Mamba-style diagonal linear recurrence) with matched parameter/FLOP budgets.
- **`B4_gru_replay`:** Online GRU + bounded episodic replay buffer (isolates persistent state from replay).
- **`B5_hopfield_dynamic_slot`:** Modern Hopfield / key-value associative slot buffer (matched memory footprint; explicitly tests the "Over-Constrained Triangle" against slot-free superposition).

---

## 5. Multi-Criteria Comparison, Selection & Recorded Dissent

Per PI criteria, selection is governed by **mechanistic observability**, **causal separability**, **multi-scale feasibility**, and **emergent-organization potential** — **not** highest prediction score:

| Criterion | `HPF-AE-v2` (Family B) | `SEPRS-v2` (Family A) | `C³` / `C³-local` (Family C) |
|---|---|---|---|
| **Mechanistic Observability** | **1st** — Explicit $x, \hat{x}, e, \pi, R, E$; clean symmetric Lyapunov limit | **2nd** — Transparent event/phase trace; local diffused $s_j^{\text{eff}}$ harder to attribute | **3rd** — Mutating tapes + stochastic SSA soup obscure causal pathways |
| **Causal Separability** | **1st** — Structural `OBSERVED`/`ENDOGENOUS` split; clean $R$ vs $W$ vs $E$ vs $\mathbf{m}$ ablations | **2nd** — Clean quiescence/$c_{ij}$/$w_{ij}$ split; requires orthogonalized 3D $\mathbf{u}$ | **3rd** — Energy, replication, mutation, and credit tightly entangled |
| **Multi-Scale Feasibility** | **2nd** — Heavy inner $K_{\text{int}}$ + 7 edge arrays (`~0.5M–2M` edge-ups/s C++) | **1st** — True sparse $O(k+\log|Q|)$, $O(0)$ quiescence (`~2.5M–6M` ev/s C++) | **3rd** — SSA + VM (`~100k–400k` int/s C++); high waiting-time budget |
| **Emergent Organization** | **2nd** — Emergent attractors/subspaces/fast bindings within fixed $W, R$ form | **1st–2nd** — Emergent phase-coherent assemblies and critical cascades | **1st (in principle)** — True constructive operator creation *if* collapse avoided |
| **Initial Execution Verdict** | **RECOMMENDED (Primary)** | **RECOMMENDED (Secondary)** | **DEFERRED (Gated `WP-04` micro-pilot only)** |

### Explicit Synthesis & Dissent
- **Consensus:** Both `HPF-AE-v2` and `SEPRS-v2` should enter Track A (`N <= 128`) together against `B0–B5`, because they split the two highest-priority axes: `HPF-AE-v2` maximizes causal observability and local credit rigor, while `SEPRS-v2` maximizes true event-driven sparsity and $N \le 10^5$ longitudinal scalability.
- **Recorded Dissent (Radical Researcher vs. Blinded Critic):** Researcher C argues that fixed-topology continuous fields (`HPF-AE-v2`, `SEPRS-v2`) cannot exhibit genuine *constructive operator creation* because all interaction laws live inside fixed equations, so deferring `C³` risks confirming only parameter adaptation rather than structural emergence. The Blinded Critic counters that `C³` currently smuggles in an external `skill()` oracle and 2-ary slots, and that burning $10^7\text{–}10^8$ interactions before solving basic local credit is scientifically premature. **Resolution:** Keep `HPF-AE-v2` + `SEPRS-v2` as the initial Track A–B pair, preserve `C³` transparently as the defensible radical alternative, and gate `C³-local` (`WP-04`) on removing the oracle/slot defects and passing a `< 10^6`-interaction micro-feasibility test.
