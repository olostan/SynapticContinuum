# EXP-0008 — Closed First-Principles Substrates & Sound Circuit-Breaker Predicates

**Status:** `DESIGN ONLY — NOT RUN` (Mathematically closed for direct C++20 implementation; all PR #24 R2/R3/Comment-3 gaps resolved and independently verified via `/swarm`).

---

## 1. Family A — `SEPRS-core`: Closed Sparse Excitable Phase-Coupled Relational Substrate

*(Minimal adaptive event-driven substrate: no global backprop, no predefined entity slots, exact lazy decay under evolving modulation, $O(1)$ modulation ownership.)*

### 1.1 State Space & Exact Integrating-Clock Lazy Decay
Directed sparse graph $G=(V,E)$ ($|V|=N$, degree $D \ll N$, fixed delays $\tau_{ij} \ge d_{\min} > 0$, fixed E/I signs $\sigma_i \in \{+1,-1\}$; default 80/20 E/I is a configurable variant, with 100% excitatory + homeostatic inhibition as an ablation).
- **Unit $j \in V$:** excitation $a_j \in [0,1]$, refractory fatigue $f_j \in [0,1]$, multi-timescale eligibility $\mathbf{r}_j \in [0,1]^3$ ($\tau_{r,1} < \tau_{r,2} < \tau_{r,3}$), $K_\phi$-band phasor $\mathbf{z}_{j,b} \in \mathbb{R}^2$ with $\|\mathbf{z}_{j,b}\| \le 1$ ($K_\phi=1$ core; $K_\phi=4$ variant), local mismatch $s_j^{\text{eff}} \in [-1,1]$, and clock stamps $(t_j^{\text{last}}, H_{a,j}^{\text{last}}, H_{r,j}^{\text{last}}, \Theta_{j,b}^{\text{last}})$.
- **Edge $(i,j) \in E$:** weight $w_{ij} \in [0, w_{\max}]$, directional phase shift $\mathbf{d}_{ij,b} \in \mathbb{S}^1$, coincidence trace $c_{ij} \in [0,1]$, phase-offset trace $\mathbf{q}_{ij,b} \in \mathbb{R}^2$, and stamp $t_{ij}^{\text{last}}$. *(Unclosed `kappa_ij` and learned `theta_i^0` from v1/v2 are removed from `SEPRS-core`: $\kappa_{ij} \equiv 0$, $\theta_j^0 \equiv \theta_{\text{base}}$ fixed.)*
- **Modulation ($\mathbf{u}(t) \in [0,1]^3$ core: `[excite, tau, plast]`; 5D variant optional):** Piecewise-constant between updates, tracked via **exact accumulated-hazard integrating clocks** $(H_a, H_r, \Theta_b, t_{\text{mod}}^{\text{last}})$. On every $\mathbf{u}$ update at time $t$ (prior to changing $\mathbf{u}$):
  $$H_a \leftarrow H_a + \frac{t - t_{\text{mod}}^{\text{last}}}{\tau_a(\mathbf{u})}, \quad H_r \leftarrow H_r + \frac{t - t_{\text{mod}}^{\text{last}}}{\gamma_\tau(\mathbf{u})}, \quad \Theta_b \leftarrow \Theta_b + \omega_b(\mathbf{u})(t - t_{\text{mod}}^{\text{last}}), \quad t_{\text{mod}}^{\text{last}} \leftarrow t.$$
  When unit $j$ receives an event at time $t$ ($\Delta t = t - t_j^{\text{last}}$), its **mathematically exact** lazy decay is:
  $$a_j \leftarrow a_j e^{-(H_a(t) - H_{a,j}^{\text{last}})}, \quad f_j \leftarrow f_j e^{-\Delta t / \tau_f}, \quad r_{j,k} \leftarrow r_{j,k} e^{-(H_r(t) - H_{r,j}^{\text{last}})/\tau_{r,k}}, \quad \mathbf{z}_{j,b} \leftarrow R(\Theta_b(t)-\Theta_{j,b}^{\text{last}})\mathbf{z}_{j,b} e^{-\Delta t/\tau_z}.$$

### 1.2 Closed Event Integration, Payload Snapshots & $O(1)$ Modulation
- **Safe normalization:** $\operatorname{norm}_0(v) = 0$ if $\|v\|_2 \le 10^{-12}$, else $v/\|v\|_2$. When either phasor is zero, phase coherence $\chi_{ij} = 0.5$ (zero NaN risk).
- **External events (`src = -1`):** Skip synaptic/edge updates; apply $a_j \leftarrow \operatorname{clip}(a_j + I_j^{\text{ext}}, 0, 1)$, $\mathbf{z}_{j,b} \leftarrow \operatorname{clip\_norm}(\mathbf{z}_{j,b} + I_j^{\text{ext}}\hat{\mathbf{z}}_{\text{ext},b}, 1)$, and set $s_j^{\text{eff}} \leftarrow \operatorname{clip}(I_j^{\text{ext}} - a_j^{\text{pre}}, -1, 1)$.
- **Internal events (`src = i >= 0`) with immutable payload snapshots (PDES race fix):** When unit $i$ fires at $t_i^{\text{fire}}$, each enqueued event snapshots $(\hat{\mathbf{z}}_{i,b}^{\text{snap}},\, r_i^{\text{snap}} = \max_k r_{i,k},\, s_i^{\text{snap}} = s_i^{\text{eff}},\, H_{r,i}^{\text{snap}})$ — eliminating all reads of mutable `src` state on arrival! At arrival $t$:
  1. Decay $r_i^{\text{arr}} = r_i^{\text{snap}} e^{-(H_r(t)-H_{r,i}^{\text{snap}})/\tau_{r,\max}}$; decay edge $(c_{ij}, \mathbf{q}_{ij,b})$ by $e^{-(t - t_{ij}^{\text{last}})/\tau_{c,q}}$; update $t_{ij}^{\text{last}} \leftarrow t$.
  2. $\chi_{ij} = \frac{1}{K_\phi}\sum_{b=1}^{K_\phi}\frac{1}{2}(1 + \langle \operatorname{norm}_0(\mathbf{z}_{j,b}), R(\delta_{ij,b})\operatorname{norm}_0(\hat{\mathbf{z}}_{i,b}^{\text{snap}})\rangle)$.
  3. $\Delta a_j = \sigma_i g_i(\mathbf{u}) w_{ij} \chi_{ij} (1 - f_j)$; $a_j \leftarrow \operatorname{clip}(a_j + \Delta a_j, 0, 1)$; $\mathbf{z}_{j,b} \leftarrow \operatorname{clip\_norm}(\mathbf{z}_{j,b} + |\Delta a_j| R(\delta_{ij,b})\operatorname{norm}_0(\hat{\mathbf{z}}_{i,b}^{\text{snap}}), 1)$.
  4. Diffuse local mismatch: $s_j^{\text{eff}} \leftarrow \operatorname{clip}((1-\alpha_s)s_j^{\text{eff}} + \alpha_s w_{ij} s_i^{\text{snap}}, -1, 1)$ (strictly $0$ if no prior external event occurred).
  5. Update traces & weights: $c_{ij} \leftarrow \operatorname{clip}(c_{ij} + \eta_c r_i^{\text{arr}} a_j, 0, 1)$; $\mathbf{q}_{ij,b} \leftarrow \operatorname{clip\_norm}((1-\eta_q)\mathbf{q}_{ij,b} + \eta_q |\Delta a_j| R(-\operatorname{atan2}(\hat{z}_{i,b,y}^{\text{snap}}, \hat{z}_{i,b,x}^{\text{snap}}))\mathbf{z}_{j,b}, 1)$;
     $w_{ij} \leftarrow \operatorname{clip}(w_{ij} + \eta_w u_{\text{plast}}[s_j^{\text{eff}} c_{ij} - \gamma_{\text{decay}} w_{ij}], 0, w_{\max})$ (maintaining $\sum_{i:\sigma_i=+1} w_{ij} \le W_{\max}$ via incremental fan-in sum);
     $\mathbf{d}_{ij,b} \leftarrow \operatorname{norm}_0(\mathbf{d}_{ij,b} + \eta_\delta u_{\text{plast}} c_{ij}(\mathbf{q}_{ij,b} - \mathbf{d}_{ij,b}))$.
- **Firing & bounded queue:** If $a_j \ge \theta_{\text{base}} + \alpha_f f_j$, fire ($f_j \leftarrow \operatorname{clip}(f_j + \Delta f, 0, 1)$, $r_{j,k} \leftarrow \operatorname{clip}(r_{j,k} + (1-r_{j,k})a_j, 0, 1)$, $a_j \leftarrow \lambda_{\text{reset}} a_j$) and enqueue outgoing edges ($O(D \log|Q|)$ heap insertions; queue hard-capped at $Q_{\max}$, logging exact `dropped_events` and saturation rate so cap-induced artifacts are visible).
- **Strictly $O(1)$ modulation ownership (no $O(N)$ scans):** Partition $V$ into $P \le 16$ static pools. Each pool $p$ stores an incrementally maintained decayed sum $A_p$ and stamp $H_{a,\text{pool},p}^{\text{last}}$. Whenever unit $j \in V_p$ transitions $a_j^{\text{decayed}} \to a_j^{\text{new}}$, decay $A_p \leftarrow A_p e^{-(H_a(t)-H_{a,\text{pool},p}^{\text{last}})}$ and update $A_p \leftarrow A_p + \frac{1}{|V_p|}(a_j^{\text{new}} - a_j^{\text{decayed}})$ in $O(1)$. Advance $\mathbf{u}$ and $\mathbf{W}_u$ in $O(P)=O(1)$ at modulation ticks (or window boundaries):
  $$\mathbf{u} \leftarrow \Pi_{[0,1]^3}\!\Big(\mathbf{u} + \frac{\Delta t_u}{\tau_u}\big(-(\mathbf{u}-\mathbf{u}_{\text{base}}) + \sigma_{\text{sig}}(\mathbf{M}_{\text{err}}\bar{s} + \mathbf{W}_u \mathbf{A})\big)\Big), \quad \Delta \mathbf{W}_u = \eta_u (\bar{s}_{\text{post}} - \bar{s}_{\text{pre}})\mathbf{A}^\top - \lambda_u \mathbf{W}_u.$$
- **Deterministic tie-breaking & PDES caveat:** Queue key is `(t_arr, kind_rank, dst, src, deterministic_seq_id)`. Because global $\mathbf{u}$ couples all units, bit-exact conservative PDES ($W > 1$ matching $W = 1$) requires freezing $\mathbf{u}$ within lookahead windows $[k d_{\min}, (k+1)d_{\min})$ and updating $\mathbf{u}$ only at window boundaries; without windowing, only statistical ensemble invariance holds. Stability is monitored empirically via local branching ratio $\hat{\sigma}_{\text{branch}}$ (spectral radius is heuristic only, never a proof).

---

## 2. Family B — `HPF-AE-v3`: Closed Precision-Weighted Predictive Field

*(Predictive / local-credit substrate: verified Lyapunov fix, closed discrete integrator, explicit local plasticity variants.)*

### 2.1 Verification of PI's Lyapunov Counterexample & Exact Gradient-Flow Reference
In `HPF-AE-v2`, claiming $\mathcal{F}(x) = \frac{1}{2}e^\top \Pi e$ decreases under $\dot{x} = -e + W^\top \Pi e$ was **false**: for $W = V^\top = \begin{pmatrix}0&2\\2&0\end{pmatrix}$, $R=0, \pi=1, \tau=1, B_x=1, x=(0.9,0.9)$, $e = 0.9 - \tanh(1.8) \approx -0.046806$ gives $\dot{\mathcal{F}} = 2e^2(1 - 2\operatorname{sech}^2(1.8)) \approx 1.586 e^2 > 0$ because v2 omitted both $\operatorname{sech}^2(\hat{u}_k/B_x)$ and $\pi_i$ on $-e_i$.

**Exact Gradient-Flow Reference Mode (Fixed $\pi, R, W$, $\sigma_0=0$, clamped ports $\mathcal{S}$, free ports $\mathcal{U} = \mathcal{V}\setminus\mathcal{S}$):**
With $\hat{u}_k = \sum_{j \in \mathcal{N}_{\text{in}}(k)}(W_{kj}+R_{kj})x_j$, $\hat{x}_k = B_x\tanh(\hat{u}_k/B_x)$, and $J_{kj}(x) = \operatorname{sech}^2(\hat{u}_k/B_x)(W_{kj}+R_{kj})$:
$$\frac{dx_i}{dt} = -\frac{1}{\tau_i}\big[(I - J(x))^\top \Pi e(x)\big]_i = -\frac{1}{\tau_i}\left(\pi_i e_i - \sum_{k \in \mathcal{N}_{\text{out}}(i)} \operatorname{sech}^2(\hat{u}_k/B_x)(W_{ki}+R_{ki})\pi_k e_k\right), \quad i \in \mathcal{U}.$$
**Proof:** $\frac{d\mathcal{F}}{dt} = -\sum_{i \in \mathcal{U}} \frac{1}{\tau_i}\big([(I-J)^\top \Pi e]_i\big)^2 \le 0$, with equality iff $\nabla_{\mathcal{U}}\mathcal{F}(x) = 0$ (discrete-time projected gradient descent holds for $dt < 2 / L_{\nabla\mathcal{F}}$). This exact gradient-flow mode serves as a **mandatory deterministic unit-test fixture**; discovery runs use non-equilibrium asymmetric $V_{ik} + \gamma_R R_{ki}$, dynamic $\pi, \mathbf{m}$, and bounded $\sigma(\mathbf{m}) > 0$ so the system can sustain itinerant dynamics rather than freezing at fixed points.

### 2.2 Closed Executable Transition Law (Macro-Step $t \to t + dt$)
- **Closed primitives:** $\phi(z) = \tanh(z/B_x)$, $\psi(z) = z/B_x \in [-1,1]$, pre-trace $\bar{x}_i^{\text{pre}} \leftarrow \bar{x}_i^{\text{pre}} + \frac{dt}{\tau_{\text{pre}}}(x_i - \bar{x}_i^{\text{pre}})$ ($\tau_{\text{pre}} > dt$).
- **Modulation $\mathbf{m}(t) \in [0,1]^5$ (`[unc, nov, urg, cost, hab]`):**
  Summary vector $\mathbf{s}(t) \in [0,1]^5$: $s_{\text{unc}} = \tanh(\frac{1}{N}\sum_i |e_i|\sqrt{\pi_i}/B_\xi)$, $s_{\text{nov}} = \mathbb{I}[\mathcal{S}\ne\emptyset]\tanh(\frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}}|o_i-\hat{x}_i|/(2B_x))$, $s_{\text{urg}} = \mathbb{I}[\mathcal{S}\ne\emptyset]\tanh(\frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}}|e_i|/B_x)$, $s_{\text{cost}} = \operatorname{clip}(K_{\text{int}}(m)/K_{\max}, 0, 1)$, $s_{\text{hab}} = \tanh(\frac{1}{N}\sum_i \bar{a}_i^{\text{slow}})$ where $\tau_{\text{hab}}\dot{\bar{a}}_i^{\text{slow}} = -\bar{a}_i^{\text{slow}} + |x_i|/B_x$.
  Closed ODE (invariant on $[0,1]^5$ for $dt \le \tau_m$): $\tau_m \frac{d\mathbf{m}}{dt} = -\mathbf{m} + \sigma_{\text{sig}}(\mathbf{b}_m + U\mathbf{s}(t))$.
- **Modulated couplings:** $\pi_i^{\text{eff}} = \Pi_{[\pi_{\min},\pi_{\max}]}(\pi_i e^{\alpha_\pi^{\text{mod}}(m_{\text{unc}}-0.5) - \beta_\pi^{\text{mod}} m_{\text{hab}}})$, $\tau_i^{\text{eff}} = \Pi_{[\tau_{\min},\tau_{\max}]}(\tau_i^{(0)} e^{-\alpha_\tau^{\text{mod}}(m_{\text{urg}}-0.5) + \beta_\tau^{\text{mod}} m_{\text{cost}}})$ ($\tau_{\min} > dt$), $g_R(m) = g_{R,0}\sigma_{\text{sig}}(\beta_{R,0}+\beta_{R,1}m_{\text{nov}}-\beta_{R,2}m_{\text{hab}})$, $g_{\text{plast}}(m) = \sigma_{\text{sig}}(\beta_{p,0}+\beta_{p,1}m_{\text{nov}}+\beta_{p,2}m_{\text{urg}}-\beta_{p,3}m_{\text{cost}})$, $\sigma_i(m) = \sigma_0(0.1 + m_{\text{unc}} + 0.5 m_{\text{nov}})$, $K_{\text{int}}(m) = \operatorname{round}(K_{\min} + (K_{\max}-K_{\min})\operatorname{clip}(m_{\text{urg}} + 0.5m_{\text{unc}} - m_{\text{cost}}, 0, 1))$.
- **Exact 7-step deterministic update order per $dt$:**
  1. Clamp $x_i \leftarrow \Pi_{[-B_x, B_x]}(o_i(t))$ for $i \in \mathcal{S}$.
  2. Compute $\hat{u}_i, \hat{x}_i, e_i = x_i - \hat{x}_i$.
  3. Update $\log\pi_i \leftarrow \Pi_{[\log\pi_{\min},\log\pi_{\max}]}(\log\pi_i + \frac{dt}{\tau_\pi}[-(\log\pi_i - \log\pi_0) - \alpha_\pi(e_i^2 - \pi_i^{-1})])$, $\pi_i = e^{\log\pi_i}$.
  4. Update $\bar{a}^{\text{slow}}, \mathbf{m}$ and compute modulated parameters.
  5. Sub-step free $x_i$ ($i \in \mathcal{U}$) $K_{\text{int}}(m)$ times with $h = dt/\max(1, K_{\text{int}}(m))$ (Euler-Maruyama + box projection):
     $$x_i \leftarrow \Pi_{[-B_x, B_x]}\!\left(x_i + \frac{h}{\tau_i^{\text{eff}}}\left[-\pi_i^{\text{eff}} e_i + \sum_{k\in\mathcal{N}_{\text{out}}(i)} \operatorname{sech}^2(\hat{u}_k/B_x)(V_{ik}+\gamma_R R_{ki})\pi_k^{\text{eff}} e_k\right] + \sqrt{h}\sigma_i(m)\eta_i\right), \quad \eta_i \sim \mathcal{N}(0,1).$$
  6. Update $R_{ij} \leftarrow \Pi_{[-B_R,B_R]}(R_{ij} + \frac{dt}{\tau_R}[-R_{ij} + g_R(m)(\phi(x_i)\psi(\bar{x}_j^{\text{pre}}) - \psi(\bar{x}_i^{\text{pre}})\phi(x_j))])$, then $\bar{x}_i^{\text{pre}}$, then $E_{ij}^{(s)}$ ($s \in \{1..4\}$) using $\xi_i^{\text{plast}} = \operatorname{clip}(e_i\sqrt{\pi_i}, -B_\xi, B_\xi)$.
  7. Update $W_{ij}, V_{ji}$ by explicit **experimental variant** (zero undeclared global oracle):
     - **(V1) Passive decay only:** $W_{ij} \leftarrow (1 - dt\lambda_W)W_{ij}$; $V_{ji} \leftarrow V_{ji} + dt\eta_V(W_{ij}-V_{ji})$.
     - **(V2) Grounded local observation-discrepancy (default):** On $i \in \mathcal{S}$, $\delta_i^{\text{loc}} = \tanh(|o_i - \hat{x}_i^{\text{pre}}|/\theta_{\text{obs}})$; on $i \notin \mathcal{S}$, $\delta_i^{\text{loc}} = \tilde{\delta}_i$ obeying $\tau_\delta\dot{\tilde{\delta}}_i = -\tilde{\delta}_i + \alpha_\delta\sum_{k\in\mathcal{N}_{\text{out}}(i)}\frac{|V_{ik}|}{\sum_m|V_{im}|+\epsilon}\tilde{\delta}_k$ (strictly $0$ without prior `OBSERVED` events). $W_{ij} \leftarrow W_{ij} + dt(\eta_W g_{\text{plast}}(m)\delta_i^{\text{loc}}\sum_s w_s E_{ij}^{(s)} - \lambda_W W_{ij})$, row-$L_2$ projected to $C_W$.
     - **(V3) Endogenous structural change:** Same as V2 with $\delta_i^{\text{endo}} = \tanh(|\xi_i^{\text{plast}}|/B_\xi)$ active even when $\mathcal{S} = \emptyset$.

---

## 3. Family C — `C³-local`: Closed Conservation-Bounded Catalytic Codelet Chemistry

*(Radical constructive substrate: ZERO external `skill()` loss oracle, ZERO hardcoded 2-ary role slots, exact integer mass conservation, bounded deterministic VM + Gillespie SSA.)*

- **State per site $v \in V$ (2D torus or regular graph, $|V| \in \{16, 64, 256\}$):**
  - Inert monomer count $u_v \in \mathbb{Z}_{\ge 0}$.
  - Codelets $p = (\kappa_p, \tau_p, \rho_p, e_p, a_p)$: flat `uint8_t` instruction tape $\kappa_p$ ($L_{\min} \le |\kappa_p| \le L_{\max}$, default `4..64`), deterministic tag $\tau_p = \text{FNV1a}_{32}(\kappa_p[0..\min(8,|\kappa_p|)))$, 4-byte lifetime-only scratchpad $\rho_p$, energy $e_p \ge 0$, age $a_p$.
  - Flat slot-free signal packets $s = (\mathbf{b}_s, \pi_s, t_s, e_s)$: `uint8_t` payload $\mathbf{b}_s$ ($1 \le |\mathbf{b}_s| \le 16$), VM-enforced non-forgeable provenance $\pi_s \in \{\text{OBS}, \text{INT}, \text{ACT}\}$, timestamp $t_s$, energy $e_s \ge 0$.
  - Local diffusing 2D modulation $\mathbf{m}_v \in [0,1]^2$ (`[breadth, cadence]`): $\dot{m}_{v,c} = -\gamma_m(m_{v,c}-m_{\text{base},c}) + D_m\sum_{u\in\mathcal{N}(v)}(m_{u,c}-m_{v,c}) + \text{src}_{v,c}$ (updated lazily on site events / diffusion ticks).
- **Exact Mass & Energy Conservation:** Every tape byte and packet byte equals 1 mass unit:
  $$\sum_{v \in V}\left(u_v + \sum_{p \in \mathcal{P}_v}|\kappa_p| + \sum_{s \in \mathcal{S}_v}|\mathbf{b}_s|\right) = M_{\text{tot}} \quad (\text{exact integer invariant}).$$
  Global energy $E_{\text{tot}} \le E_{\text{cap}}$; incoming `OBS` endowments are clamped to $E_{\text{cap}} - E_{\text{tot}}$.
- **Purely Local Sensory Energy Harvest (No External Baseline Oracle):** `OBS` packets arrive at sensory sites $v \in V_{\text{in}}$ carrying bounded $e_{\text{obs}} > 0$. When codelet $p$ at $v$ reacts with $(p, s_{\text{obs}})$ or has an emitted `INT` packet $s_{\text{int}}$ present at $v$ within $|t_{\text{obs}} - t_{\text{int}}| \le \Delta_{\text{match}}$, prefix byte-match $\operatorname{match}(\mathbf{b}_{\text{int}}, \mathbf{b}_{\text{obs}}) \in [0,1]$ transfers $\Delta E = \min(e_{\text{obs}}, e_{\max}\cdot\operatorname{match})$ directly from $s_{\text{obs}}$ to $p$ (energy-conserving; zero external climatology comparator; zero external dependency tracer).
- **Bounded 11-Op Deterministic VM (`fuel <= T_max = 64`):** `NOP, LOAD_A, STORE_A, LOAD_PKT, STORE_PKT, ADD, XOR, CMP_EQ, JNZ, EMIT, COPY_SPLIT`. Each executed op dissipates $c_{\text{op}} > 0$; `EMIT` and `COPY_SPLIT` draw mass strictly from $u_v$ (no-op if $u_v$ insufficient; `COPY_SPLIT` applies per-byte mutation $\mu(\mathbf{m}_v)$).
- **Gillespie SSA + Diffusion:** Site propensities $\lambda_{ij}(v)$ (bimolecular codelet-codelet), $\lambda_{ik}^{\text{pkt}}(v)$ (codelet-packet, funded iff $e_i \ge c_{\min}$ or $s_k = \text{OBS}$ with $e_i + e_k \ge c_{\min}$), plus neighbor diffusion rates $D_p, D_s$ for funded/active particles. **Monoculture guard:** Ancestry collapse without sensory-harvest diversity is logged as `MONOCULTURE_DOMINANCE` (competing outcome, never mistaken for cognitive emergence).

---

## 4. Optional Disambiguating Controls

Conventional controls (`B0_oracle`, `B1_memoryless`/`B1_time_only`, `B3_ssm`/`GRU`, `B4_gru_replay`, `B5_hopfield_dynamic_slot`) are **not mandatory gates** to `M1` discovery runs. Same-substrate counterfactuals (frozen plasticity, shuffled stream, clamped/scalar modulation, severed feedback, frozen untrained reservoir) are primary; conventional baselines are run only on secondary `M2`/`M3` mechanism probes where they specifically disambiguate a claim.

---

## 5. Mathematically Sound Circuit-Breaker Predicates & Adversarial Fixtures

*(Strictly read-only monitor; zero RNG/ordering mutation; never terminates valid flat trajectories or `SUSPECTED_STAGNATION`.)*

### 5.1 Exact Sufficient Predicates per Substrate
1. **`ABSORBING_EXTINCTION`** *(certified permanent under all future inputs & dynamics)*:
   - **`SEPRS-core`:** `Q` contains zero `OBS`/`INTERNAL` events **AND** `!ext_stream.has_future_events_after(t)` **AND** $\forall j \in V: a_j < \min_{\mathbf{u}\in[0,1]^3}\theta_j(\mathbf{u})$ with $\min \theta_j > 0$.
   - **`HPF-AE-v3`:** $(\forall i \in V: x_i == 0.0)$ **AND** $(\sigma_0 == 0.0)$ **AND** `!ext_stream.has_future_obs_after(t)`. *(When $x \equiv 0$, $\hat{x}(0) = 0 \implies e \equiv 0$, so nonzero $R, E, \mathbf{m}$ cannot move $x$ without noise or future clamps.)*
   - **`C³-local`:** Global $\Lambda_{\text{tot}} == 0.0$ across **all** sites (including zero diffusing elements with $e > 0$) **AND** (`!ext_stream.has_future_obs_after(t)` **OR** $\forall v \in V_{\text{in}}: \mathcal{P}_v = \emptyset$) **AND** zero background energy influx.
2. **`PROVEN_FIXED_POINT` / `PROVEN_CYCLE`** *(strictly autonomous deterministic regimes; NEVER claimed from approximate float similarity)*:
   - **Preconditions:** `!ext_stream.has_future_events_after(t_0)` **AND** deterministic dynamics ($\sigma_0 = 0$ in `HPF-AE-v3`; deterministic `SEPRS-core`; **not applicable** to stochastic SSA `C³-local` whenever $\Lambda_{\text{tot}} > 0$).
   - **Verification:** Hash the **entire canonical Markov state** $S(t)$ (for `HPF-AE-v3`: $(x, \bar{x}^{\text{pre}}, \pi, \mathbf{m}, \bar{a}^{\text{slow}}, R, E^{(1..4)}, W, V, U, \tilde{\delta})$; for `SEPRS-core`: all unit/edge states decayed to $t$, $\mathbf{u}, \mathbf{W}_u, \mathbf{A}, \bar{s}$, plus $Q_{\text{rel}}$ with relative arrival times $t_{\text{arr}}-t$). On hash match against a bounded ring buffer of prior canonical snapshots, verify **bit-exact IEEE-754 equality (`memcmp == 0`)**. Save representative state, period $P$, developmental history, and certificate!
3. **`QUIESCENT_WAIT`** *(safe lazy jump, NOT termination)*:
   - **`SEPRS-core`:** Zero `INTERNAL` events in `Q`, $\max_j a_j < \min \theta_j$, next external event at $t_{\text{next}} > t$: jump $t \leftarrow \min(t_{\text{next}}, t_{\text{mod\_tick}})$ updating $(H_a, H_r, \Theta_b, \mathbf{u})$ analytically.
   - **`HPF-AE-v3`:** $x \equiv 0, \sigma_0 = 0$, next `OBSERVED` at $t_{\text{next}} > t$: advance $(R, E, \bar{x}^{\text{pre}}, \log\pi, \mathbf{m}, W, V, \tilde{\delta})$ analytically over $t_{\text{next}}-t$.
   - **`C³-local`:** $\Lambda_{\text{tot}} = 0$, next `OBS` at $t_{\text{next}} > t$ with $\mathcal{P}_{V_{\text{in}}} \ne \emptyset$: jump $t \leftarrow t_{\text{next}}$ and advance $\mathbf{m}_v$ decay/diffusion.

### 5.2 Mandatory Adversarial False-Positive Validation Fixtures (Preflight Gate)
Every predicate must pass 6 tiny analytic fixtures before overnight launch:
1. All-zero absorbing fixture $\implies$ triggers `ABSORBING_EXTINCTION` with valid witness certificate.
2. Zero activation + nonzero slow trace / pending event / future `M1` stimulus / $\sigma_0 > 0$ $\implies$ **MUST NOT** trigger extinction.
3. Autonomous deterministic exact periodic cycle with static weights $\implies$ triggers `PROVEN_CYCLE` with exact period $P$.
4. Identical visible activity cycle with slowly drifting weights $W$ or eligibility $E$ $\implies$ **MUST NOT** trigger `PROVEN_CYCLE`.
5. `C³-local` site-local $\Lambda_v = 0$ with active neighbor diffusion or future `OBS` at populated $V_{\text{in}}$ $\implies$ **MUST NOT** trigger extinction.
6. **Monitor-disabled parity:** Bit-exact trajectory digest equality (`0.0` diff) with circuit-breaker monitor enabled vs disabled.
