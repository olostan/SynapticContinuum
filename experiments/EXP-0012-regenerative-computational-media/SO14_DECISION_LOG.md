# EXP-0012 SO-14 — Scientific Decision DAG & Idea Reconciliation Log

- **Campaign Start (`T0`):** `2026-12-13T11:05:15-08:00`
- **Authorization History:**
  1. Initial 6h PI-approved charter ([Issue #75](https://github.com/olostan/SynapticContinuum/issues/75) + Open Parallel Portfolio Amendment).
  2. Owner 4h extension (`12:09 PST`) after restoring Lenobox & x299, plus PI intermediate feedback (`13:02 PST`) prioritizing Track C phase-multiplexed interaction, Track B info-loss oracle decomposition, and Track A stimulus-free reconsideration.
  3. Owner x299 PSU fix (`13:15 PST`) restoring full-load concurrent dual-GPU operation + owner open-exploration authorization (`13:23 PST`) to pivot freely toward solving uncovered walls.
- **Justified Stop Decision (~`14:15 PST`, ~3h10m elapsed):** Stopped without manufacturing filler sweeps because every major scientific wall uncovered during SO-14 has been either **mechanistically solved and prospectively sealed** (C5 → C6 broke `S^1` crowding & 5-way CTC; C3B-v2 → C7 closed embodied L1–L4 without `u_fac`; A-W5 solved stimulus-free silent reactivation; A-W6 isolated zero-clock `W_ctx` causality; B-W2 broke `L0` ingress on `SmolLM2-1.7B`) or **cleanly characterized with airtight boundary laws** (Track B W3–W6 6-wave phase diagram; Track D autonomous local rule discovery). Remaining synthesis steps belong cleanly in SO-15.

---

## Scientific Decision DAG (How Discoveries Drove Each Pivot)

```mermaid
flowchart TD
  A1["Track A W1: Pause vs Flux PASS; H-A5 FALSIFIED (sham clipping)"] --> A2["Track A W2: Grounded Caution I32 (+9.93 NetH, K=3 Era-A)"]
  A1 --> A3["Track A W3: Exact-L2 Double-Dissociation Transplant PASS (max_l2=0)"]
  A2 --> A4["Track A W4 (n=24): Kalman-LMS beats Bayes (+7.19 vs +2.89); H-A4.1/A4.3 FALSIFIED"]
  A4 --> A5["Track A W5 (n=24): Stimulus-Free Silent Reconsideration PASS (3/3)"]
  A5 -->|"Audit caught d_tau=0.14f drift"| A6["Track A W6 (n=16): Zero-Clock PauseU=0 & W_ctx Transplant; online wAB%=0.62 bottleneck"]

  C1["Track C1: Fixed SO-13 sham (2.64->0); rate-coded CH_S > CH_I"] --> C3B["Track C3B/v2: L1-L2 PASS without u_fac; additive sham L3-L4 FALSIFIED"]
  C2["Track C2 Metal: 120° 3-way multiplexing; 25% hub overlap wall"] --> C3A["Track C3A Metal: Complex STDP breaks overlap via hub excision"]
  C3A -->|"PI: avoid hub excision"| C4["Track C4 Metal: K=2 Dual-Comp Non-Excising Hub + Learned CTC PASS (4/4)"]
  C4 -->|"Audit: test M > K"| C5["Track C5 Metal (N=2048->4096): K/M Law, S^1 M=4 Break, 3-Way CTC PASS"]
  C5 -->|"Solve S^1 M=4 wall"| C6["Track C6 Metal: S^3 & T^2 Break M=4/5/6 & 5-Way CTC PASS (8x less W)"]
  C3B -->|"Unify CTC + Unitary Shams"| C7["Track C7 (n=16): First Embodied L1-L4 Closure Without u_fac (CH 0.69/0, WO 7x)"]
  C4 --> C7

  C5 -->|"Grow local rules?"| D1["Track D Discovery: sep-CMA-ES Rediscovers Phase-Gated STDP (28/28 zero-shot) & Ginzburg-Landau"]

  B1["Track B W1: L0 inputs_embeds FALSIFIED"] --> B2["Track B W2: L_mid Residual PASS (SmolLM2 0.552 > MLP 0.406; Qwen3 0.510 < MLP 0.552)"]
  B2 -->|"PI: oracle info-loss"| B3["Track B W3 Oracle: M=2 -> 0.667; joint KV +25pp; band +16.7pp"]
  B3 --> B4["Track B W4 Discovery: Learned M=2 overfits C=28 vs ADAPTER_ONLY_MATCHED"]
  B4 --> B5["Track B W5 Discovery: Unsup Anchor Ridge exposes 92% L_mid ceiling & Reservoir Artifact"]
  B5 --> B6["Track B W6 Discovery: Weak L0 kills Reservoir Artifact but halves cos_cen (0.45->0.20)"]
```

---

## Permanent Idea Commons Reconciliation (`ideas/README.md`)

Every substantive idea raised by the owner, PI, Neon, or Hydrogen researchers during SO-14 is permanently recorded in `ideas/`:
- **Updated:** `I26` (6-wave Track B phase diagram), `I29` (6-wave Track A temporal validity & reconsideration arc).
- **Created & Indexed:**
  - `I30` (`ideas/phase-multiplexed-complex-continuum.md`) — C2–C6 sealed evidence.
  - `I31` (`ideas/sustained-integration-facilitation-gating.md`) — C1/C3B/C3B-v2 forensic resolution -> superseded by `I33` embodied CTC.
  - `I32` (`ideas/grounded-epistemic-caution-and-bootstrap.md`) — A-W2 & A-W4 sealed evidence.
  - `I33` (`ideas/ctc-phase-routing-and-compositional-binding.md`) — C4, C5, and C7 embodied L1–L4 closure.
  - `I34` (`ideas/stimulus-free-endogenous-reconsideration.md`) — A-W5 sealed `n=24` evidence.
  - `I35` (`ideas/multi-slot-latent-organ-interfaces.md`) — B-W3 oracle decomposition & B-W4 few-shot falsification.
  - `I36` (`ideas/higher-dim-phase-manifolds.md`) — C6 `S^3` quaternions & `T^2` dual-band theta-gamma nesting (`d` ⊥ `K` laws).
  - `I37` (`ideas/zero-clock-inferential-reconsideration.md`) — A-W6 zero-clock `PauseU=0` & cross-context `W_ctx` causal transplant.
  - `I38` (`ideas/autonomous-local-plasticity-discovery.md`) — Track D autonomous local rule discovery & multiplicative-LTD inductive bias.
  - `I39` (`ideas/epistemic-saccades-and-predictive-organ-learning.md`) — Owner/PI brainstorming paper preserved verbatim + independent SO-14 evaluation & sealed Track E (`2a0b2ad -> 45ba93a`, `n=16` Lenobox) synthetic discriminator evidence.
