# EXP-0012 SO-14 — Scientific Decision DAG & Idea Reconciliation Log (PI-Reconciled)

- **Campaign Start (`T0`):** `2026-12-13T11:05:15-08:00`
- **Authorization History:**
  1. Initial 6h PI-approved charter ([Issue #75](https://github.com/olostan/SynapticContinuum/issues/75) + Open Parallel Portfolio Amendment).
  2. Owner 4h extension (`12:09 PST`) after restoring Lenobox & x299, plus PI intermediate feedback (`13:02 PST`).
  3. Owner x299 PSU fix (`13:15 PST`) + owner open-exploration authorization (`13:23 PST`) + owner/PI `epistemic-saccades` steering (`13:58 PST`).
  4. PI consolidated scientific review (`14:24 PST`, [PR #76 review](https://github.com/olostan/SynapticContinuum/pull/76#issuecomment-7681527655)) — bounded documentation & merge-conflict reconciliation closeout (no additional compute campaign).
- **Early-Stop Rationale (~`3h 05m` active experimentation):** Despite remaining extended authorization, active runs stopped at `14:10 PST` because all five tracks reached clean diagnostic boundaries requiring PI/owner prioritization before committing further compute — **not** because all scientific walls were solved. Remaining open questions include hybrid `S^3 × K=2` testing, C7's `BvH` tradeoff & direct-STDP L4 confound, W6's sparse online `W_ctx` learning & fixed shift timings, genuinely non-LLM sensory streams for Track B, and matched-optimizer/online-encoder Track E.

---

## Scientific Decision DAG

```mermaid
flowchart TD
  A1["Track A W1: Pause vs Flux PASS; H-A5 FALSIFIED (sham clipping)"] --> A2["Track A W2: Grounded Caution I32 (+9.93 NetH, K=3 Era-A)"]
  A1 --> A3["Track A W3: Exact-L2 Double-Dissociation Transplant PASS"]
  A2 --> A4["Track A W4 (n=24): Kalman-LMS vs Bayes; H-A4.1/A4.3 FALSIFIED"]
  A4 --> A5["Track A W5 (n=24): Silent Reactivation PASS (d_tau=0.14f caveat)"]
  A5 --> A6["Track A W6 (n=16): PauseU=1.3e-5 & W_ctx Template Transplant; H-A6.2 FAILS (Rec=0.31)"]

  C1["Track C1: Fixed SO-13 sham; rate-coded CH_S > CH_I"] --> C3B["Track C3B/v2: L1-L2 PASS w/o u_fac; additive sham L3-L4 FALSIFIED"]
  C2["Track C2 Metal: 120° 3-way multiplexing; 25% hub wall"] --> C3A["Track C3A Metal: Complex STDP breaks overlap via hub excision"]
  C3A --> C4["Track C4 Metal: K=2 Non-Excising Hub + Learned CTC PASS (4/4)"]
  C4 --> C5["Track C5 Metal: Obs. K/M scaling, S^1 M=4 Break, 3-Way CTC PASS"]
  C5 --> C6["Track C6 Metal: S^3 & T^2 M=4/5/6 & 5-Way CTC PASS (8x less W)"]
  C3B --> C7["Track C7 (n=16): Directional Partial Causal Chain w/o u_fac (H-C7.3 NOT MET; BvH=-0.026)"]
  C4 --> C7
  C5 --> D1["Track D Discovery: sep-CMA-ES local rule search (JSON not retained)"]

  B1["Track B W1: L0 inputs_embeds FALSIFIED"] --> B2["Track B W2: SmolLM2 L_mid PASS (0.552 > MLP 0.406); Qwen3 0.510 < MLP 0.552"]
  B2 --> B3["Track B W3 Diagnostic: Forward-only same-family oracle decomp"]
  B3 --> B4["Track B W4-W6 Discovery: M=2 overfit, L_mid 92% + SCRAMBLED > INTACT, weak L0 cos drop (JSONs not retained)"]

  B4 --> E1["Track E (n=16): Synthetic Epistemic Saccades Feasibility (H-E1 partial, H-E2/E3 scoped numeric pass)"]
```

---

## Permanent Idea Commons Reconciliation (`ideas/README.md`)

All SO-14 ideas AND all owner/PI brainstorming papers merged from `origin/main` (`a6f575b`) are preserved intact and indexed in `ideas/README.md`:
- **Updated:** `I26`, `I29`.
- **Created in SO-14:** `I30`–`I38`.
- **Owner/PI Brainstorming Papers Preserved from `origin/main` & Indexed:**
  - `I39` — [ideas/epistemic-saccades-and-predictive-organ-learning.md](../../ideas/epistemic-saccades-and-predictive-organ-learning.md) (verbatim owner/PI text preserved + PI-reconciled Track E synthetic feasibility addendum).
  - `I40` — [ideas/grounded-experience-and-epistemic-vigilance.md](../../ideas/grounded-experience-and-epistemic-vigilance.md) (real photographs, MacBook/webcam/Ring camera follow-up, fallible informants, learned contextual trust, active verification).
  - `I41` — [ideas/embodied-sensorimotor-development.md](../../ideas/embodied-sensorimotor-development.md) (natural camera streams, controlled desktop physical lab, candidate 3D-printed SO-101 arm, body schema & safety isolation).
  - Planning inbox: [notes/2026-12-13-so15-brainstorming-synthesis.md](../../notes/2026-12-13-so15-brainstorming-synthesis.md).
