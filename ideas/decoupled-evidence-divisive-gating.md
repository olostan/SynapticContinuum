# I44 — Decoupled Linear Evidence-Trace vs Decision-Time Divisive Gating for Non-Stationary Epistemic Vigilance

- **Provenance / Date:** 2026-12-13, SO-15 Track 1A discovery phase (Neon, discovered via mechanistic failure analysis of Era-1 → Era-2 non-stationary informant betrayal).
- **Status / Scope:** **Scoped Positive Mechanism (`n = 16` Lenobox, SO-15 Track 1A `f17c991 -> 2e5d897`).** Tested on discrete 3-channel synthetic streams with abrupt mid-run reliability flip; not yet tested against slowly drifting/intermittent adversaries or slot-free continuous channel discovery.
- **Related Seeds:** `I29` (temporal validity), `I39` (epistemic saccades), `I40` (epistemic vigilance), `I42` (multi-horizon predictive consistency).

---

## 1. Mechanistic Failure Discovery

During SO-15 Track 1A discovery, feeding a sharpened winner-take-all divisive softmax *back into* the running channel trust state (`trust_t = softmax(beta * ((1 - alpha) * trust_{t-1} + alpha * score_t))`) caused a **catastrophic Era-2 collapse** (`E2_Cos = -0.0711` / `-0.0796`, below chance!) when a previously truthful channel (`C0`) abruptly flipped to deceptive mid-life. Because `trust[0]` saturated to `0.9997` during Era 1 while `trust[1]` saturated to `0.0001`, the exponential feedback loop locked out the newly truthful channel indefinitely—and multiplying learning rate by raw surprise (`1 - cos(pred, mix)`) actively amplified the traitor's lies (`cos -> -1 => gain -> 2.0`), overwriting `W_world`.

## 2. Proposed Mechanism (`I44`)

1. **Decouple Evidence Accumulation from Decision Gating:** Maintain an **unsharpened, exponentially-forgetting linear cross-horizon evidence trace** $e_c(t) = (1 - \alpha) e_c(t-1) + \alpha \big(\text{align}_c(t) - \gamma\,\text{collin}_c(t)\big)$ that never receives winner-take-all softmax feedback. Apply divisive softmax gating $g_c(t) = \text{softmax}(\beta e_c(t))$ **exclusively at readout/assimilation time**.
2. **Confidence-Cautious Discrepancy Gating:** Cap or attenuate fast-horizon assimilation gain when a confident native predictor is abruptly contradicted by an organ (`pred_conf * max(0, -agree)`), preventing a flipping formerly-trusted source from poisoning durable native weights before slow consequences arrive.

## 3. Observed Evidence & Next Falsifiers (SO-16)

- **SO-15 Track 1A Sealed (`n = 16` Lenobox):** Applying `I44` lifted `I42_MULTI_HORIZON_NLMS` Era-2 held-out cosine from **`-0.0796` → `+0.9496`** (`E2_Acc = 0.9010`, `TrapRj = 1.0000`), matching/beating both hand-split dual-pathway (`0.9478`) and normative fading-memory `BAYESIAN_SOURCE_RELIABILITY` (`0.9427`).
- **Falsifier / Next Test:** Compare against **Bayesian Online Changepoint Detection (BOCPD)** under slowly drifting, intermittent, or strategically alternating deceptive informants, and remove fixed channel-slot indexing (`c ∈ {0, 1, 2}`).
