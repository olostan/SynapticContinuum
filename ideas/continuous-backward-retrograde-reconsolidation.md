# Continuous Backward-Associative Retrograde Reconsolidation (I21)

**Status:** discovered & validated in SO-10 Epoch 2–3 (2026-12-08). Related: I06 (adaptive education / wrong-prior revision), I14 (fast/slow delta-rule), I17 (`PredictiveCodingField`).

## Discovery Provenance (From Honest Falsification to Mechanism)

In SO-10 Sealed Epoch 2 (`B3`, `110101..110108`), bank-based retrograde surprise propagation failed (`S1_REV = 0.292` M5, `0.417` Lenobox — tying forward-PE-only `UNIFORM_WSLOW`) because under capacity-bounded episodic eviction (`M_CAP < N_transitions`), a dormant Session-1 predecessor (`A0 -> B0`) had already been evicted from the fast bank by the time its downstream consequence (`B0 -> C_SAFE`) was contradicted in Session 4.

## Mechanism

Maintain a purely continuous, local backward associative weight matrix $W_{\text{back}} \in \mathbb{R}^{D \times D}$, updated locally on every non-terminal transition $(h_{\text{src}} \to h_{\text{dst}})$ via delta-rule:
$$\Delta W_{\text{back}} = \eta_b (h_{\text{src}} - W_{\text{back}} h_{\text{dst}}) h_{\text{dst}}^\top$$
When a real-world consequence contradiction strikes $h_{\text{src}}$ (e.g., $B_0 \to C_{\text{SAFE}}$ contradicts prior $B_0 \to C_{\text{HAZARD}}$), the medium reconstructs the evicted upstream predecessor purely from continuous synaptic weights:
$$\hat{a} = \text{normalize}(W_{\text{back}} h_{\text{src}})$$
and reconsolidates $\hat{a} \to h_{\text{dst}}$ into $W_{\text{slow}}$ without needing `A0 -> B0` to remain in the episodic slot bank or be re-presented by the environment.

## Falsifier
- Must decisively beat both `UNIFORM_WSLOW`, `BANK_RETROGRADE` (under strict eviction `M_CAP=32 < 72`), and `SHUFFLED_WBACK` (random unit vector control) on `S1_REV` across `n=8` untouched roots (`110201..110208`) without erasing untouched `S1–S3` memories (`S1_3RET >= 0.85`) or degrading Session 6 new learning (`S6_NEW >= 0.95`).
