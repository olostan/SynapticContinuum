# EXP-0006 — Deferred Gate 5 Protocol: Scaling, Growth, and Real-World Transfer Criteria

**Status: DEFERRED TO GATE 5 / NOT AUTHORIZED FOR GATE 0 OR GATE 1 (refreshed 2026-12-03).**
A tiny world is scientifically meaningful only if it constrains what happens when experience becomes larger, noisier, more compositional, and longer-lived. Scaling is **not** attempted for its own sake: Gate 5 opens only after Gate 1 (and Gate 2 where relevant) establishes a credible, resource-characterized online-learning mechanism on the pilot world.

## 1. Four Distinct Generalization Claims (Never Conflate)
1. **Compositional transfer (tested in Gate 0/1):** Unseen combinations of known relations and role directions on disjoint causal templates; memorized transition tables fail.
2. **Entity/vocabulary expansion (tested in Gate 1 & Gate 5):** Novel opaque appearance vectors encoded through unchanged shared parameters `W` without adding per-ID one-hot slots. Dynamic working/episodic slot buffers may grow within a predeclared cap; report resident bytes and lookup/update cost per entity.
3. **Continual rule development (tested in Gate 1):** Unannounced Rule A→B shifts and A revisits acquired and retained online without full retraining or architecture reset.
4. **Horizon & complexity growth (Gate 5):** Larger entity counts, deeper nesting, higher observation dropout, and longer horizons (`10k → 50k+` observations) without memory blowup or catastrophic drift.

## 2. Controlled Extrapolation Ladder
- **L0 (Gate 0 Sanity):** `N = 3` entities, depth `1`, short gaps (`0..8` ticks), unambiguous appearances, deterministic Rule A. Proves world learnability and oracle validity.
- **L1 (Gate 0/1 Primary Pilot):** `N = 5` entities, depth `<= 2`, gaps `0..32` ticks, `A → B → Mixed → Transfer & A/B Revisit` (`~10k` observations), unseen appearance pools, occasional hidden moves. Primary scientific testbed.
- **L2 (Gate 5 Gated Expansion):** `N = 12..24` entities, depth `3..4`, `25%–50%` observation dropout, rare exogenous moves, and additional causal rule exceptions — **using unchanged learned parameterization `W`** and identical observation schema. Compare continual transfer from L1 against a from-scratch L2 control.
- **L3 (Gate 5+ Future Bridge):** Noisy sensory streams or learned low-rank/contrastive bridges from pretrained perception/language encoders (informed by EXP-0007's finding that raw frozen causal-LM features did not beat structured factors). Requires a separate preregistered alignment protocol.
- **L4 (Outside EXP-0006):** Open-ended real-world lifelong cognition; no claim that L1 or L2 success implies L4.

## 3. Hard Anti-Shortcuts
- Adding fixed per-ID input/output slots or expanding weight matrix dimensions to accommodate new entities **invalidates** the growth claim.
- Reconstructing all facts from an unbounded raw text transcript at every step is an explicit symbolic/retrieval baseline, not endogenous persistent learning.
- Unbounded episodic buffers must report exact byte growth; bounded buffers must specify eviction policy and compare fairly against `B4_gru_replay` and `B4_episodic`.
- Do **not** download large pretrained models or run MLX LoRA / 27B–35B dense sources by default; any such step requires a separate reasoned Gate 5 authorization and memory-headroom verification on the M5 Pro 64 GiB host.
- Do **not** port to C++ or purchase hardware on the basis of activity plots; optimize kernels only after an empirically validated learning rule hits a measured bottleneck.
