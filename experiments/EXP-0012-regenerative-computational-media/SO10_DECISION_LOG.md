# EXP-0012 SO-10 — Append-Only Scientific Decision Log

All entries are append-only with UTC & local timestamps, rationale, evidence references, and rejected/deferred alternatives.

---

## [2026-12-08T16:13:00Z | 08:13:00-08:00] — Entry 001: Campaign Launch & Fleet Preflight
- **Base:** `origin/main` `b03607add3381e6bd71dd43401347b322379d91b` (merged SO-09 PR #63).
- **Branch:** `experiment/exp-0012-so10-continuing-life`.
- **Clock:** `T0 = 16:13:00Z`, absolute cutoff `22:13:00Z` (360 min), heavy work stop `21:15:00Z` (58 min reserved for clean-checkout repro, audit, report, PR).
- **Fleet:**
  - `m5_pro`: AVAILABLE (18 cores, 64 GiB RAM, clang++ C++20, Python 3.11 + numpy 2.4.4 + torch 2.11.0).
  - `lenobox`: AVAILABLE (12 cores, 30 GiB RAM / 28 GiB free, g++ 15.2.0 C++20).
  - `gamian`: UNAVAILABLE (SSH `192.168.86.53:2222` timed out). Per charter, reported and continuing productively on M5 Pro + Lenobox.
- **Decision:** Prioritize **Branch 1 (Closed-Loop Experience → Action → Consequence → Revision)** first, introducing a genuinely new continuous-dynamics challenger (**`ContinuousEnergyField` / I20**: zero Hopfield K/V bank, zero explicit replay list, excitability-driven silent reactivation + local synaptic metaplasticity) alongside `AutonomousHFC` (I14) and C++20 `PredictiveCodingField` (I17), tested against strong symbolic/RL/yoked/transplant controls on novel non-chain topologies (diamond/branching/context-gated hazards + approach-avoidance trap + mid-life contingency reversal).
- **Rejected alternative:** Immediately building a Qwen LLM latent-dialogue bridge (I18/I19 Stage B). Rejected per charter guidance ("Prefer evidence about what native dynamics need first. Do not distort substrate to accommodate a teacher or drift into distillation.") — deferred to a cheap Stage-A nonlinguistic oracle probe (Branch 4) conditional on Branch 1 results.

## [2026-12-08T16:25:00Z | 08:25:00-08:00] — Entry 002: Discovery Epoch 1 Insights & Prospective Freeze of Sealed Epoch 1
- **Discovery Roots:** `19801..19804` (5 fast discovery iterations in C++20).
- **Adversarial Critique Integrated (`hydrogen-theorist`):**
  1. Fixed exemplar SNR to CLIP-matched within-class geometry (`cos ~ 0.81`).
  2. Added fair `DYNA_Q_BILINEAR` baseline (Context $\otimes$ State + matched REST replay).
  3. Added Counterfactual Twin-Fork Causal Knife (`T_haz`, `T_safe`, `T_haz_norest`, `T_haz_clamp`).
  4. Added `CEF` chimera purity diagnostic (`silent_purity`) + soft $k$-WTA + surprise-gated stiffness reset.
- **Key Discovery Findings:**
  1. **Unipolar vs. Bipolar Context Gating:** Unipolar context gain (`1 + 0.9 tanh`) collapsed context-gated diamond accuracy to `~0.42–0.56` due to ~85% subspace overlap; zero-centered bipolar gating (`1.55 tanh`, I15) unlocked `P1_CX = 1.000` (`HFC`) and `0.922` (`PC_FIELD`).
  2. **Epistemic Abstention & Cross-Talk Suppression:** Cosine-only valence readout blew up tiny noise vectors on untouched `A4` (`TA4N = 0.00–0.06`). Combining a magnitude gate (`||h_pred|| / 0.35`) with neutral-1-hop consolidation during silence raised `TA4N` to `0.75` (`HFC`), `0.62–0.69` (`PC_FIELD`), and `0.50` (`CEF`) and `TCLM` to `0.88–0.94`.
  3. **Pure Continuous Field (`CEF`, I20) Capacity Wall Diagnosed:** `CEF` (zero K/V bank, zero replay list) succeeded on the low-load 4-pattern Twin-Fork causal knife (`THAZ=1.00, TSAF=1.00, TCLM=0.94`) and Phase 2 reversal (`P2_RV=0.97-1.00`), but hit the classical Hopfield matrix superposition ceiling on the 15-transition + dual-context Phase 1 world (`P1_CX ~ 0.45`, `PURIT = 0.66`). Multiplicative unbinding inside `J_joint` degraded purity to `0.38` and was reverted.
  4. **Honest Baseline Reality:** `EXPLICIT_GRAPH` achieves `1.000` across the clean discrete 16-concept world, and `DYNA_Q_BILINEAR` matches `HFC` on Phase 1/2 (though `DYNA_Q_NO_REST` fails the Twin-Fork latent-revaluation knife `0.06/0.12`). This motivates **Branch 2 (continuous real-CLIP asynchronous perception & unseen compositional combinations)** where discrete exact-node matching is stressed!
- **Decision:** Freeze `src/so10_b1_closed_loop.cpp` + `SO10_SPEC_EPOCH_1.md` and run Sealed Epoch 1 (`110001..110008`, `n = 8`) on BOTH M5 Pro and Lenobox.
