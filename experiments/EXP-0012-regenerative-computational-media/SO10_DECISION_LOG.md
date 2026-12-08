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

## [2026-12-08T16:26:30Z | 08:26:30-08:00] — Entry 003: Sealed Epoch 1 Completed (M5 Pro + Lenobox, Freeze `bb3c44f`, `110001..110008`, `n=8`)
- **Raw Evidence:** `runs/so10_epoch_1_holdout/b1_closed_loop_m5.json` (ARM64 macOS clang++) and `runs/so10_epoch_1_holdout/b1_closed_loop_lenobox.json` (x86_64 Linux g++ 15.2.0 via `git archive bb3c44f`).
- **Key Verified Verdicts (`n=8` untouched roots):**
  - `H-E1.1` **PASS (M5 & Lenobox):** `AUTONOMOUS_HFC` (`P1_N2=0.953/0.984`, `P1_N3=1.000/1.000`, `P1_CX=0.977/0.992`, `P1_UTL=+0.417/+0.427` vs `NO_REST -0.124/-0.192`) and non-Hopfield `PC_FIELD` (`0.891/0.719`, `0.938/0.969`, `0.930/0.875`, `+0.377/+0.287` vs `NO_REST -0.216/-0.176`).
  - `H-E1.2` **PASS (`HFC` M5; `PC_FIELD` Lenobox) / BORDERLINE `TA4N` (`PC_FIELD` M5 `0.50`, `HFC` Lenobox `0.53` vs `0.55` floor):** Airtight Twin-Fork causal knife on both substrates (`THAZ=1.00, TSAF=1.00, TCLM=0.94-1.00, TNR=0.91-1.00`).
  - `H-E1.3` **PASS (M5 & Lenobox):** `AUTONOMOUS_HFC` `P2_RV=1.000/0.953`, `P2_RT=0.992/0.984` vs `SHUF_CONSEQ` `P2_RV=0.609/0.469` (`-0.391 / -0.484` causal drop!); `PC_FIELD` `P2_RV=0.891/0.938`, `P2_RT=0.914/0.883`.
  - `H-E1.4` **DECISIVE CAPACITY-BOUNDARY DIAGNOSIS for `CEF_METAPLASTIC` (I20):** Passed low-load Twin-Fork (`THAZ=1.00, TSAF=1.00, TCLM=0.97-1.00`) and Phase 2 reversal (`P2_RV=0.922-0.969`), but failed high-load 15-transition dual-context Phase 1 (`P1_N2=0.281-0.375, P1_CX=0.266-0.297, PURIT=0.66`), establishing the Hopfield matrix superposition ceiling for list-free continuous fields vs sparse discrete latent causes (`PC_FIELD`).
  - **Honest Baseline Reality:** `EXPLICIT_GRAPH` (`1.000` everywhere) and `DYNA_Q_BILINEAR` (`+0.418/+0.486`) matched or led on this clean discrete 16-concept world (though `DYNA_Q_NO_REST` failed the Twin-Fork latent-revaluation knife `0.09-0.22 / 0.00-0.03`).
- **Next Branch Decisions (Epoch 2):** Advance to **B2** (Real public CIFAR-10 CLIP asynchronous compositional perception + delayed naming — stressing `EXPLICIT_GRAPH`!), **B3** (6-session lifelong interference & metaplastic stiffness vs `FRESH_INIT`), and **B4** (cheap Stage-A nonlinguistic anchor-relative imperfect-oracle probe for I18/I19).

## [2026-12-08T16:31:30Z | 08:31:30-08:00] — Entry 004: Discovery Epoch 2 Insights & Prospective Freeze of Sealed Epoch 2 (`110101..110108`)
- **Discovery Roots (`19801..19804`):**
  1. **Branch 2 (Real Public CIFAR-10 CLIP Async Perception):** Both `AUTONOMOUS_HFC_ASYNC` (`0.844 / 0.688 / 0.938`) and non-Hopfield `PC_FIELD_ASYNC` (`0.812 / 0.760 / 0.938`) crushed `NO_REST` (`0.271`), `NO_TRACE` (`0.552`), `SHUF_LAG` (`0.000`), and `ENCODER_ONLY_NN` (`0.115`) — AND **crushed fair centroid-clustered `EXPLICIT_GRAPH_ASYNC` on unseen compositional multi-object visual scenes (`0.760/0.688` vs `0.021`!)** because continuous linear/associative superposition preserves object signals in novel mixtures where discrete prototype lookup fractures.
  2. **Branch 3 (6-Session Lifelong Interference & Metaplasticity):** Normalized delta-rule educated lineages matched `FRESH_INIT_S6` (`1.000`) while retaining `0.946` of untouched Sessions 1–3! Crucially, we discovered **two contrasting mechanisms**: (a) naive per-synapse metaplastic stiffness (`K_ij`) caused **metaplastic perseveration** (crippling targeted Session-1 revision `0.500 -> 0.167`, and `0.083` without softening), whereas (b) **Retrograde Surprise Propagation** (waking up upstream predecessors whose target matches a contradicted node, analogous to hippocampal reverse replay) lifted targeted revision `0.500 -> 0.750` (`HFC`, combined `0.900`) and `0.333 -> 0.500` (`PC_FIELD`) with zero loss to retention (`0.951`) or new learning (`1.000`).
  3. **Branch 4 (Stage-A Nonlinguistic Anchor-Relative Relational Port, I18/I19):** Over a zero-text, 12-anchor relative packet channel to an independently rotated oracle, `RELIABLE_ORACLE` beat `NO_PORT_NATIVE` (`+0.426` vs `+0.328`) and `IMITATION_RELIABLE` (`+0.240`) with sparse consultation (`Q_RATE=0.141`), retained assimilated relations after withdrawal (`0.938`), and learned new post-withdrawal relations (`1.000`). Under `SYSTEMATICALLY_WRONG`, real consequences drove `W_PORT -> 0.000` (vs `IMITATION_WRONG -0.994`), while honestly revealing a residual approach-avoidance trap (`WD_RET=0.500`) on safe chains initially mislabeled as hazardous.
- **Decision:** Prospectively freeze `SO10_SPEC_EPOCH_2.md` + `src/so10_b2_async_clip_world.cpp`, `src/so10_b3_lifelong_metaplasticity.cpp`, `src/so10_b4_relational_port.cpp` and execute Sealed Epoch 2 (`110101..110108`, `n = 8`) on BOTH M5 Pro and Lenobox.

## [2026-12-08T16:36:00Z | 08:36:00-08:00] — Entry 005: Sealed Epoch 3 Completed (M5 Pro + Lenobox, Freeze `35551e8`, `110201..110208`, `n=8`)
- **Raw Evidence:** `runs/so10_epoch_3_holdout/b5_wback_retro_{m5,lenobox}.json` and `b6_scarce_priority_{m5,lenobox}.json`.
- **Verified Verdicts:**
  - `H-E3.1` (`I21` Continuous `W_back` Retrograde Revision): **SCOPED POSITIVE / PARTIAL** (strong causal gain `+0.375` to `+0.542` over `BANK_RETROGRADE` and `SHUFFLED_WBACK` under strict eviction `M_CAP=32`, on BOTH `HFC` `0.500/0.458` vs `0.000/0.042` and `PC_FIELD` `0.500/0.625` vs `0.042/0.083`, with `S1_3RET=0.875-0.912` and `S6_NEW=1.000`, though below the aggressive `0.70` prospective floor).
  - `H-E3.2` (Unbiased Scarce-Silence Priority vs Round-Robin): **DECISIVE PASS (M5 & Lenobox)** — `HFC_PRIORITY_SCARCE` (`1.000 / +0.500`) and `PCF_PRIORITY_SCARCE` (`1.000 / +0.500`) crushed unbiased `RR_SCARCE` (`0.312-0.438 / +0.030 to +0.156`) and `NO_REST` (`0.010-0.021 / -0.190`) under 6 total silent ticks across 24 slots!
  - `H-E3.3` (Separate-OS-Process Checkpoint): **CAUGHT REAL UNSERIALIZED-STATE BUG (`0.1604` M5 / `0.1406` Lenobox)** — `std::vector<int> order` was initialized outside the `ep` loop in `run_half_life`, so resuming at `ep=3` started from an unshuffled `order` vector! Preserved frozen Epoch 3 JSONs untouched; rolling forward a 1-line fix (`std::iota` per epoch) to verify `0.00000000` on fresh seed `110301` (`runs/so10_epoch_3b_ckpt/`).
