# EXP-0012 SO-15 Handoff — Highest-Leverage Unresolved Scientific Opportunities

- **From:** SO-14 (`experiment/exp-0012-so14-temporal-validity`, PR #76)
- **Reserved Fresh Seed Bands for SO-15:** Discovery `222xxx`, Sealed `122xxx` (completely disjoint from SO-14's `2201xx..2218xx` and `1201xx..1217xx`).

---

## 1. Track C / Phase-Geometry Synthesis — `S^3 × K=2` Hybrid & Embodied Positive-`BvH` CTC (`I33` + `I36`)
- **What SO-14 established:** Track C6 proved phase dimension `d` (`S^3`/`T^2` breaking `M=4/5/6` crowding & 5-way CTC at `8×` less synaptic memory) and compartment count `K` (`hubRec ≈ min(1, K/M)`) are orthogonal laws. Track C7 achieved the first directional embodied L1–L4 causal loop closure without `u_fac` (`CH_I/CH_S = 0.69/0.00`, `WO 7.0×`, `WHO 16.1×`, `normErr = 4.8e-9`), **but** suffered negative `BvH (-0.026)`, blind-sham `WO = 1.73×`, and a direct internal-STDP L4 pathway in `CTC_PHASE_BLIND_CTRL`.
- **SO-15 opportunity:**
  1. Combine **`S^3` (or `T^2`) with `K = 2` compartments** on M5 Pro Metal GPU to test whether a hybrid simultaneously achieves `M >= 4` zero-bleed coexistence, 5-way CTC, AND `hubRec >= 1.0` on 25% shared hubs.
  2. Fix Track C7's embodied `BvH` tradeoff by coupling CTC phase gating with Track A's **grounded epistemic caution & valence readout**, AND isolate action-mediated L4 from direct internal-STDP L4 by holding post-fork `w_dd` plasticity frozen while testing action-only consequence learning.

## 2. Track A — Multi-Episode `W_ctx` Covariance Learning & Embodied Integration (`I29` + `I37`)
- **What SO-14 established:** Track A Wave 6 proved strict zero-clock physical pause invariance (`PauseU = 0.0000`) and clean exact-L2 `W_ctx` silent transplant double dissociation (`0.56/0.00` & `0.00/0.62`), **but** online `W_ctx` learning from only 2 co-shifts in Era 1 dropped to `wAB% = 0.617` / `Rec% = 0.313` on sealed `n=16`.
- **SO-15 opportunity:** Replace sparse 2-shift co-surprise updates with **multi-episode predictive error-covariance traces** (or slow-fast associative co-occurrence learning) so `wAB% >= 0.85` reliably across seeds, then test **integrated Track A + Track C7** (zero-clock inferential reconsideration *driving* CTC phase routing in `MicrocosmWorld`!).

## 3. Track B — Genuinely Non-LLM Sensory Streams (CLIP / Vision Encoder) + Compositional Organ Consultation (`I26` + `I35`)
- **What SO-14 established:** Track B Waves 1–6 mapped the complete nonlinguistic organ boundary: `L_mid` gated residual injection broke the `L0` wall on `SmolLM2-1.7B` (`0.5521 vs 0.4062` MLP, `+30.2 pp` vs scrambled), while W4–W6 showed that using a 4B LLM's `L_mid` as `X_nat` creates a `92%` linear ceiling & Reservoir Pass-Through Artifact (`SCRAMBLED > INTACT`), whereas static `L0` halves cross-family alignment (`0.45 -> 0.20`).
- **SO-15 opportunity:** Use a **genuinely non-linguistic perceptual encoder** (e.g., cached CIFAR/ImageNet CLIP vision features or raw multimodal sensory patches) mapped into a frozen LLM's `L_mid` via a **pre-aligned multi-hundred-anchor bridge + multi-hop compositional world-knowledge queries** (where an MLP on visual features alone cannot infer hidden physical/causal interactions, while the frozen LLM organ can).

## 4. Track D — Autonomous Local Plasticity Rule Discovery with Non-Negative LTP & `S^3`/`T^2` Manifolds (`I38`)
- **What SO-14 established:** Track D autonomously rediscovered signed phase-gated STDP (`28/28` zero-shot survival up to `N=1024, M=3`) and local Ginzburg-Landau bistability (`7.4×` lower bleed than `PURE_HEBB_OJA`), isolating **multiplicative-only LTD** as the inductive bias behind `0.000` compositional cross-bleed.
- **SO-15 opportunity:** Test whether restricting the additive term to non-negative (`ReLU`) while leaving multiplicative LTD free lets evolution match `0.000` cross-bleed zero-shot, prospectively seal `n=8`, and extend local-rule discovery to **`S^3` / `T^2` manifolds** on M5 Pro Metal GPU.

## 5. Track E -> Live Frozen-LLM Epistemic Saccades (`I39` + `I26` + `I35`)
- **What SO-14 established:** Track E (`2a0b2ad -> 45ba93a`, `n=16` Lenobox) validated the epistemic-saccade learning law on a synthetic asynchronous (`Δt=8`) rotated/fallible organ (`H-E2`/`H-E3` PASS; `H-E1` 7/8 sub-floors PASS with hairline `HO_Acc=0.7681 < 0.78`): post-withdrawal compositional transfer beat `NO_ORGAN (+0.228)`, `RESPONSE_ONLY_HEBB (+0.236)`, `PASSIVE_RANDOM (+0.138)`, and `NO_ELIG_DELAY (+0.395)` on `HO_Cos`, with exact-L2 pre-consultation prediction causality (`dW_Int=0.831 vs 0`), lie resistance (`0.811 vs 0.671`), and non-collapsing adapter co-adaptation (`0.50 -> 0.620` vs `0.305`).
- **SO-15 opportunity:** Couple Track E's transsaccadic prediction-error + variance-regularized co-adaptation + source-separated trust gate to a **real frozen LLM's `L_mid` residual stream** (Track B W2) over a non-LLM vision encoder (CLIP), replacing fixed `Δt=8` and saturated `B=60` with stochastic organ latency and unbudgeted self-stopping.
