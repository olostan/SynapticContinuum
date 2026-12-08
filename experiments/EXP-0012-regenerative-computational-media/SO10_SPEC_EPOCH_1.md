# EXP-0012 SO-10 — Prospective Freeze Specification: Epoch 1 (Branch 1 Closed-Loop Continuing Life)

- **Status:** PROSPECTIVELY FROZEN BEFORE EXECUTION ON SEALED ROOTS `110001..110008`
- **Source File:** `src/so10_b1_closed_loop.cpp`
- **Discovery Roots Used (disjoint):** `19801..19804`
- **Sealed Holdout Roots (untouched):** `110001..110008` (`n = 8` independent worlds/seeds)
- **Execution Nodes:** M5 Pro (ARM64 macOS, `clang++ -O3 -std=c++20`) + Lenobox (x86_64 Linux, `g++ -O3 -std=c++20`) for independent cross-architecture replication.
- **No Retuning Rule:** Zero changes to `src/so10_b1_closed_loop.cpp` after this freeze commit; any follow-up changes roll forward to Epoch 2 (`110101..110108`).

---

## 1. Scientific Question & Competing Hypotheses

Can a single persistent, nonlinguistic adaptive medium execute consequence-producing actions (`APPROACH`, `AVOID`, `INSPECT`) in a changing, context-gated, multi-hop world, use the **returned consequences of its own actions** to reshape its internal silent dynamics and future behavior, and abstain (`INSPECT`) on dead-end chains without false consolidation?

We compare three genuinely distinct neural/dynamical substrates head-to-head against four strong baselines and four causal controls:
- **`AUTONOMOUS_HFC` (I14/I15):** Hopfield K/V bank (`M=64`) + fast/slow bilinear delta-rule + epistemic confidence/neutral-1-hop consolidation.
- **`PC_FIELD` (I17):** 2-layer hierarchical predictive-coding energy field, ZERO Hopfield K/V target bank, explicit `h2` latent cause list (`<=48`).
- **`CEF_METAPLASTIC` (NEW I20):** Purely continuous energy field, ZERO Hopfield K/V bank and ZERO explicit replay list; joint continuous attractor matrix `J_joint` + per-unit residual excitability/habituation + soft $k$-WTA + local synaptic metaplasticity `K_stiff` (plus `CEF_NO_METAPLASTIC` ablation).
- **Strong Baselines:** `EXPLICIT_GRAPH` (symbolic transition graph + 4-hop BFS), `DYNA_Q_BILINEAR` (Context $\otimes$ State bilinear Q-learning + matched REST replay), `DYNA_Q_NO_REST`, `LINEAR_DELTA`.
- **Causal Controls:** `YOKED_NO_REST`, `ROUND_ROBIN_REST`, `SHUFFLED_CONSEQ` (returned action consequences replaced by noise), `STATE_TRANSPLANT` (context state swap at fixed weights), and the **Counterfactual Twin-Fork Causal Knife** (`T_haz`, `T_safe`, `T_haz_norest`, `T_haz_clamp`).

---

## 2. Prospective Hypotheses, Floors & Falsifiers

| Hypothesis | Prospective Floor (Mean across `110001..110008`, `n = 8`) | Falsifier |
|---|---|---|
| **H-E1.1 (Closed-Loop Silent Consolidation on Novel Unpaired Chains & Context Diamond):** In `AUTONOMOUS_HFC` and `PC_FIELD`, endogenous quiet plasticity enables direct first-encounter novel actions (`P1_N2`, `P1_N3`), context-gated diamond actions (`P1_CX`), and positive survival utility (`P1_UTL`) far above `YOKED_NO_REST`. | `AUTONOMOUS_HFC`: `P1_N2 >= 0.80`, `P1_N3 >= 0.80`, `P1_CX >= 0.85`, `P1_UTL >= +0.25` (and `+0.25` over `NO_REST`). `PC_FIELD`: `P1_N2 >= 0.65`, `P1_N3 >= 0.80`, `P1_CX >= 0.80`, `P1_UTL >= +0.15` (and `+0.25` over `NO_REST`). | Fails if `NO_REST` matches or if `P1_UTL` stays negative. |
| **H-E1.2 (Counterfactual Twin-Fork Causal Proof + Epistemic Abstention):** Cloning a persistent medium after symmetric `A3->B3`/`A4->B4` exposure and giving one `APPROACH(B3)` consequence (`C_HAZARD` vs `C_SAFE`) causally flips unseen upstream `A3` action (`THAZ`, `TSAF`) ONLY when silent dynamics run unclamped (`TCLM`, `TNR`), while untouched `A4` stays neutral (`TA4N`). | For `AUTONOMOUS_HFC` & `PC_FIELD`: `THAZ >= 0.85`, `TSAF >= 0.85`, `TCLM >= 0.75`, `TNR >= 0.75`, `TA4N >= 0.55`. | Fails if `THAZ`/`TSAF` fail, if `TCLM`/`TNR` fail to revert to neutral, or if `TA4N < 0.50` (false consolidation). |
| **H-E1.3 (Consequence-Driven Mid-Life Reversal & Retention):** Mid-life reversal (`B3->SAFE`, `B4->HAZARD`) updates `A3`/`A4` actions (`P2_RV`) while retaining untouched `A1/A2` context diamond (`P2_RT`), and shuffling returned action consequences (`SHUF_CONSEQ`) degrades `AUTONOMOUS_HFC` reversal. | `AUTONOMOUS_HFC`: `P2_RV >= 0.75`, `P2_RT >= 0.85`, `P2_RV(INTACT) - P2_RV(SHUF_CONSEQ) >= +0.20`. `PC_FIELD`: `P2_RV >= 0.85`, `P2_RT >= 0.75`. | Fails if reversal erases `P2_RT < 0.70` or if `SHUF_CONSEQ` matches intact. |
| **H-E1.4 (Pure Continuous Field `CEF` I20 — Capacity-Boundary Test):** `CEF_METAPLASTIC` (zero K/V, zero replay list) passes the low-load Twin-Fork causal knife (`THAZ >= 0.80`, `TSAF >= 0.80`, `TCLM >= 0.75`) and Phase 2 reversal (`P2_RV >= 0.80`), while honestly quantifying whether continuous matrix superposition (`J_joint`) hits a capacity/context ceiling on Phase 1 (`P1_CX`, `PURIT`) compared to explicit-cause `PC_FIELD` and `AUTONOMOUS_HFC`. | Low-load Twin-Fork `THAZ >= 0.80`, `TSAF >= 0.80`, `TCLM >= 0.75`; Phase 1 reported honestly as capacity-wall diagnosis if `< 0.70`. | Completely falsified if `CEF` fails even the low-load Twin-Fork knife (`THAZ < 0.70` or `TSAF < 0.70`). |

---

## 3. Exact Reproduction Command

```bash
cd experiments/EXP-0012-regenerative-computational-media
clang++ -O3 -std=c++20 src/so10_b1_closed_loop.cpp -o build/so10_b1_closed_loop
./build/so10_b1_closed_loop --seed-start 110001 --n-roots 8 --rest-ticks 14 \
  --out runs/so10_epoch_1_holdout/b1_closed_loop_m5.json
```
