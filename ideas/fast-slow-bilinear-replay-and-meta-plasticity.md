# Fast/Slow Delta-Rule Replay, Multiplicative Context Binding, and Differentiable Local Plasticity MLPs (`I14–I16`)

- **Provenance:** Derived during EXP-0012 SO-09 kickoff (`2026-12-07`, `experiment/exp-0012-so09-inner-world`, charter [`#62`](https://github.com/olostan/SynapticContinuum/issues/62)) from code-level diagnosis of `SO08_FluidField` E5 failures (`2hop=-0.158`, `ctx_min=-0.129`, `a2c2_pre=-0.036`, silent replay null) and literature synthesis.
- **Status:** `PROPOSED` (entering SO-09 Epoch 1 discovery on `19501..19599`; untested on sealed holdouts `109001..109008`).
- **Scope Warning:** Mechanisms below are competing architectural hypotheses, not claims of cognition or consciousness.

---

## §1. `I14` — Complementary Fast/Slow Delta-Rule Plasticity & Trace-Seeded Silent Transitive Replay

- **Hypothesis:** Separating fast error-corrective associative plasticity (`W_fast`, delta-rule `dW_fast = eta_fast * (v - W_total k) k^T`) from slow consolidated weights (`W_slow`) enables simultaneous rapid contradiction reversal (`B1->C1_NEW`) and orthogonal parallel retention (`A2->C2`). During silent intervals (`!sensory_active`, `idle_sw_calls == 0`), seeding state from high-residual / high-PE traces and running supercritical multi-step attractor settling (`A -> B_hat -> C_hat`) followed by local `W_slow` consolidation creates a **new transitive association (`A -> C`)** that was never directly paired in experience.
- **Nearest Antecedents:** McClelland et al. (1995) Complementary Learning Systems; Schlag, Irie & Schmidhuber (2021) Fast Weight Programmers; Ramsauer et al. (2021) Modern Hopfield Networks; Liu et al. (2019) / Koster et al. (2018) hippocampal replay chaining.
- **Falsifier:** On identical serialized sensory worlds, intact silent consolidation fails to beat `NO_IDLE`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `SHUFFLED_SILENT_STATE`, and `FIXED_REPLAY` on `disc_2hop` / transitive shortcut probes, or `W_fast` destroys untouched `A2->C2` retention like `RECENCY_PROTOTYPE_ONLY`.

## §2. `I15` — Slow-Trace Multiplicative / Bilinear Context Binding

- **Hypothesis:** Additive sensory+recurrent drive (`W(x + c) = Wx + Wc`) cannot invert mappings `(CTX_A, X) -> C1` vs `(CTX_B, X) -> C2` without overwriting. Binding a slow context trace `z_ctx` (`tau ~ 25-40` ticks) multiplicatively via Hadamard/FiLM gating (`q = norm(W_q x + alpha_c (W_c z_ctx ⊙ W_s x))` or regional bilinear gain) orthogonalizes identical cues across distinct histories without hardcoded role or context nodes.
- **Nearest Antecedents:** Plate (1995) Holographic Reduced Representations; Perez et al. (2018) FiLM; Kanerva (1988) Sparse Distributed Memory.
- **Falsifier:** Ablating multiplicative context binding (`NO_MULT_CTX`, reverting to additive context) does not degrade `disc_ctx_min` on held-out dual-context worlds, or `disc_ctx_min` remains `<= 0`.

## §3. `I16` — Growing Local Plasticity Functions (`MetaPlasticMLP`) & Learning-Progress Initiative

- **Hypothesis:** Replacing 4 handcrafted scalar Hebbian primitives with a shared compact local plasticity MLP `dw_ij = phi_theta(pre_j, post_i, w_ij, e_ij, pe_i, m_ctx)` (meta-learned via Backpropamine / TBPTT on randomized synthetic topologies and then **frozen at test time**) allows the substrate to discover error-corrective, context-aware local update rules that generalize zero-gradient to unseen CLIP worlds. Pairing fast-vs-slow prediction discrepancy with per-basin Learning Progress (`LP = PE_slow - PE_fast`) and habituation enables history-sensitive exploratory actions and selective rest without hardcoded alert timers.
- **Nearest Antecedents:** Miconi et al. (2019/2023) Backpropamine; Najarro & Risi (2020) / Pedersen & Risi (2021) evolved Hebbian MLPs; Confavreux et al. (2025) learned plasticity rules; Oudeyer et al. (2007) / Schmidhuber (2010) Learning Progress intrinsic motivation.
- **Falsifier:** Frozen `MetaPlasticMLP` fails to outperform native untuned rules or `ADAPTIVE_LINEAR_W2` / `ADAPTIVE_GRU` on unseen CLIP topologies, or `LP`-driven exploration fails to beat `RANDOM/PERIODIC_ACTION` or fails to change under state-swap/lesion controls.
