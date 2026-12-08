# Fast/Slow Delta-Rule Replay, Multiplicative Context Binding, and Differentiable Local Plasticity MLPs (`I14–I16`)

- **Provenance:** Derived during EXP-0012 SO-09 kickoff (`2026-12-07`, `experiment/exp-0012-so09-inner-world`, charter [`#62`](https://github.com/olostan/SynapticContinuum/issues/62)) from code-level diagnosis of `SO08_FluidField` E5 failures (`2hop=-0.158`, `ctx_min=-0.129`, `a2c2_pre=-0.036`, silent replay null) and literature synthesis.
- **Status:** `TESTED IN SO-09` (Epoch A sealed `c21f6cc9` on `109001..109008`; Epoch B sealed `2190f5d6` on `109101..109108`). `I14` and `I15` are **positive** across all 5 silent & context controls; `I16` is **positive** for LP+habituation initiative and **mixed/honest null** on `MetaPlasticMLP` silent 1-step replay & MLP residual over analytical delta-rule.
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

---

## §4. Evidence & Scope Update (SO-09 Epoch A `c21f6cc9` & Epoch B `2190f5d6`)

- **`I14` (Positive — Epoch A `109001..109008` & Epoch B `109101..109108`):**
  - `HFC` (`109001..109008`): `paired_rev=1.000`, `w2=1.000`, `u1v1_post=+0.3618`, `a2c2_post=+0.4582`, **`2hop_1step=+0.0805`** (beating `no_idle`, `elapsed_passive`, `freeze_plast_silent` all `-0.0017`, `shuffled_silent_state=+0.0373`, `fixed_replay=+0.0327`, and all 4 baselines `<= -0.0210`).
  - `LifelongHFC` (`109101..109108`, 5 sessions, `resume_max_abs_diff=0.0`): `s2_2hop_1step=+0.2441`, **`s3_3hop_1step=+0.0967`** (beating all 5 silent controls `<= +0.0051`), `s5_dormant_revival=+0.3865` vs `s5_false_memory_ctrl=+0.2338`. (`fixed_64_cap` matched `intact` since `<64` active slots.)
  - `MultimodalHFC` (`109001..109008`): `xmodal_2hop_1step=+0.2626` (vs `no_idle=-0.0234`, `MODALITY_CONCAT_LINEAR=0.0`, `CROSSMODAL_GRAPH=0.0`), `late_naming_1step=+0.1439`.
- **`I15` (Positive — Epoch A & B):**
  - `HFC` `disc_ctx_min=+0.4489` vs `no_mult_ctx=-0.4175` (`109001..109008`); `MultimodalHFC` `xmodal_ctx_min=+0.4351` vs `-0.4202`; `LifelongHFC` `s4_ctx_min=+0.4415` vs `-0.4201` (`109101..109108`). `ADAPTIVE_GRU` (`+1.0020`) remains stronger in raw magnitude.
- **`I16` (Mixed — Epoch B `109101..109108`):**
  - *LP+habituation initiative (Positive):* `ACTIVE_LP_HFC` escaped noisy-TV (`0.0306` vs `0.9361` pure novelty) and beat passive/random/pure-novelty on `2hop_1step` (`+0.0982` vs `-0.0460`/`-0.0209`/`-0.0591`) with `state_swap_flip=0.8750`.
  - *`MetaPlasticMLP` (Partial / Honest Nulls):* `v1_scratch` struggled (`0.25` rev); `v3_context_replay` reached `paired_rev=1.000`, `disc_ctx_min=+0.3083`, `2hop_settled=+0.3658` on `109101..109108`, **but** `2hop_1step` was null (`+0.0036` vs `v3_no_replay +0.0039`) and `v3_no_mlp` was close (`ctx_min=+0.2824`).

## §5. `I17` — Hierarchical Predictive-Coding Energy Field & Top-Down Generative Silent Replay (Added 2026-12-08, SO-09 Epoch D2)

- **Provenance:** Derived during SO-09 Epoch D (`35d00269`, `109301..109308`, PR `#63`) to test a genuinely distinct non-Hopfield substrate (`src/so09_d2_predictive_coding.py`, ZERO Hopfield K/V slot bank).
- **Mechanism:** 2-layer hierarchical predictive-coding energy field (`E = 0.5*||x - W1 f(h1)||^2 + 0.5*||h1 - W2 f(h2)||^2`) with iterative inference settling (`dh/dt = -dE/dh`), local predictive-error plasticity (`dW = eta * e * f(h)^T`), multiplicative context modulation, and spontaneous top-down generative silent replay from high-residual `h2` causes.
- **Observed Evidence (`109301..109308`, exact 4-distractor margin, `0` errors / `0` warnings):** `priority_replay` achieved `pre_chain1=-0.3027 -> post_chain1=+0.3791` (`+0.6818` silent gain, matching/beating `AutonomousHFC +0.3707`), `post_rev_new_wslow=+0.1357` (vs `HFC -0.0857`), `false_discovery_old=0.0` (vs `HFC 0.25`, `no_idle 0.25`), and `ctx_min=+0.8902` (vs `no_mult_ctx -0.7934`).
- **Next Falsifier (SO-10):** Test `PredictiveCodingField` under 120-relation 12-session capacity pressure and integrated closed-loop active action/rest control.
