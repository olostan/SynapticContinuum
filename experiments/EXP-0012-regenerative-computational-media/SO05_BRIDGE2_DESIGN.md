# EXP-0012 SO-05 Bridge 2 — Autonomous Initiative, Curiosity & Self-Directed Selection Design (G2c)

**Status:** Prospective Design (`N=16,384` CPU Discovery Probes, `SO04_DualComp_P2` / `step_so04_f12` substrate)  
**Gate Target:** `ROADMAP.md` **S2 / G2(c)** — endogenous, history/state-sensitive choice of what experience to pursue, repeat, switch from, or rest from, without a hardcoded novelty reward, exploration schedule, task-ID oracle, or external action-selection controller.

---

## 1. Literature Grounding

Our design is anchored in five converging lines of primary research on intrinsic motivation, curiosity, and active sampling:

1. **Compression / Prediction Progress (Schmidhuber, 1991, 2010):** Formalized artificial curiosity as maximizing *prediction/compression progress*—the **first derivative** of prediction error reduction over time—rather than raw prediction error or entropy.
2. **Learning Progress Hypothesis & Intelligent Adaptive Curiosity (Oudeyer, Kaplan & Hafner, 2007):** Demonstrated in developmental robotics that agents driven by *Learning Progress (LP)* spontaneously avoid both already-mastered (predictable) tasks and unlearnable (random/overly complex) tasks, self-organizing a developmental curriculum.
3. **Deep RL Curiosity & the "Noisy TV" Trap (Pathak et al., 2017; Burda et al., 2018/2019):** Showed that raw prediction-error / novelty bonuses (ICM, RND) fail catastrophically in environments with high-entropy unlearnable stochasticity (the "Noisy TV" problem), where the agent fixates on unpredictable noise because prediction error never decays.
4. **Information-Seeking & Active Sampling (Gottlieb, Oudeyer, Lopes & Baranes, 2013):** Established that biological information-seeking allocates attention/gaze toward stimuli that resolve uncertainty and maximize learning progress, distinct from extrinsic reward maximization.
5. **Active Inference & Epistemic Foraging (Friston et al., 2015, 2017) + Neuromodulatory Habituation:** Formulates exploratory action as minimizing Expected Free Energy via epistemic value (expected information gain), implemented biologically through mismatch-gated neuromodulation (ACh/NE uncertainty, dopamine encoding information gain) and local habituation.

---

## 2. Diagnosis of Existing SO-04 Local Variables (`nu_nov`, `h_bore`, `d_dend`, `v_vip`)

In `src/so04_family_f12.hpp` (`step_so04_f12`), assemblies `A0..A3` compute:
- `coinc`: external sensory temporal-coincidence drive from `S_A` (`role == 0`).
- `inter_drive = sum_{ek==8} w_e[e] * st.e_fast[j]`: internal **predicted** drive from prior assembly activity.
- `delta_nov = max(0, coinc - kappa_nov * inter_drive)`: local instantaneous prediction error.
- `nu_nov[i]`: leaky integrator of `delta_nov`.
- `h_bore[i]`: leaky integrator of `max(0, u - th_h) * is_unnovel - d_h * nu_nov_n`, where `is_unnovel = (coinc <= 0)`.

**Why existing SO-04 variables alone cannot solve G2c:**
1. **`nu_nov` falls into the Noisy-TV trap:** On a Familiar sequence (`w_e` learned), `inter_drive` cancels `coinc`, so `nu_nov` is low. On a Structured-Learnable sequence, `nu_nov` starts high and drops as `w_e` learns. On a Random/Unlearnable ("Noisy TV") sequence, `inter_drive` cannot predict the next cue, so `nu_nov` remains **persistently high**. Any selection mechanism driven by `nu_nov` alone fixates on the Noisy TV.
2. **`h_bore` does not habituate to familiar or noisy *cued* stimuli:** Because `is_unnovel = (coinc <= 0)`, `h_bore` only accumulates during *endogenous* (`coinc == 0`) firing and is actively suppressed by `-d_h * nu_nov_n` whenever `coinc > 0`. It cannot drive disengagement from a familiar cued port or an unlearnable noisy port.
3. **`d_dend` and `v_vip`:** Support dendritic responsiveness and non-cued rival yielding, not port-level learning progress.

---

## 3. Minimal Closed-Loop 4-Port World & Emergent Selection Dynamics

### 3.1 World Protocol (`N=16,384`, `num_groups=1`, `step_so04_f12`)
The continuing medium is coupled to 4 simultaneous port options via `S_A` (`role == 0`) and 3 competing continuous actuator populations `P_0, P_1, P_2` (with **Port 3 / Quiet = Rest / Deferral** when no `P_p` crosses threshold `th_act`):

- **Port 0 — Familiar / Predictable:** Delivers `C0 -> C1` (pre-exposed during a brief 10-episode familiarization warm-up so `w_e(A0 -> A1)` is already learned). Low `delta_nov`, `LP ~ 0`.
- **Port 1 — Unfamiliar / Structured-Learnable:** Delivers a novel deterministic pair `C2 -> C3` (initially `w_e(A2 -> A3) = w_init = 0.02`). High initial `delta_nov`, **high Learning Progress** as `ek==8` plasticity learns `A2 -> A3`, then `LP -> 0` once mastered.
- **Port 2 — Random / Unlearnable ("Noisy TV"):** Delivers random pairs `(X_rand, Y_rand)` with `Y_rand != X_rand` from `{0,1,2,3}`. Persistently high `delta_nov`, **zero Learning Progress**.
- **Port 3 / Quiet — Rest / Deferral:** Chosen when all `P_0..P_2 <= th_act`. Zero external stimulus; habituation and metabolic fatigue recover.

Each active engagement episode runs `160` steps (`X` injected at `t_rel = 0..16`, `Y` at `t_rel = 60..76`, settle `77..159`). Between episodes (or during Rest), `P_0, P_1, P_2` evolve continuously; whichever crosses `th_act` initiates the next episode (no external `argmax` or task-ID oracle).

### 3.2 Strictly Local Learning-Progress & Habituation Dynamics
Each actuator population `P_p` (`p in {0, 1, 2}`) receives strictly local corollary-discharge gating (`active_p`):
1. **Two-timescale local prediction error** (updated only when `P_p` is active):
   - `pe_fast[p]` (`alpha_fast = 0.35` per episode / fast continuous leak)
   - `pe_slow[p]` (`alpha_slow = 0.08` per episode / slow continuous leak)
2. **Local Learning Progress:**
   `lp[p] = max(0, pe_slow[p] - pe_fast[p] - lp_deadzone)`
   - When `pe_fast[p]` drops below `pe_slow[p]` (because `ek==8` plasticity is reducing prediction error), `lp[p] > 0`.
   - When error stays flat-high (Noisy TV) or flat-low (Familiar / Mastered), `pe_slow[p] -> pe_fast[p]` and `lp[p] -> 0`.
3. **Local Port Habituation (`hab[p]`) & Global Rest Fatigue (`fat_rest`):**
   - Repeatedly sampling a port with low `lp[p]` increases `hab[p]`, depressing `P_p`.
   - Active sampling increases `fat_rest`, which globally suppresses `P_0..P_2` so the medium endogenously enters **Rest (Port 3)** when no port offers strong `lp[p]`.
4. **Continuous Competition:**
   `P_p` integrates `I_base + g_LP * lp[p] + g_nov * pe_fast[p] - g_hab * hab[p] - g_fat * fat_rest - g_lat * sum_{q != p} P_q + noise_p` with `tanh` nonlinearity and threshold `th_act`.

---

## 4. Mandatory Causal Falsifiers & Strong Baselines

1. **Ablation / Diagnosis (`nu_nov`-only vs `LP + Habituation`):**
   - `nu_nov`-only (`g_LP = 0, g_nov > 0`) must fall into the Port 2 (Noisy TV) trap.
   - `LP + Habituation` (`g_LP > 0`) must selectively prefer Port 1 during learning, avoid Port 2, and achieve higher `w_e(A2 -> A3)` mastery.
2. **Dynamic Shift Test:**
   - **Phase A:** Port 0 (Familiar `C0->C1`), Port 1 (Learnable `C2->C3`), Port 2 (Noisy TV).
   - **Phase B (after Port 1 is learned):**
     - *Condition B1 (New Learnable Port 1b):* Port 0 switches to a new learnable rule `C1->C3` (or Port 1 switches to `C3->C0`), while Port 2 remains Noisy TV. Does the medium endogenously shift to the newly learnable port without jumping into Port 2?
     - *Condition B2 (No Learnable Port Left):* Only Familiar + Noisy TV remain. Does the medium endogenously shift to **Rest (Port 3)** rather than getting trapped in Port 2?
3. **Causal Internal-State Intervention (Identical External World):**
   - Holding the external world and RNG identical at the Phase A/B boundary:
     - Perturb internal `hab[1]` / `lp[1]` (artificial satiation of Port 1) or swap `pe_fast/pe_slow/hab` between Port 0 and Port 1.
     - Verify that port selection causally shifts/reverses.
4. **Strong Baselines:**
   - Uniform Random Policy
   - Fixed Cyclic Policy (`0 -> 1 -> 2 -> 3`)
   - Fixed-Frequency Switching (`0, 1, 2` without Rest)
   - Unconditional Novelty-Maximizing Policy (`nu_nov`-only / `argmax pe_fast`)
