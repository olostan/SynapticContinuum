# EXP-0012 SO-13 — Scientific Agenda: The Continuing Laboratory Organism

- **Charter:** [Issue #73](https://github.com/olostan/SynapticContinuum/issues/73)
- **Branch:** `experiment/exp-0012-so13-laboratory-organism`
- **Base `main` SHA:** `48d009c839a6fb0c0842e3c0d0ad6f651a43eb85` (verified at launch)
- **Campaign Clock (PST / UTC-8):**
  - `T0` (Owner Launch): `2026-12-13T00:49:56-08:00`
  - Target Horizon: `~3h00m` (`~03:50 PST`)
  - Heavy-Work Cutoff: `04:00 PST` (`T0+3h10m`)
  - Hard Maximum Cutoff: `04:49 PST` (`T0+4h00m`, reserving `>=45m` for closeout)
- **Seed Allocation (Verified Disjoint from SO-01..SO-12):**
  - Discovery roots: `219101..219999`
  - Sealed prospective confirmation roots: `119101..119116` (`n=16` independent roots: `119101..119108` on `M5 Pro`, `119109..119116` on `x299`), plus held-out relational family transfer and separate-OS-process checkpoint verification.
- **Hardware & Fleet Discovery:**
  - **M5 Pro (local):** Apple M5 Pro, 18 CPU cores, 64 GiB unified RAM, Apple `clang++`.
  - **x299 (remote SSH):** Intel Core i9-10920X (12c/24t), 61 GiB RAM, Ubuntu Linux, `g++ 15.2.0`, `clang++ 21.1.8`, `nvcc 12.4`, RTX 3080 Ti (12GB) + RTX 3060 (12GB). Note: user `llama-server` (`Qwen3-30B-A3B`) actively occupies ~10.4 GiB on GPU 0 and ~9.7 GiB on GPU 1; we leave `llama-server` undisturbed and utilize x299's 24 CPU threads (with ~57 GiB free RAM) for fast deterministic C++20 workloads alongside M5 Pro. Zero paid cloud compute (`$0.00`).

---

## 1. Central Scientific Question & Hypothesis

> **Can a single continuing native medium develop mutually influencing internal activities across an uninterrupted lifetime, such that internally developed activity causally alters its self-selection of experience, and that self-selected experience durably alters subsequent native dynamics?**

### Why This Is the Right Next Step (Post-SO-12 PI Reconciliation)
SO-12 demonstrated promising isolated mechanisms (`PC_RECIPROCAL`, mushroom-spine protection, fixed-channel dyadic conventions), but the authoritative PI reconciliation exposed critical structural gaps:
1. Prior waves were separate scripted task harnesses sharing a header, not one continuing individual lifetime.
2. SO-12 W3's "competing processes & resumption" relied on a host Boolean (`on_stream1`) and external cue re-presentation, not endogenous competition/resumption.
3. SO-12 W1/W2B's mood transplant flipped an explicit readout rather than an executed behavioral choice that changed future experience.
4. SO-12 W5B's individuality used host-scheduled choice probes and explicit `+0.75/-0.20` chosen/unchosen teaching.
5. Prior checkpoint audits loaded into a second object in the same OS process rather than verifying true separate-OS-process save/restore of native + world + RNG state.

### Literature-Grounded Mechanistic Proposal
We test a minimal, coherent native organism (**`SC13_ORGANISM`**) uniting:
1. **Reciprocal Negative-Feedback Predictive Coding (`R_sens <-> R_deep`):** Fast sensory sheet (`R_sens`) and slow associative sheet (`R_deep`, `N=256`, local E/I, adaptation `b_s, b_d`, zero global $k$-WTA) with predictive error `err_s = a_s - W_ds * a_d` (Rao & Ballard 1999; SO-12 W2B).
2. **Activity-Silent Synaptic Facilitation (`u_fac`):** Presynaptic calcium-like short-term facilitation on `R_deep` recurrent/associative synapses (Mongillo, Barak & Tsodyks 2008, *Science*). When an exogenous interrupter transiently suppresses an ongoing internal activity via local lateral inhibition and phasic LC–NE gain, the suppressed assembly remains *activity-silent* in `u_fac`; as the interrupter subsides and fatigues (`b_d`), background excitability reactivates the facilitated assembly **without any host Boolean or cue re-presentation**.
3. **Offline / Quiet-Interval Associative Consolidation ("Off the Clock, On the Job"):** Following van der Meer & Bendor (2025, *TiCS*) and Gillespie et al. (2021), we treat quiet intervals as *fictive offline consolidation* (`W_dd`, `W_sd`, `W_ds`, `W_val` via two-pool protected plasticity + local synaptic importance `imp_d`) and directly test its causal necessity via `NO_SILENT_PLAST` rather than assuming all replay is online planning.
4. **History-Sensitive Significance & Bounded Native Action Port (`R_act`):** A fixed, disclosed 4-channel engagement port (`ENGAGE_0..3` + `ABSTAIN` silence) driven by learned plastic projections `W_da` from `R_deep` and modulated by tonic homeostatic/interest state (`R_mod`) and local efference habituation. Zero host task labels, zero mandatory action per tick, zero chosen-niche bonus.

---

## 2. Closed Continuous World (`MicrocosmWorld`) & Causal Branching Lifetime

- **Uninterrupted Lifetime (`T = 4,000` ticks, no resets, no trials):** Four independently evolving physical sites (`k = 0..3`) plus ambient precursor/interrupter events arriving on irregular Poisson clocks separated by genuine quiet intervals (`15..55` ticks of zero sensory input).
- **Physical Consequences Only:** Engaging site `k` (`ENGAGE_k`) incurs a small physical energetic cost (making `ABSTAIN` / silence meaningful) and samples site `k`'s current hidden physical state, revealing a latent sensory consequence vector (e.g. a hidden causal partner `M_k -> O_k` or a transient physical affordance/hazard) that is **never observed if the organism abstains or engages elsewhere**.
- **Causal Branching Lifetime Discriminator (Prospectively Specified Eligibility, No Cherry-Picking):**
  - At the first eligible quiet-interval endogenous reactivation tick $t_{\text{fork}} \in [T_{\min}, T_{\max}]$ (roots with no eligible event are logged and counted as attrition, never forced!), we snapshot **full native state + world state + RNG** into paired branches:
    1. `INTACT`: unperturbed continuing lifetime.
    2. `TRAJ_INTERVENE`: **energy-preserving selective displacement** of the emerging endogenous assembly + `u_fac` trace in `R_deep` (exact L2 norm preserved; zero change to current world or exogenous schedule).
    3. `SHAM_MATCHED`: **exact L2-norm, energy-, and update-matched** orthogonal perturbation in `R_deep`.
    4. `YOKED_CROSS_REPLAY`: replays `TRAJ_INTERVENE`'s realized external experience stream into `INTACT` (and `INTACT`'s into `TRAJ_INTERVENE`) with matched timing/compute, separating **exposure-mediated durable change** from **state-conditioned consolidation**.
  - **Link 3 (Choice/Exposure):** Compare post-fork executed engagements (`ENGAGE_k` vs `ABSTAIN`) and realized experience between `INTACT` vs `TRAJ_INTERVENE` relative to `INTACT` vs `SHAM_MATCHED`.
  - **Link 4 (Durable Native Change):** After the experience window, spawn a **separate diagnostic fork** (primary trajectory continues uninterrupted!), run a **120-tick frozen-plasticity washout** to eliminate transient activations & `u_fac`, and test on (a) a **common standardized later observation** and (b) a **held-out relational/compositional probe**!

---

## 3. Honest Ablations & Strong Comparators

1. **Mechanistic Ablations (identical world & organism):**
   - `NO_RECIPROCAL` ($W_{D\to S} = 0$)
   - `NO_FACILITATION` ($u_{\text{fac}} = 0$, tests Mongillo activity-silent resumption)
   - `NO_SILENT_PLAST` (freezes plasticity during quiet ticks, tests offline consolidation)
   - `RANDOM_DRIFT` (rate-matched random engagement policy)
2. **Strong Stateful Comparators (identical sensory vectors, action opportunities, physical signals):**
   - `GRU_ONLINE`: ordinary gated recurrent neural network with online prediction-error + homeostatic eligibility updates and identical 4-channel engagement port.
   - `LP_EXPLORER` (Oudeyer, Kaplan & Hafner 2007): learning-progress intrinsic motivation baseline with associative memory + per-channel prediction-error EMA tracking.

---

## 4. Idea Seeds Considered, Selected, and Deferred

| Seed | Disposition | Rationale |
|---|---|---|
| **I22** (Endogenous itinerancy, mood, volition) | **Selected (revised)** | Core local E/I, tonic modulation, efference habituation, extended with activity-silent `u_fac` to eliminate W3's host Boolean & cue re-presentation. |
| **I27** (PC_RECIPROCAL + mushroom protection) | **Selected (tested)** | Candidate reciprocal medium tested directly against `NO_RECIPROCAL`, `GRU_ONLINE`, and `LP_EXPLORER`. |
| **I10** (History-sensitive diversity) | **Selected** | Core test: same later observation produces different native response/choice after different self-selected experience histories. |
| **I12** (Intrinsic exploration) | **Selected (comparator)** | Operationalized honestly via Oudeyer et al. (2007) `LP_EXPLORER` comparator. |
| **I26** (Organ interfaces / LLM bridge) | **Deferred** | Per charter #73: native-only operation is the default; defer LLM/calibration work to focus on one coherent native-life discovery. |
| **I25** (Dyadic communication / babbling) | **Deferred** | Deferred until single-organism continuing lifetime and self-selected experience loop are cleanly established. |
| **I23** (Adult neurogenesis) | **Deferred** | Static `N=256` protected substrate is simpler and already matched neurogenesis in SO-11 E2. |
| **New Seed I28 (Candidate)** | **To be captured** | Activity-silent synaptic facilitation (`u_fac`) + causal branching lifetime discriminator for endogenous interruption/resumption and closed-loop experience selection. |

---

## 5. Roadmap Stage / Gate Alignment

- **Current Gates (Authoritative PI Reconciliation):** G1 `PROVISIONAL`, G2 `SCOPED / PROVISIONAL`, G3 `PROVISIONAL`, G4 `PARTIAL`, G5 `OPEN`, G6 `NOT ASSESSED`.
- **SO-13 Target:** Strengthen **G2** (genuine endogenous choice, interruption/resumption without host Boolean, causal closed-loop experience selection) and establish the first honest **G6 precursor** (one uninterrupted continuing lifetime with read-only observatory and true separate-OS-process checkpoint/restore of native + world + RNG). No gate will be promoted without scoped sealed evidence.
