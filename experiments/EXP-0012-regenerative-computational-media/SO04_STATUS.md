# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch:** `experiment/exp-0012-so04-integrated-medium`
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~3 min` elapsed / `~357 min` remaining (`Epoch 0: Orientation, Forensics & Apparatus Hardening`)
- **Hardware Verified:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, Metal 4 GPU; heavy working-set cap `<= 40 GiB`)
- **Current Health:** Clean, `0` active heavy jobs, `0` swaps.

---

## 1. Independent Scientific Assessment & Critique of Prior Framing

Before launching discovery, here is my independent assessment of where SO-03 left the science, what we may be overlooking, and where I challenge the PI's framing:

1. **Critique of the "STP Amplitude Tradeoff" Framing (Persistence vs. Responsiveness vs. Consolidation):**
   - SO-03 and the PI handoff frame the `P1` vs `P2` conflict primarily as a **synaptic transmission amplitude tradeoff** on `ek==8` (fast `x_stp` breaks limit cycles but cripples G4 offline replay; slow `rep_e` preserves G4 replay but fails `t_wait=0` probes).
   - **Independent Hypothesis:** This conflates **two mechanistically distinct failure modes** in `Aged_INTACT`:
     1. *Rival preemption* (an endogenous assembly `k != br` is already firing or about to fire via `endo_in + inter_drive`), and
     2. *Self-refractoriness* (the probed assembly `br` itself just fired, so its somatic fatigue `q` and recovery `v` block a 16-step sensory cue before `q/v` recover).
   - Using global `e_slow`-gated STP (`P1`) to solve rival preemption is a blunt hammer that inevitably degrades silent `X -> Y -> Z` replay even when there is **zero sensory competition**. Conversely, if we separate:
     - **Sensory-onset / mismatch-gated local competition** (suppressing *only* competing endogenous/recurrent drive when a local sensory mismatch arrives, leaving silent replay at 100% full strength and sparing `X`'s eligibility trace during `X -> Y` training), AND/OR
     - **Heterogeneous fast/slow functional subpopulations** or **local dendritic cue persistence** (allowing a cue arriving during `br`'s somatic refractory tail to persist locally or ignite a fast-recovering subpopulation without any `sens_gate`),
     we may break the P1/P2 tradeoff rather than merely compromising between them.
2. **Critique of `Track D` & `BG_B` Adaptation Attribution:**
   - SO-03's `ablation65k` showed `P2_no_bg_adapt` jumped from `0.391` to `0.656` on Track D while `M5_REF` hit `0.8125` at `256k`, yet both suffered from high `false_alarm_w` (`0.531–0.625`).
   - **Diagnosis:** `bg_b_base` subtraction shifted `ctx_sig`, rotating Org B's receptive angle `psi = b_base_ang + b_ctx_rot_gain * ctx_sig` away from the fixed `(k*+1)%4` motor map; meanwhile, high `false_alarm_w` shows the medium often harvests `Z` by cycling through all states rather than selectively acting on `Z`. True grounded utility requires **both** non-brittle Org B readout/context reception **and** selective non-cycling action (`first_move_z > false_alarm_w`).
3. **Measurement Validity Must Precede New Claims:**
   - SO-03's `G2` replay (`+0.35` artificial boost to `role 12` `m`) and unequal-dose pulse test (`34×0.50` vs `3×0.95`) are blocked for history-conditioned reception / temporal transform claims.
   - SO-03's `G4` runner still uses `CUT_BG_TO_A` during `550`-step training ITIs, `ablation65k`/`256k` skip G1 `cut_bg`/`rescue_bg` while exporting default `0`/`true`, `step_so03` only checks `isfinite` on 5 of 14 mutable fields, `long50k` uses separate 10k-window detectors, and `Family C` `NoPlast` couples `Pool_A` and `Pool_B` plasticity while resetting fast state between probes.
   - We will harden the `SO04` apparatus upfront in parallel with forensic diagnostics and literature synthesis so **every** SO-04 discovery and validation run is fail-closed and machine-readable from minute 1.

---

## 2. Provisional Rolling-Epoch Agenda & Alternate Routes

- **Epoch 0 (`10:15–10:40`):** Parallel Hydrogen medium swarm:
  1. `diag-forensics`: Decompose exact `(t_wait, br)` failure modes of `Aged_INTACT` on `M5_REF`, `P1`, `P2`, `P2_no_bg_adapt` (`16k`/`65k` discovery seeds `4001..4002`), measure 100% full-law G4 baseline behavior, and measure natural endogenous `BG_B` `m` spread for true factorial G2.
  2. `lit-theorist`: Targeted web literature search + mathematical synthesis of 3–4 genuinely distinct mechanism families (heterogeneous fast/slow populations, dendritic cue persistence / mismatch-gated competition, winnerless competition / heteroclinic metastability, and causal fluid assemblies).
  3. `apparatus-builder`: Build hardened `src/so04_apparatus.hpp`, `src/so04_runner.cpp`, `src/so04_tests.cpp` preserving all 6 portfolio references and fixing all G2/G4/50k/TrackD/isfinite/JSON invariants.
  4. `fluid-analyst`: Design & harden `src/so04_fluid_apparatus.hpp` (isolated Oja ablation, continuous no-reset lifetime, selective emergent-assembly perturbation, matched-dose transform, per-root JSON).
- **Epoch 1 (`10:40–12:00`):** Fast `16k` discovery (`4001..4004`) across 3–4 distinct mechanism families aiming to reconcile `Aged_INTACT` (positive `min_a`, ZERO `sens_gate`) + `100% full-law G4` (`U_A`, `U_B`) + true endogenous `G2` + dynamical diversity (`H_shuf` transition entropy) + non-cycling `Track D`.
- **Epoch 2 (`12:00–13:30`):** `65k` discovery & integration of top candidates; in parallel pursue **Route B (Fluid Ecology Causality)** and evaluate whether **Route C (Metal 4 Long-Horizon Equivalence)** provides net scientific throughput gain for `65k`/`256k`/`50k`.
- **Epoch 3 (`13:30–14:30`):** Independent skeptical pre-freeze audit, unit tests, freeze Checkpoint #1 (`SO04_SPEC.md`), and run fresh untouched sealed holdouts (`>= 99701`, genuinely novel non-overlapping permutations/cycles).
- **Epoch 4 (`14:30–15:45`):** Reassess Checkpoint #1; reopen discovery on exposed roots to push the strongest unresolved frontier (e.g., `50k` mature responsiveness, fluid G4/causality, or second unified freeze on fresh roots `>= 99801`).
- **Epoch 5 (`15:45–16:14`):** Final skeptical audit, programmatic table generation, SHA256 manifest, final report & handoff.

---

## 3. Candidate Portfolio (6 Preserved References + SO-04 Candidates)

| Candidate | Status | Scope / Notes |
|---|---|---|
| `M5_REF` | Immutable Reference (SO-02) | Preserved bit-exact; strong G4 `UA`/`UB` & 256k Track D (`0.812`), poor `Aged_INTACT` (`0.563`), `H_shuf` lock-in |
| `SO03_P1_ModSTP` | Immutable Reference (SO-03) | Strong partial `Aged_INTACT` (`0.781` 65k, `0.875` 256k), `23×` `H_shuf` bias reduction; G4 null, 3/4 neg `min_a` |
| `SO03_P2_BGAdapt` | Immutable Reference (SO-03) | `65k` G4 `UA=+0.424, UB=+0.174`, `50k` continuity; `bg_b_base` hurt Track D (`0.391`) & not needed for `UB` |
| `P2_no_bg_adapt` | Immutable Reference (SO-03) | `65k` G4 `UA=+0.486, UB=+0.187`, Track D `0.656` (but `fW > fZ`); poor `Aged_INTACT` |
| `SO03_P3_TwoPoolGen` | Immutable Reference (SO-03) | Weak generalist compromise |
| `SO03_C_Fluid` | Immutable Reference (SO-03) | Exploratory non-hardwired `C2_v4` + `TrackC_Hybrid`; needs isolated Oja & continuous lifetime |
| *(SO-04 candidates)* | Pending Epoch 0–1 | To be populated as discovery runs complete |

---

## 4. Next Investigations (If Time Allows) & Checkpoint

- **Immediate Choice:** Launch Epoch 0 4-worker Hydrogen medium swarm (`diag-forensics`, `lit-theorist`, `apparatus-builder`, `fluid-analyst`) — estimated ~20 min wall time, lightweight CPU probes only.
- **Last Safe Checkpoint:** Base `main` `48882e29574d7bde1bcf38d4aa5ef133875ff454` on branch `experiment/exp-0012-so04-integrated-medium`.
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
