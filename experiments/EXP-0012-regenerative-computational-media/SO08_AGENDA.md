# EXP-0012 SO-08 — Adaptive Research Agenda, Candidate Lineage Plan & Hypothesis DAG

- **Campaign:** `EXP-0012 SO-08` — *"Grow the rules: developmental optimization, adaptive education and integrated continuum"* ([`#60`](https://github.com/olostan/SynapticContinuum/issues/60))
- **Clock:** `T0 = 2026-12-07T15:56:00-08:00` (`23:56:00Z`) · **Heavy Cutoff (`T0 + 360 min`):** `21:56:00 PST` (`05:56:00Z`)
- **Base `main` SHA:** `19ce9f21a56e375a5e363db7ba01670730511d28` (merged SO-07 PR `#59`; 0 bytes diff to all frozen SO-01..SO-07 files)
- **Live Status Path:** `/Users/olostan/.cache/synaptic-continuum/SO08/SO08_STATUS.md`
- **Root ID Allocation (verified 0 collisions across 307 prior run files):**
  - Discovery / Optimization / Pilot Roots: `18001..18999`
  - Untouched Prospective Sealed Holdout Roots: `108001..108999` (`n=8` independent roots per suite, frozen prior to execution)

---

## 1. Mechanistic Starting Point (Diagnosed from SO-07 Code & Literature)

Code-level diagnosis (`diag-homotopy`) resolved the exact SO-07 integration paradox:
1. **Why `E3-ModContinuum` failed (`cutB=-0.0437, s2_rev=-0.0543, flip=-0.0004, quiet=0.38`):**
   - `mod_gain_scale=0.30` was **4.67× weaker** than `E3-CompMod`'s `1.4`, crushed by `global_inh=11.0*mean_pa` + double divisive normalization.
   - `eta_pe_reconsol=1.80` triggered at `last_mean_err > 0.002` (**7.5× lower** than `C1-v2`'s `0.015`) × `eta_mod` up to `3.0`, continuously erasing consolidated `w_cons` during normal mixed acquisition.
   - `speak_margin=0.015 / pre_margin=0.012` (vs `0.035 / 0.030` in `C1-v2`) caused false alarms (`quiet=0.38`).
2. **Why `E3-CompMod` passed transplant (`6/8..7/8`) yet struggled on endogenous cues (`1/8..3/8`, `0/8` hard) and failed regime revision (`s2_rev < 0`):**
   - Fast `m[0..2]` decayed (`0.68^10 = 0.021`) across the 10-step cue→probe gap while slow `m[4..5]` only charged to `21.5%` with zero attractor self-persistence.
   - `Edge::trace` was dead code; during `B1 -> C1_NEW`, `a[C1] - 0.65*pred[C1] >= 0` blocked unlearning while `B1` was on, and `B1 -> C1` was skipped once `B1` turned off.
3. **Literature Grounding (`SO08_LITERATURE_SYNTHESIS.md`):**
   - Compact shared local plasticity + neuromodulation rule basis $\theta \in \mathbb{R}^{18}$ uniting Confavreux (2020/2025) Volterra/Oja terms, Bell/Fairhall (2024) co-evolved timescales, Miconi (2018/2019/2023) Backpropamine/e-prop eligibility × `m(t)` gating, gated PE reconsolidation, `m_slow` attractor persistence, and `Pool_G` engagement-rest coupling.
   - Constrained Quality-Diversity (MAP-Elites) + CMA-ES explicitly handles pleiotropy & degeneracy (Goaillard & Marder 2021; Confavreux 2025) without scalar reward hacking.

---

## 2. Research Hypothesis DAG & Four Parallel Tracks

```mermaid
flowchart TD
    D0["Phase 0: Code Diagnosis + Literature Synthesis + SO-08 Fleet Infra (DONE)"] --> T1
    D0 --> T2
    D0 --> T3
    D0 --> T4

    T1["Track 1: SO08_EvoContinuum (C++ 4k) + Constrained CMA-ES / MAP-Elites + Homotopy Port (Lenobox 12T)"] --> C1["Compare theta_evo vs theta_diff vs theta_hand vs theta_rand + Activity-Matched Controls"]
    T2["Track 2: Differentiable Plasticity / Backpropamine Surrogate (PyTorch MPS on M5) -> Zero-Grad C++ Transfer"] --> C1
    T1 --> L1["Persistent Developmental Lineages (Verified Disk Checkpoint/Fork/Resume + PBT/SPSA vs Unmodified Control Siblings)"]
    C1 --> H1["Prospective Sealed Holdout #1 (108001..108008, t=0 Fresh Growth + Mature Ckpt Split)"]

    T1 --> T3["Track 3: Adaptive Education & Teacher Withdrawal (TSCL vs Fixed/Random + Shuffled Feedback + Novel Post-Withdrawal Worlds)"]
    T3 --> H2["Prospective Sealed Holdout #2 (Post-Withdrawal New-Experience Adaptation + Wrong-Prior Correction)"]

    T1 --> T4["Track 4: Honest Silent Thought Expression (Fresh Disjoint Roots, World-Truth Labels, Train-Only Norm) + Live Async Frozen Qwen3-0.6B"]
    T4 --> H3["Prospective Sealed Holdout #3 (Silent Compositional Exact + Paired Swap + True Abstention + Live Async Qwen)"]
```

---

## 3. Candidate Lineage Plan & Fleet Allocation

| Track | Primary Node | Candidate Lineages / Comparators | Mandatory Anti-Confound Controls (`skeptic` Matrix) |
|---|---|---|---|
| **Track 1 (Evo + Homotopy + Persistent Lineage)** | `lenobox_cpu` (12T) + `m5_heavy` | `Evo-CMAES`, `Evo-MAPElites`, `Persistent-Online-SPSA/PBT`, `Homotopy (alpha: 0->1)` | Hand-tuned `E3-CompMod`/`C1-v2`, Random $\theta$, Fixed-rule, Activity-matched scalar, `alpha=1` ab initio (no homotopy), Unmodified disk-forked control sibling |
| **Track 2 (Differentiable Meta-Learning)** | `m5_heavy` (PyTorch MPS) | `DiffMeta-Backpropamine` ($\theta_{\text{diff}}$ trained via TBPTT + $L_1$, zero-grad transfer to C++ 4k) | Random $\theta$, Hand-tuned $\theta$, `Evo-CMAES` $\theta_{\text{evo}}$, zero-grad fresh-root transfer check |
| **Track 3 (Adaptive Education & Withdrawal)** | `gamian_cuda` / `lenobox_cpu` | `Edu-TSCL` (learning-progress adaptive curriculum + broad delayed modulatory feedback) | Teacher-free, Fixed/Random curriculum (same exposure), Shuffled feedback, Passive replay store, Post-withdrawal brand-new family & wrong-prior correction |
| **Track 4 (Silent Expression & Live Async Qwen)** | `m5_heavy` (MPS Qwen3-0.6B) | Frozen `Qwen3-0.6B` L22 temporal-feature adapter + live async ticking with true abstention | Majority-class, Factored linear, `DECODER_ONLY`, `SHUFFLED_STATE`, `PAIRED_SWAP` (`orig_ok & flipped`), Strictly train-only norm, World-truth labels |

---

## 4. Prospective Multi-Objective Viability Floors (No Scalar Reward Hacking)

A grown rule $\theta^*$ is promoted ONLY if it simultaneously clears viability floors on untouched `108001..108008` from `t=0` (and mature checkpoint reported separately):
- **Consolidation:** `cutB > +0.05` (`idle_sw == 0`, `finite == 1`)
- **Revision w/o Forgetting (S4 Blocker):** `s2_rev > +0.02` AND `s2_a2c2 > 0.15`
- **Endogenous Context + Transplant:** Endogenous cued `ctxA > 0.05 & ctxB > 0.05` (`>=5/8` roots) AND natural unrescaled `CONTEXT_TRANSPLANT > +0.20` (`>=6/8` roots)
- **True Quiet & `Pool_G` Initiative:** `ROUTINE_QUIET >= 0.70` with non-zero causal `Pool_G` silence/replay gating
- **Homotopy ($\alpha=1.0$, zero structured prototype scaffold):** Continuous CLIP/audio `F1 >= 0.55` without live resets
- **Silent Expression & Live Async Qwen:** Held-out silent exact `>= 0.35`, `PAIRED_SWAP >= 0.45`, true abstention `QUIET >= 0.80` (`quiet_fa <= 0.15`), runtime `torch.isfinite == 1`, `idle_sw == 0`

---

## 5. Rolling Schedule (6-Hour Budget)
- **T0..T0+25m (DONE at T0+6m):** Phase 0 orientation, literature, code diagnosis, SO-08 infra, agenda.
- **T0+6m..T0+120m (Epoch 1 — Build & Fast Pilots):** Build & verify `SO08_EvoContinuum` (with disk resume `<1e-6` parity), run fast pilots of CMA-ES/MAP-Elites (`18001..18004`), M5 MPS Backpropamine surrogate, Homotopy $\alpha$-sweep, and Silent Expression diagnostic.
- **T0+120m..T0+240m (Epoch 2 — Deep Discovery, Persistent Lineages & Education):** Run multi-generation CMA-ES + Constrained MAP-Elites + Persistent Online Lineage forks vs control siblings, Adaptive TSCL Education + Teacher Withdrawal, and Live Async Frozen Qwen3-0.6B prototype; skeptical mid-campaign review.
- **T0+240m..T0+340m (Epoch 3 — Prospective Freeze Checkpoints & Sealed `n=8` Holdouts `108001..108008`):** Freeze all winning + competing rule genomes and scripts, execute untouched `108001..108008` holdouts, run fail-closed `so08_analyze.py`.
- **T0+340m..T0+360m (Closeout):** Clean all leases/nodes, generate zero-drift `so08_manifest.yaml`, finalize `SO08_REPORT.md` & `SO09_HANDOFF.md`, open one comprehensive SO-08 research PR (no merge).
