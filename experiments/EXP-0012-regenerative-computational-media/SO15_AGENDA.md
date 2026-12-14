# EXP-0012 SO-15 — Grounded Developmental Intelligence: Scientific Agenda

- **Date:** 2026-12-13
- **Branch:** `experiment/exp-0012-so15-grounded-developmental-intelligence`
- **Base `main` SHA:** `6aac506` (post-SO-14 PR #76 merge)
- **Reserved Fresh Seed Bands:** Discovery `222xxx`, Sealed `122xxx` (disjoint from SO-14's `2201xx..2219xx` and `1201xx..1219xx`)
- **Roadmap Alignment:** Starting status `G1 PROVISIONAL`, `G2 SCOPED / PROVISIONAL`, `G3 PROVISIONAL`, `G4 PARTIAL`, `G5 OPEN`, `G6 NOT ASSESSED`. No gate promotion is assumed in advance; every track targets a specific causal gap rather than benchmark score optimization.
- **Pre-Freeze Adversarial Critique:** Conducted by independent Hydrogen Critic prior to locking track specifications. Key design upgrades adopted directly from critique:
  1. Added **Vector F alternative `I42` (Undifferentiated Multi-Horizon Predictive Consistency)** to challenge our own hand-split organ/world pathway assumption.
  2. Replaced `32×32` CIFAR-100 with **`96×96` STL-10 natural photographs** and added explicit **Noisy-TV irreducible-noise quadrants**, **Border-Pixel Ridge**, and **Sobel Saliency** controls in Track 1B.
  3. Added **Normalized-LMS (NLMS)** to Track 1A's 2×2 optimizer factorial and removed all host-supplied source IDs (`pid`).
  4. Enforced **zero host captioning leakage** and **genuine latent information asymmetry** in Track 2 (x299 live frozen LLMs).
  5. Capped Track 3A (`S^3 × K=2`) as a fast microscopic Metal check with an equal-byte real bilinear baseline, prioritizing Track 3B's hard `BvH(CTC) > BvH(PHASE_BLIND)` utility & yoked mediation test.
  6. Enforced **event-flux-indexed eligibility** (zero wall-clock decay), **10×–100× silent pause invariance**, and **`A→B→A` vs `A→B→C`** signed reinstatement in Track 4.

---

## 1. Disposition of Living Idea Commons Seeds (`I26`, `I29`–`I42`)

| ID | Seed | SO-15 Disposition | Rationale |
|---|---|---|---|
| `I26` | Substrate-independent organ interfaces | **Selected (Track 2)** | Test live frozen `Qwen3-4B` & `SmolLM2-1.7B` `L_mid` continuous bridge under genuine latent information asymmetry & domain-shifted fallibility. |
| `I29` | Temporal validity & experiential reevaluation | **Selected (Track 4)** | Advance to randomized shift schedules, 10×–100× pause invariance, and `A→B→A` reinstatement of the *same* changed relation. |
| `I30` | Phase-multiplexed complex continuum | **Selected (Track 3A/3B)** | Test hybrid `S^3 × K=2` / `T^2 × K=2` orthogonality and embodied utility/mediation. |
| `I31` | Interrupter-capture / facilitation gating | **Maintained (Track 3B)** | Preserve zero-`u_fac` L1–L2 discipline while testing embodied L3→L4 mediation. |
| `I32` | Grounded epistemic caution | **Deferred (verified in SO-14)** | Local-vs-global grounding falsified in SO-14 W4; retained as baseline mechanism. |
| `I33` | CTC phase routing & compositional binding | **Selected (Track 3A/3B)** | Test learned cooperative phase binding (`3A`) and resolve SO-14 C7's negative `BvH` & unmediated direct-STDP L4 bypass (`3B`). |
| `I34` | Stimulus-free endogenous reconsideration | **Superseded by `I37` (Track 4)** | Replacing `d_tau=0.14f` silent drift with strictly zero-clock event-flux covariance. |
| `I35` | Multi-slot latent organ interfaces | **Selected (Track 2)** | Evaluate multi-slot continuous sensory-to-organ ingress with exact capacity-matched adapter controls. |
| `I36` | Higher-dimensional phase manifolds (`S^3`, `T^2`) | **Selected (Track 3A, capped)** | Fast microscopic Metal GPU check of `S^3 × K=2` & `T^2 × K=2` from random init + asynchronous arrival + equal-byte real bilinear baseline. |
| `I37` | Zero-clock cross-context inferential reconsideration | **Selected (Track 4)** | Fix SO-14 W6 online `W_ctx` failure (`Rec%=0.3125`) via event-flux signed surprise covariance + shared-prefix twin natural `W_ctx` transplant. |
| `I38` | Autonomous local plasticity rule search | **Deferred** | External `sep-CMA-ES` does not test endogenous rule evolution; revisit if native meta-plasticity bottleneck emerges. |
| `I39` | Epistemic saccades & predictive organ learning | **Selected (Tracks 1A, 1B, 2)** | Resolve all 4 SO-14 Track E confounds (matched NLMS/RLS optimizer, from-scratch alignment, streaming encoder, downstream behavioral causal intervention) and extend to real natural photographs (`1B`) and live frozen LLMs (`2`). |
| `I40` | Grounded experience & learned epistemic vigilance | **Selected (Tracks 1A, 1B, 2)** | Test correlated false consensus vs independent corroboration, non-stationary informant reliability, and real natural-image active foveation using public datasets (zero private cameras). |
| `I41` | Embodied sensorimotor development & physical lab | **Deferred (No hardware/camera access)** | Explicitly unauthorized in SO-15; Track 1B active foveation (software crop selection on real natural photographs) provides the safe software precursor. |
| `I42` | **NEW (Vector F):** Undifferentiated multi-horizon predictive consistency | **Selected (Track 1A)** | Hydrogen Critic's radical alternative: test whether epistemic vigilance emerges endogenously from fast-vs-slow horizon consistency without hand-split organ/world pathways. |

---

## 2. Parallel Research Portfolio & Fleet Allocation

| Track | Scientific Question | Primary Host | Seed Bands |
|---|---|---|---|
| **Track 1A** | Matched-optimizer epistemic saccades, from-scratch alignment, correlated false consensus, & **`I42` undifferentiated multi-horizon vs hand-split vigilance** | Lenobox (12c) + M5 Pro CPU | Disc `2221xx`, Sealed `1221xx` |
| **Track 1B** | **Real natural photographs (`STL-10 96×96`)** raw-patch active foveation (Noisy-TV rejection, cross-quadrant prediction, correlated-edit vigilance, zero pretrained vision encoder) | M5 Pro (MPS / C++20) | Disc `2222xx`, Sealed `1222xx` |
| **Track 2** | **Live frozen-LLM (`Qwen3-4B` + `SmolLM2-1.7B`)** predictive dialogue with latent information asymmetry, visual-vs-prior conflict on held-out categories, & post-withdrawal retention | x299 Dual-GPU (`cuda:0` 3080 Ti + `cuda:1` 3060) | Disc `2223xx`, Sealed `1223xx` |
| **Track 3A / 3B** | `3A`: `S^3 × K=2` / `T^2 × K=2` random-init hybrid & cooperative binding vs equal-byte bilinear (<=10% budget). `3B`: Embodied CTC `BvH` recovery & yoked L3→L4 mediation | `3A`: M5 Pro Metal GPU; `3B`: Lenobox / M5 Pro CPU | Disc `2224xx`, Sealed `1224xx` |
| **Track 4** | Event-flux zero-clock signed surprise covariance, 10×–100× silent pause invariance, `A→B→A` vs `A→B→C` reinstatement, & shared-prefix natural `W_ctx` transplant vs Bayesian Latent-Cause HMM | M5 Pro CPU + Lenobox | Disc `2225xx`, Sealed `1225xx` |

---

## 3. Standing Scientific Discipline
- Separate discovery (`222xxx`) from prospectively frozen, sealed confirmation (`122xxx`).
- Commit `SO15_PROSPECTIVE_SPEC_<TRACK>.md` **before** running any sealed confirmation.
- Preserve all negative results, falsifications, per-root JSONs, and exact dataset/cache provenance (small-Git policy: bulk datasets in `/tmp/sc15_data`, never committed).
- Reserve dedicated closeout phase for independent Hydrogen adversarial audit, permanent idea capture, and PR preparation.
