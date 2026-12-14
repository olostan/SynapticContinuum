# EXP-0012 SO-16 — Wave 3 Prospective Scientific Specification (Evidence-Driven)

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Evidence Provenance:**
  - **W3B** branches directly from Sealed `W2B` (`Qwen3-4B` post-withdrawal denoising distillation `0.9080 / 0.9868`), testing (1) grounded epistemic vigilance against a **fallible/domain-hallucinating LLM organ** with only `6` (`3.75%`) scarce grounded world pairs, and (2) **token-free / question-free** continuous upper-layer hidden-state readout (`h_L_out` from neutral `"Compare X and Y."`) vs scrambled upper layers and raw `DINOv2`.
  - **W3C** unifies SO-16's verified mechanisms into **ONE uninterrupted longitudinal continuing individual (`15,000` ticks across 5 eras)** on **real CIFAR-100 multi-organ photographs (`ResNet18 -> DINOv2 -> ViT-B/16`)**:
    1. **Versioned Backward-Compatible Living Anchor Commons (`v1` childhood 128 anchors untouched + `v2` adult 128 anchors appended during Organ B)** — directly operationalizing the owner's `experiential-anchor-organ-commissioning.md` versioning principle;
    2. **Local Contradiction-Unfreezing Elastic Metaplasticity** (consolidating `W_star` & `omega` during coherent learning for Era-2 noise immunity, while running a per-neuron local CUSUM on sustained negative prediction-target correlation `-corr` to unfreeze `omega` and surge plasticity during Era 4's abrupt `I29` contingency reversal — solving EWC's reversal lock-in!);
    3. **Mid-life disk checkpointing (`t = 7,500`) verified `0.0` bit-exact against an uninterrupted `15,000`-tick reference lifetime**.
- **Sealed Confirmation Seeds:** `W3B`: `125001..125008` (`n=8`, x299 Dual-GPU), `W3C`: `125101..125116` (`n=16`, Lenobox 12c).

---

## Suite W3B — Fallible/Hallucinating LLM Epistemic Vigilance & Token-Free Hidden Readout (`x299 Dual-GPU`, `n=8`, `125001..125008`)
- **Prospective Hypotheses:**
  - `H-W3B.1` (Reject Hallucination): On the inverted/hallucinating domain (`R1_HALLUC`), `R1_HALLUC_vigilant` beats `R1_HALLUC_naive` by `>= +0.35` AUROC after LLM withdrawal with `R1_HALLUC_trust <= 0.05`.
  - `H-W3B.2` (Absorb Truth): On the truthful domain (`R2_TRUTH`), `R2_TRUTH_vigilant >= R2_TRUTH_world_only` with `R2_TRUTH_trust >= 0.50` (`Qwen3-4B`).
  - `H-W3B.3` (Token-Free vs Scrambled + Raw Visual Comparator): Test whether `tokenfree_h_out` beats `tokenfree_scrm` by `>= +0.10` AUROC AND honestly report its gap relative to `tokenfree_raw_dino` (zero-LLM visual baseline).

## Suite W3C — 15,000-Tick Uninterrupted Developing Individual Lifetime Across 3 Replaceable Organs (`Lenobox`, `n=16`, `125101..125116`)
- **Prospective Hypothesis:**
  - `H-W3C.1`: `CONTINUUM_FULL` (`v1+v2` growing anchor commons + local CUSUM-unfreezing elastic metaplasticity) achieves higher 7-milestone composite than ALL 4 ablations (`ABL_NO_ORTHO_RESIDUAL`, `ABL_FIXED_FAST_PLAST`, `ABL_FIXED_SLOW_PLAST`, `ABL_ONLINE_EWC`) by `>= +0.015` AND achieves `0.0` mid-life checkpoint diff vs the uninterrupted reference lifetime.
