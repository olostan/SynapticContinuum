# EXP-0012 SO-12 Wave 5 — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `117901..117916` execution)
- **Source:** `src/so12_w5_dyadic_society_and_individuality.cpp` (built on frozen `src/sc12_w2_substrates.hpp` `PC_RECIPROCAL` `N=256`)
- **Sealed Seeds:** `117901..117916` (`n = 16` independent dyads for Mode A `dyadic`; `n = 16` genetically identical twin pairs for Mode B `individuality`).

## Scientific Questions & Falsifiers

1. **H5A — Dyadic Reciprocal Society (Two Organisms Becoming Experiences for One Another):**
   - Two independent `PC_RECIPROCAL` organisms (`Org A` & `Org B`, ZERO shared weights, ZERO scripted vocabulary, ZERO external caregiver) co-develop over 640 interactions in a 4-context world. `Org B` perceives ONLY `Org A`'s `R_comm` vocalizations through `Org B`'s own `R_sens`.
   - **Prediction / Falsifier:** `DYAD_PC_RECIPROCAL_FULL` achieves `dyad_acc >= 0.55` (vs chance `0.25`), `dialect_mi_bits >= 1.0`, `b_consistency >= 0.90`, `cross_dyad_dialect_div >= 0.60` (distinct dyads invent distinct arbitrary vocabularies), and `ckpt_os_max_abs_diff == 0.0`, while all 4 causal controls (`DYAD_SHUFFLED_CHANNEL`, `DYAD_MUTED_A`, `DYAD_FROZEN_B`, `DYAD_ONEWAY_NO_FEEDBACK`) collapse near chance (`<= 0.35`).
2. **H5B — Developmental Individuality ("Identical Twins, Identical World, Divergent Self-Chosen Lives"):**
   - Two genetically & developmentally identical `PC_RECIPROCAL` twins enter an identical symmetric two-niche world (`Niche L` vs `Niche R`) and make endogenous Schurger self-initiated niche choices.
   - **Prediction / Falsifier:** `INDIV_PC_FREE_CHOICE` produces `pref_gap >= 0.15`, `self_consistency >= 0.55`, and `ambig_val_div >= 0.03` on the exact same novel ambiguous cue (`ckpt == 0.0`), whereas `INDIV_FORCED_YOKED` (`pref_gap == 0.0, ambig_val_div == 0.0`), `INDIV_NO_PLASTICITY` (`self_consistency <= 0.25, ambig_val_div <= 0.01`), and `INDIV_DETERMINISTIC` (`pref_gap == 0.0, ambig_val_div == 0.0`) fail to produce stable divergent individuality.
