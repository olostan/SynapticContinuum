# EXP-0012 SO-13 Wave 4 — Prospective Frozen Specification: Nonlinguistic Pairwise Relational Geometry Transfer (RKD) & Defeasibility

- **Status:** **PROSPECTIVELY FROZEN PRIOR TO WAVE 4B SEALED RUNS**
- **Provenance:** Directly resolves Wave 3B's honest prospective falsification of global scalar trajectory transfer (`d54eb26`) by testing Wave 3A's mechanistic prediction: pairwise nonlinguistic relational geometry ($R_{ij}$ at Pre-Linguistic Layer `85%` vs Final Linguistic Bottleneck Layer `100%`) as a soft sparse associative connection prior on `W_dd` (I09/I11), with **complete LLM withdrawal** before any physical valence experience.
- **Wave 4A Extracted Relational Matrices (3 Models / 2 Families / 2 Hosts, Zero Runtime Language):**
  - `Qwen/Qwen3-0.6B` (`L24/28` vs `L28/28`, M5 Pro MPS: `fam_sep +0.5256 vs +0.4656`, `w4a_rkd_qwen3_06b_m5pro.json`)
  - `Qwen/Qwen3-4B` (`L31/36` vs `L36/36`, x299 RTX 3080 Ti: `fam_sep +0.5366 vs +0.4650`, `w4a_rkd_qwen3_4b_x299.json`)
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`L20/24` vs `L24/24`, x299 RTX 3060: `fam_sep +0.5583 vs +0.5292`, `w4a_rkd_smollm2_17b_x299.json`)
- **Wave 4B Frozen Source:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so13_w4_relational_organism.cpp`
- **Disjoint Sealed Seed Allocation (`n = 16` independent roots, zero overlap with Discovery `219xxx` or Waves 1–3):**
  - `119601..119608` (`n = 8`) on **M5 Pro** (Apple `clang++ -O3 -std=c++20`)
  - `119609..119616` (`n = 8`) on **x299** (`g++ 15.2.0 -O3 -std=c++20`)

---

## Prospective Hypotheses & Falsifiers (Wave 4B, Pooled `n = 16`)

### H-W4.1 — Nonlinguistic Relational Prior Transfers Physical Experience to Unseen Situations After Complete Teacher Withdrawal
- **Claim:** After an uninterrupted continuing lifetime (`T = 3,200` ticks) experiencing physical consequences ONLY on 8 `exp` situations (with LLM 100% withdrawn before any `h_phys`), `RKD_QWEN4B_L85` and `RKD_SMOLLM2_L85` achieve higher post-washout pure-weight valence separation (`held_val_gap`) and voluntary action-drive separation (`held_behav_gap`) on the 8 strictly held-out unseen orthogonal situations than BOTH `RKD_SHUFFLED` (matched weight distribution, permuted relations) and `NATIVE_SCRATCH` (zero prior), with `16/16` `finite_ok = true` and `maxWR < 0.05`.
- **Pass Criteria:** Both `RKD_QWEN4B_L85` and `RKD_SMOLLM2_L85` achieve `held_val_gap >= RKD_SHUFFLED + 0.030` AND `held_val_gap >= NATIVE_SCRATCH + 0.045`, with `held_behav_gap > RKD_SHUFFLED`.
- **Falsifier:** `held_val_gap <= RKD_SHUFFLED + 0.015` or `maxWR >= 0.05`.

### H-W4.2 — Defeasibility: Native Lived Experience Overrides Contradicted Inherited Priors (`VISION.md`)
- **Claim:** When a held-out situation from a hazardous LLM family actually delivers contrary safe physical experience (`+0.65`) across 6 brief continuing encounters, the native organism overrides the inherited prior (`override_acc >= 0.90`, `override_shift > +0.30`).
- **Falsifier:** `override_acc < 0.75` (rigid prior lock-in).

### H-W4.3 — Pre-Linguistic Layer 85% vs Final Linguistic Bottleneck Layer 100% (Honest Comparative Test)
- **Evaluated Without Bias:** Compare `RKD_QWEN4B_L85` vs `RKD_QWEN4B_L100` and `RKD_SMOLLM2_L85` vs `RKD_SMOLLM2_L100` directly on `held_val_gap` and `held_behav_gap`. Also compare `RKD_Q4_NO_SILPLAST` to isolate whether offline quiet plasticity is needed for held-out transfer or for prior override (`override_shift`).
