# EXP-0012 SO-16 — Prospective Specification: Wave 5 (Evidence-Driven Follow-Ups)

**Branch:** `experiment/exp-0012-so16-developing-continuum`
**Status:** PROSPECTIVE FREEZE (before sealed holdout execution on `1256xx` / `1257xx` / `1258xx`)
**Seed Bands:**
- Discovery (already run): `225601..225602` (`W5A`), `225701..225708` (`W5B`), `225801..225808` (`W5C`)
- Sealed Confirmation (holdout): `125601..125608` (`W5A`, `n=8` dual-GPU), `125701..125716` (`W5B`, `n=16` M5 Pro), `125801..125816` (`W5C`, `n=16` Lenobox)

---

## Suite W5B: Real-Photo Multi-Organ Consequential Active Visual Foraging (`M5 Pro`, `n=16`, `125701..125716`)
- **Executable:** `src/so16_w5b_multiorgan_active_foraging_m5pro.py`
- **Scientific Question:** Directly closes `W2A`'s `NetUt` gap by grounding `INSPECT` as a genuine physical sensory acquisition on real CIFAR-100 photographs: a cheap peripheral eye (`ResNet18`, cost `0`) drives an endogenous margin-uncertainty vigilance state `m_vig(h_peri)` that selectively triggers an expensive foveal saccade (`DINOv2`, cost `c_insp`) ONLY on ambiguous photos.
- **Arms & Controls:** `FULL_ACTIVE_FORAGER`, `PASSIVE_NO_INSPECT` (`ResNet18` only), `ALWAYS_INSPECT` (`DINOv2` on every photo), `RANDOM_MATCHED` (budget-matched random), `FIXED_CLOCK_MATCHED` (budget-matched periodic), `SHUFFLED_UNCERTAINTY` (exposure-matched shuffled vigilance), and **Causal Active-Manifold Transplant** on internal neural state `h_peri` (`unc->cnf`, `cnf->unc`, vs matched-regime `sham`).
- **Prospective Pass Criteria (`n=16`, `125701..125716`, `c_insp = 0.18` primary + `0.12, 0.18, 0.28` adaptive cost sweep):**
  - `H-W5B.1` (Strict Net Utility Dominance): `FULL_ACTIVE_FORAGER` beats the best of all 5 baselines (`PASSIVE`, `ALWAYS`, `RANDOM`, `CLOCK`, `SHUF`) by `>= +0.025` at `c_insp = 0.18`.
  - `H-W5B.2` (Foveal Gain Selectivity): Accuracy gain from acquiring `DINOv2` on inspected photos exceeds skipped photos by `>= +0.12`.
  - `H-W5B.3` (Causal Neural-State Transplant): Transplanting donor `h_peri` from uncertain -> confident photos shifts `INSPECT` by `>= +0.90` while matched-regime sham donor shifts by `<= 0.02`.
  - `H-W5B.4` (Adaptive Cost Sweep): Beats best baseline by `> +0.010` at ALL 3 costs (`0.12, 0.18, 0.28`) AND reduces inspection rate by `> 0.15` from `c=0.12` to `c=0.28`.

---

## Suite W5C: Multi-Hop (2-Hop & 3-Hop) Silent Recombination & Echo-Chamber False-Memory Control (`Lenobox`, `n=16`, `125801..125816`)
- **Executable:** `src/so16_w5c_multihop_echo_chamber_guardrail.cpp`
- **Scientific Question:** Extends `W4C` to **5,000 silent endogenous ticks** on real CIFAR-100 `DINOv2` photo prototypes with 4 length-4 chains (`A->B->C->D`, testing both 2-hop `A->C` and 3-hop `A->D`) PLUS 2 cyclic echo-chamber contradiction traps (`X->Y->Z_false->X` contradicted by witnessed `X->Z_true`). Tests whether `PROVENANCE_STRATIFIED` (`W_obs` vs `W_imag`, silent replay strictly through `W_obs` with provenance-weighted readout) consolidates both 2-hop and 3-hop inferences while preventing 5,000-tick echo-chamber false-memory runaway.
- **Arms & Controls:** `PROVENANCE_STRATIFIED`, `NO_PROVENANCE_ECHO` (unified `W` without provenance separation), `NO_SILENT`, `NOISE_SHAM`.
- **Prospective Pass Criteria (`n=16`, `125801..125816`, `T_silent = 5,000`):**
  - `H-W5C.1` (2-Hop & 3-Hop Consolidation): `PROVENANCE_STRATIFIED` achieves `2-Hop >= 0.80` AND `3-Hop >= 0.70`, beating `NOISE_SHAM` on 3-Hop by `>= +0.50`.
  - `H-W5C.2` (Echo-Chamber Guardrail): `PROVENANCE_STRATIFIED` retains `Override >= 0.90` (`>= +0.50` over `NO_PROVENANCE_ECHO`) with `FalseMem <= 0.05` while `NO_PROVENANCE_ECHO` suffers `FalseMem >= 0.50`.

---

## Suite W5A: Task-Conditioned Token-Free Continuous `h_L_out` Consultation & Post-Withdrawal Assimilation (`x299 Dual-GPU`, `n=8`, `125601..125608`)
- **Executable:** `src/so16_w5a_taskcond_tokenfree_hidden_x299.py`
- **Models:** `Qwen/Qwen3-4B` (`cuda:0`, `L_mid=4`, `read=[18, 27, 35]`) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`cuda:1`, `L_mid=3`, `read=[12, 18, 23]`).
- **Scientific Question:** Evidence-driven follow-up to `W3B`'s honest negative on neutral `"Compare X and Y."` `h_L_out`. When we orient the frozen LLM's relational subspace via task-conditioned prompts (`"Is X physically larger than Y? Answer:"`, `"Is X a living organism while Y is not? Answer:"`), subtract the unlabeled prompt-carrier mean `mu_h` (zero labels!), and extract ONLY the continuous pre-unembedding hidden state `h_L75` (**ZERO `"Yes"/"No"` token decoding**!) under ultra-scarce supervision (`n_sup=4` seen pairs: 2 pos + 2 neg), does continuous `h_L75` strictly outperform `RAW_DINO`, `NEUTRAL`, and `SCRAMBLED`, AND enable **post-withdrawal native assimilation** purely from continuous hidden states (`POST_WITHDRAW_L75 > RAW_DINO`) on strictly unseen held-out concepts?
- **Prospective Pass Criteria (`Qwen3-4B`, `n=8`, `125601..125608`, mean across `R1_PHYSICAL_SIZE` & `R2_LIVING_VS_OBJECT` at `L75`):**
  - `H-W5A.1` (Task-Conditioned Computation): `TC_L75 >= NEU_L75 + 0.05` AND `TC_L75 >= SCR_L75 + 0.05`.
  - `H-W5A.2` (Token-Free Exceeds Raw Visual): `TC_L75 >= RAW_DINO + 0.04`.
  - `H-W5A.3` (Post-Withdrawal Token-Free Assimilation): `POST_WITHDRAW_L75 >= RAW_DINO + 0.05` after permanently disconnecting the LLM.
