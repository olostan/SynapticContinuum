# EXP-0012 SO-16 — Wave 1 Prospective Scientific Specification

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Discovery Seeds:** `2241xx..2244xx` (used for apparatus verification only; zero tuning on holdout)
- **Sealed Confirmation Seeds:** `1241xx..1244xx` (`n = 16` roots for C++ / vision suites, `n = 8` roots for x299 live-LLM suite)

---

## Suite W1A — Experiential-Anchor Commissioning, Preservation & Orthogonal-Residual Capability Expansion (`M5 Pro`)

### Scientific Question
When a continuing medium replaces or upgrades an initial sensory organ (Organ A) with an independently trained, richer sensory organ (Organ B) via a versioned **Experiential Anchor Commons** (unlabeled paired photographs), can a **Dual-Channel Subspace-Preserving + Orthogonal Residual Interface** simultaneously:
1. **Preserve** existing native behavioral competence on unseen photographs without resetting native state or rewriting native memory;
2. **Acquire genuinely NEW perceptual distinctions** that Organ A could not represent (avoiding bottlenecking Organ B down to Organ A's perceptual ceiling);
3. **Retain** durable native competence on those new distinctions even after Organ B is later **replaced by Organ C** (via the same Anchor Commons)?

### Experimental Design (Real Public `CIFAR-100` Photographs)
- **Organs (independently pretrained, cached on M5 Pro):**
  - **Organ A (Coarse / Limited Early Organ):** `ResNet18` (`IMAGENET1K_V1`, `512D`) — or deliberately coarser/downsampled `ResNet18` / `MobileNetV3-Large` (`960D`) vs
  - **Organ B (Richer Upgraded Organ):** `DINOv2-ViT-S/14` (`384D`, self-supervised ViT, zero class labels in pretraining)
  - **Organ C (Third Replacement Organ):** `ViT-B/16` (`768D`, supervised transformer)
- **Task Structure (Disjoint Seen vs Unseen Exemplars, Real Photographs):**
  - **Old Competence (`T_old`, 20 CIFAR-100 Superclasses):** Learned by the native continuum while attached ONLY to Organ A (`ResNet18`). Native weights `W_old` are frozen/preserved across the swap (no reset, no memory rewrite!).
  - **New Distinction (`T_new`, Fine-Grained Intra-Superclass Discrimination):** Within each superclass, distinguish specific fine classes that Organ A separates poorly relative to Organ B (`DINOv2`), OR distinguish a held-out fine-grained target set introduced ONLY during Organ B's tenure!
- **Versioned Experiential Anchor Commons (`K = 256` unlabeled paired images from disjoint calibration split, zero class labels used in alignment!):**
  - Compare 6 commissioning mechanisms:
    1. `DUAL_CHANNEL_ORTHO_RESIDUAL` (ours): Maps Organ B's shared subspace onto Organ A's native port via centered Relative Representations / Ridge on the `K = 256` unlabeled anchors (`P_shared`), **AND** opens an orthogonal residual channel (`P_resid = (I - P_proj) h_B`) into a plastic native expansion pool (`W_new`) so Organ B's novel distinctions are never projected away!
    2. `BOTTLENECK_SHARED_ONLY` (SO-15 `I43` / projection-only): Maps Organ B strictly into Organ A's native port (`P_shared` only, discarding orthogonal residual).
    3. `MOSCHELLA_RELREP_OFFLINE` (Moschella et al. ICLR 2023): Mean-centered cosine Relative Representations against the `K = 256` unlabeled anchors (fixed coordinate-free representation).
    4. `COLD_SWAP_NO_CALIB` (negative control): Random orthogonal projection of Organ B.
    5. `SHUFFLED_ANCHORS` (negative control): Anchor correspondence randomly permuted across the `K = 256` images.
    6. `ORGAN_A_NO_UPGRADE` (ceiling/floor reference): Continuing with Organ A forever (measures the exact Organ A perceptual ceiling on `T_new`).
  - **Phase 3 (Organ B → Organ C Turnover & Retention):** Organ B is withdrawn and replaced by Organ C (`ViT-B/16`) commissioned solely through the same `K = 256` unlabeled Anchor Commons (paired with Organ B's archived anchor activations). Evaluate BOTH `T_old` AND `T_new` immediately after swap (zero new labels!) to measure **durable native retention after Organ B withdrawal**.

### Prospective Hypotheses & Falsifiers (`n = 16`, Sealed `124101..124116`)
- **`H-W1A.1` (Preservation without Reset):** Immediately after `Organ A -> Organ B` swap (zero post-swap labels), `DUAL_CHANNEL_ORTHO_RESIDUAL` retains `>= 0.85` of Organ A's `T_old` accuracy and beats `COLD_SWAP` and `SHUFFLED_ANCHORS` by `>= +0.40`.
- **`H-W1A.2` (New Capability Acquisition Beyond Organ A Bottleneck):** On `T_new` (fine-grained distinctions during Organ B tenure), `DUAL_CHANNEL_ORTHO_RESIDUAL` beats BOTH `ORGAN_A_NO_UPGRADE` by `>= +0.08` AND `BOTTLENECK_SHARED_ONLY` by `>= +0.05` (proving the orthogonal residual channel captures new capabilities that shared-subspace projection discards!).
- **`H-W1A.3` (Post-Withdrawal Retention Across Organ C Turnover):** After withdrawing Organ B and commissioning Organ C (`ViT-B/16`) via unlabeled anchors alone (zero post-swap `T_new` labels), `DUAL_CHANNEL_ORTHO_RESIDUAL` retains `>= 0.70` of its acquired `T_new` gain over `SHUFFLED_ANCHORS` (`>= +0.25` above shuffled).
- **Falsifier:** If `BOTTLENECK_SHARED_ONLY` matches or beats `DUAL_CHANNEL_ORTHO_RESIDUAL` on `T_new`, or if `MOSCHELLA_RELREP_OFFLINE` achieves equal `T_new` without any residual channel, record honestly and narrow the claim.

---

## Suite W1B — Cold-Start Functional Organ Admission, Independent Rotations & Betrayal Recovery (`M5 Pro C++20`)

### Scientific Question
SO-15 Wave 3B achieved synthetic representational alignment under quarantine (`0.6493`) **but `grad_rate = 0.0000` (pure abstention — failed functional admission)** and used a shared `Q_rot` across all 3 channels plus unpaired `NO_ORGAN` RNG streams. Can a clean architectural redesign — with **independent unknown orthogonal rotations `Q_rot[c]` per channel**, **identically paired pre-generated world streams**, **uncertainty/subspace-weighted fusion decoupled from `ev_self`**, and a **CUSUM betrayal/recovery detector** — achieve:
1. **Genuine functional admission (`grad_rate >= 0.60`)** of the aligned truthful organ;
2. **Strict behavioral advantage over `NO_ORGAN_WORLD_ONLY`** (proving the admitted organ genuinely helps native learning, not just zero-poisoning abstention!);
3. **Post-withdrawal durable native advantage** after the admitted organ is disconnected;
4. **Rapid betrayal recovery** when the previously trusted channel flips adversarial and a formerly adversarial channel becomes truthful in Era 2?

### Arms (`n = 16`, Sealed `124201..124216`, Identically Paired World Streams)
1. `FULL_ADMISSION_CUSUM`: Independent `A_ch[c]` alignment + aligned-space redundancy `fcorr_aligned` + absolute-trust graduation gate (`ev[c] > 0.30` with recent-window confirmation) + CUSUM betrayal/recovery reset + precision-weighted fusion into `W_est`.
2. `SO15_QUARANTINE_REPRO` (negative comparator): SO-15 Wave 3B's `ev_self`-coupled gate (expected `grad_rate ~ 0.0`, no gain over `NO_ORGAN`).
3. `NAIVE_ALWAYS_ADMIT` (negative comparator): Admits organ immediately without quarantine/CUSUM (vulnerable to Era-1/Era-2 poisoning).
4. `NO_CUSUM_ABLATION`: Full admission gate but without CUSUM betrayal reset (tests Era-2 recovery).
5. `NO_ORGAN_WORLD_ONLY`: Identical pre-generated world stream, zero organ consultations (exact baseline).
6. `ORACLE_KNOWN_ROTATION` (upper reference): Knows true `Q_rot[c]^T` and true `truth_c`.

### Prospective Hypotheses & Falsifiers
- **`H-W1B.1` (True Functional Admission):** `FULL_ADMISSION_CUSUM` achieves `grad_rate >= 0.60` in both Era 1 and Era 2 (vs `SO15_QUARANTINE_REPRO <= 0.05`).
- **`H-W1B.2` (Functional Behavioral Gain Over `NO_ORGAN`):** `FULL_ADMISSION_CUSUM` beats `NO_ORGAN_WORLD_ONLY` on held-out native prediction `HO_Cos` by `>= +0.05` in Era 1 AND `>= +0.05` in Era 2 (proving useful organ uptake, not abstention!), and beats `NAIVE_ALWAYS_ADMIT` by `>= +0.15` (zero poisoning).
- **`H-W1B.3` (Post-Withdrawal Durable Native Learning):** After disconnecting all organs at the end of Era 1 and Era 2, `W_est` alone retains `>= +0.04` `HO_Cos` advantage over `NO_ORGAN_WORLD_ONLY`.
- **`H-W1B.4` (CUSUM Betrayal Recovery):** In Era 2 (after channel 0 betrays and channel 1 becomes truthful), `FULL_ADMISSION_CUSUM` beats `NO_CUSUM_ABLATION` on Era-2 `HO_Cos` by `>= +0.06` and achieves Era-2 `AdAlg >= 0.60`.

---

## Suite W1C — Patchscopes Adversarial Decomposition: Live LLM Forward Pass vs. Same-Supervision Static Anchor Baselines (`x299 Dual-GPU`)

### Scientific Question
SO-15 Wave 3C showed concept-name-supervised linear Patchscopes (`C=80->20` CIFAR-100) reached `0.9631` AUROC (`Qwen3-4B`, `12.5%`) and `0.8249` (`SmolLM2-1.7B`, `25%`). **Skeptical Challenge:** How much of that AUROC comes from **live LLM forward-pass computation** vs what is already linearly recoverable from the LLM's **static concept-anchor vectors** (zero live LLM forward pass at test time), and how do **sample count** vs **concept coverage** and **1-slot vs 2-slot patching** separate?

### Experimental Design (`Qwen3-4B` on `cuda:0` + `SmolLM2-1.7B-Instruct` on `cuda:1`, `n = 8`, Sealed `124301..124308`)
- **Dataset:** Cached `CIFAR-100` `DINOv2-ViT-S/14` (`100` classes × `8` images, normalized class names `nm.replace("_", " ")`).
- **Head-to-Head Controls (ALL using the EXACT same `C=80` concept-name supervision and ZERO property labels!):**
  1. `PATCHSCOPES_LIVE_2SLOT` (SO-15 W3C replication with normalized names, `12.5%` & `25%` depth).
  2. `PATCHSCOPES_LIVE_1SLOT` (patches ONLY the `"Concept: X."` slot — tests whether attention genuinely reads the injected concept rather than brute-force overwriting `"Is X ..."`).
  3. `STATIC_ANCHOR_COSINE_ZERO_FWD` (**Killer Same-Supervision Control #1**): Maps test image `v -> p_hat = W_cal v` into the LLM's `l_mid` space, then scores each binary property purely by cosine similarity `cos(p_hat, anc_pos) - cos(p_hat, anc_neg)` using the LLM's **static hidden vectors of the 4 property phrases** (ZERO live LLM forward pass at test time!).
  4. `STATIC_ANCHOR_KNN_TEXT_ORACLE` (**Killer Same-Supervision Control #2**): Finds top-$k$ nearest calibration concept anchors to `p_hat` (in `l_mid` space) and averages their known LLM text-oracle margins (ZERO live LLM forward pass on test images — tests pure nearest-neighbor interpolation over the 80 calibration concepts!).
  5. `SCRAMBLED_UPPER_LAYERS` (negative control on `12.5%` and `25%`).
  6. **Matched-Sample Rank vs Coverage Split (`N_cal = 160` fixed!):** Compare `C=20 × 8 imgs/class (160 samples)` vs `C=80 × 2 imgs/class (160 samples)` at `12.5%` depth to cleanly separate **semantic concept coverage** from **raw calibration sample count**!

### Prospective Hypotheses & Falsifiers
- **`H-W1C.1` (Live Forward Pass Value-Add Test):** Test whether `PATCHSCOPES_LIVE_1SLOT` / `2SLOT` beats `STATIC_ANCHOR_COSINE_ZERO_FWD` and `STATIC_ANCHOR_KNN_TEXT_ORACLE` by `>= +0.03` AUROC on held-out classes. *(Explicit falsification: if static KNN or cosine over the same 80 anchors matches or beats live Patchscopes, we honestly report that live Patchscopes at `12.5%–25%` is largely nearest-anchor geometric readout rather than novel upper-layer inference!)*
- **`H-W1C.2` (1-Slot Attention Readout):** `PATCHSCOPES_LIVE_1SLOT` retains `>= 90%` of `PATCHSCOPES_LIVE_2SLOT`'s above-chance AUROC (proving attention reads the injected concept rather than requiring dual-slot overwrite).
- **`H-W1C.3` (Coverage vs Sample Count at Fixed `N=160`):** `C=80 × 2` beats `C=20 × 8` by `>= +0.05` AUROC (isolating semantic concept coverage from sample count).

---

## Suite W1D — Information-Matched Phase vs. 2-Real/Bilinear Showdown & Superposed `CH_I` Fix (`Lenobox C++20`)

### Scientific Question
SO-15 Wave 3A showed `CTC_COMPLEX_PHASE` failed `CH_I = 0.0` on `SUPERPOSED_SHARED_SHEET` (due to an absorbing dead-neuron trap in non-negative `W_se`) and only compared complex phase (`2 floats/neuron`) against magnitude-only `FAIR_RATE` (`1 float/neuron`, discarding phase). Can fixing the absorbing dead-neuron trap (signed `W_se` + centered presynaptic term + unbiased `do_plast=false` choice probe) restore superposed `CH_I`, AND how does `CTC_COMPLEX_PHASE` perform against **strictly byte- and information-matched** `REAL_2D_CONTEXT` and `REAL_BILINEAR_CONTEXT` baselines on both **single-tick causal flip (`CH_I`)** and **downstream behavioral learning utility** (`POST_FLIP_ACC_DELTA`, not unsigned weight norm `WO`)?

### Arms (`n = 16`, Sealed `124401..124416`, Both `DISJOINT` and `SUPERPOSED_SHARED_SHEET`)
1. `CTC_COMPLEX_PHASE`: Complex `z_s` (`2 floats/neuron`) + signed `W_se in [-0.6, 0.6]` + zero-mean presynaptic term + oscillatory phase-coherence gating.
2. `REAL_2D_CONTEXT_GATED` (Information- & byte-matched): Receives BOTH `(Re(z_s), Im(z_s))` (`2 floats/neuron`, zero discarded information!) with context-gated linear readout (2× input weights matching complex phase projection).
3. `REAL_BILINEAR_CONTEXT` (Information-matched bilinear competitor): Receives `(Re(z_s), Im(z_s))` with learned multiplicative bilinear interaction `W_a * ctx_a + W_b * ctx_b`.
4. `PHASE_BLIND_MAGNITUDE` (sanity floor): Magnitude-only `|z_s|`.

### Prospective Hypotheses & Falsifiers
- **`H-W1D.1` (Superposed `CH_I` Fix):** On `SUPERPOSED_SHARED_SHEET`, `CTC_COMPLEX_PHASE` achieves `CH_I >= 0.85` and `CH_S <= 0.15` (fixing SO-15 Wave 3A's `0.0000` dead-neuron failure!) while maintaining `BvH >= +0.75`.
- **`H-W1D.2` (Honest Information-Matched Comparison):** Report exact `BvH`, `CH_I`, and **downstream post-perturbation behavioral utility (`UTIL_DELTA`: change in subsequent held-out accuracy after a single-tick internal perturbation vs sham)** for `CTC_COMPLEX_PHASE` vs `REAL_2D_CONTEXT_GATED` and `REAL_BILINEAR_CONTEXT`. *(Zero bias toward phase winning: if `REAL_2D_CONTEXT_GATED` or `REAL_BILINEAR_CONTEXT` matches `CTC_COMPLEX_PHASE` once information-matched, we treat that as an important scientific falsification of strict phase necessity!)*
