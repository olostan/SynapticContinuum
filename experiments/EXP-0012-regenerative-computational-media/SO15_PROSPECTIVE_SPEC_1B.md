# SO-15 Prospective Specification — Track 1B: Lifelong Replaceable Pretrained Vision Organs, Spatial Active Foveation & Epistemic Vigilance on Real Imagenette2-160 Photographs

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_track1b_replaceable_vision_organs.py`
- **Dataset Recipe:** `configs/datasets/imagenette2_160_recipe.json` (real public `Imagenette2-160` natural photographs, SHA-256 `64d0c485...`; frozen `ResNet18` `layer4` 512D Organ A + frozen `MobileNetV3-Large` `features` 960D Organ B; ZERO classification logits, ZERO host class labels fed to native medium).
- **Target Host & Seed Band:** M5 Pro (Apple Silicon MPS feature extraction + NumPy native continuum), `n = 16` independent roots (`122201..122216`, strictly disjoint from discovery `222201..222208`).
- **Output Artifact:** `runs/so15_sealed/track1b_replaceable_vision_organs_m5pro.json` (with full `per_root` records).

## 1. Scientific Questions & Prospective Hypotheses

1. **`H-1B.1` (Zero-Reset Cross-Architecture Sensory Organ Replacement via Unlabeled Coexistence):**
   - A single continuing native continuum (`D_NAT=128`, local NLMS/Hebbian) learns grounded visual-consequence associations in Phase 1 exclusively through Organ A (`ResNet18` 512D). In Phase 2, incompatible Organ B (`MobileNetV3-Large` 960D) coexists with Organ A on 400 **unlabeled** natural photographs, aligning its local receptive port `R_B` solely against the continuum's ongoing endogenous activity `h_A` (zero labels, zero `W_val` change, zero reset). In Phase 3, Organ A is completely detached.
   - **Prospective criterion:** `CONTINUUM_COEXIST_SWAP` achieves zero-shot held-out accuracy `>= 0.80` (10-way chance `0.10`) through Organ B alone — beating `NO_OVERLAP_COLD_SWAP` (`< 0.15`), `SHUFFLED_COEXISTENCE` (`< 0.15`), and external `RAW_PIXEL_COMPARATOR` (`< 0.30`) by `>= +0.50`, while retaining `>= 90%` of `SAME_MODEL_SHAM_SWAP`.
2. **`H-1B.2` (Spatial Active Foveation & Noisy-TV Rejection on Real Photograph Grids):**
   - Over 4 spatial activation quadrants from Organ A (`3` real + `1` randomly placed irreducible white-noise Noisy-TV quadrant):
   - **Prospective criterion:** `LP_ACTIVE_FOVEATOR` (reducible learning progress) visits the Noisy-TV quadrant `< 0.15` (strictly below `PASSIVE_RANDOM ~ 0.25` and `RAW_SURPRISE_NOISY_TV > 0.35`) and achieves higher held-out consequence accuracy than both `PASSIVE_RANDOM` and `RAW_SURPRISE_NOISY_TV` (`>= +0.40` over `RAW_SURPRISE_NOISY_TV`).
3. **`H-1B.3` (Correlated-Organ Epistemic Vigilance on Real Photographs):**
   - When continuing Organ B coexists with 2 correlated misleading organs sharing a non-invertible wrong-class photograph distractor:
   - **Prospective criterion:** `I42_MULTI_HORIZON` assigns `Trust0 >= 0.85` to truthful Organ B and achieves `HO_Acc >= 0.80`, beating `UNIFORM_ORGAN_FUSION` (`< 0.40`) by `>= +0.40`.

## 2. Falsifiers
- Falsified if `CONTINUUM_COEXIST_SWAP` fails to exceed `0.80` zero-shot held-out accuracy after Organ A detachment or fails to beat `SHUFFLED_COEXISTENCE` by `>= +0.50`.
- Falsified if `LP_ACTIVE_FOVEATOR` gets trapped by the Noisy-TV quadrant (`NoisyTV >= 0.20`).
- Falsified if `I42_MULTI_HORIZON` fails to separate truthful Organ B (`Trust0 < 0.85`) or fails to beat `UNIFORM_ORGAN_FUSION` by `>= +0.40`.
