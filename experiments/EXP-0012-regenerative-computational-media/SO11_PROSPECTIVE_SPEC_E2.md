# SO-11 Prospective Freeze Specification — Thrust 2 (`so11_e2_targeted_neurogenesis.cpp`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116201..116216` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e2_targeted_neurogenesis.cpp`
- **Discovery Provenance:** Exploratory discovery & `I23` upgrade (protected two-pool synaptic budget + regional PRP + error-targeted critical-period recruitment + quiet-phase 2-hop sprouting) on `216201..216204` (`n=4`, `T=30,000`, 5 eras x 6,000 ticks, zero task-ID oracle).
- **Sealed Disjoint Roots (`n=16` on Lenobox `g++ 15.2.0`):** `116201..116216`.
- **Exact Frozen Command (Lenobox `g++ 15.2.0`):**
  - Compile: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e2_targeted_neurogenesis.cpp -o build/so11_e2_targeted_neurogenesis`
  - Sealed run (`n=16`): `./build/so11_e2_targeted_neurogenesis --seed-start 116201 --n-roots 16 --out runs/so11_e2_holdout/e2_targeted_neurogenesis_lenobox.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116201..116216`, `n=16`)
1. **H-E2.1 (Curing SO-10 E53's Untargeted Neurogenesis Collapse):** Both `TARGETED_NEUROGENESIS_STC` and `TARGETED_NO_SPROUT` beat `E53_RANDOM_NEUROGENESIS` by `>= +0.25` on `HM_RET_PLAST` (with `era1_ret` preserved `>= +0.25` vs E53 collapse `<= +0.10`), and beat `SINGLE_SCALE_PLASTIC_512` by `>= +0.15` on `HM_RET_PLAST`.
2. **H-E2.2 (Curing Fixed-Sheet Era-5 Plasticity Wall vs `STATIC_MUSHROOM_512`):** `TARGETED_NEUROGENESIS_STC` beats `STATIC_MUSHROOM_512` on `era5_plast` by `>= +0.04` while `TARGETED_NO_SPROUT` matches or beats `STATIC_MUSHROOM_512` on `HM_RET_PLAST`. *Honest expectation:* `ONLINE_MLP_EWC_512` is expected to remain ahead on raw `HM_RET_PLAST`, while trailing on 1-hop silent shortcutting (`2hop_1t <= 0.0`).
3. **H-E2.3 (Causal Silent Structural Sprouting):** `TARGETED_NEUROGENESIS_STC` achieves positive paired gains on `silent_sprout_2hop` (`2hop_1t`) over BOTH `TARGETED_NO_SPROUT` (`>= +0.04`) AND `TARGETED_ABLATE_SPROUTED` (`>= +0.04`, zeroing ONLY silence-sprouted synapses right before probe), winning on `>= 12/16` sealed roots. *Honest trade-off monitored:* record whether silent sprouting induces any `era1_ret` trade-off relative to `TARGETED_NO_SPROUT`.
4. **H-E2.4 (Numerical & Homeostatic Safety):** `all_finite = true` across all 8 arms x 16 roots (`128` runs), `dead_neuron_frac <= 0.03`.
