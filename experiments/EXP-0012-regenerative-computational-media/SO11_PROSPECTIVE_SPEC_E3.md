# SO-11 Prospective Freeze Specification — Thrust 3 (`so11_e3_longitudinal_clip.cpp`)

- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `116301..116308` execution).
- **Source File:** `experiments/EXP-0012-regenerative-computational-media/src/so11_e3_longitudinal_clip.cpp`
- **Pinned Public Dataset:** CIFAR-100 20-superclass `pixel_single_zca.bin` (SHA-256 `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`, verified fail-closed at runtime). Strictly disjoint train vs held-out test photographs (15 known entities x 16 train / 8 test + 5 unseen stranger superclasses x 8 test). Standard multiclass Macro-F1 (NOT E58 custom `DiscF1_30`).
- **Discovery Provenance:** Exploratory discovery & refinement on `216301..216304` (`T=50k` + `T=100k` stability check).
- **Sealed Disjoint Roots:**
  - Gamian `T=50,000` (`n=8`, `116301..116308`): primary confirmatory evaluation + `t=25,000` separate-OS-process checkpointing.
  - Gamian `T=100,000` (`n=4`, `116301..116304`): longitudinal observatory horizon check.
- **Exact Frozen Commands (Gamian `g++ 15.2.0`):**
  - Compile: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e3_longitudinal_clip.cpp -o build/so11_e3_longitudinal_clip`
  - Sealed `T=50k` (`n=8`):
    `./build/so11_e3_longitudinal_clip --data-dir "$HOME/sc_so10_e35_cifar100" --seed-start 116301 --n-roots 8 --horizon 50000 --ckpt-roots 2 --out runs/so11_e3_holdout/e3_longitudinal_50k_gamian.json`
  - Sealed `T=100k` (`n=4`):
    `./build/so11_e3_longitudinal_clip --data-dir "$HOME/sc_so10_e35_cifar100" --seed-start 116301 --n-roots 4 --horizon 100000 --ckpt-roots 1 --out runs/so11_e3_holdout/e3_longitudinal_100k_gamian.json`

## Prospective Hypotheses & Falsifiers (Evaluated on `116301..116308`)
1. **H-E3.1 (Longitudinal Bounded Stability Without Scripted Nights):** Over `T=50,000` and `T=100,000` irregular unscheduled ticks (`~80%` silence, zero `is_night` flag), `SC11_LONGITUDINAL_EI` maintains `SeizeFr = 0.000`, `DeadFr <= 0.05`, `QuietFr >= 0.75`, `all_finite = true`, and `os_ckpt_max_diff = 0.0`.
2. **H-E3.2 (Unscheduled Silent Association Gain):** `SC11_LONGITUDINAL_EI` beats `SC11_NO_SILENT_PLAST` on `SilAssoc` by `>= +0.05` at `T=50k` and `>= +0.10` at `T=100k` (honestly acknowledging that exact-memory `KNN_EPISODIC_STORE` and `ONLINE_PROTOTYPE_CENTROID` remain higher on static `SilAssoc` and `KNN` on `MacroF1`, while `KNN` has higher `StrFP`).
3. **H-E3.3 (Same-Photo, Two-Histories Endogenous Divergence on Held-Out Real Photographs):** `SC11_LONGITUDINAL_EI` achieves `RelValGap >= +0.10` and `RelTwinDv >= 0.30` on held-out photographs, exceeding both `SC11_NO_SILENT_PLAST` and `SC11_NO_MOOD` (and `KNN`/`Centroid` at `0.000`), while honestly reporting `UnrlValGap` and `SpecificityGap = RelValGap - UnrlValGap` (falsifier if `RelValGap <= SC11_NO_MOOD` or `RelValGap <= 0.05`).
