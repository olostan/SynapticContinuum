# SO-15 Prospective Specification — Wave 3B: Self-Bootstrapped Cold-Start Organ Maturation Without Poisoning (Resolving Track 1A `H-1A.3` Failure)

- **Status:** PROSPECTIVELY FROZEN PRIOR TO SEALED EXECUTION
- **Implementation:** `src/so15_wave3b_coldstart_organ_maturation.cpp`
- **Target Host & Seed Band:** Apple M5 Pro (`clang++ -O3 -std=c++20 -pthread`), `n = 16` independent roots (`123201..123216`, disjoint from discovery `223201..223216`).
- **Output Artifact:** `runs/so15_sealed/wave3b_coldstart_organ_maturation_m5pro.json`

## 1. Prospective Hypotheses
1. **`H-W3B.1` (Zero-Poisoning Cold-Start Maturation):** Starting from random orthogonal per-channel matrices (`AdAlg(0) ~ 0`, zero oracle `Q_rot_T`, zero existing anchor organ, under 2-vs-1 correlated liars + mid-run flip), `COLDSTART_MATURATION_FULL` achieves `E1_Cos >= NO_ORGAN_WORLD_ONLY - 0.02` and `E2_Cos >= NO_ORGAN_WORLD_ONLY - 0.02` — completely eliminating Track 1A `SCRATCH_ALIGN_NAIVE_SO15`'s `-0.25+` poisoning AND `COLDSTART_NO_QUARANTINE`'s `-0.40+` poisoning.
2. **`H-W3B.2` (High-Fidelity Endogenous Receptive Alignment From Scratch):** `COLDSTART_MATURATION_FULL` achieves `AdAlgE1 >= 0.30` and `AdAlgE2 >= 0.55`, beating `SCRATCH_ALIGN_NAIVE_SO15`, `COLDSTART_NO_ENDOGENOUS` (proving dense endogenous `pre_pred` alignment is causally necessary), and `COLDSTART_FROZEN_RAND` (`~0.0`) by `>= +0.40` on `AdAlgE2`.
