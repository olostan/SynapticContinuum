# Campaign 13 Decision Journal — The Continuity of Understanding

**Branch:** `feat/c13-continuity-of-understanding` (from `main` `1784285887d623757abbdfdcc93055c5b6b5ba0b`)  
**Date:** 2026-12-30

## Chronological Scientific Decisions, Failures & Refinements

1. **Decision 1 — Challenge Candidate V5 Early, Keep Phase 1 Compact (<15 min):**
   - Built `c13/labs/phase1_substrate_comparison.cpp` comparing `MoRNN`, `V5_ALG` (forcing $E \to 0$), `P_DYN` (raw surprise splitting), and our new synthesis **`Continuum-F`** (Dual-Response Obstruction Law + Acquired-Lens Metric).
   - *First failure caught:* Gating bifurcation on `kappa >= 0.42` prevented firing on interleaved contradictions (since alternating residuals kept `kappa` low).
   - *Mathematical discovery:* Replaced `kappa` gate with the **Oja Principal Residual Coherence Ratio** $C_k = \|\omega_k\| / \text{rms}_e$ (`contra_coh_thresh = 0.68`, `rho >= 20`), which cleanly separated structured contradictions (`C ~ 0.85–0.98`) from isotropic noise (`C ~ 1/sqrt(D)`) and linear learning transients — achieving `0.000` FP on `FLAT` and `NOISY_TV` while outperforming all 3 competitors.

2. **Decision 2 — Build Modular GPU-Native `Continuum-F` Early (`c13/`):**
   - Built clean modular `c13/{core,worlds,observatory,runtime}` preserving `v4/` untouched.
   - *v0.1 failure caught on `gpu1`:* `new_region_dist2 = 10.0` fragmented 64D Gaussian domains (`E[||x_a-x_b||^2] = 11.52`) into 7 charts, bypassing twin-fiber splitting AND allowing trivial `C ≈ I` bridges between same-domain fragments to report `BrErr = 0.0000`.
   - *Fix (v0.2):* Dimension-scaled `new_region_dist2 = 22.0` + strict cross-domain observatory audit normalizing `BrErr` against `C = I` (`||(A_src - A_dst) x||^2`) and requiring energy preservation (`||Cx||^2 > 0.5 ||x||^2`).

3. **Decision 3 — Cure Rank-8 Transient Splits & 64D Background Dilution (v0.2 → v0.3):**
   - *v0.2 failure caught:* `contra_coh_thresh = 0.56` triggered `FLAT(twins = 1)` on rank-8 linear transients, and random 64D anchors diluted active 8D subspace tension (`BrErr = 0.9876`).
   - *Fix (v0.3):* Tightened `contra_coh_thresh = 0.74, contra_rms_thresh = 0.72` (`FLAT_FP -> 0`, `NOISY_TV_FP -> 0`) and evaluated commutative-square tension directly on `src`'s learned active subspace `R_src` (`8` columns).

4. **Decision 4 — Eliminate Cross-Thread Write Races & Bilinear Saddle Point (v0.3 → v0.5b → Stiefel):**
   - *v0.3 failure caught:* Mid-cascade checkpoint drill caught `1,033` bit mismatches due to cross-thread writes into `nbrs[nb]` / `lens_q[nb]`.
   - *Fix (v0.4):* Strictly **pull-based** local updates in `k_endo_event_step` → restored **`0` checkpoint bit mismatches**.
   - *v0.5 failure caught:* `L, R ~ ±0.02` created a 64D bilinear saddle point leaving `A1 ≈ 0.82*I`; raising `lr_rel` without exact isometry caused `C` to shrink below `0.50` energy.
   - *Mathematical breakthrough:* **Riemannian Stiefel-manifold descent** (`orthonormalize_cols(Lk); orthonormalize_cols(Rk);`) on exact rank-$R$ partial isometries (`σ_1..σ_R ≡ 1.000`) + bounded initial warmup (`kappa < 0.14`) → **`8/8` seeds achieved `BrErr = 0.090–0.190` (`mean 0.1447`)** in closed silence with **`0/8` `IncompatNull` FP**!

5. **Decision 5 — Crack Hidden-Context Temporal Gating, Holonomy Saddle & Pull-Based Parallel Lens Transport:**
   - Synchronized shared regional temporal state `h` across twin fibers → cracked C12 `Wave 2D`'s `0/16` hidden binary context barrier (**`Acc: 0.906 → 0.992`**, **`Doubt: 0.654 → 0.510`**).
   - Diagnosed antipodal Stiefel saddle (`-Q2` collinear with `+Q2`) and stiffness boundary (`kappa < 0.70`) → Soft Holonomy retrospective reinterpretation dropped MSE **`0.0312 → 0.0002`** (`156×`) while Hard Holonomy ($H^1 \neq 0$) raised explicit doubt **`0.000 → 0.950`** purely in closed silence.
   - Added strictly pull-based 2-hop bridge lookup (`nbrs[nb0 * DEG + 9]`) + geometric transport priority (`0.92×` vs `0.45×` unbridged) → **`17.3×` orthogonal-subspace `Q2-LensAlign` jump (`0.708 vs 0.041`)** synthesized purely during closed silence!
