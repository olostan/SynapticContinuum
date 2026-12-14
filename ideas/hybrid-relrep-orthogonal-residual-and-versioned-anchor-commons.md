# I46 — Hybrid Relative-Representation + Ridge-Residual Interface, Versioned Anchor Commons, and Coordinate/Trust Separation

- **Date / Provenance:** 2026-12-13, PI-reconciled SO-16 (`experiment/exp-0012-so16-developing-continuum` / PR #79, building on Valentyn's [experiential-anchor-organ-commissioning.md](experiential-anchor-organ-commissioning.md) and Moschella et al. ICLR 2023/2024/2026).
- **Status / Scope:** **Scoped Empirical Evidence with Explicit Design Caveats Across 4 Sealed Suites (`W1A`, `W1B`, `W2D`, `W3C`, `n=16` each, M5 Pro & Lenobox)**; not a universal theorem or autonomous organ-attachment demonstration.

## Scoped Findings & Mechanisms
1. **Childhood-Biased Anchor Span & Hybrid RelRep + Ridge Residual (`W1A` -> `W2D`):**
   - Under full-domain anchors (`K=256`, `W1A`), pure `MOSCHELLA_RELREP` (`0.6577 / 0.6419 / 0.4360`) edged `DUAL_CHANNEL_ORTHO_RESIDUAL` (`0.6108 / 0.6226 / 0.3839`, `+17.64 pp` over `BOTTLENECK_SHARED_ONLY`).
   - Under *childhood-biased* anchors (`10` early -> `10` unseen adult superclasses / `50` novel fine classes, `W2D`), pure `MOSCHELLA_RELREP` dropped (`0.4822` at `K=32`, `0.7162` at `K=128`), whereas the tested `HYBRID_RELREP_ORTHO_RESIDUAL` reached `0.7906–0.8253` (`+10.91..+30.84 pp` over pure RelRep, `+22.33..+41.77 pp` over `BOTTLENECK_SHARED_ONLY`) while preserving `0.8020` `T_old`.
   - **PI Scope Caveats:** `W2D`'s residual channel uses `lambda=1` ridge regression (not exact orthogonal projection), and extra raw dimensions/regularization are confounded against pure `RelRep`. This is a scoped result for the tested design, not a universal anchor-span theorem; dimension-matched raw/concat and exact orthogonal-projection comparators remain open for SO-17.
2. **Scheduled Multi-Organ Online Learning & Versioned Anchors (`W3C`, `15,000` ticks, Lenobox):**
   - `W3C` is a **scheduled supervised dual-head online learner** on cached CIFAR-100 features (`ResNet18 -> DINOv2 -> ViT-B/16`) with pre-generated streams, precomputed `H_A/B/C` projections, and explicit target routing/anchor provisioning (not a continuously internally active organism, live organ attachment, or autonomous growing library).
   - Appending `v2` adult anchors alongside `v1` childhood anchors lifted `E5_NC` (`0.566406` vs `0.359687` `ABL_NO_ORTHO_RESIDUAL`), **but `H1` failed** (`0.716942` vs `ONLINE_EWC 0.714330`, and `FIXED_FAST` adult `E5 0.61875 > FULL 0.566406` — no superiority claim beyond composite).
   - **Checkpoint Scope Correction:** `W3C`'s `0.00e+00` check calls `st.save` and `st_ckpt.init/load` in the **same process** (`t=7500`, `15,000` total, `4` roots) and compares **final `W_old`/`W_new` weights only** — verifying exact final selected-weight parity under in-process disk resume, NOT separate-OS-process or full-state bit-exact persistence (raw JSON key `ckpt_t15000` and title are stale; raw JSON preserved immutable).
3. **Cold-Start Admission & Coordinate/Trust Separation (`W1B`):**
   - In the tested finite synthetic comparison, `K=48` calibration anchors unlocked admission (`E1_Grd=0.8186, E2_Grd=1.0000`, `E1_Cos=0.9517 (+0.2307)`, `E2_Cos=0.9497 (+0.0856)`, `H1–H3 PASS`, `H4 FAIL`) and supported scoped separation of coordinate geometry from epistemic trust.
   - **PI Scope Caveats:** `W1B` calibration uses `anc_y_ref = W_true * x` with all organs truthful on anchors — **privileged clean paired response supervision**, not merely unlabeled world experiences — and the finite synthetic `K=0` vs `K=48` comparison does not establish a general information-theoretic impossibility theorem.

## Falsifiers & Open Limits
- **Falsifier:** Dimension-matched raw/concatenation or exact orthogonal projection outperforming the `lambda=1` ridge residual; non-linearly warped/heterogeneous organs breaking linear residual transfer; or anchor-bank saturation over repeated turnovers without pruning.
- **Observed Evidence:** Sealed JSONs `w1a_experiential_commissioning_m5pro.json`, `w1b_coldstart_functional_admission_m5pro.json`, `w2d_anchor_span_boundary_m5pro.json`, `w3c_longitudinal_continuum_15k_lenobox.json`.
