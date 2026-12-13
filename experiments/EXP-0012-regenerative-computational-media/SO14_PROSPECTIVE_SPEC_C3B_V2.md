# EXP-0012 SO-14 — Prospective Specification: Track C3B-v2 (Phase-Coherent Embodied Complex Continuum Closing L1–L4 Without `u_fac`)

- **Status:** **FROZEN PROSPECTIVELY** prior to sealed execution on disjoint seeds `120901..120916` (`n = 16`: `120901..120908` M5 Pro + `120909..120916` Lenobox).
- **Discovery Seeds Used:** `220901..220904` (`n = 4`, M5 Pro). Frozen C3 (`6f0127b -> d0dbeaa`) remains 100% untouched.
- **Frozen Implementation File:** `src/so14_track_c3b_v2_loop.cpp`
- **Disclosed Sham Geometry:** `SHAM_ORTHO` injects `δ_⊥` strictly into the non-target orthogonal subspace with exact displacement equality (`||δ_⊥||_2 == dL2_int`, `shamErr < 1e-4`), leaving the target assembly's amplitude/phase untouched; consequently `||z_sham||_2 > ||z||_2` (additive orthogonal sham, applied identically to both `PHASE_COMPLEX_V2` and `RATE_CODED_V2`).

## Preregistered Hypotheses & Falsifiers (`n = 16` Pooled)
- **`H-C3B2.1` (L1–L2 Without `u_fac`):** `PHASE_COMPLEX_V2` achieves `maxWR < 0.05`, `RES >= +0.08`, and `RSp >= +0.15`, outperforming `RATE_CODED_V2` (`RES <= 0.02`, `RSp < 0.08`).
- **`H-C3B2.2` (L3–L4 Causal Loop Under Exact-Displacement Additive Orthogonal Sham):** With `shamErr < 1e-4`, `PHASE_COMPLEX_V2` achieves `CH_I > CH_S`, `WO_I >= 2.0 * WO_S`, and compositional holdout `WHO_I >= 2.0 * WHO_S` after full transient reset, while `RATE_CODED_V2` fails (`WO_I <= WO_S` or `WHO_I <= WHO_S`). Honestly report `BvH` and `QT`.
