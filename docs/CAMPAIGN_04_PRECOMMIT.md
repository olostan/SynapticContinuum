# SynapticContinuum V4 — Campaign 04 Precommitted Confirmation Protocol

**Issue:** [#107](https://github.com/olostan/SynapticContinuum/issues/107)  
**Branch:** `feat/v4-dev-campaign-04`  
**Pinned Baseline:** `6f1a8798d0aa6dec7ada1119723ea2e830e172ff`  
**Format / ABI:** `V4_ABI_VERSION = 3`, `V4C2 schema_version = 8`, `V4AS v3`, `V4SF v1`  
**Precommitment Timestamp:** `2026-12-24` (sealed **before** running fresh confirmation seed band `501..508`)

---

## 1. Fresh Independent Seeds & Frozen Corpus Provenance

- **Fresh Confirmation Seed Band:** `501, 502, 503, 504, 505, 506, 507, 508` (`n = 8` independent roots; discovery used seed `401` and lab seeds `40001+`).
- **Real-Language Developmental World Corpus (`v4_world_dev_c04_eg2`):**
  - `v4_world_dev_c04_eg2.bin`: `768` unique items (`640` `train_dev` + `128` completely disjoint `holdout_c04`), extracted via real `EG2MLXEncoder` (`mlx-community/embeddinggemma-2-8bit`, `min_live_cos = 1.0`, `SHA-256: 7430742cd188e0a887c278e7ce1dde845ed36ff11567e685bd5cde2b260f2eb1`).
  - `v4_world_dev_c04_eg2_items.json`: `SHA-256: 128ea3f91d44079df6ae04e1b9d395b4750549b2716bd7ae9e306cbb2ab5e9ce`.
  - Disjointness verified at token level between `train_dev` and `holdout_c04` (`0` duplicate texts, strictly causal backward `revision_target_idx`).

## 2. Precommitted Hypotheses, Matched Controls & Falsifiers

1. **H-C04.1 — Live Integrated Endogenous Significance, Retrograde Revival & Integrity (`n=8` fresh roots `501..508`):**
   - **Arms:** `HYBRID_DYN` (`--c04-sig-mode hybrid`), `LATENT_INTERP` (`--c04-sig-mode latent`), `BASELINE_OFF` (`--c04-sig-mode off`), `SHAM_CMOD` (`--c04-sig-mode sham`).
   - **Success Predicates:**
     - `leaked_rejected == 0`, `nonfinite_rejects == 0`, `commit_append_failures == 0` across all `8/8` roots and all arms.
     - `HYBRID_DYN` achieves `cmod_retro_sweeps > 0`, `cmod_endo_dormant_revivals > 0`, `cmod_cross_traj_transfers > 0`, `cmod_priority_reorders > 0` across `8/8` roots, while preserving legitimate quiet skips (`cmod_retro_quiet_skips > 0`) and healthy throughput (`>= 50%` of `BASELINE_OFF`).
   - **Falsifier:** Any prospective leak, non-finite rejection, commit failure, or inability to sustain endogenous retrograde revivals/priority reordering without runaway flooding.

2. **H-C04.2 — Spontaneous Retrograde Dormant Reactivation & Reinterpretation in Silence (Mechanism Lab `n=64` fresh seeds + Real-Language Disjoint `holdout_c04`):**
   - **Arms:** `CMOD_BIAST (L1)`, `LATENT_INTERP (L2)`, `HYBRID_DYN (L3)` vs `L0_M6_FWD_AST`, `B1_RECENCY_GLOBAL`, `B2_SHAM_RETRO`, `B3_NO_SILENCE`, and symbolic `B4_EXPLICIT_GRAPH`.
   - **Success Predicates:**
     - On `SYNTH_CONE` and `REAL_EG2` (`n=64` fresh roots), `HYBRID_DYN` achieves `D2:RevSp >= +0.60`, `D2:DnGain >= +0.75`, `D2:vsNoA >= +0.60`, beating `L0_M6_FWD_AST`, `B2_SHAM_RETRO`, and `B3_NO_SILENCE` by `>= +0.50` cosine.
     - On completely disjoint real-language `holdout_c04` (`4` unseen stories), `HYBRID_DYN` achieves `RR:RevSp >= +0.60` (vs `<= +0.10` for `NO_SILENCE` and `SHAM_CMOD`), and `LATENT_INTERP` achieves `ShiftRev >= +0.15` (vs `<= +0.05` for `SHAM_CMOD`), with `SC:Flip == 1.00` (vs `0.00` for `SHAM_CMOD`).
   - **Falsifier:** `NO_SILENCE` or `SHAM_CMOD` matching `HYBRID_DYN` / `LATENT_INTERP`, or collapse on unseen `holdout_c04`.

3. **H-C04.3 — Strict Context-Bank Scope Isolation (`DEPICTED_MEDIA` vs `DIRECT_OBSERVED`):**
   - **Success Predicate:** Cross-bank leakage from `DEPICTED_MEDIA` into `DIRECT_OBSERVED` is `0.000` (`max_abs_diff == 0.0`) with `DepRet >= +0.90` inside `DEPICTED_MEDIA`.
   - **Falsifier:** Any non-zero mutation of the `DIRECT_OBSERVED` bank from a `DEPICTED_MEDIA` or mixed-scope write.

4. **H-C04.4 — Matched-Prefix Surgical `W_endo`-Only Counterfactual Transplant on Unseen `holdout_c04`:**
   - **Setup:** From matched-prefix `schema=8` checkpoints of `HYBRID_DYN` and `SHAM_CMOD` (identical `max_public_rel_seq` and world prefix), fork onto unseen `holdout_c04` under identical post-fork policy (`--c04-sig-mode hybrid`), comparing native vs `--transplant-sig-wendo-only` (which swaps ONLY `W_endo`, concerns, and causes while leaving `W_fwd`, `W_rev`, `mu256`, `L_up`, `cues`, `ModelBank`, `SlabStore` untouched) and `--c04-sig-inhibit-silence`.
   - **Success Predicate:** Exact matched-prefix watermark verification, `0` leaks/non-finites, and measurable, honest reporting of prospective `selected_policy_cos_error`, `p2_cos_error`, `cmod_endo_dormant_revivals`, and `cmod_retro_sweeps` across all arms (preserving any null/mixed results without cherry-picking).
