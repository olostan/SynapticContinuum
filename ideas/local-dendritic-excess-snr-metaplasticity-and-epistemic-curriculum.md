# I48 — Hand-Designed Dendritic Excess-SNR Metaplasticity & Scripted Learning-Progress Domain Selection

- **Date / Provenance:** 2026-12-13, PI-reconciled SO-16 (`experiment/exp-0012-so16-developing-continuum` / PR #79; extends `I05`, `I12`, `I29`, `I38`).
- **Status / Scope:** **Scoped Positive on Synthetic Shifts (`W2C`), Honest Real-Photo Boundary (`W3C H1 FAIL`), and Scripted-Curriculum LP Selection (`W4A`, `n=16` each)**.

## Scoped Findings & PI-Reconciled Boundaries
1. **Hand-Designed Dendritic Excess-SNR Metaplasticity (`W2C` -> `W3C`):**
   - Each neuron compares the squared norm of its local EMA of dendritic weight updates $\|\bar{g}_i(t)\|^2$ against the analytical white-noise EMA floor $\frac{\alpha}{2-\alpha} \overline{\|g_i\|^2}(t)$ to modulate $\eta_i$ online. This is a **hand-designed metaplasticity rule**, not an evolved or spontaneously discovered local rule law.
   - **Observed (`W2C`, `n=16` Lenobox):** Achieved `COMP = 0.9692` (`E1=0.9944, E2_Noise=0.9131, E3_Rev=0.9853, E4_NewB=0.9917, E4_RetA=0.9617`, `eta` `0.042 -> 0.008 -> 0.048 -> 0.041`), beating `FIXED_SLOW (0.9094)`, `SHUFFLED_META_CTRL (0.9019)`, `FIXED_HYBRID (0.8783)`, `FIXED_FAST (0.7912)`, and `ONLINE_FISHER_EWC (0.2032)`.
   - **Real-Photo Boundary (`W3C`, `15,000` ticks on cached CIFAR-100 features):** `H1` **failed** (`CONTINUUM_FULL` composite `0.716942` vs `ONLINE_EWC 0.714330`, `+0.0026 < +0.015` floor), and `FIXED_FAST` outperformed `FULL` on adult `E5_NC` (`0.61875 > 0.566406`), showing no superiority beyond composite under correlated real visual features.
2. **Engineered Learning-Progress Domain Selection Under Scripted Curriculum (`W4A`):**
   - Allocating sampling across 4 scripted real-photo domains (`D1` easy, `D2` medium, `D3` delayed-unlock, `D4` Noisy TV) via engineered normalized Learning Progress (`LP = (loss_slow - loss_fast) / (loss_slow + eps)`) avoided the Noisy TV (`11.84%` vs `NAIVE_SURPRISE 63.06%`), rediscovered `D3` upon unlock (`2.81×` ratio of means `0.3170/0.1127`; mean per-root ratio `3.16 ± 1.54`), passed LP-only transplant (`+0.230`), and reached `MeanL = 0.7705` vs `ROUND_ROBIN 0.7447` (`+0.0258 < +0.030`, `H2` narrow miss). This is **engineered domain selection under a scripted curriculum**, not endogenous goal formation.

## Falsifiers & Open Limits
- **Falsifier:** Non-i.i.d. video streams or slowly drifting distractors mimicking coherent excess-SNR or LP spikes; true endogenous rule discovery without hand-designed metaplasticity formulas remains open.
- **Observed Evidence:** Sealed JSONs `w2c_endogenous_rule_adaptation_lenobox.json`, `w3c_longitudinal_continuum_15k_lenobox.json`, `w4a_endogenous_epistemic_curriculum_m5pro.json`.
