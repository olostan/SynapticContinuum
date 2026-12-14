# I48 — Local Dendritic Excess-SNR Metaplasticity & Zero-Reward Endogenous Epistemic Curriculum

- **Date / Provenance:** 2026-12-13, SO-16 (`experiment/exp-0012-so16-developing-continuum`, Neon autonomous co-investigator; extends `I05`, `I12`, `I29`, `I38`).
- **Status / Scope:** **Scoped Positive on Synthetic & Real-Photo Streams (`W2C`, `W3C`, `W4A`, `n=16` each)** with explicit real-photo correlation boundary (`W3C`).

## Scientific Problem & Hypothesis
1. **Local Dendritic-Compartment Excess-SNR Metaplasticity (`W2C` -> `W3C`):** Instead of external offline `sep-CMA-ES` search (`I38`) or hand-tuned global learning rates, each neuron can compare the squared norm of its own local exponential moving average of dendritic weight updates $\|\bar{g}_i(t)\|^2$ against the analytical white-noise EMA floor $\frac{\alpha}{2-\alpha} \overline{\|g_i\|^2}(t)$.
   - Under pure noise storms, directional cancellation keeps $\|\bar{g}_i\|^2 \approx \frac{\alpha}{2-\alpha}\overline{\|g_i\|^2}$ -> local plasticity $\eta_i$ automatically freezes (`0.042 -> 0.008`).
   - Under genuine world reversals or new domains, coherent directional updates spike excess-SNR -> local plasticity $\eta_i$ automatically unfreezes (`0.008 -> 0.048 -> 0.041`).
   - **Observed (`W2C`, `n=16` Lenobox):** Achieved `COMP = 0.9692` (`E1=0.9944, E2_Noise=0.9131, E3_Rev=0.9853, E4_NewB=0.9917, E4_RetA=0.9617`), beating `FIXED_SLOW (0.9094)`, `SHUFFLED_META_CTRL (0.9019)`, `FIXED_HYBRID (0.8783)`, `FIXED_FAST (0.7912)`, and `ONLINE_FISHER_EWC (0.2032)`.
   - **Honest Real-Photo Boundary (`W3C`, `15,000` ticks on real CIFAR-100 photos):** Real visual features have strong inter-image correlations that inflate the effective white-noise floor; combining noise-damping with local contradiction-unfreezing elastic consolidation ranked `#1` overall (`0.7169`), beating `FIXED_FAST (0.6522, +38.3 pp on E2_Ns)` and `FIXED_SLOW (0.6926)`, while only narrowly edging `ONLINE_EWC (0.7143, +0.0026; honest miss vs +0.015 floor)`.
2. **Zero-Reward Normalized Learning-Progress Epistemic Curriculum (`W4A`):** With **zero external reward**, allocating internal attention across competing real-photo domains (`D1` easy, `D2` medium, `D3` delayed-unlock, `D4` Noisy TV) via normalized internal Learning Progress (`LP = (loss_slow - loss_fast) / (loss_slow + eps)`) avoids the Noisy TV (`11.84%` vs `NAIVE_SURPRISE 63.06%`), autonomously rediscovers `D3` upon unlock (`2.81×` ratio of means `0.3170/0.1127`; mean per-root ratio `3.16 ± 1.54`), passes causal LP-only transplant (`+0.230`), and outperforms `ROUND_ROBIN (0.7447)` and `RANDOM (0.738)` (`MeanL=0.7705`, narrow miss vs `+0.030` prospective floor at `+0.0258`).

## Falsifiers & Open Limits
- **Falsifier:** Correlated non-i.i.d. video streams or adversarial non-stationary noise (e.g., slowly drifting distractors) can mimic coherent directional excess-SNR and trick local dendritic gating or LP estimation.
- **Observed Evidence:** Sealed JSONs `w2c_endogenous_rule_adaptation_lenobox.json`, `w3c_longitudinal_continuum_15k_lenobox.json`, `w4a_endogenous_epistemic_curriculum_m5pro.json`.
