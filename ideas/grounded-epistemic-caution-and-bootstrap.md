# I32 — Grounded Epistemic Caution & Sensory-Valence Bootstrap

- **Date:** 2026-12-13
- **Provenance:** Discovered experimentally during EXP-0012 SO-14 Track A Wave 2 (`02f6b6e -> cd311d0`) when adding uncertainty-based risk aversion to `SC14TemporalOrganism` (`I29`).
- **Status / Scope:** Scoped positive ablation evidence in SO-14 Track A Wave 2 (`n=16` M5 Pro + x299: `SC14_W2_UNIFIED` vs `SC14_W2_NO_CAUT`).
- **Related Seeds:** [I29](temporal-validity-and-experiential-reevaluation.md), [I12](intrinsic-exploration-and-practical-vision.md).

---

## 1. Scientific Insight: The Sensory-Grounding Chicken-and-Egg Trap

Safe indirect observation (`INSPECT`) is only informative if an organism has already grounded what sensory cues predict physical benefit vs harm. During SO-14 Track A Wave 2 discovery, applying uncertainty-penalized risk aversion (`val_now - k * u_now >= threshold`) from tick `t = 0` froze the naive organism into perpetual `INSPECT` (`HazCst = 0.00, B_V1E = 0.000`): because it had never executed a direct physical `ENGAGE`, its sensory-valence weights `w_sens_val` remained zero, making `INSPECT` return zero information forever.

## 2. Proposed Mechanism: Native Grounding-Gated Epistemic Caution

Gate uncertainty-averse caution strictly on the native organism's own acquired sensory-valence grounding norm (`||w_sens_val||_2 > theta_g`, zero host phase flags):
1. **Early ungrounded phase (`||w_sens_val||_2 <= theta_g`):** Direct exploration is permitted on neutral cues so direct physical outcomes (`h_phys`) ground sensory state representations (`pos_state_vec` / `neg_state_vec`).
2. **Grounded phase (`||w_sens_val||_2 > theta_g`):** Risk-adjusted approach (`risk_adj_val = val_now - k_u * max(0, u_now - u_0)`) suppresses risky `ENGAGE` whenever predicted valence does not exceed uncertainty risk, routing uncertain or aversive cues to low-cost `INSPECT` first.

## 3. Evidence & Limitations
- **SO-14 Track A Wave 2 (`02f6b6e -> cd311d0`, `n=16` pooled M5 Pro + x299):** Grounded epistemic caution (`SC14_W2_UNIFIED`) improved `net_homeo` by `+9.93` (`-3.61` vs `NO_CAUT -13.54`), reduced hazard cost by `2.43x` (`-7.76` vs `-18.85`), reduced stationary false-alarm `ENGAGE` by `7.5x` (`0.025` vs `0.187`), and matched normative `BAYES_VOL_BANDIT` on unseen 2× faster OOD shift timing (`-3.11` vs `-3.03`).
- **Falsifier / Open Question:** A global scalar norm `||w_sens_val||_2` assumes a single shared sensory-outcome space; in multi-domain worlds where novel modalities appear later in life, grounding must be **locally** tracked per sensory region/assembly rather than globally.
