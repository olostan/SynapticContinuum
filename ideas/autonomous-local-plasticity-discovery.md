# I38 — Autonomous Discovery of Local Synaptic Plasticity Rules & Dissipative Inductive Biases

- **Provenance / Date:** 2026-12-13, SO-14 Track D (Neon & Hydrogen Track D researcher; directly addressing the owner's vision: *"Grows its own local computational rules rather than relying entirely on predefined cognitive mechanisms"*).
- **Status / Scope:** **Discovery Only (`1a434aa`, `n = 4` external `sep-CMA-ES` search over a hand-defined local basis on `N = 128, M = 2` -> frozen zero-shot tests up to `N = 1024, M = 3`; temporary `/tmp/so14_track_d_results.json` not retained in repo).** Does **not** prove an endogenous life evolves its own local rules; not prospectively sealed.

## 1. Scientific Question & Strict Locality Protocol

In Tracks C2–C6, phase-gated complex STDP was hand-designed. Track D asks whether a strictly local plasticity rule `ΔW_ij = f_θ(z_i, z_j, W_ij)` — with **zero pattern IDs, zero hub labels, and zero non-local row-sum normalization** — can be **autonomously discovered from scratch** on tiny `N = 128, M = 2` fields using only macroscopic viability pressure (coexistence survival, phase separation, hub recall, low bleed, low `R_decoy`, zero clipping) and generalize **zero-shot** to `8×` larger `N = 1024`, unseen `M = 3`, and unseen `0%` disjoint overlap.

## 2. Observed Discovery Evidence (SO-14 Track D, `src/so14_track_d_evolved_local_rules.cpp`, M5 Pro CPU 8t, 4m33s)

1. **Autonomous Rediscovery of Signed Phase-Gated Complex STDP (`EVOLVED_D3_GATED`):**
   - Within a dissipative local basis (`10-D`), sep-CMA-ES independently discovered signed phase-gated complex STDP (`+6.17` in-phase LTP at `0°`, exact `90°` zero crossing, `-5.13` anti-phase LTD at `180°`) stabilized purely locally by Oja homeostasis (`-0.423`) + cubic saturation (`-0.619`).
   - Achieved **100% zero-shot survival (`28/28` runs)** across `N = 128, 512, 1024`, `M = 2, 3`, and `ov = 25%, 0%` with `MinCos = 1.000`, `R_decoy = 0.0000`, `0.00%` safety-cap clipping, and `3×` lower cross-bleed than `PURE_HEBB_OJA`.
2. **Unexpected Alternative Discovery — Local Ginzburg-Landau Synaptic Bistability (`EVOLVED_D2_12D`):**
   - In an unconstrained `12-D` polynomial + `(g_inh, g_nem)` basis, evolution invented a local pitchfork / Ginzburg-Landau synaptic attractor (`+1.567 W - 2.301 (|W|/10)² W`) paired with strong co-evolved phase repulsion (`g_inh = 2.70, g_nem = 1.75`), achieving `0.00%` clipping and **`7.4×` lower cross-bleed than `PURE_HEBB_OJA`** (`0.254` vs `1.867` at `N = 1024, M = 2`), though failing unseen `ov = 0%` disjoint `M = 2`.
3. **Failure Mode & Exact Inductive Bias Isolated:**
   - Unconstrained `D1` (without co-evolved repulsion or dissipative constraint) exploited the safety cap (`WClip = 1.57%`) on `N = 128` and collapsed zero-shot at `N = 512, 1024` (`0/2` alive).
   - Both `D3` and `D2` still had non-zero compositional cross-bleed (`0.254–0.616`) vs `HAND_CODED_STDP (0.000)` because signed additive anti-Hebbian plasticity writes negative cross-weights `W_{AB} < 0` that rebound at `180°` during isolated cueing, whereas **non-negative additive LTP + purely multiplicative LTD** keeps `W_{AB} == 0`.

## 3. Falsifiers & Next Steps (SO-15)

- **Next experiment:** Restrict the additive term in `D3` to non-negative (`ReLU`) while keeping multiplicative LTD free, test whether evolution matches `0.000` bleed zero-shot, and extend local-rule discovery to **`S^3` / `T^2` manifolds** on M5 Pro Metal GPU.
- **Falsifier:** Fails if evolved non-negative-LTP local rules still cannot match hand-coded `0.000` bleed or fail to generalize to embodied `MicrocosmWorld` dynamics.
