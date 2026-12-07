# SO07_SPEC_E3_COMP_MOD — EXP-0012 SO-07 Epoch 3 Track E3-A

**Title:** Matched-Graph Competition Laws & Foundational Multidimensional Modulation Lab  
**Source:** [so07_e3_comp_mod.cpp](file:///Users/olostan/.gemini/antigravity/worktrees/7a555e77-df64-48a2-9b9d-16c432f79cd1/swarm-mod-comp-lab-c12957d3/experiments/EXP-0012-regenerative-computational-media/src/so07_e3_comp_mod.cpp)  
**Stage / Gate:** G2 / G3 foundational mechanism lab (addressing PI review `#7495244221` §3).  
**Predeclared Discovery Roots:** `17301, 17302, 17303, 17304` (`n=4`)  
**Predeclared Sealed Holdout Roots (Freeze #7):** `107301, 107302, 107303, 107304, 107305, 107306, 107307, 107308` (`n=8`)  
**Compute Target:** `lenobox_cpu` (`12` CPU cores, OpenMP `-fopenmp`) via `so07_remote_runner.py --manage-lease --lease-owner mod-comp-lab --worker lenobox`.

---

## 1. Scientific Questions & Confounds Addressed

Directly resolves the four confounds identified in PI review §3 (`so07_multidim_mod_oja.cpp` and `so07_mod_kwta_ablation.cpp`):
1. **Paired-Fork Initialization (Zero `seed ^ arm` Confound):** For each root `seed`, a single `Medium base(seed)` is constructed once and copied by value into all `18` arms. Every arm starts from the **exact same initialized graph (`edges`), exact same initial weights, exact same `r_gain`/`r_plast`/`p_ctx`, and exact same RNG stream**. `SHUFFLED_M` uses an isolated `shuffle_rng` so it never perturbs any shared RNG stream.
2. **Matched Training Mean Activity & Dose Reporting:** All competition laws are calibrated to operate in a comparable sparse regime (`mean_train_act ~ 0.015–0.024`) and explicitly report `mean_train_act`, `mean_activity`, and `rest_mean_act` per arm and per seed.
3. **Strict Exact-K Tie-Breaking (`kept <= K`):** Both `LEAKY_SOFT_KWTA` and `HARD_GLOBAL_KWTA` use `std::nth_element` (`K_WTA = 256`, `6.25%` of `N = 4096`) followed by counting `n_gt = count(raw_in > kth)` and capping ties at `ties_allowed = max(0, K_WTA - n_gt)`. Runtime `kwta_max_kept <= 256` is audited and exported.
4. **Natural vs Activity-Matched Context Transplant:** `CONTEXT_TRANSPLANT` is run twice from the exact same settled `medA`/`medB` copy:
   - `NATURAL`: zero external activity rescaling (`medA.a` and `medB.a` untouched).
   - `MATCHED`: uniform scalar rescaling (`sA = m_avg / mA_act`, `sB = m_avg / mB_act`) matching Epoch 2 Oja.
   Both report `flip_margin`, `both_correct_sign_roots`, `mean_act_mA`, `mean_act_mB`, and `mean_activity_diff`.
5. **Factoring Sanger-Oja `P_ctx` vs Receptor Adaptation (`r_gain`, `r_plast`):** Independently toggles `learn_p_ctx` and `learn_r` across a 2×2 design (`BOTH_LEARNED`, `FIXED_RECEPTORS_LEARNED_PCTX`, `LEARNED_RECEPTORS_FIXED_PCTX`, `BOTH_FIXED`) on both `SOFT_DIVISIVE` and `LEAKY_SOFT_KWTA`.

---

## 2. Experimental Matrix (18 Paired-Fork Arms)

### A. Competition Laws (4) × Modulation Modes (3) = 12 Arms
- **`SOFT_DIVISIVE`**: Canonical local divisive normalization (Carandini & Heeger 2012): `pool = 0.25 * local_act + 0.75 * mean_act_prev`, `drive = exc / (1.0 + 3.5 * pool)`, no global k-WTA.
- **`LOCAL_COLUMN_SOFTMAX`**: `64` micro-columns × `64` nodes each (`N = 4096`), intra-column temperature softmax (`temp = 0.28`, `c_col = 0.015`, `col_scale = 1.25`) over active nodes (`raw_in > 0`), preserving quiet rest (`col_sum == 0 -> 0`).
- **`LEAKY_SOFT_KWTA`**: Global top-`256` (`6.25%`) keep `1.0x` gain; sub-threshold nodes keep continuous `0.15x` leaky gain.
- **`HARD_GLOBAL_KWTA`**: Strict exact-`256` global top-K (`sub_scale = 0.0`).
- **Modulation Modes:** `DYNAMIC_MOD` (full `m(t)`, Sanger-Oja `P_ctx`, and `r_gain`/`r_plast`), `SCALAR_ONLY` (`m_eff = 0`), `SHUFFLED_M` (per-step random permutation of `m` dimensions).

### B. `P_ctx` vs Receptor Adaptation Factorization = 6 Arms
Applied to both `SOFT_DIVISIVE` and `LEAKY_SOFT_KWTA` under `DYNAMIC_MOD`:
- `FIXED_RECEPTORS_LEARNED_PCTX` (`learn_p_ctx = true, learn_r = false`)
- `LEARNED_RECEPTORS_FIXED_PCTX` (`learn_p_ctx = false, learn_r = true`)
- `BOTH_FIXED` (`learn_p_ctx = false, learn_r = false`)
(Compared against `DYNAMIC_MOD` = `BOTH_LEARNED`.)

---

## 3. Anti-Leak & Provenance Guarantees

- `commit_sha` passed explicitly via `--commit-sha $(git rev-parse HEAD)` before remote submission.
- Runtime `finite_audit` checked on every step (`a`, `h`, `reb`, `fatigue`, `m`).
- `idle_sw` counts actual external sensory writes (`ext > 1e-9`) during empty rest window (`Part C`).
- `kwta_max_kept` audits strict `<= 256` invariant on every k-WTA step.
- Full `per_seed` arrays exported for all `18` arms and all `8` transplant summaries (`4` laws × `{NATURAL, MATCHED}`).

---

## 4. Discovery Summary (`17301..17304`, `n=4`, `wall=23.19s`)

Run `e3_comp_mod_disc_v6` (`sha=04d5ac85148a7057f89dd1b8f4d771518f66b8a6`, `fin=1`, `sw=0`, `kept<=256`):
- **Matched training activity:** `SOFT_DIVISIVE` (`0.0234`), `LEAKY_SOFT_KWTA` (`0.0242`), and `HARD_GLOBAL_KWTA` (`0.0236`) operate at nearly identical `mean_train_act`; `LOCAL_COLUMN_SOFTMAX` is `0.0153`.
- **Causal Context Transplant (`NATURAL` vs `MATCHED`):**
  - `SOFT_DIVISIVE`: `flip=0.6681` (`4/4` correct sign) natural vs `0.6259` (`4/4` correct sign) matched.
  - `LEAKY_SOFT_KWTA`: `flip=0.2736` (`3/4`) natural vs `0.2813` (`3/4`) matched.
  - `HARD_GLOBAL_KWTA`: `flip=0.3605` (`3/4`) natural vs `0.3420` (`3/4`) matched.
  - `LOCAL_COLUMN_SOFTMAX`: `flip=0.0961` (`1/4`) natural vs `0.0261` (`1/4`) matched.
- **Untouched Retention (`s2_a2c2`) & Cued `ctxA`:** `SOFT_DIVISIVE` achieves highest `s2_a2c2 = 0.4190` (vs `LEAKY_SOFT_KWTA` `0.3083`, `HARD_GLOBAL_KWTA` `0.2475`); `LEAKY_SOFT_KWTA` achieves higher cued `ctxA = 0.2212` (`1/4` joint positive) and lower rest (`0.0028` vs `0.0101`) than `HARD_GLOBAL_KWTA` (`ctxA = 0.1287`, `0/4` joint). Endogenous cued `ctxB` remains negative on `SOFT_DIVISIVE`/`LEAKY_SOFT_KWTA`/`HARD_GLOBAL_KWTA` and `s2_rev_cutb` remains near zero (`-0.001` to `-0.004`), preserved honestly.
- **`P_ctx` × Receptor Factorization:** On both `SOFT_DIVISIVE` and `LEAKY_SOFT_KWTA`, **neither** `P_ctx` alone (`s2_a2c2 = 0.0641` / `0.0772`) **nor** receptor adaptation alone (`0.0930` / `0.0627`) reproduces `BOTH_LEARNED` (`0.4190` / `0.3083`), demonstrating causal synergy between unsupervised Sanger-Oja projection and experience-adapted receptors.
