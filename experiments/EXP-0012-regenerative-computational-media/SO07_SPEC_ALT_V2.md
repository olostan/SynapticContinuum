# EXP-0012 SO-07 — Prospective Sealed Holdout Specification (`CONTINUUM-ALT v2`, `SO07_SPEC_ALT_V2.md`)

- **Track:** Track 1B (`CONTINUUM-ALT v2` — Continuous Non-Topographic Sparse Predictive-Attractor & Lagged TD-SR Sparse Geometry)
- **Status:** Prospective Freeze Candidate (to be committed **before** executing any sealed holdout root `107001..107008`)
- **Untouched Sealed Holdout Roots:** `107001..107008` (`n = 8`), strictly disjoint from discovery (`17001..17004`) and SO-01..SO-06 roots.
- **Frozen Source & Build:**
  - `experiments/EXP-0012-regenerative-computational-media/src/so07_continuum_alt_v2.cpp`
  - `experiments/EXP-0012-regenerative-computational-media/src/so06_pool_g.hpp` (read-only frozen header)
  - Build: `g++ -O3 -std=c++20 -pthread so07_continuum_alt_v2.cpp -o ../exp0012_so07_continuum_alt_v2` on **`lenobox_cpu`** (Ryzen 5 PRO 12T)
  - Output: `runs/so07_holdout/so07_alt_v2_holdout.json` + `--dump-states runs/so07_holdout/so07_alt_v2_holdout_states.jsonl`

---

## Mandatory Audit & Anti-Leak Invariants

1. **Fail-closed JSON schema:** Complete `per_seed` arrays for all arms (including classical/recurrent baselines), `idle_sw == 0` during silence, `finite_audit == true` on `8/8` roots across all steps and probes, `commit_sha`, and `wall_s`.
2. **Zero host scaffolding in continuous runs:** No `zero_dynamic_traces()` between acquisition, silence, or held-out probes; no host `allow_speak && is_idle_window`, no `hazard_learned` role tag, and no `best_c < 2` C3-exclusion.
3. **Zero label/target leakage in SR geometry:** `D_sr = 32` receptive descriptors `sr_u` and lagged TD-SR matrix `sr_M` are fit solely on unsupervised training-experience population activity `phi_t = P * r_t`, with a 256-candidate pool (no all-pairs oracle) at a strictly matched edge budget (`k_rec = 48 / 4096 = 1.17%`).
4. **Exact-stream baselines:** `Graph-Transition-Agent`, `Iterated-Ridge`, and `Leaky-RNN-Baseline` receive the exact same attended stream as `INTACT_ALT_V2`, compose 2-hop transitions (`T^2`), and have explicit emission rules.

---

## Suite Specifications & Prospective Pass Floors

### Suite 1 — Continuous Unified G2 (`BC -> AB -> Silence`, `N = 4,096`)
- **Arms:** `INTACT_ALT_V2`, same-history forks (`NO_IDLE_SAME_HIST`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `SHAM_IDLE`), `WEIGHT_TRANSPLANT`, and exact-stream `Graph-Transition-Agent`, `Iterated-Ridge`, `Leaky-RNN-Baseline`.
- **Predeclared Honest Falsifier:** Discovery (`alt_v2_disc8`) showed `NoisyTV` foil leakage (`wF = 0.0197 > wBC = 0.0111`) keeping `INTACT_ALT_V2 cutB = -0.0866` (slightly above `NO_IDLE_SAME_HIST -0.1063`). Suite 1 is evaluated for full transparency; `PASS` requires `INTACT_ALT_V2 cutB >= +0.05` and `> NO_IDLE_SAME_HIST` / `ELAPSED_PASSIVE` / `FREEZE_PLAST_SILENT`, otherwise recorded honestly as `NULL/PARTIAL`.

### Suite 2 — Continuous CLIP ZCA Realization (ZERO Per-Example Resets, `n = 270`, `dim = 512`)
- **Arms:** `INTACT_ALT_V2`, `NO_IDLE_LITERAL`, `ELAPSED_PASSIVE`, `FREEZE_PLAST_SILENT`, `SHAM_IDLE`, `SHUFFLED_READOUT`, `FREEZE_PLAST_ALL`, `Graph-Transition-Agent`, `Iterated-Ridge`.
- **Prospective Pass Floors:**
  1. `INTACT_ALT_V2 F1 >= 0.45` (`> FREEZE_PLAST_SILENT`, `> SHAM_IDLE`, `> NO_IDLE_LITERAL`).
  2. `SHUFFLED_READOUT F1 <= 0.05` and `FREEZE_PLAST_ALL F1 <= 0.05`.
  3. `ELAPSED_PASSIVE` and classical `Graph-Transition-Agent` / `Iterated-Ridge` reported side-by-side without omission.

### Suite 3 — Lifelong Regime-Shift Reconsolidation (Positive S1 -> Reversal S2)
- **Arms:** `INTACT_ALT_V2`, `NO_IDLE_LITERAL`, `FREEZE_PLAST_SILENT`, `SHAM_IDLE`, `FREEZE_PLAST_ALL`.
- **Prospective Pass Floors:**
  1. Positive S1 consolidation (addressing SO-06 W3-H's S1 caveat): `INTACT_ALT_V2 cB1_old_s1 >= +0.08`.
  2. Regime-2 reversal: `INTACT_ALT_V2 cB1_new_s2 >= +0.15`, `cB1_new_s2 > cB1_old_s2 + 0.10`, `INTACT_ALT_V2 cB1_new_s2 > NO_IDLE_LITERAL` and `> FREEZE_PLAST_SILENT`, while `FREEZE_PLAST_ALL <= 0.02`.
  3. Untouched domain `cB2_s1` / `cB2_s2` reported honestly (discovery showed `0.0000` shadowing under `A1->B1->C1`; any non-negative or negative drift is reported verbatim).

### Suite 4 — Lagged TD-SR Sparse Geometry (`k_rec = 48 / 4,096 = 1.17%`, Matched Edge Budget)
- **Arms:** `RANDOM`, `STATIC_SEMANTIC`, `PREDICTIVE_SR`, `MIXED_SR_SEM`, `SHUFFLED_GEOM`.
- **Prospective Pass Floors:**
  1. `PREDICTIVE_SR cutB >= +0.46` AND `retention >= +0.46`.
  2. `PREDICTIVE_SR` beats `RANDOM` (`>= +0.04` margin on `cutB` and `retention`), beats `SHUFFLED_GEOM` (`>= +0.04` margin), and beats `STATIC_SEMANTIC` on 2-hop `cutB`.
