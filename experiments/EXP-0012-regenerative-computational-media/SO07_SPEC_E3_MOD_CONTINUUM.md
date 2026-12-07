# SO07_SPEC_E3_MOD_CONTINUUM — Epoch 3 Track E3-B (`ModContinuum`)

**Status:** Discovery Complete (`17301..17304`, `n=4`), Submitted for Freeze #8 Audit  
**Source:** `src/so07_e3_mod_continuum.cpp` (new third-generation substrate; zero frozen Epoch 1/2 files modified)  
**Primary Compute:** `m5_heavy` via `so07_lease.py` + `so07_watchdog.py`  
**Predeclared Sealed Holdout Roots:** `107301,107302,107303,107304,107305,107306,107307,107308` (`n=8`)  
**Predeclared Holdout Outputs:**
- `runs/so07_holdout/so07_e3_mod_continuum_holdout.json`
- `runs/so07_holdout/mod_continuum_states_holdout.jsonl`

---

## 1. Roadmap Alignment & Scientific Hypothesis

- **Relevant Stages / Gates:** `S2 / G2` (continuous mixed sensory/quiet internal computation, silent consolidation, regime-shift revision, endogenous emission) + `S3 / G3` (real cached CLIP ZCA vision+text features) + `S5 / G5` interface (leak-free `74-d` state dump for Track E3-C `so07_e3_silent_express.py`).
- **Core Hypothesis (Owner Continuation):** Multidimensional context modulation $m(t) \in \mathbb{R}^6$ (unsupervised Sanger-Oja projection $P_{\text{ctx}}$ + heterogeneous gain/plasticity receptors $r_{\text{gain}}, r_{\text{plast}}$) combined with **soft/local micro-column divisive normalization** (`64` micro-columns $\times$ `64` nodes $= 4096$, **ZERO global hard k-WTA**) can serve as the foundational regulatory engine of a single continuous sensory/quiet continuum, overcoming `C1-v2`'s scalar PE stability-plasticity trade-off without hard k-WTA's secondary-chain starvation.
- **Behavior Enabled:** Unsupervised sensory encoding, continuous `Pool_G` mixed sensory/quiet lifetime (including `>=72`-step ITI quiet gaps inside acquisition plus extended `1200`-tick quiet window), non-destructive two-compartment consolidation, PE-mismatch regime-shift revision (`B1 -> C1_new`) while protecting untouched `A2 -> C2`, endogenous silent emission, and leak-free distributed state export.
- **Remaining Causal Gap (Honest Discovery Assessment):** On `17301..17304`, `ModContinuum` shows strong regime-shift revision advantage (`REGIME_MOD_INTACT` `s2_rev = +0.0519` vs `REGIME_SCALAR_ONLY = -0.1074`) and positive `INTACT` vs `SCALAR_ONLY` silent 2-hop consolidation (`cutB = +0.0033` vs `-0.1121`), while explicit `Graph-Transition-Agent` (`cutB = +0.1046`, `prec = 0.40`, `hit = 0.75`) and `Recurrent-Linear-Replay` (`1hop = +0.8152`, `2hop = +0.3682`) remain stronger on pure 1-hop/2-hop cueing, and competing-context `CONTEXT_TRANSPLANT` is positive (`+0.0038`) but much smaller than isolated `ModContext-Oja` (`+0.3750`).

---

## 2. Substrate Architecture (`ModContinuum`, `N = 4096`)

1. **Zero Global Hard k-WTA:** Neither `L_sens` nor `L_assoc` uses `std::nth_element` or global top-$K$ pruning.
   - **`L_sens` (`4096 x 1024`):** Unsupervised adaptation via within-column softmax ($\beta = 28.0$) and local column-mean-subtracted soft divisive encoding (`encode_sensory_soft`).
   - **`L_assoc` (`64` micro-columns $\times$ `64` nodes, `k_rec = 128`):** Firing rate uses local micro-column + recurrent divisive normalization:
     $$\text{fire}_i = \frac{\tanh(3.2 \cdot (\text{drive}_i - \theta_i))}{1 + d_{\text{col}} \cdot \text{col\_sum}_{c(i)} + d_{\text{glob}} \cdot \text{intra\_a}_i}$$
2. **Multidimensional Context Regulation ($m(t) \in \mathbb{R}^6$):**
   - `P_ctx` (`6 x 4096`) updated online via Sanger's GHA on $(a_i - \bar{a}_i)$ plus 6 internal signals (novelty, coherence, PE, learning progress, and slow population modes) with heterogeneous timescales $\alpha_m = \{0.32, 0.22, 0.14, 0.08, 0.04, 0.02\}$.
   - Selective gain $g_i \propto \exp(0.35(h_i - 0.5) + 0.30 (r_{\text{gain}, i} \cdot m - \overline{r_{\text{gain}} \cdot m}))$, normalized to match scalar homeostasis mean gain.
   - Selective plasticity $\eta_i = \text{clamp}(\exp(0.85 \cdot r_{\text{plast}, i} \cdot m), 0.15, 3.0)$ modulating both Hebbian/eligibility consolidation and PE-mismatch reconsolidation.
3. **Continuous Mixed Sensory/Quiet Lifetime (Zero Role-ID / Phase Oracle):**
   - ONE single `ModContinuumState::step(...)` law executes at every tick across acquisition (`T_P1=2100`, `T_P2=3600`, with `Pool_G` Rest + `>=72`-step ITI natural quiet gaps) and extended silence (`T_SILENT=1200`).
   - Zero `world_role`, `is_hazard`, `allow_speak`, `is_idle_window`, or `hazard_learned` in any input, plasticity rule, or emission gate.
   - Endogenous `coh_gate` suppresses `NoisyTV` without hard k-WTA.

---

## 3. Anti-Leak, Controls & Audit Specifications

1. **Same-History & Causal Controls:**
   - `INTACT` (`ModContinuum`, $m(t)$ active)
   - `SCALAR_ONLY` ($m(t) = 0$, identical soft local divisive substrate)
   - `NO_IDLE_LITERAL` (identical acquisition history, `T_SILENT = 0`)
   - `ELAPSED_PASSIVE` (endogenous rebound cut + plasticity frozen in silence)
   - `SHAM_IDLE` (inter-node recurrent links cut + sham rebound in silence)
   - `FREEZE_PLAST_SILENT` (rebound active, plasticity frozen in silence)
   - `ROUTINE_QUIET` (routine `A3->B3->C3` + `NoisyTV` only; tests quiet abstention)
   - `Graph-Transition-Agent` & `Recurrent-Linear-Replay` (fair baselines on exact same `obs_pairs` stream)
2. **Audit Fields & Provenance:**
   - `idle_sw`: actual sensory writes during silence (must be `0`).
   - `idle_sw_plast`: plasticity ticks during silence (`1200` for `INTACT`, `0` for `FREEZE_PLAST_SILENT`/`ELAPSED_PASSIVE`).
   - `root_hit` vs `event_recall = min(1.0, good_utters / 4.0)` reported separately (no `event_recall == root_hit` conflation).
   - `finite_audit`: runtime `std::isfinite` check on every node/state variable at every tick.
   - `ckpt_verified`: runtime checked state-copy/resume equivalence check.
   - `commit_sha`: passed via `--commit-sha` CLI from frozen git SHA.
3. **Leak-Free Distributed State Dump (`--dump-states`):**
   - `74-d` vector: `64` micro-column spatial means + `6` `m[0..5]` context dimensions + `4` global scalars (`coh_gate`, `nu_ema`, `mean_pa`, `mean_sa`). Zero role/cosine leaks in `state`.

---

## 4. Discovery Summary (`17301..17304`, `n=4`, `wall=182.80s`, `sha=04d5ac8`)

- **Suite A (Continuous Mixed Lifetime):**
  - `INTACT`: `1hop=+0.0479`, `C2T=+0.0040`, `2hop=+0.0015`, `cutB=+0.0033`, `lesAC=-0.0021`, `prec=0.08`, `hit=0.25`, `evrec=0.06`, `quiet=1.00`, `idle_sw=0`, `fin=1`.
  - `SCALAR_ONLY`: `1hop=+0.2335`, `C2T=+0.1355`, `2hop=-0.1097`, `cutB=-0.1121`, `lesAC=-0.1146`, `prec=0.00`, `hit=0.00`, `evrec=0.00`, `quiet=1.00`.
  - `NO_IDLE_LITERAL`: `cutB=+0.0351`, `prec=0.00`, `hit=0.00`.
  - `ELAPSED_PASSIVE`: `cutB=-0.0032`, `prec=0.00`, `hit=0.00`.
  - `SHAM_IDLE`: `cutB=+0.0020`, `prec=0.00`, `hit=0.00`.
  - `FREEZE_PLAST_SILENT`: `cutB=-0.0151`, `prec=0.06`, `hit=0.25`.
  - `Graph-Transition-Agent`: `1hop=+1.0000`, `2hop=+0.5099`, `cutB=+0.1046`, `prec=0.40`, `hit=0.75`, `evrec=0.75`.
  - `Recurrent-Linear-Replay`: `1hop=+0.8152`, `2hop=+0.3682`, `cutB=-0.1405`, `prec=0.62`, `hit=0.75`, `evrec=0.75`.
- **Suite B (Regime Shift `B1->C1_new` + Untouched `A2->C2`):**
  - `REGIME_MOD_INTACT`: `s1_old=+0.3085`, `s2_rev=+0.0519`, `new_prec=0.16`, `new_rec=0.25`, `fin=1`.
  - `REGIME_SCALAR_ONLY`: `s1_old=+0.2988`, `s2_rev=-0.1074`, `new_prec=0.00`, `new_rec=0.00`, `fin=1`.
- **Suite C (Competing-Context & Checkpoint):**
  - `COMP_CTX_TRANSPLANT`: `ctxA=-0.0099`, `ctxB=+0.0108`, `flip_nat=+0.0038`, `flip_match=+0.0037`, `ckpt_verified=true`, `fin=1`.

---

## 5. Predeclared Sealed Holdout Pass/Fail Criteria (`107301..107308`, `n=8`)

1. **Audit Gate (Mandatory):** `finite_audit == true` on all arms, `idle_sw == 0` on all silent arms, `ckpt_verified == true`, exact roots `107301..107308`, exact frozen `commit_sha`.
2. **Modulation Consolidation Advantage:** `INTACT` `cut_b > SCALAR_ONLY` `cut_b` AND `INTACT` `cut_b > 0` with `les_ac < cut_b`.
3. **Regime-Shift Revision Advantage:** `REGIME_MOD_INTACT` `s2_rev_cutb > REGIME_SCALAR_ONLY` `s2_rev_cutb` AND `REGIME_MOD_INTACT` `s2_rev_cutb > 0`.
4. **Endogenous Emission & Quiet Abstention:** `INTACT` `root_hit > 0` and `ROUTINE_QUIET` `routine_quiet >= 0.75`.
5. **Honest Baseline Reporting:** Report `Graph-Transition-Agent` and `Recurrent-Linear-Replay` side-by-side without hiding where explicit baselines win.
