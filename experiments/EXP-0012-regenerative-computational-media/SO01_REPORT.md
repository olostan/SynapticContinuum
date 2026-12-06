# EXP-0012 SO-01 — Scientific Report: Selective Internal Computation & Context-Sensitive Propagation

- **Status:** `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
- **Objective Issue:** `olostan/SynapticContinuum#44` (including PI Release Amendment `#issuecomment-7450270714`)
- **Research PR:** `olostan/SynapticContinuum#45` (`experiment/exp-0012-so01-selective-internal-comp`)
- **Base Commit:** `cc72064bf38b8740eea7619fa382c34a8736bb2e` (`main`, post-WP03 merge)
- **Frozen Candidate Commit (pre-holdout):** `14621a3` (`SO01_G0D1_unified`, all WP02/WP03 baselines and artifacts preserved untouched)
- **Hardware & Resource Accounting:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, macOS, Apple Clang C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - Cumulative campaign wall time: **~33 min** (`19:08–19:41 PST`, well within `120 min` nominal / `180 min` absolute cap).
  - Sealed holdout (`65k × 4` + 12k stim + `256k × 2` + `1M × 1`): **`162.65 s` real wall**, peak RSS **`733.5 MiB`** (`<= 40 GiB` cap), **`0` swaps**, **`0` watchdog aborts**, **`0` NaNs**.
  - Workers used: 1 independent skeptical code & controls auditor subagent (`research` / `flash` model); all heavy C++ runs executed sequentially on host.

---

## 1. Goal-Level Outcomes Summary

| Goal | Outcome | Scoped Evidence Summary (Sealed Fresh Holdout: `65k: 96001..96004`, `256k: 96101..96102`, `1M: 96201`) |
| :--- | :---: | :--- |
| **G0** — Preserve computational life & capacity | **ACHIEVED** | Solved WP03 H1 12k-step background saturation. Under 12,000-step continuous mixed stimulation (32 cues, no resets, `96001..96002`), BOTH Org A & Org B hold bounded desynchronized equilibrium (`bgA act=0.588, R=0.005–0.014`; `bgB act=0.585, R=0.002–0.021`), balanced two-way turnover (`0.043/0.043`), zero recipient latching (`rec(A/B)=0.0000/0.0000`), and `12/12 (100%)` frozen early Org B readout across all ages. No-cue 3k aging (`act=0.461–0.466, R<0.014`) and delayed post-recovery `R→B→R` (`del180=0.260–0.277` vs `cutB2R=0.016–0.018`, `14–17×` drop, `~48–50%` dynamic amplitude contribution) both pass. |
| **G1** — Internal activation becomes a stimulus | **ACHIEVED** | Across all 7 fresh holdout roots (`65k × 4`, `256k × 2`, `1M × 1`), zero direct external edges to `E_A` or `Org B` (`ext_to_B=0, S_A_to_B=0, A_dir_B=0`). Single brief external cue (`t=0..8`) to `S_A` triggers Org A → shared untyped `E_A` (matched internal emission dose `emit_dd=0.66%–1.26%`, nuisances `N6/N7 ≈ 0.06` vs `~49.0`) → cyclic non-identity Org B transform (`win=[2,0,1]`, `B_mar=+0.5085..+0.5102`, `nuis=0.0000`), frozen readout **`84/84 (100.0%)`** vs global-aggregate `46/84 (54.8%)` (`+45.2pp`). Probe-only `CUT_A_TO_B (t>=14)=0.0000`, energy-matched `SHUFFLE_E=-0.216..-0.058`, zero-external-cue `RESCUE_E_REPLAY=+0.5041..+0.5055` (`99.1%`), full recovery `recov(A/B)=0.0000/0.0000`. |
| **G2** — Context-sensitive internal computation | **ACHIEVED** | **G2a (orthogonal `BG_B` context, `pre_B=0, emit_dd=0`):** `interact=+0.5150..+0.5151`, full cyclic winner switch across all 3 emissions (`win0=[2,0,1] → win1=[1,2,0]`) on 7/7 roots, probe-only `CUT_BG_B_TO_REC_B=0.0000` (reverting all 3 winners to `[2,0,1]`), `STATIC_BG_B=0.0000`, `CUT_A_TO_B=0.0000`. **G2b (purely internal-history context, ZERO external input ever touches Org B):** `pre_B=0.0000`, `emit_dd=1.19%–1.34%`, `interact=+0.3022..+0.3045`, probe-only `CUT_BG_B=0.0010..0.0012` (`~280×` drop), `STATIC_BG_B=0.0010..0.0011`, `PASSIVE_M=0.237–0.238` (`~22%` dynamic carrier contribution), `CUT_A_TO_B=0.0000`. |
| **G3** — Indirect, less address-dependent comm | **PARTIAL PROGRESS** | Shared untyped emitter pool (`0` direct `A→B` edges) with local receptive tuning + `BG_B` receptor-state routing across 3 candidate assemblies (`B0..B2`) beats `FIXED_TYPED_BRIDGE` by `~2,000×` (`0.515 vs 0.0002`) and survives `±20°` receptive-angle heterogeneity (`B_mar=+0.509, G2=+0.509`). Graded `PARTIAL PROGRESS` because 2D projection angles (`kEmitCos`/`kEmitSin`, `b_base_ang`) remain engineered rather than learned, and routing was tested across 3 assemblies inside one Org B rather than two physically separate `Org B1`/`Org B2` organizations. |
| **G4** — Composition (exploratory) | **PARTIAL PROGRESS** | Closed-loop `Org A → E_A → Org B → BG_A → Org A` verified finite with post-recovery `pre(A/B)=0.0000/0.0000` and causal `B→BG_A` dependence (`bga_m 0.709 vs 0.460`, `delA 0.0033–0.0036 vs 0.0003–0.0004`, `~9×` drop), but effect amplitude on Org A is small (`~0.0035`) and `CUT_G4_FEEDBACK` was structural rather than probe-only. |

---

## 2. Scientific Diagnosis & Key Discoveries (Discovery Cycles 1–11)

1. **Analytical root cause of WP03 H1 12k-step background saturation (G0):**
   - In `wp03_H1_clean_m990`, background Hopf oscillators obey $\dot{r} = (\mu + 1.25 r^2 - 1.35 r^4)r$, with saddle-node bifurcation at $\mu_{\text{SN}} = -1.25^2 / (4 \times 1.35) = -0.28935$. Repeated `rec → bg` forcing (`rm_eff ≈ +0.42`) recruited dormant oscillators above $\mu = 0$, while at 100% occupancy and peak fatigue H1 gave $\mu = -0.2335 > -0.2894$, permanently trapping oscillators on the active limit cycle.
   - **Negative result (`G0_B2_rad40_m_adapt`):** Adding trace-coupled radial inhibition `bg_m_inh_rad = 0.12` caused global extinction (`act → 0.0072`); rejected.
   - **Solution (`G0_D1` / `SO01_G0D1_unified`):** Strictly local quadratic overcrowding inhibition (`-0.24 * nbr_amp^2`), mild local sparse boost (`0.04`), radial/trace decoupling (`rec_to_bg_rad_scale = 0.65`), and Sakaguchi-Kuramoto frustration (`1.45 rad`) return excess oscillators below $\mu_{\text{SN}}$ when locally overcrowded while stabilizing active dynamics at `act ≈ 0.58`, `R < 0.025`, and `~4.3%` balanced two-way turnover across 12,000 continuously stimulated steps.
2. **WP02/WP03 asymmetric lateral inhibition discovery:**
   - Diagnostic inspection revealed that even in immutable `wp03_H1_clean_m990`, asymmetric 1-way lateral inhibition (`R1 → R0` without `R0 → R1`) allowed `R1` to suppress `R0` on `C0` by `t = 38`. Upgrading to **symmetric 2-edge mutual lateral inhibition** plus a **quadratic `sens_r²` short-gap bandpass** on `A0` yielded 100% orthogonal `A0/A1/A2` and `B2/B0/B1` responses (`nuis = 0.0000`).
3. **Timescale separation for context-sensitive computation (G2):**
   - Fast `BG_B` integration (`0.14`) caused Org B to self-rotate its own receptive field mid-episode; separating Org B's fast computational timescale (~50 steps) from `BG_B`'s slower context timescale (`b_bg_m_rate = 0.014, b_bg_m_decay = 0.994`) prevented mid-episode self-rotation while preserving post-recovery context modulation (`pre_B = 0.0000`).
4. **Isotropic `L_2` carrier clamping:**
   - Replacing component-wise `clamp(x, -1, 1)` on `E_A` (which induced a `16.9%` `L_∞` energy bias between `0°` and `120°/240°`) with isotropic radial clamping (`emag <= 1.0`) reduced internal emission dose imbalance across `C0/C1/C2` to **`0.66%–1.26%`**.

---

## 3. Sealed Holdout Evidence (`runs/so01_holdout/*`)

### 3.1 Multi-Scale G1, G2, G3 & G4 Holdout Table (Frozen Discovery-Only Readouts)

| Scale & Root | `leak` | `G1 B_mar` | `emit_dd` | `B_reg / B_agg` | `cutA2B` | `shufE` | `rescue` | `G2_orth int (cutBGb)` | `win0 → win1` | `G2_intHist int (cutBGb)` | `G3 typed / jit20` | `G4 delA (cut)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `65k` `96001` | `0` | `+0.5102` | `0.99%` | `12 / 6` | `0.0000` | `-0.1209` | `+0.5055` | `+0.5150 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3022 (0.0011)` | `0.0003 / +0.510` | `0.0034 (0.0003)` |
| `65k` `96002` | `0` | `+0.5085` | `0.66%` | `12 / 7` | `0.0000` | `-0.0987` | `+0.5041` | `+0.5151 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3044 (0.0010)` | `0.0002 / +0.508` | `0.0036 (0.0004)` |
| `65k` `96003` | `0` | `+0.5095` | `1.26%` | `12 / 6` | `0.0000` | `-0.1036` | `+0.5048` | `+0.5150 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3033 (0.0012)` | `0.0003 / +0.509` | `0.0033 (0.0004)` |
| `65k` `96004` | `0` | `+0.5097` | `1.25%` | `12 / 6` | `0.0000` | `-0.0578` | `+0.5050` | `+0.5151 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3033 (0.0012)` | `0.0003 / +0.509` | `0.0034 (0.0004)` |
| `256k` `96101` | `0` | `+0.5091` | `0.88%` | `12 / 7` | `0.0000` | `-0.1926` | `+0.5045` | `+0.5151 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3032 (0.0010)` | `0.0002 / +0.509` | `0.0035 (0.0004)` |
| `256k` `96102` | `0` | `+0.5099` | `0.77%` | `12 / 7` | `0.0000` | `-0.2159` | `+0.5051` | `+0.5151 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3033 (0.0010)` | `0.0002 / +0.510` | `0.0035 (0.0004)` |
| `1M` `96201` | `0` | `+0.5095` | `0.70%` | `12 / 7` | `0.0000` | `-0.0901` | `+0.5048` | `+0.5151 (0.0000)` | `[2,0,1]→[1,2,0]` | `+0.3034 (0.0010)` | `0.0002 / +0.509` | `0.0035 (0.0004)` |

*All 7 roots: `sham = 0.0000`, `recov(A/B) = 0.0000 / 0.0000`, `pre_B = 0.0000`, `G2_orth emit_dd = 0.0000`, `G2_orth statBGb = 0.0000`, `G2_orth cutA2B = 0.0000`, `G2_orth cutBGb_win1 = [2,0,1]`.*

### 3.2 Same-Lifetime G0 12,000-Step Continuously Stimulated Stress Test (`65k`, `96001..96002`, 32 Mixed Cues, No Resets)

| Seed | Age | `bgA (act / R)` | `bgB (act / R)` | Turnover `a2d / d2a` | `rec_max_r (A / B)` | `A_mar` | `B_mar` | Early Frozen `B_reg / B_agg` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `96001` | `0` | `0.4454 / 0.0137` | `0.4481 / 0.0147` | `—` | `0.0000 / 0.0000` | `+0.5333` | `+0.5102` | `12/12` vs `6/12` |
| `96001` | `3000` | `0.5893 / 0.0062` | `0.5842 / 0.0212` | `0.0459 / 0.0553` | `0.0000 / 0.0000` | `+0.5336` | `+0.5102` | `12/12` vs `7/12` |
| `96001` | `6000` | `0.5884 / 0.0052` | `0.5860 / 0.0035` | `0.0438 / 0.0438` | `0.0000 / 0.0000` | `+0.5336` | `+0.5102` | `12/12` vs `7/12` |
| `96001` | `9000` | `0.5910 / 0.0127` | `0.5852 / 0.0117` | `0.0435 / 0.0436` | `0.0000 / 0.0000` | `+0.5336` | `+0.5102` | `12/12` vs `7/12` |
| `96001` | `12000` | `0.5875 / 0.0133` | `0.5861 / 0.0103` | `0.0431 / 0.0430` | `0.0000 / 0.0000` | `+0.5336` | `+0.5102` | `12/12` vs `7/12` |
| `96002` | `0` | `0.4494 / 0.0139` | `0.4539 / 0.0038` | `—` | `0.0000 / 0.0000` | `+0.5318` | `+0.5085` | `12/12` vs `7/12` |
| `96002` | `12000` | `0.5880 / 0.0141` | `0.5845 / 0.0117` | `0.0438 / 0.0437` | `0.0000 / 0.0000` | `+0.5321` | `+0.5087` | `12/12` vs `6/12` |

### 3.3 Independent Audit Addendum (`runs/so01_holdout/so01_audit_addendum.jsonl`, `96001..96002`)
- **No-Cue 3,000-step aging:** `bgA act=0.4609–0.4626, R=0.0061–0.0091`; `bgB act=0.4620–0.4660, R=0.0044–0.0131`; `turn=0.0050/0.0059`; `rec(A/B)=0.0000/0.0000`.
- **G0 Gate 6 (`del180` `R→B→R` on exact frozen law, `pre_r=0.0000`):** `INTACT = 0.2597 / 0.2767` vs `CUT_B2R_PROBE = 0.0184 / 0.0164` (`14–17×` drop), `CUT_R2B_THRU = 0.0181 / 0.0161` (`14–17×` drop), `STATIC_BG = 0.0180 / 0.0162`, `PASSIVE_M = 0.1367` (`~48–50%` dynamic background amplitude contribution).
- **`G2_intHist` full telemetry with strictly fixed local constant `ton_b = 0.35f`:** `N7_emit = 0.0559–0.0584`, `emit_dd = 1.19%–1.34%`, `interact = 0.3022–0.3045`, `cutBGb = 0.0010–0.0011`, `statBGb = 0.0010–0.0011`, `passM = 0.2370–0.2380` (`~22%` dynamic `BG_B` carrier contribution), `cutA2B = 0.0000`.

---

## 4. Honest Limitations, Engineered Scaffolding & Independent Audit Disclosures

Per the skeptical auditor's review, the following scope limits and engineered elements are explicitly disclosed:
1. **Engineered representational geometry:** While `E_A → B` has zero destination-addressed edges, `E_A` projects presynaptic `A0..A2` (`g.role[j]`) onto hardcoded 120°-spaced unit vectors (`kEmitCos`/`kEmitSin`), and `B0..B2` use hardcoded base receptive angles (`b_base_ang`) rotated by `b_ctx_rot_gain = 6.0f`. This establishes a mechanistic proof-of-principle for selective, context-modulated internal computation rather than emergent unsupervised representation learning.
2. **`G2_orth` vs. `G2_intHist` context delivery:** `G2_orth` injects `st.m += 0.65f` directly into `BG_B` to guarantee bit-identical Org A emission (`emit_dd = 0.0000`). Only `G2_intHist` establishes `BG_B` context purely via prior internal propagation (`Org A → E_A → Org B → BG_B`, `0` external edges to Org B, `emit_dd = 1.19%–1.34%`).
3. **`RESCUE_E_REPLAY` approximation:** Replays the spatial mean `(ex, ey, em)` of `E_A` uniformly to `E_A` nodes with a 1-step lag relative to intact dynamics.
4. **Probe baseline `ton_b`:** `so01_main.cpp` passed a checkpoint-measured scalar `ton_b = b_bg_act * 0.78` into `eval_*` probes; the audit addendum verified bit-equivalent `G2_intHist` behavior (`0.3022 / 0.3045`) using a strictly fixed local constant `0.35f`.
5. **Horizon & scale bounds:** 12k-step continuous stimulation was verified on `65k` (`96001..96002`), not on `96003..96004`, `256k`, or `1M`. Results are scoped to tested finite horizons (`<= 12,000` steps) and stimulus-initiated internal propagation (not spontaneous endogenous initiation).

---

## 5. Exact Reproducibility Commands

```bash
cd experiments/EXP-0012-regenerative-computational-media
make build/exp0012_so01 build/exp0012_so01_g0 build/exp0012_so01_audit
./build/exp0012_so01 --mode tests --out runs/so01
./build/exp0012_so01 --mode holdout --out runs/so01_holdout
./build/exp0012_so01_audit --out runs/so01_holdout
```

**Completion Status:** `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
