# EXP-0012 SO-01 — Scientific Report: Selective Internal Computation & Context-Sensitive Propagation

- **Status:** `READY FOR SCIENTIFIC OBJECTIVE REVIEW` (Focused PI Scientific Closeout complete; all historical WP02/WP03 and initial SO-01 holdout artifacts preserved untouched)
- **Objective Issue:** `olostan/SynapticContinuum#44` (including PI Release Amendment `#issuecomment-7450270714`)
- **Research PR:** `olostan/SynapticContinuum#45` (`experiment/exp-0012-so01-selective-internal-comp`)
- **Base Commit:** `cc72064bf38b8740eea7619fa382c34a8736bb2e` (`main`, post-WP03 merge)
- **Frozen Candidate Commit:** `14621a31845491083151c6f3c79329e575d48e89` (`SO01_G0D1_unified`)
- **Prospective Closeout Amendment (PI Review `#issuecomment-7451508954`):** Fixed `b_local_tonic = 0.35f` uniformly in `So01LawConfig` across parent lifetimes, clones, probes, controls, tests, and replay (eliminating checkpoint-derived `ton_b`); corrected `ek == 7` non-fallthrough on `CUT_G4_FEEDBACK` (verified by `T7_G4CutNoFallthrough`); added fail-closed checks (`7/7` executor-reported tests, `T3 <= 5%`, external `900s` OS timeout wrapper) and fresh 4-root `65k` closeout panel (`97001..97004`). All other local equations and frozen parameters are identical to `14621a3`.
- **Hardware & Resource Accounting:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, macOS, Apple Clang C++20 `-O3 -mcpu=native -fno-fast-math -ffp-contract=off`).
  - Cumulative wall time: **~41 min** (`33 min` initial campaign + `8 min` focused closeout; well within `120 min` nominal / `180 min` absolute cap).
  - Initial sealed holdout (`65k × 4`, `256k × 2`, `1M × 1`): `162.65 s` real wall, peak RSS `733.5 MiB`, `0` swaps, `0` aborts.
  - Focused closeout (`65k × 4` full 12k-step lifetimes + early/aged G0/G1/G2/G4): **`62.57 s` real wall**, peak RSS **`67.1 MiB`** (`<= 40 GiB` cap), **`0` swaps**, **`0` watchdog aborts**, **`0` NaNs**, external `900s` deadline wrapper passed cleanly.

---

## 1. Goal-Level Outcomes (Scoped to Tested Finite Horizons)

| Goal | Final Outcome | Scoped Evidence & Exact Unmet Sub-Criteria (Closeout Panel `97001..97004` + Holdout `96001..96201`) |
| :--- | :---: | :--- |
| **G0** — Preserve computational life & capacity | **PARTIAL PROGRESS** | **Achieved:** Solved WP03 H1 12k-step background saturation across all 4 fresh `65k` closeout roots (`97001..97004`, uniform `b_local_tonic = 0.35f`, 32 mixed cues, no resets): `bgA act=0.588–0.591, R<0.016, turnA=0.048/0.048`; `bgB act=0.577–0.582, R<0.027, turnB=0.048–0.053`; `rec(A/B)=0.0000/0.0000`; `240/240 (100%)` frozen early Org B predictions across all 5 ages (`0..12k`); no-cue 3k aging (`act=0.461–0.466, R<0.014`). Late-calibrated readout omitted because frozen early readout scored `100%` (zero drift). **Unmet sub-criterion:** Unified Org A delayed `R_A → BG_A → R_A` (`t_probe=180`) amplitude contrast is `0.0029–0.0032` vs `cutBGA/cutR2B=0.0009–0.0010` (`3.1–3.5×`), below the WP03-calibrated `>=0.05 / >=5×` floor because orthogonal `A0..A2` saturate cleanly at ceiling `0.512` on `C1` probe (single-org predecessor `so01_g0` passed at `0.260–0.277, 14–17×`; unified Org B reciprocal loop `B → BG_B → B` passes massively at `0.304, ~1,500×`). |
| **G1** — Internal activation becomes a stimulus | **PARTIAL PROGRESS** | **Engineered selective transmission ACHIEVED** across 4/4 fresh closeout roots (`97001..97004`) at BOTH `age = 0` AND aged `age = 12,000` (and 7/7 prior `65k/256k/1M` holdout roots): zero external leakage (`ext_to_B=0, S_A_to_B=0, A_direct_to_B=0`), matched external (`2.6e-9`) and actual delivered receiver-edge (`0.66%–1.26%`) doses for informative classes (external nuisances are external-dose matched, internal carrier doses are `~0.06` vs `~49`), `B_mar=+0.5087..+0.5100`, `100%` regional vs `~56%` aggregate readout, probe-only `CUT_A_TO_B (t>=14)=0.0000`, `SHUFFLE_E` drops between-class separation `4.6–9.3×` (`0.514 → 0.056–0.112`, `jit=0.162–0.235, nuis=0.000`), **0-lag spatially exact per-node `RESCUE_E_REPLAY`** reproduces intact Org B to `max_err = 0.000000` with zero external stimulus, and full recovery `0.0000`. **Unmet sub-criterion (transformation):** On the matched-direction, matched-delivered-dose (`15.12` and `8.40`) Sustained vs. Fragmented temporal challenge, Org B ignited identically (`0.5162` vs `0.5155`), matching the static linear matched-filter relay (`15.12` vs `15.12`). Downstream computation beyond engineered cyclic class routing + leaky thresholded integration is not yet demonstrated. |
| **G2** — Context-sensitive internal computation | **ACHIEVED** | **Unconfounded internal-history factorial (`G2b_intHist_exactReplay`) PASSED** across 4/4 fresh `65k` roots (`97001..97004`) at BOTH `age = 0` AND aged `age = 12,000` using **bit-identical frozen per-node internal emission replay** (`rx_trace_max_diff = 0.000000`, `pre_B = 0.0000`, `sham = 0.0000`, zero external input ever touches Org B): `interact = +0.3020..+0.3051`, **within-context margins `b_mar_ctx0 = +0.5141..+0.5146` and `b_mar_ctx1 = +0.4074..+0.4091`** (`>> 0.06` floor despite partial winner collapse `win0=[2,0,1] → win1=[0,0,2]`), probe-only `CUT_BG_B = 0.0002` (`~1,500×` drop), `STATIC_BG_B = 0.0002`, `PASSIVE_M = 0.2350–0.2375` (nonlinear intervention contrast vs intact `0.304`), `CUT_A_TO_B = 0.0000`. Externally imposed `G2a_orth` positive control also passes at `age = 0` and `12,000` (`interact = +0.515`, full cyclic switch `[2,0,1] → [1,2,0]`, `CUT_BG_B = 0.0000`). |
| **G3** — Indirect communication (stretch) | **PARTIAL PROGRESS** | Shared untyped carrier (`0` direct `A→B` edges) with local receiver-side receptive matching and `±20°` per-node angle heterogeneity (`B_mar=+0.509, G2=+0.509`). `FIXED_TYPED_BRIDGE` comparator lacks a context-dependent receptive-angle path by design, so its near-zero G2 interaction (`0.0002`) is a designed structural contrast rather than a matched-mechanism comparison. 2D representational geometry remains engineered; tested across 3 assemblies inside one Org B rather than separate `Org B1/B2`. |
| **G4** — Composition (exploratory) | **PARTIAL PROGRESS** | `ek == 7` non-fallthrough defect fixed and verified (`T7_G4CutNoFallthrough: PASS`). Re-evaluated on `97001..97004`: `bga_m 0.709 vs 0.460`, `delA 0.00344–0.00352 vs 0.00036–0.00038` (`~9.3×` structural feedback ablation drop, `pre_a ~ 1e-19, pre_b ~ 1e-13`). Effect magnitude on Org A remains small and structural rather than probe-only; retained as exploratory contrast. |

---

## 2. Focused Closeout Evidence (`runs/so01_closeout/*`, Fresh `65k` Panel `97001..97004`)

All executor-reported fail-closed unit tests passed (`7/7` in `runs/so01_closeout/so01_closeout_tests.json`): `T1_ZeroLeakageInclA2B`, `T2_ExactShamClone` (`0.0`), `T3_DoseBalance5pct` (`ext=2.63e-9, rx=0.90%`), `T4_ProbeCutCollapses`, `T5_FiniteBounded`, `T6_WatchdogFailClosed`, `T7_G4CutNoFallthrough`.

### 2.1 Aged Continuous `12,000`-Step Lifetime with Separate `bgA`/`bgB` Turnover (`so01_closeout_g0_12k.jsonl`, `age = 12,000`)

| Fresh Root | `bgA (act / R)` | `turnA (a2d / d2a)` | `bgB (act / R)` | `turnB (a2d / d2a)` | `rec (A / B)` | `ext_dd / rx_dd` | `B_mar` | Frozen `B_reg / B_agg` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `97001` | `0.5900 / 0.0091` | `0.0482 / 0.0484` | `0.5818 / 0.0201` | `0.0530 / 0.0532` | `0.0000 / 0.0000` | `0.00% / 0.90%` | `+0.5088` | `12/12` vs `7/12` |
| `97002` | `0.5906 / 0.0133` | `0.0483 / 0.0484` | `0.5790 / 0.0245` | `0.0534 / 0.0535` | `0.0000 / 0.0000` | `0.00% / 0.99%` | `+0.5088` | `12/12` vs `6/12` |
| `97003` | `0.5904 / 0.0079` | `0.0480 / 0.0483` | `0.5768 / 0.0128` | `0.0481 / 0.0480` | `0.0000 / 0.0000` | `0.00% / 1.11%` | `+0.5093` | `12/12` vs `7/12` |
| `97004` | `0.5881 / 0.0054` | `0.0486 / 0.0484` | `0.5803 / 0.0087` | `0.0529 / 0.0530` | `0.0000 / 0.0000` | `0.00% / 1.18%` | `+0.5087` | `12/12` vs `8/12` |

*Across all 20 checkpoints (`4` roots × `5` ages `0, 3k, 6k, 9k, 12k`): `valid = true` (`20/20`), `B_reg = 240/240 (100.0%)` vs `B_agg = 138/240 (57.5%)`.*

### 2.2 Unified `R_A → BG_A → R_A` (`so01_closeout_g0_r2b2r_unified.jsonl`) & G1 Transformation Challenge (`so01_closeout_g1_transform.jsonl`)

| Root & Age | Unified `R→B→R` (`INT / cutBGA / cutR2B / passM`) | `shuf` (`btw / jit / nuis`) | 0-Lag Exact Replay `max_err` | Transform `sustPeak / fragPeak` (`dose=15.12`) | Static Relay `S / F` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `97001..97004` (`age=0`) | `0.0030–0.0032 / 0.0009–0.0010 / 0.0009–0.0010 / 0.0029–0.0031` | `0.094–0.112 / 0.181–0.210 / 0.000` | `0.000000` | `0.5162 / 0.5155` | `15.1200 / 15.1200` |
| `97001..97004` (`age=12k`) | `0.0029–0.0031 / 0.0009–0.0010 / 0.0009–0.0010 / 0.0029–0.0031` | `0.056–0.109 / 0.162–0.235 / 0.000` | `0.000000` | `0.5161 / 0.5155` | `15.1200 / 15.1200` |

### 2.3 Unconfounded G2 Factorial (`so01_closeout_g2_unconfounded.jsonl`, Bit-Identical Per-Node Replay `rx_trace_max_diff = 0.000000`)

| Arm & Age (`97001..97004`) | `pre_B` | `rxDiff` | `interact` | `b_mar_ctx0 / b_mar_ctx1` | `win0 → win1` | `cut_bgb` | `stat_bgb` | `pass_m` | `cut_a2b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G2b_intHist` (`age=0`)** | `0.0000` | `0.000000` | `+0.3020..+0.3030` | `+0.5143..+0.5146 / +0.4074..+0.4085` | `[2,0,1] → [0,0,2]` | `0.0002` | `0.0002` | `0.2369..0.2374` | `0.0000` |
| **`G2b_intHist` (`age=12k`)** | `0.0000` | `0.000000` | `+0.3040..+0.3051` | `+0.5141..+0.5144 / +0.4081..+0.4091` | `[2,0,1] → [0,0,2]` | `0.0002` | `0.0002` | `0.2350..0.2375` | `0.0000` |
| `G2a_orth` (`age=0 & 12k`) | `0.0000` | `0.000000` | `+0.5148..+0.5152` | `+0.5139..+0.5145 / +0.5150..+0.5154` | `[2,0,1] → [1,2,0]` | `0.0000` | `0.0000` | `0.5157..0.5158` | `0.0000` |

*All raw 9D no-emission-subtracted cell vectors (`diff_ctx0`, `diff_ctx1`) and `win1_cutbgb = [2,0,1]` are exported in `runs/so01_closeout/so01_closeout_g2_unconfounded.jsonl`.*

---

## 3. Preserved Historical Holdout (`runs/so01_holdout/*`) & Multi-Scale Notes

Initial sealed holdout runs (`65k: 96001..96004`, `256k: 96101..96102`, `1M: 96201`, plus `so01_audit_addendum.jsonl`) remain preserved untouched with SHA-256 hashes in `so01_manifest.yaml`. Note that `256k` and `1M` use 4 replicated 16-module groups (`M = 64`) with inter-group background links and synchronous sensory input to each group, establishing robustness under replicated modular scale rather than integrated million-node self-organization.

---

## 4. Honest Limitations, Disclosures & Recommended Follow-Up

1. **Engineered geometry vs. emergent computation:** `E_A` projects presynaptic `A0..A2` (`g.role[j]`) onto hardcoded 120°-spaced unit vectors and `B0..B2` use hardcoded base receptive angles rotated by `BG_B`. This is an engineered mechanistic scaffold proving selective causal transmission and unconfounded context-dependent routing, not emergent semantic organization or spontaneous thought.
2. **Non-relay transformation gap (G1):** Because Org B's coincidence gate acts as a leaky thresholded integrator (`emit_slow_decay = 0.94`), it ignited identically on matched-dose Sustained and Fragmented pulse trains. A future objective targeting true non-relay downstream computation should pair Org B with a genuine nonlinear temporal/relational computation (e.g., burst-duration/inter-burst-interval discrimination or conjunctive two-source integration) that a static matched filter cannot replicate.
3. **Unified Org A `R→B→R` saturation tradeoff (G0):** Fixing WP02/WP03's asymmetric 1-way lateral inhibition eliminated cross-talk in Org A but drove `C1` probe to ceiling `0.512`, compressing `R_A → BG_A → R_A` amplitude contrast to `0.003` (`3.3×`). Testing subthreshold/graded Org A probes or nonsaturating modulation would restore measurable `R_A → BG_A → R_A` dynamic range in the unified medium.
4. **Intervention contrast vs. additive attribution:** `PASSIVE_M_B_ONLY` (`0.237` vs intact `0.304`) modifies nonlinear dynamics and is reported as a nonlinear intervention contrast, not an additive percentage decomposition. All initial `eval_g1` replay runs (`runs/so01_holdout/*`) used approximate spatial-mean replay with a 1-step lag (`t=64`, emission integration `10..64`), whereas closeout `runs/so01_closeout/*` uses 0-lag spatially exact per-node replay (`max_err = 0.000000`).

---

## 5. Exact Reproducibility Commands

```bash
cd experiments/EXP-0012-regenerative-computational-media
make build/exp0012_so01 build/exp0012_so01_g0 build/exp0012_so01_audit build/exp0012_so01_closeout
./build/exp0012_so01 --mode tests --out runs/so01
./build/exp0012_so01 --mode holdout --out runs/so01_holdout
./build/exp0012_so01_audit --out runs/so01_holdout
python3 -c 'import subprocess,sys; sys.exit(subprocess.run(["/usr/bin/time","-l","./build/exp0012_so01_closeout","--out","runs/so01_closeout","--max_wall","840"],timeout=900).returncode)'
```

**Completion Status:** `READY FOR SCIENTIFIC OBJECTIVE REVIEW`
