# EXP-0012 SO-01 — Investigation Ledger

**Started:** 2026-12-05 19:08 PST (`2026-12-06 03:08 UTC`)  
**Base Commit:** `cc72064` (`main`, post-WP03 merge)  
**Lead:** Antigravity Neon  
**PR:** `https://github.com/olostan/SynapticContinuum/pull/45`  
**Budget:** 2h nominal (until 21:08 PST) / 3h absolute (until 22:08 PST)

---

## Status Dashboard (FOCUSED PI CLOSEOUT COMPLETE — READY FOR SCIENTIFIC OBJECTIVE REVIEW)

| Goal | Final Outcome | Closeout Evidence (`65k: 97001..97004`, uniform `b_local_tonic=0.35f`, early & aged `12k`) |
| :--- | :---: | :--- |
| **G0** (Life & capacity under continuous stim) | **PARTIAL PROGRESS** | 12k-step continuous stim (`4/4` roots, `20/20` valid): `bgA act=0.588–0.591, R<0.016, turnA=0.048/0.048`; `bgB act=0.577–0.582, R<0.027, turnB=0.048–0.053`; `rec=0/0`; `240/240 (100%)` frozen Org B acc. Unified Org A `R→B→R` (`del180`) is `0.0029–0.0032` (`3.1–3.5×`), below `>=0.05/5×` floor (honestly scoped partial). |
| **G1** (Internal activation → downstream Org B) | **PARTIAL PROGRESS** | Engineered selective transmission ACHIEVED at `age=0 & 12k`: `zero_leak=0` (incl. `A_dir_B=0`), `B_mar=+0.509`, `100%` reg vs `56%` agg, `rx_dd<=1.2%`, `cutA2B=0`, `shuf_btw=0.056–0.112` (`4.6–9.3×` drop), 0-lag exact per-node replay `max_err=0.000000`. Transformation criterion PARTIAL: Sustained vs Fragmented matched-dose (`15.12`) ignited identically (`0.5162` vs `0.5155`). |
| **G2** (Context-sensitive internal computation) | **ACHIEVED** | Unconfounded `G2b_intHist` with bit-identical per-node replay (`rxDiff=0.000000`, `preB=0`, 0 ext input to Org B) at BOTH `age=0` AND `age=12k`: `interact=+0.302–0.305`, `b_mar_ctx0/1=+0.514/+0.408` (`>>0.06`), `cutBGb=0.0002` (`~1,500×`), `passM=0.237`, `cutA2B=0`. `G2a_orth` positive control passes (`+0.515`, `[2,0,1]→[1,2,0]`). |
| **G3** (Indirect, less address-dependent comm) | **PARTIAL PROGRESS** | Shared untyped carrier + `±20°` per-node angle jitter; engineered 2D geometry & designed difference vs `FIXED_TYPED_BRIDGE` disclosed. |
| **G4** (Composition / closed-loop feedback) | **PARTIAL PROGRESS** | Fixed `ek==7` non-fallthrough (`T7 PASS`); `97001..97004`: `bga_m 0.709 vs 0.460`, `delA 0.00344–0.00352 vs 0.00036–0.00038` (`~9.3×`, structural cut, exploratory). |

---

## Chronological Discovery Log

### Entry 0 — Campaign Initialization & First-Principles G0 Diagnosis (19:08–19:12 PST)
- Base commit `cc72064` (`main`, post-WP03 merge). Opened PR #45 with `SO01_SPEC.md`, `so01_manifest.yaml`, `SO01_LEDGER.md`.
- Diagnosed WP03 H1 12k-step background saturation: `rec→bg` radial forcing pushes dormant oscillators past $\mu=0$, while at `act=1.0`, H1's $\mu=-0.2335 > \mu_{\text{SN}}=-0.2894$, permanently trapping oscillators on the limit cycle.

### Entry 1 — G0 Cycles 1–2: Solving Cumulative-Stimulation Saturation (19:12–19:15 PST)
- Tested 7 local homeostatic laws against immutable `wp03_H1_clean_m990` on 12,000-step continuously stimulated stress test (`runs/so01/cycle1_g0_screen_16k.jsonl`, `runs/so01/cycle2_g0_65k.jsonl`):
  - **Negative result (`G0_B2_rad40_m_adapt`):** `bg_m_inh_rad=0.12` caused background extinction (`act → 0.0072`); rejected.
  - **Winner (`G0_D1_rad65_frust115`):** Quadratic local overcrowding inhibition (`bg_amp_inh_quad=0.24`) + mild local sparse boost (`0.04`) + radial/trace balance (`rec_to_bg_rad_scale=0.65`) + Sakaguchi-Kuramoto frustration (`1.15`, later `1.45`) held `65k` `act=0.545`, `R=0.003–0.017`, `turn=0.024/0.024`, `rec_r=0.0000`, `mar30=+0.1136`, and preserved `del180=0.122 vs cutB2R=0.005 (24.4×)` with dynamic amplitude contribution (`passM=0.112`).
  - Documented alternatives: `G0_D2_rad100_frust125` (zero radial attenuation, `act=0.510, R=0.114`) and `G0_B1_rad25_overcrowd` (`act=0.455, R=0.007`).

### Entry 2 — G1/G2/G3/G4 Multi-Organization Medium & Cycles 3–11 (19:16–19:35 PST)
- Built `src/so01_medium.hpp` and `src/so01_main.cpp`: 16-module scalable group (`Org A: S_A, A0..A2, BG_A` → `Shared Untyped Carrier E_A` → `Org B: B0..B2, BG_B`) with hard programmatic zero-leakage edge audit (`ext_to_B=0, S_A_to_B=0, A_dir_B=0`).
- **Key scientific debugging discoveries along the way:**
  1. *Transient ignition before `t=14` (`T4` unit test catch):* Slowing `E_A`'s temporal coincidence envelope (`emit_slow_decay=0.94, emit_slow_rate=0.055, b_in_coinc_th=0.24`) guaranteed zero ignition before `t=14` (`T4: cut_btw=0, cut_max_r=0`).
  2. *Mid-episode context self-rotation (Cycle 1→2):* Fast `BG_B` integration caused `Org B` to self-rotate mid-response; slowing `BG_B` (`b_bg_m_rate=0.014, b_bg_m_decay=0.994`) separated fast computation (~50 steps) from slow context (~250 steps).
  3. *WP02/WP03 one-way lateral inhibition artifact (Cycle 7→11):* Diagnostic revealed that even in WP03 H1, `R1` killed `R0` on `C0` by `t=38` due to asymmetric 1-way lateral inhibition. Adding **symmetric 2-edge mutual lateral inhibition** + **quadratic `sens_r²` short-gap bandpass** on `A0` produced 100% clean orthogonal `A0/A1/A2` and `B2/B0/B1` responses with zero nuisance leakage (`0.0000`).
  4. *Box-clamp anisotropy on `E_A` (Cycle 11):* Replacing component-wise `clamp(x,-1,1)` with isotropic `L_2` radial clamping (`emag <= 1.0`) dropped internal emission dose imbalance from `16.9%` to **`1.15%`** (`T3_DoseBalance: PASS`, 5/5 unit tests PASS).
- **Candidate Frozen for Sealed Holdout:** `SO01_G0D1_unified` (committed before running `--mode holdout` on fresh roots `96001..96004`, `96101..96102`, `96201`).
