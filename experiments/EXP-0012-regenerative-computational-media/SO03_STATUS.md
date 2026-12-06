# EXP-0012 SO-03 — Live Scientific Status (`Adaptive Computational Ecology`)

- **Final Status:** `COMPLETED — READY FOR SCIENTIFIC OBJECTIVE REVIEW`
- **Last Updated:** `2026-12-06T03:35:00-08:00`
- **Campaign Start → End:** `2026-12-06T00:03:10-08:00` → `2026-12-06T03:38:00-08:00` (`~3h 35m` cumulative elapsed / `10h` soft horizon)
- **Charter:** `olostan/SynapticContinuum#48` (PI Release `#issuecomment-7454078467`)
- **Accepted Main Baseline SHA:** `8244ed964dc8a07d6c0a19ece420bf2802ceb6ca`
- **Frozen Candidate SHA:** `1b0f718c22ecc6754fea024d3b7fcdfd49adb95a` (0 bytes diff on `src/` & `SO03_SPEC.md` post-freeze)
- **Research Branch / PR:** `experiment/exp-0012-so03-adaptive-computational-ecology` / `olostan/SynapticContinuum#49`

---

## Final Stop Reason
Genuine scientific closeout after completing 6 iterative discovery phases (`28+` variants across 4 distinct families), independent Pre-Freeze Audit (`GO`, `8/8` fail-closed tests PASS), all **5 fresh untouched sealed holdout suites (`13` JSON artifacts, `5,837.6 s` compute, `1.03 GiB` peak RSS, `0` swaps, `0` NaNs, `sw_ok=True`, `shuf_dose_ok=True`)**, and independent Post-Holdout Audit (`diag-auditor`). Further re-tuning on exposed `99501..99504` / `99601..99602` roots is scientifically unwarranted; full evidence, limitations, and next-generation hypotheses are recorded in `SO03_REPORT.md` and `so03_manifest.yaml`.

---

## Summary of Audited Sealed Holdout Outcomes
- **Claim 1 (`SO03_P1_ModSTP` Arbitrary-Phase `Aged_INTACT` without `sens_gate`):** **PARTIAL PASS** — `65k` `acc=0.781, mnA=+0.343` (beats `M5_REF 0.562/+0.102` on `4/4` roots); `256k` `acc=0.875, mnA=+0.317, minA=+0.001`; `G3 H_shuf |D|=0.036` (**23×** better than `M5_REF 0.830`); `CR` reversal `+0.524 -> -0.954`; `x_stp` & `nu_nov` causal necessity confirmed by `ablation65k` (`no_bore` neutral at `65k`).
- **Claim 2 (`SO03_P2_BGAdapt` Downstream Org B `U_B_sub`):** **PARTIAL** — `65k` `UA=+0.424, UB=+0.174 (11.11×)` beating `CUT (-0.092)` & `SHUFFLED (+0.040)`; `256k` `UA=+0.310, UB=+0.160 (10.54×)` beating all controls (ZERO `sens_gate`); caveat: `65k` margin over `PASSIVE (+0.093)` is `+0.081 < +0.10` and extended window also reveals `M5_REF UB=+0.157`.
- **Claim 3 (`Track D` Closed-Loop Foraging on `P2_BG_ADAPT`):** **FALSIFIED ON `P2_BG_ADAPT`** (`0.391` beat `SHAM 0.148` & `CUT_A_TO_B 0.000` but lost to `P2_no_bg_adapt 0.656` and `M5_REF 0.688/0.812`, proving `bg_b_base` over-subtracted `ctx_sig` at `65k`/`256k`).
- **Claim 4 (`50k` Uninterrupted Vitality, `256k` Scaling, & `G2` Replay Fix):** **ACHIEVED** — `50,000` silent steps (`0` latched, `0` NaNs, `sw_ok=true`, `100% b_rec`), `G2 interact=0.515–0.516 (rx=0)`, Metal 4 GPU `5.96e-08` 1-step parity & `2.78–3.02×` speedup (`50k` steps in `6.37s`).
- **Claim 5 (`SO03_C_Fluid` Non-Hardwired Fluid Ecology):** **ACHIEVED ON CORE** (`4/4` fresh roots, ZERO `A0..A3`/`B0..B3` IDs or `kCos4`/`b_base_ang`: `Jaccard=0.255`, `Oja_mB=4.15×`, `tf(S/F)=6.52×/3,476×`, `IntAcc=1.000`).

---

## Resume Procedure for Any Fresh Session
Checkout `experiment/exp-0012-so03-adaptive-computational-ecology` (or merged successor), read `SO03_REPORT.md`, `SO03_SPEC.md`, and `so03_manifest.yaml`, and start new discovery/validation from `src/so03_apparatus.hpp` using fresh untouched seeds `>= 99701`.
