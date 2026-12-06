# EXP-0012 SO-04 — Live Research Status (`Integrated Adaptive Computational Medium`)

- **Campaign Charter:** `olostan/SynapticContinuum#50` (Operating Agreement v3: `issues/38#issuecomment-7461850877`)
- **Research Branch / PR:** `experiment/exp-0012-so04-integrated-medium` / `olostan/SynapticContinuum#51` (Draft)
- **Accepted Base Main SHA:** `48882e29574d7bde1bcf38d4aa5ef133875ff454` (merged SO-03 PR #49; all SO-01/02/03 files preserved strictly immutable)
- **Campaign Start:** `2026-12-06T10:14:34-08:00` (`2026-12-06T18:14:34Z`)
- **Soft Horizon / Heavy-Compute Cutoff:** `6h 00m` (`360 min`) → `2026-12-06T16:14:34-08:00` (+15m non-compute closeout cap `16:29:34-08:00`)
- **Elapsed / Remaining:** `~11 min` elapsed / `~349 min` remaining (`Epoch 1: Multi-Family Mechanism Discovery`)
- **Hardware & Health:** Apple M5 Pro (`18` CPU cores, `64 GiB` RAM, Metal 4 GPU); `0` swaps, `< 0.5 GiB` peak RSS so far, `so04_tests` **`9/9 PASS`** (`-Wall -Wextra -Werror`).

---

## 1. Epoch 0 Breakthrough Findings (Discovery Seeds `4001, 4002`, `N=16k`)

Epoch 0 (`diag-forensics`, `lit-theorist`, `apparatus-builder`, `fluid-analyst`) completed in ~10 minutes and **validated our independent critique of SO-03's framing** while pinpointing the exact physical root causes of all 4 bottlenecks:

1. **`Aged_INTACT` Failure-Mode Decomposition (`runs/so04_disc/forensics_epoch0.json`):**
   - `late_arrival = 0` across ALL 4 models. Every failure is either **self-refractoriness** (`br == k_last`, high `fat_q = 0.28–0.45`) or **rival preemption** (`k_win != br`, `inter_drive = 0.32–0.50`).
   - `SO03_P1_ModSTP` had **0 rival preemptions** on `4001`, and **4/4 failures were 100% self-refractoriness**! Nobody in SO-03 ever addressed self-refractoriness — which explains why even `P1` had negative `min_a` on 3/4 roots at 65k.
   - `SO03_P2_BGAdapt` / `P2_no_bg_adapt` had 50% self-refractoriness (`4/8`) + 50% rival preemption (`4/8`).
2. **100% Full-Law G4 (`NONE` ITI, Zero `CUT_BG_TO_A`) Breaks ALL SO-03 Models:**
   - Removing `CUT_BG_TO_A` from the 550-step training ITIs triggers `26–61` spontaneous events (`143k–1.04M` `iti_pdose`) that write bogus 1-hop `Z->W->X` weights at full `m5_eta_fast = 0.092`, collapsing `SO03_P2_BGAdapt` `U_A` from `+0.666/+0.848` down to `-0.011..+0.023`!
   - **Actionable Insight:** Gate 1-hop fast encoding (`eta_fast`) strongly by local sensory surprise (`nu_nov`), while 2-hop slow consolidation (`eta_slow`) runs during silent replay (`e_slow > floor`)!
3. **True Endogenous Factorial G2 Verified (`so04_tests` Test 6 & 7 PASS; `forensics_epoch0.json`):**
   - Natural 2-cycle sensory priming + settle drives `BG_B m` from `0.000` (H0) to `0.207–0.319` (H1) with **ZERO artificial boost to `role 12`**!
   - Replaying identical per-node `E_A(t)` (`deliv_diff = 0`) with no-emission subtraction yields `intact_ctx = 0.515–0.516` (`M5_REF`, `P2_no_bg_adapt`) and `cut_bgb_ctx = 0.00001–0.003` whenever `Rec_B` is settled (`a < 0.05` before replay). Matched-dose pulse ratio verified at `0.9980`.
4. **Track D `false_alarm_w > first_move_z` Root-Caused:**
   - Without `bg_b_base` (`M5_REF`, `P2_no_bg_adapt`), tonic `BG_B m = 0.20–0.34` rotates Org B's receptive angle `psi` by `+61° to +99°`, mapping the `X` cue onto `b_Z` -> immediate false-alarm move to `(Z+1)%4 = W`!
   - **Actionable Insight (Timescale Separation):** Slow `bg_b_base_rate ~ 0.0015–0.0025` (`tau ~ 400–700` steps) preserves full G2 context reception over short ~200-step histories while adapting out tonic 3500-step drift for clean Track D `first_move_z >> false_alarm_w`!
5. **Hardened Fluid Ecology Baseline (`runs/so04_disc/fluid_epoch0.json`):**
   - `C2_v4` passes isolated Oja ablation (**`1.98× / 1.99×`** over `Oja_OFF` with `Pool_A` plast ON), continuous no-reset 2500-step mature lifetime (`bursts=5/5, latch=0, IntAcc_arb=1.000`), and selective emergent-assembly perturbation (`PB` drops `-15.5% / -33.9%` vs Sham `+1.4% / -1.6%`).
   - Under exact matched-dose (`ratio=1.000`), `C2_v4` `tf(S/F)` dropped to `2.14× / 1.29×`; first SO-04 fluid variant (`SO04_NovYield_OjaDecorr`) raised it to **`4.80× / 3.02×`**.

---

## 2. Current Work (Epoch 1: `10:25–11:30`, Parallel 4-Worker Discovery)

- `apparatus-builder`: Add `Rec_B a < 0.05` settle gate to `run_so04_g2_factorial` (`so04_apparatus.hpp`), re-verify `9/9` unit tests, and build unified `src/so04_runner.cpp`.
- `diag-forensics`: Build & screen **Family F12** (`src/so04_family_f12.hpp`, `src/so04_screen_f12.cpp`): Dual-compartment dendritic plateau buffer `d_i` + bimodal `tau_q` heterogeneity (`M_F1`) + mismatch-gated lateral rival yielding (`M_F2`) + novelty-gated 1-hop / replay 2-hop plasticity + timescale-separated `bg_b_base` at `16k` (`4001, 4002`).
- `lit-theorist`: Build & screen **Family F3** (`src/so04_family_f3.hpp`, `src/so04_screen_f3.cpp`): Winnerless Competition (`M_F3_WLC_Heteroclinic` — weakly asymmetric lateral inhibition + soft-saddle metastability + dendritic cue buffer + novelty-gated 1-hop plasticity) at `16k` (`4001, 4002`).
- `fluid-analyst`: Advance **Fluid Causal Ecology** (`M_F4_FluidBCM_Oja` — shorten `max_burst_dur < 80` steps, test endogenous history-conditioned context reception in fluid `Pool_B`, isolated Oja, selective perturbation, continuous no-reset lifetime) at `16k` (`4001, 4002`).

---

## 3. Candidate Portfolio (6 References + SO-04 Discovery)

| Candidate | Status | Scope / Key Discovery Evidence |
|---|---|---|
| `M5_REF`, `SO03_P1_ModSTP`, `SO03_P2_BGAdapt`, `P2_NO_BG_ADAPT`, `SO03_P3_TwoPoolGen` | Preserved References | Verified bit-exact in `so04_tests` (`9/9 PASS`); all 5 fail 100% full-law G4 (`NONE` ITI) |
| `SO03_C_Fluid` (`C2_v4`) | Preserved Reference | Hardened fluid baseline: `1.98×` isolated Oja, `1.000` no-reset `IntAcc_arb`, `-15.5%/-33.9%` selective perturb, `1.29–2.14×` matched-dose `tf(S/F)` |
| `SO04_NovYield_OjaDecorr` | Discovery (`16k`, `4001..4002`) | Raises matched-dose `tf(S/F)` to `4.80× / 3.02×` (`dose_ratio=1.000`), `latch=0`, `IntAcc=1.000` |
| `SO04_F12_*` & `SO04_F3_*` | Running Epoch 1 | Targeting unified `Aged_INTACT` + 100% full-law G4 + true G2 + non-cycling Track D + diversity |

---

## 4. Next Investigations (If Time Allows) & Checkpoint

- **Next (~11:00–12:00):** Promote top `F12` / `F3` unified candidates to `65k` discovery (`4001, 4002`), test `50k` continuity + `50k` mature responsiveness, and evaluate whether Metal 4 long-horizon equivalence pays off for `65k`/`256k`.
- **Evidence Paths:** `runs/so04_disc/so04_tests.json`, `runs/so04_disc/forensics_epoch0.json`, `runs/so04_disc/fluid_epoch0.json`, `SO04_LITERATURE.md`.
- **Last Safe Checkpoint:** Commit `9e66186` (updating now).
- **Resume Command:** `git checkout experiment/exp-0012-so04-integrated-medium && cat experiments/EXP-0012-regenerative-computational-media/SO04_STATUS.md`
