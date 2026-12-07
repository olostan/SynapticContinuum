# EXP-0012 SO-04 — Research Navigation Graph (Discovery vs. Validated Holdouts)

*Revisable map of actual SO-04 decisions, falsifications, back-references, Pareto portfolio, and successor seeds. Discovery measurements (`4001..4004`) and sealed holdout findings (`99701..99704`, `99801..99802`) are strictly labeled separately. Immutable chronological records live in [SO04_LEDGER.md](SO04_LEDGER.md).*

```mermaid
flowchart TD
    B0["Base Main 48882e29\n6 Preserved Refs: M5, P1, P2, P2_no_bg, P3, C2_v4"]
    E0["Epoch 0: Forensics + Hardened Apparatus\nPinpointed Self-Refract vs Rival Preempt\n9/9 Tests, True Endogenous G2, 6/6 Disjoint"]

    F12["Family F12 (Discovery 16k/65k)\nDendritic d_dend + Mismatch v_vip + Slow bg_b_base\nNov-gated 1-hop -> SO04_F12_Quiet"]
    F3["Family F3 WLC (Discovery 16k)\nAsymmetric ek==2 + Saddle Noise\nCausal H_trans 1.23-1.29; weak G2/TD"]
    ES["Disentanglement (Discovery 16k)\nr_inter + e_sens: blocked no_wxw (0.02)\n105-step sensory decay tradeoff"]
    DCP2["SO04_DualComp_P2 (Validated Freeze 7a943128)\n65k Aged 0.922, 256k 1.000 (minA>0)\nG2 0.510 (9.55x), 50k 0.875 (<P1 1.00)\nGAP: UA +0.276 (<.35), w_xz<w_xw, TD cycling"]
    F12Q["SO04_F12_Quiet (Validated Suite E Full-Law)\n100% NONE-ITI UA +0.152 (vs M5/P2 <=0)\nAged 0.906, TD 0.648 vs sham 0.445\nGAP: shuf_dose_ok=false (0/4), G2 0.119"]
    FLUID["SO04_Fluid_Unified (Validated Suite B)\nAggregate Protocol PASS (n=4, engineered pools)\nOja 5.17x, latch=0, IntAcc=1.0, Pert -21.2%\nMatchedTF 145.6x, Fluid G2 0.453 (267-2375x)"]

    S1["SO-05 Seed 1: Local Credit Assignment\nDualComp + rep_e + slow e_sens\nTrue full-law w_xz>>w_xw + shuf_dose_ok"]
    S2["SO-05 Seed 2: Path Ablation & Combinatorics\nDistinguish 2-hop retention vs 1-hop shortcut\nExpand beyond 4-role permutations"]
    S3["SO-05 Seed 3: Fluid Consolidation & Migration\nBridge Fluid Oja+G2 to associative chaining\nActivity/degree-matched perturb + 65k torus"]
    S4["SO-05 Seed 4: Non-Cycling Grounding & Watchdog\nInhibition-gated motor + global deadline cap"]

    B0 --> E0
    E0 --> F12
    E0 --> F3
    E0 --> FLUID
    F12 --> ES
    F12 -. "Decoupled P2 plasticity" .-> DCP2
    F12 --> F12Q

    DCP2 --> S1
    ES --> S1
    DCP2 --> S2
    F12Q --> S1
    FLUID --> S3
    DCP2 --> S4
```

## Preserved Portfolio (6 SO-02/03 References + 4 SO-04 Candidates)

| Candidate | Evidence Tier | Key Verified Scope & Limitations |
|---|---|---|
| `M5_REF` | Validated Reference | Strong controlled G4 `UA` (`+0.534`), G2 (`0.516`), 256k TD (`0.875`); poor `Aged` (`0.547`), collapses on full-law G4 (`-0.004`) |
| `SO03_P1_ModSTP` | Validated Reference | Best `50k` `aged50k` (`1.000`, `minA +0.511`) & `50k H_trans` (`0.557`); G4 null (`-0.074`), weak G2 (`0.097`) |
| `SO03_P2_BGAdapt` | Validated Reference | Controlled G4 `UA +0.266 / UB +0.180` with `w_xz > w_xw`; poor `Aged` (`0.641`), weak G2 (`0.102`), collapses on full-law (`-0.014`) |
| `P2_NO_BG_ADAPT` | Validated Reference | Strong G2 (`0.515`); poor `Aged` (`0.641`), weak `UB` (`-0.002`), loses sham on 65k TD (`0.539 < 0.586`) |
| `SO03_P3_TwoPoolGen` | Validated Reference | SO-03 weak generalist compromise (preserved) |
| `SO03_C_Fluid` (`C2_v4`) | Validated Reference | Stronger relative TopK perturb (`-37.1% vs -5.1%`) & `IntAcc=1.0`; weak isolated Oja (`2.05×`), `tf=1.56×`, Fluid G2 (`0.0001`) |
| **`SO04_DualComp_P2`** | **Validated Holdout (`7a943128`)** | Best unified `65k/256k` `Aged` (`0.922 / 1.000`), `G2` (`0.510`), `UB` (`+0.188`), `TD` contrast (`+0.219`), `50k` (`0.875`); `w_xz < w_xw`, `no_bga` mixed, `50k < P1`, `99802` past cutoff |
| **`SO04_F12_Quiet`** | **Validated Holdout (Suite E)** | Best 100% full-law `NONE`-ITI lead (`UA +0.152`, `Aged 0.906`, `TD 0.648 vs 0.445`); **`shuf_dose_ok=false` (`0/4`)**, weak `G2` (`0.119`), `fZ < fW` |
| **`SO04_Fluid_Unified`** | **Validated Holdout (Suite B)** | Aggregate numeric protocol PASS (`Oja 5.17×`, `latch=0`, `IntAcc=1.0`, `Pert -21.2% vs -4.9%`, `tf 145.6×`, `Fluid G2 0.453`); scoped to engineered pools, `2/4` roots `< 20%` pert |
| `SO04_F3_WLC` | Discovery Only (`16k`) | Proved WLC saddle asymmetry causally boosts `H_trans` (`1.23–1.29` vs `0.60–0.83`); weak `G2`/`TD` |
