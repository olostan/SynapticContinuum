# I33 — Communication Through Coherence (CTC) & Non-Excising Compositional Hub Binding in Complex Continua

- **Date:** 2026-12-13
- **Provenance:** Derived during EXP-0012 SO-14 (PI intermediate feedback on Track C3A's structural hub excision `w_ph = 0.000` & Fries 2005/2015 CTC theory) by PI, Neon, and Hydrogen Collaborator C.
- **Status / Scope:** Active architectural hypothesis under Metal GPU investigation in SO-14 Track C4 (`src/so14_track_c4_ctc_compositional_metal.mm`). Not an adopted architecture or roadmap gate pass.
- **Related Seeds:** [I01–I02](modulation-overlapping-regions-and-radial-prototypes.md), [I22](endogenous-itinerancy-mood-and-volition.md), [I30](phase-multiplexed-complex-continuum.md).

---

## 1. Scientific Problem: Why Structural Hub Excision Is Insufficient

In SO-14 Track C3A (`6f0127b -> d0dbeaa`), local phase-gated complex STDP + anti-Hebbian decorrelation (`COMPLEX_STDP_DECORR`) broke the 25% 3-way hub-overlap phase-locking wall (`|sin(dθ_AB)| = 0.748` vs `REAL_HEBBIAN 0.000`), **but** achieved this by driving hub-to-private weights `w_ph -> 0.0000` (isolating the shared hub as a decoupled island, dropping full-pattern cosine to `POST_cA = 0.612`).

In a genuinely compositional cognitive medium ([VISION.md](../VISION.md)), shared features/hubs **must remain functionally bound** (`w_ph > 0`) to multiple overlapping hypotheses (`A = Private_A + Hub`, `B = Private_B + Hub`) without causing `Private_A` to bleed into `Private_B` or collapsing their phase separation. Moreover, phase should not merely prevent interference — it should enable **selective dynamic routing** between interacting regions.

## 2. Proposed Mechanisms

### 2.1 Non-Excising Compositional Hub Binding (Complex Phase-Shifted Synapses / Dual-Component Multiplexing)
- Complex-valued synapses $W_{ij} = |W_{ij}| e^{i\phi_{ij}}$ learned via local complex STDP ($\Delta W_{ij} \propto z_i \bar{z}_j$) encode learned phase offsets $\phi_{ij}$ rather than forcing zero-lag synchrony ($\phi_{ij} = 0$).
- Combined with dual-component / multifrequency hub multiplexing (fast/slow phase slots or orthogonal phase-shifted hub projections), a shared hub `h` preserves non-zero coupling (`w_ph > 0.20`) to both `Private_A` and `Private_B`, supporting **selective compositional pattern completion** (`Private_A -> Hub` at $\theta_A$ without leaking into `Private_B`).

### 2.2 Multi-Region Communication Through Coherence (CTC, Fries 2005/2015)
- Region 1 (`R_field`) sustains multiple competing hypotheses (`A` at $\theta_A$, `B` at $\theta_B$) concurrently.
- Region 2 (`R_exec`) carries a significance-modulated local phase $\theta_{\text{exec}}$ and phase-coherent gating ($\text{Re}(z_{R2} \bar{I}_{1\to 2})$).
- Shifting $\theta_{\text{exec}}$ from $\theta_A$ to $\theta_B$ **dynamically switches which hypothesis routes into `R_exec` with ZERO synaptic rewiring**, leaving the unselected hypothesis intact in `R_field`.

## 3. Nearest Antecedents & Falsifiers
- **Antecedents:** Fries (2005, *TiCS*; 2015, *Neuron*, Communication Through Coherence); Lisman & Jensen (2013, *Neuron*, theta–gamma multiplexing); Plate (1995) & Frady & Sommer (2019) phasor associative memories.
- **Falsifiers:**
  1. **Compositional Completion Without Bleed:** Must preserve `w_ph > 0.20`, complete `Private_A -> Hub` cleanly, and suppress `Private_B` bleed (`< 0.20`) — beating both `C3A_HUB_EXCISION` (fails `A -> Hub`) and `RATE_CODED_REAL_W` (bleeds into `Private_B`).
  2. **Zero-Rewiring CTC Switch:** Shifting `R_exec` phase must switch readout selectivity cleanly (`sel_A > 0.80, leak_B < 0.20` $\to$ `sel_B > 0.80, leak_A < 0.20`) while beating a phase-blind `RATE_NO_CTC` control (`sel ≈ 0.50`) and keeping both `A` and `B` alive in `R_field`.
