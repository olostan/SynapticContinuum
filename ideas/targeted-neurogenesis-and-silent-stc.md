# Targeted Adult Neurogenesis, Spine Turnover & Silent-Phase Synaptic Tagging and Capture (I23)

**Provenance:** 2026-12-08, EXP-0012 SO-11 neurobiology & SO-10 primitive synthesis.
**Status:** Proposed mechanistic cure for E53 honest null (not yet executed or validated).
**Related:** [I20](continuous-excitability-metaplastic-field.md), [I22](endogenous-itinerancy-mood-and-volition.md), [`so10_e53_adult_neurogenesis_soc.cpp`](../experiments/EXP-0012-regenerative-computational-media/src/so10_e53_adult_neurogenesis_soc.cpp), [`e53_adult_neurogenesis_soc_m5.json`](../experiments/EXP-0012-regenerative-computational-media/runs/so10_epoch_53_holdout/e53_adult_neurogenesis_soc_m5.json).

---

## 1. Scientific Question & Diagnosis of the E53 Honest Null

In SO-10 Epoch 53 (`so10_e53_adult_neurogenesis_soc.cpp`, M5 `n=8`, $T=30{,}000$ across 5 eras), adding adult neurogenesis + mushroom spines (`NEUROGENESIS_MUSHROOM_SOC`) produced an **honest null**: `era1_struct_retention = 0.0733`, `era3_plasticity = 0.0864`, `combined_ret_plast_hm = 0.0721`, `era1_zeroshot_recall = 0.0273` — failing to beat `FIXED_256` (`0.0742 / 0.0788 / 0.0706`) or `FIXED_512` (`0.0771 / 0.0882 / 0.0646`), while `SINGLE_SCALE_512_OVERWRITE` reached `0.0790 / 0.3255 / 0.1188`.

**Four concrete failure causes observed in E53's code:**
1. **Undifferentiated weight-budget dilution (`L888–891`):** Whenever $\sum_j w_{ij} > w_{\text{budget}} = 9.0$, E53 scaled *all* incoming weights uniformly (`syn.w *= w_budget / w_sum`). Recruiting 32 newborn neurons with 24 incoming/reciprocal edges (`w=0.12`, $+2.88$ sum) pushed degrees to `36–39` and **multiplicatively shrank consolidated mushroom spines ($m \approx 1$) alongside labile ones**, erasing Era-1 retention.
2. **Mis-targeted recruitment & hub-biased wiring (`L588, L941, L963`):** Recruitment fired only on `mush_contra_fast > 1.12 * mush_contra_slow` (triggering `0` waves on seed `115301` and missing non-contradictory Era-1/3 novelty), while newborn edges preferentially attached to already-active high-`coact_trace` hub neurons instead of unpredicted/error-bearing pathways.
3. **Unconditional critical-period decay + maturation lockout (`L843, L874`):** Newborn neurons suffered $2.25\times$ faster weight decay (`0.0045` vs. `0.0020`) and a hard `age < 2000` maturation block (`allow_mature = false`), causing newly formed Era-2/3 traces to decay before they could stabilize.
4. **No Synaptic Tagging & Capture (STC):** Maturation `syn.m` updated solely when instantaneous waking weight crossed `0.37` (`L854`), with no local eligibility tag, no neuromodulatory PRP gate, and no silent-phase replay consolidation.

**Question:** Does replacing global weight scaling, contradiction-only recruitment, and weight-threshold maturation with **(a) mature-protected two-pool normalization**, **(b) prediction-error-targeted critical-period recruitment**, and **(c) silent-phase Synaptic Tagging & Capture** break the stability–plasticity wall of E51/E53?

---

## 2. Biological Inspiration vs. Operational Abstraction

| Mechanism | Biological Inspiration (Exact Citation) | Operational Abstraction |
|---|---|---|
| **Targeted adult neurogenesis & critical period** | **Aimone, Deng & Gage (2011)**, *Neuron* 70(4):589–596: adult-born DG granule cells pass through an immature hyper-excitable, broadly plastic window (pattern integration across temporally adjacent events) before maturing into sparse, high-threshold pattern-separators; survival is activity-dependent. | Dormant/recruited pool activates when local mature saturation coincides with high prediction-error novelty $N_{\text{ema}}$; immature units have lower threshold $\theta_u$, wire preferentially to error-bearing inputs, and undergo apoptosis only if cumulative post-critical tag-capture fails. |
| **Thin-spine exploration vs. mushroom persistence** | **Holtmaat & Svoboda (2009)**, *Nat. Rev. Neurosci.* 10(9):647–658: adult neocortex maintains rapid turnover of thin spines/filopodia for structural exploration while a sparse subset stabilizes into long-lived mushroom spines without overwriting existing circuit scaffolds. | Continuous maturity $m_{ij} \in [0, 1]$ decouples structural pruning/resprouting and homeostatic budget scaling (acting on $1 - m_{ij}$) from consolidated mushroom weights ($m_{ij} \to 1$). |
| **Synaptic Tagging & Capture (STC)** | **Frey & Morris (1997)**, *Nature* 385:533–536: weak/early LTP sets a synapse-specific decaying tag that captures somatic/dendritic plasticity-related proteins (PRPs) synthesized by strong/neuromodulatory events (**Lisman & Grace, 2005**, *Neuron* 46:703–713) to produce late-LTP. | Decaying local tag $T_{ij}(t)$ set during waking or silent replay (I22) converts into $m_{ij}$ **only** in the presence of regional/somatic PRP signal $P_i(t)$ driven by novelty or offline replay. |

---

## 3. Proposed Dynamical Equations

### 3.1 Mature-Protected Two-Pool Normalization (Curing E53 `L888–891`)
Partition each neuron $i$'s incoming synaptic budget $B_i$ into consolidated weight $W_i^{\text{mat}} = \sum_j m_{ij} w_{ij}$ and labile weight $W_i^{\text{lab}} = \sum_j (1 - m_{ij}) w_{ij}$. Homeostatic normalization scales **only the labile component**:
$$s_i^{\text{lab}} = \min\!\left(1,\; \frac{\max(0,\; B_i - W_i^{\text{mat}})}{W_i^{\text{lab}} + \epsilon}\right), \qquad w_{ij} \leftarrow \big(m_{ij} + s_i^{\text{lab}} (1 - m_{ij})\big) w_{ij}$$
Thus, sprouting new thin synapses onto $i$ never shrinks existing mushroom weights ($m_{ij} \approx 1$), while still bounding total excitation.

### 3.2 Error- & Saturation-Targeted Critical-Period Recruitment
Let regional/sheet saturation be $\bar{m}(t) = \text{mean}_{i,j}(m_{ij})$ and unexplained prediction-error novelty be $N_{\text{ema}}(t)$ (from I22 / E53 unpredicted drive). Recruit a sparse wave of dormant units $u$ when:
$$\bar{m}(t) > \theta_{\text{sat}} \quad \land \quad N_{\text{ema}}(t) > \theta_{\text{nov}}$$
(subject to metabolic capacity $N_{\text{active}} < N_{\max}$ and refractory interval). During critical period $\text{age}_u < T_{\text{crit}}$:
- **Excitability & plasticity:** $\theta_u(0) < \theta_{\text{mat}}$, $\eta_u(\text{age}) = \eta_{\text{base}}(1 + \kappa_{\text{imm}} e^{-\text{age}/T_{\text{crit}}})$, **without** E53's punitive extra weight decay or maturation lockout when PRPs are present.
- **Error-targeted synaptogenesis:** Candidate presynaptic partner $j$ is scored by its **unpredicted-input eligibility** $e_j^{\text{err}}(t)$ and spare capacity $(1 - \bar{m}_{\text{out}, j})$ rather than raw `coact_trace[j]`, preventing hub-capture by already-saturated Era-1 clusters.
- **Activity-dependent survival:** Unit $u$ undergoes apoptosis after $\text{age}_u > T_{\text{crit}}$ only if its integrated captured maturation $\sum_j m_{uj} w_{uj} < \theta_{\text{surv}}$.

### 3.3 Thin-Spine Turnover & Silent-Phase STC
1. **Local synaptic tag:**
   $$T_{ij}(t+1) = (1 - \lambda_T) T_{ij}(t) + \eta_T (1 - T_{ij}(t))\big(s_j^{\text{pre}} s_i^{\text{post}} + \alpha_{\text{err}} e_i^{\text{err}} s_j^{\text{pre}}\big)$$
2. **PRP synthesis $P_i(t)$ (waking novelty + silent replay):**
   $$P_i(t+1) = (1 - \lambda_P) P_i(t) + \alpha_{P,\text{nov}} \max(0, N_t - \theta_N) + \alpha_{P,\text{rep}} R_i^{\text{silent}}(t)$$
   where $R_i^{\text{silent}}(t)$ marks participation in endogenous silent-phase heteroclinic replay (I22).
3. **Tag-capture maturation & contradiction unbinding:**
   $$m_{ij}(t+1) = \text{clip}\Big(m_{ij}(t) + \alpha_m P_i(t) T_{ij}(t) (1 - m_{ij}(t)) - \beta_c \mathbb{I}[\text{contra}_{ij} > \theta_c] - \beta_0 (1 - m_{ij}(t))\Big)$$
   Weight decay scales smoothly as $d_{ij} = d_{\text{thin}}(1 - m_{ij}) + d_{\text{mush}} m_{ij}$ ($d_{\text{mush}} \ll d_{\text{thin}}$), and Holtmaat–Svoboda structural turnover prunes uncaptured thin spines ($w_{ij} < w_{\text{prune}}(1 - 0.85 m_{ij})$) and resprouts onto co-active error-bearing partners.

---

## 4. Strong Baselines & Falsifiers

**Required baselines (exact E53 5-era benchmark + silent-phase variant):**
1. **`FIXED_512_MUSHROOM_STATIC_CAP` & `SINGLE_SCALE_512_OVERWRITE`:** Exact E53 comparators; I23 must strictly beat both on `combined_ret_plast_hm` AND `era1_zeroshot_recall`.
2. **`NEUROGENESIS_E53` (original E53 arm 0):** Confirms gains come from protected normalization + error targeting + STC rather than random parameter tuning.
3. **Capacity-matched `FIXED_512_PROTECTED_STC`:** All 512 units active from $t=0$ with identical two-pool normalization and STC, isolating whether *staged critical-period neurogenesis* adds pattern-separation benefit over pre-allocated 512 capacity.
4. **No-Silent-PRP / `SHAM_NOISE_SILENCE`:** Ablates silent-phase replay capture ($R^{\text{silent}}=0$ or scrambled silent activity) to verify consolidation is structure-preserving rather than noise amplification.

**Falsifiers:**
- **F1 (Retention–plasticity wall persists):** If `combined_ret_plast_hm` or `era1_zeroshot_recall` fails to exceed `FIXED_512` and `SINGLE_SCALE_512` across 8+ seeds ($T \ge 30{,}000$), the targeted-neurogenesis + STC cure is falsified on this task.
- **F2 (No neurogenesis advantage over fixed 512):** If `FIXED_512_PROTECTED_STC` matches or beats staged neurogenesis on both Era-1 retention and Era-3 plasticity, then adult neurogenesis is redundant given two-pool STC alone (a valuable Occam's-razor result).
- **F3 (Spurious tag capture):** If `SHAM_NOISE_SILENCE` matches full silent STC, the PRP gate is capturing noise rather than replayed structure.
