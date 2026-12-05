# EXP-0012 — Regenerative Computational Media: Broad Substrate Discovery (Pre-Execution Specification v2)

**Status:** `READY FOR REGENERATIVE MEDIA PRE-EXECUTION REVIEW` (WP00 Design + Corrective Preflight complete; full Wave 1 campaign **NOT** yet launched)  
**Issue:** [olostan/SynapticContinuum#38](https://github.com/olostan/SynapticContinuum/issues/38) · **PR:** [#39](https://github.com/olostan/SynapticContinuum/pull/39)  
**Branch:** `experiment/exp-0012-regenerative-computational-media` (branched from `origin/main` at `03a3b58`)  
**Date:** 2026-12-05

---

## 1. Scientific Objective & Non-Claims

Discover materially distinct computational substrates capable of maintaining structured, information-bearing activity in a warm environment, reacting selectively to same-port external activations on disjoint downstream regions, and retaining/reconstructing internal organization.

**Non-claims & methodological discipline:**
- No LLM inference, language, household agent, or knowledge transfer in this phase.
- Screening proxy metrics (`ACTIVE_DYNAMIC`, `cueAB_out_l2`) are explicitly labeled **proxies**, not proof of cognition, wave morphology, or learning.
- Earlier WP00 `65k` vs. `1M` snapshots are explicitly relabeled as **unmatched exploratory snapshots** (different step horizons `120` vs. `60` and seeds); matched scale contrasts are now enforced and reported honestly in `REPORT.md`.

---

## 2. Verified Reference Anchors (Correctness Fixtures)

| Anchor | Source & Mathematical Definition | Verified Pre-Execution Checks |
| :--- | :--- | :--- |
| **A1 — Barkley 2D Excitable Medium** | D. Barkley (1991), *Physica D* 49(1–2):61–70. $\partial_t u = \frac{1}{\varepsilon}u(1-u)(u-\frac{v+b}{a}) + D\nabla^2 u$, $\partial_t v = u - v$; $a=0.75, b=0.06, \varepsilon=0.02, D=1.0, \Delta x=0.5, \Delta t=0.01$ | CFL $= 0.04 < 0.25$; planar wave arrival (`peak = 0.9991`); **timestep convergence** ($\Delta t=0.01$ vs. $0.005$ arrival-time error `1.79% < 5%`); **repeated spiral rotation** (`5` full upward crossings at probe point under $I_{\text{ext}}=0$). |
| **A2 — Hopfield Associative Completion** | $N=256, P=12$ bipolar patterns ($\alpha=0.047$), $W_{ij}=\frac{1}{N}\sum_\mu \xi_i^\mu \xi_j^\mu$, $W_{ii}=0$, declared pre-retrieval energy gate $E(s_0) < -0.12$ | Both 40%-masked partial cues and 40 held-out random probes run through the **exact same** gate + retrieval pipeline. Partial acceptance `100%`, signed overlap `1.000`; held-out wrong-probe rejection `100%`. |

---

## 3. Topology Axis (`T0–T5`) & Honest Graph Properties

Every graph instance logs $N$, $|E|$, in-degree (`mean, p50, p95, max`), out-degree (`p95, max`), `self_loops`, `duplicate_edges`, `sampled_clustering`, `sampled_directed_reach` (explicitly `null` / unavailable when BFS is skipped at $N > 300\text{k}$ — never fabricated as $N$), and for `T3_MODULAR`, `realized_inter_mod_frac`.

| Code | Definition & Clarifications |
| :--- | :--- |
| `T0_LATTICE_2D` | 2D periodic lattice (spatial reference only; 4- or 8-neighbor). |
| `T1_RAND_REG` | Fixed uniform **in-degree** random directed graph (Poisson out-degree, zero self-loops/duplicates). Matched in-degree random null for `T2` and `T3`. |
| `T2_SMALL_WORLD` | Local ring $\pm d/2$ with nonlocal rewiring $p=0.15$; zero self-loops/duplicates. |
| `T3_MODULAR` | $M$ modules; `inter` branch samples **strictly from other modules** (verified `realized_inter_mod_frac = 0.1191` vs. target `0.12`). |
| `T4_DEGREE_HET` | Heavy-tailed bounded **in-degree** (truncated Pareto $\alpha=2.2$, capped at $k_{\max}=128$, documented out-degree distribution, zero self-loops/duplicates). |
| `T5_RECEPTIVE` | Bounded candidate pool ($d$ candidates/node) with static 2D unit receptor keys; during `step_law`, edges are **dynamically gated** by receptor–state compatibility (verified `mean_abs_diff = 0.0395` vs. static `T1`). |

---

## 4. Broad Candidate Law Portfolio (`F0–F8`, Mutable Versioned `LawParams`)

All continuous families (`F0–F5, F7, F8`) expose a versioned, bounded, serializable `LawParams` struct (`p0..p3`, `config_hash`) mutated by the outer adaptive optimizer and sampled by the equal-budget random comparator.

| Family | Mechanism & Pre-Execution Corrections | Backend |
| :--- | :--- | :--- |
| `F0_DIFFUSE` | Passive dissipative transport negative control | CPU MT |
| `F1_RD_GRAPH` / `F1_RD_2D` | Graph & 2D reaction–diffusion activator/inhibitor | **Metal GPU (unit-weight CSR & 2D)** + CPU MT |
| `F2_EXCITABLE_AUT` | Graded/discrete excitable automaton (coincidence + refractory) | CPU MT |
| `F3_OSC_PHASE_AMP` | Coupled Stuart–Landau oscillators; **full complex quadrature `(a, r)`** used in all activity and L2 metrics | CPU MT |
| `F4_RECEPTIVE_ATTR` | 4-ch gated competitive receptive transform + dormant `W2` templates | CPU MT |
| `F5_MODULATORY` | Two-pathway $(a, r, m)$ with **post-warm** factorial interventions (`NONE`, `CUT_M_TO_A`, `CUT_A_TO_M`, `CLAMP_M_ZERO`, `SHUFFLE_M`, `GAIN_ONLY`, `REPLAY_M`) | CPU MT |
| `F6_PROGRAM_VM` | Bounded register VM ($L=12$, 8 regs, signed `NEG` + 2-ch signed I/O, interned bank $\le 64$ with zero-pop slot GC/reclaim, full VM checkpoint/resume). Arms: `F6a_FROZEN_MIX`, `F6b_OUTER_EVO` (full state reset + disjoint val root), `F6c_LOCAL_HEURISTIC` (own non-sat change comparator), `F6c_RECIPIENT_FEEDBACK` (explicit local recipient-return eligibility path), `F6_CTL_SHUFFLED_FB`, `F6_CTL_NO_COPY`, `F6_CTL_UNCOND_COPY`, `F6_CTL_YOKED_REINF` (exact per-epoch effective-copy & mutation replay), `F6_CTL_RANDOM_BANK`. **`F6d_SUPERVISED_BOOT` is explicitly DEFERRED** (not aliased). | CPU MT |
| `F7_SIMPLEX_CHEM` | **Simplex-projected** 4-species autocatalytic chemistry (honestly relabeled from strict conserved transport; logs `pre_proj_max_drift` and `pre_global_mass`; checks finiteness on all 4 states `a, r, m, q`) | CPU MT |
| `F8_PRED_RESIDUAL` | Local predictive-error sparse-residual dynamical field | CPU MT |

---

## 5. Shared Same-Port, Disjoint-Downstream Evaluation Protocol

1. **Warm Initial Conditions (`W0–W5`):** `W5_NATURALLY_WARMED` executes a distinct 30-step autonomous preparation phase before cloning; `W1_SHUFFLED_WARM` applies an exact node-wise permutation to the `W5` warmed state (guaranteeing identical marginal distributions). Scale contrasts separately test **fixed-size** (`512` nodes) vs. **fixed-fraction** (`N/16`) warm seeding.
2. **Same-Port, Energy-Matched Temporal Cues:** Predeclared unique `port_in` (`N/64` nodes) and strictly disjoint `port_out` (`N/16` nodes). Cue A (`t=0,1` burst) and Cue B (`t=0,3` split burst) inject into the **exact same `port_in` nodes**; actual post-clamp `realized_dose_A`, `realized_dose_B`, and `dose_rel_diff` are logged on every run.
3. **Disjoint Downstream Readout & Frozen Decoder:** All separation metrics (`cueAB_out_l2_t15`, `cueAB_out_l2_t30`, `cue0_out_l2_t30`, `dormancy_awaken_out`) are computed strictly on `port_out` (never `port_in`). Block 4 evaluates a frozen nearest-centroid decoder on disjoint held-out jittered cue trials.
4. **Matched Causal Lesion vs. Non-Target Lesion + Exact Clone Sham:** Active non-port nodes are sorted by `(activity, degree)` and interleaved into `target_set` vs. `nontarget_set` (matched count, activity, and degree). Both are evaluated on selective change in subsequent `cueAB_out_l2` alongside an exact bit-identical `sham_clone` (`sham_clone_diff == 0.0`).

---

## 6. Adaptive, Scale-Stratified Wave 1 Campaign (75 min Recommended / 90 min Hard Cap)

Implemented in `src/campaign.hpp` (`--mode campaign`) and verified end-to-end in bounded preflight (`41` roots in `1.91 s`, `Peak RSS = 89.7 MiB`):
- **Block 1 (20 min, `N = 32k`, `steps = 400`):** Balanced incomplete block screening across all 9 families (`F0–F8`) × compatible topologies (`T1–T5`, plus `T0` spatial reference) with guaranteed per-family budget floors.
- **Block 2 (20 min, `N = 64k`, `steps = 600`):** MAP-Elites archive (`5 × 4` sparsity × selectivity bins; strictly rejects non-finite/probe-failed runs) adaptive mutation (`Block 2A`) paired against an **equal-budget random parameter/program comparator** (`Block 2B`: identical root count, $N$, and step count).
- **Block 3 (20 min, `N = 1M`, `steps = 400`, plus selective `4M`):** Protected large-scale exploration reserving **`>= 40%`** explicitly for small-scale-inconclusive/dormant candidates (`b3_inconclusive_reserved_runs / b3_large_runs >= 0.40`).
- **Block 4 (15 min, `N = 64k`, `2×` horizon `1,200` steps):** Immutable locked held-out validation on disjoint root seeds (`90001+`), unseen topology instances, and frozen decoder trials.
- **Wave 2 Ultra-Scale (`15M` nodes, separate owner release):** Sustained Metal profiling confirms `15M` (`d=16`: `79.4 st/s`, `2.90 GiB` RSS, `0.12 s` checkpoint write; `d=32`: `40.6 st/s`, `5.65 GiB` RSS, zero swap growth) is practical for exploratory representative lifetimes (not finalists only).
