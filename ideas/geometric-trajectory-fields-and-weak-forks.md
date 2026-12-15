# Geometric Trajectory Fields, Variable-Depth Horizons, Cross-Trajectory Factors, and Weak Speculative Forks

**Provenance:** Owner/PI Trajectory Design Seeds A–D & GPU Hardware Co-Design (2026-12-14), [PR #86 Review 1 (`7724020289`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724020289) and [PR #86 GPU Amendment (`7724207281`)](https://github.com/olostan/SynapticContinuum/pull/86#issuecomment-7724207281).  
**Status:** Open architectural & scientific design seed. Shared data contracts and mathematical primitives are drafted in `ContinuumCore v2` ([continuum_arena.hpp](../experiments/EXP-0012-regenerative-computational-media/src/continuum/continuum_arena.hpp), [continuum_math_common.hpp](../experiments/EXP-0012-regenerative-computational-media/src/continuum/continuum_math_common.hpp)) and explicitly marked **`[UNCOMPILED / UNEXECUTED]`** pending separate owner authorization. **Zero empirical verification or benchmark claims yet**; earlier verified SO-19 evidence (`ContinuumCore v1` and Tracks 1–4 at `3d9436a`/`4d74e5e`) remains historically scoped and separate.  
**Related Seeds:** Extends [trajectory-centric-associative-memory.md](trajectory-centric-associative-memory.md) and [developmental-morphogenesis-and-contextual-consolidation.md](developmental-morphogenesis-and-contextual-consolidation.md).

---

## Motivation

In `ContinuumCore v1` (`src/continuum/continuum_types.hpp` at `4d74e5e`), trajectories still depended on fixed compile-time arrays (`MAX_NODES = 192`, `MAX_ACTIVATIONS = 4096`, `MAX_TRAJECTORIES = 256`, `K_HORIZONS = 3`, `K_BRANCHES = 3`), a single primary execution path (`current_traj_id`), heuristic successor lookup (`act_id + 1`), and discrete node-snapped prediction. To serve as a persistent, hardware-portable, morphogenetic substrate across CPU, CUDA, and Metal without forcing future restarts, four interlocking trajectory-level seeds and their hardware co-design emerged from PR #86 reviews.

---

## Seed A: Predicting Continuous Latent Geometry Rather Than a Discrete Next Node

### Hypothesis & Mechanism
Node IDs identify *currently instantiated structural units*, not a closed prediction vocabulary. Instead of forcing a trajectory head to predict a discrete `next_node_id`, a head predicts a continuous latent vector (or velocity/displacement or multimodal distribution) inside the medium's acquired geometry:

$$z_{\text{next}} = F(z_{\text{head}}, \mathbf{v}_z, \text{ctx}, \text{mod}, \text{region})$$

In the shared `ContinuumCore v2` contract (`sc_predict_next_geometry` in [continuum_math_common.hpp](../experiments/EXP-0012-regenerative-computational-media/src/continuum/continuum_math_common.hpp)), $F$ combines head position (`TrajectoryPage::z_head`), learned momentum/velocity (`z_vel`), carried context (`carried_ctx`), local regional modulation (`mod_local[MOD_SURPRISE]`), overlapping region law weights (`law_mix[LAW_GEOM_FLOW]`, `law_mix[LAW_FAST_SENS]`, `law_mix[LAW_PHASE_BIND]`), and complex phase rotation `(phase_re, phase_im)`.

1. **Soft Top-$k$ Resolution & Unrepresented Gaps:** Given $z_{\text{next}}$, resolve candidate nodes dynamically via learned anisotropic distance (`sc_geom_affinity` using `DimGroupPage::diag_precision` and `spatial_sigma`) into soft mixtures, top-$k$ candidates, or an explicit *no match*. Avoid compulsory nearest-node snapping. When $z_{\text{next}}$ falls in an unrepresented region beyond `geom_unrepresented_thresh` alongside grounded prediction error, preserve the gap to emit a `MORPHO_SPROUT_SHADOW` (or `MORPHO_EXPAND_DIM`) proposal rather than collapsing novel structure onto an incompatible prototype.
2. **Affinity $\ne$ Calibrated Probability:** A distance kernel $\exp(-d^2 / 2\sigma^2)$ measures geometric affinity / conditional candidate compatibility, **not** calibrated environmental probability $P(\text{outcome} \mid \text{evidence})$. Environmental likelihood (`prob_env`), exploration/salience priority (`sc_exploration_priority`), and hypothesis survival must remain distinct variables.
3. **Versioned Coordinates Across Structural Change:** Because acquired geometry evolves (`NodePage::geom_version`, `DimGroupPage::geom_version`), every historical visit in `ActivationPage` and `ColdSummaryPage` stores immutable `orig_node_logical_id` and `orig_geom_version` separately from present `NodeRemapRecord` projections. Imagined predictions (`ProvenanceV2::IMAGINED_FUTURE`, `WEAK_SPECULATIVE`) must never be recycled as `OBSERVED` training truth.

### Alternatives & Falsifiers
- **Alternatives:** Edge-carried directed displacements (`EdgePage::delta_z`), multimodal mixture density heads vs unimodal flow, and multi-tile `DimGroupPage` geometry expansion vs single 16D embedding.
- **Falsifier:** On novel/intermediate latent transitions and morphogenetic growth tasks at matched memory and ops/tick, continuous geometric prediction + unrepresented-gap sprouting fails to outperform discrete node-transition lookup or compulsory nearest-node snapping.

---

## Seed B: Variable Trajectory Length and Adaptive Predictive Horizon Depth

### Hypothesis & Mechanism
Fixed `K_HORIZONS = 3` (`FutureBranch[3]`) and fixed 16-event semantic lifetimes artificially truncate long-range causal structure and waste compute on trivial steps. Instead:

1. **Dynamic Lengths & Immutable Shared Ancestry:** Trajectories have dynamic `length`, `causal_depth`, and adaptive `max_horizon_budget` bounded only by configurable `ResourceBudget` ceilings (`max_act_pages`, `max_cold_pages`, `max_horizon_cap`) rather than per-trajectory fixed arrays. Branching shares immutable prefix ancestry via `branched_from_act_id` and explicit `causal_succ_ids[CAUSAL_SUCC_CAP]` (`ActivationPage`), eliminating path copying and replacing `act_id + 1` heuristics.
2. **Multi-Scale Time & Causal-Depth Decay with Salient Overrides:** Weight historical and causal contributors by both elapsed native time $\Delta t$ and causal hop depth $d$ using learnable/regional/modulated scales $(\tau, \lambda)$ (`TrajectoryPage::temporal_tau`, `depth_lambda`, `RegionV2::temporal_decay_tau`), while allowing distant high-salience causal contributors to override baseline decay (`sc_temporal_depth_weight`):
   $$w(\Delta t, d, s) = b + (1 - b)\cdot 0.35\,\operatorname{clamp}(s, 0, 1), \qquad b = \exp\!\left(-\frac{\Delta t}{\max(\tau, 0.25)} - \frac{d}{\max(\lambda, 0.25)}\right)$$
3. **Bounded Hot/Cold Working Sets & Explicit Expiration:** Evicted hot `ActivationPage` slots compress into `ColdSummaryPage` while high-salience rare encounters remain pinned (`HFLAG_PINNED_EXCEPTION`). Forward rollout depth adapts with `prob_env`, `uncertainty`, `expected_info_gain`, and `energy`, and every queued `WorkItem` carries an explicit `expire_time` to prevent immortal rumination.

### Alternatives & Falsifiers
- **Alternatives:** Incremental carried summaries (`h_carry`), hierarchical summary trees, and learned stopping gates vs fixed hazard thresholds.
- **Falsifier:** At matched total ops/tick, adaptive-horizon trajectories with `sc_temporal_depth_weight` fail to beat fixed `K=3` horizon or fixed-window baselines on variable-delay causal disambiguation and rare-distant-cause credit assignment.

---

## Seed C: Dereferencing Other Trajectories as Contextual Predictive Factors

### Hypothesis & Mechanism
Nodes are not merely static outcome prototypes; via bounded `NodeRefSlot` rings (`node -> activation -> trajectory`), a trajectory head or historical node can dereference *other* trajectory fragments (exact and nearby geometric matches) and use their ordered transitions, carried context (`h_carry`), historical modulation snapshots (`m_snap`), retrospective credit (`credit_weight`), temporal offsets, and converging branches as weighted predictive factors for estimating continuations.

1. **Correlation-Aware Aggregation & Shared-Ancestry Deduplication:** Multiplying repeated visits or forked branches from the same shared root as if they were independent evidence causes false overconfidence. `sc_corr_aware_factor_weight` in `continuum_math_common.hpp` applies a sublinear multiplicity correction:
   $$w_{\text{factor}} = \text{geom\_aff} \cdot \text{ctx\_pos} \cdot (0.65 + 0.35\,\text{mod\_match}) \cdot w_{\text{decay}} \cdot \text{credit} \cdot \frac{1}{\sqrt{1 + \text{shared\_ancestry\_hits}}}$$
2. **Context Conditioning vs Likelihood:** Historical and current modulation can legitimately condition environmental matching, whereas internal priority must never masquerade as environmental probability.
3. **Decentralized Execution:** Bounded candidate retrieval (`k_spatial_neighbors`, `k_deref_trajectories`) executes inside `OP_HIST_ATTN_DEREF` across multiple concurrently progressing trajectories without a central selector or full-arena scan.

### Alternatives & Falsifiers
- **Alternatives:** Exact-node-only history lookup, un-deduplicated factor products, and context-conditioned transition mixtures vs factorized log-odds/likelihood weights.
- **Falsifier:** Dereferenced cross-trajectory factors fail to improve held-out contextual continuation over aggregate node-outcome averaging or naive un-deduplicated retrieval (particularly under correlated repeated branches and shared-prefix ambiguity).

---

## Seed D: Weak Speculative Forks as Native Runnable Processes

### Hypothesis & Mechanism
Alternative futures and retrospective revisions should not be passive `FutureBranch` log records; they should be first-class runnable native processes (`TrajectoryStatusV2::WEAK_SPECULATIVE`) sharing immutable ancestry (`branched_from_act_id`) with distinct:
- `prob_env` (calibrated environmental likelihood),
- `energy` (`weak_fork_energy`, low resource footprint),
- `priority` (exploration salience—so a rare, low-probability, high-consequence alternative can stay alive),
- `cadence_scale` / `next_ready_time` (independent update cadence, advancing more slowly or dormantly until reinforced by evidence or modulation),
- convergence (`converged_into_traj_id`, `alt_parent_act_id`), promotion (`weak_fork_promote_thresh`), inhibition, and expiration (`weak_fork_expire_thresh`).

Crucially, a **retrospective alternative** spawned by `OP_RETRO_CAUSAL_TRAVERSE` is the *same kind* of native runnable process as a forward speculative fork—requiring no special-purpose host backtracking executive.

### Alternatives & Falsifiers
- **Superior Alternative Candidates (Review 1 Seed D):** When many weak alternatives coexist in continuous latent space, a **continuous predictive field** (multimodal density/mixture over $z$) or **weighted particle ensemble** may avoid discrete fork-management overhead while preserving distinct modes without collapsing into a single mean. Comparing discrete weak forks (`WEAK_SPECULATIVE`), continuous mixture fields, and weighted particles under matched compute in Vivarium is a direct open research question.
- **Falsifier:** Bounded runnable weak forks fail to beat a matched-compute passive `FutureBranch[3]` or standard fixed-width beam search on delayed disambiguation, multimodal uncertainty preservation, and rare-alternative recovery after interruption.

---

## Hardware-Informed Co-Design (CUDA Warps & Metal SIMD-Groups)

Implementing CPU, CUDA, and Metal concurrently under Review 2 (`7724207281`) exposed concrete device-execution hazards that directly reshaped the shared data and operator contracts in `continuum_arena.hpp` and `continuum_math_common.hpp`:

| Device Execution Challenge | Rejected Naive Design | Shared `ContinuumCore v2` Solution |
|---|---|---|
| Fixed-capacity arrays (`192`/`4096`/`256`) vs pointer-heavy heap objects | Lifetime ceilings or per-node `std::vector`/heap pointers (breaks CUDA/Metal coalescing) | Contiguous POD/SoA pages (`NodePage`, `ActivationPage`, `TrajectoryPage`, `EdgePage`, `DimGroupPage`, `ColdSummaryPage`) + `Handle64` & `IdMapTable` |
| Irregular per-trajectory control flow | 1 GPU thread per variable-depth trajectory (severe warp divergence) | Bounded `RunnableFrontier` compacted into homogeneous `(op_type, dim_group_id)` `WorkBatchHeader`s (`batch_size >= 1`) |
| Batch-filling starvation of rare items | Dropping or delaying `batch_size=1` / low-probability urgent ops | Explicit `is_rare_protected` flag + guaranteed `rare_lane_count` prefix executed regardless of batch size |
| Divergent recursive retrospective DFS | Recursive parent-pointer backtracking on GPU | Iterative breadth-first `OP_RETRO_CAUSAL_TRAVERSE` worklist bounded by `retro_max_depth` over explicit `causal_succ_ids` |
| Hot-node concurrent write races | Unsynchronized in-place node updates across trajectories | `NodeDeltaRecord` deterministic slot-ordered commit (`deterministic_reduction=1`) or explicit device `atomicAdd` (`=0`) |
| Device heap allocation for morphogenesis | Device-side `malloc`/rehash during split/merge/sprout | Hybrid device-propose / host-commit: kernels emit bounded `MorphoProposal`s; host commits pages, `IdMapTable`, & `NodeRemapRecord`s at causal boundaries |
| Metal variable SIMD-group width | Hardcoded 32-lane warp masks (`0xffffffff`) | Portable kernel design using `[[threads_per_simdgroup]]` and `simdgroup_barrier` |

---

## Leak, Probe, and Resource Controls for Future Evaluation

Any future (separately authorized) experiment testing Seeds A–D must enforce:
1. **Zero future suffix or outcome leakage:** `predict` paths may only read causally prior `OBSERVED` / `INFERRED` / `RECALLED` state; `y_outcome` of `OBSERVED` events is immutable once recorded.
2. **No circular self-training:** `IMAGINED_FUTURE` and `WEAK_SPECULATIVE` events (`is_imagined_page == 1`) must never train node prototypes or `SlowManifoldV2` as observed world truth.
3. **Resource & accounting parity:** Report `AccountingStats` (`total_ops_executed`, `frontier_overflow_dropped`, `frontier_expired`, `hot_acts_reclaimed`, `cold_summaries_written`, `weak_forks_spawned/promoted/expired`, `host_to_device_bytes`, `device_to_host_bytes`) alongside matched-compute baselines (`FIXED_K3_BEAM`, `NODE_LOOKUP_ONLY`, `CONTINUOUS_PARTICLE_FIELD`, `UN_DEDUP_DEREF`).
