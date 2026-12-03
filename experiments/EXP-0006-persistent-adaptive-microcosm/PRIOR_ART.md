# EXP-0006 — Prior Art and Preceding SynapticContinuum Evidence

**Checked 2026-10-24; updated 2026-12-03 with merged EXP-0007 results.**
Published literature and prior repository experiments constrain what is novel and which baselines are mandatory. No novelty claim is granted before Gate 1 empirical evidence.

## 1. External Literature Antecedents
1. **DreamerV3 (Hafner et al., Nature 2025)** — recurrent latent world model + replay + imagined rollouts across diverse domains. <https://www.nature.com/articles/s41586-025-08744-2>. **Challenge:** Persistent latent world models and replay already work well; EXP-0006 must isolate what single-lifetime online plasticity/slow state achieves beyond a strong online `GRU + bounded replay` baseline.
2. **Growing Neural Cellular Automata (Mordvintsev et al., Distill 2020)** — local update rules with persistence and regeneration. <https://distill.pub/2020/growing-ca/>. **Challenge:** Self-sustaining activity or pattern repair is not relational induction or continual belief revision.
3. **MiniGrid / BabyAI (Farama)** — compact partially observable grid worlds with containers/keys/doors. <https://minigrid.farama.org/>. **Challenge:** Small causal worlds are well-established instruments, not novel benchmarks; here the world strictly serves to falsify persistence and online-learning mechanisms.
4. **Constitutional AI / RLAIF (Anthropic 2022)** — AI-generated critique and reinforcement. <https://arxiv.org/abs/2212.08073>. **Challenge (deferred Gate 4):** AI feedback is not novel; Gate 4 tests sparse, simulator-validated, withdrawn feedback against deterministic oracle feedback.
5. **Liquid State Machines (Maass, Natschläger, Markram 2002)** — transient recurrent reservoirs preserving temporal history for readout. <https://doi.org/10.1162/089976602760407955>. **Challenge:** Encoding recent input in recurrent dynamics is decades-old.
6. **Synaptic Theory of Working Memory (Mongillo, Barak, Tsodyks 2008)** — short-term memory maintained via synaptic facilitation/plasticity without continuous firing. <https://doi.org/10.1126/science.1150769>. **Challenge:** Persistent firing is not required for continuity; directly motivates testing `reset_fast_h`, `reset_plastic_p_E`, and `reset_opt` ablations separately.
7. **Continual Learning & Experience Replay (Rolnick et al., 2019; Kirkpatrick et al., 2017; Miconi et al., 2018)** — reservoir/clear replay, regularization, and differentiable Hebbian plasticity. **Challenge:** Strong replay (e.g., reservoir/surprise eviction) is a formidable baseline against catastrophic forgetting and must not be weakened into a FIFO straw man.

## 2. Preceding SynapticContinuum Experiments (Actual Reports)
- **[EXP-0001](../EXP-0001-temporal-memory/REPORT.md) (Temporal Memory):** Explicit `[dt, log(1+dt)]` features dominated learned synaptic traces (ablating `dt` collapsed accuracy to chance while ablating traces had zero effect); uncalibrated silent internal updates (`J=8, 64`) degraded accuracy across long gaps. *Design impact:* Gate 0/1 disables free-running idle updates (`k=0`) and gives explicit `dt` equally to all baselines.
- **[EXP-0002](../EXP-0002-event-driven-dynamics/REPORT.md) (Event-Driven Dynamics):** Multiscale trace bank (`B=8`) achieved modest delayed-association accuracy (~57.8% vs ~51.5% memoryless), and homeostatic dynamics sustained activity with causal sensitivity to internal-event perturbations, but did **not** establish semantic autonomy or continual learning.
- **[EXP-0003](../EXP-0003-native-engine-scaling/REPORT.md) & [EXP-0004](../EXP-0004-topology-adaptive-scheduling/REPORT.md) (Native Scaling & Topology):** Validated C++ CSR/PDES throughput and deterministic parallel scheduling up to 10M LIF neurons. *Design impact:* Engineering references only; do **not** import LIF semantics into EXP-0006.
- **[EXP-0005](../EXP-0005-scientific-simulation-substrates/SPEC.md) (Simulation Substrates):** Design-only / NOT RUN.
- **[EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md) (Semantic Inheritance — Merged `581d556`, see [EXP-0007-HANDOFF.md](EXP-0007-HANDOFF.md)):**
  - Raw frozen Qwen features (`0.6B`, `9B`, `27B` dense, `35B-A3B` MoE) did not outperform exact oracle numerical factors (`R0_scratch_attr` was a privileged ceiling, not an equal-information sensory baseline).
  - Phase 1/2 H2/H6 tested short 9-event reset episodes and frozen-parameter distractor sweeps (`D=1024`), **not** continuous online learning (`100/1k/10k` continual streams and reset regimes were explicitly **NOT RUN**).
  - Episodic lookup failed at `D=16/64` due to FIFO eviction and at `D=256..1024` due to dense softmax dilution — motivating EXP-0006's strong `B4_gru_replay` and `B4_episodic` baselines.
  - Boundary-aligned surgical retrieval intervention (`H7`) showed transient `k=1..2` propagation (`4.0%` final-probe flips), not durable causal memory; naive frozen-block loops (`H4`) collapsed.

## 3. Allowed Novelty Framing
EXP-0006 proposes a **falsifiable single-lifetime experimental testbed and mechanism comparison**, not a proven cognitive architecture. If `B3_gru_online` or `B4_gru_replay` matches `S_persistent` on Gate 1, that null result is a direct scientific contribution that redirects future research.
