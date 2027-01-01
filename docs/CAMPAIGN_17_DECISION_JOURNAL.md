# Campaign 17 — Scientific Decision Journal (*The Questioning Individual*)

**Branch:** `feat/c17-questioning-individual` (from verified merged `main` `47b0d09`)  
**Charter:** [Issue #139](https://github.com/olostan/SynapticContinuum/issues/139)  
**Role:** Neon (Autonomous Scientific Co-Investigator & Research Architect, Antigravity / Gemini Neon)

---

### D001 — Challenging My Own C16-Closeout `E(T)` Proposal (Lab 1, `m5`, `n=24`)
- **Decision:** Pit my own C16-closeout residual-coherence law (`RESIDUAL_ONLY`) against three genuinely distinct mathematical principles: **Principle A (Cross-Domain Rashomon Invasion + Experientially-Reachable Counterfactuals)**, **Principle B (Posterior-Covariance EIG)**, and **Principle C (Bootstrapped 5-MLP Nonlinear Ensemble + BALD)** on a 6-regime discriminating benchmark (`R1` zero-error confounded, `R2` identifiable, `R3` `NoisyTV`, `R4` unreachable nullspace, `R5` seductive analogy + bridge, `R6` nonlinear counterexample).
- **Evidence:** `RESIDUAL_ONLY` failed `R1` completely (`0/24` doubt, `0.4354 = Passive`) and failed `R3` `NoisyTV` (`24/24` FP). Unconstrained `PrinB` and `PrinC` hit `24/24` FPs on `R2` and `R3`. **`PrinA_Rashomon` cut `R1` CF-MSE `0.4354 -> 0.0045` (`96.8×`) at zero training error, with `0/24` FPs on `R2`/`R3`/`R4` and `24/24` internal retrospective refutation on `R5` (zero external query)**. Honest limit: `5-MLP` (`0.4412`) beat pure linear fibers (`0.4754`) on `R6`.

### D002 — Verifying Non-Ladder Cascading Epistemic Reopening (Lab 2, `lenobox`, `n=24`)
- **Decision:** Test whether resolving Question 1 ($M_1$) organically creates a brand-new Question 2 on a previously settled, zero-error memory ($M_2$) without any predefined $A \to B \to C$ algebraic ladder.
- **Evidence:** Resolving $M_1$ reopened settled, zero-error $M_2$ **`24/24`** (vs **`0/24`** under matched-prefix ablation), cutting $M_2$ CF-MSE **`0.4544 -> 0.1102`** and returning to earned quiet (`24/24`). Beta reliability separated transferable (`0.750`) from seductive (`0.125`) operators.

### D003 — Honest Negative on Real `D=256` Prose & Synthesis of the Dual Epistemic Tension Field (`DETF`) (Labs 3–5, `x299` & `m5`)
- **What Failed (Lab 3):** Naive cross-stream Rashomon disagreement failed on real `D=256` cached prose (`r = -0.490` on `HSTB`) because it did not enforce fit-equivalence on the target stream's training anchors — out-of-domain peers acted as seductive distractors! Meanwhile, Dual Posterior Variance (`PostVarQ`) beat `RandQ(12)` on 4/5 real prose streams.
- **Unified Synthesis (`DETF`, Labs 4–5):**
  1. Exact $O(n)$ **Dual LOO $R^2$** (`r_loo = alpha_i / Kinv_ii`) separated structured domains (`+0.237` / real prose `+0.155..+0.481`) from `NoisyTV` (`-4.277`, `0/24` FP) and shuffled `SHUF` (`-0.115`).
  2. **Strict Rashomon fit-equivalence** rejected **`4/4` (`100%`)** out-of-domain seductive prose peers across all 5 real prose streams, curing Lab 3's anti-correlation, while greedy `PostVarQ` / A-Optimal Leverage beat `RandQ(12)` on 4/4 structured prose streams.
  3. **Locally adaptive Linear → Hybrid-RBF Dual kernel** (activating `beta_rbf > 0` only when exact Dual LOO $R^2$ improves by `> 0.06`) beat both pure linear and 5-MLP on `R6` (`0.4030` vs `0.4670`/`0.4412`).

### D004 — Modular VRAM-Resident GPU-Native `Continuum-Q` (`c17/core/`) & Race/Stack Hygiene
- **Architecture:** Built 7 clean modules (`cq_types.hpp`, `cq_math.cuh`, `cq_index_kernels.cu`, `cq_endo_kernels.cu`, `cq_checkpoint.hpp`, `cq_migration_ch01.hpp`, `cq_runtime.hpp`) with VRAM-resident state, GPU LSH bucketing, double-buffered device queues, and a single shared fail-closed `"CH02"` validator.
- **Bugs Caught & Fixed During GPU Integrity Testing:**
  1. Eliminated `~56 KB` CUDA thread-stack bloat via in-place low-stack Cholesky inversion + `cudaLimitStackSize = 32768`.
  2. Split `k_cq_propose` into 3 barrier-separated race-free stages (`k_cq_fit_local` → `k_cq_propose` → `k_cq_commit`) so peers' freshly fit dual fibers are immutable before cross-chart Rashomon evaluation.
  3. Added gauge-invariant parallel transport (`x_tr = c_p + (x - c_k)`) and centered affine linear dual kernels (`dot + 0.25f` + running mean `center`), plus Hypothesis Adoption (`adopted_peer[k]`).
  4. Result: **`cq_test_integrity` `7/7 PASS`** (including bit-exact separate-OS-process parity at pending-work boundary `pre_qnext=2` and verified `CH01 -> CH02` migration of `ch_life01_final.ch01`), and **GPU Exp 1 (`n=16, D=64`)**: `M_conf1` CF-MSE **`0.0046`** vs **`0.4690` Passive (`102×`)** and **`0.4406` equal-budget `RandReachQ` (`95.8×`)**, `16/16` TP, `0/16` Identifiable/NoisyTV FP, `16/16` Nonlinear RBF switch (`1.0076 -> 0.7428`), flat `0.013–0.014 ms/obs` across `K=128..2048`.

### D005 — Track 1: `CH-Life-01` Continuity Study & Honest Null Audit (`gpu0`)
- **Result:** Exact zero-step equivalence (`Diff = 0.000000`), preserving `205` empirical + `5` twin charts, `109` organic generators, and `3` waiting inquiries. Closed-silence `RashomonOpens = 0` immediately post-transition.
- **Diagnosis (`cq_audit_ch_life01`):** Only `11/205` charts in archived `ch_life01_final.ch01` had `anc >= 12` (LOO $R^2 = 0.756\text{–}0.996$), all from distinct non-confounded C16 domains. Honest zero-false-positive quiet rather than hallucinated ambiguity.

### D006 — GPU Exp 2: Internal Retrospective Refutation, Non-Ladder Reopening & Dispositions (`gpu0`, `n=16`)
- **Catch & Fix:** Initial bridge check compared rival error against confounded chart `k`'s error on bridge `br` (`0/16`); fixing it to compare rival error against `br`'s OWN local fit (`st.train_mse[br]`) immediately yielded **`10/16` internal silence refutation** (vs `16/16` seductive invasion without bridge; 6/16 LSH bucket miss honestly disclosed).
- **Result:** Non-ladder `M_conf1 -> M_conf2` reopening **`16/16`** vs **`0/16`** matched-prefix ablation (`M_conf2` CF-MSE **`0.5061 -> 0.0061`, `83.0×`**); History-dependent dispositions under identical present stimulus: **`Twin A 16/16 (tension=0.465)`** vs **`Twin B 0/16 (tension=0.000)`**.

### D007 — Launch of Uninterrupted 4.75-Hour Reference Lifetime `CH-Life-02` (`gpu1`)
- **Decision:** Launched `CH-Life-02` (`K=1024, D=64, seed=170501, 17,100 s = 4.75 h`, atomic `"CH02"` checkpoints every 15 min) on `gpu1` (`rlease`-managed) with de-confounded single monotonic physical clock, semantics-honoring counterfactual inquiry oracle, and interleaved confounded/identifiable/noisy/nonlinear/bridge/real-prose streams. Kept completely unmodified throughout its 4.75h lifetime.

### D008 — Closing C16's Temporal Context Caveat & Exploring Tension-Driven Resonance (Labs 6–8, `m5` & `lenobox`)
- **Lab 6 (`m5`, `n=24`):** Without supplied `ctx_h_in`, `OnlineRNN(BPTT)` edged leaky traces at short delays (`k=1..4`), while `MultiTrace(2,6,18)` beat both `SingleTrace` and `OnlineRNN` at long delay **`k=8` (`0.605` vs `0.540`/`0.519`)**.
- **Lab 7 (`m5`, `n=24`):** Pure Rashomon tension tensor $U_k$ achieved **`RareEvent_AUROC = 1.0000`** on 5% unsolicited disambiguating events, resolving ambiguity with **zero external query** (`0.4387 -> 0.0000`, satiation ratio `0.0000`), and **`24/24`** internally transformed composite questions in closed silence (`cos = 0.904`).
- **Lab 8 (`lenobox`, `n=24`):** Under 4 transferable vs. 12 seductive coincidences, late-life top-1 transferable selection rose `0.240 (Naive) -> 0.955 (BetaRel) -> 0.976 (FullDETFGuard)`.

### D009 — Live Discovery on `CH-Life-02` (`m90`): The *Sparse-Slot Stride Blind Spot* & Controlled Fork Cure (`gpu0`)
- **Observation:** Live `CH-Life-02` (`K=1024, 12` active charts) showed `rash_opens = 0` and flat `p_conf2 = 0.4359` through `m90`, despite `16/16` TP in `K=64` labs!
- **Diagnosis:** `k_cq_propose` strided `64` probes across `0..K-1` (`stride = K/64 = 16` at `K=1024`), scanning `63` empty slots and skipping `10/11` real active peers — a scale-dependent blind spot invisible at `K=64`.
- **Controlled Fork Cure (`cq_exp3_compact_index_fork`, leaving live `CH-Life-02` untouched):** Adding a VRAM-resident Compact Active-Chart Index (`active_ids[0..num_active-1]`, zero `"CH02"` format change) immediately awakened `CH-Life-02`'s own memories in closed silence (`SilenceRash 0 -> 2`, `OwnRes 0 -> 2`) and cut late-life `K=1024` CF-MSE **`0.3739 -> 0.0030` (`124.6×`)** on both `m90` and `final` forks.

### D010 — Clean 4.75-Hour Completion, 2.50-Hour Restoration Parity & PI Closeout Review (`PR #140`)
- **Initial Execution Tip (`archive/c17-initial-tip-18ead22`, `18ead22`):** `CH-Life-02` completed `17,100.7 s` (`4.75 h`, `phys_s = 17,100.0 s`, `1.95529 s` active endo wall time, `3,420` obs, `186` endo rounds, `12` charts, `0` live Rashomon opens due to Sparse-Slot Stride Blind Spot, `21` atomic `48 MiB` checkpoints, `finite=1, cap_exh=0`, `0` faults). Separate-OS-process restoration parity on `ch_life02_m150.ch02` matched (`9611513759277718809 == 9611513759277718809`).
- **PI Closeout Pass (`PR #140` review `6580746962`):**
  1. Tagged immutable initial execution tip `archive/c17-initial-tip-18ead22` (`18ead22`) before any post-review edit.
  2. Applied bounded correctness hardening (PI Points 3 & 4): explicit GPU Phase-2 commit receipts (`committed_rival_slot`, `committed_retro_peer`) in `ProposeStage`, shared `cq_inquiry_tx.hpp` gating host inquiry emission on actual commit receipts and retiring live host inquiries on internal refutation, fail-closed `answer_inquiry()` rejecting stale/refuted rivals with zero side effects and writing a single verified anchor with unique monotonic `anc_occ` (replacing `4×` duplication), and hardened `validate_snapshot()` checking all 28 vector sizes + config/enum/bound invariants before indexing.
  3. Verified on CPU via `cq_test_closeout_hardening` (`5/5 PASS`, including real archived `ch_life02_final.ch02`) + full `make -f c17/Makefile all` compile check (explicitly disclosing zero unauthorized GPU re-execution post-hardening).
  4. Calibrated all claims in [`CAMPAIGN_17_REPORT.md`](CAMPAIGN_17_REPORT.md) (separating unmodified `CH-Life-02`'s zero-questioning negative from `Exp 3`/fork results, scoping `Exp 1` `RandReachQ` confound, `Exp 2` host-dispatched conditional transfer, `CH-Life-01` migrated-C17 comparison & missing trunk/twin/gate semantics, conditional Dual LOO $R^2$, sparse-occupancy timing, and stylized Labs 7–8) and deepened [`CAMPAIGN_18_ASSESSMENT.md`](CAMPAIGN_18_ASSESSMENT.md).
