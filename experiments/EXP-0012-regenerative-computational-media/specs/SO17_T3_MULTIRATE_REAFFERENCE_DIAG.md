# SO-17 Track 3 — Multirate Latent Re-Afference & Co-Adaptive Organ Use (Discovery Probe)

- **Status:** Discovery Diagnostic (`227001..227004`, `n=4` seeds; zero `126xxx`/`127xxx` sealed seeds). **Wait for `x299` lease release from Track 1B-v3 before GPU execution.**
- **Parent Evidence & Motivation:**
  - `ideas/developmental-organ-use-and-expressive-self-supervision.md` (`origin/main`): learning to steer a frozen linguistic organ via re-afferent self-perception + predictive discrepancy + grounded listener consequences without supervised `(C, M, H)` phrase labels.
  - `results/so17_t1b_v2_real_packets.json`: static supervised `Organ B` soft-prefix underfits (`heldout_twin` exact `0.1292` Qwen / `0.1542` SmolLM2; `heldout_unseen` `0.0000`).
  - `I25` (zero-reward social contingency shaping in $R_{\text{comm}}$) and `I26` (mid-layer LLM activation space).
- **Hardware Lease (when free):** `x299` `cuda:0` ONLY (RTX 3080 Ti 12 GiB, `Qwen/Qwen3-4B`, `bf16`, `local_files_only=True`), thermal ceiling `<80°C` (avoid heavy backprop on RTX 3060 `cuda:1`). Target wall-clock: `~8–15 min`.
- **Owned Paths:**
  - `experiments/EXP-0012-regenerative-computational-media/specs/SO17_T3_MULTIRATE_REAFFERENCE_DIAG.md`
  - `experiments/EXP-0012-regenerative-computational-media/src/so17_t3_multirate_reafference_x299.py`
  - `experiments/EXP-0012-regenerative-computational-media/results/so17_t3_multirate_diag.json`

## 1. Core Mechanism: Live Plastic Continuum + Multirate Re-Afference
1. **Live Nonlinguistic Continuum (`E_theta`):** A plastic recurrent continuum (`h_t \in \mathbb{R}^{64}`, slow residual history trace `r_hist_t \in \mathbb{R}^{64}`, modulation `m_t \in \mathbb{R}^{16}`) driven over 6-tick trajectories by root-specific random orthogonal continuous sensory projections plus 12-D orthogonal nuisance distractors (no discrete tokens or `(C,M,H)` phrase labels). `E_theta` emits `z_t \in \mathbb{R}^{32}`.
2. **Expressive Interface (`A_phi`):** Maps `z_t ->` 12-token soft prefix `c_t` conditioned before a neutral `AXIS_LEGEND` query on frozen `Qwen3-4B`.
3. **Multirate Loop (`K = 8`, `160` steps/arm, `batch = 8`):**
   - **Sparse Real-Organ Steps (`1/8`):** Frozen `Qwen3-4B` autoregressively generates `y_t` (`do_sample=True, temp=0.85, max_new_tokens=20`). An independent grounded listener evaluates `y_t` in the environment and returns **strictly a scalar consequence** `r_world \in [0, 1]` (never exposing factor identities or target phrases). An ordinary frozen text sensory encoder `R(y_t)` (mid-layer `Qwen3-4B` mean-pool) yields re-afferent self-perception `r_text_t`. Updates forward surrogate `F_psi(c_t) -> \hat{h}_mid`, sensory predictor `P_xi(z_t) -> \hat{r}_text`, consequence critic `V_omega(h_mid) -> \hat{r}_world`, and centered advantage REINFORCE `-(r_world - b) log P(y_t | c_t)`.
   - **Dense Fast Steps (`7/8`):** Single differentiable forward pass through frozen `Qwen3-4B` extracting mid-layer `h_mid` (NO autoregressive decoding) — or pure forward-model surrogate `F_psi(c_t)` in Arm 5 — co-adapting **both `E_theta` and `A_phi`** via `V_omega`, predictive discrepancy, and batch state-dispersion InfoNCE (anti-collapse, label-free).

## 2. Five-Arm Controlled Comparison (`227001..227004`)
1. `MULTIRATE_REAFFERENCE`: Full dense `h_mid` + sparse `y_t`/`r_text`/`r_world` + predictive discrepancy + `V_omega`.
2. `OPEN_LOOP_NO_REAFFERENCE`: Identical `V_omega` + sparse `r_world` REINFORCE + dispersion, **ablating** `r_text` self-perception and `F_psi`/`P_xi` predictive discrepancy.
3. `CYCLE_ONLY_NO_GROUNDING`: Identical `h_mid` + `r_text` re-afference + `F_psi`/`P_xi` + dispersion, **ablating** `r_world` (`V_omega` & REINFORCE removed) — tests private-code / echo-chamber collapse.
4. `SHUFFLED_CONSEQUENCE`: Identical to Arm 1, **permuting `r_world` across batch items** at every sparse step (yoked reward distribution, zero contingency).
5. `FORWARD_MODEL_PLUS_SPARSE_ORGAN`: Fast steps bypass `Qwen3-4B` completely, stepping `E_theta` + `A_phi` through learned surrogate `F_psi(c_t) -> V_omega(\hat{h}_mid)`, invoking frozen `Qwen3-4B` only every `K=8` steps.

## 3. Held-Out Verification & Falsifier
- **Independent Evaluation:** Greedy autoregressive `Qwen3-4B` decoding (`do_sample=False`, `max_new_tokens=24`) at `step=0` vs `step=final` on strictly held-out `HELDOUT_TWIN` (`SAME_INPUT_DIFF_HISTORY`), `HELDOUT_UNSEEN` (`{(0,3),(1,0),(2,1)}`), `NO_INPUT_INTERNAL`, and norm-matched `SHAM` (`CalManifoldGate` on unlabeled active `z_t` buffer). Post-hoc linear probe on `z_comm` (`step=0` vs `final`) verifies native `E_theta` co-adaptation.
- **Falsifier:** Hypothesis is falsified if (1) `MULTIRATE_REAFFERENCE` fails to outperform `OPEN_LOOP_NO_REAFFERENCE` and `SHUFFLED_CONSEQUENCE` on held-out autoregressive `exact_triple_acc` / `mean_factor_acc`, (2) `CYCLE_ONLY_NO_GROUNDING` matches Arm 1 (prompt-prior/echo artifact), or (3) `E_theta`'s `z_comm` separability fails to improve over `step=0` (`A_phi`-only adaptation).
