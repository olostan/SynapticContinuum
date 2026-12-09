# EXP-0012 SO-12 Wave 6 — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `118001..118016` execution)
- **Sources:** `src/so12_w6_cpp_qwen_i26_bridge.cpp` + `src/so12_w6_qwen_ipc_server.py` (implementing frozen Wave 1 `src/sc12_organ_interface.hpp` `sc12::EpistemicOrganInterface` over real POSIX pipes, ZERO Python/LLM imports in C++20!)
- **Model & Hardware:** Native C++20 `PC_RECIPROCAL (N=384)` <-> isolated external Python `Qwen/Qwen3-0.6B` (`float32`, Layer 24, M5 Pro MPS).
- **Sealed Seeds:** `118001..118016` (`n = 16` independent roots, `4` grounded familiar cues + `12` novel held-out compositional scenarios per root).

## Scientific Questions & Falsifiers

1. **H6.1 — Endogenous Selective Consultation (Zero-Mean Perirhinal Familiarity):**
   - Grounded familiar cues trigger ZERO external organ calls (`consult_fam_rate <= 0.05`), while unfamiliar compositional cues trigger endogenous consultation over the POSIX pipe (`consult_nov_rate >= 0.90`).
2. **H6.2 — End-to-End Compositional Transfer & Post-Withdrawal C++20 Autonomy:**
   - `I26_LIVE_QWEN3_PIPE_VERIFY` exceeds `I26_NOOP_NATIVE_ONLY` (`~0.50`) on BOTH `online_acc` (`>= 0.72`) and autonomous `post_withdraw_acc` (`>= 0.70`) AFTER closing the POSIX pipe (`NoOpEpistemicOrgan`), with `ckpt_os_max_abs_diff == 0.0`.
3. **H6.3 — Adversarial Misleading Organ Rejection over Real IPC:**
   - `I26_MISLEADING_QWEN3_PIPE_VERIFY` slashes `final_w_org <= 0.10` and significantly suppresses `lie_corr_rate` relative to `I26_MISLEADING_QWEN3_IMMEDIATE`.
