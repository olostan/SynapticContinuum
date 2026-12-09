# EXP-0012 SO-12 Wave 8 — Prospective Pre-Run Specification

- **Date:** 2026-12-08
- **Status:** PROSPECTIVE PRE-RUN FREEZE (committed BEFORE any sealed `118101..118112` execution)
- **Source:** `src/so12_w8_retinotopic_clip_pc.cpp` (Full-Resolution Opponent-Channel Retinotopic `PC_RECIPROCAL`, `N_sens = 512` direct CLIP channels, `N_deep = 384`, zero random-projection bottleneck, zero pretrained classifier)
- **Dataset:** Pinned CIFAR-100 CLIP ViT-B/32 (`pixel_single_zca.bin`, SHA-256 `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`, `480` photographs, `15` known / `5` stranger superclasses, strictly disjoint train vs test photos).
- **Sealed Seeds:** `118101..118112` (`n = 12`, `T = 50,000` uninterrupted ticks with ~80% irregular silence; split `118101..118104` on M5 Pro, `118105..118108` on Lenobox, `118109..118112` on Gamian).

## Scientific Questions & Falsifiers

1. **H8.1 — Closing Wave 4A's Real-CLIP Open-Set Generalization Gap via Full-Resolution Retinotopic PC:**
   - Removing Wave 4A's random `512 -> 256` projection bottleneck lifts held-out `test_macro_f1` from Wave 4A's `0.1847` to `>= 0.50` while cutting `stranger_fp` from Wave 4A's `0.9375` to `<= 0.50`, with `quiet >= 0.75`, `seize == 0.0`, and `ckpt_os_max_abs_diff == 0.0`.
2. **H8.2 — Causal Necessity of Top-Down Predictive Feedback on Real Photographs:**
   - `RETINO_PC_FULL` (`d_to_s = true`) dramatically outperforms `RETINO_PC_FF_ONLY` (`d_to_s = false`) and `RETINO_PC_SHAM_NOISE` on `test_macro_f1`, `stranger_fp`, `quiet`, and selective twin divergence (`rel_twin_div > unrel_twin_div`), demonstrating that top-down negative-feedback predictive coding is causally necessary for stable, selective real-world visual perception.
