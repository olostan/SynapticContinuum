# EXP-0007 Protocol Amendments (Exploratory Extensions)

**Date:** 2026-12-03  
**Status:** Exploratory additions preserving preregistered `Qwen/Qwen3-0.6B` primary condition.

1. **Exploratory Model B (`mlx-community/Qwen3.5-9B-MLX-4bit`):**
   - Cached locally (`938d8919941c6e7efd3c7150eff7fe9d12afa631`, 5.6 GB, 4-bit quantized, hybrid `linear_attention` + `full_attention`, 32 layers, `hidden_size=4096`).
   - Added as an exploratory larger-dense comparison under matched student architecture (`d_proj=64`, `t1_steps=250`, `t2_steps=250`) and 3 screening seeds `[11, 23, 37]`.
   - Does **not** replace `Qwen/Qwen3-0.6B` as the preregistered primary reference.

2. **Exploratory Model C (`mlx-community/Qwen3.6-35B-A3B-4bit`):**
   - Cached locally (`38740b847e4cb78f352aba30aa41c76e08e6eb46`, 19 GB, 4-bit quantized, MoE 256 experts / 8 active, 40 layers, `hidden_size=2048`).
   - Added as an exploratory MoE comparison on 3 screening seeds `[11, 23, 37]` if memory remains below 24 GiB.

3. **Exploratory R4 Embedding Control (`BAAI/bge-small-en-v1.5` / `mlx-community/embeddinggemma-2-8bit`):**
   - Cached locally; evaluated as an exploratory sentence-embedding control (`R4_embedding`) alongside the primary causal-LM comparisons.
