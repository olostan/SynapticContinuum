# SO-09 Audited Results (`epoch_c`, roots `[109201, 109202, 109203, 109204, 109205, 109206, 109207, 109208]`)

- **Freeze SHA:** `0341f89b9ece676bc15d28433c0cb8509e8e4e68`
- **CLIP SHA-256:** `b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`
- **World SHA-256 (`common` / `multimodal` / `live`):** `97578b328a51...` / `n/a...` / `n/a...`
- **Audited Files:** `2` · **Resume Parity Checks (`0.0` diff):** `1` · **Status:** `FAIL (3 errors)`

## 1. Common Serialized CLIP World — Retention, Reversal, Composition & Context

| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `u1v1_pre` | `u1v1_post` | `a2c2_pre` | `a2c2_post` | `2hop_1step` | `2hop_settled` | `ctx_min` | `w2_paired` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GRAPH_WITH_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LINEAR_WITH_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `HOPFIELD_ONLY_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Audit Errors (FAIL)

- c1_replay_baselines_epoch_c.json:GRAPH_WITH_REPLAY: missing or empty per_root array (pooled-only JSON forbidden)
- c1_replay_baselines_epoch_c.json:LINEAR_WITH_REPLAY: missing or empty per_root array (pooled-only JSON forbidden)
- c1_replay_baselines_epoch_c.json:HOPFIELD_ONLY_REPLAY: missing or empty per_root array (pooled-only JSON forbidden)
