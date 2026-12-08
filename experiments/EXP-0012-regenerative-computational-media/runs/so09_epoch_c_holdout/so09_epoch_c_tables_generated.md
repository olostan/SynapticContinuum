# SO-09 Audited Results (`epoch_c`, roots `[109201, 109202, 109203, 109204, 109205, 109206, 109207, 109208]`)

- **Freeze SHA:** `0341f89b9ece676bc15d28433c0cb8509e8e4e68`
- **CLIP SHA-256:** `b1c69e9423e6d2c93b060603a7cc99f3a39c762615b4f04cb515d0c8817ab86f`
- **World SHA-256 (`common` / `multimodal` / `live`):** `97578b328a51...` / `n/a...` / `123e1263e6ec...`
- **Audited Files:** `6` · **Resume Parity Checks (`0.0` diff):** `2` · **Status:** `PASS`

## 1. Common Serialized CLIP World — Retention, Reversal, Composition & Context

| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `u1v1_pre` | `u1v1_post` | `a2c2_pre` | `a2c2_post` | `2hop_1step` | `2hop_settled` | `ctx_min` | `w2_paired` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GRAPH_WITH_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `LINEAR_WITH_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `HOPFIELD_ONLY_REPLAY` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## 5. Live Asynchronous Expression & Initiative

| File | Arm | `overall_acc` | `alert_acc` | `quiet_fa` | `b1_exact_flip` | `ctx_exact_flip` | `ticks_during_gen` | `bg_errs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c3_event_live_epoch_c.json` | `DECODER_ONLY` | n/a | n/a | n/a | 0.000 | n/a | n/a | 0 |
| `c3_event_live_epoch_c.json` | `EVENT_LINEAR_OBSERVER` | n/a | n/a | n/a | 0.500 | n/a | n/a | 0 |
| `c3_event_live_epoch_c.json` | `EVENT_QWEN_L22` | n/a | n/a | n/a | 0.500 | n/a | n/a | 0 |
| `c3_event_live_epoch_c.json` | `RATE_MATCHED_PERIODIC` | n/a | n/a | n/a | 0.000 | n/a | n/a | 0 |
| `c3_event_live_epoch_c.json` | `SHUFFLED_STATE` | n/a | n/a | n/a | 0.000 | n/a | n/a | 0 |
