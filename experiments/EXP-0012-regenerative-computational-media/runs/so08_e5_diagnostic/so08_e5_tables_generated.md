# SO-08 Epoch 5 Diagnostic Tables (`108201..108208`, Strict Per-Root Audited)

- **E5 Freeze SHA:** `612a9b747669d67231fa10466419ee78c338f166`
- **Audited Files:** `7` · **Status:** `PASS`

## 1. Common Serialized CLIP World — Paired Pre/Post Association Reversal & Controls (`n=8`)

| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `a2c2_pre` | `a2c2_post` | `2hop` | `ctx_min` | `w2_pre` | `w2_rev` | `w2_paired` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `COMPOSING_GRAPH_MEMORY` | +0.9982 | +0.9690 | 1.000 | +1.0122 | +0.9690 | +0.4295 | +0.4295 | +0.4485 | +0.3809 | +1.0010 | +0.9718 | 1.000 |
| `RECENCY_PROTOTYPE_ONLY` | +0.6476 | +0.9204 | 1.000 | +1.0136 | +0.9645 | +0.2292 | -0.9323 | -0.2750 | -0.2292 | +0.5399 | +0.9175 | 1.000 |
| `ADAPTIVE_LINEAR_W2` | +1.0006 | +0.8942 | 1.000 | +1.0104 | +0.9690 | -0.2370 | -0.2392 | -0.1036 | +0.1599 | +1.0051 | +0.9039 | 1.000 |
| `GATED_RECURRENT` | +0.9986 | +0.9155 | 1.000 | +0.9991 | +0.9804 | +0.9668 | +0.8231 | +0.9926 | +0.9633 | +0.0090 | -0.0090 | 0.000 |
| `fluid/intact (fluid_cmaes_intact_e5)` | +0.0511 | +0.2546 | 0.875 | +0.2734 | +0.2747 | -0.0357 | -0.0269 | -0.1582 | -0.1294 | +0.0425 | +0.1790 | 0.750 |
| `fluid/no_proto (fluid_cmaes_no_proto_e5)` | +0.0357 | +0.2128 | 0.625 | +0.1820 | +0.1445 | +0.0410 | -0.0895 | -0.1572 | -0.1270 | +0.0615 | +0.1158 | 0.625 |
| `fluid/readout_only (fluid_cmaes_readout_only_e5)` | +0.0172 | -0.0310 | 0.125 | +0.0375 | -0.0391 | -0.0405 | -0.0353 | -0.0959 | -0.0440 | +0.0198 | -0.0026 | 0.375 |
| `fluid/intact (fluid_native_default_e5)` | +0.0927 | -0.1041 | 0.125 | +0.1416 | +0.1315 | +0.0030 | -0.0449 | -0.0932 | -0.0702 | +0.0798 | -0.0106 | 0.125 |
| `hetero/intact (hetero_cmaes_intact_e5)` | -0.0145 | +0.0191 | 0.000 | -0.0135 | -0.0385 | -0.0877 | -0.0882 | -0.0452 | -0.0608 | -0.0417 | +0.0434 | 0.000 |

## 2. Accurate Live Asynchronous Measurement (`108201..108204 -> 108205..108208`, Exact Before/After Decode Ticks)

| File | Arm | `overall_acc` | `alert_acc` | `quiet_abst` | `qwen_quiet` | `ticks_during_gen` | `queue_delay` | `bg_errs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `live_audit_fluid_cmaes_e5.json` | `FORCED_READOUT` | 0.562 | 0.375 | 0.750 | n/a | n/a | n/a | 0 |
| `live_audit_fluid_cmaes_e5.json` | `GATED_LIVE_ASYNC` | 0.562 | 0.375 | 0.750 | 4 | 4.20 | 0.75 | 0 |
| `live_audit_fluid_cmaes_e5.json` | `DECODER_ONLY` | 0.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0 |
| `live_audit_fluid_cmaes_e5.json` | `SHUFFLED_STATE` | 0.000 | 0.000 | 0.000 | n/a | n/a | n/a | 0 |
| `live_audit_fluid_cmaes_e5.json` | `FACTORED_LINEAR` | 0.719 | 0.438 | 1.000 | n/a | n/a | n/a | 0 |
