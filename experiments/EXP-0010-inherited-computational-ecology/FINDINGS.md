# EXP-0010 — living evidence ledger

Status: WP01-A completed (mixed/negative primary A1 gate + promising unconfirmed L=46 exploratory lead); no A2/A3/B/C runs yet.

| ID | Evidence | Interpretation | Remaining uncertainty |
|---|---|---|---|
| Prior-01 | EXP9 PR #28 committed summaries, 26 tasks / 42 segments | operational integrity; BFF single-seed replication reproduced | raw host-local artifacts not independently replayed by PI |
| Prior-02 | EXP9 R2/R3 long trajectories and controls | no demonstrated discrimination or predictive advantage; saturation and indiscriminate drift observed | causation, alternative laws, different initialization |
| Prior-03 | EXP9 K2 both models vs matched-N scratch | negative transfer for tested behavioral extraction | representation, teacher competence, capacity, expressibility, optimization not isolated |
| A1 | **WP01-A completed** (launch `523c7be`, post-hoc `5ad86e1`, `results/wp01_a_results_summary.json` SHA `e2467563...`, `results/wp01_a_midlayer_diag.json` SHA `1896ac9e...`, external aggregate `qwen3_5_27b_4bit_a1_full.json` SHA `0e3d14a7...`; `v1` SHA `ca386b58...`, `v2` SHA `5227d6f0...`). `0.6B` (`75/128`) & `9B` (`102/128`) below `80%` dev gate; `27B` passed (`60/64` dev, `63/64` v2 `factorial_2x2`, `24/24` tested `reversed_constraint` & `answer_remap` items, `17/24` tested `indirect_role` items). Full-seq native no-op & same-path last-only parity `0.0` (last-only GEMV vs native `6.25e-2`/`1.25e-1`). **Frozen confirmation (mixed/negative):** `L=30 push_end` `0/32` flips despite `100%` linear probe at `L=1/12`; `L=63` low-rank SVD readout transfers (`25/32`, `29/32` vs `1/32`, `0/32` full-delta random), but `L=63` is surface readout (`0/24` remap) and unrelated specificity tested only 1D probe weight (effective-intervention specificity not established). **Post-hoc exploratory lead:** `L=46` yielded `11/24` (`45.8%`, 12 pairs $\times$ 2 dirs) `answer_remap` flips (`0/24` on sampled `L=48..62`; `L=47` unsampled); separate `v1` `dev` sweep showed larger `full_attention` `attn_out` at `L=47/51`. | **Mixed/negative primary A1 gate** + **promising unconfirmed exploratory lead at `L=46`**. `L=63` is low-rank surface readout, not upstream relational computation. Because `answer_remap` changes both affordance $F$ and mapping $M$, `L=46` flips cannot distinguish $F$-transfer, $M$-transfer, or joint-state disruption. | Requires preregistered orthogonal $2 \times 2$ $(F \times M)$ confirmation at `L=46` (WP03-A0) with effective-intervention specificity, projected-norm controls, and per-patch raw row logging before any A2 extraction; `27B` is 4-bit quantized. |
| A2 | Not run | — | standalone transfer |
| A3 | Not run | — | receptive/significance mechanism |
| B1 | Not run | — | selective propagation and dormancy |
| B2 | Not run | — | environment-dependent persistence |
| B3 | Not run | — | retention despite turnover |
| C1/C2 | Not run | — | integration / indirect regional causal dynamics |

For each new finding append exact source commit, raw artifact hash/path, independent units, control and effect, uncertainty, alternative explanation, decision. A negative finding is not a failed delivery. Record any amendments before execution.
