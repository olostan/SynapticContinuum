# EXP-0010 — living evidence ledger

Status: charter only, no EXP-0010 experimental results.

| ID | Evidence | Interpretation | Remaining uncertainty |
|---|---|---|---|
| Prior-01 | EXP9 PR #28 committed summaries, 26 tasks / 42 segments | operational integrity; BFF single-seed replication reproduced | raw host-local artifacts not independently replayed by PI |
| Prior-02 | EXP9 R2/R3 long trajectories and controls | no demonstrated discrimination or predictive advantage; saturation and indiscriminate drift observed | causation, alternative laws, different initialization |
| Prior-03 | EXP9 K2 both models vs matched-N scratch | negative transfer for tested behavioral extraction | representation, teacher competence, capacity, expressibility, optimization not isolated |
| A1 | **WP01-A completed** (`523c7be`, `results/wp01_a_results_summary.json` SHA `e2467563...`, external raw `qwen3_5_27b_4bit_a1_full.json` SHA `0e3d14a7...`, post-hoc `results/wp01_a_midlayer_diag.json` SHA `1896ac9e...`). `0.6B` (`58.6%`) & `9B` (`79.7%`) below `80%` dev gate; `27B` passed (`93.8%` dev, `98.4%` v2 `factorial_2x2`, `100%` `reversed_constraint`, `100%` `answer_remap`, `70.8%` `indirect_role`). Bit-exact A0 parity (`0.0`). **Frozen confirmation:** negative at single-token `L=30 push_end` (`0%` flip despite `100%` linear probe acc at `L=1/12`); positive low-rank readout at `L=63` (`75–88%` flip vs `0–3%` random, `0%` probe-dir flip), but `0%` `answer_remap` cross-mapping flip at `L=63`. **Post-hoc diagnostic:** `answer_remap` cross-mapping flip peaks at **`L=46` (`45.8%`, `11/24` flipped away from Donor's surface token, `+2.32` dLD)** then drops to `0%` at `L=48..62`, immediately across **`full_attention` layers `L=47` (`+0.82/+1.20` dLD) and `L=51` (`+1.22/+1.27` dLD)** vs `linear_attention`/`mlp` (`~0`). | Strong double dissociation between linear decodability and causal computation; `L=63` is surface readout, whereas `L=46` (post-hoc) shows abstract token-independent physical affordance immediately prior to `full_attention` binding (`L=47/51`). | `L=46` abstract transfer and `L=47/51` full-attention binding are post-hoc diagnostics requiring preregistered confirmation; `27B` is 4-bit quantized; standalone outside-Transformer transfer (A2) not yet tested. |
| A2 | Not run | — | standalone transfer |
| A3 | Not run | — | receptive/significance mechanism |
| B1 | Not run | — | selective propagation and dormancy |
| B2 | Not run | — | environment-dependent persistence |
| B3 | Not run | — | retention despite turnover |
| C1/C2 | Not run | — | integration / indirect regional causal dynamics |

For each new finding append exact source commit, raw artifact hash/path, independent units, control and effect, uncertainty, alternative explanation, decision. A negative finding is not a failed delivery. Record any amendments before execution.
