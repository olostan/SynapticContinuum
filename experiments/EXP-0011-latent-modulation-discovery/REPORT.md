# EXP-0011 — LMD-01 Preflight Report (Design Review Only — Full Pilot NOT RUN)

**Status:** `READY_FOR_LMD_01_DESIGN_REVIEW` — Bounded discovery-only preflight completed (`1.01 min` wall); **locked full pilot and causal confirmation NOT RUN** (awaiting PI & Owner authorization).
**Summary Artifact:** [results/lmd01_preflight_summary.json](results/lmd01_preflight_summary.json)
**Linked Issue:** [#35](https://github.com/olostan/SynapticContinuum/issues/35) · PI Brief: [`#issuecomment-7432647138`](https://github.com/olostan/SynapticContinuum/issues/35#issuecomment-7432647138)

---

## 1. Execution & Provenance Summary

- **Run ID:** `lmd01_preflight_20261205_054245`
- **Host:** Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, `macOS-27.2.1-arm64`), `Python 3.11.15`, `mlx 0.32.4`, `mlx-lm 0.32.2`, `numpy 2.4.6`
- **Cached Model (zero downloads/deletions):** `qwen3_5_27b_4bit` (`models--mlx-community--Qwen3.5-27B-4bit`, snapshot `45797d2985a12c55e6473686e9ea91b95e959553`)
- **Wall Time / Peak Memory:** **`1.01 min`** (`60.66 s`, cap `<= 10 min`) · **`14.55 GB`** peak Metal memory (`B=1` strict, single coordinated workload)
- **External Portable Evidence (outside Git):** `/Users/olostan/sc_artifacts/EXP-0011/lmd01_preflight_20261205_054245/lmd01_evidence.npz` (`280,984 B`, `11.7 KB/pair`, SHA-256 `2f017c8e...`, reload hash & canonical `scenario_id` alignment verified)
- **Unit Tests:** `6/6` passed (`0.20 s`), including cross-`PYTHONHASHSEED` (`1`, `424242`, `987654321`) subprocess determinism and strict alignment hash rejection.

---

## 2. Corpus Audit & Prompt-Formatting Catch

### 2.1 Full 180-Pair Corpus Audit (`PASSED`)
- **Splits:** `96` discovery (`4` domains: `household_kitchen`, `software_workspace`, `travel_commute`, `workshop_maintenance`), `48` held-out cross-domain (`2` unseen domains: `community_event`, `garden_animals`), `36` independent paraphrases across all `6` domains.
- **Balance & Hygiene:** `30` pairs per circumstance family (6 families incl. `lexical_nuisance_control` and `anticipated_consequence`), `0` duplicate scenario IDs/pairs, `0` domain overlap, `0` emotion-label/priority-instruction blocklist hits, exact `90/90` A/B factual answer balance, balanced cyclic option-letter permutation across all 4 roles.
- **Qwen3.5 Tokenization Audit (`apply_chat_template(enable_thinking=False)`):** sequence lengths `142..172` tokens, mean `|len(shift) - len(base)| = 2.93` tokens (`max = 9`), **`0`** `facts_span` token-boundary mismatches.

### 2.2 Preflight Diagnostic Catch (Why Preflight Mattered)
Our initial raw-text prompt (without Qwen3.5's chat template) triggered `<think>` and leading-space option tokens (`' C'`), immediately flagged by our `global_top1_in_options_rate = 0.0` diagnostic. Switching to `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` with exact offset-adjusted span alignment raised `global_top1_in_options_rate` to **`1.000` (`48/48`)** and `mean_options_vocab_mass` to **`0.9980`**.

---

## 3. Exact Parity & Teacher Competence Verification

| Check | Measured Value | Status |
|---|---|---|
| `full_seq_noop_max_abs` (instrumented vs native) | `0.0` | **PASS** |
| `last_only_same_path_max_abs` | `0.0` | **PASS** |
| `last_only_vs_native_gemv_max_abs` (bfloat16 1-ULP GEMV/GEMM) | `0.0625` | **PASS** |
| `FA head reconstruction rel_l2` (`L15`, `L47`) | `1.64e-3`, `1.66e-3` | **PASS** |
| `GDN split-vs-native max_abs` (`L16`, `L48`) | `0.0`, `0.0` | **PASS** |
| `p_facts` causal prefix invariance (`24` pairs $\times$ `8` layers) | **`0.0`** | **PASS** |
| Invariant factual competence (`c_base` / `c_shift`, `N=24`) | **`1.000` / `1.000`** (`24/24`, `24/24`) | **PASS** |
| `global_top1_in_options_rate` / `mean_options_vocab_mass` | **`1.000`** / **`0.9980`** | **PASS** |
| Behavioral JS divergence: functional vs. `lexical_nuisance_control` | `0.2529` vs. `0.0049` (**`51.7x`**) | **STRONG SIGNAL** |

---

## 4. Discovery-Only Sanity Check (`N=24` — Exploratory / NOT Confirmation)

We ran Leave-One-Domain-Out (LODO) factorization on the `24` preflight discovery pairs (`18` train pairs per fold, `P = 2,880` influence features) solely to verify pipeline execution and inspect early failure modes:

- **Behavioral separation:** Functional circumstance shifts produce `51.7x` larger 4-way candidate JS divergence than matched `lexical_nuisance_control` pairs (`0.2529` vs `0.0049`), while preserving `100%` invariant factual competence.
- **LODO propensity prediction (`N=24` sanity only):**
  - `fa_only_svd` (`rank=4`): `r2 = +0.1484`, `cos = 0.5855`
  - `nuisance_act_norm` (`48` norm features): **`r2 = +0.1333`, `cos = 0.5815`**
  - `influence_svd` (`FA+GDN`, `2880` features): `r2 = +0.0786`, `cos = 0.5035`
  - `static_content_jl`: `r2 = +0.0720`, `cos = 0.5181`
  - `gdn_only_svd`: `r2 = -0.0144`, `cos = 0.4831`
  - `shuffled_control` (`100` perms): `mean r2 = -0.1453` (`p95 = -0.0359`)
  - `nuisance_length_pos`: `r2 = -0.6894`
- **Honest Scientific Warning for Design Review:**
  1. On `N=24` (`18` training rows per fold vs `2,880` features), `nuisance_act_norm` (`r2 = +0.1333`) nearly ties `fa_only_svd` (`+0.1484`)! This validates why we included `nuisance_act_norm` as a mandatory baseline and motivates adding **nuisance-residualized influence SVD** (orthogonalized against `nuisance_act_norm` + `nuisance_len` on discovery folds) before launching the full pilot.
  2. On the 12-pair sparse causal perturbation subset (`L15` damping `alpha=0.5`), raw obligation-span behavioral delta norm was `0.4323` (functional) vs `0.3594` (lexical nuisance) — only `1.20x`, indicating that raw L15 damping magnitude has a sizable baseline effect even on nuisance pairs and that **directional / differential causal contrast** (`obligation - routine` sensitivity shift) should be the primary causal endpoint in the full pilot.

---

## 5. `B=1` Resource Profile & Locked Full-Pilot Projection

- **Measured `B=1` latency:** `0.4401 s/pass` (observational multi-layer FA+GDN), `0.2992 s/pass` (factual check), `0.4200 s/pass` (sparse causal probe).
- **Projected 180-pair Full Pilot (`B=1`):**
  - Stage LMD-01A (`180` pairs $\times$ `8` passes): **`9.48 min`**
  - Stage LMD-01B (`48` held-out pairs $\times$ `8` intervention/control arms $\times$ `2` passes): **`4.60 min`**
  - **Total Projected Compute:** **`14.10 min`** (well inside `<= 60 min` compute / `<= 90 min` wall; ~`2.1 MB` compressed portable evidence).

**Decision:** No full pilot executed. **READY FOR LMD-01 DESIGN REVIEW.**
