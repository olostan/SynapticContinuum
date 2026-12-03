# EXP-0006 — Deferred Gate 4 Protocol: Optional Local LLM Teacher & Semantic Bridge

**Status: DEFERRED TO GATE 4 / NOT AUTHORIZED FOR GATE 0 OR GATE 1 (refreshed 2026-12-03).**
Gate 0 and Gate 1 require **ZERO** LLM calls, **ZERO** pretrained checkpoints, and **ZERO** teacher involvement. This document preserves the non-authoritative sparse-teacher and semantic-inheritance protocol for a conditional later gate — triggered **only** if Gate 1 establishes genuine teacher-free online learning and retention.

## 1. Constraints Inherited from EXP-0007
- In [EXP-0007](../EXP-0007-semantic-inheritance/REPORT.md), raw frozen Qwen causal-LM residual features (`0.6B`, `9B`, `27B` dense, `35B-A3B` MoE) did **not** outperform structured observable factors on unseen-entity transfer.
- Therefore, Gate 4 must **not** assume raw frozen LLM features automatically help. If pretrained representations are revisited, test a **learned low-rank/contrastive semantic bridge** against equal-information observable-factor controls and matched student capacity, with zero default large-model downloads.
- No LLM teacher ever determines ground truth, grades blind held-out probes, rewrites student weights/code directly, or participates in the student's autonomous inference loop.

## 2. Information Boundaries (Who Can See What)
- **World oracle:** Complete hidden truth and held-out labels for automated scoring only.
- **Student:** Masked observation stream, its own persistent state `S`, and bounded numeric/structured feedback — **never** oracle truth, teacher prompts, or generated text.
- **Local LLM teacher (Gate 4 only):** Train-only diagnostic summaries, permitted public world rules, and active learning constraints. **Strictly blinded** to held-out evaluation templates, held-out appearance pools, and future world transitions.

## 3. Teacher Comparison Arms (Gate 4 Only)
- `T0` — Deterministic simulator oracle feedback + uniform scripted curriculum (golden deterministic baseline).
- `T1` — Matched feedback/curriculum budget with random/shuffled feedback (negative control).
- `T2` — Local LLM selects train-only curriculum family; deterministic simulator supplies feedback (isolates curriculum value).
- `T3` — Local LLM supplies bounded, simulator-validated feedback on train-only probes; compare directly against `T0` and `T1` under identical budgets and **withdrawn teacher** at held-out evaluation.

## 4. Structured Feedback Schema (`sc06-teacher-v0`)
Every teacher output is parsed against a strict JSON schema:
- `schema_version`: `"sc06-teacher-v0"`
- `reviewed_train_run_id`: immutable train checkpoint ID
- `curriculum_family`: one of `{identity, containment, composition, occlusion, rule_shift, temporal_gap}`
- `claim_list`: `[{probe_id, expected_relation_type, expected_boolean, confidence in [0,1]}]`
- `feedback_targets`: `[{named_probe_id, score in [-1,1], source}]`
- `explanation`: logged for human audit **only**, never injected into student inputs.

Invalid JSON, schema violations, or simulator-contradicted claims are rejected/abstained and fall back to a predeclared deterministic policy.

## 5. Paused-Simulation Checkpointing & Withdrawal Controls
- At designated train checkpoints, serialize full student + world state (`snapshot()`), **halt simulated time completely** (wall-clock teacher latency must never advance world ticks, decay, or eligibility), cache raw teacher bytes/latency/digest, validate response, and apply bounded feedback at the exact recorded tick.
- **Withdrawal & outage tests:** Stop teacher at `25% / 50% / 75%` of training and evaluate teacher-free held-out trajectories; test delayed feedback (`0 / 8 / 32` ticks) and teacher outage fallback.

## 6. Local Backend & Resource Policy (Updated for M5 Pro / oMLX)
- **Primary local backend (MacBook Pro M5 Pro, 64 GiB):** Local **`oMLX`** cached Qwen weights (discovered and pinned by exact model ID, revision/digest, quantization, and prompt hash before running). Run **sequentially** with student training/evaluation so the inference server never competes with MLX training memory (`< 24 GiB` peak process target; unload model between phases). No default 27B/35B download.
- **Optional Linux CPU/small reference:** Local `ollama` (`ollama --version`, `ollama list`) sequentially within `16 GiB` RAM (`<= 6 GiB` incremental RSS).
- **Pilot budget (if Gate 4 is authorized):** `<= 16` teacher consultations per independent seed, `<= 4096` input tokens, `<= 256` output tokens, `<= 2` retries per malformed response; log valid %, abstain %, contradiction %, latency, RSS, and cached replay parity.
