# I58 — Endogenous Renewal & Second-Order Interest Genesis via Cross-Memory Tension

**Status:** Proposed & experimentally evaluated in V4 Campaign 07 Wave 8 ([PR #118](https://github.com/olostan/SynapticContinuum/pull/118), `2026-12-26`, branch `feat/v4-dev-campaign-07`). Extends [I56](sustained-interests-and-predictive-reconsideration.md). No claim of subjective experience, consciousness, or human emotion.

## Scientific Problem (Diagnosed from Live 10-Minute `L_LONG_10M` Individual)

Inspecting `L_LONG_10M` via `vivarium_inspect.py` revealed that **all** reflective/cognitive/expressive activity froze at `t=78.2s–150s` while the GPU continued executing `213,655` batches (`t=150..599s`):
1. **One-way terminal sinks:** Once an interest reached `SETTLED`/`DISENGAGED`, nothing inside the medium could reopen it or discover new tensions between two settled memories without new external sensory input.
2. **Silence-placeholder contamination:** `77/134` `StoryWorld C06` items were `is_silence=1` placeholders; mean-centering (`-mu`) produced fake `-0.73` anti-correlations.
3. **Unidirectional habituation ratchets:** `cue.hab`, `concern.hab`, and `expr_hab` permanently silenced sweeps (`retSk = 5,846`) and expression (`exSk = 284`) with no endogenous renewal path.

## Mechanism — Pairwise Endogenous Cross-Interest Recombination (Non-Periodic, Non-Circular)

During genuine silence (bounded `O(1)` budget: up to 4 unvisited distant pairs per tick, pair-visited cursor so earned quiet occurs automatically once all pairs are examined):
- Enforce strict scope isolation (`scope_a == scope_b`) and exclude `is_silence` placeholders.
- **Associative linkage:** `rel_ab = max(|dot(h_a, h_b)|, |conf_fwd * dot(W_fwd h_a, h_b)|, |conf_rev * dot(W_rev h_b, h_a)|)`.
- **Predictive tension:** `tension_ab = rel_ab * (1 - max(-1, dot(h_a, h_b)))`.
- If `rel_ab >= θ_rel` and `tension_ab >= θ_ten`, birth a **second-order interest** (`is_endo_synthesis = true`, **`is_observed = false`**, never mutating `W_fwd`/`W_rev`) and search existing acquired memories for a witness clue along the **sphere-tangent contrast axis** `u_delta = unit(h_a - h_b)`.
- Once the pair cursor completes, the individual **naturally returns to earned, legitimate quiet** (zero fake timers, zero infinite rumination).

## Scoped Evidence (`docs/campaign07_evidence/wave8_endogenous_renewal.json`)

- **Controlled study (`n=32` seeds):**
  - `NO_ENDO_RECOMB`: `clash_discovered = 0.00`, `mundane_false_pos = 0.00`.
  - **`ENDO_RECOMB_REAL`**: **`clash_discovered = 1.00` (`32/32`)**, **`mundane_false_pos = 0.00` (`0/32`)**, `mean_ticks_to_quiet = 3.0`.
  - `ENDO_RECOMB_SHAM`: `clash_discovered = 0.00`, `mundane_false_pos = 0.00`.
- **Real *Alderbrook* pure silence (frozen after `seq=77`, `34` non-silence items, `523` pairs, `131` ticks to earned quiet, `29` second-order discoveries, all `is_observed = false`):**
  - Top discovery (`ten = 1.047, rel = 0.639, pred = -0.295`): `seq=2` (*Pip calm on porch with bell collar*) ↔ `seq=12` (*orange whisker and river mud by open shutter*), witness **`seq=66`** (*Pip already asleep on porch with bell collar*, `sim = 0.62`).
  - Also surfaced `seq=1` ↔ `seq=11` (*blue shutters* ↔ *silver compass gone from windowsill*, witness `seq=4` *compass placed on windowsill*).
