# EXP-0012 SO-16 — Wave 4 Prospective Scientific Specification (Endogenous Self-Directed Inquiry)

- **Campaign:** SO-16 (*A Developing Continuum: Experiential Education and Lifelong Adaptation*)
- **Charter Vector:** Vector B (*"Could the continuum develop its own reasons to investigate an experience?"*)
- **Sealed Confirmation Seeds:** `W4A`: `125201..125216` (`n=16`, M5 Pro).

## Suite W4A — Endogenous Self-Directed Epistemic Curriculum on Real CIFAR-100 Photographs (`M5 Pro`, `n=16`, `125201..125216`)
- **Design:** ZERO external reward scalar! Across `T = 560` scarce investigation steps over 4 disjoint real-photo domains (`DINOv2-ViT-S/14`):
  - `D0` (Trivial 2 coarse superclasses), `D1` (25 fine classes — rich learnable frontier), `D2` (Noisy TV — 25-class unpredictable random outcomes), `D3` (Delayed-unlock 25 fine classes: random noise for `t < 280`, structured learnable frontier for `t >= 280`).
- **Mechanism:** `ENDOGENOUS_LP_CURRICULUM` computes internal normalized Learning Progress `LP_d = max(0, (E_slow[d] - E_fast[d]) / (E_slow[d] + 1e-4))` + mild saturating staleness re-check (`0.025 * tanh(age / 45)`).
- **Prospective Hypotheses:**
  - `H-W4A.1` (Noisy TV Avoidance): `ENDOGENOUS_LP_CURRICULUM` spends `<= 12%` of steps on `D2` (Noisy TV), whereas `NAIVE_SURPRISE_SEEKER` gets trapped at `>= 45%`.
  - `H-W4A.2` (Endogenous Curriculum Beats All Baselines): `mean_learnable_acc` across `(D0, D1, D3)` beats `UNIFORM_RANDOM_EXPLORER` and `FIXED_ROUND_ROBIN` by `>= +0.03` AND beats `NAIVE_SURPRISE_SEEKER` by `>= +0.10`.
  - `H-W4A.3` (Delayed Unlock Rediscovery & Causal LP Transplant): `D3` investigation share at least doubles after unlock (`D3_P2 >= 2.0 * D3_P1`), AND swapping `(E_fast, E_slow)` ONLY (holding `age` fixed) between the active learnable frontier and `D2` produces `lp_transplant_delta >= +0.10`.

---

## Suite W4B — Cross-Modal Experiential Commissioning: Vision-Only Prelinguistic Continuum -> Late-Arriving Pure-Text Organ (`M5 Pro`, `n=16`, `125301..125316`)
- **Design:** A native medium develops purely from real `DINOv2` CIFAR-100 photographs (`80` seen classes, ZERO text) learning 4 grounded behavioral consequences. Then a **pure-text organ (`BAAI/bge-small-en-v1.5`, never trained on images)** arrives late and is commissioned SOLELY via `K=80` paired unlabeled `(photo, caption)` anchors (zero property labels).
- **Prospective Hypotheses:**
  - `H-W4B.1` (Zero-Shot Late-Arriving Text Grounding): On `20` strictly unseen concepts presented purely as text (zero images at test time), `txt_ridge_auc >= 0.80` (and `txt_relrep_auc` reported alongside), beating `txt_shuf_auc` and `txt_cold_auc` by `>= +0.25`.
  - `H-W4B.2` (Cross-Modal Epistemic Conflict Detection): On `(Unseen Photo, Text Assertion)` pairs (50% congruent vs 50% false verbal assertion), native cross-modal resonance detects false assertions at `conflict_detect_ridge >= 0.80`, beating `conflict_detect_shuf` by `>= +0.25`.

## Suite W4C — Silent Endogenous 2-Hop Recombination & Imagination-vs-Witnessed Provenance Guardrail (`M5 Pro`, `n=16`, `125401..125416`)
- **Design:** Real CIFAR-100 photographs (`DINOv2`). Phase 1 exposes fragmented 1-hop pairs `(A->B)` and `(B->C)` across 4 chains (never `A->C`). Phase 2 runs unprompted silent propagation (`h0->h1->h2`) where internal co-activation becomes a new internal experience consolidating `W_imag`. Phase 3 evaluates 1-step direct unseen test-photo inference (`A->C`). Phase 4 introduces direct witnessed contradiction (`A->D`) on chains `0, 1` followed by `200` more silent imagination replays.
- **Prospective Hypotheses:**
  - `H-W4C.1` (Silent Recombination on Real Photos): `SILENT_RECOMB_FULL` achieves `p3_2hop_acc >= 0.80`, beating `NO_SILENT_RECOMB`, `SILENT_NO_PLASTICITY`, and `SILENT_NOISE_SHAM` by `>= +0.50`.
  - `H-W4C.2` (Imagination-vs-Witnessed Provenance Guardrail): After 200 post-contradiction silent replays, `SILENT_RECOMB_FULL` retains `p4_witnessed_override_acc >= 0.90` (beating `NO_PROVENANCE_GUARDRAIL` by `>= +0.40`) while keeping `p4_uncontradicted_retain_acc >= 0.80` on chains `2, 3`.

---

## Suite W4D: Cross-Lingual Zero-Shot Grounding of a Prelinguistic Visual Continuum (`M5 Pro`, `n=16`, `125501..125516`)
- **Executable:** `src/so16_w4d_multilingual_experience_precedes_language.py`
- **Scientific Question:** Evidence-driven follow-up to `W4B`. When a prelinguistic visual continuum (`DINOv2` ONLY, zero language) commissions a late-arriving multilingual text organ (`intfloat/multilingual-e5-small`) using **ONLY `K=80` English `(photo, EN phrase)` anchors**, does the resulting native grounding generalize **zero-shot** to 20 strictly unseen concepts presented purely in **four unseen languages** (Spanish, French, German, and Cyrillic Ukrainian — never seen during visual training or commissioning), including cross-lingual visual-verbal conflict detection?
- **Arms & Controls:** `VISION_ONLY_CEILING`, `CROSSMODAL_RIDGE` (EN-commissioned), `CROSSMODAL_RELREP` (coordinate-free Moschella RelRep), `SHUFFLED_ANCHORS` (paired correspondence broken).
- **Prospective Pass Criteria (`n=16`, `125501..125516`):**
  - `H-W4D.1` (Cross-Lingual Zero-Shot Semantic Grounding): Mean unseen-language (`ES/FR/DE/UK`) zero-shot macro-AUROC `>= 0.90` AND `>= +0.35` above `SHUFFLED_ANCHORS`.
  - `H-W4D.2` (Cross-Lingual Conflict Detection): Mean unseen-language (`ES/FR/DE/UK`) visual-verbal mismatch detection AUROC `>= 0.70` AND `>= +0.18` above `SHUFFLED_ANCHORS`.
