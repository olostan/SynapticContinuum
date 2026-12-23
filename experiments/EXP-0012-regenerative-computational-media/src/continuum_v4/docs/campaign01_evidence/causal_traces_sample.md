# Phase 4a (`c01_long_cuda1`) Causal Trajectory & Organ Trace Excerpt

Generated read-only by `obs-e` from `/mnt/work/v4_scratch/campaign01/runs/c01_long_cuda1/` and `/mnt/work/v4_scratch/campaign01/logs/phase4a/organ_long_diag.jsonl`.

## Run & Observatory Summary
- **Duration / Lifetime:** `lifetime_ms=2099837` (~35m), `tick=53503`, `backend=cuda`, `device=NVIDIA GeForce RTX 3060`, `finite_ok=True`
- **Scale & learning:** `obs=300806`, `comm=145449`, `eval=410934`, `cold_recalls=108178`, `slab_demotions=97`, `dormant_revivals=405`, `a3_bridges=16384`, `d1_entries=1228`, `fm_pred_err=0.00899888`
- **Safety:** `leaked_rejected=0`, `nonfinite_rejects=0`, `silence_obs_ingested=0`, `organ dispatches in silence [602s..778s]=0`
- **Law ramp & M6:** `rev=3`, `state=rolled_back`, `rollbacks=1`, `ramp_batches=28`, `ramp_items=1820`, `m6_batches=2745`, `m6_items=164522`
- **Microscope corpus (`n=66`):** `roles={'OBSERVED_REPORT': 32, 'IMAGINED': 34}`, `in_silence={False: 63, True: 3}`, `capture_status={'complete': 66}`, `has_alt=11`, `history_truncated=1`, `history_vectors_dropped=0`, `specific_evidence_present=0/66`, `narrow_margin(<0.015)=12/66`
- **Organ events (`n=737`):** `phases={'wait': 1, 'dispatch': 148, 'response': 148, 'refusal': 11, 'resume': 137, 'feedback': 274, 'error': 18}`, `statuses={'OK': 275, 'PENDING': 148, 'REFUSED': 20, 'QUEUED': 137, 'BUSY': 18, 'APPLIED': 137, 'ERROR_UNKNOWN': 2}`

## Honest Interpretation Limits
- **Not literal thoughts (`literal_thought=false`):** Top-3 anchor labels are *approximate external nearest-neighbor hypotheses* in the verified EG2 embedding space (`mlx-community/embeddinggemma-2-8bit@7505ef2f`), not decoded native symbolic thoughts.
- **Per-occurrence evidence gap:** `specific_evidence` is `null` on all 66/66 retained microscope samples in this run (only run-global error is available when unlinked; never conflated).
- **Language approximation vs native state:** `context_slots` are selected inputs, distinct from `material_parents`. Truncated histories (`history_truncated=true`) indicate older steps outside the bounded `kMaxHistory=8` capture window.
- **Narrow margins:** 256D cosine ties / margins `< 0.015` indicate genuine semantic ambiguity across competing anchor scenes.

## 6 Diverse Traced Causal Chains

### Trace 1: Clean OBSERVED_REPORT anchor — `ActId=1:17` (`TrajId=1:18`)
- **Metadata:** `t=0ms`, `role=OBSERVED_REPORT`, `in_silence=False`, `profile=0:0`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=1`, `has_alt=False`, `capture=complete`
- **M6 modulation (`mod_m`):** `[0.000, 0.000, 0.000, 0.000, 0.000, 0.000]` (rev `0`)
- **Material parents (0):** none
- **Context slots (0, NOT guaranteed material contributors):** routes=`{}`
- **Ordered own/ancestor history (oldest → newest, 1 steps):**
  - step 0: `1:17` role=`OBSERVED_REPORT` t=`0ms` (start) rel=`1` [vec]
- **Explicit gaps / limits:** `specific_evidence=null` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.0828`):**
  - #1: cos=`1.0000` cat=`object_variants_rest` lang=`en` — "A wooden toy car rests motionless on a flat workbench."
  - #2: cos=`0.9172` cat=`motion_order_delay` lang=`en` — "After a brief pause, the wooden toy car starts rolling down the ramp."
  - #3: cos=`0.9149` cat=`multi_role_relations` lang=`en` — "A wooden wedge leans snugly against the rear wheel of the toy car."

### Trace 2: Early IMAGINED continuation — `ActId=1:163` (`TrajId=1:135`)
- **Metadata:** `t=303ms`, `role=IMAGINED`, `in_silence=False`, `profile=1:4`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=29`, `has_alt=False`, `capture=complete`
- **M6 modulation (`mod_m`):** `[0.000, 0.005, 0.012, 0.015, 0.012, 0.010]` (rev `3`)
- **Material parents (6):** `1:17` (primary), `1:133` (extra), `1:130` (extra), `1:17` (p1_contributor), `1:133` (p1_contributor), `1:130` (p1_contributor)
- **Context slots (6, NOT guaranteed material contributors):** routes=`{'OWN': 2, 'OLDER_ANCHOR': 1, 'A1_PRIMED': 1, 'GROUP': 2}`
- **Ordered own/ancestor history (oldest → newest, 3 steps):**
  - step 0: `1:17` role=`OBSERVED_REPORT` t=`302ms` (start) rel=`1` [vec]
  - step 1: `1:133` role=`OBSERVED_REPORT` t=`281ms` (Δ-21ms) rel=`28` [vec]
  - step 2: `1:163` role=`IMAGINED` t=`303ms` (Δ22ms) rel=`29` [vec]
- **Explicit gaps / limits:** `specific_evidence=null` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.1350`):**
  - #1: cos=`0.7202` cat=`support_states` lang=`en` — "A flexible foam bridge compresses unevenly when the toy car rolls over it."
  - #2: cos=`0.5853` cat=`solid_vs_fragile_support` lang=`en` — "A fragile balsa bridge sags sharply beneath the heavy rolling sphere."
  - #3: cos=`0.5692` cat=`solid_vs_fragile_support` lang=`en` — "A narrow foam strip buckles sideways when the cube is placed on top of it."

### Trace 3: Competing alternative + ambiguous anchor — `ActId=1:444865` (`TrajId=1:443057`)
- **Metadata:** `t=307347ms`, `role=IMAGINED`, `in_silence=False`, `profile=1:351129`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=48003`, `has_alt=True`, `capture=complete`
- **M6 modulation (`mod_m`):** `[-0.020, 0.108, 0.037, 0.126, 0.009, 0.234]` (rev `848`)
- **Material parents (8):** `1:443551` (primary), `1:443915` (extra), `1:420687` (extra), `1:443017` (extra), `1:443551` (p1_contributor), `1:443915` (p1_contributor), `1:420687` (p1_contributor), `1:443017` (p1_contributor)
- **Context slots (8, NOT guaranteed material contributors):** routes=`{'OWN': 3, 'A1_PRIMED': 1, 'A3_BRIDGE': 1, 'ANN': 2, 'COLD_SUMMARY': 1}`
- **Ordered own/ancestor history (oldest → newest, 4 steps):**
  - step 0: `1:443056` role=`OBSERVED_REPORT` t=`302863ms` (start) rel=`47510` [vec]
  - step 1: `1:443060` role=`OBSERVED_REPORT` t=`302863ms` (Δ0ms) rel=`47512` [vec]
  - step 2: `1:443551` role=`OBSERVED_REPORT` t=`303863ms` (Δ1000ms) rel=`47643` [vec]
  - step 3: `1:444865` role=`IMAGINED` t=`307347ms` (Δ3484ms) rel=`48003` [vec]
- **Explicit gaps / limits:** `specific_evidence=null`, `narrow_margin=0.0092<0.015 (ambiguous)` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.0092`):**
  - #1: cos=`0.8994` cat=`action_consequences_rich` lang=`en` — "Waiting passively lets the flexing cardboard finally buckle beneath the steel cube."
  - #2: cos=`0.8902` cat=`action_consequences_rich` lang=`en` — "After being pushed gently, the heavy crate slides barely an inch and stops."
  - #3: cos=`0.8309` cat=`regime_low_gravity` lang=`en` — "In reduced gravity, the fragile cardboard strip easily supports the heavy block."

### Trace 4: Truncated deep trajectory — `ActId=1:612316` (`TrajId=1:606353`)
- **Metadata:** `t=688194ms`, `role=IMAGINED`, `in_silence=True`, `profile=1:4`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=94048`, `has_alt=True`, `capture=complete`
- **M6 modulation (`mod_m`):** `[-0.000, 0.000, 0.000, 0.000, 0.000, 0.000]` (rev `1093`)
- **Material parents (8):** `1:611003` (primary), `1:610864` (extra), `1:610866` (extra), `1:609951` (extra), `1:611003` (p1_contributor), `1:610864` (p1_contributor), `1:610866` (p1_contributor), `1:609951` (p1_contributor)
- **Context slots (8, NOT guaranteed material contributors):** routes=`{'OWN': 4, 'OLDER_ANCHOR': 1, 'ANN': 2, 'COLD_SUMMARY': 1}`
- **Ordered own/ancestor history (oldest → newest, 8 steps):**
  - step 0: `1:609388` role=`IMAGINED` t=`657529ms` (start) rel=`94048` [vec]
  - step 1: `1:609665` role=`IMAGINED` t=`659945ms` (Δ2416ms) rel=`94048` [vec]
  - step 2: `1:609951` role=`IMAGINED` t=`663530ms` (Δ3585ms) rel=`94048` [vec]
  - step 3: `1:610231` role=`IMAGINED` t=`665925ms` (Δ2395ms) rel=`94048` [vec]
  - step 4: `1:610489` role=`IMAGINED` t=`668314ms` (Δ2389ms) rel=`94048` [vec]
  - step 5: `1:610746` role=`IMAGINED` t=`670708ms` (Δ2394ms) rel=`94048` [vec]
  - step 6: `1:611003` role=`IMAGINED` t=`673092ms` (Δ2384ms) rel=`94048` [vec]
  - step 7: `1:612316` role=`IMAGINED` t=`688194ms` (Δ15102ms) rel=`94048` [vec]
- **Explicit gaps / limits:** `history_truncated=true`, `specific_evidence=null`, `narrow_margin=0.0067<0.015 (ambiguous)` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.0067`):**
  - #1: cos=`0.1516` cat=`fragile_vs_soft_landing` lang=`en` — "A porcelain plate slips off the counter and smashes into fragments below."
  - #2: cos=`0.1449` cat=`action_consequences_rich` lang=`en` — "Removing the barrier allows the rolling ring to continue smoothly off the track."
  - #3: cos=`0.1440` cat=`regime_high_friction_and_reverse` lang=`en` — "The rolling marble loses speed immediately on the rough mat and never reaches the edge."

### Trace 5: Sensory silence endogenous continuation — `ActId=1:605966` (`TrajId=1:605939`)
- **Metadata:** `t=627532ms`, `role=IMAGINED`, `in_silence=True`, `profile=1:4`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=94048`, `has_alt=False`, `capture=complete`
- **M6 modulation (`mod_m`):** `[-0.000, 0.000, 0.000, 0.000, 0.000, 0.000]` (rev `1053`)
- **Material parents (8):** `1:605866` (primary), `1:605649` (extra), `1:605643` (extra), `1:599768` (extra), `1:605866` (p1_contributor), `1:605649` (p1_contributor), `1:605643` (p1_contributor), `1:599768` (p1_contributor)
- **Context slots (4, NOT guaranteed material contributors):** routes=`{'OLDER_ANCHOR': 1, 'ANN': 2, 'COLD_SUMMARY': 1}`
- **Ordered own/ancestor history (oldest → newest, 1 steps):**
  - step 0: `1:605966` role=`IMAGINED` t=`627532ms` (start) rel=`94048` [vec]
- **Explicit gaps / limits:** `specific_evidence=null`, `narrow_margin=0.0045<0.015 (ambiguous)` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.0045`):**
  - #1: cos=`0.4714` cat=`regime_high_friction_and_reverse` lang=`en` — "The unsupported blue ball falls upward cleanly away from the flat tabletop."
  - #2: cos=`0.4669` cat=`action_consequences_rich` lang=`en` — "After being pushed lightly, the smooth marble accelerates across the entire table."
  - #3: cos=`0.4643` cat=`ball_falling` lang=`en` — "The rolling ball crosses the table edge and falls downward toward the floor."

### Trace 6: Sensory silence branching / high-ambiguity (or late-run revival) — `ActId=1:619073` (`TrajId=1:618369`)
- **Metadata:** `t=748826ms`, `role=IMAGINED`, `in_silence=True`, `profile=1:4`, `law=P2b_T1_C2_A3_H1b_D1_idx-on`, `max_public_release_seq=94048`, `has_alt=False`, `capture=complete`
- **M6 modulation (`mod_m`):** `[0.000, 0.000, 0.000, 0.000, 0.000, 0.000]` (rev `1143`)
- **Material parents (8):** `1:618815` (primary), `1:618742` (extra), `1:618740` (extra), `1:615944` (extra), `1:618815` (p1_contributor), `1:618742` (p1_contributor), `1:618740` (p1_contributor), `1:615944` (p1_contributor)
- **Context slots (6, NOT guaranteed material contributors):** routes=`{'OWN': 2, 'OLDER_ANCHOR': 1, 'ANN': 2, 'COLD_SUMMARY': 1}`
- **Ordered own/ancestor history (oldest → newest, 3 steps):**
  - step 0: `1:618539` role=`IMAGINED` t=`744032ms` (start) rel=`94048` [vec]
  - step 1: `1:618815` role=`IMAGINED` t=`746432ms` (Δ2400ms) rel=`94048` [vec]
  - step 2: `1:619073` role=`IMAGINED` t=`748826ms` (Δ2394ms) rel=`94048` [vec]
- **Explicit gaps / limits:** `specific_evidence=null`, `narrow_margin=0.0016<0.015 (ambiguous)` | `literal_thought=false`
- **Top-3 approximate EG2 anchors (margin `0.0016`):**
  - #1: cos=`0.0949` cat=`action_consequences_rich` lang=`en` — "Removing the barrier allows the rolling ring to continue smoothly off the track."
  - #2: cos=`0.0934` cat=`fragile_vs_soft_landing` lang=`en` — "A porcelain plate slips off the counter and smashes into fragments below."
  - #3: cos=`0.0925` cat=`ball_falling` lang=`en` — "The rolling ball crosses the table edge and falls downward toward the floor."

## Full Organ Inquiry Chain (`dispatch -> response -> resume -> feedback`)
- **Intent ID:** `1:42088` (5 lifecycle events)
  - `ev:5` t=`3805ms` phase=`dispatch` status=`PENDING` reason=`g_internal` traj=`1:41626` src_act=`1:41808` group=`None` result_acts=`[]` latency=`Nonems`
  - `ev:13` t=`6931ms` phase=`response` status=`OK` reason=`None` traj=`None` src_act=`None` group=`None` result_acts=`[]` latency=`3130.28ms`
  - `ev:14` t=`6931ms` phase=`resume` status=`OK` reason=`committed_and_resumed` traj=`1:41626` src_act=`1:41808` group=`1:70938` result_acts=`['1:70937', '1:70939', '1:70940', '1:70941']` latency=`3130.28ms`
  - `ev:15` t=`6931ms` phase=`feedback` status=`QUEUED` reason=`context_cue_feedback` traj=`1:41626` src_act=`1:70937` group=`None` result_acts=`[]` latency=`Nonems`
  - `ev:23` t=`10181ms` phase=`feedback` status=`APPLIED` reason=`applied_weak_salience` traj=`None` src_act=`1:70937` group=`None` result_acts=`[]` latency=`Nonems`

### Server-side `organ_long_diag.jsonl` Summary (`n=147`)
- `STATUS_OK` (int code `0`): `137/147`; non-OK: `{'insufficient_corpus_relevance': 8, 'model_unknown': 2}`


## PI-Closure Live Gap & Refusal Counters (`80cf608`)
- `specific_evidence_status` across all 7 R1+R2 runs (`n=114`): `unavailable_at_capture: 114/114` (`linked: 0`; commitments resolve asynchronously after emission at capture time; zero fabricated links).
- `r2_organ_on` client `organ_events.jsonl` refusal reasons: `{'insufficient_corpus_relevance': 8}` (0 nulls).
- `r2_organ_sham` client `organ_events.jsonl` refusal reasons: `{'insufficient_corpus_relevance': 10, 'model_unknown': 2, 'sham_control_no_update': 30}` (0 nulls).
