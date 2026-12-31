# Campaign 14 — Raw Stdout Logs & Checkpoint Provenance (`archive/c14-initial-research-24f76ea`)

This file preserves the verbatim stdout logs and private-fleet checkpoint checksums recorded during the original Campaign 14 experimental run at archival tag `archive/c14-initial-research-24f76ea` (commit `24f76ea`).

**Provenance & Completeness Notes (PI Closeout Calibration):**
- The original JSON/JSONL files in `docs/campaign14_evidence/` (`biography_child01.jsonl`, `c14_prospective_confirm_n12_gpu0.json`, `c14_boundary_and_fork_gpu0.json`) are preserved **unmodified** from `archive/c14-initial-research-24f76ea`.
- Because all initial Campaign 14 code and evidence were committed in a single PR commit (`24f76ea`), the `n=12` confirmation seeds (`145001..145408`) are **documented disjoint seeds** (distinct from exploratory seeds `141001..141186`), not independently preregistered prior to implementation.
- The original JSON files omitted certain fields (`E1a` `PASSIVE`/`NO_RETRO` post-MSE, per-seed rows, `E4` MSE, Part A / Exp 5b boundary arrays, and M5 ROC tables). The verbatim logs below supply the recorded aggregate outputs and per-seed summary lines (`pre-MSE`, `cos`, `RivCov`, `E3`, `E4`) from `24f76ea`; note that the raw logs do **not** record all per-seed post-return outcome fields.
- After PI review `6568968379`, destructive slot-recycling consolidation was **disabled by default** (`enable_consolidation = false`) and defensive slot/queue guards plus fail-closed `pf.valid` evaluation were added. The logs below reflect the original `24f76ea` execution (where `E4` explicitly enabled `enable_consolidation = true` on its experimental arm).

---

## 1. Reference Individual `CF3-Child-01` (`gpu1` RTX 5060 Ti, `K=4096`, `seed=140401`)

Command:
```bash
/tmp/c13_build/cf_first_childhood --gpu 1 --K 4096 --seed 140401 --silence-sec 150 --out-dir /tmp/c14_child01
```

Verbatim stdout:
```text
=== Campaign 14 Reference Individual: CF3-Child-01 (GPU 1: NVIDIA GeForce RTX 5060 Ti, K=4096, D=64, R=8, seed=140401, sil=150s REAL-TIME) ===
[    0.3s | phys=     0s] Ch01_Meadow_Early        | charts=  1 (emp= 1 gtw= 0 rtw= 0 int=  0 res= 0) q=13 | M=0.0213 R=0.1468 C=0.1105 O=0.1172 | inq=0(u=0.00) cred=(0.65,0.65) fin=1
[    0.4s | phys=     0s] Ch02_Quiet_Clearing      | charts=  2 (emp= 2 gtw= 0 rtw= 0 int=  0 res= 0) q=22 | M=0.0213 R=0.0533 C=0.0013 O=0.1069 | inq=0(u=0.00) cred=(0.65,0.65) fin=1
[    0.5s | phys=     0s] Ch03_Noisy_Canyon        | charts=  3 (emp= 3 gtw= 0 rtw= 0 int=  0 res= 0) q=31 | M=0.0213 R=0.1755 C=0.0013 O=0.1144 | inq=0(u=0.00) cred=(0.65,0.65) fin=1
[    0.9s | phys=     0s] Ch04_Riverbank_PreSil    | charts=  5 (emp= 4 gtw= 1 rtw= 0 int=  0 res= 0) q=48 | M=0.0213 R=0.0148 C=0.0013 O=0.1102 | inq=1(u=0.78) cred=(0.65,0.65) fin=1
[  151.1s | phys=   150s] Ch05_First_Silence       | charts=  7 (emp= 4 gtw= 1 rtw= 0 int=  2 res= 0) q=0 | M=0.0213 R=0.0148 C=0.0013 O=0.1102 | inq=1(u=0.78) cred=(0.65,0.65) fin=1
[  151.3s | phys=   150s] Ch06_MeadowRet_Inquiry   | charts=  8 (emp= 4 gtw= 2 rtw= 0 int=  2 res= 0) q=37 | M=0.0135 R=0.0137 C=0.0013 O=0.1237 | inq=0(u=0.00) cred=(0.70,0.65) fin=1
[  151.5s | phys=   150s] Ch07a_Orchard_Init       | charts= 10 (emp= 5 gtw= 3 rtw= 0 int=  2 res= 0) q=54 | M=0.0135 R=0.0137 C=0.0013 O=0.0096 | inq=1(u=1.19) cred=(0.70,0.65) fin=1
[  151.6s | phys=   150s] Ch07b_Orchard_Reversal   | charts= 10 (emp= 5 gtw= 3 rtw= 0 int=  2 res= 0) q=54 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
[  301.8s | phys=   300s] Ch08_Second_Silence      | charts= 13 (emp= 5 gtw= 3 rtw= 0 int=  5 res= 0) q=0 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
[  452.2s | phys=   450s] Ch9_Expand_Sil           | charts= 17 (emp= 7 gtw= 3 rtw= 0 int=  7 res= 0) q=0 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
[  602.5s | phys=   600s] Ch10_Expand_Sil          | charts= 23 (emp= 9 gtw= 4 rtw= 0 int= 10 res= 0) q=0 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
[  752.9s | phys=   750s] Ch11_Expand_Sil          | charts= 29 (emp=11 gtw= 4 rtw= 0 int= 14 res= 0) q=0 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
[  903.3s | phys=   900s] Ch12_Expand_Sil          | charts= 36 (emp=13 gtw= 5 rtw= 0 int= 18 res= 0) q=0 | M=0.0135 R=0.0137 C=0.0013 O=0.0086 | inq=1(u=0.72) cred=(0.70,0.65) fin=1
=== CF3-Child-01 Childhood Complete | wall=903.5s | ckpt_load=1 | bit_mismatches=0 | max_diff=0.000e+00 ===
```

### Durable Private Fleet Checkpoint SHA-256 Manifest (`x299:/mnt/work/v4_scratch/campaign14/c14_child01/`)
Binary `.cf01` checkpoints are retained in durable private fleet storage (`x299:/mnt/work/v4_scratch/campaign14/c14_child01/`, copied from `/tmp/c14_child01/` with verified identical SHA-256 checksums) rather than committed to git:
- `child01_ch4_pre_silence.cf01`: `43940daedc53123d3e205ffbc1780e7e84e9e3731175068984932f9215657764`
- `child01_ch5_post_silence.cf01`: `26250d6e3337f3103c9d3405866f0afff2d6b5b42543969a69ecb06811426c9b`
- `child01_ch8_midlife.cf01`: `32164ce50642dfae6d03ab248c659fef7481f44f252a117317c2f2134b655378`
- `child01_final.cf01`: `126dec67c981575e683cf574388f860fb6a77ca51dc41d5d75e61f73316f50be`

---

## 2. Disjoint-Seed Evaluation Suite (`gpu0` RTX 3080 Ti, `n=12`, `seed_base=145001`)

Command:
```bash
/tmp/c13_build/cf_childhood_eval --gpu 0 --seeds 12 --seed-base 145001 --out /tmp/c14_prospective_confirm_n12_gpu0.json
```

Verbatim stdout (note: original binary printed `SSM=12544p`; exact parameter count verified as `12,416` in post-review closeout):
```text
=== Campaign 14 Childhood Causal Suite (GPU 0: NVIDIA GeForce RTX 3080 Ti, n=12 seeds, base=145001) ===
  seed=145001 | E1 retro=0 (pre=0.0192 vs NoSil=0.0192, cos=0.117) | E2 RivCov CF=0.0164 GRU=0.0343 SSM=0.0369 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145038 | E1 retro=0 (pre=0.0194 vs NoSil=0.0194, cos=0.100) | E2 RivCov CF=0.0132 GRU=0.0323 SSM=0.0379 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145075 | E1 retro=0 (pre=0.0198 vs NoSil=0.0198, cos=0.035) | E2 RivCov CF=0.0154 GRU=0.0326 SSM=0.0332 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145112 | E1 retro=0 (pre=0.0199 vs NoSil=0.0199, cos=0.001) | E2 RivCov CF=0.0135 GRU=0.0339 SSM=0.0392 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145149 | E1 retro=0 (pre=0.0185 vs NoSil=0.0185, cos=0.414) | E2 RivCov CF=0.0120 GRU=0.0315 SSM=0.0367 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145186 | E1 retro=0 (pre=0.0176 vs NoSil=0.0176, cos=0.539) | E2 RivCov CF=0.0176 GRU=0.0330 SSM=0.0343 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145223 | E1 retro=0 (pre=0.0184 vs NoSil=0.0184, cos=0.132) | E2 RivCov CF=0.0139 GRU=0.0317 SSM=0.0414 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145260 | E1 retro=0 (pre=0.0170 vs NoSil=0.0170, cos=0.176) | E2 RivCov CF=0.0126 GRU=0.0324 SSM=0.0403 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145297 | E1 retro=0 (pre=0.0174 vs NoSil=0.0174, cos=0.136) | E2 RivCov CF=0.0128 GRU=0.0324 SSM=0.0373 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145334 | E1 retro=0 (pre=0.0186 vs NoSil=0.0186, cos=0.230) | E2 RivCov CF=0.0157 GRU=0.0317 SSM=0.0372 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145371 | E1 retro=0 (pre=0.0198 vs NoSil=0.0198, cos=0.092) | E2 RivCov CF=0.0127 GRU=0.0317 SSM=0.0378 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4
  seed=145408 | E1 retro=0 (pre=0.0173 vs NoSil=0.0173, cos=0.063) | E2 RivCov CF=0.0122 GRU=0.0310 SSM=0.0348 | E3 ref=1 act=1 cred(T=0.79,L=0.16) | E4 merges=4

=== Campaign 14 Aggregate Results (n=12 seeds, NVIDIA GeForce RTX 3080 Ti) ===
E1 Retrospective Silence Reinterpretation (Living Valley, damping mismatch=0.03):
  Retro hyp twin spawned (grounded=0): FULL=0/12 | NO_SIL=0/12 | PASSIVE=0/12 | NO_RETRO=0/12 | Confirmed on return=11/12
  Pre-return Meadow MSE (0 new obs!):  FULL=0.01857 | NO_SIL=0.01857 | PASSIVE=0.01857 | NO_RETRO=0.01857
  Post-return Meadow MSE:              FULL=0.01679 | NO_SIL=0.02067 | PASSIVE=0.02093 | NO_RETRO=0.01679
  Meadow lens |cos(q, v_meadow)|:      FULL=0.1696 | NO_SIL=0.0000 | NO_RETRO=0.1696 | False splits Canyon=0 Clearing=0
E1b Pre-Return Retrospective Hypothesis Bifurcation in Pure Silence (0 new obs of A, damping mismatch=0.03):
  Retro hyp twin (grounded=0): FULL=2/12 | NO_RETRO=0/12 | PASSIVE=0/12 | NO_SIL=0/12
  Pre-return A MSE (0 obs!):   FULL=0.01288 | NO_RETRO=0.01366 | PASSIVE=0.01366 | NO_SIL=0.01366 (1.06x vs NO_RETRO)
  Refined |cos(lens_q, v1)|:   FULL=0.3036 vs NO_RETRO=0.1642
E2 Streaming Prospective Prediction vs Matched Recurrent/SSM Baselines (GRU=28928p, SSM=12544p):
  Clearing retention MSE:   CF=0.00126 | OnlineGRU=0.00359 | OnlineSSM=0.00848
  Riverbank prosp MAP MSE:  CF=0.01140 | OnlineGRU=0.02253 | OnlineSSM=0.01802
  Riverbank 2-branch cov:   CF=0.01400 | OnlineGRU=0.03239 | OnlineSSM=0.03723
  Meadow retention cov:     CF=0.01863 | OnlineGRU=0.02336 | OnlineSSM=0.02901
  Orchard reversal prosp:   CF=0.01071 | OnlineGRU=0.01861 | OnlineSSM=0.01572
E3 Native Epistemic Inquiry, Refraining & Fallible-Source Vigilance:
  Refrain on calm/noisy=12/12 | Active on contra=12/12 (align=0.8678) | Unavail stops nag=12/12
  Learned Source Credibility: Truthful(src0)=0.788 vs Misleading(src2)=0.162
E4 Finite-Capacity Redundancy-Sensitive Consolidation (K=8):
  Safe merges=48 | CapExhaust(Cons=0 vs FailClosed=1920) | RareTwinPreserved=12/12 | ContraMSE(Cons=0.00138 vs FC=0.01472)
```

---

## 3. Boundary Mapping, Child-01 Forks & `K=16,384` Profile (`gpu0`)

Command:
```bash
/tmp/c13_build/cf_boundary_and_fork --gpu 0 --child-ckpt /tmp/c14_child01/child01_ch4_pre_silence.cf01 --out /tmp/c14_boundary_and_fork_gpu0.json
```

Verbatim stdout:
```text
=== Campaign 14 Boundary Mapping, Child-01 Forks & K=16384 Profile (GPU 0: NVIDIA GeForce RTX 3080 Ti) ===

[Part A] Bridge & Retrospective Boundary vs Damping Mismatch (n=4 seeds/point):
  mismatch=0.00 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)
  mismatch=0.03 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)
  mismatch=0.06 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)
  mismatch=0.10 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)
  mismatch=0.15 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)
  mismatch=0.25 | bridges=4/4 | retro_spawn=1/4 | pre_MSE FULL=0.01134 vs NO_RETRO=0.01259 (1.11x)

[Part B] Direct Counterfactual Forks from CF3-Child-01 (/tmp/c14_child01/child01_ch4_pre_silence.cf01):
  Child-01 Forks (sil_rounds=854): pre-ret Meadow |cos| SIL=0.004 vs NO_SIL=0.000 | post-ret Meadow MSE: SIL=0.02249 vs NO_SIL=0.02246 vs PASSIVE=0.01350

[Part C] K=16,384 Scale & Latency Profile (Continuum-F v3, N_ANC=32):
  400 obs=440.1 ms (1.10 ms/obs) | 300 endo rounds=324.6 ms (1.08 ms/rnd, 99.99% units skipped) | ckpt save=281.6 ms, load=238.1 ms
```

---

## 4. Exp 5a (2-Hop Transitive Silence) & Exp 5b (Large Spectral Mismatch Boundary) (`gpu0`)

Command:
```bash
/tmp/c13_build/cf_exp5_chain_and_fail --gpu 0
```

Verbatim stdout:
```text
=== Campaign 14 Exp 5a: 2-Hop Transitive Silence Transport (C -> B -> A) (n=6 seeds) ===
  seed=147001 | sil_rnds= 857 inter=3 | A_lw=0.369 A_QA_align=0.481 | A_retro_twin=0
  seed=147054 | sil_rnds= 780 inter=3 | A_lw=0.292 A_QA_align=0.041 | A_retro_twin=0
  seed=147107 | sil_rnds= 889 inter=3 | A_lw=0.292 A_QA_align=0.061 | A_retro_twin=0
  seed=147160 | sil_rnds= 838 inter=3 | A_lw=0.369 A_QA_align=0.428 | A_retro_twin=0
  seed=147213 | sil_rnds= 732 inter=3 | A_lw=0.370 A_QA_align=0.473 | A_retro_twin=0
  seed=147266 | sil_rnds= 829 inter=3 | A_lw=0.292 A_QA_align=0.055 | A_retro_twin=0
  2-Hop Aggregate: QA_subspace_reached=0/6 (mean=0.257, lw=0.331) | A_retro_spawn=0/6

=== Campaign 14 Exp 5b: Large Spectral/Scalar Mismatch Failure Boundary (n=4 seeds/point) ===
  mismatch=0.30 | mean sig_dist2=0.3291 | bridges=0/4
  mismatch=0.45 | mean sig_dist2=0.7135 | bridges=0/4
  mismatch=0.60 | mean sig_dist2=1.2171 | bridges=0/4
  mismatch=0.80 | mean sig_dist2=1.5081 | bridges=0/4
```

---

## 5. Apple M5 Pro Split-Half Retrospective ROC & Noise-Boundary Sweep (`6,000` trials)

Source preserved in [`c13/labs/c14_m5_roc_sweep.cpp`](../../c13/labs/c14_m5_roc_sweep.cpp).

Command (on `m5`, `arm64`):
```bash
clang++ -O3 -std=c++17 c13/labs/c14_m5_roc_sweep.cpp -o /tmp/c14_m5_roc_sweep && /tmp/c14_m5_roc_sweep
```

Verbatim stdout:
```text
=== M5 Pro Split-Half Subspace-Shrunk Retrospective ROC & Boundary Sweep (500 trials/cell) ===
  N_ANC=16 nuis=0.14 (norm=1.12) | TP=500/500 (100.0%, cos=0.968) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=16 nuis=0.22 (norm=1.76) | TP=500/500 (100.0%, cos=0.925) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=16 nuis=0.32 (norm=2.56) | TP=490/500 ( 98.0%, cos=0.854) | TV_FP=14/500 ( 2.8%) | FLAT_FP=0/500
  N_ANC=24 nuis=0.14 (norm=1.12) | TP=500/500 (100.0%, cos=0.977) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=24 nuis=0.22 (norm=1.76) | TP=500/500 (100.0%, cos=0.947) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=24 nuis=0.32 (norm=2.56) | TP=500/500 (100.0%, cos=0.889) | TV_FP= 8/500 ( 1.6%) | FLAT_FP=0/500
  N_ANC=32 nuis=0.14 (norm=1.12) | TP=500/500 (100.0%, cos=0.983) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=32 nuis=0.22 (norm=1.76) | TP=500/500 (100.0%, cos=0.959) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=32 nuis=0.32 (norm=2.56) | TP=500/500 (100.0%, cos=0.910) | TV_FP= 1/500 ( 0.2%) | FLAT_FP=0/500
  N_ANC=48 nuis=0.14 (norm=1.12) | TP=500/500 (100.0%, cos=0.989) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=48 nuis=0.22 (norm=1.76) | TP=500/500 (100.0%, cos=0.972) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
  N_ANC=48 nuis=0.32 (norm=2.56) | TP=500/500 (100.0%, cos=0.938) | TV_FP= 0/500 ( 0.0%) | FLAT_FP=0/500
```

---

## 6. Post-Review Hardened Closeout GPU Integrity Verification (`gpu1` RTX 5060 Ti, Owner-Authorized)

Executed under `rlease` on the final hardened closeout source (`enable_consolidation = false` default, protected-slot/queue/twin-ref defensive guards, fail-closed JSON `null` + nonzero exit in `cf_childhood_eval.cpp`, and corrected labels):

```text
=== Campaign 14 Continuum-F v3 Integrity Regression Suite (GPU 1) ===
  [PASS] T1a: queue bitmap & uniqueness invariants hold
  [PASS] T1b: consecutive observe() forms union (does NOT overwrite pending q_curr)
  [PASS] T1c: interleaved step_endogenous() + observe() preserves exact queue invariant
  [PASS] T2a: fail-closed capacity_exhausted_events incremented when full
  [PASS] T2b: zero self-aliasing, valid refs, all float buffers finite
  [PASS] T3a: mid-queue checkpoint has live pending work (q_curr_len > 0)
  [PASS] T3b: CF01 v3 checkpoint save succeeds
  [PASS] T3c: separate OS process cold-restart resumed and exited 0
  [PASS] T3d: load child final snapshot for full v3 buffer byte diff
  [PASS] T3e: separate-OS-process mid-queue continuation == 0 byte mismatches across ALL v3 buffers
  [PASS] T4a: rejects checkpoint with mismatched MediumConfig
  [PASS] T4b: rejects truncated checkpoint
  [PASS] T4c: rejects checkpoint with trailing bytes
  [PASS] T5a: deterministic fixture has mature compatible charts + selected FREE neighbor already in q_curr
  [PASS] T5b: overlapping queued FREE slot published as INTERTWINER with exact endpoints & source nbr9
  [PASS] T5c: published bridge is pending in next q_curr with exact queue invariants
  [PASS] T5d: spawn_claimed, dirty, and q_next_len scratch cleanly cleared after publication
  [PASS] T5e: save checkpoint immediately after staged-spawn publication
  [PASS] T5f: reload post-spawn checkpoint
  [PASS] T5g: post-spawn continuation matches uninterrupted run with 0 byte mismatches
  [PASS] T6a: early nuisance-masked domain A remains single chart (no premature split)
    [T6 diag] A(k=0): lw=0.720 anc=720 twin=126 inter=2 q_cos=0.911 opt_cos=0.911 s_bi=0.00 gap=0.000 trig=0
  [PASS] T6b: closed silence spawns retrospective hypothesis twin with grounded==0 provenance
  [PASS] T6c: post-retro-spawn queue invariants and full-buffer finiteness hold
  [PASS] T7a: native inquiry emitted purely from committed state
  [PASS] T7b: RESP_UNAVAILABLE preserves doubt while raising refractory (stops nagging)
  [PASS] T7c: CF01 v3 checkpoint save succeeds
  [PASS] T7d: CF01 v3 checkpoint load succeeds
  [PASS] T7e: CF01 v3 full-state checkpoint has 0 byte mismatches
=== Integrity Regression Result: 28 PASS, 0 FAIL ===
```
