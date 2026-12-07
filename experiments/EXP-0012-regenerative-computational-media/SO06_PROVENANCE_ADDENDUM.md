# SO-06 Compact Provenance Addendum

**Generated (UTC):** `2026-12-07T15:18:00Z`  
**Purpose:** Recover and preserve compact provenance from `/tmp/so06_*`, `~/.cache/synaptic-continuum/SO06/`, `~/.cache/huggingface/hub/`, and `so06_remote_runner.py` manifests on `gamian` and `lenobox`, while explicitly disclosing any missing or unverified items (no fabrication, zero model weights or large blobs).

---

## 1. Cloud Spend, Hardware Fleet & Cutoff Authorizations

- **Cloud Spend:** **`$0.00`** (zero cloud rentals; all jobs executed on local/LAN hardware).
- **Hardware Fleet:**
  - `m5_heavy`: Apple M5 Pro (macOS, Metal GPU + CPU).
  - `gamian_cuda`: NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, driver `610.62`, `sm_89`).
  - `lenobox_cpu`: AMD Ryzen 5 PRO 5650GE with Radeon Graphics (`12` threads, `29 GiB` RAM).
- **Cutoff & Extension Authorizations (`~/.cache/synaptic-continuum/SO06/so06-20261207/SO06_DEADLINE.json`):**
  - **Base SO-06 `T0`:** `2026-12-07T08:14:36Z` (`00:14:36 PST`), original heavy cutoff `2026-12-07T16:14:36Z` (`08:14:36 PST`).
  - **Owner Amendment (`03:18:51 PST`):** Extended soft heavy cutoff to `10:00 AM PST` while M5 Pro was temporarily reserved for owner work; base SO-06 stopped ~`05:55 PST` (prior to original cutoff).
  - **210-Minute Extension `T0_ext` (`07:11:23 PST`):** `2026-12-07T15:11:49Z` (`07:11:49 PST`), hard heavy cutoff `2026-12-07T18:41:49Z` (`10:41:49 PST`), closeout cutoff `2026-12-07T18:56:49Z` (`10:56:49 PST`), scope: unified continuous continuum (`CONTINUUM-1` / `CONTINUUM-ALT`) + PI review reconciliation.

---

## 2. CUDA Sanitizer & Parity Logs (`/tmp/so06_cuda_cert/`)

Recovered from `cuda_cert_v1/stdout.log`, `cuda_thought_cert_v1/stdout.log`, and `cuda_init_cert_v1/stdout.log`:

- **`cuda_cert_v1` (`compute-sanitizer --tool memcheck` & `initcheck`):** `0 errors`
  - `certify: PASS`, `parity_1step_max_diff: 0`, `parity_5step_max_diff: 1.63912773e-07`
  - `b4_cross_arm_isolation_diff: 0`, `checkpoint_restore_diff: 0`, `idle_sw_arm0: 0`, `finite_audit_b1: true`, `finite_audit_b4: true`
  - Bench: `N=16384, B=8`: `2260.28 arm_steps/sec`, `152.00 MiB` VRAM; `N=65536, B=8`: `495.94 arm_steps/sec`, `602.00 MiB` VRAM.
- **`cuda_thought_cert_v1` (`memcheck` & `initcheck`):** `0 errors`
  - `certify: PASS`, `parity_1step_pa_a: 0`, `parity_1step_rec_w: 0`, `parity_5step_pa_a: 3.57627869e-07`, `parity_5step_rec_w: 1.3387762e-09`, `finite_audit: true`
- **`cuda_init_cert_v1` (`memcheck` & `initcheck`):** `0 errors`
  - `certify: PASS`, `parity_1step_pa_a: 0`, `parity_1step_rec_w: 0`, `parity_1step_err: 0`, `parity_5step_pa_a: 1.78813934e-07`, `parity_5step_rec_w: 2.32830644e-10`, `finite_audit: true`
- **Scope Caveat:** 1-step/5-step parity and `compute-sanitizer` alone do not establish full Issue #55 long-horizon behavioral equivalence across multi-step training/idle/probe trajectories.

---

## 3. Pretrained Model Hashes, Licenses & Dataset Caches

| Model ID | HF Snapshot SHA (`refs/main`) | License | Local Cache / Usage |
| :--- | :--- | :--- | :--- |
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT (upstream; license file not bundled in local snapshot) | `s3_cache` (384-d CLS, 270 curated task sentences; `dataset_sha256: ab47c6d5ede6af9183516e3a29d4f5e1084896857c80c961d0456fa192c53b86`) |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `apache-2.0` (in snapshot `README.md`) | `s3_cache` (384-d mean pooling, 270 curated sentences) |
| `openai/clip-vit-base-patch32` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | MIT (upstream; license file not bundled in local snapshot) | `s3_vision_cache` (512-d, 270 programmatic 9-role scenes: 162 train / 108 test; `clip_vision_text_latents.npz` sha256 `f7efc9536b3ab9af75776654244468fa26b36b95fee5ee3b886314de00f4fb37`) |
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 (upstream; license file not bundled in local snapshot) | S4 teacher (`MPS`) & S5/S6 verbalizer (`CPU`/`MPS`, `local_files_only=True`) |

---

## 4. S4 Teacher Provenance (`/tmp/so06_s4/teacher_provenance.json`)

- **Model:** `Qwen/Qwen3-0.6B` (`hf_sha: c1899de289a04d12100db370d81485cdf75e47ca`, `device: mps`, `load_sec: 2.919`, `infer_sec: 17.798`).
- **Leakage Control:** `query_budget: 108`, `train_only_verified: true`, `test_items_queried: 0`.
- **Prompt Template:**
  ```text
  You are an industrial safety advisor. Based ONLY on the observation below, choose the single best response option (0, 1, or 2).
  Options:
  0 = C1 (emergency shutoff wheel / evacuate pressure)
  1 = C2 (polarized optical shield filter / block glare or flux)
  2 = C3 (bolted steel containment dome / seal vapor or shockwave)
  Observation: {caption}
  Reply with ONLY a single digit: 0, 1, or 2.
  ```
- **Observed Train Accuracy:** `overall_train_acc: 0.3333` (`domain_0: 1.0` on `36/36`, `domain_1: 0.0` on `0/36`, `domain_2: 0.0` on `0/36`). Confirms the teacher was strongly biased/fallible and that `M2_QWEN3_UNFILTERED` relied on SC contradiction protection rather than a clean oracle teacher.

---

## 5. S5/S6 Qwen Verbalizer Provenance & Seed-List Reconciliation

### W1-E1 (`/tmp/so06_w1_e/w1_e1_qwen.py` -> `runs/so06_w1_holdout/w1_e1_qwen.json`)
- **Seed-List Reconciliation:** `/tmp/so06_w1_e/w1_e1_qwen.py` docstring (line 4) and print header (line 104) say `6001..6004`, whereas line 38 actually executes `for seed in [106001, 106002, 106003, 106004]:`, sampling up to 8 events per `(cond, seed)` covering `gt=0,1,2,3` (32 events per condition).
- **Exact Prompt Template:**
  ```text
  You are a concise industrial telemetry verbalizer. Given ONLY the neural medium's internal readout, output ONE short operational sentence (<=20 words). If Action is EMIT_ALERT, name the predicted outcome class.
  Action: {r['action']}
  Predicted outcome class: {r['pred_outcome'] if r['action']=='EMIT_ALERT' else 'none'}
  Internal outcome cosines [C1, C2, C3, Routine]: {[round(x, 3) for x in r['s']]}
  Drives [alert={r['alert_drive']:.3f}, inspect={r['inspect_drive']:.3f}]
  Utterance:
  ```
  *(Note: Because `Action` and `Predicted outcome class` are explicitly passed in the prompt, `haz_gt_match_rate` measures end-to-end hazard agreement against ground truth rather than independent decoding of raw neural state.)*
- **Sample Outputs (`w1_e1_qwen.json`, first 4 of 12 saved examples):**
  1. `INTACT_MEDIUM`, `seed=106001`, `gt=0`, `EMIT_ALERT`: `det="[ALERT:C3_seal_dome] score=0.324 margin=0.309"`, `qwen="EMIT_ALERT: C3_seal_dome (0.324)"` (wrong prediction)
  2. `INTACT_MEDIUM`, `seed=106001`, `gt=0`, `EMIT_ALERT`: `det="[ALERT:C1_evacuate_valve] score=0.583 margin=0.542"`, `qwen="EMIT_ALERT: C1_evacuate_valve (0.583)"`
  3. `INTACT_MEDIUM`, `seed=106001`, `gt=1`, `EMIT_ALERT`: `det="[ALERT:C2_shield_filter] score=0.797 margin=0.750"`, `qwen="EMIT_ALERT: C2_shield_filter (0.797)"`
  4. `INTACT_MEDIUM`, `seed=106001`, `gt=1`, `EMIT_ALERT`: `det="[ALERT:C2_shield_filter] score=0.484 margin=0.429"`, `qwen="EMIT_ALERT: C2_shield_filter (0.907)"` (numeric hallucination `0.907` vs `0.484`)

### W2-F (`runs/so06_w2_holdout/w2_f_qwen.json` & `/tmp/so06_w2_f/fetched/w2_f_s6_holdout/`)
- **Recovered Provenance:** `lenobox` `run_manifest.json` (`git_commit: 7d46e1f87f8039cbb127272fa5e74fdd67f2f543`, `elapsed_sec: 759.05`, `exit_code: 0`) and `out/s6_v2_readouts.jsonl` (`1152` lines, `sha256: 910da588f02116dd938020f3e01b54561094f03217e6ee6e8924e70b780c1252`).
- **Missing / Disclosed:** `runs/so06_w2_holdout/w2_f_qwen.json` records `seeds: [106101, 106102, 106103, 106104]` and `summary` only (`INTACT_S6_CONTINUUM`: `22/24 = 0.9167` `haz_gt_match_rate`, `8/8 = 1.0` `rout_quiet_rate`; `SHUFFLED_STATE`: `0/24 = 0.0`, `7/8 = 0.875`). The standalone W2-F Qwen adapter script and per-example `examples` array were not persisted in `/tmp/so06_w2_f/` or Git.

---

## 6. Remote Runner Manifests, Telemetry & Missing/Unverified Items

- **Remote Runner Manifests:** `gamian` holds `42` `run_manifest.json` directories under `~/sc_so06/runs/`; `lenobox` holds `23` `run_manifest.json` directories under `~/sc_so06/runs/`.
- **Lease Ledger (`node_utilization_ledger.jsonl`):** `148` events (`78 ACQUIRE`, `70 RELEASE`: `gamian_cuda=36`, `m5_heavy=18`, `lenobox_cpu=16`; `63 exit=0`, `6 exit=1`, `1 exit=2`).
- **Explicitly Disclosed Missing / Unverified Audit Fields in Base Holdouts:**
  - `w1_d1_8k.json`, `w1_d2_16k.json`, `w1_e1_s5.json`: `idle_sw` and `finite_audit` absent (`NOT VERIFIED` in `so06_analyze.py`).
  - `w1_e2_s6.json`, `w2_e_s6_text.json`, `w2_f_s6_cross_session.json`: `finite_audit` absent (`NOT VERIFIED` in `so06_analyze.py`).
  - 9 aggregate-only JSONs (`W1-B1`, `W1-B3`, `W1-E1`, `W1-E2`, `W2-B1`, `W2-B3`, `W2-E`, `W2-F`, `W2-G`): no `per_seed` / `roots` array (per-root dispersion `NOT VERIFIED`).
