# EXP-0012 SO-07 — Prospective Holdout Specification: Track 3 (Asynchronous Multimodal Sensory Integration) & Track 4 (Dynamical Inheritance)

- **Campaign:** `EXP-0012 SO-07` (`so07-20261207`)
- **Charter:** [`olostan/SynapticContinuum#58`](https://github.com/olostan/SynapticContinuum/issues/58) (§4B & §4E)
- **Frozen Base SHA:** `6591541472bd5110da6a97c9283ba452f7cc7c98`
- **Discovery Roots (completed, never reused in holdout):** `17001..17004` (`n=4`)
- **Sealed Holdout Roots (untouched prior to freeze commit):** `107001..107008` (`n=8`)
- **Execution Node:** `m5_heavy` (via `so07_lease.py run --prefer m5_heavy --worker multimodal-traj`)

---

## 1. Frozen Source & Cache Inventory

| Artifact | SHA-256 |
|---|---|
| `src/so07_multimodal_extract.py` | `6273d858bf5780bebcacd0d299c9e5986ccc9e0da8bd889f2e56bc3947158e30` |
| `src/so07_multimodal_continuum.cpp` | `91c663cab703660710a5aa08c871e8a47e026000bdd1593b8b882fa83479f4b2` |
| `src/so07_dynamical_inherit_extract.py` | `b23042d01933494d04488763b0a669f7102a57ce2a70e9b2c6df457bdf5d46ba` |
| `src/so07_dynamical_inherit.cpp` | `4ebea3f9a6d156a97850ceb9f4270f47585a25d2582462bad9295602c8506546` |

- Multimodal Cache (`~/.cache/synaptic-continuum/SO07/multimodal_cache/`):
  - Vision: `openai/clip-vit-base-patch32` ZCA (`512-d`, test 1-NN `1.000`, gap `0.3166`).
  - Text (unaligned): `BAAI/bge-small-en-v1.5` ZCA (`384-d`, test 1-NN `0.6759`, gap `0.1387`).
  - Text (aligned baseline): `CLIP-text` ZCA (`512-d`, test 1-NN `1.000`, gap `0.4717`).
  - Acoustic non-speech: 9 physical classes × 30 exemplars (18 train / 12 disjoint test regimes, `16 kHz` `0.8 s`, `64-d × 16` log-mel frames + train-only ZCA; `audio_mean_zca` test 1-NN `1.000`, gap `0.6957`).
- Trajectory Cache (`~/.cache/synaptic-continuum/SO07/traj_cache/`):
  - `Qwen/Qwen3-0.6B` layer `14/28` (`d=1024`), `18` coherent sequences (`12` education, `6` novel held-out families), `8` token-time steps each.

---

## 2. Anti-Leak & Baseline Fairness Guarantees

1. **Separate Modality Ports:** `port_vis` (`512-d`), `port_aud` (`64-d` temporal frames), and `port_txt` (`384-d` or `512-d`) are initialized independently and adapted strictly unsupervised on `is_train == 1` single-modality inputs. Zero shared embedding space; all cross-modal associations are learned by `L_assoc` across jittered `[1..4]`-tick asynchronous gaps.
2. **Zero `A->C` Shortcut in Linear Baseline:** `STATIC_CONCAT_LINEAR` learns 1-hop `W_ab: Vision(A) -> Audio_mean(B)` and 1-hop `W_bc: Audio_mean(B) -> Target(C)` on the exact same 1-hop pairs, and composes `W_bc * (W_ab * Vision(A))` for `vis_only`.
3. **Held-Out Exemplars:** All evaluation probes (`vis_only`, `aud_only` [Vision dropout], `joint`, `conflict_consist`) use strictly unseen `is_train == 0` exemplars.
4. **Teacher Withdrawal (Track 4):** Teacher vectors and RKD descriptors are 100% withdrawn before few-shot (`3`-exposure) learning and evaluation on the `6` novel relation families.
5. **Fail-Closed JSON Contract:** Every suite emits `per_seed` (`107001..107008`), `idle_sw`, `finite_audit` (checked every step), `commit_sha`, and `wall_s` for `so07_analyze.py`.

---

## 3. Sealed Holdout Suites & Predeclared Decision Criteria (`n=8`, `107001..107008`)

### Suite MM-1: Unaligned High-SNR Cross-Modal (`Vision(A) -> Audio(B) -> Vision(C)`, `BC -> AB`)
- **Command:** `./build/exp0012_so07_multimodal --mode mm1_high_snr --roots 107001,107002,107003,107004,107005,107006,107007,107008 --out-json runs/so07_holdout/so07_mm1_high_snr.json`
- **Arms:** `C1_TORUS_INTACT`, `ALT_SPARSE_INTACT`, `NO_IDLE_MATCHED`, `SHAM_IDLE`, `FREEZE_PLAST_SILENT`, `STATIC_CONCAT_LINEAR`.
- **Predeclared Claims & Falsifiers:**
  - `C1_TORUS_INTACT` learns asynchronous unaligned `Audio(B)->Vision(C)` (`aud_only_acc > FREEZE_PLAST_SILENT` and `> 0.333` chance).
  - Test whether `C1_TORUS_INTACT` outperforms `ALT_SPARSE_INTACT` on 2-hop `vis_only_acc` (`BC->AB`), while honestly reporting `STATIC_CONCAT_LINEAR` (`~1.000`).

### Suite MM-2: Text-Encoder SNR Dissociation (`bge-small` vs `CLIP-text`)
- **Command:** `./build/exp0012_so07_multimodal --mode vision_audio_text --roots 107001,107002,107003,107004,107005,107006,107007,107008 --out-json runs/so07_holdout/so07_mm2_text_snr.json`
- **Arms:** `INTACT` (`bge-small` 384-d), `ALIGNED_CLIP_TEXT_BASELINE` (`CLIP-text` 512-d), `NO_IDLE_MATCHED`, `SHAM_IDLE`, `FREEZE_PLAST_SILENT`, `STATIC_CONCAT_LINEAR`.
- **Predeclared Claims & Falsifiers:**
  - Confirm `ALIGNED_CLIP_TEXT_BASELINE` `aud_only_acc > INTACT` (`bge-small`), isolating the `bge-small` SNR bottleneck (`gap=0.1387` vs `0.4717`) in unsupervised k-WTA `port_txt`.

### Suite TRAJ-1: Dynamical Inheritance ("Shape of Thought")
- **Command:** `./build/exp0012_so07_traj --roots 107001,107002,107003,107004,107005,107006,107007,107008 --out-json runs/so07_holdout/so07_traj_inherit.json`
- **Arms:** `ORDERED_TEACHER_TRAJ`, `SHUFFLED_TEACHER_TRAJ`, `STATIC_GEOM`, `SC_INNATE_SELF_STAB`, `MATCHED_RANDOM`.
- **Predeclared Null Falsifier:** Discovery showed `ORDERED_TEACHER_TRAJ` (`0.1250`) <= `SHUFFLED_TEACHER_TRAJ` (`0.2500`) and `SC_INNATE_SELF_STAB` (`0.1250`). Sealed holdout confirms or refutes this clean negative result without post-hoc tuning.
