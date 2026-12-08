# EXP-0012 SO-10 — Exact-Freeze & Result-Snapshot Clean-Checkout Reproduction Guide (Epochs 1–59)

- **Provenance Split (Critical Distinction):**
  - **Epochs 1–6 (`bb3c44f..eca8ace`):** Genuine **pre-run prospective freezes** (separate pre-run freeze commit followed by separate sealed result commit; `27` holdout/checkpoint JSONs + `3` E4/E5 discovery JSONs).
  - **Epochs 7–59 (`6b6ad68..474a16a`):** Reproducible historical **result snapshots** / fresh-root exploratory evaluations with **unverified prospective pre-run freeze** (`53` holdout JSONs). Each E7–E59 commit contains both source and output JSON with no separate pre-run freeze log/hash committed (irrecoverable pre-run history).
  - **Total Committed Sealed JSONs:** **83** under `runs/so10_epoch_*` (`27` E1–E6 holdout/ckpt + `3` E4–E5 discovery + `53` E7–E59 holdout).
  - **Smoke vs. Sealed Seeds:** E1–E6 discovery used `19801..19899`; E7–E59 smoke runs used `21<EE>01..21<EE>04` (e.g., `214101..214104`), NOT `19801..19899`. Sealed evaluation roots are `110001..110616` (E1–E6) and `110701..115916` (E7–E59).
- **Build Flags Distinction:**
  - `Makefile` (E1–E6) uses `c++ -std=c++20 -O3 -mcpu=native -fno-fast-math -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -pthread`.
  - E7–E59 standalone builds actually used `-O3 -std=c++17 -Wall -Wextra -Werror` (plus `-fopenmp` or `-pthread` where noted in each `.cpp` header), rather than the suggested `-std=c++20` clean-checkout command below. Note that `clang++` with `-Werror` flags an unused variable in `so10_e41_inner_life_silence.cpp` (compiled cleanly on `g++ 15.2.0` on Lenobox).
- **Exact Parity vs. Cross-Stdlib Statistical Parity:** Within the same C++ standard library (`libc++` on macOS ARM64 or `libstdc++` on Linux x86_64), runs are **bitwise deterministic** per root seed. Across macOS (`libc++`) vs. Linux (`libstdc++`), `std::normal_distribution` stream consumption differs, yielding independent statistical-parity realizations with **no guarantee of identical bytes across devices or stdlibs**.
- **Exact Historical Checkouts:** Always export the **exact commit SHA** for each epoch into an isolated `/tmp/sc_so10_repro_e<N>` directory (never `HEAD` unless reproducing Epoch 59, and never overwrite `runs/`).

---

## 1. Pinned Multimodal Datasets, Extraction Commands & Cache Caveats

All vision-language experiments use `openai/clip-vit-base-patch32` pinned at commit **`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`**.
- **Python Environment & Dependencies:** Python 3.11+, `numpy`, `torch`, `torchvision`, `transformers`, `certifi` (set `export SSL_CERT_FILE=$(python3 -c 'import certifi; print(certifi.where())')` if SSL verification fails on macOS/restricted environments).
- **Historical B2 YAML Caveat:** `configs/datasets/ds_so10_epoch2_clip_async.yaml:19` still references an unsupported `--revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` flag (documented here as a historical caveat without mutating the frozen YAML).
- **Cached Transfer vs. Regeneration:** Copying the `.bin` files from an existing cache guarantees identical binary inputs; re-running extraction scripts on a different device/PyTorch backend may not produce identical bytes due to floating-point/kernel differences.
- **Hardcoded `$HOME/.cache/synaptic-continuum/so10_e6_pix` Caveat:** `so10_e40_dual_stream_sc_v4.cpp:2393` (as well as `so10_e18`, `so10_e26`, `so10_e34`, `so10_e37`, `so10_e44`, which do **not** accept `--data-dir`, and the default fallback in `so10_e9`, `e11`, `e17`, `e19`, `e24`, `e39`, `e42`, `e48`, `e50`, `e55`) read `$HOME/.cache/synaptic-continuum/so10_e6_pix`. To run in isolation without mutating your real `$HOME`, set `HOME=/tmp/sc_repro_home` and place or extract `so10_e6_pix` under `/tmp/sc_repro_home/.cache/synaptic-continuum/so10_e6_pix`.

1. **CIFAR-10 `64x64` Pixel-Composed CLIP (used in E6, E9, E11, E17, E18, E19, E24, E26, E34, E37, E39, E40, E42, E44, E48, E50, E55):**
   ```bash
   python3 src/so10_e4_pixel_clip_extract.py --seed 10401 \
     --out-dir "$HOME/.cache/synaptic-continuum/so10_e6_pix" \
     --cifar-root "$HOME/.cache/synaptic-continuum/cifar10"
   ```
   - `pixel_single_zca.bin`: `40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb`
   - `pixel_comp_zca.bin`: `68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e`
   - `pixel_text_zca.bin`: `7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6`
2. **CIFAR-10 Random-Quadrant Glimpse CLIP (used in E27; default `--seed 12701`):**
   ```bash
   python3 src/so10_e27_glimpse_clip_extract.py --seed 12701 \
     --out-dir "$HOME/.cache/synaptic-continuum/so10_e27_glimpse" \
     --cifar-root "$HOME/.cache/synaptic-continuum/cifar10"
   ```
   - `glimpse_single_zca.bin`: `10cb0641cda808d84d2dedbfafba7688c6640d596e10239ce5ceb65d18848ea4`
   - `glimpse_comp_zca.bin`: `4d0b8badba99007ddaa6c41d401bac8295af55d38db6b742a460062ffedf96b1`
   - `glimpse_text_zca.bin`: `7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6`
3. **CIFAR-100 20-Superclass OOD Pixel-Composed CLIP (used in E35, E58; default `--seed 13501`):**
   ```bash
   python3 src/so10_e35_cifar100_clip_extract.py --seed 13501 \
     --out-dir "$HOME/.cache/synaptic-continuum/so10_e35_cifar100" \
     --cifar-root "$HOME/.cache/synaptic-continuum/cifar100"
   ```
   - `pixel_single_zca.bin`: `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`
   - `pixel_comp_zca.bin`: `a4aebd99f13fa695644b05a05151a9211ffec689707478abf6789db3d517a800`
   - `pixel_text_zca.bin`: `99e307c7834fa67f3b197d84ba19705ac7ca4a43c91e90ac544ae43f739a8dbd`

---

## 2. Clean-Checkout Pattern

```bash
export SHA=<commit_sha>
export EP=<epoch_tag>
mkdir -p /tmp/sc_so10_repro_${EP}
git archive ${SHA} | tar -x -C /tmp/sc_so10_repro_${EP}
cd /tmp/sc_so10_repro_${EP}/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
# E1-E6 used Makefile (-std=c++20 -O3 ...); E7-E59 used -O3 -std=c++17 -Wall -Wextra -Werror (+ -fopenmp/-pthread per file)
c++ -O3 -std=c++17 -Wall -Wextra -Werror src/<source_file> -o build/<bin_name>
./build/<bin_name> <run_flags>
```

---

## 3. Actual Clean-Checkout Audit & Reproduction Runs Executed

**Full 59-epoch clean-checkout reproduction was NOT RUN.** Only the following clean-checkout audit/reproduction runs were actually executed by `final-auditor-worker`:

| Epoch | Commit SHA | Node | Stdlib / Compiler | Seeds Tested | Exact Parity vs. Committed JSON (`max_diff`) | Warnings / Notes |
|---|---|---|---|---|---|---|
| **E40** | `b775046` | M5 Pro | `libc++` (`clang++`) | `114001` | `0.0` (exact) | `0` compiler warnings |
| **E49** | `565f5b6` | M5 Pro | `libc++` (`clang++`) | `114901..114908` | `0.0` (exact) | `0` compiler warnings |
| **E41** | `3b65847` | Lenobox | `libstdc++` (`g++ 15.2.0`) | `114101..114102` | `0.0` (exact) | `clang++ -Werror` hits unused-var on macOS; M5 `libc++` statistical-parity diff `0.4163` |
| **E59** | `474a16a` | Lenobox | `libstdc++` (`g++ 15.2.0`) | `115901..115902` | `0.0` (exact) | M5 `libc++` statistical-parity diff `4.268625` |

---

## 4. Historical Table (Epochs 1–6 Prospective Freezes; Epochs 7–59 Result Snapshots)

> **E4A Caveats:** `ExplicitGraphUnified::check_finite_runtime()` (`src/so10_e4_integrated_life.cpp:1162`) returns literal `true` (all neural/field substrates in E4A and all arms in E5–E59 use real `std::isfinite` checks). E4A OS checkpointing verified `8/8` `PC` and `8/8` `HFC` roots per run across 4 holdout JSONs on 3 hosts (`e4a_diamond_m5.json`, `e4a_dag_m5.json`, `e4a_diamond_lenobox.json`, `e4a_dag_gamian.json` — `32` PC + `32` HFC root checks total).

| Epoch | Commit SHA (Provenance) | Source File (`src/`) | Node(s) | Seed Range | Distinct Run Command(s) (`repro_out/` isolated) |
|---|---|---|---|---|---|
| **E1** | `bb3c44f` *(pre-run freeze)* | `so10_b1_closed_loop.cpp` | M5, Lbx | `110001..110008` | `./build/b1 --seed-start 110001 --n-roots 8 --rest-ticks 14 --out repro_out/e1.json` |
| **E2** | `d228fa8` *(pre-run freeze)* | `so10_b2_async_clip_world.cpp`, `so10_b3_lifelong_metaplasticity.cpp`, `so10_b4_relational_port.cpp` | M5, Lbx | `110101..110108` | `./build/b2 --seed-start 110101 --n-roots 8 --out repro_out/b2.json`<br>`./build/b3 --seed-start 110101 --n-roots 8 --out repro_out/b3.json`<br>`./build/b4 --seed-start 110101 --n-roots 8 --out repro_out/b4.json` |
| **E3** | `35551e8` *(pre-run freeze)* | `so10_b5_transpose_retrograde.cpp`, `so10_b6_scarce_priority_checkpoint.cpp` | M5, Lbx | `110201..110208` | `./build/b5 --seed-start 110201 --n-roots 8 --out repro_out/b5.json`<br>`./build/b6 --seed-start 110201 --n-roots 8 --out repro_out/b6.json` |
| **E3b** | `19b753d` *(pre-run freeze)* | `so10_b6_scarce_priority_checkpoint.cpp` | M5, Lbx | `110301..110304` | `./build/b6 --seed-start 110301 --n-roots 4 --out repro_out/e3b.json` |
| **E4A** | `95c36b6` *(pre-run freeze)* | `so10_e4_integrated_life.cpp` | M5, Lbx, Gam | M5: `110401..110408`; Lbx (DIAMOND) & Gam (DAG): `110409..110416` | M5: `./build/e4a --topo DIAMOND --seed-start 110401 --n-roots 8 --out repro_out/e4a_diamond_m5.json` and `--topo DAG --seed-start 110401 --n-roots 8 --out repro_out/e4a_dag_m5.json`<br>Lbx: `--topo DIAMOND --seed-start 110409 --n-roots 8 --out repro_out/e4a_diamond_lenobox.json`<br>Gam: `--topo DAG --seed-start 110409 --n-roots 8 --out repro_out/e4a_dag_gamian.json` |
| **E4B** | `4e0755f` *(pre-run freeze)* | `so10_e4_native_relational_port.cpp` | M5, Gam | M5: `110401..110408`; Gam: `110409..110416` | M5: `./build/e4b --seed-start 110401 --n-roots 8 --out repro_out/e4b_m5.json`<br>Gam: `./build/e4b --seed-start 110409 --n-roots 8 --out repro_out/e4b_gamian.json` |
| **E5** | `465d612` *(pre-run freeze)* | `so10_e5_bursty_rest_and_cef_scale.cpp` | M5, Lbx, Gam | M5: `110501..110508`; Lbx (DIAMOND) & Gam (DAG): `110509..110516` | M5: `./build/e5 --topo DIAMOND --seed-start 110501 --n-roots 8 --out repro_out/e5_diamond_m5.json` and `--topo DAG --seed-start 110501 --n-roots 8 --out repro_out/e5_dag_m5.json`<br>Lbx: `--topo DIAMOND --seed-start 110509 --n-roots 8 --out repro_out/e5_diamond_lenobox.json`<br>Gam: `--topo DAG --seed-start 110509 --n-roots 8 --out repro_out/e5_dag_gamian.json` |
| **E6** | `eca8ace` *(pre-run freeze)* | `so10_e4_pixel_clip_life.cpp` | M5, Lbx, Gam | M5 & Lbx: `110601..110608`; Gam: `110609..110616` | M5/Lbx: `./build/e6 --data-dir <c10_dir> --seed-start 110601 --n-roots 8 --out repro_out/e6.json`<br>Gam: `./build/e6 --data-dir <c10_dir> --seed-start 110609 --n-roots 8 --out repro_out/e6_gamian.json` |
| **E7** | `6b6ad68` *(result snapshot)* | `so10_e7_dendritic_cef_dreaming.cpp` | M5 | `110701..110716` | `./build/e7 --seed-start 110701 --n-roots 16 --out repro_out/e7.json` |
| **E8** | `515306a` *(result snapshot)* | `so10_e8_endogenous_twin_fork.cpp` | Lbx | `110801..110816` | `./build/e8 --seed-start 110801 --n-roots 16 --out repro_out/e8.json` |
| **E9** | `1d6cbe6` *(result snapshot)* | `so10_e9_unified_pixel_life.cpp` | Gam | `110901..110916` | `./build/e9 --data-dir <c10_dir> --seed-start 110901 --n-seeds 16 --out repro_out/e9.json` |
| **E10** | `add7535` *(result snapshot)* | `so10_e10_long_horizon_shy.cpp` | Lbx | `111001..111016` | `./build/e10 --holdout --out repro_out/e10.json` |
| **E11** | `8c6aad0` *(result snapshot)* | `so10_e11_silent_transitive_insight.cpp` | Gam | `111101..111116` | `./build/e11 --data-dir <c10_dir> --seed-start 111101 --n-seeds 16 --out repro_out/e11.json` |
| **E12** | `d0cd9b4` *(result snapshot)* | `so10_e12_multiseg_dendrite_async.cpp` | M5 | `111201..111216` | `./build/e12 --seed-start 111201 --n-roots 16 --out repro_out/e12.json` |
| **E13** | `8efbd56` *(result snapshot)* | `so10_e13_metaplastic_trilemma.cpp` | Lbx | `111301..111316` | `./build/e13 --holdout --out repro_out/e13.json` |
| **E14** | `36154f5` *(result snapshot)* | `so10_e14_pomdp_canary_probing.cpp` | Lbx | `111401..111416` | `./build/e14 --holdout --out repro_out/e14.json` |
| **E15** | `58eac57` *(result snapshot)* | `so10_e15_dyadic_emergent_signaling.cpp` | M5 | `111501..111516` | `./build/e15 --holdout --out repro_out/e15.json` |
| **E16** | `4ce4936` *(result snapshot)* | `so10_e16_pomdp_triangulation.cpp` | Lbx | `111601..111616` | `./build/e16 --holdout --out repro_out/e16.json` |
| **E17** | `4386956` *(result snapshot)* | `so10_e17_attractor_cleanup_insight.cpp` | Gam | `111701..111716` | `./build/e17 --data-dir <c10_dir> --seed-start 111701 --n-seeds 16 --out repro_out/e17.json` |
| **E18** | `9b53c01` *(result snapshot)* | `so10_e18_grand_unified_organism.cpp` | M5 | `111801..111816` | `HOME=<iso_home> ./build/e18 --seed-start 111801 --n-roots 16 --out repro_out/e18.json` |
| **E19** | `ddf5f8c` *(result snapshot)* | `so10_e19_reverse_ripple_credit.cpp` | Gam | `111901..111916` | `./build/e19 --data-dir <c10_dir> --seed-start 111901 --n-seeds 16 --out repro_out/e19.json` |
| **E20** | `a4f3934` *(result snapshot)* | `so10_e20_intergenerational_culture.cpp` | Lbx | `112001..112016` | `./build/e20 --holdout --out repro_out/e20.json` |
| **E21** | `27d6451` *(result snapshot)* | `so10_e21_infer_before_plasticity.cpp` | M5 | `112101..112116` | `./build/e21 --holdout --out repro_out/e21.json` |
| **E22** | `99b00ad` *(result snapshot)* | `so10_e22_continuous_2d_embodied.cpp` | Lbx | `112201..112216` | `./build/e22 --seed-start 112201 --n-seeds 16 --out-json repro_out/e22.json` |
| **E23** | `46628e2` *(result snapshot)* | `so10_e23_open_ended_basin_birth.cpp` | M5 | `112301..112316` | `./build/e23 --holdout --out repro_out/e23.json` |
| **E24** | `db9e24d` *(result snapshot)* | `so10_e24_it_cortex_silent_3hop.cpp` | Gam | `112401..112416` | `./build/e24 --data-dir <c10_dir> --seed-start 112401 --n-seeds 16 --out repro_out/e24.json` |
| **E25** | `b73d7e6` *(result snapshot)* | `so10_e25_cogmap_2d_navigation.cpp` | Lbx | `112501..112516` | `./build/e25 --seed-start 112501 --n-seeds 16 --out-json repro_out/e25.json` |
| **E26** | `630187a` *(result snapshot)* | `so10_e26_unified_organism_v2.cpp` | M5 | `112601..112616` | `HOME=<iso_home> ./build/e26 --seed-start 112601 --n-roots 16 --out repro_out/e26.json` |
| **E27** | `fec33eb` *(result snapshot)* | `so10_e27_foveal_saccade_insight.cpp` | Gam | `112701..112716` | `./build/e27 --data-dir <glimpse_dir> --seed-start 112701 --n-seeds 16 --out-json repro_out/e27.json` |
| **E28** | `50c0e3b` *(result snapshot)* | `so10_e28_emergent_curriculum.cpp` | Lbx | `112801..112816` | `./build/e28 --seed-start 112801 --n-roots 16 --out repro_out/e28.json` |
| **E29** | `c39e181` *(result snapshot)* | `so10_e29_cef_capacity_scaling.cpp` | Gam | `112901..112908` | `./build/e29 --seed-start 112901 --n-roots 8 --out repro_out/e29.json` |
| **E30** | `737a1da` *(result snapshot)* | `so10_e30_breaking_point_cliff.cpp` | Gam | `113001..113008` | `./build/e30 --seed-start 113001 --n-roots 8 --out repro_out/e30.json` |
| **E31** | `d34a0de` *(result snapshot)* | `so10_e31_niche_individuality.cpp` | Lbx | `113101..113116` | `./build/e31 --seed-start 113101 --n-roots 16 --out repro_out/e31.json` |
| **E32** | `89f3951` *(result snapshot)* | `so10_e32_dg_context_whitening.cpp` | Gam | `113201..113208` | `./build/e32 --seed-start 113201 --n-roots 8 --out repro_out/e32.json` |
| **E33** | `eb7df1d` *(result snapshot)* | `so10_e33_repulsive_cogmap_2d.cpp` | Lbx | `113301..113316` | `./build/e33 --seed-start 113301 --n-seeds 16 --out-json repro_out/e33.json` |
| **E34** | `b7bce29` *(result snapshot)* | `so10_e34_sc_organism_v3.cpp` | M5 | `113401..113416` | `HOME=<iso_home> ./build/e34 --seed-start 113401 --n-roots 16 --out repro_out/e34.json` |
| **E35** | `a965e00` *(result snapshot)* | `so10_e35_cifar100_ood_life.cpp` | Gam | `113501..113512` | `./build/e35 --data-dir <c100_dir> --seed-start 113501 --n-seeds 12 --out repro_out/e35.json` |
| **E36** | `8046458` *(result snapshot)* | `so10_e36_ultra_long_endurance.cpp` | Lbx | `113601..113616` | `./build/e36 --seed-start 113601 --n-roots 16 --out repro_out/e36.json` |
| **E37** | `302b988` *(result snapshot)* | `so10_e37_cls_fast_slow_v3.cpp` | M5 | `113701..113716` | `HOME=<iso_home> ./build/e37 --seed-start 113701 --n-roots 16 --out repro_out/e37.json` |
| **E38** | `7dcdc81` *(result snapshot)* | `so10_e38_red_queen_ecology.cpp` | Lbx | `113801..113816` | `./build/e38 --seed-start 113801 --n-roots 16 --out repro_out/e38.json` |
| **E39** | `fb307a2` *(result snapshot)* | `so10_e39_robustness_basin.cpp` | Gam | `113901..113908` | `./build/e39 --data-dir <c10_dir> --seed-start 113901 --n-roots 8 --out repro_out/e39.json` |
| **E40** | `b775046` *(result snapshot)* | `so10_e40_dual_stream_sc_v4.cpp` | M5 | `114001..114016` | `HOME=<iso_home> ./build/e40 --seed-start 114001 --n-roots 16 --out repro_out/e40.json` |
| **E41** | `3b65847` *(result snapshot)* | `so10_e41_inner_life_silence.cpp` | Lbx | `114101..114116` | `./build/e41 --seed-start 114101 --n-roots 16 --out repro_out/e41.json` |
| **E42** | `9f95398` *(result snapshot)* | `so10_e42_visual_dark_curiosity.cpp` | Gam | `114201..114216` | `./build/e42 --data-dir <c10_dir> --seed-start 114201 --n-seeds 16 --out repro_out/e42.json` |
| **E43** | `09847c1` *(result snapshot)* | `so10_e43_creative_recombination_silence.cpp` | Lbx | `114301..114316` | `./build/e43 --seed-start 114301 --n-roots 16 --out repro_out/e43.json` |
| **E44** | `f02433a` *(result snapshot)* | `so10_e44_systems_consolidation_v4.cpp` | M5 | `114401..114416` | `HOME=<iso_home> ./build/e44 --seed-start 114401 --n-roots 16 --out repro_out/e44.json` |
| **E45** | `99f54aa` *(result snapshot)* | `so10_e45_internal_conflict_inspect.cpp` | Lbx | `114501..114516` | `./build/e45 --seed-start 114501 --n-roots 16 --out repro_out/e45.json` |
| **E46** | `af42a0d` *(result snapshot)* | `so10_e46_soc_morphogenesis_20k.cpp` | Gam | `114601..114608` | `./build/e46 --seed-start 114601 --n-seeds 8 --out repro_out/e46.json` |
| **E47** | `13ed9e3` *(result snapshot)* | `so10_e47_unsolicited_introspect.cpp` | Lbx | `114701..114716` | `./build/e47 --seed-start 114701 --n-roots 16 --out repro_out/e47.json` |
| **E48** | `7f255cd` *(result snapshot)* | `so10_e48_shadow_cat_continuity.cpp` | Gam | `114801..114816` | `./build/e48 --data-dir <c10_dir> --seed-start 114801 --n-roots 16 --out repro_out/e48.json` |
| **E49** | `565f5b6` *(result snapshot)* | `so10_e49_observatory_50k.cpp` | M5 | `114901..114908` | `./build/e49 --seed-start 114901 --n-seeds 8 --out repro_out/e49.json` |
| **E50** | `2eac516` *(result snapshot)* | `so10_e50_autobiography_5day.cpp` | Gam | `115001..115012` | `./build/e50 --data-dir <c10_dir> --seed-start 115001 --n-roots 12 --out repro_out/e50.json` |
| **E51** | `d770e43` *(result snapshot)* | `so10_e51_mushroom_spine_soc.cpp` | M5 | `115101..115108` | `./build/e51 --seed-start 115101 --n-seeds 8 --out repro_out/e51.json` |
| **E52** | `07c6458` *(result snapshot)* | `so10_e52_silent_dialogue_minds.cpp` | Lbx | `115201..115216` | `./build/e52 --seed-start 115201 --n-roots 16 --out repro_out/e52.json` |
| **E53** | `1c8beae` *(result snapshot)* | `so10_e53_adult_neurogenesis_soc.cpp` | M5 | `115301..115308` | `./build/e53 --seed-start 115301 --n-seeds 8 --out repro_out/e53.json` |
| **E54** | `bf9da2b` *(result snapshot)* | `so10_e54_critical_brain_inner_life.cpp` | Lbx | `115401..115416` | `./build/e54 --seed-start 115401 --n-seeds 16 --out repro_out/e54.json` |
| **E55** | `38d8a14` *(result snapshot)* | `so10_e55_visual_autobiog_inner_life.cpp` | Gam | `115501..115512` | `./build/e55 --data-dir <c10_dir> --seed-start 115501 --n-roots 12 --out repro_out/e55.json` |
| **E56** | `2049b6c` *(result snapshot)* | `so10_e56_temporal_chunking.cpp` | M5 | `115601..115616` | `./build/e56 --seed-start 115601 --n-seeds 16 --out repro_out/e56.json` |
| **E57** | `797ac29` *(result snapshot)* | `so10_e57_vte_mental_rehearsal.cpp` | Lbx | `115701..115716` | `./build/e57 --seed-start 115701 --n-seeds 16 --out repro_out/e57.json` |
| **E58** | `df7c3fb` *(result snapshot)* | `so10_e58_cifar100_15day_autobiog.cpp` | Gam | `115801..115808` | `./build/e58 --data-dir <c100_dir> --seed-start 115801 --n-roots 8 --out repro_out/e58.json` |
| **E59** | `474a16a` *(result snapshot)* | `so10_e59_silent_analogy_abstraction.cpp` | Lbx | `115901..115916` | `./build/e59 --seed-start 115901 --n-seeds 16 --out repro_out/e59.json` |
