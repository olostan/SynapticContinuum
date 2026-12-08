# EXP-0012 SO-10 — Exact-Freeze Clean-Checkout Reproduction Guide (Epochs 1–59)

All SO-10 C++20 executables compile standalone (`-O3 -std=c++20 -Wall -Wextra`, zero external C++ libraries) on ARM64 macOS (`clang++`) and x86_64 Linux (`g++ 15+`).

- **Exact parity vs. statistical parity:** Within the same C++ standard library (`libc++` on macOS ARM64 or `libstdc++` on Linux x86_64), runs are **bitwise deterministic** per root seed. Across macOS (`libc++`) vs Linux (`libstdc++`), `std::normal_distribution` stream consumption differs, yielding independent **statistical parity** realizations of the exact frozen source.
- **Exact Historical Freeze Checkouts:** Always export the **exact prospective freeze SHA** for each epoch into an isolated `/tmp/sc_so10_repro_e<N>` directory (never `HEAD` unless reproducing Epoch 59, and never overwrite `runs/`).

---

## 1. Pinned Multimodal Datasets & SHA-256 Digests (Fail-Closed)

All vision-language experiments use `openai/clip-vit-base-patch32` pinned at commit **`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`**:

1. **CIFAR-10 `64x64` Pixel-Composed CLIP (`so10_e4_pixel_clip_extract.py --seed 10401`, used in E6, E9, E11, E17, E18, E19, E24, E26, E34, E37, E39, E40, E42, E44, E48, E50, E55):**
   - `pixel_single_zca.bin`: `40ebb7ae40cc41b713d3fe29afe0ff57b83201746b14effbb098c59171c0cebb`
   - `pixel_comp_zca.bin`: `68701f33b19bd050d3d3845e5b69bba443a8f4f02f76ac33b3914cc026f70f3e`
   - `pixel_text_zca.bin`: `7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6`
2. **CIFAR-10 Random-Quadrant Glimpse CLIP (`so10_e27_glimpse_clip_extract.py`, used in E27):**
   - `glimpse_single_zca.bin`: `10cb0641cda808d84d2dedbfafba7688c6640d596e10239ce5ceb65d18848ea4`
   - `glimpse_comp_zca.bin`: `4d0b8badba99007ddaa6c41d401bac8295af55d38db6b742a460062ffedf96b1`
   - `glimpse_text_zca.bin`: `7c1ad0c8369d31a93aa0838178228722d379402b9da4af619a5a530e144ffdf6`
3. **CIFAR-100 20-Superclass OOD Pixel-Composed CLIP (`so10_e35_cifar100_clip_extract.py`, used in E35, E58):**
   - `pixel_single_zca.bin`: `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`
   - `pixel_comp_zca.bin`: `a4aebd99f13fa695644b05a05151a9211ffec689707478abf6789db3d517a800`
   - `pixel_text_zca.bin`: `99e307c7834fa67f3b197d84ba19705ac7ca4a43c91e90ac544ae43f739a8dbd`

---

## 2. Clean-Checkout Pattern

```bash
export SHA=<freeze_sha>
export EP=<epoch_tag>
mkdir -p /tmp/sc_so10_repro_${EP}
git archive ${SHA} | tar -x -C /tmp/sc_so10_repro_${EP}
cd /tmp/sc_so10_repro_${EP}/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
c++ -O3 -std=c++20 -Wall -Wextra src/<source_file> -o build/<bin_name>
./build/<bin_name> <run_flags>
```
*(Add `-fopenmp` on Linux `g++` for OpenMP-enabled builds such as `so10_e39_robustness_basin.cpp` if desired.)*

---

## 3. Complete Historical Freeze Table (Epochs 1–59)

| Epoch | Freeze SHA | Source File (`src/`) | Node(s) | Seed Range | Exact Run Command (`repro_out/` isolated) |
|---|---|---|---|---|---|
| **E1** | `bb3c44f` | `so10_b1_closed_loop.cpp` | M5, Lbx | `110001..110008` | `./build/b1 --seed-start 110001 --n-roots 8 --rest-ticks 14 --out repro_out/e1.json` |
| **E2** | `d228fa8` | `so10_b2_async_clip_world.cpp`, `so10_b3_lifelong_metaplasticity.cpp`, `so10_b4_relational_port.cpp` | M5, Lbx | `110101..110108` | `./build/b2|b3|b4 --seed-start 110101 --n-roots 8 --out repro_out/e2.json` |
| **E3** | `35551e8` | `so10_b5_transpose_retrograde.cpp`, `so10_b6_scarce_priority_checkpoint.cpp` | M5, Lbx | `110201..110208` | `./build/b5|b6 --seed-start 110201 --n-roots 8 --out repro_out/e3.json` |
| **E3b** | `19b753d` | `so10_b6_scarce_priority_checkpoint.cpp` | M5, Lbx | `110301..110304` | `./build/b6 --seed-start 110301 --n-roots 4 --out repro_out/e3b.json` |
| **E4A** | `95c36b6` | `so10_e4_integrated_life.cpp` | M5, Lbx, Gam | `110401..110416` | `./build/e4a --topo DIAMOND|DAG --seed-start 110401 --n-roots 8 --out repro_out/e4a.json` |
| **E4B** | `4e0755f` | `so10_e4_native_relational_port.cpp` | M5, Gam | `110401..110416` | `./build/e4b --seed-start 110401 --n-roots 8 --out repro_out/e4b.json` |
| **E5** | `465d612` | `so10_e5_bursty_rest_and_cef_scale.cpp` | M5, Lbx, Gam | `110501..110516` | `./build/e5 --topo DIAMOND|DAG --seed-start 110501 --n-roots 8 --out repro_out/e5.json` |
| **E6** | `eca8ace` | `so10_e4_pixel_clip_life.cpp` | M5, Lbx, Gam | `110601..110616` | `./build/e6 --data-dir <c10_dir> --seed-start 110601 --n-roots 8 --out repro_out/e6.json` |
| **E7** | `6b6ad68` | `so10_e7_dendritic_cef_dreaming.cpp` | M5 | `110701..110716` | `./build/e7 --seed-start 110701 --n-roots 16 --out repro_out/e7.json` |
| **E8** | `515306a` | `so10_e8_endogenous_twin_fork.cpp` | Lbx | `110801..110816` | `./build/e8 --seed-start 110801 --n-roots 16 --out repro_out/e8.json` |
| **E9** | `1d6cbe6` | `so10_e9_unified_pixel_life.cpp` | Gam | `110901..110916` | `./build/e9 --data-dir <c10_dir> --seed-start 110901 --n-seeds 16 --out repro_out/e9.json` |
| **E10** | `add7535` | `so10_e10_long_horizon_shy.cpp` | Lbx | `111001..111016` | `./build/e10 --holdout --out repro_out/e10.json` |
| **E11** | `8c6aad0` | `so10_e11_silent_transitive_insight.cpp` | Gam | `111101..111116` | `./build/e11 --data-dir <c10_dir> --seed-start 111101 --n-seeds 16 --out repro_out/e11.json` |
| **E12** | `d0cd9b4` | `so10_e12_multiseg_dendrite_async.cpp` | M5 | `111201..111216` | `./build/e12 --seed-start 111201 --n-roots 16 --out repro_out/e12.json` |
| **E13** | `8efbd56` | `so10_e13_metaplastic_trilemma.cpp` | Lbx | `111301..111316` | `./build/e13 --holdout --out repro_out/e13.json` |
| **E14** | `36154f5` | `so10_e14_pomdp_canary_probing.cpp` | Lbx | `111401..111416` | `./build/e14 --holdout --out repro_out/e14.json` |
| **E15** | `58eac57` | `so10_e15_dyadic_emergent_signaling.cpp` | M5 | `111501..111516` | `./build/e15 --holdout --out repro_out/e15.json` |
| **E16** | `4ce4936` | `so10_e16_pomdp_triangulation.cpp` | Lbx | `111601..111616` | `./build/e16 --holdout --out repro_out/e16.json` |
| **E17** | `4386956` | `so10_e17_attractor_cleanup_insight.cpp` | Gam | `111701..111716` | `./build/e17 --data-dir <c10_dir> --seed-start 111701 --n-seeds 16 --out repro_out/e17.json` |
| **E18** | `9b53c01` | `so10_e18_grand_unified_organism.cpp` | M5 | `111801..111816` | `./build/e18 --seed-start 111801 --n-roots 16 --out repro_out/e18.json` |
| **E19** | `ddf5f8c` | `so10_e19_reverse_ripple_credit.cpp` | Gam | `111901..111916` | `./build/e19 --data-dir <c10_dir> --seed-start 111901 --n-seeds 16 --out repro_out/e19.json` |
| **E20** | `a4f3934` | `so10_e20_intergenerational_culture.cpp` | Lbx | `112001..112016` | `./build/e20 --holdout --out repro_out/e20.json` |
| **E21** | `27d6451` | `so10_e21_infer_before_plasticity.cpp` | M5 | `112101..112116` | `./build/e21 --holdout --out repro_out/e21.json` |
| **E22** | `99b00ad` | `so10_e22_continuous_2d_embodied.cpp` | Lbx | `112201..112216` | `./build/e22 --seed-start 112201 --n-seeds 16 --out-json repro_out/e22.json` |
| **E23** | `46628e2` | `so10_e23_open_ended_basin_birth.cpp` | M5 | `112301..112316` | `./build/e23 --holdout --out repro_out/e23.json` |
| **E24** | `db9e24d` | `so10_e24_it_cortex_silent_3hop.cpp` | Gam | `112401..112416` | `./build/e24 --data-dir <c10_dir> --seed-start 112401 --n-seeds 16 --out repro_out/e24.json` |
| **E25** | `b73d7e6` | `so10_e25_cogmap_2d_navigation.cpp` | Lbx | `112501..112516` | `./build/e25 --seed-start 112501 --n-seeds 16 --out-json repro_out/e25.json` |
| **E26** | `630187a` | `so10_e26_unified_organism_v2.cpp` | M5 | `112601..112616` | `./build/e26 --seed-start 112601 --n-roots 16 --out repro_out/e26.json` |
| **E27** | `fec33eb` | `so10_e27_foveal_saccade_insight.cpp` | Gam | `112701..112716` | `./build/e27 --data-dir <glimpse_dir> --seed-start 112701 --n-seeds 16 --out-json repro_out/e27.json` |
| **E28** | `50c0e3b` | `so10_e28_emergent_curriculum.cpp` | Lbx | `112801..112816` | `./build/e28 --seed-start 112801 --n-roots 16 --out repro_out/e28.json` |
| **E29** | `c39e181` | `so10_e29_cef_capacity_scaling.cpp` | Gam | `112901..112908` | `./build/e29 --seed-start 112901 --n-roots 8 --out repro_out/e29.json` |
| **E30** | `737a1da` | `so10_e30_breaking_point_cliff.cpp` | Gam | `113001..113008` | `./build/e30 --seed-start 113001 --n-roots 8 --out repro_out/e30.json` |
| **E31** | `d34a0de` | `so10_e31_niche_individuality.cpp` | Lbx | `113101..113116` | `./build/e31 --seed-start 113101 --n-roots 16 --out repro_out/e31.json` |
| **E32** | `89f3951` | `so10_e32_dg_context_whitening.cpp` | Gam | `113201..113208` | `./build/e32 --seed-start 113201 --n-roots 8 --out repro_out/e32.json` |
| **E33** | `eb7df1d` | `so10_e33_repulsive_cogmap_2d.cpp` | Lbx | `113301..113316` | `./build/e33 --seed-start 113301 --n-seeds 16 --out-json repro_out/e33.json` |
| **E34** | `b7bce29` | `so10_e34_sc_organism_v3.cpp` | M5 | `113401..113416` | `./build/e34 --seed-start 113401 --n-roots 16 --out repro_out/e34.json` |
| **E35** | `a965e00` | `so10_e35_cifar100_ood_life.cpp` | Gam | `113501..113512` | `./build/e35 --data-dir <c100_dir> --seed-start 113501 --n-seeds 12 --out repro_out/e35.json` |
| **E36** | `8046458` | `so10_e36_ultra_long_endurance.cpp` | Lbx | `113601..113616` | `./build/e36 --seed-start 113601 --n-roots 16 --out repro_out/e36.json` |
| **E37** | `302b988` | `so10_e37_cls_fast_slow_v3.cpp` | M5 | `113701..113716` | `./build/e37 --seed-start 113701 --n-roots 16 --out repro_out/e37.json` |
| **E38** | `7dcdc81` | `so10_e38_red_queen_ecology.cpp` | Lbx | `113801..113816` | `./build/e38 --seed-start 113801 --n-roots 16 --out repro_out/e38.json` |
| **E39** | `fb307a2` | `so10_e39_robustness_basin.cpp` | Gam | `113901..113908` | `./build/e39 --data-dir <c10_dir> --seed-start 113901 --n-roots 8 --out repro_out/e39.json` |
| **E40** | `b775046` | `so10_e40_dual_stream_sc_v4.cpp` | M5 | `114001..114016` | `./build/e40 --seed-start 114001 --n-roots 16 --out repro_out/e40.json` |
| **E41** | `3b65847` | `so10_e41_inner_life_silence.cpp` | Lbx | `114101..114116` | `./build/e41 --seed-start 114101 --n-roots 16 --out repro_out/e41.json` |
| **E42** | `9f95398` | `so10_e42_visual_dark_curiosity.cpp` | Gam | `114201..114216` | `./build/e42 --data-dir <c10_dir> --seed-start 114201 --n-seeds 16 --out repro_out/e42.json` |
| **E43** | `09847c1` | `so10_e43_creative_recombination_silence.cpp` | Lbx | `114301..114316` | `./build/e43 --seed-start 114301 --n-roots 16 --out repro_out/e43.json` |
| **E44** | `f02433a` | `so10_e44_systems_consolidation_v4.cpp` | M5 | `114401..114416` | `./build/e44 --seed-start 114401 --n-roots 16 --out repro_out/e44.json` |
| **E45** | `99f54aa` | `so10_e45_internal_conflict_inspect.cpp` | Lbx | `114501..114516` | `./build/e45 --seed-start 114501 --n-roots 16 --out repro_out/e45.json` |
| **E46** | `af42a0d` | `so10_e46_soc_morphogenesis_20k.cpp` | Gam | `114601..114608` | `./build/e46 --seed-start 114601 --n-seeds 8 --out repro_out/e46.json` |
| **E47** | `13ed9e3` | `so10_e47_unsolicited_introspect.cpp` | Lbx | `114701..114716` | `./build/e47 --seed-start 114701 --n-roots 16 --out repro_out/e47.json` |
| **E48** | `7f255cd` | `so10_e48_shadow_cat_continuity.cpp` | Gam | `114801..114816` | `./build/e48 --data-dir <c10_dir> --seed-start 114801 --n-roots 16 --out repro_out/e48.json` |
| **E49** | `565f5b6` | `so10_e49_observatory_50k.cpp` | M5 | `114901..114908` | `./build/e49 --seed-start 114901 --n-seeds 8 --out repro_out/e49.json` |
| **E50** | `2eac516` | `so10_e50_autobiography_5day.cpp` | Gam | `115001..115012` | `./build/e50 --data-dir <c10_dir> --seed-start 115001 --n-roots 12 --out repro_out/e50.json` |
| **E51** | `d770e43` | `so10_e51_mushroom_spine_soc.cpp` | M5 | `115101..115108` | `./build/e51 --seed-start 115101 --n-seeds 8 --out repro_out/e51.json` |
| **E52** | `07c6458` | `so10_e52_silent_dialogue_minds.cpp` | Lbx | `115201..115216` | `./build/e52 --seed-start 115201 --n-roots 16 --out repro_out/e52.json` |
| **E53** | `1c8beae` | `so10_e53_adult_neurogenesis_soc.cpp` | M5 | `115301..115308` | `./build/e53 --seed-start 115301 --n-seeds 8 --out repro_out/e53.json` |
| **E54** | `bf9da2b` | `so10_e54_critical_brain_inner_life.cpp` | Lbx | `115401..115416` | `./build/e54 --seed-start 115401 --n-seeds 16 --out repro_out/e54.json` |
| **E55** | `38d8a14` | `so10_e55_visual_autobiog_inner_life.cpp` | Gam | `115501..115512` | `./build/e55 --data-dir <c10_dir> --seed-start 115501 --n-roots 12 --out repro_out/e55.json` |
| **E56** | `2049b6c` | `so10_e56_temporal_chunking.cpp` | M5 | `115601..115616` | `./build/e56 --seed-start 115601 --n-seeds 16 --out repro_out/e56.json` |
| **E57** | `797ac29` | `so10_e57_vte_mental_rehearsal.cpp` | Lbx | `115701..115716` | `./build/e57 --seed-start 115701 --n-seeds 16 --out repro_out/e57.json` |
| **E58** | `df7c3fb` | `so10_e58_cifar100_15day_autobiog.cpp` | Gam | `115801..115808` | `./build/e58 --data-dir <c100_dir> --seed-start 115801 --n-roots 8 --out repro_out/e58.json` |
| **E59** | `474a16a` | `so10_e59_silent_analogy_abstraction.cpp` | Lbx | `115901..115916` | `./build/e59 --seed-start 115901 --n-seeds 16 --out repro_out/e59.json` |
