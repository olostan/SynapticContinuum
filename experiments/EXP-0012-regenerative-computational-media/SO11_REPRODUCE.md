# EXP-0012 SO-11 — Exact-Freeze Clean-Checkout Reproduction & Audit Guide

- **Strict 2-Commit Prospective Provenance:** Every SO-11 study (`E1`, `E2`, `E3`, `E4`, `E4v2`, `E5`, `E6`, `E7`) has a dedicated **pre-run freeze SHA** committed before sealed `116xxx` execution, followed by a separate **sealed result SHA**. Verify zero post-freeze source diffs via `git diff --name-only <FREEZE_SHA> <RESULT_SHA>`.
- **Exact Parity vs. Audit Scope & Cross-Stdlib Statistical Parity:**
  - **Within the same C++ standard library** (`libc++` via macOS `clang++` on M5 Pro, or `libstdc++` via Linux `g++ 15.2.0` on Lenobox/Gamian), the C++ simulations are deterministic per root seed—including separate-OS-process checkpoint/resume (`ckpt_os_max_abs_diff = 0.0`)—with `0.0` `max_abs_diff` verified across the **sampled `per_seed` fields and hosts audited below** (`E7` full `n=16`, `E1/E2/E5/E6-Lbx/E4v2` sampled `per_seed` fields, and `E3 50k` `116301`; `E4`, `E3 100k`, and `E6` Gamian were not re-executed in the clean-checkout audit, so this is a targeted audit rather than a blanket full-suite CI re-run across all studies/roots).
  - **Across stdlibs (`libc++` vs. `libstdc++`):** `std::normal_distribution` consumes uniform generator draws differently across implementations, so M5 vs. Linux runs on identical seeds yield independent **statistical-parity** realizations rather than bitwise equality.
  - **Cached vs. Regenerated Inputs:** During C++ clean-checkout audits, cached `pixel_single_zca.bin` (`E3`) and `qwen06b_l14_organ.bin` (`E7`) were reused from local caches and fail-closed SHA-256 verified rather than regenerated from raw CIFAR-100 / HuggingFace weights.
- **Compiler Flags & `-Wno-comment` Caveat (`E1`, `E4` on GCC 15.2.0):**
  - Default strict C++20 build command:
    `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/<file>.cpp -o build/<bin>`
  - **GCC 15.2.0 (`Lenobox` / `Gamian`) caveat on `E1` and `E4`:** Unmodified frozen `src/so11_e1_endogenous_life.cpp:12` and `src/so11_e4_endogenous_organ_consult.cpp:30-31` contain a trailing `\` inside a `//` single-line header comment. With `-Wall -Wextra -Werror`, GCC 15.2.0 treats `-Wcomment` as an error unless `-Wno-comment` is passed (`clang++` ignores it). **Do not edit frozen `E1`/`E4` sources**; pass `-Wno-comment` on `g++` for `E1` and `E4` (`E2`, `E3`, `E4v2`, `E5`, `E6`, `E7` compile with `0` warnings under strict `-Wall -Wextra -Werror` on both `clang++` and `g++ 15.2.0`).

---

## 1. Pinned External Datasets & SHA-256 Verification (Fail-Closed in C++)

1. **CIFAR-100 20-Superclass `pixel_single_zca.bin` (`E3`):**
   - Upstream encoder: `openai/clip-vit-base-patch32` (`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
   - Extraction script (if not reusing cached `.bin`):
     ```bash
     python3 experiments/EXP-0012-regenerative-computational-media/src/so10_e35_cifar100_clip_extract.py \
       --seed 13501 \
       --out-dir "$HOME/.cache/synaptic-continuum/so10_e35_cifar100" \
       --cifar-root "$HOME/.cache/synaptic-continuum/cifar100"
     ```
   - Pinned SHA-256 (verified fail-closed in `so11_e3_longitudinal_clip.cpp`):
     - `pixel_single_zca.bin`: `1e7ced588bd127045e27c059e89a108608fa8f3b4322af96cdf0ef002bcc2abc`
   - Default Gamian cache dir: `"$HOME/sc_so10_e35_cifar100"` (or `"$HOME/.cache/synaptic-continuum/so10_e35_cifar100"`).

2. **Cached `Qwen/Qwen3-0.6B` Layer-14 Hidden-State Organ (`E7`, `ds_so11_e7_qwen06b_l14.yaml`):**
   - Upstream HuggingFace snapshot: `Qwen/Qwen3-0.6B`, commit SHA **`c1899de289a04d12100db370d81485cdf75e47ca`**, `local_files_only=True`, Layer 14 of 28 (`d=1024`), mean-pooled offline over explicit `"the word {concept}"` prompts (`so11_e7_qwen_extract.py:92-148`), 24-anchor centered & L2-normalized.
   - Offline extraction command (deterministic; runtime C++ executes a cached $\beta=22$ softmax cosine lookup over 16 manually chosen `B->C` pairs + 16 decoys with zero live transformer forward pass or text decoding):
     ```bash
     python3 experiments/EXP-0012-regenerative-computational-media/src/so11_e7_qwen_extract.py
     ```
   - Pinned artifact (verified fail-closed in `so11_e7_qwen_latent_organ.cpp`):
     - `~/.cache/synaptic-continuum/so11_e7_qwen06b/qwen06b_l14_organ.bin` (`299,100` bytes)
     - SHA-256: **`a36565eb0a2581c83e4b2920bd7d7f721d0f1f63d18ebf7e01a56456c5016f8f`**

---

## 2. Clean-Checkout `git archive` Reproduction Commands (All 8 Studies)

Always export each study from its **exact `FREEZE_SHA`** into an isolated directory (`/tmp/sc_so11_repro_<study>`) so frozen `runs/` artifacts are never overwritten:

```bash
# Generic clean-checkout pattern:
mkdir -p /tmp/sc_so11_repro_<STUDY>
git archive <FREEZE_SHA> | tar -x -C /tmp/sc_so11_repro_<STUDY>
cd /tmp/sc_so11_repro_<STUDY>/experiments/EXP-0012-regenerative-computational-media
mkdir -p build repro_out
```

| Study | `FREEZE_SHA` | `RESULT_SHA` | Node(s) | Exact Compile & Sealed Run Command(s) (write to `repro_out/`) |
|---|---|---|---|---|
| **E1** | `f4ba226ef05c8d740d3a4cf838272882d948a89c` | `0ff377acbc763ca0628d0415539c2feae30e0a5e` | M5 Pro / Lenobox | Build (M5): `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e1_endogenous_life.cpp -o build/so11_e1_endogenous_life`<br>Build (Lbx `g++ 15.2.0`): add `-Wno-comment`<br>M5: `./build/so11_e1_endogenous_life --seed-start 116101 --n-roots 8 --out repro_out/e1_m5.json`<br>Lbx: `./build/so11_e1_endogenous_life --seed-start 116109 --n-roots 8 --out repro_out/e1_lbx.json` |
| **E2** | `6efe9f9fed8e21ead1b4a638882a5c610a32703c` | `0ff377acbc763ca0628d0415539c2feae30e0a5e` | Lenobox | Build: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e2_targeted_neurogenesis.cpp -o build/so11_e2_targeted_neurogenesis`<br>Run: `./build/so11_e2_targeted_neurogenesis --seed-start 116201 --n-roots 16 --out repro_out/e2_lbx.json` |
| **E3** | `f4ba226ef05c8d740d3a4cf838272882d948a89c` | `0ff377acbc763ca0628d0415539c2feae30e0a5e` | Gamian | Build: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e3_longitudinal_clip.cpp -o build/so11_e3_longitudinal_clip`<br>50k: `./build/so11_e3_longitudinal_clip --data-dir "$HOME/sc_so10_e35_cifar100" --seed-start 116301 --n-roots 8 --horizon 50000 --ckpt-roots 2 --out repro_out/e3_50k_gam.json`<br>100k: `./build/so11_e3_longitudinal_clip --data-dir "$HOME/sc_so10_e35_cifar100" --seed-start 116301 --n-roots 4 --horizon 100000 --ckpt-roots 1 --out repro_out/e3_100k_gam.json` *(note: `so11_e3_longitudinal_clip.cpp:2041,2052` parses `--ckpt-seeds` [default `2`], not `--ckpt-roots`, so `--ckpt-roots 1` was ignored and `e3_longitudinal_100k_gamian.json` recorded `os_ckpt_n_roots: 2`)* |
| **E5** | `914fd5bba0cf769d82fea11baad970f12f07f4f5` | `77ce8a2b1af4794922f15a01c62ba01832f1ebd4` | Lenobox | Build: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e5_competing_intentions.cpp -o build/so11_e5_competing_intentions`<br>Run: `./build/so11_e5_competing_intentions --seed-start 116501 --n-roots 16 --out repro_out/e5_lbx.json` |
| **E4** | `77ce8a2b1af4794922f15a01c62ba01832f1ebd4` | `ef0535c3751911efdeebf12a49f474dd6bfc2e1f` | M5 Pro / Lenobox | Build (M5): `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e4_endogenous_organ_consult.cpp -o build/so11_e4_endogenous_organ_consult`<br>Build (Lbx `g++ 15.2.0`): add `-Wno-comment`<br>M5: `./build/so11_e4_endogenous_organ_consult --seed-start 116401 --n-roots 8 --out repro_out/e4_m5.json`<br>Lbx: `./build/so11_e4_endogenous_organ_consult --seed-start 116409 --n-roots 8 --out repro_out/e4_lbx.json` |
| **E6** | `f049ff5af047e7dd3f6236c1fd24063c941b51cd` | `4233395c090d6099e2364e203ddafca5a47cda5c` | Gamian / Lenobox | Build: `g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e6_communicative_region.cpp -o build/so11_e6_communicative_region`<br>Gam: `./build/so11_e6_communicative_region --seed-start 116601 --n-roots 8 --out repro_out/e6_gam.json`<br>Lbx: `./build/so11_e6_communicative_region --seed-start 116609 --n-roots 8 --out repro_out/e6_lbx.json` |
| **E4v2** | `516329fbb43c9e7e671f0a8040fb3248767e5498` | `4233395c090d6099e2364e203ddafca5a47cda5c` | M5 Pro / Lenobox | Build: `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e4v2_epistemic_organ.cpp -o build/so11_e4v2_epistemic_organ`<br>M5: `./build/so11_e4v2_epistemic_organ --seed-start 116701 --n-roots 8 --out repro_out/e4v2_m5.json`<br>Lbx: `./build/so11_e4v2_epistemic_organ --seed-start 116709 --n-roots 8 --out repro_out/e4v2_lbx.json` |
| **E7** | `38ec5450ba84968a5c38e61a8c68a9548c2cfdf0` | `a91ec694475e6139e666ccfc5444cafbe904ea9d` | M5 Pro | Build: `c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e7_qwen_latent_organ.cpp -o build/so11_e7_qwen_latent_organ`<br>Run (held-out pairs `8..15`): `./build/so11_e7_qwen_latent_organ --seed-start 116801 --n-roots 16 --out repro_out/e7_m5.json` |

---

## 3. Clean-Checkout Independent Audit Table

Independent clean-checkout `git archive <FREEZE_SHA>` audit verifies: (i) zero post-freeze source diffs, (ii) zero modifications to frozen `runs/so10_epoch_*`, (iii) clean compilation, and (iv) `0.0` `max_abs_diff` across **sampled `per_seed` fields** against committed sealed JSONs on the matching host stdlib (using cached SHA-256-verified `.bin` inputs for `E3`/`E7`; `E4`, `E3 100k`, and `E6` Gamian were not re-executed in the audit).

| Study | Audited Freeze SHA | Node(s) & Stdlib | Sampled Scope (Hosts / Roots / Fields) | Exact Parity (`max_abs_diff`) | Status & Notes |
|---|---|---|---|---|---|
| **E1** | `f4ba226` | M5 (`libc++`) + Lbx (`libstdc++`) | Early audit (`D4` `17:01 PST`), sampled `per_seed` fields on M5 (`116101..116108`) + Lbx (`116109..116116`) | **`0.0`** | `0` post-freeze source diffs; Lbx `g++ 15.2.0` uses `-Wno-comment` on line 12 |
| **E2** | `6efe9f9` | Lenobox (`libstdc++`) | Early audit (`D4` `17:01 PST`), sampled `per_seed` fields (`116201..116216`) | **`0.0`** | `0` warnings; `0` post-freeze source diffs |
| **E5** | `914fd5b` | Lenobox (`libstdc++`) | Early audit (`D4` `17:01 PST`), sampled `per_seed` fields (`116501..116516`) | **`0.0`** | `0` warnings; `0` post-freeze source diffs |
| **E6** | `f049ff5` | Lenobox (`libstdc++`) | Early audit (`D4` `17:01 PST`), sampled `per_seed` fields (`116609..116616`; Gamian `116601..116608` not re-executed in audit) | **`0.0`** | `0` warnings; `0` post-freeze source diffs |
| **E4v2** | `516329f` | M5 (`libc++`) + Lbx (`libstdc++`) | Early audit (`D4` `17:01 PST`), sampled `per_seed` fields (`116701..116716`); `1,178` sampled `per_seed` field values total across `E1/E2/E5/E6-Lbx/E4v2` | **`0.0`** | `0` warnings; `0` post-freeze source diffs |
| **E7** | `38ec545` | M5 Pro (`libc++`) | Final audit: full `--n-roots 16` (`116801..116816`, 8 arms × 16 seeds × 17 `per_seed` fields = `2,176` values) + sampled `--n-roots 2` | **`0.0`** (at `--n-roots 16`) | `0` warnings; cached `qwen06b_l14_organ.bin` SHA-256 `a36565eb...` verified; `ckpt_os=16/16 (0.0)`. **Auditor catch:** `SC11_PASSIVE_RANDOM_QWEN` computes `matched_p` from the batch mean across `n_roots` (`0.0094` at `n=2` vs `0.0063` at `n=16`), so exact parity on that arm requires matching `--n-roots 16` (the other 7/8 arms are `0.0` at `--n-roots 2`). |
| **E3** | `f4ba226` | Gamian (`libstdc++`) | Final audit: sampled `T=50k` (`116301`, 6 arms × 21 `per_seed` fields = `126` values, `t=25k` OS ckpt); `T=100k` not re-executed | **`0.0`** | `0` warnings; cached `pixel_single_zca.bin` SHA-256 `1e7ced58...` verified; `os_ckpt_max_diff=0.0` (`T=100k` not re-executed in audit). |
| **E4** | `77ce8a2` | M5 + Lbx | Preserved prospective falsification *(not re-executed in audit)* | *(not re-run)* | `0` post-freeze diffs (`77ce8a2 -> ef0535c`); Lbx `g++ 15.2.0` requires `-Wno-comment` on lines 30–31 |
