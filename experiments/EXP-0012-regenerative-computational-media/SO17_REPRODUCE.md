# EXP-0012 SO-17 — Complete Reproduction & Provenance Manifest

- **Campaign:** EXP-0012 SO-17 — *The First Voice: Endogenous Expression and Compute-Led Adaptive Research*
- **Charter:** [olostan/SynapticContinuum#80](https://github.com/olostan/SynapticContinuum/issues/80)
- **Branch:** `experiment/exp-0012-so17-first-voice`
- **Base `main` SHA:** `b8bd377fc897d0140f6fc18339922e2cddd074e6` (merged SO-16; reconciled with `origin/main` `b9d2ede139aad00e7823b535ce1f786b50e52dc2`)
- **Chronology & Quota Disclosure:** PR #81 initially had a single commit (`8a0add7`), so pre-run freeze chronology is investigator-reported via [SO17_DECISION_LOG.md](SO17_DECISION_LOG.md) and `specs/`, not independently evidenced by Git commit sequence (Critic refs `719621a0`, `166c4cb3`, `decd5849`). Platform API token / quota telemetry is unavailable (`unknown`), and delegation percentages (`~90%+` / `~95%`) are investigator estimates.
- **Fresh Non-Overlapping Seed Bands (verified disjoint from SO-01..SO-16):**
  - Discovery / Diagnostic (exploration & refinement, not sealed confirmation): `226xxx` / `227xxx`
  - Sealed Confirmation (holdout seeds executed post-Critic PASS): `126xxx` / `127xxx` (`126001..126016` T1A, `126101..126116` T1B, `126201..126216` T2B, `127101..127116` T4)
- **Verification Status:** Independent third-party re-execution has **not** been performed; separate-OS-process numerical checkpoint/resume parity (`max_abs_diff == 0.0`) is verified on the exact state subsets documented in §5 below across Tracks 1A, 2B, and 4.

---

## 1. Host & Software Environments (Captured vs Explicitly Uncaptured)

| Host | Hardware | Captured Compiler / Python / Runtime Versions | Local Model Identities & Revisions | Explicitly Uncaptured (No Fabrication) |
|---|---|---|---|---|
| **M5 Pro** (local) | Apple M5 Pro (`18` CPU cores, `64 GiB` unified RAM, `arm64`, Darwin `27.2.0`) | `Apple clang 21.0.0 (clang-2100.4.1.1)` (`-O3 -std=c++20 -pthread`), `Python 3.11.6`, `torch 2.11.0`, `transformers 5.22.1` | `Qwen/Qwen3-0.6B` (CPU, `so17_t2a_nonunary_qrel_smoke.py`) | Exact HuggingFace cache revision SHA for `Qwen/Qwen3-0.6B` on M5 Pro |
| **x299** (relocation imminent — NO new workloads) | Intel i9-10920X (`12c/24t`, `61 GiB` RAM) + NVIDIA GeForce RTX 3080 Ti (`12 GiB`, `cuda:0`) + NVIDIA GeForce RTX 3060 (`12 GiB`, `cuda:1`) | `/mnt/work/sc13_venv/.venv/bin/python` (`bf16`, `HF_HOME=/mnt/work/cache/huggingface`, `local_files_only=True`) | `Qwen/Qwen3-4B` (rev `1cfa9a7208912126459214e8b04321603b3df60c`, `cuda:0`, `bfloat16`); `HuggingFaceTB/SmolLM2-1.7B-Instruct` (rev `31b70e2e869a7173562077fd711b654946d38674`, `cuda:1`, `bfloat16`) | Exact minor Python/PyTorch/CUDA/transformers versions on `/mnt/work/sc13_venv` |
| **lenobox** | AMD Ryzen 5 PRO 5650GE (`6c/12t`, `~29–30 GiB` RAM, Linux `7.0.0-48-generic` `x86_64`) | `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0` (`-O3 -std=c++20 -pthread`), `Python 3.14.4` | N/A (pure C++20 native workloads) | Exact `glibc` / `libstdc++` minor package build |

---

## 2. Dataset Provenance (SHA-256)

| File Path | Source / Contents | SHA-256 | Notes |
|---|---|---|---|
| `/tmp/sc16_cifar100_3organs.bin` | Binary float32 export of `CIFAR-100` (`2,400` balanced images, `100` fine / `20` coarse classes) from `ResNet18`, `DINOv2-ViT-S/14`, `ViT-B/16` | `59ed9f4d73c2bdb3d36839facbc72a8168b7bd629e88cfe2caf63af999aa4b9e` | Ephemeral `/tmp` binary inherited from SO-16 (`SO16_REPRODUCE.md`, converted from `cifar100_3organs.npz`; converter script not committed); used identically on M5 Pro (Track 2A) and `lenobox` (Track 2B); recorded in `so17_t2a_smoke.json` `bin_sha256` |
| `/Users/olostan/.cache/synaptic-continuum/cifar100/cifar-100-python/meta` | Standard `CIFAR-100` Python pickle metadata (`fine_label_names`, `coarse_label_names`) | `—` *(local cache)* | Required by `src/so17_t2a_nonunary_qrel_smoke.py:355` via `--meta` (defaults to this path) to resolve fine/coarse class names |

---

## 3. Frozen Sources, Specifications & Result Artifacts (SHA-256 Manifest)

All paths relative to `experiments/EXP-0012-regenerative-computational-media/`.

### 3A. Source Files (`src/`)

| File | Track / Role | SHA-256 |
|---|---|---|
| `src/so17_t1a_endogenous_expression.cpp` | Track 1A Phase-1 Discovery | `c895737bb629437c2b9f138154bdb35bf6e45490045f3585e4d8b1a28edeb792` |
| `src/so17_t1a_v2_endogenous_expression.cpp` | Track 1A-v2 Refinement (factorized $R_{\text{comm}}$) | `affc7787b1e99ad06809d426f5d8ff45e04b8ca7b4447d761fbe08452fe92222` |
| `src/so17_t1a_longitudinal.cpp` | **Track 1A Longitudinal Sealed (Frozen)** | `8d7c8c68ce5f896813fe2efe7ad214500dcb7fbdd97e18e9f1ac7b0cb7054712` |
| `src/so17_t1b_expression_organ_x299.py` | Track 1B Phase-1 Discovery | `f529ea1fe68823cf909cd9d6210a04c765c4f26ca6d6b3878aaf7706f35e6958` |
| `src/so17_t1b_v2_real_packets_x299.py` | Track 1B-v2 Real-Packet Discovery | `713d3a34369eb746771be902185d630eb49587f1ad630ad6d12f57ab12890718` |
| `src/so17_t1b_v3_first_voice_x299.py` | **Track 1B-v3 Sealed + Chronicle (Frozen)** | `3375c0393d5121ec33ea09f78eb9bbcb792b6bec4d92e124795cdf6d2b397430` |
| `src/so17_t2a_nonunary_qrel_smoke.py` | Track 2A Non-Unary `q_rel` Discovery (Falsified) | `cb8e52f8290a621a58c4384de10a32cb75537861eac8217f587cb52dadc91707` |
| `src/so17_t2b_adaptive_tempo_provenance.cpp` | Track 2B Phase-1 Discovery | `f74232114945ef389d4d296b8e5a48d743476928c7a9eb02ad6958e0bdf50597` |
| `src/so17_t2b_longitudinal.cpp` | **Track 2B Longitudinal Sealed (Frozen)** | `eedc76d09d2b0fcbe952d34b71d3f1d4becace95e9273d9921b10660f2567a43` |
| `src/so17_t2b_v2_vardrift_diag.cpp` | Track 2B-v2 Variable-Drift / Salience Buffer Discovery | `e27fdffb504fccf1ac488dd32b47079ec212ec9e59ade1f0131be0801099e579` |
| `src/so17_t3_multirate_reafference_x299.py` | Track 3 Multirate Re-Afference Discovery (Falsified) | `e22307a76b84237921d6a2e61f669bb6b763eb98ad0a1e4222ca16d0f6ad9e23` |
| `src/so17_t4_activation_carried_memory.cpp` | Track 4 Phase-1 Discovery | `d39a8e24a45a71568ea45cf64f6aefe9824bd35d7efa6cb01305ac1499e90fa3` |
| `src/so17_t4_v2_activation_carried_memory.cpp` | **Track 4 v2 Sealed (Frozen)** | `8ded0321bd23d21d1f7d025c33adbfa0bf9b18f6b0c91b2cc2c8b2050f476ca8` |

### 3B. Prospective Specifications (`specs/`)

| File | SHA-256 |
|---|---|
| `specs/SO17_T1A_DISCOVERY_DIAGNOSTIC.md` | `a89bde644c1d1628a0045a090e7a8c3135d2eb5dbb86728910071e35489ea734` |
| `specs/SO17_T1A_V2_REFINEMENT_SPEC.md` | `6736272d1bc495024fdd8358903503b2a2c73b49ce8f8ca77043a481b9dea791` |
| `specs/SO17_T1A_LONGITUDINAL_SEALED_SPEC.md` | `a8adec647725718a0b03dd58a95069c4c7ab33b123a7d3806237b39cacbe38a7` |
| `specs/SO17_T1B_DIAG_SPEC.md` | `182444b5ff31e2e9bf12e57258fcd00967882a2fd284b296f5c5b5d74de69310` |
| `specs/SO17_T1B_V2_REAL_PACKETS_SPEC.md` | `9a85b7b40a72e46279c874255e325f0f7539666d82444d5d9d3134c61f6736d3` |
| `specs/SO17_T1B_V3_SEALED_SPEC.md` | `3a8185f498ed196ce64b8d6c06ec58caee158ebe1a528a134d2dbb7309438564` |
| `specs/SO17_T2A_PROMPTFREE_QREL_DIAG.md` | `2c6bb05b9e1b827d520f61102255309fb2820ff35a390c7b474404bfbd09e504` |
| `specs/SO17_T2B_SEALED_SPEC.md` | `54b8d6aa77c287e268ec0344f048931588468a0cf7116596890a45fd1136f2df` |
| `specs/SO17_T3_MULTIRATE_REAFFERENCE_DIAG.md` | `9960b0fe04cb8c8d6e0fb7da415c67ad369231b19e5005a6537881e5b1ffae11` |
| `specs/SO17_T4_ACTIVATION_CARRIED_MEMORY_DIAG.md` | `d6ce1a70b42002897645ae4539380eab49f52d30669561e2e11a40703ea33ee6` |
| `specs/SO17_T4_SEALED_SPEC.md` | `2ecd18cc3a55540a6242cea46d60883ba1a9a899abcac7bfdb8772e79d59ff2f` |

### 3C. Discovery & Sealed Result Artifacts (`results/`)

| File | Mode & Seeds | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `results/so17_t1a_diag_summary.json` | Discovery (`226001..226008`, `n=8`) | 9,396 | `b3a01401a18dd53ce67bf898b77d94231eff113e15fa599b1e75cfdb2aeacec0` |
| `results/so17_t1a_diag_packets.jsonl` | Discovery (`226001..226008`) | 1,489,253 | `f1d230ee9744c728be06b6f215c397ba8557d3cef574dd367f89439e25675235` |
| `results/so17_t1a_v2_diag_summary.json` | Discovery (`226051..226058`, `n=8`) | 12,195 | `54031a67b39f420ed2e4e647b88b3220072d1506c8ded7f64c5d49ca2e9d23fd` |
| `results/so17_t1a_v2_diag_packets.jsonl` | Discovery (`226051..226058`) | 1,183,875 | `5155ab0fe708e0c6aa2e1788721d3b5addabf9776dcb06540dced5e9afc922e7` |
| `results/so17_t1a_sealed_1260xx.json` | **Sealed (`126001..126016`, `n=16`, `T=60k`)** | 13,541 | `2c1ddd9776460260183c247a4d195dfa0cb8b5ce5dfc06b30734283f58e5ac3e` |
| `results/so17_t1a_sealed_packets.jsonl` | **Sealed (`126001..126016`, 10,405 packets)** | 6,125,964 | `89b5e5b0735a04c174f3adec70c86dced9ccac9b3c0516c0151d86b04efda139` |
| `results/so17_t1a_chronicle_raw.jsonl` | **Sealed (`126001..126002`, 32,696 rows)** | 17,045,641 | `833e02e01804697aba2b15c8941b57070ea0bad7f637dc10fa33c8d6bb048b84` |
| `results/so17_t1b_diag.json` | Discovery (`226101..226132`) | 27,278 | `099238726a308f48918429fc7d00eb2acc97661406fef37191e3a6ece7299c24` |
| `results/so17_t1b_synth_packets.jsonl` | Discovery (`226101..226132`) | 349,329 | `057b135930ec9a0a718fa278fda6db65fdbbd5f30b2d529e059d321572c406c1` |
| `results/so17_t1b_v2_real_packets.json` | Discovery (`226151..226154`, `n=4`) | 79,426 | `8682fd24325952d818ddef797b8252db0f6d993d31bed1a9bf61a4843b7186bb` |
| `results/so17_t1b_v3_diag.json` | Discovery (`226181..226184`, `n=4`) | 27,228 | `5f0f092589f34ed6ba035455464e4b32b3028c8b85cbc253b39f5dbce4d88811` |
| `results/so17_t1b_sealed_1261xx.json` | **Sealed (`126101..126116`, `n=16`)** | 30,878 | `101432224cde6cb5dda4fc80c063b6ca496672a9a3c2444cb99dab306aeaf932` |
| `results/so17_first_voice_chronicle.jsonl` | **Sealed (`48` longitudinal events)** | 38,227 | `901d0fd4a38628f1a1801d526a623a8514d12ee0f99d320b9a67936edd9a09cc` |
| `results/so17_t2a_smoke.json` | Discovery (`226301..226304`, `n=4`, Falsified) | 8,093 | `7b3ff7f333b693a0d72b87b48b735971202a702756c98c7c336b0a514adb6922` |
| `results/so17_t2b_diag.json` | Discovery (`226201..226208`, `n=8`) | 3,151 | `969971dd83641ff7158d889644bdc85a50f62f709e764e3bee029abd822dd926` |
| `results/so17_t2b_sanity.json` | Pre-freeze Sanity (`226251`, `n=1`) | 26,486 | `6a9eaf231916482373426ccf9d8a848fc3ebfaf4c85bd4f55cb56334f4435286` |
| `results/so17_t2b_sealed_1262xx.json` | **Sealed (`126201..126216`, `n=16`, `T=120k`)** | 206,119 | `620b60f7d7df29403fde86652eed4292dc5253cbb88fe06b0d6e718ea3de4abe` |
| `results/so17_t2b_v2_vardrift_diag.json` | Discovery (`226281..226288`, `n=8`) | 2,277 | `73d2d986ed2aa6e7594f801f8ecf32590e35edb2b884032149a4ef156017bf43` |
| `results/so17_t3_multirate_diag.json` | Discovery (`227001..227004`, `n=4`, Falsified) | 64,694 | `9638b6c43a5d972aff8358f58cce7c31c8208dad53949f795519a4f37cbd6abc` |
| `results/so17_t4_diag.json` | Discovery (`227101..227108`, `n=8`) | 17,905 | `b41296b6905b1bd8830f8b32dccc3356af960e96bda291a14bd28ca2cb6761b5` |
| `results/so17_t4_v2_diag.json` | Discovery (`227151..227158`, `n=8`) | 17,212 | `9cf4698b84690d54a30fbbd024c384ee1664f3ac45131bd5768e3dd3beff2f29` |
| `results/so17_t4_sealed_1271xx.json` | **Sealed (`127101..127116`, `n=16`)** | 29,701 | `c3986d483757bad94bea2d52791ac943507a4aa415adf3dbd2f8a5d27d4c3dbf` |

---

## 4. Exact CLI Execution Commands

All commands executed from `experiments/EXP-0012-regenerative-computational-media/`.

### Track 1A (M5 Pro C++20)
```bash
# Phase-1 Discovery (226001..226008)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
  src/so17_t1a_endogenous_expression.cpp -o build/so17_t1a_endogenous_expression
./build/so17_t1a_endogenous_expression \
  --seed-start 226001 --n-roots 8 \
  --out results/so17_t1a_diag_summary.json \
  --packets results/so17_t1a_diag_packets.jsonl

# Phase-1b Refinement v2 (226051..226058)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
  src/so17_t1a_v2_endogenous_expression.cpp -o build/so17_t1a_v2_endogenous_expression
./build/so17_t1a_v2_endogenous_expression \
  --seed-start 226051 --n-roots 8 \
  --out results/so17_t1a_v2_diag_summary.json \
  --packets results/so17_t1a_v2_diag_packets.jsonl

# Longitudinal Sanity Calibration (226091) & Sealed Confirmation (126001..126016, T=60,000)
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
  src/so17_t1a_longitudinal.cpp -o build/so17_t1a_longitudinal
./build/so17_t1a_longitudinal --sanity
./build/so17_t1a_longitudinal \
  --seed-start 126001 --n-roots 16 --threads 12 --t-scale 1.0 \
  --out results/so17_t1a_sealed_1260xx.json \
  --packets results/so17_t1a_sealed_packets.jsonl \
  --chronicle results/so17_t1a_chronicle_raw.jsonl
```

### Track 1B (x299 Dual-GPU `bf16` Orchestrator)
```bash
# Phase-1 Discovery (226101..226132)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python -u \
  src/so17_t1b_expression_organ_x299.py \
  --packets_jsonl results/so17_t1a_diag_packets.jsonl \
  --synth_jsonl results/so17_t1b_synth_packets.jsonl \
  --out_json results/so17_t1b_diag.json

# Phase-2 Real-Packet Discovery (226151..226154)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python -u \
  src/so17_t1b_v2_real_packets_x299.py \
  --packets_jsonl results/so17_t1a_diag_packets.jsonl \
  --out_json results/so17_t1b_v2_real_packets.json

# Phase-3 Discovery v3 (226181..226184)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python -u \
  src/so17_t1b_v3_first_voice_x299.py \
  --packets results/so17_t1a_v2_diag_packets.jsonl \
  --n_roots 4 --seed_start 226181 \
  --out results/so17_t1b_v3_diag.json

# Sealed Confirmation + First Voice Chronicle (126101..126116, n=16)
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python -u \
  src/so17_t1b_v3_first_voice_x299.py \
  --packets results/so17_t1a_sealed_packets.jsonl \
  --n_roots 16 --seed_start 126101 \
  --out results/so17_t1b_sealed_1261xx.json \
  --chronicle results/so17_t1a_chronicle_raw.jsonl \
  --chronicle_out results/so17_first_voice_chronicle.jsonl
```
*(Note: The orchestrator spawns concurrent `--worker` subprocesses for `Qwen/Qwen3-4B` on `cuda:0` and `HuggingFaceTB/SmolLM2-1.7B-Instruct` on `cuda:1`.)*

### Track 2A (M5 Pro CPU)
```bash
python3 src/so17_t2a_nonunary_qrel_smoke.py \
  --bin /tmp/sc16_cifar100_3organs.bin \
  --meta /Users/olostan/.cache/synaptic-continuum/cifar100/cifar-100-python/meta \
  --model Qwen/Qwen3-0.6B --device cpu \
  --roots 4 --seed-base 226301 --n-sup 48 --n-te 120 --q-steps 6 \
  --json results/so17_t2a_smoke.json
```

### Track 2B (`lenobox` 12-Thread C++20)
```bash
# Phase-1 Discovery (226201..226208; copy /tmp/so17_t2b/so17_t2b_diag.json -> results/so17_t2b_diag.json)
g++ -O3 -std=c++20 -pthread src/so17_t2b_adaptive_tempo_provenance.cpp -o /tmp/so17_t2b/so17_t2b
/tmp/so17_t2b/so17_t2b --bin /tmp/sc16_cifar100_3organs.bin \
  --roots 8 --seed-base 226201 --json /tmp/so17_t2b/so17_t2b_diag.json
cp /tmp/so17_t2b/so17_t2b_diag.json results/so17_t2b_diag.json

# Pre-Freeze Sanity (226251) & Longitudinal Sealed (126201..126216, T=120,000)
g++ -O3 -std=c++20 -Wall -Wextra -pthread \
  src/so17_t2b_longitudinal.cpp -o /tmp/so17_t2b_longitudinal
/tmp/so17_t2b_longitudinal --bin /tmp/sc16_cifar100_3organs.bin \
  --H 256 --T 6000 --telemetry-every 2000 --roots 1 --threads 1 \
  --seed-base 226251 --verify-ckpt --json results/so17_t2b_sanity.json
/tmp/so17_t2b_longitudinal --bin /tmp/sc16_cifar100_3organs.bin \
  --H 256 --T 120000 --telemetry-every 2000 \
  --roots 16 --threads 12 --seed-base 126201 --verify-ckpt \
  --json results/so17_t2b_sealed_1262xx.json

# Track 2B-v2 Variable-Dwell & Salience-Buffer Discovery (226281..226288)
g++ -O3 -std=c++20 -Wall -Wextra -pthread \
  src/so17_t2b_v2_vardrift_diag.cpp -o /tmp/so17_t2b_v2_vardrift_diag
/tmp/so17_t2b_v2_vardrift_diag --bin /tmp/sc16_cifar100_3organs.bin \
  --H 128 --T 16000 --roots 8 --threads 8 --seed-base 226281 \
  --json results/so17_t2b_v2_vardrift_diag.json
```

### Track 3 (`x299` `cuda:0` Discovery)
```bash
HF_HOME=/mnt/work/cache/huggingface /mnt/work/sc13_venv/.venv/bin/python -u \
  src/so17_t3_multirate_reafference_x299.py \
  --device cuda:0 --model-id Qwen/Qwen3-4B \
  --out results/so17_t3_multirate_diag.json
```

### Track 4 (M5 Pro C++20)
```bash
# Phase-1 Discovery (227101..227108)
clang++ -O3 -std=c++20 -pthread src/so17_t4_activation_carried_memory.cpp -o /tmp/so17_t4
/tmp/so17_t4 --seed-base 227101 --n-seeds 8 --out results/so17_t4_diag.json

# Phase-2 Discovery v2 (227151..227158) & Sealed Confirmation (127101..127116)
clang++ -O3 -std=c++20 -pthread src/so17_t4_v2_activation_carried_memory.cpp -o /tmp/so17_t4_v2_sealed
/tmp/so17_t4_v2_sealed --seed-base 227151 --n-seeds 8 --out results/so17_t4_v2_diag.json
/tmp/so17_t4_v2_sealed --seed-base 127101 --n-seeds 16 --out results/so17_t4_sealed_1271xx.json
```

---

## 5. OS-Process Checkpoint Parity Verification (`max_abs_diff = 0.0` Scope Across Tracks 1A, 2B, 4)

All three native C++20 sealed binaries verify separate-OS-process state serialization/deserialization (`max_abs_diff == 0.0`) via `std::system(...)` during execution on their verified subsets (note: numerical `max_abs_diff = 0.0` applies strictly to the compared state subset listed below, not byte-exact equality of every serialized field across all arms/roots):

1. **Track 1A (`so17_t1a_longitudinal`, verified `16/16` roots, `ckpt_os_max_abs_diff = 0.0` in `so17_t1a_sealed_1260xx.json`):**
   - **No standalone `--ckpt-save` CLI flag:** Built-in per-root verification runs `run_dev_epoch_long` to `t_dev = 16000`, internally writes `/tmp/ck.bin` via `save_ckpt` (`lines 2627–2631`), and spawns a separate OS process using the exposed `--ckpt-load` and `--ckpt-out` flags:
     ```bash
     ./build/so17_t1a_longitudinal --ckpt-load /tmp/ck.bin --ckpt-out /tmp/ro.bin --t-dev 16000
     ```
     comparing `1,100` post-resume `emitted` bits, `z_comm[32]`, and serialized state against an uninterrupted continuous run (`0.0` across `16/16` roots).
2. **Track 2B (`so17_t2b_longitudinal`, verified on `arm=0`, `seed=126201`, `split_tick=60000`, `max_abs_diff = 0.0`, `exact_pass = true` in `so17_t2b_sealed_1262xx.json`):**
   - Triggered automatically by `--verify-ckpt`, or manually via two separate OS processes:
     ```bash
     /tmp/so17_t2b_longitudinal --bin /tmp/sc16_cifar100_3organs.bin --H 256 --T 120000 \
       --telemetry-every 2000 --seed-base 126201 --ckpt-save /tmp/t2b_ck.bin --ckpt-tick 60000
     /tmp/so17_t2b_longitudinal --bin /tmp/sc16_cifar100_3organs.bin \
       --ckpt-load /tmp/t2b_ck.bin --ckpt-out /tmp/t2b_resumed.bin
     ```
3. **Track 4 (`so17_t4_v2_sealed`, verified on `arm=1` `ARM_PACKET_CARRIED`, `seed=127101`, `split_ep=2101`, `split_t=6` with 2 concurrent in-flight packets in Hub X, `max_abs_diff = 0.0`, `exact_pass = true` in `so17_t4_sealed_1271xx.json`):**
   - Triggered automatically by default (`verify_ckpt = true`), or manually via two separate OS processes:
     ```bash
     /tmp/so17_t4_v2_sealed --seed-base 127101 --train-eps 4200 --ckpt-save /tmp/t4v2_mid.ckpt
     /tmp/so17_t4_v2_sealed --seed-base 127101 --train-eps 4200 \
       --ckpt-load /tmp/t4v2_mid.ckpt --ckpt-out /tmp/t4v2_resumed.ckpt
     ```

### Checkpoint Verification Scope Table (Serialized vs Compared Fields)

| Track & Source | Verified Arms / Roots / Split | Compared Fields (`max_abs_diff = 0.0`) | Serialized Fields Omitted from `max_abs_diff` |
|---|---|---|---|
| **Track 1A** (`src/so17_t1a_longitudinal.cpp:1551–1599`) | `16/16` roots (`126001..126016`), `t_dev = 16,000` + `1,100` post-resume ticks | All serialized float arrays, scalar states, and RNG | `rf_s_idx`, `rf_m_idx`, `rf_d_idx` (deterministic from `sd`) |
| **Track 2B** (`src/so17_t2b_longitudinal.cpp:567–736, 1510–1544`) | **`1` arm (`arm = 0`), `1` root (`126201`), `1` split (`60,000`)** | Compared state subset (`h`, `h_prev`, `W_obs`, `W_imag2`, `W_imag3`, `W_meta`, clocks/gates per `703–736`) | `M_01`, `M_12`, `M_23`, `M_10`, `M_21`, `M_32`, `endo_buf`, `endo_ptr`, `arm_rng`, `s_age[r]`, `win_reg_updates[r]`, `u_ext_prev`, `ema_tick_flops`, `rand_flops_scale`, `r5_disc`/`r6_disc`/`r7_disc`, `echo_tick_ctr`, `stateless_burst`, `t_cur`, `seed`, `arm`, `H`, `T_total`, MSE/window/eval accumulators (`active_mse_sum`, `sens_mse_sum`, `lag_mse_sum`, `eval_*`, etc.) |
| **Track 4** (`src/so17_t4_v2_activation_carried_memory.cpp:969–1071, 1386–1441`) | **`1` arm (`arm = 1`), `1` root (`127101`), `1` split (`ep=2101, t=6`, 2 packets in Hub `X`)** | `rng.s`, `ep_done`, `hub_packets.size()`, `train_loss_ema`, `h[r]`, `h_prev[r]`, `W_in[r]`, `W_msg[r]`, `W_rec[r]`, `W_out[r]`, `W_sh[r]`, `hub_packets[k].p_pkt`, `hub_packets[k].a_pkt`, `W_ss`, `W_se`, `W_st`, `W_sg`, `b_sg`, `W_ylin`, `W_y1`, `W_y2`, `b_y1`, `b_y2` | `arm`, `seed`, `d_node`, `local_dwell_age[r]`, `mod_ema`, `E_edge`, `W_xpred[r]`, `lag_buf`, `W_tap`, `hub_packets[k].path_id`, `hub_packets[k].dt_pkt`, `pkt_shuffle_ring`, `shuffle_ptr`, `endo_z`, `endo_y`, `endo_ptr` |

---

## 6. Fleet Sync Verification (`x299` & `lenobox` — Zero Unique Un-Synced Evidence)

Both **`x299`** (100% evacuated before garage relocation power-off; **post-relocation availability unverified / unavailable for new runs**) and **`lenobox`** have **zero unique un-synced SO-17 evidence** remaining remotely:
- **`x299` Evacuation Confirmed via Existing Sync Logs:** Final Track 1B Sealed outputs (`results/so17_t1b_sealed_1261xx.json`, SHA-256 `101432224cde6cb5dda4fc80c063b6ca496672a9a3c2444cb99dab306aeaf932`, and `results/so17_first_voice_chronicle.jsonl`, `48` events, SHA-256 `901d0fd4a38628f1a1801d526a623a8514d12ee0f99d320b9a67936edd9a09cc`) were locally synced and SHA-256 verified on M5 Pro alongside `so17_t1b_diag*`, `so17_t1b_v2_real_packets.json`, `so17_t1b_v3_diag.json`, and `so17_t3_multirate_diag.json` prior to `x299` relocation.
- **`lenobox` Read-Only SHA-256 Audit (`2026-12-13`):** Confirms **zero unique SO-17 artifacts remain exclusively on `lenobox`**:

| `lenobox` Path | Local Repo Path | SHA-256 Match |
|---|---|---|
| `/tmp/so17_t2b/so17_t2b_adaptive_tempo_provenance.cpp` | `src/so17_t2b_adaptive_tempo_provenance.cpp` | `f7423211...bdf50597` (**IDENTICAL**) |
| `/tmp/so17_t2b/so17_t2b_diag.json` | `results/so17_t2b_diag.json` | `969971dd...822dd926` (**IDENTICAL**) |
| `/tmp/so17_t2b_longitudinal.cpp` | `src/so17_t2b_longitudinal.cpp` | `eedc76d0...f2567a43` (**IDENTICAL**) |
| `/tmp/so17_t2b_sanity.json` | `results/so17_t2b_sanity.json` | `6a9eaf23...f4435286` (**IDENTICAL**) |
| `/tmp/so17_t2b_sealed_1262xx.json` | `results/so17_t2b_sealed_1262xx.json` | `620b60f7...ea3de4abe` (**IDENTICAL**) |
| `/tmp/so17_t2b_v2_vardrift_diag.cpp` | `src/so17_t2b_v2_vardrift_diag.cpp` | `e27fdffb...1099e579` (**IDENTICAL**) |
| `/tmp/so17_t2b_v2_vardrift_diag.json` | `results/so17_t2b_v2_vardrift_diag.json` | `73d2d986...6017bf43` (**IDENTICAL**) |

*(Only ephemeral compiled ELF binaries `/tmp/so17_t2b/so17_t2b`, `/tmp/so17_t2b_longitudinal`, and `/tmp/so17_t2b_v2_vardrift_diag` remain in `/tmp/` on `lenobox`.)*

---

## 7. Untracked `.jsonl` Archive Retention & Regeneration Notes

- **Omitted from PR #81, Retained Locally:** The five multi-megabyte `.jsonl` packet dumps in `results/` are **omitted from PR #81** (untracked in the local working tree on M5 Pro) so the repository stays compact, while keeping all summary JSONs (`2.2 KB – 206 KB`) and the `48`-event `so17_first_voice_chronicle.jsonl`:
  - `results/so17_t1a_chronicle_raw.jsonl` (`17,045,641` bytes) — **regeneration caveat:** re-running `./build/so17_t1a_longitudinal --seed-start 126001 --n-roots 16 --threads 12 --t-scale 1.0 ... --chronicle ...` reproduces deterministic packet fields, **but raw-byte SHA-256 match (`833e02e0...`) is NOT guaranteed** because `wall_ms` embeds runtime wall-clock timestamps (`src/so17_t1a_longitudinal.cpp:1713`).
  - `results/so17_t1a_sealed_packets.jsonl` (`6,125,964` bytes) — deterministic regeneration via Track 1A Sealed CLI (§4).
  - `results/so17_t1a_diag_packets.jsonl` (`1,489,253` bytes) — deterministic regeneration via Track 1A Phase-1 Discovery CLI (§4).
  - `results/so17_t1a_v2_diag_packets.jsonl` (`1,183,875` bytes) — deterministic regeneration via Track 1A-v2 Refinement CLI (§4).
  - `results/so17_t1b_synth_packets.jsonl` (`349,329` bytes) — deterministic regeneration via Track 1B Phase-1 Discovery CLI (§4).
- All five files are retained locally in `experiments/EXP-0012-regenerative-computational-media/results/` (untracked) with exact SHA-256 hashes recorded in §3C.
