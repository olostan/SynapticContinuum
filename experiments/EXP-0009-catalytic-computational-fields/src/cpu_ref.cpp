#include "cpu_ref.hpp"
#include "rng.h"
#include "sha256.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace c3f {

namespace {

inline float clamp_f32(float v, float lo, float hi, uint64_t& clip_count, uint64_t& clipped_delta_micro) {
    if (v < lo) {
        clip_count++;
        clipped_delta_micro += static_cast<uint64_t>(std::llround(static_cast<double>(lo - v) * 1e6));
        return lo;
    }
    if (v > hi) {
        clip_count++;
        clipped_delta_micro += static_cast<uint64_t>(std::llround(static_cast<double>(v - hi) * 1e6));
        return hi;
    }
    return v;
}

inline double clamp_f64(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

bool fsync_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
}

bool fsync_dir(const std::string& dir) {
    int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
}

} // namespace

// ============================================================================
// F1 Tape Chemistry (Exact Upstream cubff@f212e849 + 2D Spatial Derivatives)
// ============================================================================

F1EvalResult f1_evaluate_tape(uint8_t tape[128], uint32_t fuel, bool bff_heads) {
    F1EvalResult res{};
    int pos = 0;
    int head0 = 0;
    int head1 = 0;
    if (bff_heads) {
        head0 = tape[0] & 127;
        head1 = tape[1] & 127;
        pos = 2;
    } else {
        head0 = 128;
        head1 = 128;
        pos = 0;
    }

    uint64_t nskip = 0;
    uint32_t i = 0;
    for (; i < fuel; ++i) {
        head0 &= 127;
        head1 &= 127;
        uint8_t cmd = tape[pos];
        bool is_op = true;
        switch (cmd) {
            case '<': head0--; break;
            case '>': head0++; break;
            case '{': head1--; break;
            case '}': head1++; break;
            case '+': tape[head0]++; break;
            case '-': tape[head0]--; break;
            case '.': tape[head1] = tape[head0]; break;
            case ',': tape[head0] = tape[head1]; break;
            case '[':
                if (tape[head0] == 0) {
                    int scanclosed = 1;
                    pos++;
                    for (; pos < 128 && scanclosed > 0; ++pos) {
                        res.bracket_scans++;
                        if (tape[pos] == ']') scanclosed--;
                        if (tape[pos] == '[') scanclosed++;
                    }
                    pos--;
                    if (scanclosed != 0) {
                        pos = 128;
                    }
                }
                break;
            case ']':
                if (tape[head0] != 0) {
                    int scanopen = 1;
                    pos--;
                    for (; pos >= 0 && scanopen > 0; --pos) {
                        res.bracket_scans++;
                        if (tape[pos] == ']') scanopen++;
                        if (tape[pos] == '[') scanopen--;
                    }
                    pos++;
                    if (scanopen != 0) {
                        pos = -1;
                    }
                }
                break;
            default:
                is_op = false;
                break;
        }
        if (!is_op) nskip++;
        if (pos < 0) {
            i++;
            break;
        }
        pos++;
        if (pos >= 128) {
            i++;
            break;
        }
    }

    res.steps = i;
    res.ops = i - nskip;
    res.fuel_exhausted = (i == fuel && pos >= 0 && pos < 128);
    return res;
}

void f1_init_cubff(F1State& st, bool zero_init) {
    st.tapes.assign(static_cast<size_t>(st.n_cells) * kTapeBytes, 0);
    st.prov.resize(st.n_cells);
    st.epoch = 0;
    st.telem = F1Telemetry{};

    uint64_t seed0 = cubff_seed_fn(st.seed, 0);
    for (uint32_t idx = 0; idx < st.n_cells; ++idx) {
        if (!zero_init) {
            uint8_t* prog = st.tapes.data() + static_cast<size_t>(idx) * kTapeBytes;
            uint64_t base = static_cast<uint64_t>(kTapeBytes) * static_cast<uint64_t>(st.n_cells) * seed0
                          + static_cast<uint64_t>(kTapeBytes) * static_cast<uint64_t>(idx);
            for (uint32_t b = 0; b < kTapeBytes; ++b) {
                prog[b] = static_cast<uint8_t>(splitmix64(base + b) & 0xFFu);
            }
        }
        st.prov[idx] = F1Prov{static_cast<uint64_t>(idx) + 1ULL, 0ULL, 0u, 0u, 0ULL};
    }
}

void f1_cubff_shuffle(uint32_t n_cells, uint64_t seed, uint64_t epoch, std::vector<uint32_t>& shuf_idx) {
    shuf_idx.resize(n_cells);
    for (uint32_t i = 0; i < n_cells; ++i) shuf_idx[i] = i;
    for (uint32_t i = n_cells; i-- > 0;) {
        uint64_t r = splitmix64(cubff_seed_fn(seed, epoch * static_cast<uint64_t>(n_cells) + i));
        uint32_t j = static_cast<uint32_t>(r % (static_cast<uint64_t>(i) + 1ULL));
        std::swap(shuf_idx[i], shuf_idx[j]);
    }
}

uint32_t select_permuted_phase(uint64_t seed, uint64_t epoch, uint32_t num_phases) {
    // Permutation of [0..num_phases-1] per cycle of num_phases epochs
    uint64_t cycle = epoch / num_phases;
    uint32_t step = static_cast<uint32_t>(epoch % num_phases);
    uint32_t perm[8];
    for (uint32_t i = 0; i < num_phases; ++i) perm[i] = i;
    for (uint32_t i = num_phases; i-- > 1;) {
        auto o = philox_domain(seed, cycle, 0, i, PURPOSE_PHASE_PERM, num_phases);
        uint32_t j = o.v[0] % (i + 1);
        std::swap(perm[i], perm[j]);
    }
    return perm[step];
}

void f1_build_moore_pairs(uint32_t grid_w, uint32_t grid_h, uint32_t phase,
                          uint64_t seed, uint64_t epoch, bool randomize_orient,
                          std::vector<uint32_t>& pair_idx) {
    if ((grid_w & 1u) != 0 || (grid_h & 1u) != 0) {
        throw std::invalid_argument("f1_build_moore_pairs requires even grid_w and grid_h");
    }
    uint32_t n_cells = grid_w * grid_h;
    pair_idx.clear();
    pair_idx.reserve(n_cells);
    uint32_t p = phase & 7u;
    uint32_t pair_k = 0;

    auto emit = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        uint32_t c0 = y0 * grid_w + x0;
        uint32_t c1 = y1 * grid_w + x1;
        if (randomize_orient) {
            auto o = philox_domain(seed, epoch, p, pair_k, PURPOSE_PAIR_ORIENT, 0);
            if (o.v[0] & 1u) std::swap(c0, c1);
        }
        pair_idx.push_back(c0);
        pair_idx.push_back(c1);
        pair_k++;
    };

    if (p == 0 || p == 1) {
        uint32_t x_start = p;
        for (uint32_t y = 0; y < grid_h; ++y) {
            for (uint32_t x = x_start; x < grid_w; x += 2) {
                emit(x, y, (x + 1) % grid_w, y);
            }
        }
    } else if (p == 2 || p == 3) {
        uint32_t y_start = p - 2;
        for (uint32_t y = y_start; y < grid_h; y += 2) {
            uint32_t y1 = (y + 1) % grid_h;
            for (uint32_t x = 0; x < grid_w; ++x) {
                emit(x, y, x, y1);
            }
        }
    } else if (p == 4 || p == 5) {
        uint32_t y_start = p - 4;
        for (uint32_t y = y_start; y < grid_h; y += 2) {
            uint32_t y1 = (y + 1) % grid_h;
            for (uint32_t x = 0; x < grid_w; ++x) {
                emit(x, y, (x + 1) % grid_w, y1);
            }
        }
    } else {
        uint32_t y_start = p - 6;
        for (uint32_t y = y_start; y < grid_h; y += 2) {
            uint32_t y1 = (y + 1) % grid_h;
            for (uint32_t x = 0; x < grid_w; ++x) {
                emit(x, y, (x + grid_w - 1) % grid_w, y1);
            }
        }
    }
}

void f1_step_epoch_cpu(F1State& st, int num_threads) {
    std::vector<uint32_t> pair_idx;
    uint32_t phase = 0;
    uint64_t epoch_seed = cubff_seed_fn(st.seed, st.epoch);

    if (!st.spatial_mode) {
        f1_cubff_shuffle(st.n_cells, st.seed, st.epoch, pair_idx);
    } else {
        phase = select_permuted_phase(st.seed, st.epoch, 8);
        f1_build_moore_pairs(st.grid_w, st.grid_h, phase, st.seed, st.epoch, st.randomize_orient, pair_idx);
    }

    const uint32_t num_pairs = static_cast<uint32_t>(pair_idx.size() / 2);
    if (num_threads < 1) num_threads = 1;
    if (static_cast<uint32_t>(num_threads) > num_pairs) num_threads = std::max(1u, num_pairs);

    std::vector<F1Telemetry> local_telem(static_cast<size_t>(num_threads));

    auto worker = [&](int tid) {
        uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(tid) * num_pairs) / num_threads);
        uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(tid + 1) * num_pairs) / num_threads);
        F1Telemetry& lt = local_telem[static_cast<size_t>(tid)];

        for (uint32_t k = begin; k < end; ++k) {
            uint32_t p1 = pair_idx[2 * k];
            uint32_t p2 = pair_idx[2 * k + 1];
            uint8_t tape[128];
            uint8_t orig[128];
            std::memcpy(tape, st.tapes.data() + static_cast<size_t>(p1) * 64, 64);
            std::memcpy(tape + 64, st.tapes.data() + static_cast<size_t>(p2) * 64, 64);

            // Pre-execution mutation
            if (!st.spatial_mode) {
                if (st.mutation_prob_u30 > 0) {
                    uint64_t base = (static_cast<uint64_t>(st.n_cells) * epoch_seed + k) * 128ULL;
                    for (uint32_t i = 0; i < 128; ++i) {
                        uint64_t r = splitmix64(base + i);
                        uint8_t repl = static_cast<uint8_t>(r & 0xFFu);
                        uint64_t prob_rng = (r >> 8) & ((1ULL << 30) - 1ULL);
                        if (prob_rng < st.mutation_prob_u30) {
                            tape[i] = repl;
                            lt.mutations++;
                        }
                    }
                }
            } else {
                if (st.mut_prob_u32 > 0) {
                    for (uint32_t i = 0; i < 128; ++i) {
                        uint32_t cell_id = (i < 64) ? p1 : p2;
                        uint32_t byte_i = i & 63u;
                        auto o = philox_domain(st.seed, st.epoch, phase, cell_id, PURPOSE_F1_MUT, byte_i);
                        if (o.v[0] < st.mut_prob_u32) {
                            tape[i] = static_cast<uint8_t>(o.v[1] & 0xFFu);
                            lt.mutations++;
                        }
                    }
                }
            }
            // Snapshot post-mutation tape so effective_edits & parent_id reflect execution, not exogenous mutation
            std::memcpy(orig, tape, 128);

            F1EvalResult er = f1_evaluate_tape(tape, st.fuel, st.bff_heads);
            lt.ops += er.ops;
            lt.steps += er.steps;
            lt.bracket_scans += er.bracket_scans;
            if (er.fuel_exhausted) lt.fuel_exhaust++;

            uint32_t diff0 = 0, diff1 = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                if (tape[i] != orig[i]) diff0++;
                if (tape[64 + i] != orig[64 + i]) diff1++;
            }
            lt.effective_edits += (diff0 + diff1);
            if (diff0 > 0) {
                lt.changed_tapes++;
                st.prov[p1].edit_count += diff0;
                st.prov[p1].parent_id = st.prov[p2].lineage_id;
            }
            if (diff1 > 0) {
                lt.changed_tapes++;
                st.prov[p2].edit_count += diff1;
                st.prov[p2].parent_id = st.prov[p1].lineage_id;
            }

            std::memcpy(st.tapes.data() + static_cast<size_t>(p1) * 64, tape, 64);
            std::memcpy(st.tapes.data() + static_cast<size_t>(p2) * 64, tape + 64, 64);
        }
    };

    if (num_threads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));
        for (int t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    for (const auto& lt : local_telem) {
        st.telem.ops += lt.ops;
        st.telem.steps += lt.steps;
        st.telem.bracket_scans += lt.bracket_scans;
        st.telem.fuel_exhaust += lt.fuel_exhaust;
        st.telem.effective_edits += lt.effective_edits;
        st.telem.changed_tapes += lt.changed_tapes;
        st.telem.mutations += lt.mutations;
    }

    // Spatial migration step (disjoint matching on next Moore phase)
    if (st.spatial_mode && st.mig_prob_u32 > 0) {
        uint32_t mig_phase = (phase + 1u) & 7u;
        std::vector<uint32_t> mig_pairs;
        f1_build_moore_pairs(st.grid_w, st.grid_h, mig_phase, st.seed, st.epoch, false, mig_pairs);
        uint32_t n_mig_pairs = static_cast<uint32_t>(mig_pairs.size() / 2);
        for (uint32_t k = 0; k < n_mig_pairs; ++k) {
            auto o = philox_domain(st.seed, st.epoch, mig_phase, k, PURPOSE_F1_MIG, 0);
            if (o.v[0] < st.mig_prob_u32) {
                uint32_t c0 = mig_pairs[2 * k];
                uint32_t c1 = mig_pairs[2 * k + 1];
                uint8_t tmp[64];
                std::memcpy(tmp, st.tapes.data() + static_cast<size_t>(c0) * 64, 64);
                std::memcpy(st.tapes.data() + static_cast<size_t>(c0) * 64,
                            st.tapes.data() + static_cast<size_t>(c1) * 64, 64);
                std::memcpy(st.tapes.data() + static_cast<size_t>(c1) * 64, tmp, 64);
                std::swap(st.prov[c0], st.prov[c1]);
                st.telem.migrations++;
            }
        }
    }

    st.telem.epochs++;
    st.telem.encounters += num_pairs;
    st.epoch++;
}

uint32_t f1_check_selfrep_upstream(const uint8_t prog[64], uint64_t epoch_seed, uint64_t index,
                                   uint64_t num_programs, bool bff_heads) {
    constexpr size_t kNumIters = 13;
    constexpr size_t kNumExtraGens = 4;
    uint8_t tapes[kNumIters][128] = {};
    uint64_t local_seed = splitmix64(num_programs * epoch_seed + index);

    for (size_t i = 0; i < kNumIters; ++i) {
        uint8_t noise[64];
        for (int j = 0; j < 64; ++j) {
            noise[j] = static_cast<uint8_t>(splitmix64(local_seed ^ splitmix64((i + 1) * 64 + j)) % 256);
        }
        uint8_t* tape = tapes[i];
        for (int j = 0; j < 64; ++j) {
            tape[j] = prog[j];
            tape[j + 64] = noise[j];
        }
        f1_evaluate_tape(tape, 8192, bff_heads);
        for (size_t g = 0; g < kNumExtraGens; ++g) {
            for (int j = 0; j < 64; ++j) {
                tape[j] = tape[j + 64];
                tape[j + 64] = noise[j];
            }
            f1_evaluate_tape(tape, 8192, bff_heads);
        }
    }
    uint32_t res[2] = {0, 0};
    for (int i = 0; i < 128; ++i) {
        for (size_t a = 0; a < kNumIters; ++a) {
            size_t count = 1;
            if (i < 64 && tapes[a][i] != prog[i]) continue;
            for (size_t b = a + 1; b < kNumIters; ++b) {
                if (tapes[a][i] == tapes[b][i]) count++;
            }
            if (count > kNumIters / 4) {
                res[i / 64]++;
                break;
            }
        }
    }
    return std::min(res[0], res[1]);
}

F1CausalRepReport f1_check_causal_selfrep(const uint8_t prog[64], uint64_t test_seed, bool bff_heads) {
    constexpr int kTrials = 8;
    constexpr int kGens = 3;

    auto is_bff_op = [](uint8_t c) -> bool {
        return c == '[' || c == ']' || c == '+' || c == '-' || c == '.' ||
               c == ',' || c == '<' || c == '>' || c == '{' || c == '}';
    };

    F1CausalRepReport rep{};
    uint32_t zeros = 0, nops = 0;
    for (int b = 0; b < 64; ++b) {
        if (prog[b] == 0) zeros++;
        if (!is_bff_op(prog[b])) nops++;
    }
    rep.zero_fraction = static_cast<double>(zeros) / 64.0;
    rep.nop_fraction = static_cast<double>(nops) / 64.0;

    auto run_chain = [&](const uint8_t init_prog[64], bool prog_on_left, uint32_t gen_out[3], bool& all_exact_64) -> uint32_t {
        uint32_t sum_gen[3] = {0, 0, 0};
        uint32_t exact_trials = 0;
        for (int t = 0; t < kTrials; ++t) {
            uint8_t cur[64];
            std::memcpy(cur, init_prog, 64);
            bool trial_exact = true;
            for (int g = 0; g < kGens; ++g) {
                // Use identical partner RNG stream across both orientations & parent-absent control
                uint8_t partner[64];
                for (int b = 0; b < 64; ++b) {
                    auto o = philox_domain(test_seed, static_cast<uint64_t>(t), static_cast<uint32_t>(g),
                                           0u, PURPOSE_INIT, static_cast<uint32_t>(b));
                    partner[b] = static_cast<uint8_t>(o.v[0] & 0xFFu);
                }
                uint8_t tape[128];
                if (prog_on_left) {
                    std::memcpy(tape, cur, 64);
                    std::memcpy(tape + 64, partner, 64);
                } else {
                    std::memcpy(tape, partner, 64);
                    std::memcpy(tape + 64, cur, 64);
                }
                f1_evaluate_tape(tape, 8192, bff_heads);
                if (prog_on_left) std::memcpy(cur, tape + 64, 64);
                else std::memcpy(cur, tape, 64);

                uint32_t match = 0;
                for (int b = 0; b < 64; ++b) if (cur[b] == prog[b]) match++;
                sum_gen[g] += match;
                if (match != 64) trial_exact = false;
            }
            if (trial_exact) exact_trials++;
        }
        for (int g = 0; g < 3; ++g) gen_out[g] = sum_gen[g] / kTrials;
        all_exact_64 = (exact_trials >= (kTrials / 2));
        return gen_out[2];
    };

    // Orientation-matched parent-absent controls using IDENTICAL fresh partners
    uint8_t ctrl_tape[64];
    for (int b = 0; b < 64; ++b) {
        auto o = philox_domain(test_seed ^ 0xA5A5A5A5ULL, 999, 0, 0, PURPOSE_INIT, static_cast<uint32_t>(b));
        ctrl_tape[b] = static_cast<uint8_t>(o.v[0] & 0xFFu);
    }
    uint32_t ctrl_gen_l[3] = {0, 0, 0}, ctrl_gen_r[3] = {0, 0, 0};
    bool ctrl_exact_l = false, ctrl_exact_r = false;
    uint32_t ctrl_l = run_chain(ctrl_tape, true, ctrl_gen_l, ctrl_exact_l);
    uint32_t ctrl_r = run_chain(ctrl_tape, false, ctrl_gen_r, ctrl_exact_r);
    rep.parent_absent_ctrl_bytes = std::max(ctrl_l, ctrl_r);

    rep.left_match_bytes = run_chain(prog, true, rep.left_gen_fidelity, rep.exact_full_copy_left);
    rep.right_match_bytes = run_chain(prog, false, rep.right_gen_fidelity, rep.exact_full_copy_right);

    rep.partial_16b_heuristic_left = (rep.left_match_bytes >= 16);
    rep.partial_16b_heuristic_right = (rep.right_match_bytes >= 16);

    // Exact copying is counted regardless of zero content; partial multi-gen heuristic requires nontriviality + >=24B over orientation-matched control
    uint32_t op_count = 64u - nops;
    bool nontrivial = (rep.zero_fraction < 0.75 && op_count >= 2);
    auto is_causal_daughter = [&](const uint32_t gf[3], bool exact, uint32_t ctrl_b) -> bool {
        if (exact && !ctrl_exact_l && !ctrl_exact_r) return true;
        if (!nontrivial) return false;
        return (gf[0] >= 32 && gf[1] >= 32 && gf[2] >= 32 && gf[2] >= ctrl_b + 24);
    };

    rep.functional_daughter_left = is_causal_daughter(rep.left_gen_fidelity, rep.exact_full_copy_left, ctrl_l);
    rep.functional_daughter_right = is_causal_daughter(rep.right_gen_fidelity, rep.exact_full_copy_right, ctrl_r);
    rep.both_orientations = (rep.functional_daughter_left && rep.functional_daughter_right);
    rep.left_only = (rep.functional_daughter_left && !rep.functional_daughter_right);
    rep.right_only = (!rep.functional_daughter_left && rep.functional_daughter_right);

    if (rep.exact_full_copy_left || rep.exact_full_copy_right) rep.classification = "exact_full_copy";
    else if (rep.zero_fraction >= 0.75) rep.classification = "zero_eraser";
    else if (op_count < 2) rep.classification = "neutral_nop";
    else if (rep.functional_daughter_left || rep.functional_daughter_right) rep.classification = "partial_multigen_candidate";
    else if (rep.partial_16b_heuristic_left || rep.partial_16b_heuristic_right) rep.classification = "partial_motif";
    else rep.classification = "none";
    return rep;
}

std::string f1_longitudinal_snapshot_json(const F1State& st, double wall_s, bool run_causal, uint32_t k_sample) {
    auto pt0 = std::chrono::steady_clock::now();
    std::unordered_set<uint64_t> uniq_tapes;
    uniq_tapes.reserve(st.n_cells / 2 + 16);
    uint64_t zero_bytes = 0, op_bytes = 0;
    // 8x8 spatial patch diversity (if 2D)
    uint32_t patch_uniq_sum = 0;
    uint32_t n_patches = 0;
    for (uint32_t c = 0; c < st.n_cells; ++c) {
        const uint8_t* p = st.tapes.data() + static_cast<size_t>(c) * 64;
        uniq_tapes.insert(fnv1a_64(p, 64));
        for (int b = 0; b < 64; ++b) {
            uint8_t v = p[b];
            if (v == 0) zero_bytes++;
            if (v == '[' || v == ']' || v == '+' || v == '-' || v == '.' ||
                v == ',' || v == '<' || v == '>' || v == '{' || v == '}') op_bytes++;
        }
    }
    if (st.grid_w >= 8 && st.grid_h >= 8) {
        uint32_t pw = st.grid_w / 8, ph = st.grid_h / 8;
        for (uint32_t py = 0; py < 8; ++py) {
            for (uint32_t px = 0; px < 8; ++px) {
                std::unordered_set<uint64_t> pu;
                uint32_t x0 = px * pw, y0 = py * ph;
                for (uint32_t dy = 0; dy < std::min(4u, ph); ++dy) {
                    for (uint32_t dx = 0; dx < std::min(4u, pw); ++dx) {
                        uint32_t cid = (y0 + dy) * st.grid_w + (x0 + dx);
                        pu.insert(fnv1a_64(st.tapes.data() + static_cast<size_t>(cid) * 64, 64));
                    }
                }
                patch_uniq_sum += static_cast<uint32_t>(pu.size());
                n_patches++;
            }
        }
    }

    uint32_t n_samp = run_causal ? std::min(k_sample, st.n_cells) : 0;
    uint32_t csr_ge5 = 0, exact_rep = 0, causal_left = 0, causal_right = 0, causal_both = 0;
    uint32_t partial_16b = 0, zero_erasers = 0, neutral_nops = 0;
    if (run_causal && n_samp > 0) {
        uint64_t ep_seed = cubff_seed_fn(st.seed, st.epoch);
        uint32_t side_s = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(n_samp))));
        for (uint32_t s = 0; s < n_samp; ++s) {
            uint32_t cid = (st.grid_w > 0 && st.grid_h > 0 && side_s * side_s == n_samp)
                ? (((s / side_s) * st.grid_h) / side_s) * st.grid_w + (((s % side_s) * st.grid_w) / side_s)
                : static_cast<uint32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % st.n_cells);
            const uint8_t* p = st.tapes.data() + static_cast<size_t>(cid) * 64;
            if (f1_check_selfrep_upstream(p, ep_seed, cid, st.n_cells, st.bff_heads) >= 5) csr_ge5++;
            auto cr = f1_check_causal_selfrep(p, st.seed ^ (st.epoch + s), st.bff_heads);
            if (cr.classification == "exact_full_copy") exact_rep++;
            if (cr.left_only) causal_left++;
            if (cr.right_only) causal_right++;
            if (cr.both_orientations) causal_both++;
            if (cr.partial_16b_heuristic_left || cr.partial_16b_heuristic_right) partial_16b++;
            if (cr.classification == "zero_eraser") zero_erasers++;
            if (cr.classification == "neutral_nop") neutral_nops++;
        }
    }
    double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
    double total_b = std::max(1.0, static_cast<double>(st.n_cells) * 64.0);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "{\"substrate\":\"F1\",\"epoch\":" << st.epoch
        << ",\"wall_s\":" << wall_s
        << ",\"probe_ms\":" << probe_ms
        << ",\"n_cells\":" << st.n_cells
        << ",\"unique_tapes\":" << uniq_tapes.size()
        << ",\"zero_byte_frac\":" << (static_cast<double>(zero_bytes) / total_b)
        << ",\"opcode_frac\":" << (static_cast<double>(op_bytes) / total_b)
        << ",\"nop_frac\":" << (1.0 - static_cast<double>(op_bytes) / total_b)
        << ",\"mean_patch_unique_16\":" << (n_patches > 0 ? static_cast<double>(patch_uniq_sum) / n_patches : 0.0)
        << ",\"cum_ops\":" << st.telem.ops
        << ",\"cum_fuel_exhaust\":" << st.telem.fuel_exhaust
        << ",\"cum_effective_edits\":" << st.telem.effective_edits
        << ",\"cum_mutations\":" << st.telem.mutations
        << ",\"cum_migrations\":" << st.telem.migrations
        << ",\"causal_k_sampled\":" << n_samp
        << ",\"upstream_checkselfrep_ge5\":" << csr_ge5
        << ",\"causal_exact_full_copy\":" << exact_rep
        << ",\"causal_left_only\":" << causal_left
        << ",\"causal_right_only\":" << causal_right
        << ",\"causal_both\":" << causal_both
        << ",\"heuristic_partial_16b\":" << partial_16b
        << ",\"sampled_zero_erasers\":" << zero_erasers
        << ",\"sampled_neutral_nops\":" << neutral_nops
        << "}";
    return oss.str();
}

void f1_spatial_scramble(F1State& st, uint64_t scramble_seed) {
    for (uint32_t i = st.n_cells; i-- > 1;) {
        auto o = philox_domain(scramble_seed, st.epoch, 0, i, PURPOSE_SCRAMBLE, 0);
        uint32_t j = o.v[0] % (i + 1);
        if (i != j) {
            uint8_t tmp[64];
            std::memcpy(tmp, st.tapes.data() + static_cast<size_t>(i) * 64, 64);
            std::memcpy(st.tapes.data() + static_cast<size_t>(i) * 64,
                        st.tapes.data() + static_cast<size_t>(j) * 64, 64);
            std::memcpy(st.tapes.data() + static_cast<size_t>(j) * 64, tmp, 64);
            std::swap(st.prov[i], st.prov[j]);
        }
    }
}

// ============================================================================
// F3 Operator Chemistry (FP32 & FP64 Reference)
// ============================================================================

void f3_init(F3State& st) {
    st.act.resize(static_cast<size_t>(st.n_cells) * kActDim);
    st.ops.resize(static_cast<size_t>(st.n_cells) * kF3Slots);
    st.theta.resize(static_cast<size_t>(st.n_cells) * kF3Slots);
    st.meta.resize(st.n_cells);
    st.reg.resize(st.n_cells);
    st.epoch = 0;
    st.telem = F3Telemetry{};

    generate_f3_operator_bank(st.seed, st.bank_fp16, st.bank_fp32, &st.bank_post_quant_sigma);

    for (uint32_t c = 0; c < st.n_cells; ++c) {
        for (uint32_t k = 0; k < kF3Slots; ++k) {
            auto o = philox_domain(st.seed, 0, 0, c, PURPOSE_INIT, k);
            st.act[static_cast<size_t>(c) * kActDim + k] = u32_to_signed_float(o.v[0]) * 0.5f;
            st.ops[static_cast<size_t>(c) * kF3Slots + k] = o.v[1];
            st.theta[static_cast<size_t>(c) * kF3Slots + k] = u32_to_signed_float(o.v[2]) * 0.25f;
        }
        st.meta[c] = CellMetaF3{
            kRInitMicro, 0u, static_cast<uint64_t>(c) + 1ULL, 0ULL, 0u, 0u
        };
        // Candidate Base C static overlapping windows (4 regions max, normalized weights)
        uint32_t x = (st.grid_w > 0) ? (c % st.grid_w) : 0;
        uint32_t y = (st.grid_w > 0) ? (c / st.grid_w) : 0;
        uint32_t rx = x / 16;
        uint32_t ry = y / 16;
        st.reg[c].region_id[0] = ry * 64 + rx;
        st.reg[c].region_id[1] = ry * 64 + ((rx + 1) % std::max(1u, st.grid_w / 16));
        st.reg[c].region_id[2] = ((ry + 1) % std::max(1u, st.grid_h / 16)) * 64 + rx;
        st.reg[c].region_id[3] = 0xFFFFFFFFu;
        st.reg[c].q[0] = 0.5f;
        st.reg[c].q[1] = 0.25f;
        st.reg[c].q[2] = 0.25f;
        st.reg[c].q[3] = 0.0f;
    }
    st.initial_total_r = static_cast<int64_t>(st.n_cells) * static_cast<int64_t>(kRInitMicro);
}

void f3_build_vn_pairs(uint32_t grid_w, uint32_t grid_h, uint32_t phase, bool open_boundary,
                       std::vector<uint32_t>& pair_idx) {
    if (!open_boundary && ((grid_w & 1u) != 0 || (grid_h & 1u) != 0)) {
        throw std::invalid_argument("f3_build_vn_pairs periodic mode requires even grid_w and grid_h");
    }
    pair_idx.clear();
    pair_idx.reserve(static_cast<size_t>(grid_w) * grid_h);
    uint32_t p = phase & 3u;

    if (p == 0 || p == 1) {
        uint32_t x_start = p;
        for (uint32_t y = 0; y < grid_h; ++y) {
            for (uint32_t x = x_start; x < grid_w; x += 2) {
                uint32_t x1 = x + 1;
                if (x1 >= grid_w) {
                    if (open_boundary) continue;
                    x1 = 0;
                }
                pair_idx.push_back(y * grid_w + x);
                pair_idx.push_back(y * grid_w + x1);
            }
        }
    } else {
        uint32_t y_start = p - 2;
        for (uint32_t y = y_start; y < grid_h; y += 2) {
            uint32_t y1 = y + 1;
            if (y1 >= grid_h) {
                if (open_boundary) continue;
                y1 = 0;
            }
            for (uint32_t x = 0; x < grid_w; ++x) {
                pair_idx.push_back(y * grid_w + x);
                pair_idx.push_back(y1 * grid_w + x);
            }
        }
    }
}

void f3_step_epoch_cpu(F3State& st, int fixed_phase, int num_threads) {
    uint32_t phase = (fixed_phase >= 0)
        ? (static_cast<uint32_t>(fixed_phase) & 3u)
        : select_permuted_phase(st.seed, st.epoch, 4);

    std::vector<uint32_t> pair_idx;
    f3_build_vn_pairs(st.grid_w, st.grid_h, phase, st.open_boundary, pair_idx);
    const uint32_t num_pairs = static_cast<uint32_t>(pair_idx.size() / 2);

    if (num_threads < 1) num_threads = 1;
    if (static_cast<uint32_t>(num_threads) > num_pairs) num_threads = std::max(1u, num_pairs);

    std::vector<F3Telemetry> local_telem(static_cast<size_t>(num_threads));

    auto pair_worker = [&](int tid) {
        uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(tid) * num_pairs) / num_threads);
        uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(tid + 1) * num_pairs) / num_threads);
        F3Telemetry& lt = local_telem[static_cast<size_t>(tid)];

        for (uint32_t p = begin; p < end; ++p) {
            uint32_t c_id[2] = {pair_idx[2 * p], pair_idx[2 * p + 1]};

            float a_pre[2][16];
            float a_work[2][16];
            uint32_t P_pre[2][16];
            uint32_t P_work[2][16];
            float th_pre[2][16];
            float th_work[2][16];
            int32_t r_rem[2];
            float W[2][16];

            // Write intents emitted by cell s targeting partner (1-s)
            bool has_write[2][16];
            uint32_t write_P[2][16];
            float write_th[2][16];

            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                std::memcpy(a_pre[s], st.act.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
                std::memcpy(a_work[s], a_pre[s], 16 * sizeof(float));
                std::memcpy(P_pre[s], st.ops.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(uint32_t));
                std::memcpy(P_work[s], P_pre[s], 16 * sizeof(uint32_t));
                std::memcpy(th_pre[s], st.theta.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
                std::memcpy(th_work[s], th_pre[s], 16 * sizeof(float));
                r_rem[s] = st.meta[cid].r_micro;
                for (int c = 0; c < 16; ++c) {
                    W[s][c] = 0.0f;
                    has_write[s][c] = false;
                    write_P[s][c] = 0u;
                    write_th[s][c] = 0.0f;
                }
            }

            // Sequential local slot evaluation k = 0..15 for each participant independently
            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                for (uint32_t k = 0; k < kF3Slots; ++k) {
                    uint32_t w = P_pre[s][k];
                    uint32_t op = f3_op_id(w);
                    if (!st.mutable_ops && (op == OP_WRITE || op == OP_MUTATE_PARAM)) {
                        op = OP_NOP;
                    }
                    uint32_t src = f3_src(w);
                    uint32_t dst = f3_dst(w);
                    uint32_t param_idx = f3_param_idx(w);
                    uint32_t gain_q = f3_gain_q(w);
                    uint32_t gate_ch = f3_gate_ch(w);
                    uint32_t mode_flag = f3_mode_flag(w);

                    float alpha_s = (static_cast<float>(gain_q) - 128.0f) * (1.0f / 128.0f);
                    float alpha_pos = static_cast<float>(gain_q) * (1.0f / 255.0f);

                    switch (op) {
                        case OP_NOP:
                            break;
                        case OP_MIX: {
                            float val = a_work[s][dst]
                                      + 0.5f * alpha_s * (a_work[s][src] - a_work[s][dst])
                                      + 0.1f * th_work[s][dst];
                            if (!std::isfinite(val)) {
                                lt.safety_flags |= kSafetyNonFinite;
                                val = 0.0f;
                            }
                            a_work[s][dst] = clamp_f32(val, -kActBound, kActBound, lt.clip_count, lt.clipped_delta_micro);
                            break;
                        }
                        case OP_GATE: {
                            float g = sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                            float val = a_work[s][dst] * g;
                            if (!std::isfinite(val)) {
                                lt.safety_flags |= kSafetyNonFinite;
                                val = 0.0f;
                            }
                            a_work[s][dst] = val;
                            break;
                        }
                        case OP_PROJ_LR: {
                            if (r_rem[s] >= kCostProjLR) {
                                r_rem[s] -= kCostProjLR;
                                lt.r_debit += kCostProjLR;
                                lt.proj_lr_ops++;

                                const float* op_data = st.bank_fp32.data() + static_cast<size_t>(param_idx & 7u) * kF3OpFloats;
                                const float* U = op_data;
                                const float* V = op_data + 64;
                                const float* b = op_data + 128;

                                float proj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                for (int r = 0; r < 4; ++r) {
                                    float acc = 0.0f;
                                    for (int i = 0; i < 16; ++i) {
                                        acc += V[i * 4 + r] * a_work[s][i];
                                    }
                                    if (!std::isfinite(acc)) {
                                        lt.safety_flags |= kSafetyNonFinite;
                                        acc = 0.0f;
                                    }
                                    proj[r] = acc;
                                }
                                float next_a[16];
                                for (int i = 0; i < 16; ++i) {
                                    float uv = 0.0f;
                                    for (int r = 0; r < 4; ++r) {
                                        uv += U[i * 4 + r] * proj[r];
                                    }
                                    float val = a_work[s][i] + uv + b[i];
                                    if (!std::isfinite(val)) {
                                        lt.safety_flags |= kSafetyNonFinite;
                                        val = 0.0f;
                                    }
                                    next_a[i] = clamp_f32(val, -kActBound, kActBound, lt.clip_count, lt.clipped_delta_micro);
                                }
                                std::memcpy(a_work[s], next_a, 16 * sizeof(float));
                            }
                            break;
                        }
                        case OP_DIFFUSE_NBR: {
                            if (r_rem[s] >= kCostDiffuse) {
                                r_rem[s] -= kCostDiffuse;
                                lt.r_debit += kCostDiffuse;
                                lt.diffuse_ops++;
                                W[s][src] += 0.25f * alpha_pos;
                                if (!std::isfinite(W[s][src])) {
                                    lt.safety_flags |= kSafetyNonFinite;
                                    W[s][src] = 0.0f;
                                }
                            }
                            break;
                        }
                        case OP_SUPPRESS: {
                            float sup = 1.0f - 0.5f * sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                            float val = a_work[s][dst] * sup;
                            if (!std::isfinite(val)) {
                                lt.safety_flags |= kSafetyNonFinite;
                                val = 0.0f;
                            }
                            a_work[s][dst] = val;
                            break;
                        }
                        case OP_WRITE: {
                            // Gate-first check: if gate fails, zero debit!
                            if (a_work[s][gate_ch] > 0.0f) {
                                lt.write_attempts++;
                                if (mode_flag == 0) {
                                    // WRITE_BLOCK4
                                    if (r_rem[s] >= kCostWriteBlock4) {
                                        r_rem[s] -= kCostWriteBlock4;
                                        lt.r_debit += kCostWriteBlock4;
                                        lt.write_commits++;
                                        uint32_t blk = (dst >> 2) & 3u;
                                        uint32_t base_slot = blk * 4u;
                                        for (uint32_t m = 0; m < 4; ++m) {
                                            uint32_t sl = base_slot + m;
                                            has_write[s][sl] = true;
                                            write_P[s][sl] = P_pre[s][sl];
                                            write_th[s][sl] = th_pre[s][sl];
                                        }
                                    }
                                } else {
                                    // WRITE_SLOT
                                    if (r_rem[s] >= kCostWriteSlot) {
                                        r_rem[s] -= kCostWriteSlot;
                                        lt.r_debit += kCostWriteSlot;
                                        lt.write_commits++;
                                        has_write[s][dst] = true;
                                        write_P[s][dst] = P_pre[s][src];
                                        write_th[s][dst] = th_pre[s][src];
                                    }
                                }
                            }
                            break;
                        }
                        case OP_MUTATE_PARAM: {
                            if (r_rem[s] >= kCostMutateParam) {
                                r_rem[s] -= kCostMutateParam;
                                lt.r_debit += kCostMutateParam;
                                lt.mut_param_ops++;
                                auto o = philox_domain(st.seed, st.epoch, phase, cid, PURPOSE_F3_MUT_PARAM, k);
                                float eta = u32_to_signed_float(o.v[0]);
                                float val = th_work[s][dst] + 0.1f * eta;
                                if (!std::isfinite(val)) {
                                    lt.safety_flags |= kSafetyNonFinite;
                                    val = 0.0f;
                                }
                                if (val < -kThetaBound) val = -kThetaBound;
                                if (val > kThetaBound) val = kThetaBound;
                                th_work[s][dst] = val;
                            }
                            break;
                        }
                    }
                    if (r_rem[s] < 0) {
                        lt.safety_flags |= kSafetyUnderflow;
                    }
                }
            }

            // Step 3: Pair-reduced bounded transport commit (ONE antisymmetric flux per channel)
            for (int c = 0; c < 16; ++c) {
                float w_pair = W[0][c] + W[1][c];
                float w_eff = (w_pair > kDiffuseCap) ? kDiffuseCap : w_pair;
                float delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
                float v0 = a_work[0][c] + delta;
                float v1 = a_work[1][c] - delta;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    lt.safety_flags |= kSafetyNonFinite;
                    if (!std::isfinite(v0)) v0 = 0.0f;
                    if (!std::isfinite(v1)) v1 = 0.0f;
                }
                a_work[0][c] = clamp_f32(v0, -kActBound, kActBound, lt.clip_count, lt.clipped_delta_micro);
                a_work[1][c] = clamp_f32(v1, -kActBound, kActBound, lt.clip_count, lt.clipped_delta_micro);
                if (st.act_clamp) {
                    a_work[0][c] = 0.0f;
                    a_work[1][c] = 0.0f;
                }
            }

            // Code/Param commit: incoming partner write intent overrides self MUTATE_PARAM
            for (int s = 0; s < 2; ++s) {
                int partner = 1 - s;
                uint32_t cid = c_id[s];
                uint32_t edits = 0;
                for (uint32_t sl = 0; sl < kF3Slots; ++sl) {
                    if (has_write[partner][sl]) {
                        uint32_t old_op = f3_op_id(P_work[s][sl]);
                        uint32_t new_op = f3_op_id(write_P[partner][sl]);
                        if (P_work[s][sl] != write_P[partner][sl] || th_work[s][sl] != write_th[partner][sl]) {
                            edits++;
                            lt.effective_slot_edits++;
                            if (old_op != OP_NOP && new_op == OP_NOP) lt.destructive_writes++;
                            if (old_op == OP_NOP && new_op != OP_NOP) lt.constructive_writes++;
                        }
                        P_work[s][sl] = write_P[partner][sl];
                        th_work[s][sl] = write_th[partner][sl];
                    }
                }
                if (edits > 0) {
                    st.meta[cid].edit_count += edits;
                    st.meta[cid].parent_id = st.meta[c_id[partner]].lineage_id;
                }

                // Exact integer resource commit: dissip = r_rem / 200
                int32_t dissip = r_rem[s] / kRDissipDivisor;
                int32_t cand = r_rem[s] - dissip + kRInflowMicro;
                int32_t overflow = (cand > kRMaxMicro) ? (cand - kRMaxMicro) : 0;
                int32_t r_new = (cand > kRMaxMicro) ? kRMaxMicro : cand;
                if (r_new < 0) lt.safety_flags |= kSafetyUnderflow;

                lt.r_dissip += static_cast<uint64_t>(dissip);
                lt.r_inflow += static_cast<uint64_t>(kRInflowMicro);
                lt.r_overflow += static_cast<uint64_t>(overflow);

                st.meta[cid].r_micro = r_new;
                std::memcpy(st.act.data() + static_cast<size_t>(cid) * 16, a_work[s], 16 * sizeof(float));
                std::memcpy(st.ops.data() + static_cast<size_t>(cid) * 16, P_work[s], 16 * sizeof(uint32_t));
                std::memcpy(st.theta.data() + static_cast<size_t>(cid) * 16, th_work[s], 16 * sizeof(float));
            }
        }
    };

    if (num_threads == 1) {
        pair_worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));
        for (int t = 0; t < num_threads; ++t) threads.emplace_back(pair_worker, t);
        for (auto& th : threads) th.join();
    }

    for (const auto& lt : local_telem) {
        st.telem.r_debit += lt.r_debit;
        st.telem.r_dissip += lt.r_dissip;
        st.telem.r_inflow += lt.r_inflow;
        st.telem.r_overflow += lt.r_overflow;
        st.telem.clip_count += lt.clip_count;
        st.telem.clipped_delta_micro += lt.clipped_delta_micro;
        st.telem.write_attempts += lt.write_attempts;
        st.telem.write_commits += lt.write_commits;
        st.telem.effective_slot_edits += lt.effective_slot_edits;
        st.telem.destructive_writes += lt.destructive_writes;
        st.telem.constructive_writes += lt.constructive_writes;
        st.telem.mut_param_ops += lt.mut_param_ops;
        st.telem.diffuse_ops += lt.diffuse_ops;
        st.telem.proj_lr_ops += lt.proj_lr_ops;
        st.telem.safety_flags |= lt.safety_flags;
    }

    // Step 4: Post-commit exogenous mutation (independent per cell & slot)
    if (st.mutable_ops && st.mut_prob_u32 > 0) {
        uint64_t post_muts = 0;
        for (uint32_t cid = 0; cid < st.n_cells; ++cid) {
            for (uint32_t k = 0; k < kF3Slots; ++k) {
                auto o = philox_domain(st.seed, st.epoch, phase, cid, PURPOSE_F3_POST_MUT, k);
                if (o.v[0] < st.mut_prob_u32) {
                    post_muts++;
                    if (o.v[1] & 1u) {
                        // Replace 1 uniformly chosen bit-field of P_i[k]
                        uint32_t field = o.v[2] % 7u;
                        uint32_t w = st.ops[static_cast<size_t>(cid) * 16 + k];
                        uint32_t draw = o.v[3];
                        switch (field) {
                            case 0: w = (w & ~0x7u) | (draw & 0x7u); break;
                            case 1: w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3); break;
                            case 2: w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7); break;
                            case 3: w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11); break;
                            case 4: w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19); break;
                            case 5: w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27); break;
                            case 6: w = (w & ~(0x1u << 31)) | ((draw & 0x1u) << 31); break;
                        }
                        st.ops[static_cast<size_t>(cid) * 16 + k] = w;
                    } else {
                        // Add U(-0.25, +0.25) to theta_i[k]
                        float d = u32_to_signed_float(o.v[2]) * 0.25f;
                        float nv = st.theta[static_cast<size_t>(cid) * 16 + k] + d;
                        if (nv < -kThetaBound) nv = -kThetaBound;
                        if (nv > kThetaBound) nv = kThetaBound;
                        st.theta[static_cast<size_t>(cid) * 16 + k] = nv;
                    }
                }
            }
        }
        st.telem.post_mutations += post_muts;
    }

    st.telem.epochs++;
    st.telem.encounters += num_pairs;
    st.epoch++;
}

void f3_step_epoch_cpu_fp64(F3State& st, std::vector<double>& act64, std::vector<double>& theta64, int fixed_phase) {
    uint32_t phase = (fixed_phase >= 0)
        ? (static_cast<uint32_t>(fixed_phase) & 3u)
        : select_permuted_phase(st.seed, st.epoch, 4);

    std::vector<uint32_t> pair_idx;
    f3_build_vn_pairs(st.grid_w, st.grid_h, phase, st.open_boundary, pair_idx);
    const uint32_t num_pairs = static_cast<uint32_t>(pair_idx.size() / 2);

    for (uint32_t p = 0; p < num_pairs; ++p) {
        uint32_t c_id[2] = {pair_idx[2 * p], pair_idx[2 * p + 1]};
        double a_pre[2][16], a_work[2][16];
        uint32_t P_pre[2][16], P_work[2][16];
        double th_pre[2][16], th_work[2][16];
        int32_t r_rem[2];
        double W[2][16];
        bool has_write[2][16];
        uint32_t write_P[2][16];
        double write_th[2][16];

        for (int s = 0; s < 2; ++s) {
            uint32_t cid = c_id[s];
            for (int c = 0; c < 16; ++c) {
                a_pre[s][c] = a_work[s][c] = act64[static_cast<size_t>(cid) * 16 + c];
                P_pre[s][c] = P_work[s][c] = st.ops[static_cast<size_t>(cid) * 16 + c];
                th_pre[s][c] = th_work[s][c] = theta64[static_cast<size_t>(cid) * 16 + c];
                W[s][c] = 0.0;
                has_write[s][c] = false;
                write_P[s][c] = 0u;
                write_th[s][c] = 0.0;
            }
            r_rem[s] = st.meta[cid].r_micro;
        }

        for (int s = 0; s < 2; ++s) {
            uint32_t cid = c_id[s];
            for (uint32_t k = 0; k < kF3Slots; ++k) {
                uint32_t w = P_pre[s][k];
                uint32_t op = f3_op_id(w);
                if (!st.mutable_ops && (op == OP_WRITE || op == OP_MUTATE_PARAM)) op = OP_NOP;
                uint32_t src = f3_src(w);
                uint32_t dst = f3_dst(w);
                uint32_t param_idx = f3_param_idx(w);
                uint32_t gain_q = f3_gain_q(w);
                uint32_t gate_ch = f3_gate_ch(w);
                uint32_t mode_flag = f3_mode_flag(w);
                double alpha_s = (static_cast<double>(gain_q) - 128.0) / 128.0;
                double alpha_pos = static_cast<double>(gain_q) / 255.0;

                switch (op) {
                    case OP_NOP: break;
                    case OP_MIX: {
                        double val = a_work[s][dst] + 0.5 * alpha_s * (a_work[s][src] - a_work[s][dst]) + 0.1 * th_work[s][dst];
                        a_work[s][dst] = clamp_f64(val, -4.0, 4.0);
                        break;
                    }
                    case OP_GATE:
                        a_work[s][dst] *= sigmoid_f64(2.0 * alpha_s * a_work[s][src]);
                        break;
                    case OP_PROJ_LR:
                        if (r_rem[s] >= kCostProjLR) {
                            r_rem[s] -= kCostProjLR;
                            const float* op_data = st.bank_fp32.data() + static_cast<size_t>(param_idx & 7u) * kF3OpFloats;
                            const float* U = op_data;
                            const float* V = op_data + 64;
                            const float* b = op_data + 128;
                            double proj[4] = {};
                            for (int r = 0; r < 4; ++r) {
                                for (int i = 0; i < 16; ++i) proj[r] += static_cast<double>(V[i * 4 + r]) * a_work[s][i];
                            }
                            double next_a[16];
                            for (int i = 0; i < 16; ++i) {
                                double uv = 0.0;
                                for (int r = 0; r < 4; ++r) uv += static_cast<double>(U[i * 4 + r]) * proj[r];
                                next_a[i] = clamp_f64(a_work[s][i] + uv + static_cast<double>(b[i]), -4.0, 4.0);
                            }
                            for (int i = 0; i < 16; ++i) a_work[s][i] = next_a[i];
                        }
                        break;
                    case OP_DIFFUSE_NBR:
                        if (r_rem[s] >= kCostDiffuse) {
                            r_rem[s] -= kCostDiffuse;
                            W[s][src] += 0.25 * alpha_pos;
                        }
                        break;
                    case OP_SUPPRESS:
                        a_work[s][dst] *= (1.0 - 0.5 * sigmoid_f64(2.0 * alpha_s * a_work[s][src]));
                        break;
                    case OP_WRITE:
                        if (a_work[s][gate_ch] > 0.0) {
                            if (mode_flag == 0 && r_rem[s] >= kCostWriteBlock4) {
                                r_rem[s] -= kCostWriteBlock4;
                                uint32_t base_slot = ((dst >> 2) & 3u) * 4u;
                                for (uint32_t m = 0; m < 4; ++m) {
                                    has_write[s][base_slot + m] = true;
                                    write_P[s][base_slot + m] = P_pre[s][base_slot + m];
                                    write_th[s][base_slot + m] = th_pre[s][base_slot + m];
                                }
                            } else if (mode_flag == 1 && r_rem[s] >= kCostWriteSlot) {
                                r_rem[s] -= kCostWriteSlot;
                                has_write[s][dst] = true;
                                write_P[s][dst] = P_pre[s][src];
                                write_th[s][dst] = th_pre[s][src];
                            }
                        }
                        break;
                    case OP_MUTATE_PARAM:
                        if (r_rem[s] >= kCostMutateParam) {
                            r_rem[s] -= kCostMutateParam;
                            auto o = philox_domain(st.seed, st.epoch, phase, cid, PURPOSE_F3_MUT_PARAM, k);
                            double eta = static_cast<double>(u32_to_signed_float(o.v[0]));
                            th_work[s][dst] = clamp_f64(th_work[s][dst] + 0.1 * eta, -2.0, 2.0);
                        }
                        break;
                }
            }
        }

        for (int c = 0; c < 16; ++c) {
            double w_eff = std::min(W[0][c] + W[1][c], 0.5);
            double delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
            a_work[0][c] = clamp_f64(a_work[0][c] + delta, -4.0, 4.0);
            a_work[1][c] = clamp_f64(a_work[1][c] - delta, -4.0, 4.0);
        }

        for (int s = 0; s < 2; ++s) {
            int partner = 1 - s;
            uint32_t cid = c_id[s];
            for (uint32_t sl = 0; sl < kF3Slots; ++sl) {
                if (has_write[partner][sl]) {
                    P_work[s][sl] = write_P[partner][sl];
                    th_work[s][sl] = write_th[partner][sl];
                }
            }
            int32_t dissip = r_rem[s] / kRDissipDivisor;
            int32_t cand = r_rem[s] - dissip + kRInflowMicro;
            st.meta[cid].r_micro = (cand > kRMaxMicro) ? kRMaxMicro : cand;
            for (int c = 0; c < 16; ++c) {
                act64[static_cast<size_t>(cid) * 16 + c] = a_work[s][c];
                st.ops[static_cast<size_t>(cid) * 16 + c] = P_work[s][c];
                theta64[static_cast<size_t>(cid) * 16 + c] = th_work[s][c];
            }
        }
    }

    if (st.mutable_ops && st.mut_prob_u32 > 0) {
        for (uint32_t cid = 0; cid < st.n_cells; ++cid) {
            for (uint32_t k = 0; k < kF3Slots; ++k) {
                auto o = philox_domain(st.seed, st.epoch, phase, cid, PURPOSE_F3_POST_MUT, k);
                if (o.v[0] < st.mut_prob_u32) {
                    if (o.v[1] & 1u) {
                        uint32_t field = o.v[2] % 7u;
                        uint32_t w = st.ops[static_cast<size_t>(cid) * 16 + k];
                        uint32_t draw = o.v[3];
                        switch (field) {
                            case 0: w = (w & ~0x7u) | (draw & 0x7u); break;
                            case 1: w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3); break;
                            case 2: w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7); break;
                            case 3: w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11); break;
                            case 4: w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19); break;
                            case 5: w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27); break;
                            case 6: w = (w & ~(0x1u << 31)) | ((draw & 0x1u) << 31); break;
                        }
                        st.ops[static_cast<size_t>(cid) * 16 + k] = w;
                    } else {
                        double d = static_cast<double>(u32_to_signed_float(o.v[2])) * 0.25;
                        theta64[static_cast<size_t>(cid) * 16 + k] = clamp_f64(theta64[static_cast<size_t>(cid) * 16 + k] + d, -2.0, 2.0);
                    }
                }
            }
        }
    }
    st.epoch++;
}

int64_t f3_conservation_residual(const F3State& st) {
    int64_t total_r = 0;
    for (const auto& m : st.meta) total_r += static_cast<int64_t>(m.r_micro);
    int64_t expected = st.initial_total_r
                     + static_cast<int64_t>(st.telem.r_inflow)
                     - static_cast<int64_t>(st.telem.r_debit)
                     - static_cast<int64_t>(st.telem.r_dissip)
                     - static_cast<int64_t>(st.telem.r_overflow);
    return total_r - expected;
}

F3FunctionalProbeSummary f3_run_functional_probes(const F3State& st, uint32_t k_sample, uint64_t probe_seed) {
    // 8 standardized read-only input activation patterns
    float probes[8][16] = {};
    for (int i = 0; i < 16; ++i) {
        probes[0][i] = 0.0f;                                   // zero
        probes[1][i] = (i == 0) ? 1.0f : 0.0f;                 // impulse ch0
        probes[2][i] = (i == 7) ? -1.0f : 0.0f;                // impulse ch7
        probes[3][i] = 0.5f;                                   // uniform +0.5
        probes[4][i] = -0.5f;                                  // uniform -0.5
        probes[5][i] = (i % 2 == 0) ? 1.0f : -1.0f;            // alternating
        probes[6][i] = static_cast<float>(i - 8) / 8.0f;       // linear ramp
        auto o = philox_domain(probe_seed, 0, 0, static_cast<uint32_t>(i), PURPOSE_INIT, 0);
        probes[7][i] = u32_to_signed_float(o.v[0]);            // fixed pseudo-random
    }

    uint32_t n_samp = std::min(k_sample, st.n_cells);
    F3FunctionalProbeSummary sum{};
    sum.n_sampled = n_samp;
    if (n_samp == 0) return sum;

    std::vector<double> deltas;
    deltas.reserve(static_cast<size_t>(n_samp) * 8);
    std::unordered_set<uint64_t> fingerprints;
    double sum_out_norm = 0.0;
    uint64_t total_clips = 0;
    uint64_t total_evals = 0;

    uint32_t side_s = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(n_samp))));
    for (uint32_t s = 0; s < n_samp; ++s) {
        uint32_t cid = 0;
        if (st.grid_w > 0 && st.grid_h > 0 && side_s * side_s == n_samp) {
            uint32_t sx = s % side_s;
            uint32_t sy = s / side_s;
            uint32_t gx = (sx * st.grid_w) / side_s;
            uint32_t gy = (sy * st.grid_h) / side_s;
            cid = gy * st.grid_w + gx;
        } else {
            cid = static_cast<uint32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % st.n_cells);
        }
        const uint32_t* P = st.ops.data() + static_cast<size_t>(cid) * 16;
        const float* th = st.theta.data() + static_cast<size_t>(cid) * 16;

        uint64_t fp_hash = 14695981039346656037ULL;
        for (int p = 0; p < 8; ++p) {
            float a[16];
            std::memcpy(a, probes[p], 16 * sizeof(float));
            int32_t r_rem = kRInitMicro;
            uint64_t clips = 0, cdelta = 0;
            for (uint32_t k = 0; k < kF3Slots; ++k) {
                uint32_t w = P[k];
                uint32_t op = f3_op_id(w);
                uint32_t src = f3_src(w);
                uint32_t dst = f3_dst(w);
                uint32_t param_idx = f3_param_idx(w);
                uint32_t gain_q = f3_gain_q(w);
                float alpha_s = (static_cast<float>(gain_q) - 128.0f) * (1.0f / 128.0f);
                switch (op) {
                    case OP_MIX: {
                        float val = a[dst] + 0.5f * alpha_s * (a[src] - a[dst]) + 0.1f * th[dst];
                        a[dst] = clamp_f32(val, -kActBound, kActBound, clips, cdelta);
                        break;
                    }
                    case OP_GATE:
                        a[dst] *= sigmoid_f32(2.0f * alpha_s * a[src]);
                        break;
                    case OP_PROJ_LR:
                        if (r_rem >= kCostProjLR) {
                            r_rem -= kCostProjLR;
                            const float* op_data = st.bank_fp32.data() + static_cast<size_t>(param_idx & 7u) * kF3OpFloats;
                            const float* U = op_data;
                            const float* V = op_data + 64;
                            const float* b = op_data + 128;
                            float proj[4] = {};
                            for (int r = 0; r < 4; ++r)
                                for (int i = 0; i < 16; ++i) proj[r] += V[i * 4 + r] * a[i];
                            float next_a[16];
                            for (int i = 0; i < 16; ++i) {
                                float uv = 0.0f;
                                for (int r = 0; r < 4; ++r) uv += U[i * 4 + r] * proj[r];
                                next_a[i] = clamp_f32(a[i] + uv + b[i], -kActBound, kActBound, clips, cdelta);
                            }
                            std::memcpy(a, next_a, 16 * sizeof(float));
                        }
                        break;
                    case OP_SUPPRESS:
                        a[dst] *= (1.0f - 0.5f * sigmoid_f32(2.0f * alpha_s * a[src]));
                        break;
                    default:
                        break;
                }
            }
            double d2 = 0.0, n2 = 0.0;
            for (int i = 0; i < 16; ++i) {
                double diff = static_cast<double>(a[i]) - static_cast<double>(probes[p][i]);
                d2 += diff * diff;
                n2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                int32_t q = static_cast<int32_t>(std::llround(a[i] * 100.0f));
                fp_hash ^= static_cast<uint64_t>(static_cast<uint32_t>(q));
                fp_hash *= 1099511628211ULL;
            }
            deltas.push_back(std::sqrt(d2));
            sum_out_norm += std::sqrt(n2);
            if (clips > 0) total_clips++;
            total_evals++;
        }
        fingerprints.insert(fp_hash);
    }

    double mean = 0.0;
    for (double d : deltas) mean += d;
    mean /= static_cast<double>(deltas.size());
    double var = 0.0;
    for (double d : deltas) var += (d - mean) * (d - mean);
    var /= static_cast<double>(deltas.size());

    sum.mean_l2_delta = mean;
    sum.std_l2_delta = std::sqrt(var);
    sum.unique_fingerprint_ratio = static_cast<double>(fingerprints.size()) / static_cast<double>(n_samp);
    sum.mean_output_norm = sum_out_norm / static_cast<double>(total_evals);
    sum.clip_fraction = static_cast<double>(total_clips) / static_cast<double>(total_evals);
    return sum;
}

F3PairedProbeSummary f3_run_paired_encounter_probe(const F3State& st, uint32_t k_sample, uint64_t probe_seed) {
    F3PairedProbeSummary sum{};
    uint32_t n_samp = std::min(k_sample, st.n_cells);
    sum.n_sampled = n_samp;
    if (n_samp == 0) return sum;

    std::unordered_set<uint64_t> code_fps, param_fps;
    double sum_in_delta = 0.0, sum_fix_delta = 0.0;
    uint64_t write_commit_cells = 0, eff_edit_cells = 0;
    uint64_t total_debit = 0;
    int64_t max_abs_dr = 0;

    uint32_t side_s = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(n_samp))));
    for (uint32_t s = 0; s < n_samp; ++s) {
        uint32_t cid = (st.grid_w > 0 && st.grid_h > 0 && side_s * side_s == n_samp)
            ? (((s / side_s) * st.grid_h) / side_s) * st.grid_w + (((s % side_s) * st.grid_w) / side_s)
            : static_cast<uint32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % st.n_cells);

        code_fps.insert(fnv1a_64(st.ops.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(uint32_t)));
        param_fps.insert(fnv1a_64(st.theta.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float)));

        auto run_pair = [&](bool active_partner, bool mutable_flag) -> F3State {
            F3State mini{};
            mini.n_cells = 2; mini.grid_w = 2; mini.grid_h = 1;
            mini.seed = probe_seed ^ cid;
            mini.mutable_ops = mutable_flag;
            mini.open_boundary = true;
            mini.mut_prob_u32 = 0; // zero exogenous mutation during read-only probe
            mini.act.assign(32, 0.0f);
            mini.ops.assign(32, 0u);
            mini.theta.assign(32, 0.0f);
            mini.meta.resize(2);
            mini.reg.resize(2);
            mini.bank_fp16 = st.bank_fp16;
            mini.bank_fp32 = st.bank_fp32;
            mini.initial_total_r = 2LL * kRInitMicro;

            // Cell 0: copy of sampled cell's code & params, standardized initial activation & resource
            std::memcpy(mini.ops.data(), st.ops.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(uint32_t));
            std::memcpy(mini.theta.data(), st.theta.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
            for (int c = 0; c < 16; ++c) mini.act[c] = (c % 2 == 0) ? 0.5f : -0.5f;
            mini.meta[0] = CellMetaF3{kRInitMicro, 0u, 1ULL, 0ULL, 0u, 0u};

            // Cell 1: standardized inert partner with either active stimulus or zero stimulus
            if (active_partner) {
                for (int c = 0; c < 16; ++c) mini.act[16 + c] = (c < 8) ? 1.0f : -1.0f;
            }
            mini.meta[1] = CellMetaF3{kRInitMicro, 0u, 2ULL, 0ULL, 0u, 0u};

            f3_step_epoch_cpu(mini, 0, 1);
            return mini;
        };

        F3State m_act = run_pair(true, st.mutable_ops);
        F3State m_zero = run_pair(false, st.mutable_ops);
        F3State m_fix = run_pair(true, false);

        int64_t dr = std::abs(f3_conservation_residual(m_act));
        if (dr > max_abs_dr) max_abs_dr = dr;

        double d_in = 0.0, d_fx = 0.0;
        for (int c = 0; c < 16; ++c) {
            double di = static_cast<double>(m_act.act[c]) - static_cast<double>(m_zero.act[c]);
            double df = static_cast<double>(m_act.act[c]) - static_cast<double>(m_fix.act[c]);
            d_in += di * di;
            d_fx += df * df;
        }
        sum_in_delta += std::sqrt(d_in);
        sum_fix_delta += std::sqrt(d_fx);
        if (m_act.telem.write_commits > 0) write_commit_cells++;
        if (m_act.telem.effective_slot_edits > 0) eff_edit_cells++;
        total_debit += m_act.telem.r_debit;
    }

    sum.active_vs_zero_input_l2_delta = sum_in_delta / static_cast<double>(n_samp);
    sum.active_vs_fixed_law_l2_delta = sum_fix_delta / static_cast<double>(n_samp);
    sum.partner_write_commit_rate = static_cast<double>(write_commit_cells) / static_cast<double>(n_samp);
    sum.partner_effective_edit_rate = static_cast<double>(eff_edit_cells) / static_cast<double>(n_samp);
    sum.mean_resource_debit_micro = static_cast<double>(total_debit) / static_cast<double>(n_samp);
    sum.unique_code_fingerprint_ratio = static_cast<double>(code_fps.size()) / static_cast<double>(n_samp);
    sum.unique_param_fingerprint_ratio = static_cast<double>(param_fps.size()) / static_cast<double>(n_samp);
    sum.probe_conservation_dr = max_abs_dr;
    return sum;
}

std::string f3_longitudinal_snapshot_json(const F3State& st, double wall_s, bool run_paired_probe, uint32_t k_sample) {
    auto pt0 = std::chrono::steady_clock::now();
    std::unordered_set<uint64_t> uniq_progs;
    uniq_progs.reserve(st.n_cells / 2 + 16);
    uint64_t op_hist[8] = {};
    int64_t r_min = kRMaxMicro, r_max = 0;
    double r_sum = 0.0, r_sq = 0.0;
    double act_norm_sum = 0.0;

    for (uint32_t c = 0; c < st.n_cells; ++c) {
        const uint32_t* P = st.ops.data() + static_cast<size_t>(c) * 16;
        uniq_progs.insert(fnv1a_64(P, 16 * sizeof(uint32_t)));
        for (int k = 0; k < 16; ++k) op_hist[f3_op_id(P[k])]++;
        int64_t r = st.meta[c].r_micro;
        if (r < r_min) r_min = r;
        if (r > r_max) r_max = r;
        r_sum += static_cast<double>(r);
        r_sq += static_cast<double>(r) * static_cast<double>(r);
        double a2 = 0.0;
        for (int k = 0; k < 16; ++k) {
            double v = st.act[static_cast<size_t>(c) * 16 + k];
            a2 += v * v;
        }
        act_norm_sum += std::sqrt(a2);
    }
    double n = std::max(1.0, static_cast<double>(st.n_cells));
    double r_mean = r_sum / n;
    double r_std = std::sqrt(std::max(0.0, r_sq / n - r_mean * r_mean));
    double total_slots = n * 16.0;

    F3PairedProbeSummary pp{};
    if (run_paired_probe) pp = f3_run_paired_encounter_probe(st, k_sample, 9007 ^ st.epoch);
    double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "{\"substrate\":\"F3\",\"epoch\":" << st.epoch
        << ",\"wall_s\":" << wall_s
        << ",\"probe_ms\":" << probe_ms
        << ",\"n_cells\":" << st.n_cells
        << ",\"unique_programs\":" << uniq_progs.size()
        << ",\"nop_slot_frac\":" << (static_cast<double>(op_hist[OP_NOP]) / total_slots)
        << ",\"write_slot_frac\":" << (static_cast<double>(op_hist[OP_WRITE]) / total_slots)
        << ",\"proj_slot_frac\":" << (static_cast<double>(op_hist[OP_PROJ_LR]) / total_slots)
        << ",\"diffuse_slot_frac\":" << (static_cast<double>(op_hist[OP_DIFFUSE_NBR]) / total_slots)
        << ",\"r_min\":" << r_min
        << ",\"r_mean\":" << r_mean
        << ",\"r_max\":" << r_max
        << ",\"r_std\":" << r_std
        << ",\"mean_act_l2\":" << (act_norm_sum / n)
        << ",\"conservation_dr\":" << f3_conservation_residual(st)
        << ",\"safety_flags\":" << st.telem.safety_flags
        << ",\"cum_write_commits\":" << st.telem.write_commits
        << ",\"cum_effective_slot_edits\":" << st.telem.effective_slot_edits
        << ",\"cum_destructive_writes\":" << st.telem.destructive_writes
        << ",\"cum_constructive_writes\":" << st.telem.constructive_writes
        << ",\"cum_clip_count\":" << st.telem.clip_count
        << ",\"paired_probe_k\":" << pp.n_sampled
        << ",\"paired_input_l2_delta\":" << pp.active_vs_zero_input_l2_delta
        << ",\"paired_fixed_law_l2_delta\":" << pp.active_vs_fixed_law_l2_delta
        << ",\"paired_partner_write_rate\":" << pp.partner_write_commit_rate
        << ",\"paired_partner_eff_edit_rate\":" << pp.partner_effective_edit_rate
        << ",\"paired_mean_debit\":" << pp.mean_resource_debit_micro
        << ",\"paired_code_fp_ratio\":" << pp.unique_code_fingerprint_ratio
        << ",\"paired_param_fp_ratio\":" << pp.unique_param_fingerprint_ratio
        << "}";
    return oss.str();
}

// ============================================================================
// Hardened Versioned SHA-256 Transactional Atomic Checkpointing (v2)
// ============================================================================

struct F1CkptHeaderV2 {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t fuel;
    uint64_t seed;
    uint64_t epoch;
    uint64_t generation_id;
    uint32_t flags;
    uint32_t mutation_prob_u30;
    uint32_t mut_prob_u32;
    uint32_t mig_prob_u32;
    F1Telemetry telem;
    char law_config_sha256[65];
    char binary_msl_sha256[65];
    char backend_tag[16];
};

struct F3CkptHeaderV2 {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t flags;
    uint64_t seed;
    uint64_t epoch;
    uint64_t generation_id;
    uint32_t mut_prob_u32;
    uint32_t pad;
    int64_t initial_total_r;
    F3Telemetry telem;
    char law_config_sha256[65];
    char binary_msl_sha256[65];
    char backend_tag[16];
};

static constexpr uint32_t kF1CkptMagic = 0x43334631u; // "C3F1"
static constexpr uint32_t kF3CkptMagic = 0x43334633u; // "C3F3"
static constexpr uint32_t kCkptVersionV2 = 2u;

static uint64_t next_ckpt_generation() {
    static std::atomic<uint64_t> g_seq{1};
    uint64_t ns = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return (ns << 16) ^ g_seq.fetch_add(1, std::memory_order_relaxed);
}

static void copy_cstr(char* dst, size_t dst_sz, const std::string& src) {
    std::memset(dst, 0, dst_sz);
    size_t n = std::min(dst_sz - 1, src.size());
    std::memcpy(dst, src.data(), n);
}

static bool write_file_atomic(const std::string& final_path, const void* data, size_t len) {
    std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        ofs.flush();
        if (!ofs) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    if (!fsync_file(tmp_path)) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    return true;
}

static bool atomic_commit_manifest_v2(const std::string& dir, uint64_t epoch, uint64_t gen_id,
                                      const std::string& ckpt_name, const std::string& full_sha256,
                                      const std::string& substrate, const CkptProvenance& prov) {
    std::string mf_name = "manifest_" + std::to_string(epoch) + "_g" + std::to_string(gen_id) + ".json";
    std::string mf_path = dir + "/" + mf_name;
    std::ostringstream oss;
    oss << "{\n"
        << "  \"version\": 2,\n"
        << "  \"substrate\": \"" << substrate << "\",\n"
        << "  \"epoch\": " << epoch << ",\n"
        << "  \"generation_id\": " << gen_id << ",\n"
        << "  \"checkpoint_file\": \"" << ckpt_name << "\",\n"
        << "  \"checkpoint_sha256\": \"" << full_sha256 << "\",\n"
        << "  \"law_config_sha256\": \"" << prov.law_config_sha256 << "\",\n"
        << "  \"binary_msl_sha256\": \"" << prov.binary_msl_sha256 << "\",\n"
        << "  \"backend\": \"" << prov.backend_tag << "\"";
    if (!prov.meta_json_extra.empty()) {
        oss << ",\n  \"meta\": " << prov.meta_json_extra;
    }
    oss << "\n}\n";
    std::string mf_body = oss.str();
    if (!write_file_atomic(mf_path, mf_body.data(), mf_body.size())) return false;

    std::string cur_body = mf_name + "\n";
    if (!write_file_atomic(dir + "/CURRENT_MANIFEST", cur_body.data(), cur_body.size())) return false;
    return fsync_dir(dir);
}

static bool read_current_manifest_v2(const std::string& dir, std::string& out_ckpt_path,
                                     std::string& out_expected_sha256, std::string& out_err) {
    std::ifstream cur(dir + "/CURRENT_MANIFEST");
    if (!cur) { out_err = "Missing CURRENT_MANIFEST"; return false; }
    std::string mf_name;
    std::getline(cur, mf_name);
    if (mf_name.empty()) { out_err = "Empty CURRENT_MANIFEST"; return false; }

    std::ifstream mf(dir + "/" + mf_name);
    if (!mf) { out_err = "Missing manifest file: " + mf_name; return false; }

    std::string line, ckpt_file, ckpt_sha;
    auto extract_str = [](const std::string& l, const std::string& key) -> std::string {
        auto pos = l.find("\"" + key + "\"");
        if (pos == std::string::npos) return "";
        auto colon = l.find(':', pos);
        auto q1 = l.find('"', colon + 1);
        auto q2 = l.find('"', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) return "";
        return l.substr(q1 + 1, q2 - q1 - 1);
    };
    while (std::getline(mf, line)) {
        std::string v1 = extract_str(line, "checkpoint_file");
        if (!v1.empty()) ckpt_file = v1;
        std::string v2 = extract_str(line, "checkpoint_sha256");
        if (!v2.empty()) ckpt_sha = v2;
    }
    if (ckpt_file.empty() || ckpt_sha.size() != 64) {
        out_err = "Corrupt manifest JSON (missing checkpoint_file or 64-hex checkpoint_sha256)";
        return false;
    }
    out_ckpt_path = dir + "/" + ckpt_file;
    out_expected_sha256 = ckpt_sha;
    return true;
}

bool save_f1_checkpoint(const F1State& st, const std::string& dir, const CkptProvenance& prov, std::string* out_sha256) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    uint64_t gen_id = next_ckpt_generation();
    std::string ckpt_name = "ckpt_" + std::to_string(st.epoch) + "_g" + std::to_string(gen_id) + ".bin";
    std::string ckpt_path = dir + "/" + ckpt_name;

    F1CkptHeaderV2 hdr{};
    hdr.magic = kF1CkptMagic;
    hdr.version = kCkptVersionV2;
    hdr.n_cells = st.n_cells;
    hdr.grid_w = st.grid_w;
    hdr.grid_h = st.grid_h;
    hdr.fuel = st.fuel;
    hdr.seed = st.seed;
    hdr.epoch = st.epoch;
    hdr.generation_id = gen_id;
    hdr.flags = (st.bff_heads ? 1u : 0u)
              | (st.spatial_mode ? 2u : 0u)
              | (st.randomize_orient ? 4u : 0u)
              | (st.enable_telemetry ? 8u : 0u);
    hdr.mutation_prob_u30 = st.mutation_prob_u30;
    hdr.mut_prob_u32 = st.mut_prob_u32;
    hdr.mig_prob_u32 = st.mig_prob_u32;
    hdr.telem = st.telem;
    copy_cstr(hdr.law_config_sha256, sizeof(hdr.law_config_sha256), prov.law_config_sha256);
    copy_cstr(hdr.binary_msl_sha256, sizeof(hdr.binary_msl_sha256), prov.binary_msl_sha256);
    copy_cstr(hdr.backend_tag, sizeof(hdr.backend_tag), prov.backend_tag);

    size_t body_len = sizeof(hdr) + st.tapes.size() + st.prov.size() * sizeof(F1Prov);
    std::vector<uint8_t> buf(body_len + 32);
    size_t off = 0;
    std::memcpy(buf.data() + off, &hdr, sizeof(hdr)); off += sizeof(hdr);
    std::memcpy(buf.data() + off, st.tapes.data(), st.tapes.size()); off += st.tapes.size();
    std::memcpy(buf.data() + off, st.prov.data(), st.prov.size() * sizeof(F1Prov)); off += st.prov.size() * sizeof(F1Prov);

    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    std::memcpy(buf.data() + body_len, digest.data(), 32);
    std::string hex = Sha256::to_hex(digest);

    if (!write_file_atomic(ckpt_path, buf.data(), buf.size())) return false;
    if (!atomic_commit_manifest_v2(dir, st.epoch, gen_id, ckpt_name, hex, "F1", prov)) return false;
    if (out_sha256) *out_sha256 = hex;
    return true;
}

bool load_f1_checkpoint(F1State& st, const std::string& dir, const CkptExpected& expected,
                        std::string* out_err, std::string* out_sha256) {
    std::string err, ckpt_path, mf_sha;
    auto fail = [&](const std::string& msg) {
        if (out_err) *out_err = msg;
        return false;
    };
    if (!read_current_manifest_v2(dir, ckpt_path, mf_sha, err)) return fail(err);

    std::ifstream ifs(ckpt_path, std::ios::binary | std::ios::ate);
    if (!ifs) return fail("Cannot open checkpoint file: " + ckpt_path);
    std::streamsize fsize = ifs.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(F1CkptHeaderV2) + 32)) return fail("Truncated F1 checkpoint");
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(buf.data()), fsize);
    if (!ifs) return fail("Read error on F1 checkpoint");

    // Verify full-file SHA-256 against embedded footer AND manifest SHA-256 before trusting any header field!
    size_t body_len = buf.size() - 32;
    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    if (std::memcmp(digest.data(), buf.data() + body_len, 32) != 0) {
        return fail("F1 checkpoint SHA-256 footer mismatch (corrupt header or payload)");
    }
    std::string hex = Sha256::to_hex(digest);
    if (hex != mf_sha) return fail("F1 checkpoint SHA-256 does not match manifest pointer");

    F1CkptHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kF1CkptMagic || hdr.version != kCkptVersionV2) return fail("Invalid F1 magic/version");
    if (hdr.n_cells == 0 || hdr.n_cells > (1u << 24)) return fail("Out-of-range F1 n_cells");

    size_t exp_body = sizeof(hdr) + static_cast<size_t>(hdr.n_cells) * kTapeBytes
                    + static_cast<size_t>(hdr.n_cells) * sizeof(F1Prov);
    if (body_len != exp_body) return fail("F1 checkpoint length mismatch with header n_cells");

    if (expected.check_shape && (hdr.n_cells != expected.n_cells || hdr.grid_w != expected.grid_w || hdr.grid_h != expected.grid_h)) {
        return fail("F1 checkpoint shape mismatch");
    }
    if (expected.check_seed && hdr.seed != expected.seed) return fail("F1 checkpoint seed mismatch");
    if (expected.check_law_sha && !expected.law_config_sha256.empty() &&
        std::string(hdr.law_config_sha256) != expected.law_config_sha256) {
        return fail("F1 checkpoint law_config_sha256 mismatch");
    }
    if (expected.check_flags && hdr.flags != expected.expected_flags) {
        return fail("F1 checkpoint flags mismatch");
    }

    st.n_cells = hdr.n_cells;
    st.grid_w = hdr.grid_w;
    st.grid_h = hdr.grid_h;
    st.fuel = hdr.fuel;
    st.seed = hdr.seed;
    st.epoch = hdr.epoch;
    st.bff_heads = (hdr.flags & 1u) != 0;
    st.spatial_mode = (hdr.flags & 2u) != 0;
    st.randomize_orient = (hdr.flags & 4u) != 0;
    st.enable_telemetry = (hdr.flags & 8u) != 0;
    st.mutation_prob_u30 = hdr.mutation_prob_u30;
    st.mut_prob_u32 = hdr.mut_prob_u32;
    st.mig_prob_u32 = hdr.mig_prob_u32;
    st.telem = hdr.telem;

    st.tapes.resize(static_cast<size_t>(st.n_cells) * kTapeBytes);
    st.prov.resize(st.n_cells);
    size_t off = sizeof(hdr);
    std::memcpy(st.tapes.data(), buf.data() + off, st.tapes.size()); off += st.tapes.size();
    std::memcpy(st.prov.data(), buf.data() + off, st.prov.size() * sizeof(F1Prov));
    if (out_sha256) *out_sha256 = hex;
    return true;
}

bool save_f3_checkpoint(const F3State& st, const std::string& dir, const CkptProvenance& prov, std::string* out_sha256) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    uint64_t gen_id = next_ckpt_generation();
    std::string ckpt_name = "ckpt_" + std::to_string(st.epoch) + "_g" + std::to_string(gen_id) + ".bin";
    std::string ckpt_path = dir + "/" + ckpt_name;

    F3CkptHeaderV2 hdr{};
    hdr.magic = kF3CkptMagic;
    hdr.version = kCkptVersionV2;
    hdr.n_cells = st.n_cells;
    hdr.grid_w = st.grid_w;
    hdr.grid_h = st.grid_h;
    hdr.flags = (st.mutable_ops ? 1u : 0u)
              | (st.open_boundary ? 2u : 0u)
              | (st.act_clamp ? 4u : 0u)
              | (st.enable_telemetry ? 8u : 0u);
    hdr.seed = st.seed;
    hdr.epoch = st.epoch;
    hdr.generation_id = gen_id;
    hdr.mut_prob_u32 = st.mut_prob_u32;
    hdr.initial_total_r = st.initial_total_r;
    hdr.telem = st.telem;
    copy_cstr(hdr.law_config_sha256, sizeof(hdr.law_config_sha256), prov.law_config_sha256);
    copy_cstr(hdr.binary_msl_sha256, sizeof(hdr.binary_msl_sha256), prov.binary_msl_sha256);
    copy_cstr(hdr.backend_tag, sizeof(hdr.backend_tag), prov.backend_tag);

    size_t body_len = sizeof(hdr)
                    + st.act.size() * sizeof(float)
                    + st.ops.size() * sizeof(uint32_t)
                    + st.theta.size() * sizeof(float)
                    + st.meta.size() * sizeof(CellMetaF3)
                    + st.reg.size() * sizeof(RegionMembership)
                    + st.bank_fp16.size() * sizeof(F3BankOpFP16);
    std::vector<uint8_t> buf(body_len + 32);
    size_t off = 0;
    auto push = [&](const void* p, size_t n) { std::memcpy(buf.data() + off, p, n); off += n; };
    push(&hdr, sizeof(hdr));
    push(st.act.data(), st.act.size() * sizeof(float));
    push(st.ops.data(), st.ops.size() * sizeof(uint32_t));
    push(st.theta.data(), st.theta.size() * sizeof(float));
    push(st.meta.data(), st.meta.size() * sizeof(CellMetaF3));
    push(st.reg.data(), st.reg.size() * sizeof(RegionMembership));
    push(st.bank_fp16.data(), st.bank_fp16.size() * sizeof(F3BankOpFP16));

    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    std::memcpy(buf.data() + body_len, digest.data(), 32);
    std::string hex = Sha256::to_hex(digest);

    if (!write_file_atomic(ckpt_path, buf.data(), buf.size())) return false;
    if (!atomic_commit_manifest_v2(dir, st.epoch, gen_id, ckpt_name, hex, "F3", prov)) return false;
    if (out_sha256) *out_sha256 = hex;
    return true;
}

bool load_f3_checkpoint(F3State& st, const std::string& dir, const CkptExpected& expected,
                        std::string* out_err, std::string* out_sha256) {
    std::string err, ckpt_path, mf_sha;
    auto fail = [&](const std::string& msg) {
        if (out_err) *out_err = msg;
        return false;
    };
    if (!read_current_manifest_v2(dir, ckpt_path, mf_sha, err)) return fail(err);

    std::ifstream ifs(ckpt_path, std::ios::binary | std::ios::ate);
    if (!ifs) return fail("Cannot open F3 checkpoint: " + ckpt_path);
    std::streamsize fsize = ifs.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(F3CkptHeaderV2) + 32)) return fail("Truncated F3 checkpoint");
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(buf.data()), fsize);
    if (!ifs) return fail("Read error on F3 checkpoint");

    size_t body_len = buf.size() - 32;
    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    if (std::memcmp(digest.data(), buf.data() + body_len, 32) != 0) {
        return fail("F3 checkpoint SHA-256 footer mismatch (corrupt header or payload)");
    }
    std::string hex = Sha256::to_hex(digest);
    if (hex != mf_sha) return fail("F3 checkpoint SHA-256 does not match manifest pointer");

    F3CkptHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kF3CkptMagic || hdr.version != kCkptVersionV2) return fail("Invalid F3 magic/version");
    if (hdr.n_cells == 0 || hdr.n_cells > (1u << 24)) return fail("Out-of-range F3 n_cells");

    size_t exp_body = sizeof(hdr)
                    + static_cast<size_t>(hdr.n_cells) * kActDim * sizeof(float)
                    + static_cast<size_t>(hdr.n_cells) * kF3Slots * sizeof(uint32_t)
                    + static_cast<size_t>(hdr.n_cells) * kF3Slots * sizeof(float)
                    + static_cast<size_t>(hdr.n_cells) * sizeof(CellMetaF3)
                    + static_cast<size_t>(hdr.n_cells) * sizeof(RegionMembership)
                    + kF3BankOps * sizeof(F3BankOpFP16);
    if (body_len != exp_body) return fail("F3 checkpoint length mismatch with header n_cells");

    if (expected.check_shape && (hdr.n_cells != expected.n_cells || hdr.grid_w != expected.grid_w || hdr.grid_h != expected.grid_h)) {
        return fail("F3 checkpoint shape mismatch");
    }
    if (expected.check_seed && hdr.seed != expected.seed) return fail("F3 checkpoint seed mismatch");
    if (expected.check_law_sha && !expected.law_config_sha256.empty() &&
        std::string(hdr.law_config_sha256) != expected.law_config_sha256) {
        return fail("F3 checkpoint law_config_sha256 mismatch");
    }
    if (expected.check_flags) {
        uint32_t mask = (expected.allowed_intervention == "act_clamp") ? ~4u : ~0u;
        if ((hdr.flags & mask) != (expected.expected_flags & mask)) {
            return fail("F3 checkpoint flags mismatch");
        }
    }

    st.n_cells = hdr.n_cells;
    st.grid_w = hdr.grid_w;
    st.grid_h = hdr.grid_h;
    st.mutable_ops = (hdr.flags & 1u) != 0;
    st.open_boundary = (hdr.flags & 2u) != 0;
    st.act_clamp = (hdr.flags & 4u) != 0;
    st.enable_telemetry = (hdr.flags & 8u) != 0;
    st.seed = hdr.seed;
    st.epoch = hdr.epoch;
    st.mut_prob_u32 = hdr.mut_prob_u32;
    st.initial_total_r = hdr.initial_total_r;
    st.telem = hdr.telem;

    st.act.resize(static_cast<size_t>(st.n_cells) * kActDim);
    st.ops.resize(static_cast<size_t>(st.n_cells) * kF3Slots);
    st.theta.resize(static_cast<size_t>(st.n_cells) * kF3Slots);
    st.meta.resize(st.n_cells);
    st.reg.resize(st.n_cells);
    size_t off = sizeof(hdr);
    auto pull = [&](void* p, size_t n) { std::memcpy(p, buf.data() + off, n); off += n; };
    pull(st.act.data(), st.act.size() * sizeof(float));
    pull(st.ops.data(), st.ops.size() * sizeof(uint32_t));
    pull(st.theta.data(), st.theta.size() * sizeof(float));
    pull(st.meta.data(), st.meta.size() * sizeof(CellMetaF3));
    pull(st.reg.data(), st.reg.size() * sizeof(RegionMembership));
    pull(st.bank_fp16.data(), st.bank_fp16.size() * sizeof(F3BankOpFP16));

    st.bank_fp32.resize(kF3BankOps * kF3OpFloats);
    for (uint32_t b = 0; b < kF3BankOps; ++b) {
        float* dst = st.bank_fp32.data() + b * kF3OpFloats;
        for (int k = 0; k < 64; ++k) dst[k] = fp16_to_float32(st.bank_fp16[b].U[k]);
        for (int k = 0; k < 64; ++k) dst[64 + k] = fp16_to_float32(st.bank_fp16[b].V[k]);
        for (int k = 0; k < 16; ++k) dst[128 + k] = fp16_to_float32(st.bank_fp16[b].b[k]);
    }
    if (out_sha256) *out_sha256 = hex;
    return true;
}

} // namespace c3f
