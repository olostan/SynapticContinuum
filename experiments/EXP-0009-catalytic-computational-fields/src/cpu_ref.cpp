#include "cpu_ref.hpp"
#include "rng.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sstream>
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
    // Stricter fresh-partner orientation-specific causal test across 3 generations, 8 trials
    constexpr int kTrials = 8;
    constexpr int kGens = 3;
    auto test_orient = [&](bool prog_on_left) -> uint32_t {
        uint32_t sum_preserved = 0;
        for (int t = 0; t < kTrials; ++t) {
            uint8_t cur[64];
            std::memcpy(cur, prog, 64);
            for (int g = 0; g < kGens; ++g) {
                uint8_t partner[64];
                for (int b = 0; b < 64; ++b) {
                    auto o = philox_domain(test_seed, static_cast<uint64_t>(t), static_cast<uint32_t>(g),
                                           prog_on_left ? 0u : 1u, PURPOSE_INIT, static_cast<uint32_t>(b));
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
                // Extract the daughter (partner's half!) for the next generation
                if (prog_on_left) {
                    std::memcpy(cur, tape + 64, 64);
                } else {
                    std::memcpy(cur, tape, 64);
                }
            }
            uint32_t match = 0;
            for (int b = 0; b < 64; ++b) {
                if (cur[b] == prog[b]) match++;
            }
            sum_preserved += match;
        }
        return sum_preserved / kTrials;
    };

    F1CausalRepReport rep{};
    rep.left_match_bytes = test_orient(true);
    rep.right_match_bytes = test_orient(false);
    // Functional causal threshold: >= 16 bytes preserved in daughter half across 3 fresh-partner generations
    bool l_ok = (rep.left_match_bytes >= 16);
    bool r_ok = (rep.right_match_bytes >= 16);
    rep.both_orientations = (l_ok && r_ok);
    rep.left_only = (l_ok && !r_ok);
    rep.right_only = (!l_ok && r_ok);
    return rep;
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
                        if (P_work[s][sl] != write_P[partner][sl] || th_work[s][sl] != write_th[partner][sl]) {
                            edits++;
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

// ============================================================================
// Transactional Atomic Checkpointing (ckpt_<epoch>.bin + manifest + CURRENT_MANIFEST)
// ============================================================================

struct F1CkptHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t fuel;
    uint64_t seed;
    uint64_t epoch;
    uint32_t flags;
    uint32_t mutation_prob_u30;
    uint32_t mut_prob_u32;
    uint32_t mig_prob_u32;
    F1Telemetry telem;
    uint64_t payload_fnv;
};

struct F3CkptHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t flags;
    uint64_t seed;
    uint64_t epoch;
    uint32_t mut_prob_u32;
    uint32_t pad;
    int64_t initial_total_r;
    F3Telemetry telem;
    uint64_t payload_fnv;
};

static constexpr uint32_t kF1CkptMagic = 0x43334631u; // "C3F1"
static constexpr uint32_t kF3CkptMagic = 0x43334633u; // "C3F3"

static bool atomic_commit_manifest(const std::string& dir, uint64_t epoch,
                                   const std::string& ckpt_name, uint64_t payload_fnv,
                                   const std::string& substrate, const std::string& extra) {
    std::string mf_name = "manifest_" + std::to_string(epoch) + ".json";
    std::string mf_path = dir + "/" + mf_name;
    {
        std::ofstream ofs(mf_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs << "{\n"
            << "  \"substrate\": \"" << substrate << "\",\n"
            << "  \"epoch\": " << epoch << ",\n"
            << "  \"checkpoint_file\": \"" << ckpt_name << "\",\n"
            << "  \"payload_fnv1a64\": \"0x" << std::hex << payload_fnv << std::dec << "\"";
        if (!extra.empty()) {
            ofs << ",\n  \"meta\": " << extra;
        }
        ofs << "\n}\n";
        ofs.flush();
        if (!ofs) return false;
    }
    if (!fsync_file(mf_path)) return false;

    std::string cur_tmp = dir + "/CURRENT_MANIFEST.tmp";
    std::string cur_final = dir + "/CURRENT_MANIFEST";
    {
        std::ofstream ofs(cur_tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs << mf_name << "\n";
        ofs.flush();
        if (!ofs) return false;
    }
    if (!fsync_file(cur_tmp)) return false;
    if (::rename(cur_tmp.c_str(), cur_final.c_str()) != 0) return false;
    fsync_dir(dir);
    return true;
}

static std::string read_current_ckpt_path(const std::string& dir) {
    std::ifstream cur(dir + "/CURRENT_MANIFEST");
    if (!cur) return "";
    std::string mf_name;
    std::getline(cur, mf_name);
    if (mf_name.empty()) return "";
    std::ifstream mf(dir + "/" + mf_name);
    if (!mf) return "";
    std::string line;
    while (std::getline(mf, line)) {
        auto pos = line.find("\"checkpoint_file\"");
        if (pos != std::string::npos) {
            auto colon = line.find(':', pos);
            auto q1 = line.find('"', colon + 1);
            auto q2 = line.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos) {
                return dir + "/" + line.substr(q1 + 1, q2 - q1 - 1);
            }
        }
    }
    return "";
}

bool save_f1_checkpoint(const F1State& st, const std::string& dir, const std::string& meta_json_extra) {
    std::filesystem::create_directories(dir);
    std::string ckpt_name = "ckpt_" + std::to_string(st.epoch) + ".bin";
    std::string ckpt_path = dir + "/" + ckpt_name;

    uint64_t h = fnv1a_64(st.tapes.data(), st.tapes.size());
    h ^= fnv1a_64(st.prov.data(), st.prov.size() * sizeof(F1Prov));

    F1CkptHeader hdr{};
    hdr.magic = kF1CkptMagic;
    hdr.version = 1;
    hdr.n_cells = st.n_cells;
    hdr.grid_w = st.grid_w;
    hdr.grid_h = st.grid_h;
    hdr.fuel = st.fuel;
    hdr.seed = st.seed;
    hdr.epoch = st.epoch;
    hdr.flags = (st.bff_heads ? 1u : 0u)
              | (st.spatial_mode ? 2u : 0u)
              | (st.randomize_orient ? 4u : 0u)
              | (st.enable_telemetry ? 8u : 0u);
    hdr.mutation_prob_u30 = st.mutation_prob_u30;
    hdr.mut_prob_u32 = st.mut_prob_u32;
    hdr.mig_prob_u32 = st.mig_prob_u32;
    hdr.telem = st.telem;
    hdr.payload_fnv = h;

    {
        std::ofstream ofs(ckpt_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(st.tapes.data()), static_cast<std::streamsize>(st.tapes.size()));
        ofs.write(reinterpret_cast<const char*>(st.prov.data()), static_cast<std::streamsize>(st.prov.size() * sizeof(F1Prov)));
        ofs.flush();
        if (!ofs) return false;
    }
    if (!fsync_file(ckpt_path)) return false;
    return atomic_commit_manifest(dir, st.epoch, ckpt_name, h, "F1", meta_json_extra);
}

bool load_f1_checkpoint(F1State& st, const std::string& dir) {
    std::string ckpt_path = read_current_ckpt_path(dir);
    if (ckpt_path.empty()) return false;
    std::ifstream ifs(ckpt_path, std::ios::binary);
    if (!ifs) return false;

    F1CkptHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kF1CkptMagic || hdr.version != 1) return false;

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
    ifs.read(reinterpret_cast<char*>(st.tapes.data()), static_cast<std::streamsize>(st.tapes.size()));
    ifs.read(reinterpret_cast<char*>(st.prov.data()), static_cast<std::streamsize>(st.prov.size() * sizeof(F1Prov)));
    if (!ifs) return false;

    uint64_t h = fnv1a_64(st.tapes.data(), st.tapes.size());
    h ^= fnv1a_64(st.prov.data(), st.prov.size() * sizeof(F1Prov));
    return h == hdr.payload_fnv;
}

bool save_f3_checkpoint(const F3State& st, const std::string& dir, const std::string& meta_json_extra) {
    std::filesystem::create_directories(dir);
    std::string ckpt_name = "ckpt_" + std::to_string(st.epoch) + ".bin";
    std::string ckpt_path = dir + "/" + ckpt_name;

    uint64_t h = fnv1a_64(st.act.data(), st.act.size() * sizeof(float));
    h ^= fnv1a_64(st.ops.data(), st.ops.size() * sizeof(uint32_t));
    h ^= fnv1a_64(st.theta.data(), st.theta.size() * sizeof(float));
    h ^= fnv1a_64(st.meta.data(), st.meta.size() * sizeof(CellMetaF3));
    h ^= fnv1a_64(st.reg.data(), st.reg.size() * sizeof(RegionMembership));
    h ^= fnv1a_64(st.bank_fp16.data(), st.bank_fp16.size() * sizeof(F3BankOpFP16));

    F3CkptHeader hdr{};
    hdr.magic = kF3CkptMagic;
    hdr.version = 1;
    hdr.n_cells = st.n_cells;
    hdr.grid_w = st.grid_w;
    hdr.grid_h = st.grid_h;
    hdr.flags = (st.mutable_ops ? 1u : 0u)
              | (st.open_boundary ? 2u : 0u)
              | (st.act_clamp ? 4u : 0u)
              | (st.enable_telemetry ? 8u : 0u);
    hdr.seed = st.seed;
    hdr.epoch = st.epoch;
    hdr.mut_prob_u32 = st.mut_prob_u32;
    hdr.initial_total_r = st.initial_total_r;
    hdr.telem = st.telem;
    hdr.payload_fnv = h;

    {
        std::ofstream ofs(ckpt_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(st.act.data()), static_cast<std::streamsize>(st.act.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(st.ops.data()), static_cast<std::streamsize>(st.ops.size() * sizeof(uint32_t)));
        ofs.write(reinterpret_cast<const char*>(st.theta.data()), static_cast<std::streamsize>(st.theta.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(st.meta.data()), static_cast<std::streamsize>(st.meta.size() * sizeof(CellMetaF3)));
        ofs.write(reinterpret_cast<const char*>(st.reg.data()), static_cast<std::streamsize>(st.reg.size() * sizeof(RegionMembership)));
        ofs.write(reinterpret_cast<const char*>(st.bank_fp16.data()), static_cast<std::streamsize>(st.bank_fp16.size() * sizeof(F3BankOpFP16)));
        ofs.flush();
        if (!ofs) return false;
    }
    if (!fsync_file(ckpt_path)) return false;
    return atomic_commit_manifest(dir, st.epoch, ckpt_name, h, "F3", meta_json_extra);
}

bool load_f3_checkpoint(F3State& st, const std::string& dir) {
    std::string ckpt_path = read_current_ckpt_path(dir);
    if (ckpt_path.empty()) return false;
    std::ifstream ifs(ckpt_path, std::ios::binary);
    if (!ifs) return false;

    F3CkptHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kF3CkptMagic || hdr.version != 1) return false;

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
    ifs.read(reinterpret_cast<char*>(st.act.data()), static_cast<std::streamsize>(st.act.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(st.ops.data()), static_cast<std::streamsize>(st.ops.size() * sizeof(uint32_t)));
    ifs.read(reinterpret_cast<char*>(st.theta.data()), static_cast<std::streamsize>(st.theta.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(st.meta.data()), static_cast<std::streamsize>(st.meta.size() * sizeof(CellMetaF3)));
    ifs.read(reinterpret_cast<char*>(st.reg.data()), static_cast<std::streamsize>(st.reg.size() * sizeof(RegionMembership)));
    ifs.read(reinterpret_cast<char*>(st.bank_fp16.data()), static_cast<std::streamsize>(st.bank_fp16.size() * sizeof(F3BankOpFP16)));
    if (!ifs) return false;

    // Decode FP16 bank to FP32 deterministically
    st.bank_fp32.resize(kF3BankOps * kF3OpFloats);
    for (uint32_t b = 0; b < kF3BankOps; ++b) {
        float* dst = st.bank_fp32.data() + b * kF3OpFloats;
        for (int k = 0; k < 64; ++k) dst[k] = fp16_to_float32(st.bank_fp16[b].U[k]);
        for (int k = 0; k < 64; ++k) dst[64 + k] = fp16_to_float32(st.bank_fp16[b].V[k]);
        for (int k = 0; k < 16; ++k) dst[128 + k] = fp16_to_float32(st.bank_fp16[b].b[k]);
    }

    uint64_t h = fnv1a_64(st.act.data(), st.act.size() * sizeof(float));
    h ^= fnv1a_64(st.ops.data(), st.ops.size() * sizeof(uint32_t));
    h ^= fnv1a_64(st.theta.data(), st.theta.size() * sizeof(float));
    h ^= fnv1a_64(st.meta.data(), st.meta.size() * sizeof(CellMetaF3));
    h ^= fnv1a_64(st.reg.data(), st.reg.size() * sizeof(RegionMembership));
    h ^= fnv1a_64(st.bank_fp16.data(), st.bank_fp16.size() * sizeof(F3BankOpFP16));
    return h == hdr.payload_fnv;
}

} // namespace c3f
