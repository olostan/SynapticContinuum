#include "wp02_field.hpp"
#include "rng.h"
#include "sha256.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace c3f {

namespace {

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float clamp_f32_simple(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

bool fsync_file_wp02(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
}

bool fsync_dir_wp02(const std::string& dir) {
    int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
}

bool write_file_atomic_wp02(const std::string& final_path, const void* data, size_t len) {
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
    if (!fsync_file_wp02(tmp_path)) {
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

inline void wp02_pair_step_cpu_internal(Wp02State& st, int num_threads) {
    F3State& f3 = st.f3;
    // R0 runs exact unmodified WP-01 F3 law
    if (st.law == LAW_R0_ORIG_F3) {
        f3_step_epoch_cpu(f3, -1, num_threads);
        return;
    }

    uint32_t phase = select_permuted_phase(f3.seed, f3.epoch, 4);
    std::vector<uint32_t> pair_idx;
    f3_build_vn_pairs(f3.grid_w, f3.grid_h, phase, f3.open_boundary, pair_idx);
    const uint32_t num_pairs = static_cast<uint32_t>(pair_idx.size() / 2);
    if (num_threads < 1) num_threads = 1;
    if (static_cast<uint32_t>(num_threads) > num_pairs) num_threads = std::max(1u, num_pairs);

    bool use_m_to_a = ((st.ablation_flags & kWp02ClampM) == 0 && (st.ablation_flags & kWp02SeverMtoA) == 0);
    std::vector<F3Telemetry> local_telem(static_cast<size_t>(num_threads));

    auto worker = [&](int tid) {
        uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(tid) * num_pairs) / num_threads);
        uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(tid + 1) * num_pairs) / num_threads);
        F3Telemetry& lt = local_telem[static_cast<size_t>(tid)];

        for (uint32_t p = begin; p < end; ++p) {
            uint32_t c_id[2] = {pair_idx[2 * p], pair_idx[2 * p + 1]};
            float a_pre[2][16], a_work[2][16];
            uint32_t P_pre[2][16];
            float th_pre[2][16];
            int32_t r_rem[2];
            float W[2][16];

            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                std::memcpy(a_pre[s], f3.act.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
                std::memcpy(a_work[s], a_pre[s], 16 * sizeof(float));
                std::memcpy(P_pre[s], f3.ops.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(uint32_t));
                std::memcpy(th_pre[s], f3.theta.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
                r_rem[s] = f3.meta[cid].r_micro;
                for (int c = 0; c < 16; ++c) W[s][c] = 0.0f;
            }

            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                float m0 = use_m_to_a ? st.m[static_cast<size_t>(cid) * 4 + 0] : 0.0f;
                float proj_scale = 0.5f + 0.5f * sigmoid_f32(2.0f * m0); // strictly in [0.5, 1.0] (preserves <=0.5 spectral bound!)

                for (uint32_t k = 0; k < kF3Slots; ++k) {
                    uint32_t w = P_pre[s][k];
                    uint32_t op = f3_op_id(w);
                    // R1, R2, R3, R3_YOKED disable privileged WRITE_BLOCK4/SLOT (op 6) and legacy random MUTATE_PARAM (op 7)
                    if (op == OP_WRITE || op == OP_MUTATE_PARAM) op = OP_NOP;

                    uint32_t src = f3_src(w);
                    uint32_t dst = f3_dst(w);
                    uint32_t param_idx = f3_param_idx(w);
                    uint32_t gain_q = f3_gain_q(w);
                    float alpha_s = (static_cast<float>(gain_q) - 128.0f) * (1.0f / 128.0f);
                    float alpha_pos = static_cast<float>(gain_q) * (1.0f / 255.0f);

                    if (op == OP_MIX) {
                        float val = a_work[s][dst] + 0.5f * alpha_s * (a_work[s][src] - a_work[s][dst]) + 0.1f * th_pre[s][dst];
                        if (!std::isfinite(val)) { lt.safety_flags |= kSafetyNonFinite; val = 0.0f; }
                        if (val < -kActBound) { lt.clip_count++; val = -kActBound; }
                        else if (val > kActBound) { lt.clip_count++; val = kActBound; }
                        a_work[s][dst] = val;
                    } else if (op == OP_GATE) {
                        float val = a_work[s][dst] * sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                        if (!std::isfinite(val)) { lt.safety_flags |= kSafetyNonFinite; val = 0.0f; }
                        a_work[s][dst] = val;
                    } else if (op == OP_PROJ_LR) {
                        if (r_rem[s] >= kCostProjLR) {
                            r_rem[s] -= kCostProjLR;
                            lt.r_debit += kCostProjLR;
                            lt.proj_lr_ops++;
                            const float* op_data = f3.bank_fp32.data() + static_cast<size_t>(param_idx & 7u) * kF3OpFloats;
                            const float* U = op_data;
                            const float* V = op_data + 64;
                            const float* b = op_data + 128;
                            float proj[4] = {};
                            for (int r = 0; r < 4; ++r) {
                                float acc = 0.0f;
                                for (int i = 0; i < 16; ++i) acc += V[i * 4 + r] * a_work[s][i];
                                if (!std::isfinite(acc)) { lt.safety_flags |= kSafetyNonFinite; acc = 0.0f; }
                                proj[r] = acc;
                            }
                            float next_a[16];
                            for (int i = 0; i < 16; ++i) {
                                float uv = 0.0f;
                                for (int r = 0; r < 4; ++r) uv += U[i * 4 + r] * proj[r];
                                float val = a_work[s][i] + proj_scale * (uv + b[i]);
                                if (!std::isfinite(val)) { lt.safety_flags |= kSafetyNonFinite; val = 0.0f; }
                                if (val < -kActBound) { lt.clip_count++; val = -kActBound; }
                                else if (val > kActBound) { lt.clip_count++; val = kActBound; }
                                next_a[i] = val;
                            }
                            std::memcpy(a_work[s], next_a, 16 * sizeof(float));
                        }
                    } else if (op == OP_DIFFUSE_NBR) {
                        if (r_rem[s] >= kCostDiffuse) {
                            r_rem[s] -= kCostDiffuse;
                            lt.r_debit += kCostDiffuse;
                            lt.diffuse_ops++;
                            W[s][src] += 0.25f * alpha_pos;
                        }
                    } else if (op == OP_SUPPRESS) {
                        float val = a_work[s][dst] * (1.0f - 0.5f * sigmoid_f32(2.0f * alpha_s * a_work[s][src]));
                        if (!std::isfinite(val)) { lt.safety_flags |= kSafetyNonFinite; val = 0.0f; }
                        a_work[s][dst] = val;
                    }
                }
            }

            // Pair-reduced bounded diffusion commit (exact WP-01 law)
            for (int c = 0; c < 16; ++c) {
                float w_eff = std::min(W[0][c] + W[1][c], kDiffuseCap);
                float delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
                float v0 = a_work[0][c] + delta;
                float v1 = a_work[1][c] - delta;
                if (!std::isfinite(v0)) { lt.safety_flags |= kSafetyNonFinite; v0 = 0.0f; }
                if (!std::isfinite(v1)) { lt.safety_flags |= kSafetyNonFinite; v1 = 0.0f; }
                a_work[0][c] = clamp_f32_simple(v0, -kActBound, kActBound);
                a_work[1][c] = clamp_f32_simple(v1, -kActBound, kActBound);
            }

            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                int32_t dissip = r_rem[s] / kRDissipDivisor;
                int32_t cand = r_rem[s] - dissip + kRInflowMicro;
                int32_t overflow = (cand > kRMaxMicro) ? (cand - kRMaxMicro) : 0;
                int32_t r_new = (cand > kRMaxMicro) ? kRMaxMicro : cand;
                lt.r_dissip += static_cast<uint64_t>(dissip);
                lt.r_inflow += static_cast<uint64_t>(kRInflowMicro);
                lt.r_overflow += static_cast<uint64_t>(overflow);
                f3.meta[cid].r_micro = r_new;
                std::memcpy(f3.act.data() + static_cast<size_t>(cid) * 16, a_work[s], 16 * sizeof(float));
            }
        }
    };

    if (num_threads == 1) worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < num_threads; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    for (const auto& lt : local_telem) {
        f3.telem.r_debit += lt.r_debit;
        f3.telem.r_dissip += lt.r_dissip;
        f3.telem.r_inflow += lt.r_inflow;
        f3.telem.r_overflow += lt.r_overflow;
        f3.telem.clip_count += lt.clip_count;
        f3.telem.diffuse_ops += lt.diffuse_ops;
        f3.telem.proj_lr_ops += lt.proj_lr_ops;
        f3.telem.safety_flags |= lt.safety_flags;
    }

    // Uniform per-cell WP-02 update on ALL n_cells (zero open-boundary asymmetry!)
    bool clamp_m = (st.ablation_flags & kWp02ClampM) != 0;
    bool sever_a_to_m = (st.ablation_flags & kWp02SeverAtoM) != 0;
    bool freeze_plast = (st.ablation_flags & kWp02FreezePlast) != 0;

    for (uint32_t cid = 0; cid < f3.n_cells; ++cid) {
        float* a = f3.act.data() + static_cast<size_t>(cid) * 16;
        float* h = st.h.data() + static_cast<size_t>(cid) * 16;
        float* m = st.m.data() + static_cast<size_t>(cid) * 4;
        const float* pred = st.pred_prev.data() + static_cast<size_t>(cid) * 4;
        float* th = f3.theta.data() + static_cast<size_t>(cid) * 16;
        uint32_t* ops = f3.ops.data() + static_cast<size_t>(cid) * 16;

        // 1. Multiplicative damping/leak via m[2] (allows dormancy without constant bias!)
        float m2 = use_m_to_a ? m[2] : 0.0f;
        float leak = 0.05f * sigmoid_f32(2.0f * m2);
        float a_abs_sum = 0.0f;
        for (int c = 0; c < 16; ++c) {
            a[c] *= (1.0f - leak);
            a_abs_sum += std::abs(a[c]);
        }
        if (a_abs_sum < 0.05f) st.wp02_telem.quiet_cell_samples++;

        // 2. Dual-component residual eligibility trace h[0..7] signed, h[8..15] unsigned |a|
        for (int c = 0; c < 4; ++c) h[c] = 0.5f * h[c] + 0.5f * a[c];
        for (int c = 4; c < 8; ++c) h[c] = 0.85f * h[c] + 0.15f * a[c];
        for (int c = 0; c < 8; ++c) h[8 + c] = 0.85f * h[8 + c] + 0.15f * std::abs(a[c]);

        // 3. Local next-signal prediction error (committed pred_prev vs observed a[0..3])
        float err_sq = 0.0f;
        float err_signed = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float e = a[c] - pred[c];
            err_sq += e * e;
            err_signed += e;
        }
        float pred_err = std::sqrt(err_sq) * 0.5f; // normalized
        st.wp02_telem.pred_err_micro_sum += static_cast<uint64_t>(std::llround(static_cast<double>(pred_err) * 1e6));

        // 4. Reciprocal modulation update m[0..3] (unless clamped or a->m severed)
        if (clamp_m) {
            m[0] = m[1] = m[2] = m[3] = 0.0f;
        } else if (!sever_a_to_m) {
            float ext_sal = std::abs(a[2]) + std::abs(a[3]); // delayed damage / gain salience
            float surprise_in = std::tanh(0.5f * pred_err + 0.5f * ext_sal);
            m[3] = clamp_f32_simple(0.9f * m[3] + 0.1f * surprise_in, -1.0f, 1.0f);
            float mean_mag = 0.125f * (h[8] + h[9] + h[10] + h[11] + h[12] + h[13] + h[14] + h[15]);
            // Homeostatic gain & damping regulation + surprise-driven plasticity gate
            m[0] = clamp_f32_simple(0.95f * m[0] + 0.05f * (0.5f * m[3] - 0.5f * (mean_mag - 0.5f)), -1.0f, 1.0f);
            m[1] = clamp_f32_simple(0.9f * m[1] + 0.1f * (2.0f * m[3] - 0.25f), -1.0f, 1.0f);
            m[2] = clamp_f32_simple(0.95f * m[2] + 0.05f * (mean_mag - 0.5f - 0.3f * m[3]), -1.0f, 1.0f);
        }

        // 5. R2 / R3 / R3_YOKED Activation-dependent parametric plasticity (activity-gated weight decay preserves dormant theta!)
        if (!freeze_plast && (st.law == LAW_R2_PLAST || st.law == LAW_R3_STRUCT || st.law == LAW_R3_YOKED)) {
            if (f3.meta[cid].r_micro >= kCostWp02Plast) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m[1]) : 0.5f;
                float drive = clamp_f32_simple(err_signed * 0.25f, -1.0f, 1.0f);
                bool any_active = false;
                for (int k = 0; k < 16; ++k) {
                    float hk = h[k];
                    if (std::abs(hk) > 1e-5f) {
                        any_active = true;
                        float dth = p_gate * (0.02f * drive * hk - 0.002f * std::abs(hk) * th[k]);
                        th[k] = clamp_f32_simple(th[k] + dth, -kThetaBound, kThetaBound);
                    }
                }
                if (any_active) {
                    f3.meta[cid].r_micro -= kCostWp02Plast;
                    st.wp02_telem.plast_debit_micro += static_cast<uint64_t>(kCostWp02Plast);
                    st.wp02_telem.param_updates++;
                }
            }
        }

        // 6. R3 (activity/modulation-conditioned) vs R3_YOKED (band-matched activity-independent) structural edits
        if (!freeze_plast && (st.law == LAW_R3_STRUCT || st.law == LAW_R3_YOKED) && st.r3_base_mut_u32 > 0) {
            float mult = 1.0f;
            if (st.law == LAW_R3_STRUCT) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m[1]) : 0.5f;
                float surp = use_m_to_a ? std::max(0.0f, m[3]) : 0.0f;
                mult = 0.2f + 1.8f * p_gate * (0.5f + 0.5f * surp);
            } else {
                // R3_YOKED: same expected band-matched edit rate (~1.0x near receptor x<8, ~0.5x interior), independent of (h,m)
                uint32_t x = cid % f3.grid_w;
                mult = (x < 8u) ? 1.0f : 0.5f;
            }
            uint32_t eff_prob = static_cast<uint32_t>(std::min<double>(
                static_cast<double>(st.r3_base_mut_u32) * static_cast<double>(mult), 4294967295.0));

            for (uint32_t k = 0; k < kF3Slots; ++k) {
                auto o = philox_domain(f3.seed, f3.epoch, phase, cid, PURPOSE_F3_POST_MUT, k);
                if (o.v[0] < eff_prob) {
                    uint32_t field = o.v[1] % 6u; // 0..5 (never sets mode_flag or op_id==6 WRITE_BLOCK4!)
                    uint32_t w = ops[k];
                    uint32_t draw = o.v[2];
                    if (field == 0u) {
                        // Draw op_id in {0,1,2,3,4,5} (explicitly excludes op 6 WRITE_BLOCK4 & op 7 MUTATE_PARAM)
                        uint32_t new_op = draw % 6u;
                        w = (w & ~0x7u) | new_op;
                    } else if (field == 1u) w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3);
                    else if (field == 2u) w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7);
                    else if (field == 3u) w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11);
                    else if (field == 4u) w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19);
                    else                  w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27);
                    ops[k] = w;
                    st.wp02_telem.struct_edits++;
                }
            }
        }
    }

    f3.telem.epochs++;
    f3.telem.encounters += num_pairs;
    f3.epoch++;
}

} // namespace

void wp02_init(Wp02State& st, uint32_t grid_w, uint32_t grid_h, uint64_t seed, uint64_t world_seed,
               Wp02Law law, TouchWorldMode wmode, uint32_t ablation_flags) {
    st.f3 = F3State{};
    st.f3.n_cells = grid_w * grid_h;
    st.f3.grid_w = grid_w;
    st.f3.grid_h = grid_h;
    st.f3.seed = seed;
    st.f3.open_boundary = true;
    st.f3.mutable_ops = (law == LAW_R0_ORIG_F3);
    st.f3.mut_prob_u32 = (law == LAW_R0_ORIG_F3) ? 1048576u : 0u;
    f3_init(st.f3);

    // For non-R0 laws, mask initial op_id in {6,7} to {0..5} so privileged block-copy is absent at init
    if (law != LAW_R0_ORIG_F3) {
        for (uint32_t& w : st.f3.ops) {
            uint32_t op = f3_op_id(w);
            if (op == OP_WRITE || op == OP_MUTATE_PARAM) {
                w = (w & ~0x7u) | (op % 6u);
            }
        }
    }

    st.h.assign(static_cast<size_t>(st.f3.n_cells) * 16, 0.0f);
    st.m.assign(static_cast<size_t>(st.f3.n_cells) * 4, 0.0f);
    st.pred_prev.assign(static_cast<size_t>(st.f3.n_cells) * 4, 0.0f);
    touch_world_init(st.world, world_seed, false);
    st.world_mode = wmode;
    st.law = law;
    st.ablation_flags = ablation_flags;
    st.epochs_per_world_tick = 16;
    st.motor_col_x = (grid_w >= 64) ? 8u : 4u;
    st.r3_base_mut_u32 = 1048576u;
    st.wp02_telem = Wp02Telemetry{};
}

int64_t wp02_conservation_residual(const Wp02State& st) {
    int64_t total_r = 0;
    for (const auto& m : st.f3.meta) total_r += static_cast<int64_t>(m.r_micro);
    int64_t expected = st.f3.initial_total_r
                     + static_cast<int64_t>(st.f3.telem.r_inflow)
                     - static_cast<int64_t>(st.f3.telem.r_debit)
                     - static_cast<int64_t>(st.wp02_telem.plast_debit_micro)
                     - static_cast<int64_t>(st.f3.telem.r_dissip)
                     - static_cast<int64_t>(st.f3.telem.r_overflow);
    return total_r - expected;
}

float wp02_read_motor_patch(const Wp02State& st) {
    uint32_t y0 = st.f3.grid_h / 4;
    uint32_t y1 = y0 + std::max(1u, st.f3.grid_h / 2);
    uint32_t mx = std::min(st.motor_col_x, st.f3.grid_w - 1);
    double sum = 0.0;
    uint32_t cnt = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        uint32_t cid = y * st.f3.grid_w + mx;
        sum += static_cast<double>(st.f3.act[static_cast<size_t>(cid) * 16 + 4]);
        cnt++;
    }
    return cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
}

void wp02_inject_receptor_patch(Wp02State& st, const float rec[4]) {
    uint32_t y0 = st.f3.grid_h / 4;
    uint32_t y1 = y0 + std::max(1u, st.f3.grid_h / 2);
    for (uint32_t y = y0; y < y1; ++y) {
        uint32_t cid = y * st.f3.grid_w + 0u;
        float* a = st.f3.act.data() + static_cast<size_t>(cid) * 16;
        for (int c = 0; c < 4; ++c) {
            a[c] = clamp_f32_simple(a[c] + rec[c], -kActBound, kActBound);
        }
    }
}

void wp02_commit_predictions(Wp02State& st) {
    for (uint32_t cid = 0; cid < st.f3.n_cells; ++cid) {
        const float* a = st.f3.act.data() + static_cast<size_t>(cid) * 16;
        float* pp = st.pred_prev.data() + static_cast<size_t>(cid) * 4;
        pp[0] = a[8]; pp[1] = a[9]; pp[2] = a[10]; pp[3] = a[11];
    }
}

void wp02_step_world_tick_cpu(Wp02State& st, int num_threads) {
    // Strict causal order: commit prediction BEFORE world observation/injection!
    wp02_commit_predictions(st);
    float motor = wp02_read_motor_patch(st);
    float rec[4] = {};
    touch_world_step(st.world, motor, st.world_mode, rec);
    wp02_inject_receptor_patch(st, rec);
    for (uint32_t k = 0; k < st.epochs_per_world_tick; ++k) {
        wp02_pair_step_cpu_internal(st, num_threads);
    }
    st.wp02_telem.world_ticks++;
}

void wp02_apply_perturbation(Wp02State& st, const std::string& kind, uint64_t pert_seed) {
    if (kind == "reset_act") {
        std::fill(st.f3.act.begin(), st.f3.act.end(), 0.0f);
        std::fill(st.h.begin(), st.h.end(), 0.0f);
    } else if (kind == "damage_random_10pct") {
        for (uint32_t cid = 0; cid < st.f3.n_cells; ++cid) {
            auto o = philox_domain(pert_seed, st.f3.epoch, 0, cid, PURPOSE_SCRAMBLE, 1);
            if ((o.v[0] % 10u) == 0u) {
                for (uint32_t k = 0; k < kF3Slots; ++k) {
                    auto ok = philox_domain(pert_seed, st.f3.epoch, 1, cid, PURPOSE_SCRAMBLE, k);
                    st.f3.theta[static_cast<size_t>(cid) * 16 + k] = u32_to_signed_float(ok.v[0]) * 0.25f;
                    uint32_t w = ok.v[1];
                    if (st.law != LAW_R0_ORIG_F3 && (f3_op_id(w) >= 6u)) w = (w & ~0x7u) | (f3_op_id(w) % 6u);
                    st.f3.ops[static_cast<size_t>(cid) * 16 + k] = w;
                }
            }
        }
    } else if (kind == "lesion_corridor") {
        // Targeted bridge lesion: perturb 50% of cells inside the receptor-to-motor corridor (0 < x <= motor_col_x)
        uint32_t y0 = st.f3.grid_h / 4;
        uint32_t y1 = y0 + std::max(1u, st.f3.grid_h / 2);
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = 1; x <= std::min(st.motor_col_x, st.f3.grid_w - 1); ++x) {
                uint32_t cid = y * st.f3.grid_w + x;
                auto o = philox_domain(pert_seed, st.f3.epoch, 2, cid, PURPOSE_SCRAMBLE, 2);
                if (o.v[0] & 1u) {
                    for (uint32_t k = 0; k < kF3Slots; ++k) {
                        st.f3.theta[static_cast<size_t>(cid) * 16 + k] = 0.0f;
                        st.f3.ops[static_cast<size_t>(cid) * 16 + k] = 0u; // NOP lesion
                    }
                }
            }
        }
    } else if (kind == "freeze_plast") {
        st.ablation_flags |= kWp02FreezePlast;
    } else if (kind == "sever_mod") {
        st.ablation_flags |= (kWp02SeverAtoM | kWp02SeverMtoA);
    }
}

std::string wp02_longitudinal_snapshot_json(const Wp02State& st, double wall_s,
                                            const std::vector<uint32_t>* ref_ops,
                                            const std::vector<float>* ref_theta) {
    double a_norm = 0.0, m_norm = 0.0;
    uint64_t quiet_now = 0;
    for (uint32_t c = 0; c < st.f3.n_cells; ++c) {
        double a2 = 0.0, aabs = 0.0;
        for (int k = 0; k < 16; ++k) {
            double v = st.f3.act[static_cast<size_t>(c) * 16 + k];
            a2 += v * v; aabs += std::abs(v);
        }
        a_norm += std::sqrt(a2);
        if (aabs < 0.05) quiet_now++;
        double m2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            double mv = st.m[static_cast<size_t>(c) * 4 + k];
            m2 += mv * mv;
        }
        m_norm += std::sqrt(m2);
    }
    double n = std::max(1.0, static_cast<double>(st.f3.n_cells));

    double op_hamming_frac = 0.0, theta_l1 = 0.0;
    if (ref_ops && ref_ops->size() == st.f3.ops.size()) {
        uint64_t diff = 0;
        for (size_t i = 0; i < st.f3.ops.size(); ++i) if (st.f3.ops[i] != (*ref_ops)[i]) diff++;
        op_hamming_frac = static_cast<double>(diff) / static_cast<double>(st.f3.ops.size());
    }
    if (ref_theta && ref_theta->size() == st.f3.theta.size()) {
        double s = 0.0;
        for (size_t i = 0; i < st.f3.theta.size(); ++i) s += std::abs(st.f3.theta[i] - (*ref_theta)[i]);
        theta_l1 = s / static_cast<double>(st.f3.theta.size());
    }

    const auto& w = st.world;
    double hit_rate = w.trials_harmful > 0 ? static_cast<double>(w.withdraw_on_harmful) / w.trials_harmful : 0.0;
    double fa_rate = w.trials_harmless > 0 ? static_cast<double>(w.withdraw_on_harmless) / w.trials_harmless : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "{\"substrate\":\"WP02\",\"law\":" << static_cast<uint32_t>(st.law)
        << ",\"epoch\":" << st.f3.epoch
        << ",\"world_tick\":" << w.tick
        << ",\"wall_s\":" << wall_s
        << ",\"mean_act_l2\":" << (a_norm / n)
        << ",\"mean_mod_l2\":" << (m_norm / n)
        << ",\"quiet_cell_frac\":" << (static_cast<double>(quiet_now) / n)
        << ",\"op_hamming_drift\":" << op_hamming_frac
        << ",\"theta_l1_drift\":" << theta_l1
        << ",\"conservation_dr\":" << wp02_conservation_residual(st)
        << ",\"safety_flags\":" << st.f3.telem.safety_flags
        << ",\"param_updates\":" << st.wp02_telem.param_updates
        << ",\"struct_edits\":" << st.wp02_telem.struct_edits
        << ",\"trials_harmful\":" << w.trials_harmful
        << ",\"trials_harmless\":" << w.trials_harmless
        << ",\"hit_rate\":" << hit_rate
        << ",\"fa_rate\":" << fa_rate
        << ",\"net_world_score\":" << touch_world_net_score(w)
        << "}";
    return oss.str();
}

// ---- Hardened v2 SHA-256 Checkpointing for WP-02 (full F3 + h/m/pred_prev + TouchWorldState) ----
struct Wp02CkptHeaderV2 {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t law;
    uint32_t world_mode;
    uint32_t ablation_flags;
    uint32_t epochs_per_world_tick;
    uint32_t motor_col_x;
    uint32_t r3_base_mut_u32;
    uint32_t f3_flags;
    uint64_t seed;
    uint64_t epoch;
    uint64_t generation_id;
    int64_t initial_total_r;
    F3Telemetry f3_telem;
    Wp02Telemetry wp02_telem;
    TouchWorldState world;
    char law_config_sha256[65];
    char binary_msl_sha256[65];
    char backend_tag[16];
};

static constexpr uint32_t kWp02CkptMagic = 0x57503032u; // "WP02"

bool save_wp02_checkpoint(const Wp02State& st, const std::string& dir,
                          const CkptProvenance& prov, std::string* out_sha256) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    static std::atomic<uint64_t> g_seq{1};
    uint64_t gen_id = (static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) << 16)
                    ^ g_seq.fetch_add(1, std::memory_order_relaxed);

    std::string ckpt_name = "ckpt_wp02_" + std::to_string(st.f3.epoch) + "_g" + std::to_string(gen_id) + ".bin";
    std::string ckpt_path = dir + "/" + ckpt_name;

    Wp02CkptHeaderV2 hdr{};
    hdr.magic = kWp02CkptMagic;
    hdr.version = 2u;
    hdr.n_cells = st.f3.n_cells;
    hdr.grid_w = st.f3.grid_w;
    hdr.grid_h = st.f3.grid_h;
    hdr.law = static_cast<uint32_t>(st.law);
    hdr.world_mode = static_cast<uint32_t>(st.world_mode);
    hdr.ablation_flags = st.ablation_flags;
    hdr.epochs_per_world_tick = st.epochs_per_world_tick;
    hdr.motor_col_x = st.motor_col_x;
    hdr.r3_base_mut_u32 = st.r3_base_mut_u32;
    hdr.f3_flags = (st.f3.mutable_ops ? 1u : 0u) | (st.f3.open_boundary ? 2u : 0u) | (st.f3.enable_telemetry ? 8u : 0u);
    hdr.seed = st.f3.seed;
    hdr.epoch = st.f3.epoch;
    hdr.generation_id = gen_id;
    hdr.initial_total_r = st.f3.initial_total_r;
    hdr.f3_telem = st.f3.telem;
    hdr.wp02_telem = st.wp02_telem;
    hdr.world = st.world;
    std::strncpy(hdr.law_config_sha256, prov.law_config_sha256.c_str(), 64);
    std::strncpy(hdr.binary_msl_sha256, prov.binary_msl_sha256.c_str(), 64);
    std::strncpy(hdr.backend_tag, prov.backend_tag.c_str(), 15);

    size_t body_len = sizeof(hdr)
                    + st.f3.act.size() * sizeof(float)
                    + st.f3.ops.size() * sizeof(uint32_t)
                    + st.f3.theta.size() * sizeof(float)
                    + st.f3.meta.size() * sizeof(CellMetaF3)
                    + st.f3.reg.size() * sizeof(RegionMembership)
                    + st.f3.bank_fp16.size() * sizeof(F3BankOpFP16)
                    + st.h.size() * sizeof(float)
                    + st.m.size() * sizeof(float)
                    + st.pred_prev.size() * sizeof(float);
    std::vector<uint8_t> buf(body_len + 32);
    size_t off = 0;
    auto push = [&](const void* p, size_t n) { std::memcpy(buf.data() + off, p, n); off += n; };
    push(&hdr, sizeof(hdr));
    push(st.f3.act.data(), st.f3.act.size() * sizeof(float));
    push(st.f3.ops.data(), st.f3.ops.size() * sizeof(uint32_t));
    push(st.f3.theta.data(), st.f3.theta.size() * sizeof(float));
    push(st.f3.meta.data(), st.f3.meta.size() * sizeof(CellMetaF3));
    push(st.f3.reg.data(), st.f3.reg.size() * sizeof(RegionMembership));
    push(st.f3.bank_fp16.data(), st.f3.bank_fp16.size() * sizeof(F3BankOpFP16));
    push(st.h.data(), st.h.size() * sizeof(float));
    push(st.m.data(), st.m.size() * sizeof(float));
    push(st.pred_prev.data(), st.pred_prev.size() * sizeof(float));

    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    std::memcpy(buf.data() + body_len, digest.data(), 32);
    std::string hex = Sha256::to_hex(digest);

    if (!write_file_atomic_wp02(ckpt_path, buf.data(), buf.size())) return false;

    std::string mf_name = "manifest_wp02_" + std::to_string(st.f3.epoch) + "_g" + std::to_string(gen_id) + ".json";
    std::ostringstream mf;
    mf << "{\n  \"version\": 2,\n  \"substrate\": \"WP02\",\n  \"epoch\": " << st.f3.epoch
       << ",\n  \"world_tick\": " << st.world.tick
       << ",\n  \"checkpoint_file\": \"" << ckpt_name
       << "\",\n  \"checkpoint_sha256\": \"" << hex << "\"\n}\n";
    std::string mf_body = mf.str();
    if (!write_file_atomic_wp02(dir + "/" + mf_name, mf_body.data(), mf_body.size())) return false;
    std::string cur_body = mf_name + "\n";
    if (!write_file_atomic_wp02(dir + "/CURRENT_MANIFEST", cur_body.data(), cur_body.size())) return false;
    if (!fsync_dir_wp02(dir)) return false;
    if (out_sha256) *out_sha256 = hex;
    return true;
}

bool load_wp02_checkpoint(Wp02State& st, const std::string& dir,
                          const CkptExpected& expected, std::string* out_err, std::string* out_sha256) {
    auto fail = [&](const std::string& msg) { if (out_err) *out_err = msg; return false; };
    std::ifstream cur(dir + "/CURRENT_MANIFEST");
    if (!cur) return fail("Missing CURRENT_MANIFEST");
    std::string mf_name; std::getline(cur, mf_name);
    std::ifstream mf(dir + "/" + mf_name);
    if (!mf) return fail("Missing manifest file");
    std::string line, ckpt_file, mf_sha;
    auto ext = [](const std::string& l, const std::string& k) -> std::string {
        auto p = l.find("\"" + k + "\""); if (p == std::string::npos) return "";
        auto q1 = l.find('"', l.find(':', p) + 1); auto q2 = l.find('"', q1 + 1);
        return (q1 != std::string::npos && q2 != std::string::npos) ? l.substr(q1 + 1, q2 - q1 - 1) : "";
    };
    while (std::getline(mf, line)) {
        auto a = ext(line, "checkpoint_file"); if (!a.empty()) ckpt_file = a;
        auto b = ext(line, "checkpoint_sha256"); if (!b.empty()) mf_sha = b;
    }
    if (ckpt_file.empty() || mf_sha.size() != 64) return fail("Corrupt WP02 manifest");

    std::ifstream ifs(dir + "/" + ckpt_file, std::ios::binary | std::ios::ate);
    if (!ifs) return fail("Cannot open WP02 checkpoint");
    std::streamsize fsize = ifs.tellg();
    if (fsize < static_cast<std::streamsize>(sizeof(Wp02CkptHeaderV2) + 32)) return fail("Truncated WP02 checkpoint");
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(buf.data()), fsize);

    size_t body_len = buf.size() - 32;
    Sha256 sha; sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    if (std::memcmp(digest.data(), buf.data() + body_len, 32) != 0) return fail("WP02 SHA-256 footer mismatch");
    std::string hex = Sha256::to_hex(digest);
    if (hex != mf_sha) return fail("WP02 SHA-256 manifest mismatch");

    Wp02CkptHeaderV2 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kWp02CkptMagic || hdr.version != 2u) return fail("Invalid WP02 magic/version");
    if (expected.check_seed && hdr.seed != expected.seed) return fail("WP02 seed mismatch");
    if (expected.check_law_sha && !expected.law_config_sha256.empty() &&
        std::string(hdr.law_config_sha256) != expected.law_config_sha256) return fail("WP02 law_config_sha256 mismatch");

    st.f3.n_cells = hdr.n_cells; st.f3.grid_w = hdr.grid_w; st.f3.grid_h = hdr.grid_h;
    st.law = static_cast<Wp02Law>(hdr.law);
    st.world_mode = static_cast<TouchWorldMode>(hdr.world_mode);
    st.ablation_flags = hdr.ablation_flags;
    st.epochs_per_world_tick = hdr.epochs_per_world_tick;
    st.motor_col_x = hdr.motor_col_x;
    st.r3_base_mut_u32 = hdr.r3_base_mut_u32;
    st.f3.mutable_ops = (hdr.f3_flags & 1u) != 0;
    st.f3.open_boundary = (hdr.f3_flags & 2u) != 0;
    st.f3.enable_telemetry = (hdr.f3_flags & 8u) != 0;
    st.f3.seed = hdr.seed; st.f3.epoch = hdr.epoch; st.f3.initial_total_r = hdr.initial_total_r;
    st.f3.telem = hdr.f3_telem; st.wp02_telem = hdr.wp02_telem; st.world = hdr.world;

    st.f3.act.resize(static_cast<size_t>(hdr.n_cells) * 16);
    st.f3.ops.resize(static_cast<size_t>(hdr.n_cells) * 16);
    st.f3.theta.resize(static_cast<size_t>(hdr.n_cells) * 16);
    st.f3.meta.resize(hdr.n_cells);
    st.f3.reg.resize(hdr.n_cells);
    st.h.resize(static_cast<size_t>(hdr.n_cells) * 16);
    st.m.resize(static_cast<size_t>(hdr.n_cells) * 4);
    st.pred_prev.resize(static_cast<size_t>(hdr.n_cells) * 4);

    size_t off = sizeof(hdr);
    auto pull = [&](void* p, size_t n) { std::memcpy(p, buf.data() + off, n); off += n; };
    pull(st.f3.act.data(), st.f3.act.size() * sizeof(float));
    pull(st.f3.ops.data(), st.f3.ops.size() * sizeof(uint32_t));
    pull(st.f3.theta.data(), st.f3.theta.size() * sizeof(float));
    pull(st.f3.meta.data(), st.f3.meta.size() * sizeof(CellMetaF3));
    pull(st.f3.reg.data(), st.f3.reg.size() * sizeof(RegionMembership));
    pull(st.f3.bank_fp16.data(), st.f3.bank_fp16.size() * sizeof(F3BankOpFP16));
    pull(st.h.data(), st.h.size() * sizeof(float));
    pull(st.m.data(), st.m.size() * sizeof(float));
    pull(st.pred_prev.data(), st.pred_prev.size() * sizeof(float));

    st.f3.bank_fp32.resize(kF3BankOps * kF3OpFloats);
    for (uint32_t b = 0; b < kF3BankOps; ++b) {
        float* dst = st.f3.bank_fp32.data() + b * kF3OpFloats;
        for (int k = 0; k < 64; ++k) dst[k] = fp16_to_float32(st.f3.bank_fp16[b].U[k]);
        for (int k = 0; k < 64; ++k) dst[64 + k] = fp16_to_float32(st.f3.bank_fp16[b].V[k]);
        for (int k = 0; k < 16; ++k) dst[128 + k] = fp16_to_float32(st.f3.bank_fp16[b].b[k]);
    }
    if (out_sha256) *out_sha256 = hex;
    return true;
}

} // namespace c3f
