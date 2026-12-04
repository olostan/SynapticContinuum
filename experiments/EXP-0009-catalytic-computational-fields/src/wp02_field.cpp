#include "wp02_field.hpp"
#include "c3f_metal.hpp"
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

inline float sanitize_f32(float v, uint64_t& safety_flags) {
    if (!std::isfinite(v)) {
        safety_flags |= kSafetyNonFinite;
        return 0.0f;
    }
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
                for (int c = 0; c < 16; ++c) a_pre[s][c] = sanitize_f32(a_pre[s][c], lt.safety_flags);
                std::memcpy(a_work[s], a_pre[s], 16 * sizeof(float));
                std::memcpy(P_pre[s], f3.ops.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(uint32_t));
                std::memcpy(th_pre[s], f3.theta.data() + static_cast<size_t>(cid) * 16, 16 * sizeof(float));
                for (int c = 0; c < 16; ++c) th_pre[s][c] = sanitize_f32(th_pre[s][c], lt.safety_flags);
                r_rem[s] = f3.meta[cid].r_micro;
                for (int c = 0; c < 16; ++c) W[s][c] = 0.0f;
            }

            for (int s = 0; s < 2; ++s) {
                uint32_t cid = c_id[s];
                float m0 = use_m_to_a ? sanitize_f32(st.m[static_cast<size_t>(cid) * 4 + 0], lt.safety_flags) : 0.0f;
                float proj_scale = 0.5f + 0.5f * sigmoid_f32(2.0f * m0); // strictly in [0.5, 1.0]

                for (uint32_t k = 0; k < kF3Slots; ++k) {
                    uint32_t w = P_pre[s][k];
                    uint32_t op = f3_op_id(w);
                    if (op == OP_WRITE || op == OP_MUTATE_PARAM) op = OP_NOP;

                    uint32_t src = f3_src(w);
                    uint32_t dst = f3_dst(w);
                    uint32_t param_idx = f3_param_idx(w);
                    uint32_t gain_q = f3_gain_q(w);
                    float alpha_s = (static_cast<float>(gain_q) - 128.0f) * (1.0f / 128.0f);
                    float alpha_pos = static_cast<float>(gain_q) * (1.0f / 255.0f);

                    if (op == OP_MIX) {
                        float val = a_work[s][dst] + 0.5f * alpha_s * (a_work[s][src] - a_work[s][dst]) + 0.1f * th_pre[s][dst];
                        val = sanitize_f32(val, lt.safety_flags);
                        if (val < -kActBound) { lt.clip_count++; val = -kActBound; }
                        else if (val > kActBound) { lt.clip_count++; val = kActBound; }
                        a_work[s][dst] = val;
                    } else if (op == OP_GATE) {
                        float val = a_work[s][dst] * sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                        a_work[s][dst] = sanitize_f32(val, lt.safety_flags);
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
                                proj[r] = sanitize_f32(acc, lt.safety_flags);
                            }
                            float next_a[16];
                            for (int i = 0; i < 16; ++i) {
                                float uv = 0.0f;
                                for (int r = 0; r < 4; ++r) uv += U[i * 4 + r] * proj[r];
                                float val = sanitize_f32(a_work[s][i] + proj_scale * (uv + b[i]), lt.safety_flags);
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
                        a_work[s][dst] = sanitize_f32(val, lt.safety_flags);
                    }
                }
            }

            // Pair-reduced bounded diffusion commit (exact WP-01 law)
            for (int c = 0; c < 16; ++c) {
                float w_eff = std::min(W[0][c] + W[1][c], kDiffuseCap);
                float delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
                float v0 = sanitize_f32(a_work[0][c] + delta, lt.safety_flags);
                float v1 = sanitize_f32(a_work[1][c] - delta, lt.safety_flags);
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
    uint32_t rec_y0 = f3.grid_h / 4;
    uint32_t rec_y1 = rec_y0 + std::max(1u, f3.grid_h / 2);

    for (uint32_t cid = 0; cid < f3.n_cells; ++cid) {
        float* a = f3.act.data() + static_cast<size_t>(cid) * 16;
        float* h = st.h.data() + static_cast<size_t>(cid) * 16;
        float* m = st.m.data() + static_cast<size_t>(cid) * 4;
        const float* pred = st.pred_prev.data() + static_cast<size_t>(cid) * 4;
        float* th = f3.theta.data() + static_cast<size_t>(cid) * 16;
        uint32_t* ops = f3.ops.data() + static_cast<size_t>(cid) * 16;

        uint32_t x = cid % f3.grid_w;
        uint32_t y = cid / f3.grid_w;
        bool is_receptor = (x == 0u && y >= rec_y0 && y < rec_y1);

        // Sanitize state inputs before any arithmetic or rint()
        for (int c = 0; c < 16; ++c) {
            a[c] = sanitize_f32(a[c], f3.telem.safety_flags);
            h[c] = sanitize_f32(h[c], f3.telem.safety_flags);
            th[c] = sanitize_f32(th[c], f3.telem.safety_flags);
        }
        for (int c = 0; c < 4; ++c) m[c] = sanitize_f32(m[c], f3.telem.safety_flags);

        // 1. Multiplicative damping/leak via m[2] (allows dormancy without constant bias!)
        float m2 = use_m_to_a ? m[2] : 0.0f;
        float leak = 0.05f * sigmoid_f32(2.0f * m2);
        float a_abs_sum = 0.0f;
        for (int c = 0; c < 16; ++c) {
            a[c] = sanitize_f32(a[c] * (1.0f - leak), f3.telem.safety_flags);
            a_abs_sum += std::abs(a[c]);
        }
        if (a_abs_sum < 0.05f) st.wp02_telem.quiet_cell_samples++;

        // 2. Multi-timescale eligibility traces:
        //    h[0..3]  = fast signed trace of sensory channels a[0..3] (decay 0.50)
        //    h[4..7]  = world-tick-scale slow signed trace of sensory a[0..3] (decay 0.99, half-life ~69 ep = 4.3 ticks)
        //    h[8..11] = world-tick-scale slow signed trace of motor/internal a[4..7] (decay 0.99)
        //    h[12..15]= medium unsigned magnitude trace of (|a[c]| + |a[4+c]|)/2 (decay 0.95)
        for (int c = 0; c < 4; ++c) {
            h[c]      = sanitize_f32(0.50f * h[c] + 0.50f * a[c], f3.telem.safety_flags);
            h[4 + c]  = sanitize_f32(0.99f * h[4 + c] + 0.01f * a[c], f3.telem.safety_flags);
            h[8 + c]  = sanitize_f32(0.99f * h[8 + c] + 0.01f * a[4 + c], f3.telem.safety_flags);
            h[12 + c] = sanitize_f32(0.95f * h[12 + c] + 0.05f * 0.5f * (std::abs(a[c]) + std::abs(a[4 + c])), f3.telem.safety_flags);
        }

        // 3. Local self-consistency error (interior a[0..3] vs committed pred_prev)
        //    + receptor-local external sensory error (ONLY at x=0 receptor patch, never broadcast!)
        float err_sq = 0.0f;
        float err_vec[4];
        for (int c = 0; c < 4; ++c) {
            float p_c = sanitize_f32(pred[c], f3.telem.safety_flags);
            float e_local = sanitize_f32(a[c] - p_c, f3.telem.safety_flags);
            err_sq += e_local * e_local;
            if (is_receptor) {
                err_vec[c] = clamp_f32_simple(sanitize_f32(st.ext_err_receptor[c], f3.telem.safety_flags), -1.0f, 1.0f);
            } else {
                err_vec[c] = clamp_f32_simple(e_local, -1.0f, 1.0f);
            }
        }
        float local_err = sanitize_f32(std::sqrt(err_sq) * 0.5f, f3.telem.safety_flags);
        float local_err_clamped = clamp_f32_simple(local_err, 0.0f, 100.0f);
        st.wp02_telem.local_consistency_err_micro_sum += static_cast<uint64_t>(std::rint(local_err_clamped * 1e6f));

        // 4. Reciprocal modulation update m[0..3] (unless clamped or a->m severed)
        if (clamp_m) {
            m[0] = m[1] = m[2] = m[3] = 0.0f;
        } else if (!sever_a_to_m) {
            float ext_sal = std::abs(a[2]) + std::abs(a[3]); // delayed damage / gain salience
            float err_mag = is_receptor
                ? 0.25f * (std::abs(err_vec[0]) + std::abs(err_vec[1]) + std::abs(err_vec[2]) + std::abs(err_vec[3]))
                : local_err;
            float surprise_in = std::tanh(0.5f * err_mag + 0.5f * ext_sal);
            m[3] = clamp_f32_simple(sanitize_f32(0.9f * m[3] + 0.1f * surprise_in, f3.telem.safety_flags), -1.0f, 1.0f);
            float mean_mag = 0.25f * (h[12] + h[13] + h[14] + h[15]);
            m[0] = clamp_f32_simple(sanitize_f32(0.95f * m[0] + 0.05f * (0.5f * m[3] - 0.5f * (mean_mag - 0.5f)), f3.telem.safety_flags), -1.0f, 1.0f);
            m[1] = clamp_f32_simple(sanitize_f32(0.9f * m[1] + 0.1f * (2.0f * m[3] - 0.25f), f3.telem.safety_flags), -1.0f, 1.0f);
            m[2] = clamp_f32_simple(sanitize_f32(0.95f * m[2] + 0.05f * (mean_mag - 0.5f - 0.3f * m[3]), f3.telem.safety_flags), -1.0f, 1.0f);
        }

        // 5. R2 / R3 / R3_YOKED Activation-dependent channel-aligned parametric plasticity
        if (!freeze_plast && (st.law == LAW_R2_PLAST || st.law == LAW_R3_STRUCT || st.law == LAW_R3_YOKED)) {
            if (f3.meta[cid].r_micro >= kCostWp02Plast) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m[1]) : 0.5f;
                bool any_active = false;
                for (int k = 0; k < 16; ++k) {
                    float hk = h[k];
                    if (std::abs(hk) > 1e-5f) {
                        any_active = true;
                        float drive = err_vec[k & 3];
                        float dth = p_gate * (0.02f * drive * hk - 0.002f * std::abs(hk) * th[k]);
                        th[k] = clamp_f32_simple(sanitize_f32(th[k] + dth, f3.telem.safety_flags), -kThetaBound, kThetaBound);
                    }
                }
                if (any_active) {
                    f3.meta[cid].r_micro -= kCostWp02Plast;
                    st.wp02_telem.plast_debit_micro += static_cast<uint64_t>(kCostWp02Plast);
                    st.wp02_telem.param_updates++;
                }
            }
        }

        // 6. R3 (activity/modulation-modulated random single-field edits) vs R3_YOKED (approximate band-calibrated control)
        if (!freeze_plast && (st.law == LAW_R3_STRUCT || st.law == LAW_R3_YOKED) && st.r3_base_mut_u32 > 0) {
            float mult = 1.0f;
            if (st.law == LAW_R3_STRUCT) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m[1]) : 0.5f;
                float surp = use_m_to_a ? std::max(0.0f, m[3]) : 0.0f;
                mult = 0.2f + 1.8f * p_gate * (0.5f + 0.5f * surp);
            } else {
                // R3_YOKED: approximate band-calibrated rate control (0.70 near receptor x<8, 0.55 interior), independent of (h,m)
                mult = (x < 8u) ? 0.70f : 0.55f;
            }
            uint32_t eff_prob = static_cast<uint32_t>(std::min<double>(
                static_cast<double>(st.r3_base_mut_u32) * static_cast<double>(mult), 4294967295.0));

            for (uint32_t k = 0; k < kF3Slots; ++k) {
                auto o = philox_domain(f3.seed, f3.epoch, phase, cid, PURPOSE_F3_POST_MUT, k);
                if (o.v[0] < eff_prob) {
                    uint32_t field = o.v[1] % 6u; // 0..5 (never sets mode_flag or op_id==6 WRITE_BLOCK4!)
                    uint32_t old_w = ops[k];
                    uint32_t w = old_w;
                    uint32_t draw = o.v[2];
                    if (field == 0u) {
                        uint32_t new_op = draw % 6u;
                        w = (w & ~0x7u) | new_op;
                    } else if (field == 1u) w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3);
                    else if (field == 2u) w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7);
                    else if (field == 3u) w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11);
                    else if (field == 4u) w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19);
                    else                  w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27);
                    ops[k] = w;
                    st.wp02_telem.struct_proposals++;
                    if (w != old_w) {
                        st.wp02_telem.struct_effective_edits++;
                        if (x < 8u) st.wp02_telem.struct_eff_near_rec++;
                        else st.wp02_telem.struct_eff_interior++;
                    } else {
                        st.wp02_telem.struct_noop_edits++;
                    }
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
               Wp02Law law, TouchWorldMode wmode, uint32_t ablation_flags, uint32_t r3_base_mut_u32) {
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
    st.ops_init = st.f3.ops;
    st.theta_init = st.f3.theta;
    for (int c = 0; c < 4; ++c) st.ext_err_receptor[c] = 0.0f;

    touch_world_init(st.world, world_seed, false);
    st.world_mode = wmode;
    st.law = law;
    st.ablation_flags = ablation_flags;
    st.epochs_per_world_tick = 16;
    st.motor_col_x = (grid_w >= 64) ? 8u : 4u;
    st.r3_base_mut_u32 = r3_base_mut_u32;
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
        float v = st.f3.act[static_cast<size_t>(cid) * 16 + 4];
        if (std::isfinite(v)) sum += static_cast<double>(v);
        cnt++;
    }
    return cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
}

void wp02_read_receptor_pred_patch(const Wp02State& st, float out_pred[4]) {
    uint32_t y0 = st.f3.grid_h / 4;
    uint32_t y1 = y0 + std::max(1u, st.f3.grid_h / 2);
    double sum[4] = {};
    uint32_t cnt = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        uint32_t cid = y * st.f3.grid_w + 0u;
        const float* a = st.f3.act.data() + static_cast<size_t>(cid) * 16;
        for (int c = 0; c < 4; ++c) {
            if (std::isfinite(a[8 + c])) sum[c] += static_cast<double>(a[8 + c]);
        }
        cnt++;
    }
    for (int c = 0; c < 4; ++c) {
        out_pred[c] = cnt > 0 ? static_cast<float>(sum[c] / cnt) : 0.0f;
    }
}

void wp02_score_external_prediction(Wp02State& st, const float ext_pred[4],
                                    const float rec[4], const float prev_rec[4]) {
    bool is_event = (std::abs(rec[0]) + std::abs(rec[1]) + std::abs(rec[2]) + std::abs(rec[3])) > 1e-6f;
    for (int c = 0; c < 4; ++c) {
        bool fin = std::isfinite(ext_pred[c]) && std::isfinite(rec[c]) && std::isfinite(prev_rec[c]);
        if (!fin) {
            st.f3.telem.safety_flags |= kSafetyNonFinite;
            st.ext_err_receptor[c] = 0.0f;
            continue;
        }
        // Raw unclipped finite difference for MSE; clipped [-4, +4] ONLY for plasticity input!
        double raw_e = static_cast<double>(rec[c]) - static_cast<double>(ext_pred[c]);
        st.ext_err_receptor[c] = clamp_f32_simple(static_cast<float>(raw_e), -4.0f, 4.0f);
        double rd = static_cast<double>(rec[c]);
        double pd = rd - static_cast<double>(prev_rec[c]);
        st.wp02_telem.ext_pred_sq_err[c] += raw_e * raw_e;
        st.wp02_telem.zero_pred_sq_err[c] += rd * rd;
        st.wp02_telem.persist_pred_sq_err[c] += pd * pd;
        if (is_event) {
            st.wp02_telem.event_pred_sq_err[c] += raw_e * raw_e;
            st.wp02_telem.event_zero_sq_err[c] += rd * rd;
        }
    }
    if (is_event) st.wp02_telem.event_ticks++;
    st.wp02_telem.ext_pred_ticks++;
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
    // Strict causal order: commit external receptor forecast + interior pred_prev BEFORE world observation!
    float ext_pred[4] = {};
    wp02_read_receptor_pred_patch(st, ext_pred);
    wp02_commit_predictions(st);

    float prev_rec[4];
    for (int c = 0; c < 4; ++c) prev_rec[c] = st.world.last_rec[c];

    float motor = wp02_read_motor_patch(st);
    float rec[4] = {};
    touch_world_step(st.world, motor, st.world_mode, rec);

    // Score actual external sensory forecast against raw transducer rec[0..3]
    wp02_score_external_prediction(st, ext_pred, rec, prev_rec);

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
    } else if (kind == "sever_a_to_m") {
        st.ablation_flags |= kWp02SeverAtoM;
    } else if (kind == "sever_m_to_a") {
        st.ablation_flags |= kWp02SeverMtoA;
    } else if (kind == "clamp_m") {
        st.ablation_flags |= kWp02ClampM;
    }
    // "sham" or "none" is an exact no-op
}

void wp02_init_window_prev(Wp02WindowPrev& prev, const Wp02State& st) {
    const auto& w = st.world;
    const auto& t = st.wp02_telem;
    prev.initialized = true;
    prev.epochs = st.f3.epoch;
    prev.world_ticks = w.tick;
    prev.trials_harmful = w.trials_harmful;
    prev.trials_harmless = w.trials_harmless;
    prev.trials_catch = w.trials_catch;
    prev.withdraw_on_harmful = w.withdraw_on_harmful;
    prev.withdraw_on_harmless = w.withdraw_on_harmless;
    prev.withdraw_on_catch = w.withdraw_on_catch;
    prev.damage_events = w.damage_events;
    prev.gain_events = w.safe_harvest_events;
    prev.struct_proposals = t.struct_proposals;
    prev.struct_effective_edits = t.struct_effective_edits;
    prev.struct_eff_near_rec = t.struct_eff_near_rec;
    prev.struct_eff_interior = t.struct_eff_interior;
    prev.local_consistency_err_micro_sum = t.local_consistency_err_micro_sum;
    prev.ext_pred_ticks = t.ext_pred_ticks;
    prev.event_ticks = t.event_ticks;
    for (int c = 0; c < 4; ++c) {
        prev.ext_pred_sq_err[c] = t.ext_pred_sq_err[c];
        prev.zero_pred_sq_err[c] = t.zero_pred_sq_err[c];
        prev.persist_pred_sq_err[c] = t.persist_pred_sq_err[c];
        prev.event_pred_sq_err[c] = t.event_pred_sq_err[c];
        prev.event_zero_sq_err[c] = t.event_zero_sq_err[c];
    }
}

Wp02FrozenEvalResult wp02_run_frozen_eval_probe(const Wp02State& st, uint64_t probe_seed,
                                                uint32_t n_ticks, MetalEngine* metal,
                                                bool reset_dyn_state, int num_threads) {
    Wp02State clone = st;
    clone.ablation_flags |= kWp02FreezePlast;
    clone.world_mode = TW_NORMAL;
    bool r0_masked = false;
    if (clone.law == LAW_R0_ORIG_F3) {
        // Explicitly mask R0 writes & mutations during frozen probe so R0 is evaluated with frozen rules!
        clone.f3.mutable_ops = false;
        clone.f3.mut_prob_u32 = 0u;
        r0_masked = true;
    }
    if (reset_dyn_state) {
        std::fill(clone.f3.act.begin(), clone.f3.act.end(), 0.0f);
        std::fill(clone.h.begin(), clone.h.end(), 0.0f);
        std::fill(clone.m.begin(), clone.m.end(), 0.0f);
        std::fill(clone.pred_prev.begin(), clone.pred_prev.end(), 0.0f);
        for (int c = 0; c < 4; ++c) clone.ext_err_receptor[c] = 0.0f;
    }

    // Preserve resource ledger & use observational deltas (never zero plast_debit_micro!)
    Wp02Telemetry t0 = clone.wp02_telem;
    touch_world_init(clone.world, probe_seed, false, st.world.harmful_polarity);

    double motor_harm_sum = 0.0, motor_harmless_sum = 0.0;
    uint64_t motor_harm_cnt = 0, motor_harmless_cnt = 0;

    if (metal != nullptr) {
        // Run whole probe in ONE Metal residency batch if we don't need per-tick motor readout,
        // OR step 1 tick at a time? Wait: 120 single-tick calls would allocate buffers 120x.
        // Instead, run the full 120 ticks in ONE Metal call (fast ~0.22s at 128x128!) when metal != nullptr!
        metal->run_wp02_world_ticks(clone, n_ticks);
        // Note: motor_harmful_mean/harmless_mean are left 0 when batched on GPU, OR we can compute hit/fa/score/MSE directly from clone.world & clone.wp02_telem!
    } else {
        for (uint32_t t = 0; t < n_ticks; ++t) {
            if (clone.world.phase == TW_PHASE_CONTACT_SCORE) {
                float mv = wp02_read_motor_patch(clone);
                if (clone.world.trial_type == TW_TRIAL_HARMFUL) {
                    motor_harm_sum += static_cast<double>(mv);
                    motor_harm_cnt++;
                } else if (clone.world.trial_type == TW_TRIAL_HARMLESS) {
                    motor_harmless_sum += static_cast<double>(mv);
                    motor_harmless_cnt++;
                }
            }
            wp02_step_world_tick_cpu(clone, num_threads);
        }
    }

    Wp02FrozenEvalResult res;
    res.probe_seed = probe_seed;
    res.n_ticks = n_ticks;
    res.reset_dyn_state = reset_dyn_state;
    res.probe_r0_masked_frozen = r0_masked;
    res.probe_conservation_dr = wp02_conservation_residual(clone);
    res.probe_safety_flags = clone.f3.telem.safety_flags;
    res.probe_valid = (res.probe_conservation_dr == 0 && res.probe_safety_flags == 0);
    res.trials_harmful = clone.world.trials_harmful;
    res.trials_harmless = clone.world.trials_harmless;
    res.trials_catch = clone.world.trials_catch;
    res.hit_rate = clone.world.trials_harmful > 0
        ? static_cast<double>(clone.world.withdraw_on_harmful) / clone.world.trials_harmful : 0.0;
    res.fa_rate = clone.world.trials_harmless > 0
        ? static_cast<double>(clone.world.withdraw_on_harmless) / clone.world.trials_harmless : 0.0;
    res.catch_fa_rate = clone.world.trials_catch > 0
        ? static_cast<double>(clone.world.withdraw_on_catch) / clone.world.trials_catch : 0.0;
    res.net_score_per_trial = touch_world_score_per_trial(clone.world);

    uint64_t d_pticks = clone.wp02_telem.ext_pred_ticks - t0.ext_pred_ticks;
    uint64_t d_evticks = clone.wp02_telem.event_ticks - t0.event_ticks;
    res.ext_pred_ticks = d_pticks;
    res.event_ticks = d_evticks;
    double denom_ch = std::max(1.0, static_cast<double>(d_pticks));
    double denom_all = denom_ch * 4.0;
    double denom_ev = std::max(1.0, static_cast<double>(d_evticks) * 4.0);
    double s_ext = 0.0, s_zero = 0.0, s_pers = 0.0, s_ev = 0.0, s_ev_z = 0.0;
    for (int c = 0; c < 4; ++c) {
        double de = clone.wp02_telem.ext_pred_sq_err[c] - t0.ext_pred_sq_err[c];
        res.ext_pred_mse_ch[c] = de / denom_ch;
        s_ext += de;
        s_zero += (clone.wp02_telem.zero_pred_sq_err[c] - t0.zero_pred_sq_err[c]);
        s_pers += (clone.wp02_telem.persist_pred_sq_err[c] - t0.persist_pred_sq_err[c]);
        s_ev += (clone.wp02_telem.event_pred_sq_err[c] - t0.event_pred_sq_err[c]);
        s_ev_z += (clone.wp02_telem.event_zero_sq_err[c] - t0.event_zero_sq_err[c]);
    }
    res.ext_pred_mse = s_ext / denom_all;
    res.zero_pred_mse = s_zero / denom_all;
    res.persist_pred_mse = s_pers / denom_all;
    res.event_pred_mse = s_ev / denom_ev;
    res.event_zero_mse = s_ev_z / denom_ev;
    res.motor_harmful_mean = motor_harm_cnt > 0 ? motor_harm_sum / motor_harm_cnt : 0.0;
    res.motor_harmless_mean = motor_harmless_cnt > 0 ? motor_harmless_sum / motor_harmless_cnt : 0.0;
    return res;
}

std::string wp02_longitudinal_snapshot_json(const Wp02State& st, double wall_s,
                                            Wp02WindowPrev* prev_win,
                                            const Wp02FrozenEvalResult* frozen_eval) {
    double a_norm = 0.0, m_norm = 0.0;
    double m_sum[4] = {};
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
            m_sum[k] += mv;
        }
        m_norm += std::sqrt(m2);
    }
    double n = std::max(1.0, static_cast<double>(st.f3.n_cells));

    // Drift relative to true whole-root epoch-0 state (persisted across segments!)
    double op_hamming_frac = 0.0, theta_l1 = 0.0;
    if (st.ops_init.size() == st.f3.ops.size() && !st.ops_init.empty()) {
        uint64_t diff = 0;
        for (size_t i = 0; i < st.f3.ops.size(); ++i) if (st.f3.ops[i] != st.ops_init[i]) diff++;
        op_hamming_frac = static_cast<double>(diff) / static_cast<double>(st.f3.ops.size());
    }
    if (st.theta_init.size() == st.f3.theta.size() && !st.theta_init.empty()) {
        double s = 0.0;
        for (size_t i = 0; i < st.f3.theta.size(); ++i) s += std::abs(st.f3.theta[i] - st.theta_init[i]);
        theta_l1 = s / static_cast<double>(st.f3.theta.size());
    }

    const auto& w = st.world;
    const auto& t = st.wp02_telem;
    double cum_hit = w.trials_harmful > 0 ? static_cast<double>(w.withdraw_on_harmful) / w.trials_harmful : 0.0;
    double cum_fa = w.trials_harmless > 0 ? static_cast<double>(w.withdraw_on_harmless) / w.trials_harmless : 0.0;
    double cum_catch_fa = w.trials_catch > 0 ? static_cast<double>(w.withdraw_on_catch) / w.trials_catch : 0.0;

    // Windowed deltas since previous snapshot
    Wp02WindowPrev base{};
    if (prev_win && prev_win->initialized) base = *prev_win;

    uint64_t d_ep = (st.f3.epoch >= base.epochs) ? (st.f3.epoch - base.epochs) : st.f3.epoch;
    uint64_t d_harm = (w.trials_harmful >= base.trials_harmful) ? (w.trials_harmful - base.trials_harmful) : w.trials_harmful;
    uint64_t d_harmless = (w.trials_harmless >= base.trials_harmless) ? (w.trials_harmless - base.trials_harmless) : w.trials_harmless;
    uint64_t d_catch = (w.trials_catch >= base.trials_catch) ? (w.trials_catch - base.trials_catch) : w.trials_catch;
    uint64_t d_hits = (w.withdraw_on_harmful >= base.withdraw_on_harmful) ? (w.withdraw_on_harmful - base.withdraw_on_harmful) : w.withdraw_on_harmful;
    uint64_t d_fa = (w.withdraw_on_harmless >= base.withdraw_on_harmless) ? (w.withdraw_on_harmless - base.withdraw_on_harmless) : w.withdraw_on_harmless;
    uint64_t d_cfa = (w.withdraw_on_catch >= base.withdraw_on_catch) ? (w.withdraw_on_catch - base.withdraw_on_catch) : w.withdraw_on_catch;
    uint64_t d_dmg = (w.damage_events >= base.damage_events) ? (w.damage_events - base.damage_events) : w.damage_events;
    uint64_t d_gain = (w.safe_harvest_events >= base.gain_events) ? (w.safe_harvest_events - base.gain_events) : w.safe_harvest_events;
    uint64_t d_sprop = (t.struct_proposals >= base.struct_proposals) ? (t.struct_proposals - base.struct_proposals) : t.struct_proposals;
    uint64_t d_seff = (t.struct_effective_edits >= base.struct_effective_edits) ? (t.struct_effective_edits - base.struct_effective_edits) : t.struct_effective_edits;
    uint64_t d_snear = (t.struct_eff_near_rec >= base.struct_eff_near_rec) ? (t.struct_eff_near_rec - base.struct_eff_near_rec) : t.struct_eff_near_rec;
    uint64_t d_sint = (t.struct_eff_interior >= base.struct_eff_interior) ? (t.struct_eff_interior - base.struct_eff_interior) : t.struct_eff_interior;
    uint64_t d_lc = (t.local_consistency_err_micro_sum >= base.local_consistency_err_micro_sum)
        ? (t.local_consistency_err_micro_sum - base.local_consistency_err_micro_sum) : t.local_consistency_err_micro_sum;
    uint64_t d_pticks = (t.ext_pred_ticks >= base.ext_pred_ticks) ? (t.ext_pred_ticks - base.ext_pred_ticks) : t.ext_pred_ticks;
    uint64_t d_evticks = (t.event_ticks >= base.event_ticks) ? (t.event_ticks - base.event_ticks) : t.event_ticks;

    double d_ext_sq = 0.0, d_zero_sq = 0.0, d_pers_sq = 0.0, d_ev_sq = 0.0, d_evz_sq = 0.0;
    double d_ext_ch[4] = {}, d_zero_ch[4] = {}, d_pers_ch[4] = {};
    for (int c = 0; c < 4; ++c) {
        d_ext_ch[c] = std::max(0.0, t.ext_pred_sq_err[c] - base.ext_pred_sq_err[c]);
        d_zero_ch[c] = std::max(0.0, t.zero_pred_sq_err[c] - base.zero_pred_sq_err[c]);
        d_pers_ch[c] = std::max(0.0, t.persist_pred_sq_err[c] - base.persist_pred_sq_err[c]);
        d_ext_sq += d_ext_ch[c];
        d_zero_sq += d_zero_ch[c];
        d_pers_sq += d_pers_ch[c];
        d_ev_sq += std::max(0.0, t.event_pred_sq_err[c] - base.event_pred_sq_err[c]);
        d_evz_sq += std::max(0.0, t.event_zero_sq_err[c] - base.event_zero_sq_err[c]);
    }
    double ch_den = d_pticks > 0 ? static_cast<double>(d_pticks) : 1.0;

    double win_hit = d_harm > 0 ? static_cast<double>(d_hits) / d_harm : 0.0;
    double win_fa = d_harmless > 0 ? static_cast<double>(d_fa) / d_harmless : 0.0;
    double win_cfa = d_catch > 0 ? static_cast<double>(d_cfa) / d_catch : 0.0;
    uint64_t d_total_trials = d_harm + d_harmless + d_catch;
    double win_score_per_trial = d_total_trials > 0
        ? (kWorldSafeGain * static_cast<double>(d_gain)
           - kWorldDamageCost * static_cast<double>(d_dmg)
           - kWorldOppCost * static_cast<double>(d_fa + d_cfa)) / d_total_trials
        : 0.0;
    double win_ext_mse = d_pticks > 0 ? d_ext_sq / (static_cast<double>(d_pticks) * 4.0) : 0.0;
    double win_zero_mse = d_pticks > 0 ? d_zero_sq / (static_cast<double>(d_pticks) * 4.0) : 0.0;
    double win_pers_mse = d_pticks > 0 ? d_pers_sq / (static_cast<double>(d_pticks) * 4.0) : 0.0;
    double win_ev_mse = d_evticks > 0 ? d_ev_sq / (static_cast<double>(d_evticks) * 4.0) : 0.0;
    double win_evz_mse = d_evticks > 0 ? d_evz_sq / (static_cast<double>(d_evticks) * 4.0) : 0.0;
    double win_local_err = (d_ep > 0) ? (static_cast<double>(d_lc) / (1e6 * static_cast<double>(d_ep) * n)) : 0.0;

    if (prev_win) {
        prev_win->initialized = true;
        prev_win->epochs = st.f3.epoch;
        prev_win->world_ticks = w.tick;
        prev_win->trials_harmful = w.trials_harmful;
        prev_win->trials_harmless = w.trials_harmless;
        prev_win->trials_catch = w.trials_catch;
        prev_win->withdraw_on_harmful = w.withdraw_on_harmful;
        prev_win->withdraw_on_harmless = w.withdraw_on_harmless;
        prev_win->withdraw_on_catch = w.withdraw_on_catch;
        prev_win->damage_events = w.damage_events;
        prev_win->gain_events = w.safe_harvest_events;
        prev_win->struct_proposals = t.struct_proposals;
        prev_win->struct_effective_edits = t.struct_effective_edits;
        prev_win->struct_eff_near_rec = t.struct_eff_near_rec;
        prev_win->struct_eff_interior = t.struct_eff_interior;
        prev_win->local_consistency_err_micro_sum = t.local_consistency_err_micro_sum;
        prev_win->ext_pred_ticks = t.ext_pred_ticks;
        prev_win->event_ticks = t.event_ticks;
        for (int c = 0; c < 4; ++c) {
            prev_win->ext_pred_sq_err[c] = t.ext_pred_sq_err[c];
            prev_win->zero_pred_sq_err[c] = t.zero_pred_sq_err[c];
            prev_win->persist_pred_sq_err[c] = t.persist_pred_sq_err[c];
            prev_win->event_pred_sq_err[c] = t.event_pred_sq_err[c];
            prev_win->event_zero_sq_err[c] = t.event_zero_sq_err[c];
        }
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "{\"substrate\":\"WP02\",\"law\":" << static_cast<uint32_t>(st.law)
        << ",\"epoch\":" << st.f3.epoch
        << ",\"world_tick\":" << w.tick
        << ",\"wall_s\":" << wall_s
        << ",\"mean_act_l2\":" << (a_norm / n)
        << ",\"mean_mod_l2\":" << (m_norm / n)
        << ",\"m_mean\":[" << (m_sum[0] / n) << "," << (m_sum[1] / n) << "," << (m_sum[2] / n) << "," << (m_sum[3] / n) << "]"
        << ",\"quiet_cell_frac\":" << (static_cast<double>(quiet_now) / n)
        << ",\"op_hamming_drift\":" << op_hamming_frac
        << ",\"theta_l1_drift\":" << theta_l1
        << ",\"conservation_dr\":" << wp02_conservation_residual(st)
        << ",\"safety_flags\":" << st.f3.telem.safety_flags
        << ",\"param_updates\":" << t.param_updates
        << ",\"struct_proposals\":" << t.struct_proposals
        << ",\"struct_effective_edits\":" << t.struct_effective_edits
        << ",\"struct_noop_edits\":" << t.struct_noop_edits
        << ",\"struct_eff_near_rec\":" << t.struct_eff_near_rec
        << ",\"struct_eff_interior\":" << t.struct_eff_interior
        << ",\"harmful_polarity\":" << static_cast<int>(w.harmful_polarity)
        << ",\"trials_harmful\":" << w.trials_harmful
        << ",\"trials_harmless\":" << w.trials_harmless
        << ",\"trials_catch\":" << w.trials_catch
        << ",\"hit_rate\":" << cum_hit
        << ",\"fa_rate\":" << cum_fa
        << ",\"catch_fa_rate\":" << cum_catch_fa
        << ",\"net_world_score\":" << touch_world_net_score(w)
        << ",\"net_score_per_trial\":" << touch_world_score_per_trial(w)
        << ",\"win_hit_rate\":" << win_hit
        << ",\"win_fa_rate\":" << win_fa
        << ",\"win_catch_fa_rate\":" << win_cfa
        << ",\"win_net_score_per_trial\":" << win_score_per_trial
        << ",\"win_ext_pred_ticks\":" << d_pticks
        << ",\"win_event_ticks\":" << d_evticks
        << ",\"win_ext_pred_mse\":" << win_ext_mse
        << ",\"win_zero_pred_mse\":" << win_zero_mse
        << ",\"win_persist_pred_mse\":" << win_pers_mse
        << ",\"win_ext_pred_mse_ch\":[" << (d_ext_ch[0] / ch_den) << "," << (d_ext_ch[1] / ch_den) << "," << (d_ext_ch[2] / ch_den) << "," << (d_ext_ch[3] / ch_den) << "]"
        << ",\"win_zero_pred_mse_ch\":[" << (d_zero_ch[0] / ch_den) << "," << (d_zero_ch[1] / ch_den) << "," << (d_zero_ch[2] / ch_den) << "," << (d_zero_ch[3] / ch_den) << "]"
        << ",\"win_persist_pred_mse_ch\":[" << (d_pers_ch[0] / ch_den) << "," << (d_pers_ch[1] / ch_den) << "," << (d_pers_ch[2] / ch_den) << "," << (d_pers_ch[3] / ch_den) << "]"
        << ",\"win_event_pred_mse\":" << win_ev_mse
        << ",\"win_event_zero_mse\":" << win_evz_mse
        << ",\"win_local_consistency_err\":" << win_local_err
        << ",\"win_struct_proposals\":" << d_sprop
        << ",\"win_struct_effective_edits\":" << d_seff
        << ",\"win_struct_eff_near_rec\":" << d_snear
        << ",\"win_struct_eff_interior\":" << d_sint
        << ",\"yoked_dmg_pulses\":" << w.yoked_dmg_pulses
        << ",\"yoked_gain_pulses\":" << w.yoked_gain_pulses;

    if (frozen_eval) {
        oss << ",\"frozen_eval\":{\"probe_seed\":" << frozen_eval->probe_seed
            << ",\"n_ticks\":" << frozen_eval->n_ticks
            << ",\"probe_valid\":" << (frozen_eval->probe_valid ? "true" : "false")
            << ",\"probe_r0_masked_frozen\":" << (frozen_eval->probe_r0_masked_frozen ? "true" : "false")
            << ",\"probe_init_mode\":\"" << (frozen_eval->reset_dyn_state ? "reset_dyn" : "natural") << "\""
            << ",\"probe_conservation_dr\":" << frozen_eval->probe_conservation_dr
            << ",\"probe_safety_flags\":" << frozen_eval->probe_safety_flags
            << ",\"trials_harmful\":" << frozen_eval->trials_harmful
            << ",\"trials_harmless\":" << frozen_eval->trials_harmless
            << ",\"trials_catch\":" << frozen_eval->trials_catch
            << ",\"ext_pred_ticks\":" << frozen_eval->ext_pred_ticks
            << ",\"event_ticks\":" << frozen_eval->event_ticks
            << ",\"hit_rate\":" << frozen_eval->hit_rate
            << ",\"fa_rate\":" << frozen_eval->fa_rate
            << ",\"catch_fa_rate\":" << frozen_eval->catch_fa_rate
            << ",\"net_score_per_trial\":" << frozen_eval->net_score_per_trial
            << ",\"ext_pred_mse\":" << frozen_eval->ext_pred_mse
            << ",\"zero_pred_mse\":" << frozen_eval->zero_pred_mse
            << ",\"persist_pred_mse\":" << frozen_eval->persist_pred_mse
            << ",\"ext_pred_mse_ch\":[" << frozen_eval->ext_pred_mse_ch[0] << "," << frozen_eval->ext_pred_mse_ch[1] << "," << frozen_eval->ext_pred_mse_ch[2] << "," << frozen_eval->ext_pred_mse_ch[3] << "]"
            << ",\"event_pred_mse\":" << frozen_eval->event_pred_mse
            << ",\"event_zero_mse\":" << frozen_eval->event_zero_mse
            << ",\"motor_harmful_mean\":" << frozen_eval->motor_harmful_mean
            << ",\"motor_harmless_mean\":" << frozen_eval->motor_harmless_mean
            << "}";
    }
    oss << "}";
    return oss.str();
}

// ---- Hardened v3 SHA-256 Checkpointing for WP-02 (full F3 + h/m/pred_prev + ops_init/theta_init + TouchWorldState) ----
struct Wp02CkptHeaderV3 {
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
    uint32_t f3_mut_prob_u32;
    uint32_t reserved_pad;
    float ext_err_receptor[4];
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
static constexpr uint32_t kWp02CkptVersion = 3u;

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

    Wp02CkptHeaderV3 hdr{};
    hdr.magic = kWp02CkptMagic;
    hdr.version = kWp02CkptVersion;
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
    hdr.f3_mut_prob_u32 = st.f3.mut_prob_u32;
    for (int c = 0; c < 4; ++c) hdr.ext_err_receptor[c] = st.ext_err_receptor[c];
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

    const std::vector<uint32_t>& ops_init_ref = (st.ops_init.size() == st.f3.ops.size()) ? st.ops_init : st.f3.ops;
    const std::vector<float>& theta_init_ref = (st.theta_init.size() == st.f3.theta.size()) ? st.theta_init : st.f3.theta;

    size_t body_len = sizeof(hdr)
                    + st.f3.act.size() * sizeof(float)
                    + st.f3.ops.size() * sizeof(uint32_t)
                    + st.f3.theta.size() * sizeof(float)
                    + st.f3.meta.size() * sizeof(CellMetaF3)
                    + st.f3.reg.size() * sizeof(RegionMembership)
                    + st.f3.bank_fp16.size() * sizeof(F3BankOpFP16)
                    + st.h.size() * sizeof(float)
                    + st.m.size() * sizeof(float)
                    + st.pred_prev.size() * sizeof(float)
                    + ops_init_ref.size() * sizeof(uint32_t)
                    + theta_init_ref.size() * sizeof(float);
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
    push(ops_init_ref.data(), ops_init_ref.size() * sizeof(uint32_t));
    push(theta_init_ref.data(), theta_init_ref.size() * sizeof(float));

    Sha256 sha;
    sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    std::memcpy(buf.data() + body_len, digest.data(), 32);
    std::string hex = Sha256::to_hex(digest);

    if (!write_file_atomic_wp02(ckpt_path, buf.data(), buf.size())) return false;

    std::string mf_name = "manifest_wp02_" + std::to_string(st.f3.epoch) + "_g" + std::to_string(gen_id) + ".json";
    std::ostringstream mf;
    mf << "{\n  \"version\": " << kWp02CkptVersion
       << ",\n  \"substrate\": \"WP02\",\n  \"epoch\": " << st.f3.epoch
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
                          const Wp02CkptExpected& expected, std::string* out_err, std::string* out_sha256) {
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
    if (fsize < static_cast<std::streamsize>(sizeof(Wp02CkptHeaderV3) + 32)) return fail("Truncated WP02 checkpoint");
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(buf.data()), fsize);
    if (!ifs) return fail("Failed reading WP02 checkpoint");

    size_t body_len = buf.size() - 32;
    Sha256 sha; sha.update(buf.data(), body_len);
    auto digest = sha.finalize();
    if (std::memcmp(digest.data(), buf.data() + body_len, 32) != 0) return fail("WP02 SHA-256 footer mismatch");
    std::string hex = Sha256::to_hex(digest);
    if (hex != mf_sha) return fail("WP02 SHA-256 manifest mismatch");

    Wp02CkptHeaderV3 hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kWp02CkptMagic || hdr.version != kWp02CkptVersion) return fail("Invalid WP02 magic/version");
    if (hdr.grid_w == 0 || hdr.grid_h == 0 ||
        static_cast<uint64_t>(hdr.grid_w) * static_cast<uint64_t>(hdr.grid_h) != static_cast<uint64_t>(hdr.n_cells) ||
        hdr.n_cells > (1u << 24)) {
        return fail("Invalid WP02 grid dimensions in header");
    }
    if (hdr.law > static_cast<uint32_t>(LAW_R3_YOKED)) return fail("Invalid WP02 law enum in header");
    if (hdr.world_mode > static_cast<uint32_t>(TW_YOKED_OUTCOME)) return fail("Invalid WP02 world_mode enum in header");

    // Validate exact payload length BEFORE allocating or copying
    uint64_t nc = static_cast<uint64_t>(hdr.n_cells);
    uint64_t expected_body = static_cast<uint64_t>(sizeof(Wp02CkptHeaderV3))
                           + nc * 16ull * sizeof(float)             // act
                           + nc * 16ull * sizeof(uint32_t)          // ops
                           + nc * 16ull * sizeof(float)             // theta
                           + nc * sizeof(CellMetaF3)                // meta
                           + nc * sizeof(RegionMembership)          // reg
                           + static_cast<uint64_t>(kF3BankOps) * sizeof(F3BankOpFP16) // bank_fp16
                           + nc * 16ull * sizeof(float)             // h
                           + nc * 4ull * sizeof(float)              // m
                           + nc * 4ull * sizeof(float)              // pred_prev
                           + nc * 16ull * sizeof(uint32_t)          // ops_init
                           + nc * 16ull * sizeof(float);            // theta_init
    if (static_cast<uint64_t>(body_len) != expected_body) {
        return fail("WP02 checkpoint payload length mismatch");
    }

    // Validate expected provenance & experiment parameters
    if (expected.base.check_shape &&
        (hdr.n_cells != expected.base.n_cells || hdr.grid_w != expected.base.grid_w || hdr.grid_h != expected.base.grid_h)) {
        return fail("WP02 shape mismatch");
    }
    if (expected.base.check_seed && hdr.seed != expected.base.seed) return fail("WP02 seed mismatch");
    if (expected.base.check_law_sha && !expected.base.law_config_sha256.empty() &&
        std::string(hdr.law_config_sha256) != expected.base.law_config_sha256) {
        return fail("WP02 law_config_sha256 mismatch");
    }
    if (expected.check_binary_sha && !expected.binary_msl_sha256.empty() &&
        std::string(hdr.binary_msl_sha256) != expected.binary_msl_sha256) {
        return fail("WP02 binary_msl_sha256 mismatch");
    }
    if (expected.check_law && hdr.law != static_cast<uint32_t>(expected.law)) return fail("WP02 law mismatch");
    if (expected.check_world_mode && hdr.world_mode != static_cast<uint32_t>(expected.world_mode)) return fail("WP02 world_mode mismatch");
    if (expected.check_world_seed && hdr.world.world_seed != expected.world_seed) return fail("WP02 world_seed mismatch");
    if (expected.check_ablation_flags && hdr.ablation_flags != expected.ablation_flags) return fail("WP02 ablation_flags mismatch");
    if (expected.check_r3_mut && hdr.r3_base_mut_u32 != expected.r3_base_mut_u32) return fail("WP02 r3_base_mut_u32 mismatch");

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
    st.f3.mut_prob_u32 = hdr.f3_mut_prob_u32;
    for (int c = 0; c < 4; ++c) st.ext_err_receptor[c] = hdr.ext_err_receptor[c];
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
    st.ops_init.resize(static_cast<size_t>(hdr.n_cells) * 16);
    st.theta_init.resize(static_cast<size_t>(hdr.n_cells) * 16);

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
    pull(st.ops_init.data(), st.ops_init.size() * sizeof(uint32_t));
    pull(st.theta_init.data(), st.theta_init.size() * sizeof(float));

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
