#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace wp05_kc {

// Native law variants (all preserve indirect top-K emission/reception, zero concept nodes):
// 0 = L0_ARF_ADD:      Original WP04-KC additive ARF
// 1 = L1_ARF_DYN_REC:  Context-conditioned dynamic receptor q_eff(r,a) + receptive gain g_rec(r,a,m)
// 2 = L2_ARF_BILINEAR: Compact rank-r_b + Hadamard multiplicative local transition (incoming x context)
// 3 = L3_ARF_HYBRID:   Combined L1 dynamic reception + L2 bilinear local transition
enum LawType : int32_t {
    LAW_ARF_ADD = 0,
    LAW_ARF_DYN_REC = 1,
    LAW_ARF_BILINEAR = 2,
    LAW_ARF_HYBRID = 3,
};

struct LawConfigC {
    int32_t law_type;         // 0=ADD, 1=DYN_REC, 2=BILINEAR, 3=HYBRID
    int32_t num_units;        // N
    int32_t state_dim;        // d (e.g. 8)
    int32_t sig_dim;          // ds (e.g. 8)
    int32_t obs_dim;          // do (e.g. 16)
    int32_t num_classes;      // C (e.g. 4)
    int32_t top_k_receptive;  // K (e.g. 4)
    int32_t dyn_rec_rank;     // r_q (e.g. 2) for L1/L3
    int32_t bilinear_rank;    // r_b (e.g. 2) for L2/L3
    int32_t aperture_mode;    // 0=full observation, 1=split_half_AB (units 0..N/2-1 see obs[0:do/2], N/2..N-1 see obs[do/2:do])
    float affinity_threshold; // 0.05
    float state_bound;        // 4.0
    float param_bound;        // 3.0
    float local_lr_readout;   // 0.08
    float local_lr_bias;      // 0.03
    float tau_r_min;          // 1.5
    float tau_r_max;          // 24.0
    float tau_a_min;          // 0.8
    float tau_a_max;          // 3.0
    float tau_m;              // 4.0
    float tau_z;              // 6.0
};

inline bool has_dyn_rec(int32_t law_type) {
    return law_type == LAW_ARF_DYN_REC || law_type == LAW_ARF_HYBRID;
}

inline bool has_bilinear(int32_t law_type) {
    return law_type == LAW_ARF_BILINEAR || law_type == LAW_ARF_HYBRID;
}

inline int32_t law_param_count(const LawConfigC& c) {
    int32_t N = c.num_units;
    int32_t d = c.state_dim;
    int32_t ds = c.sig_dim;
    int32_t do_ = c.obs_dim;
    int32_t C = c.num_classes;
    int32_t base = N + N + N * d * do_ + N * d * d + N * d + N * ds + N * ds + N + N * 6 + N * C * d + C;
    int32_t extra = 0;
    if (has_dyn_rec(c.law_type)) {
        int32_t rq = c.dyn_rec_rank;
        // Q_ctx_u [N, ds, rq], Q_ctx_v [N, rq, d], g_rec_w [N, d], g_rec_b [N, d], g_rec_m [N]
        extra += N * ds * rq + N * rq * d + N * d + N * d + N;
    }
    if (has_bilinear(c.law_type)) {
        int32_t rb = c.bilinear_rank;
        // B_ctx [N, rb, d], B_in [N, rb, d], B_out [N, d, rb], w_had [N, d]
        extra += N * rb * d + N * rb * d + N * d * rb + N * d;
    }
    return base + extra;
}

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float sigmoidf(float x) {
    float xc = clampf(x, -15.0f, 15.0f);
    return 1.0f / (1.0f + std::exp(-xc));
}

struct LawParamView {
    // Base L0 parameters (identical layout to WP04 ARF)
    const float* log_tau_a; // [N]
    const float* log_tau_r; // [N]
    const float* U_sens;    // [N, d, do]
    const float* W_loc;     // [N, d, d]
    const float* b_loc;     // [N, d]
    const float* q_rec;     // [N, ds]
    const float* s_emit;    // [N, ds]
    const float* thresh;    // [N]
    const float* M_mod;     // [N, 2, 3]
    const float* V_out;     // [N, C, d]
    const float* b_out;     // [C]

    // Optional L1/L3 dynamic reception parameters
    const float* Q_ctx_u;   // [N, ds, rq]
    const float* Q_ctx_v;   // [N, rq, d]
    const float* g_rec_w;   // [N, d]
    const float* g_rec_b;   // [N, d]
    const float* g_rec_m;   // [N]

    // Optional L2/L3 bilinear local transition parameters
    const float* B_ctx;     // [N, rb, d]
    const float* B_in;      // [N, rb, d]
    const float* B_out;     // [N, d, rb]
    const float* w_had;     // [N, d]
};

struct LawWorkspace {
    std::vector<float> clipped_params;
    std::vector<float> lam_a;      // [N]
    std::vector<float> lam_r;      // [N]
    std::vector<float> s_norm;     // [N * ds]
    std::vector<float> base_aff;   // [N * N] (used when !has_dyn_rec)
    std::vector<float> q_eff_norm; // [N * ds] (used when has_dyn_rec)
    std::vector<float> a;          // [N * d]
    std::vector<float> r;          // [N * d]
    std::vector<float> m;          // [N * 2]
    std::vector<float> z;          // [N * d]
    std::vector<float> a_next;     // [N * d]
    std::vector<float> r_next;     // [N * d]
    std::vector<float> m_next;     // [N * 2]
    std::vector<float> z_next;     // [N * d]
    std::vector<float> sens_drive; // [N * d]
    std::vector<float> payloads;   // [N * d]
    std::vector<float> u_rec;      // [N * d]
    std::vector<uint8_t> emit_mask;// [N]
    std::vector<int32_t> emit_idx; // [N]

    // Per-candidate evaluation buffers across M episodes
    std::vector<float> probs_all;       // [M * C]
    std::vector<float> final_states;    // [M * N * d]
    std::vector<float> idle_em_means;   // [M]
    std::vector<float> centered_states; // [M * N * d]

    void reserve(const LawConfigC& c, int32_t M) {
        int32_t N = c.num_units;
        int32_t d = c.state_dim;
        int32_t ds = c.sig_dim;
        int32_t C = c.num_classes;
        int32_t P = law_param_count(c);
        clipped_params.resize(P);
        lam_a.resize(N);
        lam_r.resize(N);
        s_norm.resize(N * ds);
        base_aff.resize(N * N);
        q_eff_norm.resize(N * ds);
        a.resize(N * d);
        r.resize(N * d);
        m.resize(N * 2);
        z.resize(N * d);
        a_next.resize(N * d);
        r_next.resize(N * d);
        m_next.resize(N * 2);
        z_next.resize(N * d);
        sens_drive.resize(N * d);
        payloads.resize(N * d);
        u_rec.resize(N * d);
        emit_mask.resize(N);
        emit_idx.resize(N);
        probs_all.resize(M * C);
        final_states.resize(M * N * d);
        idle_em_means.resize(M);
        centered_states.resize(M * N * d);
    }
};

inline LawParamView bind_and_clip_params(
    const float* raw_params,
    const LawConfigC& c,
    std::vector<float>& dst
) {
    int32_t N = c.num_units;
    int32_t d = c.state_dim;
    int32_t ds = c.sig_dim;
    int32_t do_ = c.obs_dim;
    int32_t C = c.num_classes;
    int32_t P = law_param_count(c);
    if (static_cast<int32_t>(dst.size()) != P) dst.resize(P);

    float B = c.param_bound;
    float log_ta_min = std::log(c.tau_a_min);
    float log_ta_max = std::log(c.tau_a_max);
    float log_tr_min = std::log(c.tau_r_min);
    float log_tr_max = std::log(c.tau_r_max);

    int32_t idx = 0;
    LawParamView v{};

    v.log_tau_a = dst.data() + idx;
    for (int32_t i = 0; i < N; ++i, ++idx) dst[idx] = clampf(raw_params[idx], log_ta_min, log_ta_max);

    v.log_tau_r = dst.data() + idx;
    for (int32_t i = 0; i < N; ++i, ++idx) dst[idx] = clampf(raw_params[idx], log_tr_min, log_tr_max);

    v.U_sens = dst.data() + idx;
    for (int32_t i = 0; i < N * d * do_; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.W_loc = dst.data() + idx;
    for (int32_t i = 0; i < N * d * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.b_loc = dst.data() + idx;
    for (int32_t i = 0; i < N * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.q_rec = dst.data() + idx;
    for (int32_t i = 0; i < N * ds; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.s_emit = dst.data() + idx;
    for (int32_t i = 0; i < N * ds; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.thresh = dst.data() + idx;
    for (int32_t i = 0; i < N; ++i, ++idx) dst[idx] = clampf(raw_params[idx], 0.05f, 2.5f);

    v.M_mod = dst.data() + idx;
    for (int32_t i = 0; i < N * 6; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.V_out = dst.data() + idx;
    for (int32_t i = 0; i < N * C * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    v.b_out = dst.data() + idx;
    for (int32_t i = 0; i < C; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

    if (has_dyn_rec(c.law_type)) {
        int32_t rq = c.dyn_rec_rank;
        v.Q_ctx_u = dst.data() + idx;
        for (int32_t i = 0; i < N * ds * rq; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.Q_ctx_v = dst.data() + idx;
        for (int32_t i = 0; i < N * rq * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.g_rec_w = dst.data() + idx;
        for (int32_t i = 0; i < N * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.g_rec_b = dst.data() + idx;
        for (int32_t i = 0; i < N * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.g_rec_m = dst.data() + idx;
        for (int32_t i = 0; i < N; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);
    }

    if (has_bilinear(c.law_type)) {
        int32_t rb = c.bilinear_rank;
        v.B_ctx = dst.data() + idx;
        for (int32_t i = 0; i < N * rb * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.B_in = dst.data() + idx;
        for (int32_t i = 0; i < N * rb * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.B_out = dst.data() + idx;
        for (int32_t i = 0; i < N * d * rb; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);

        v.w_had = dst.data() + idx;
        for (int32_t i = 0; i < N * d; ++i, ++idx) dst[idx] = clampf(raw_params[idx], -B, B);
    }

    return v;
}

inline void precompute_static_tables(
    const LawParamView& v,
    const LawConfigC& c,
    LawWorkspace& ws
) {
    int32_t N = c.num_units;
    int32_t ds = c.sig_dim;

    for (int32_t i = 0; i < N; ++i) {
        ws.lam_a[i] = std::exp(-1.0f / std::exp(v.log_tau_a[i]));
        ws.lam_r[i] = std::exp(-1.0f / std::exp(v.log_tau_r[i]));
    }

    // Normalized emitter signatures s_norm [N, ds]
    for (int32_t i = 0; i < N; ++i) {
        float ns = 0.0f;
        for (int32_t k = 0; k < ds; ++k) {
            float sv = v.s_emit[i * ds + k];
            ns += sv * sv;
        }
        float inv_s = 1.0f / (std::sqrt(ns) + 1e-6f);
        for (int32_t k = 0; k < ds; ++k) {
            ws.s_norm[i * ds + k] = v.s_emit[i * ds + k] * inv_s;
        }
    }

    // Static affinity matrix [N, N] when dynamic reception is disabled
    if (!has_dyn_rec(c.law_type)) {
        std::vector<float> qn(N * ds);
        for (int32_t i = 0; i < N; ++i) {
            float nq = 0.0f;
            for (int32_t k = 0; k < ds; ++k) {
                float qv = v.q_rec[i * ds + k];
                nq += qv * qv;
            }
            float inv_q = 1.0f / (std::sqrt(nq) + 1e-6f);
            for (int32_t k = 0; k < ds; ++k) {
                qn[i * ds + k] = v.q_rec[i * ds + k] * inv_q;
            }
        }
        for (int32_t j = 0; j < N; ++j) {
            for (int32_t i = 0; i < N; ++i) {
                if (j == i) {
                    ws.base_aff[j * N + i] = 0.0f;
                    continue;
                }
                float dot = 0.0f;
                for (int32_t k = 0; k < ds; ++k) {
                    dot += qn[j * ds + k] * ws.s_norm[i * ds + k];
                }
                float val = dot - c.affinity_threshold;
                ws.base_aff[j * N + i] = val > 0.0f ? val : 0.0f;
            }
        }
    }
}

// Run a single episode of length T from clean state.
// lesion: 0=none, 1=no_reception, 2=no_slow_trace, 3=no_modulation, 4=shuffled_packet
inline void run_episode_kernel(
    const LawParamView& v,
    const LawConfigC& c,
    LawWorkspace& ws,
    const float* obs_seq,
    int32_t T,
    int32_t idle_steps,
    int32_t lesion,
    bool track_eligibility,
    float* out_probs,
    float* out_final_state,
    float* out_idle_mean,
    int32_t* out_emissions_per_tick = nullptr,
    float* out_final_z = nullptr
) {
    int32_t N = c.num_units;
    int32_t d = c.state_dim;
    int32_t ds = c.sig_dim;
    int32_t do_ = c.obs_dim;
    int32_t C = c.num_classes;
    int32_t K = c.top_k_receptive;
    float B_st = c.state_bound;
    float lam_m = std::exp(-1.0f / c.tau_m);
    float lam_z = std::exp(-1.0f / c.tau_z);
    bool dyn_rec = has_dyn_rec(c.law_type);
    bool bilinear = has_bilinear(c.law_type);

    std::fill(ws.a.begin(), ws.a.end(), 0.0f);
    std::fill(ws.r.begin(), ws.r.end(), 0.0f);
    std::fill(ws.m.begin(), ws.m.end(), 0.0f);
    if (track_eligibility) {
        std::fill(ws.z.begin(), ws.z.end(), 0.0f);
    }

    float idle_em_sum = 0.0f;

    for (int32_t t = 0; t < T; ++t) {
        const float* obs_t = obs_seq + t * do_;
        int32_t n_emit = 0;

        // 1 & 2. Sensory drive (with optional partial sensory aperture mask BEFORE U_sens) + thresholded sparse emission
        int32_t half_N = N / 2;
        int32_t half_do = do_ / 2;
        for (int32_t i = 0; i < N; ++i) {
            const float* Ui = v.U_sens + i * d * do_;
            float* sd = ws.sens_drive.data() + i * d;
            float s_sq = 0.0f;
            float a_sq = 0.0f;
            const float* ai = ws.a.data() + i * d;
            int32_t p_lo = 0;
            int32_t p_hi = do_;
            if (c.aperture_mode == 1) {
                if (i < half_N) {
                    p_lo = 0;
                    p_hi = half_do;
                } else {
                    p_lo = half_do;
                    p_hi = do_;
                }
            }
            for (int32_t r_dim = 0; r_dim < d; ++r_dim) {
                const float* Urow = Ui + r_dim * do_;
                float acc = 0.0f;
                for (int32_t p = p_lo; p < p_hi; ++p) {
                    acc += Urow[p] * obs_t[p];
                }
                sd[r_dim] = acc;
                s_sq += acc * acc;
                a_sq += ai[r_dim] * ai[r_dim];
            }
            float m0 = (lesion == 3) ? 0.0f : ws.m[i * 2 + 0];
            float eff_th = v.thresh[i] * std::exp(-0.5f * m0);
            float exc = std::sqrt(a_sq) + 0.5f * std::sqrt(s_sq);
            if (exc > eff_th) {
                ws.emit_mask[i] = 1;
                ws.emit_idx[n_emit++] = i;
            } else {
                ws.emit_mask[i] = 0;
            }
        }

        if (out_emissions_per_tick) out_emissions_per_tick[t] = n_emit;
        if (idle_steps > 0 && t >= 2 && t < 2 + idle_steps) {
            idle_em_sum += static_cast<float>(n_emit);
        }

        // 3. Indirect bounded top-K receptive matching
        std::fill(ws.u_rec.begin(), ws.u_rec.end(), 0.0f);
        if (n_emit > 0 && lesion != 1) {
            // Compute payloads only for emitting units
            for (int32_t e = 0; e < n_emit; ++e) {
                int32_t i = ws.emit_idx[e];
                const float* Wi = v.W_loc + i * d * d;
                const float* ai = ws.a.data() + i * d;
                const float* bi = v.b_loc + i * d;
                float* pi = ws.payloads.data() + i * d;
                for (int32_t r_dim = 0; r_dim < d; ++r_dim) {
                    const float* Wrow = Wi + r_dim * d;
                    float acc = bi[r_dim];
                    for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                        acc += Wrow[k_dim] * ai[k_dim];
                    }
                    pi[r_dim] = std::tanh(acc);
                }
            }

            // If dynamic reception, compute context-conditioned effective receptor q_eff_norm[j]
            if (dyn_rec) {
                int32_t rq = c.dyn_rec_rank;
                for (int32_t j = 0; j < N; ++j) {
                    const float* aj = ws.a.data() + j * d;
                    const float* rj = ws.r.data() + j * d;
                    float ctx[32];
                    for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                        float r_eff = (lesion == 2) ? 0.0f : rj[k_dim];
                        ctx[k_dim] = std::tanh(r_eff + 0.5f * aj[k_dim]);
                    }
                    const float* Qv = v.Q_ctx_v + j * rq * d;
                    float hq[16];
                    for (int32_t q_i = 0; q_i < rq; ++q_i) {
                        float acc = 0.0f;
                        const float* Qv_row = Qv + q_i * d;
                        for (int32_t k_dim = 0; k_dim < d; ++k_dim) acc += Qv_row[k_dim] * ctx[k_dim];
                        hq[q_i] = std::tanh(acc);
                    }
                    const float* Qu = v.Q_ctx_u + j * ds * rq;
                    const float* q_base = v.q_rec + j * ds;
                    float q_raw[32];
                    float nq = 0.0f;
                    for (int32_t s_dim = 0; s_dim < ds; ++s_dim) {
                        float delta = 0.0f;
                        const float* Qu_row = Qu + s_dim * rq;
                        for (int32_t q_i = 0; q_i < rq; ++q_i) delta += Qu_row[q_i] * hq[q_i];
                        float qv = q_base[s_dim] + delta;
                        q_raw[s_dim] = qv;
                        nq += qv * qv;
                    }
                    float inv_q = 1.0f / (std::sqrt(nq) + 1e-6f);
                    float* q_dst = ws.q_eff_norm.data() + j * ds;
                    for (int32_t s_dim = 0; s_dim < ds; ++s_dim) {
                        q_dst[s_dim] = q_raw[s_dim] * inv_q;
                    }
                }
            }

            // Per receiver j, pick top-K emitting units with strictly positive affinity
            for (int32_t j = 0; j < N; ++j) {
                int32_t top_ids[32];
                float top_vals[32];
                int32_t top_cnt = 0;
                int32_t k_cap = K < 32 ? K : 32;

                const float* aff_row = dyn_rec ? nullptr : (ws.base_aff.data() + j * N);
                const float* qj_dyn = dyn_rec ? (ws.q_eff_norm.data() + j * ds) : nullptr;

                for (int32_t e = 0; e < n_emit; ++e) {
                    int32_t src = ws.emit_idx[e];
                    if (src == j) continue;
                    float val = 0.0f;
                    if (!dyn_rec) {
                        val = aff_row[src];
                    } else {
                        const float* s_src = ws.s_norm.data() + src * ds;
                        float dot = 0.0f;
                        for (int32_t s_dim = 0; s_dim < ds; ++s_dim) dot += qj_dyn[s_dim] * s_src[s_dim];
                        val = dot - c.affinity_threshold;
                    }
                    if (val <= 0.0f) continue;

                    if (top_cnt < k_cap) {
                        int32_t pos = top_cnt;
                        while (pos > 0 && (val > top_vals[pos - 1] || (val == top_vals[pos - 1] && src < top_ids[pos - 1]))) {
                            top_vals[pos] = top_vals[pos - 1];
                            top_ids[pos] = top_ids[pos - 1];
                            --pos;
                        }
                        top_vals[pos] = val;
                        top_ids[pos] = src;
                        ++top_cnt;
                    } else if (val > top_vals[k_cap - 1] || (val == top_vals[k_cap - 1] && src < top_ids[k_cap - 1])) {
                        int32_t pos = k_cap - 1;
                        while (pos > 0 && (val > top_vals[pos - 1] || (val == top_vals[pos - 1] && src < top_ids[pos - 1]))) {
                            top_vals[pos] = top_vals[pos - 1];
                            top_ids[pos] = top_ids[pos - 1];
                            --pos;
                        }
                        top_vals[pos] = val;
                        top_ids[pos] = src;
                    }
                }

                if (top_cnt > 0) {
                    float aff_sum = 0.0f;
                    for (int32_t u = 0; u < top_cnt; ++u) aff_sum += top_vals[u];
                    float inv_norm = 1.0f / (aff_sum > 1.0f ? aff_sum : 1.0f);
                    float* uj = ws.u_rec.data() + j * d;
                    for (int32_t u = 0; u < top_cnt; ++u) {
                        float w = top_vals[u] * inv_norm;
                        int32_t src_id = top_ids[u];
                        if (lesion == 4 && n_emit > 1) {
                            // Deterministic mismatched-packet control: shift emitter index within active emitters
                            int32_t pos_e = 0;
                            for (int32_t e = 0; e < n_emit; ++e) {
                                if (ws.emit_idx[e] == src_id) {
                                    pos_e = e;
                                    break;
                                }
                            }
                            src_id = ws.emit_idx[(pos_e + 1) % n_emit];
                        }
                        const float* p_src = ws.payloads.data() + src_id * d;
                        for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                            uj[k_dim] += w * p_src[k_dim];
                        }
                    }

                    // Context-conditioned receptive gain g_rec(r, a, m) in (0, 2)^d
                    if (dyn_rec) {
                        const float* aj = ws.a.data() + j * d;
                        const float* rj = ws.r.data() + j * d;
                        const float* gw = v.g_rec_w + j * d;
                        const float* gb = v.g_rec_b + j * d;
                        float gm = v.g_rec_m[j];
                        float m0 = (lesion == 3) ? 0.0f : ws.m[j * 2 + 0];
                        for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                            float r_eff = (lesion == 2) ? 0.0f : rj[k_dim];
                            float c_k = std::tanh(r_eff + 0.5f * aj[k_dim]);
                            float gain_k = 2.0f * sigmoidf(gw[k_dim] * c_k + gb[k_dim] + gm * m0);
                            uj[k_dim] *= gain_k;
                        }
                    }
                }
            }
        }

        // 4, 5, 6. Heterogeneous-timescale state, optional bilinear interaction, modulation, eligibility
        for (int32_t j = 0; j < N; ++j) {
            const float* Wj = v.W_loc + j * d * d;
            const float* aj = ws.a.data() + j * d;
            const float* rj = ws.r.data() + j * d;
            const float* uj = ws.u_rec.data() + j * d;
            const float* sdj = ws.sens_drive.data() + j * d;
            const float* bj = v.b_loc + j * d;
            float* an = ws.a_next.data() + j * d;
            float* rn = ws.r_next.data() + j * d;

            float comb[32];
            float ctx[32];
            float vin[32];
            for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                float r_eff = (lesion == 2) ? 0.0f : rj[k_dim];
                comb[k_dim] = aj[k_dim] + uj[k_dim] + 0.5f * r_eff;
                if (bilinear) {
                    ctx[k_dim] = std::tanh(r_eff + 0.5f * aj[k_dim]);
                    vin[k_dim] = std::tanh(uj[k_dim] + sdj[k_dim]);
                }
            }

            float bi_drive[32];
            if (bilinear) {
                int32_t rb = c.bilinear_rank;
                const float* Bc = v.B_ctx + j * rb * d;
                const float* Bi = v.B_in + j * rb * d;
                const float* Bo = v.B_out + j * d * rb;
                const float* wh = v.w_had + j * d;

                float h_prod[16];
                for (int32_t b_i = 0; b_i < rb; ++b_i) {
                    float ac = 0.0f, ai_v = 0.0f;
                    const float* Bc_row = Bc + b_i * d;
                    const float* Bi_row = Bi + b_i * d;
                    for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                        ac += Bc_row[k_dim] * ctx[k_dim];
                        ai_v += Bi_row[k_dim] * vin[k_dim];
                    }
                    h_prod[b_i] = std::tanh(ac) * std::tanh(ai_v);
                }
                for (int32_t r_dim = 0; r_dim < d; ++r_dim) {
                    float acc = wh[r_dim] * (ctx[r_dim] * vin[r_dim]);
                    const float* Bo_row = Bo + r_dim * rb;
                    for (int32_t b_i = 0; b_i < rb; ++b_i) {
                        acc += Bo_row[b_i] * h_prod[b_i];
                    }
                    bi_drive[r_dim] = acc;
                }
            }

            float m0 = (lesion == 3) ? 0.0f : ws.m[j * 2 + 0];
            float gain = 1.0f + 0.4f * m0;
            float la = ws.lam_a[j];
            float lr = ws.lam_r[j];

            float act_sq = 0.0f, rec_sq = 0.0f, disc_sq = 0.0f;
            for (int32_t r_dim = 0; r_dim < d; ++r_dim) {
                const float* Wrow = Wj + r_dim * d;
                float drive = sdj[r_dim] + bj[r_dim];
                for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                    drive += Wrow[k_dim] * comb[k_dim];
                }
                if (bilinear) {
                    drive += bi_drive[r_dim];
                }
                float aval = clampf(la * aj[r_dim] + (1.0f - la) * gain * std::tanh(drive), -B_st, B_st);
                float rval = (lesion == 2) ? 0.0f : clampf(lr * rj[r_dim] + (1.0f - lr) * aval, -B_st, B_st);
                an[r_dim] = aval;
                rn[r_dim] = rval;
                act_sq += aval * aval;
                rec_sq += uj[r_dim] * uj[r_dim];
                float diff = aval - rj[r_dim];
                disc_sq += diff * diff;
            }

            if (lesion == 3) {
                ws.m_next[j * 2 + 0] = 0.0f;
                ws.m_next[j * 2 + 1] = 0.0f;
            } else {
                float f0 = std::sqrt(act_sq);
                float f1 = std::sqrt(rec_sq);
                float f2 = std::sqrt(disc_sq);
                const float* Mj = v.M_mod + j * 6;
                float md0 = std::tanh(Mj[0] * f0 + Mj[1] * f1 + Mj[2] * f2);
                float md1 = std::tanh(Mj[3] * f0 + Mj[4] * f1 + Mj[5] * f2);
                ws.m_next[j * 2 + 0] = clampf(lam_m * ws.m[j * 2 + 0] + (1.0f - lam_m) * md0, -1.0f, 1.0f);
                ws.m_next[j * 2 + 1] = clampf(lam_m * ws.m[j * 2 + 1] + (1.0f - lam_m) * md1, -1.0f, 1.0f);
            }

            if (track_eligibility) {
                const float* zj = ws.z.data() + j * d;
                float* zn = ws.z_next.data() + j * d;
                for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                    zn[k_dim] = clampf(lam_z * zj[k_dim] + (1.0f - lam_z) * (an[k_dim] + 0.5f * rn[k_dim]), -B_st, B_st);
                }
            }
        }

        ws.a.swap(ws.a_next);
        ws.r.swap(ws.r_next);
        ws.m.swap(ws.m_next);
        if (track_eligibility) ws.z.swap(ws.z_next);
    }

    // Final readout
    for (int32_t i = 0; i < N * d; ++i) {
        out_final_state[i] = 0.5f * ws.a[i] + 0.5f * ws.r[i];
    }
    if (out_final_z && track_eligibility) {
        std::memcpy(out_final_z, ws.z.data(), sizeof(float) * N * d);
    }

    float logits[16];
    float max_l = -std::numeric_limits<float>::infinity();
    for (int32_t cls = 0; cls < C; ++cls) {
        float acc = v.b_out[cls];
        for (int32_t j = 0; j < N; ++j) {
            const float* Vjc = v.V_out + (j * C + cls) * d;
            const float* fj = out_final_state + j * d;
            for (int32_t k_dim = 0; k_dim < d; ++k_dim) {
                acc += Vjc[k_dim] * fj[k_dim];
            }
        }
        logits[cls] = acc;
        if (acc > max_l) max_l = acc;
    }
    float sum_e = 0.0f;
    for (int32_t cls = 0; cls < C; ++cls) {
        logits[cls] = std::exp(logits[cls] - max_l);
        sum_e += logits[cls];
    }
    float inv_se = 1.0f / (sum_e + 1e-12f);
    for (int32_t cls = 0; cls < C; ++cls) {
        out_probs[cls] = logits[cls] * inv_se;
    }

    *out_idle_mean = (idle_steps > 0) ? (idle_em_sum / static_cast<float>(idle_steps)) : 0.0f;
}

// Objective flags bitmask:
// bit 0 (1): use_teacher_ce (0 -> oracle CE)
// bit 1 (2): use_cka_depth
struct ObjectiveDataC {
    int32_t M;
    const float* obs_concat;        // concatenated episodes
    const int32_t* ep_offsets;      // [M] start tick offset in obs_concat
    const int32_t* ep_lengths;      // [M] tick count T_i
    const int32_t* ep_idle_steps;   // [M]
    const int32_t* oracle_y;        // [M]
    const float* teacher_probs;     // [M * C] or nullptr
    const float* teacher_Ky;        // [M * M] precomputed centered Gram matrix or nullptr
    double teacher_Ky_norm;         // ||Ky||_F + 1e-12
    int32_t obj_flags;
    int32_t train_lesion;           // 0=none, 1=no_reception, 2=no_slow_trace, 3=no_modulation
    double w_traj;
    double w_idle_reg;
};

inline double eval_candidate_objective(
    const float* raw_params,
    const LawConfigC& c,
    const ObjectiveDataC& obj,
    LawWorkspace& ws
) {
    LawParamView v = bind_and_clip_params(raw_params, c, ws.clipped_params);
    precompute_static_tables(v, c, ws);

    int32_t M = obj.M;
    int32_t N = c.num_units;
    int32_t d = c.state_dim;
    int32_t D_st = N * d;
    int32_t C = c.num_classes;

    double idle_sum = 0.0;
    for (int32_t i = 0; i < M; ++i) {
        const float* obs_i = obj.obs_concat + obj.ep_offsets[i] * c.obs_dim;
        float idle_m = 0.0f;
        run_episode_kernel(
            v, c, ws, obs_i, obj.ep_lengths[i], obj.ep_idle_steps[i],
            obj.train_lesion, false,
            ws.probs_all.data() + i * C,
            ws.final_states.data() + i * D_st,
            &idle_m
        );
        ws.idle_em_means[i] = idle_m;
        idle_sum += static_cast<double>(idle_m);
    }

    // 1. Behavioral / Oracle CE (FP64 accumulation)
    double loss = 0.0;
    if ((obj.obj_flags & 1) == 0) {
        double ce = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            double p = static_cast<double>(ws.probs_all[i * C + obj.oracle_y[i]]);
            if (p < 1e-6) p = 1e-6;
            if (p > 1.0) p = 1.0;
            ce -= std::log(p);
        }
        loss = ce / static_cast<double>(M);
    } else {
        double ce = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            for (int32_t cls = 0; cls < C; ++cls) {
                double tp = static_cast<double>(obj.teacher_probs[i * C + cls]);
                double ap = static_cast<double>(ws.probs_all[i * C + cls]);
                if (ap < 1e-6) ap = 1e-6;
                if (ap > 1.0) ap = 1.0;
                ce -= tp * std::log(ap);
            }
        }
        loss = ce / static_cast<double>(M);
    }

    // 2. Coordinate-free linear CKA depth-geometry alignment (FP64 accumulation)
    if ((obj.obj_flags & 2) != 0 && obj.teacher_Ky != nullptr) {
        for (int32_t k = 0; k < D_st; ++k) {
            double mu = 0.0;
            for (int32_t i = 0; i < M; ++i) mu += static_cast<double>(ws.final_states[i * D_st + k]);
            float muf = static_cast<float>(mu / static_cast<double>(M));
            for (int32_t i = 0; i < M; ++i) ws.centered_states[i * D_st + k] = ws.final_states[i * D_st + k] - muf;
        }
        double num = 0.0;
        double kx_sq = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            const float* xi = ws.centered_states.data() + i * D_st;
            for (int32_t j = i; j < M; ++j) {
                const float* xj = ws.centered_states.data() + j * D_st;
                double dot = 0.0;
                for (int32_t k = 0; k < D_st; ++k) dot += static_cast<double>(xi[k]) * static_cast<double>(xj[k]);
                double ky = static_cast<double>(obj.teacher_Ky[i * M + j]);
                double mult = (i == j) ? 1.0 : 2.0;
                num += mult * dot * ky;
                kx_sq += mult * dot * dot;
            }
        }
        double denom = std::sqrt(kx_sq) * obj.teacher_Ky_norm + 1e-12;
        double cka = num / denom;
        loss += obj.w_traj * (1.0 - cka);
    }

    if (obj.w_idle_reg > 0.0) {
        loss += obj.w_idle_reg * (idle_sum / static_cast<double>(M)) / static_cast<double>(N);
    }
    return loss;
}

} // namespace wp05_kc
