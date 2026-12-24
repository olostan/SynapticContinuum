#pragma once
// SynapticContinuum V4 — Portable V4_HD math primitives shared by CPU and CUDA.
// Implements ambient/tangent decode, F0 (128), F1 base (512 independent of H),
// P0, P1, P2a, P2b (+ optional H residual), T0, T1, and cadence scheduling.

#include "v4_batch_abi.hpp"

#include <cmath>

#if !defined(__CUDA_ARCH__)
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

namespace v4 {

// ---------------------------------------------------------------------------
// Basic vector helpers
// ---------------------------------------------------------------------------
V4_HD float v4_vec_dot(const float* a, const float* b, uint32_t n) {
#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
    uint32_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8u);
        __m256 b1 = _mm256_loadu_ps(b + i + 8u);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
#endif
    }
    __m256 sum8 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= n; i += 8u) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        sum8 = _mm256_fmadd_ps(av, bv, sum8);
#else
        sum8 = _mm256_add_ps(sum8, _mm256_mul_ps(av, bv));
#endif
    }
    __m128 lo = _mm256_castps256_ps128(sum8);
    __m128 hi = _mm256_extractf128_ps(sum8, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 sums = _mm_add_ps(s4, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float s = _mm_cvtss_f32(sums);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif !defined(__CUDA_ARCH__) && (defined(__ARM_NEON) || defined(__aarch64__))
    uint32_t i = 0u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    float32x4_t s4 = vaddq_f32(acc0, acc1);
    float s = vaddvq_f32(s4);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

V4_HD float v4_vec_norm(const float* a, uint32_t n) {
    return v4_sqrtf(v4_vec_dot(a, a, n));
}

V4_HD bool v4_vec_all_finite(const float* a, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!v4_isfinite(a[i])) return false;
    }
    return true;
}

// Status returned by safe normalization and decode primitives.
// Distinguishes finite-input norm collapse (DEGENERATE_NORM) from genuine
// NaN/Inf non-finite inputs or intermediates (NONFINITE).
enum class DecodeStatus : uint8_t {
    OK              = 0,
    DEGENERATE_NORM = 1,
    NONFINITE       = 2
};

V4_HD DecodeStatus v4_normalize_status(const float* src, float* dst, uint32_t n) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        if (!v4_isfinite(src[i])) return DecodeStatus::NONFINITE;
        n2 += src[i] * src[i];
    }
    if (!v4_isfinite(n2)) return DecodeStatus::NONFINITE;
    float norm = v4_sqrtf(n2);
    if (!v4_isfinite(norm)) return DecodeStatus::NONFINITE;
    if (norm < V4_NORM_EPS) return DecodeStatus::DEGENERATE_NORM;
    float inv = 1.0f / norm;
    for (uint32_t i = 0; i < n; ++i) dst[i] = src[i] * inv;
    return DecodeStatus::OK;
}

V4_HD bool v4_normalize_safe(const float* src, float* dst, uint32_t n) {
    return v4_normalize_status(src, dst, n) == DecodeStatus::OK;
}

// ---------------------------------------------------------------------------
// Ambient decode N(z + clip(d, 2.0)) and local tangent control T_z(d)
// ---------------------------------------------------------------------------
V4_HD DecodeStatus v4_decode_ambient_status(const float z[V4_DIM],
                                            const float d[V4_DIM],
                                            float out[V4_DIM]) {
    if (!v4_vec_all_finite(z, V4_DIM) || !v4_vec_all_finite(d, V4_DIM)) {
        return DecodeStatus::NONFINITE;
    }
    float dn = v4_vec_norm(d, V4_DIM);
    if (!v4_isfinite(dn)) return DecodeStatus::NONFINITE;
    float scale = (dn > V4_CLIP_AMBIENT_D) ? (V4_CLIP_AMBIENT_D / dn) : 1.0f;
    float tmp[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) tmp[i] = z[i] + d[i] * scale;
    return v4_normalize_status(tmp, out, V4_DIM);
}

V4_HD bool v4_decode_ambient(const float z[V4_DIM],
                             const float d[V4_DIM],
                             float out[V4_DIM]) {
    return v4_decode_ambient_status(z, d, out) == DecodeStatus::OK;
}

V4_HD void v4_project_tangent(const float z[V4_DIM],
                              const float d[V4_DIM],
                              float t_out[V4_DIM]) {
    float zd = v4_vec_dot(z, d, V4_DIM);
    for (uint32_t i = 0; i < V4_DIM; ++i) t_out[i] = d[i] - zd * z[i];
}

V4_HD DecodeStatus v4_decode_tangent_status(const float z[V4_DIM],
                                            const float d[V4_DIM],
                                            float out[V4_DIM]) {
    if (!v4_vec_all_finite(z, V4_DIM) || !v4_vec_all_finite(d, V4_DIM)) {
        return DecodeStatus::NONFINITE;
    }
    float td[V4_DIM];
    v4_project_tangent(z, d, td);
    float tn = v4_vec_norm(td, V4_DIM);
    if (!v4_isfinite(tn)) return DecodeStatus::NONFINITE;
    float scale = (tn > V4_TANGENT_MAX_R) ? (V4_TANGENT_MAX_R / tn) : 1.0f;
    float tmp[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) tmp[i] = z[i] + td[i] * scale;
    return v4_normalize_status(tmp, out, V4_DIM);
}

V4_HD bool v4_decode_tangent(const float z[V4_DIM],
                             const float d[V4_DIM],
                             float out[V4_DIM]) {
    return v4_decode_tangent_status(z, d, out) == DecodeStatus::OK;
}

V4_HD DecodeStatus v4_decode_step_status(const float z[V4_DIM],
                                         const float d[V4_DIM],
                                         bool tangent_control,
                                         float out[V4_DIM]) {
    return tangent_control ? v4_decode_tangent_status(z, d, out)
                           : v4_decode_ambient_status(z, d, out);
}

V4_HD bool v4_decode_step(const float z[V4_DIM],
                          const float d[V4_DIM],
                          bool tangent_control,
                          float out[V4_DIM]) {
    return v4_decode_step_status(z, d, tangent_control, out) == DecodeStatus::OK;
}

// ---------------------------------------------------------------------------
// F0 cheap control (128 features using Q16 scaled by 4.0f)
// Layout:
//   [0..63]   4 x Q16 ordered recent own slots (slots 0..3)
//   [64..95]  2 x Q16 pooled other endpoint & incoming displacement (slots 6..7)
//   [96..111] Q16 pooled group siblings (slots 8..11)
//   [112..127] 16 relative times / masks / horizon / M6 modulation codes
// ---------------------------------------------------------------------------
V4_HD void v4_proj_q16(const float z[V4_DIM],
                       const float q16_mat[V4_Q16_DIM * V4_DIM],
                       float out[V4_Q16_DIM]) {
    for (uint32_t r = 0; r < V4_Q16_DIM; ++r) {
        out[r] = v4_vec_dot(q16_mat + r * V4_DIM, z, V4_DIM);
    }
}

V4_HD void v4_compute_f0(const float slot_vecs[V4_F1_SLOTS][V4_DIM],
                         const ContextSlotRef slots[V4_F1_SLOTS],
                         const float q16_mat[V4_Q16_DIM * V4_DIM],
                         const ModulationSnapshot& mod,
                         float horizon_ms,
                         bool horizon_known,
                         float out_f0[V4_F0_DIM]) {
    for (uint32_t i = 0; i < V4_F0_DIM; ++i) out_f0[i] = 0.0f;

    // 4 x Q16 ordered recent
    for (uint32_t s = 0; s < 4u; ++s) {
        if (slots[s].present) {
            v4_proj_q16(slot_vecs[s], q16_mat, out_f0 + s * V4_Q16_DIM);
        }
    }
    // 2 x Q16 pooled other (slots 6,7)
    for (uint32_t k = 0; k < 2u; ++k) {
        uint32_t s = 6u + k;
        if (slots[s].present) {
            v4_proj_q16(slot_vecs[s], q16_mat, out_f0 + 64u + k * V4_Q16_DIM);
        }
    }
    // Q16 pooled group siblings (slots 8..11)
    uint32_t g_cnt = 0;
    float qtmp[V4_Q16_DIM];
    for (uint32_t s = 8u; s < 12u; ++s) {
        if (!slots[s].present) continue;
        v4_proj_q16(slot_vecs[s], q16_mat, qtmp);
        for (uint32_t r = 0; r < V4_Q16_DIM; ++r) out_f0[96u + r] += qtmp[r];
        ++g_cnt;
    }
    if (g_cnt > 1u) {
        float inv = 1.0f / static_cast<float>(g_cnt);
        for (uint32_t r = 0; r < V4_Q16_DIM; ++r) out_f0[96u + r] *= inv;
    }
    // 16 metadata/time/M6 codes
    for (uint32_t i = 0; i < V4_M_DIM; ++i) out_f0[112u + i] = mod.m[i];
    out_f0[118] = horizon_known ? v4_clamp(horizon_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
    out_f0[119] = horizon_known ? 1.0f : 0.0f;
    for (uint32_t s = 0; s < 4u; ++s) {
        out_f0[120u + s] = slots[s].present ? 1.0f : 0.0f;
        out_f0[124u + s] = slots[s].time_known ? v4_clamp(slots[s].rel_time_ms * 0.001f, -10.0f, 10.0f) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Gen-2 ScopeKind group encoding:
//   [0] direct observed
//   [1] reported claim
//   [2] depicted / fictional / recording archive
//   [3] hypothetical / recollection
// ---------------------------------------------------------------------------
V4_HD void v4_scope_kind_group(uint8_t scope_kind, float out4[4]) {
    out4[0] = 0.0f;
    out4[1] = 0.0f;
    out4[2] = 0.0f;
    out4[3] = 0.0f;
    switch (static_cast<ScopeKind>(scope_kind)) {
        case ScopeKind::DIRECT_OBSERVED:
            out4[0] = 1.0f;
            break;
        case ScopeKind::REPORTED_CLAIM:
            out4[1] = 1.0f;
            break;
        case ScopeKind::DEPICTED_MEDIA:
        case ScopeKind::FICTIONAL_WORLD:
        case ScopeKind::RECORDING_ARCHIVE:
            out4[2] = 1.0f;
            break;
        case ScopeKind::HYPOTHETICAL_NATIVE:
        case ScopeKind::RECOLLECTION:
            out4[3] = 1.0f;
            break;
        default:
            break;
    }
}

// ---------------------------------------------------------------------------
// Gen-2 F2 ordered base features (704 floats, STRICTLY INDEPENDENT of H!)
// Per-slot layout (12 slots x 56 = 672 floats):
//   [0..31]  proj32(slot_vec)
//   [32]     present
//   [33]     time_known (0 if unknown OR incompatible domain)
//   [34]     domain_compatible
//   [35]     signed_log_dt
//   [36]     fine_lag_dt
//   [37..41] 5 OccRole one-hot
//   [42]     same_track
//   [43]     track_known
//   [44]     same_scope
//   [45]     scope_nested
//   [46..49] 4 ScopeKind group encoding
//   [50]     support_mass / (1 + support_mass)
//   [51]     contradict_mass / (1 + contradict_mass)
//   [52]     ambiguity_mass [0, 1]
//   [53]     effective_applicability [0, 1]
//   [54]     relation_role_match
//   [55]     is_revision_target
// Tail layout (32 floats, indices 672..703):
//   [672..677] 6 M6 modulation values
//   [678]      horizon_log_dt
//   [679]      horizon_fine_dt
//   [680]      horizon_known
//   [681]      horizon_domain_compat
//   [682..685] Active frontier ScopeKind group encoding
//   [686..693] 8 active relation/revision summary floats
//   [694..703] 10 pre-shortlist discovery-route normalized densities
// ---------------------------------------------------------------------------
V4_HD void v4_compute_f1_base(const float slot_vecs[V4_F1_SLOTS][V4_DIM],
                              const ContextSlotRef slots[V4_F1_SLOTS],
                              const float proj32_mat[V4_PROJ32_DIM * V4_DIM],
                              bool proj32_is_identity_scaled,
                              const ModulationSnapshot& mod,
                              float horizon_ms,
                              bool horizon_known,
                              float out_f1[V4_F1_BASE_DIM],
                              const float* rel_summary = nullptr,
                              const float* route_density = nullptr,
                              uint8_t horizon_domain_compat = 1u,
                              uint8_t frontier_scope_kind = 0u,
                              float horizon_log_dt = 0.0f,
                              float horizon_fine_dt = 0.0f) {
    const float p32_scale = 2.8284271247461903f;  // sqrt(256 / 32)
    for (uint32_t i = 0; i < V4_F1_BASE_DIM; ++i) out_f1[i] = 0.0f;

    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (!slots[s].present) continue;
        float* dst = out_f1 + s * V4_F1_SLOT_WIDTH;
        if (proj32_is_identity_scaled) {
            for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) {
                dst[r] = slot_vecs[s][r] * p32_scale;
            }
        } else {
            for (uint32_t r = 0; r < V4_PROJ32_DIM; ++r) {
                dst[r] = v4_vec_dot(proj32_mat + r * V4_DIM, slot_vecs[s], V4_DIM);
            }
        }
        const bool dcompat = (slots[s].domain_compatible != 0u);
        const bool tk      = (slots[s].time_known != 0u) && dcompat;
        float slog_dt = 0.0f;
        float flag_dt = 0.0f;
        if (tk) {
            if (slots[s].signed_log_dt != 0.0f || slots[s].fine_lag_dt != 0.0f) {
                slog_dt = slots[s].signed_log_dt;
                flag_dt = slots[s].fine_lag_dt;
            } else if (slots[s].rel_time_ms != 0.0f) {
                slog_dt = v4_signed_log_dt(static_cast<double>(slots[s].rel_time_ms));
                flag_dt = v4_fine_lag_dt(static_cast<double>(slots[s].rel_time_ms));
            }
        }
        dst[32] = 1.0f;
        dst[33] = tk ? 1.0f : 0.0f;
        dst[34] = dcompat ? 1.0f : 0.0f;
        dst[35] = slog_dt;
        dst[36] = flag_dt;
        uint32_t role_idx = static_cast<uint32_t>(slots[s].role);
        if (role_idx < 5u) dst[37u + role_idx] = 1.0f;
        dst[42] = slots[s].same_track ? 1.0f : 0.0f;
        dst[43] = slots[s].track_known ? 1.0f : 0.0f;
        dst[44] = slots[s].same_scope ? 1.0f : 0.0f;
        dst[45] = slots[s].scope_nested ? 1.0f : 0.0f;
        float sk4[4];
        v4_scope_kind_group(slots[s].scope_kind, sk4);
        dst[46] = sk4[0];
        dst[47] = sk4[1];
        dst[48] = sk4[2];
        dst[49] = sk4[3];
        float sm = v4_maxf(0.0f, slots[s].support_mass);
        float cm = v4_maxf(0.0f, slots[s].contradict_mass);
        dst[50] = sm / (1.0f + sm);
        dst[51] = cm / (1.0f + cm);
        dst[52] = v4_clamp(slots[s].ambiguity_mass, 0.0f, 1.0f);
        dst[53] = v4_clamp(slots[s].effective_applicability, 0.0f, 1.0f);
        dst[54] = slots[s].relation_role_match ? 1.0f : 0.0f;
        dst[55] = slots[s].is_revision_target ? 1.0f : 0.0f;
    }

    const uint32_t tail = V4_F1_SLOTS * V4_F1_SLOT_WIDTH;  // 672
    for (uint32_t i = 0; i < V4_M_DIM; ++i) out_f1[tail + i] = mod.m[i];
    const bool hdcompat = (horizon_domain_compat != 0u);
    const bool hok      = horizon_known && hdcompat;
    float h_log  = 0.0f;
    float h_fine = 0.0f;
    if (hok) {
        if (horizon_log_dt != 0.0f || horizon_fine_dt != 0.0f) {
            h_log  = horizon_log_dt;
            h_fine = horizon_fine_dt;
        } else if (horizon_ms != 0.0f) {
            h_log  = v4_signed_log_dt(static_cast<double>(horizon_ms));
            h_fine = v4_fine_lag_dt(static_cast<double>(horizon_ms));
        }
    }
    out_f1[tail + 6u] = h_log;              // 678
    out_f1[tail + 7u] = h_fine;             // 679
    out_f1[tail + 8u] = hok ? 1.0f : 0.0f;  // 680
    out_f1[tail + 9u] = hdcompat ? 1.0f : 0.0f;  // 681
    float fsk4[4];
    v4_scope_kind_group(frontier_scope_kind, fsk4);
    out_f1[tail + 10u] = fsk4[0];  // 682
    out_f1[tail + 11u] = fsk4[1];  // 683
    out_f1[tail + 12u] = fsk4[2];  // 684
    out_f1[tail + 13u] = fsk4[3];  // 685
    if (rel_summary) {
        for (uint32_t i = 0; i < 8u; ++i) out_f1[tail + 14u + i] = rel_summary[i];  // 686..693
    }
    if (route_density) {
        for (uint32_t i = 0; i < V4_DISCOVERY_ROUTE_COUNT; ++i) {
            out_f1[tail + 22u + i] = route_density[i];  // 694..703
        }
    }
}

// ---------------------------------------------------------------------------
// Predictive operators P0, P1, P2a, P2b (+ optional H residual)
// ---------------------------------------------------------------------------
V4_HD DecodeStatus v4_eval_p0_status(const float z[V4_DIM],
                                      const float recent_disp[V4_DIM],
                                      bool has_recent_disp,
                                      float recent_dt_ms,
                                      float horizon_ms,
                                      bool horizon_known,
                                      bool tangent_control,
                                      float out_z[V4_DIM]) {
    if (!has_recent_disp) {
        return v4_normalize_status(z, out_z, V4_DIM);
    }
    float ratio = 1.0f;
    if (horizon_known && recent_dt_ms > 1e-3f) {
        ratio = v4_clamp(horizon_ms / recent_dt_ms, 0.25f, 4.0f);
    }
    float d[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) d[i] = recent_disp[i] * ratio;
    return v4_decode_step_status(z, d, tangent_control, out_z);
}

V4_HD bool v4_eval_p0(const float z[V4_DIM],
                      const float recent_disp[V4_DIM],
                      bool has_recent_disp,
                      float recent_dt_ms,
                      float horizon_ms,
                      bool horizon_known,
                      bool tangent_control,
                      float out_z[V4_DIM]) {
    return v4_eval_p0_status(z, recent_disp, has_recent_disp, recent_dt_ms,
                             horizon_ms, horizon_known, tangent_control, out_z) == DecodeStatus::OK;
}

V4_HD DecodeStatus v4_eval_p1_status(const float z[V4_DIM],
                                      const float z_i[V4_DIM],
                                      const float y_i[V4_DIM],
                                      float cand_dt_ms,
                                      float horizon_ms,
                                      bool horizon_known,
                                      bool tangent_control,
                                      float out_z[V4_DIM]) {
    float ratio = 1.0f;
    if (horizon_known) {
        // D-C02-004: floor cand_dt_ms >= 50ms and clamp ratio to [0.25, 2.0]
        float safe_dt = (cand_dt_ms >= 50.0f) ? cand_dt_ms : 50.0f;
        ratio = v4_clamp(horizon_ms / safe_dt, 0.25f, 2.0f);
    }
    float d[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) d[i] = (y_i[i] - z_i[i]) * ratio;
    return v4_decode_step_status(z, d, tangent_control, out_z);
}

V4_HD bool v4_eval_p1(const float z[V4_DIM],
                      const float z_i[V4_DIM],
                      const float y_i[V4_DIM],
                      float cand_dt_ms,
                      float horizon_ms,
                      bool horizon_known,
                      bool tangent_control,
                      float out_z[V4_DIM]) {
    return v4_eval_p1_status(z, z_i, y_i, cand_dt_ms, horizon_ms, horizon_known,
                             tangent_control, out_z) == DecodeStatus::OK;
}

V4_HD DecodeStatus v4_eval_p2a_status(const float z[V4_DIM],
                                       const float f1_base[V4_F1_BASE_DIM],
                                       const ModelWeightsPacket& w,
                                       bool tangent_control,
                                       float out_z[V4_DIM]) {
    float cn[V4_F1_BASE_DIM];
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        float sd = w.normalizer_std[j];
        cn[j] = (f1_base[j] - w.normalizer_mean[j]) / (sd > 1e-6f ? sd : 1.0f);
    }
    float d[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        float acc = w.b[i];
        acc += v4_vec_dot(w.W_z + i * V4_DIM, z, V4_DIM);
        acc += v4_vec_dot(w.W_c + i * V4_F1_BASE_DIM, cn, V4_F1_BASE_DIM);
        d[i] = acc;
    }
    return v4_decode_step_status(z, d, tangent_control, out_z);
}

V4_HD bool v4_eval_p2a(const float z[V4_DIM],
                       const float f1_base[V4_F1_BASE_DIM],
                       const ModelWeightsPacket& w,
                       bool tangent_control,
                       float out_z[V4_DIM]) {
    return v4_eval_p2a_status(z, f1_base, w, tangent_control, out_z) == DecodeStatus::OK;
}

V4_HD DecodeStatus v4_eval_p2b_status(const float z[V4_DIM],
                                       const float f1_base[V4_F1_BASE_DIM],
                                       const float h_vec[V4_H_MAX_DIM],
                                       uint64_t h_mask,
                                       uint32_t h_dim,
                                       const ModelWeightsPacket& w,
                                       bool tangent_control,
                                       float out_z[V4_DIM]) {
    float cn[V4_F1_BASE_DIM];
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        float sd = w.normalizer_std[j];
        cn[j] = (f1_base[j] - w.normalizer_mean[j]) / (sd > 1e-6f ? sd : 1.0f);
    }
    float uz[V4_P2_RANK];
    float vc[V4_P2_RANK];
    float g[V4_P2_RANK];
    if (w.has_p2b_interaction) {
        for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
            uz[r] = v4_vec_dot(w.U + r * V4_DIM, z, V4_DIM);
            vc[r] = v4_vec_dot(w.V + r * V4_F1_BASE_DIM, cn, V4_F1_BASE_DIM);
            g[r]  = uz[r] * vc[r];
        }
    }
    // Optional H residual
    const uint32_t hd = (h_dim <= V4_H_MAX_DIM) ? h_dim : V4_H_MAX_DIM;
    const bool use_h = (w.has_h_residual != 0) && (hd > 0u) && (h_mask != 0ULL);
    float hm[V4_H_MAX_DIM];
    float gh[V4_P2_RANK];
    if (use_h) {
        for (uint32_t j = 0; j < hd; ++j) {
            hm[j] = ((h_mask >> j) & 1ULL) ? h_vec[j] : 0.0f;
        }
        for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
            float uzz = v4_vec_dot(w.U_z + r * V4_DIM, z, V4_DIM);
            float vhh = v4_vec_dot(w.V_h + r * V4_H_MAX_DIM, hm, hd);
            gh[r] = uzz * vhh;
        }
    }

    float d[V4_DIM];
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        float acc = w.b[i];
        acc += v4_vec_dot(w.W_z + i * V4_DIM, z, V4_DIM);
        acc += v4_vec_dot(w.W_c + i * V4_F1_BASE_DIM, cn, V4_F1_BASE_DIM);
        if (w.has_p2b_interaction) {
            acc += v4_vec_dot(w.W_g + i * V4_P2_RANK, g, V4_P2_RANK);
        }
        if (use_h) {
            acc += v4_vec_dot(w.W_h + i * V4_H_MAX_DIM, hm, hd);
            acc += v4_vec_dot(w.W_gh + i * V4_P2_RANK, gh, V4_P2_RANK);
        }
        d[i] = acc;
    }
    return v4_decode_step_status(z, d, tangent_control, out_z);
}

V4_HD bool v4_eval_p2b(const float z[V4_DIM],
                       const float f1_base[V4_F1_BASE_DIM],
                       const float h_vec[V4_H_MAX_DIM],
                       uint64_t h_mask,
                       uint32_t h_dim,
                       const ModelWeightsPacket& w,
                       bool tangent_control,
                       float out_z[V4_DIM]) {
    return v4_eval_p2b_status(z, f1_base, h_vec, h_mask, h_dim, w,
                              tangent_control, out_z) == DecodeStatus::OK;
}

// ---------------------------------------------------------------------------
// Selection operators T0, T1 and mode dispersion
// T1: q = R + 0.1*p - 0.2*r_rep + 0.1*ctx_M + 0.1*d1_disp
// Weak branch if (1 - dot >= 0.1) and (q_primary - q_alt <= 0.15).
// PARK if best q <= 0.
// ---------------------------------------------------------------------------
struct SelectionResult {
    int   primary_idx   = -1;
    int   alt_idx       = -1;
    float primary_score = 0.0f;
    float alt_score     = 0.0f;
    bool  park          = true;
};

V4_HD float v4_t1_score(float R, float p_prime, float r_rep, float ctx_m, float d1_disp) {
    return R + 0.1f * p_prime - 0.2f * r_rep + 0.1f * ctx_m + 0.1f * d1_disp;
}

// Differentiated contextual response to M6 modulation snapshot (01-NATIVE-MODEL.md §6).
// m[0]=persistence/cadence, m[1]=associative breadth, m[2]=exploration preference,
// m[3]=learning/retention sensitivity, m[4]=inquiry/action readiness,
// m[5]=consolidation/recall opportunity.
V4_HD float v4_ctx_mod_response(const ModulationSnapshot& mod,
                                uint8_t is_novel_or_distant = 0,
                                uint8_t is_recalled = 0) {
    float r = 0.25f * mod.m[0];
    if (is_novel_or_distant) r += 0.60f * mod.m[2] + 0.25f * mod.m[1];
    if (is_recalled)         r += 0.75f * mod.m[5];
    return v4_clamp(r, -1.0f, 1.0f);
}

V4_HD SelectionResult v4_eval_t0(const float R[V4_P1_MAX_CANDS],
                                 const uint8_t valid[V4_P1_MAX_CANDS],
                                 uint32_t count) {
    SelectionResult res;
    float best = -1e30f;
    for (uint32_t i = 0; i < count && i < V4_P1_MAX_CANDS; ++i) {
        if (!valid[i]) continue;
        if (R[i] > best) {
            best = R[i];
            res.primary_idx = static_cast<int>(i);
        }
    }
    if (res.primary_idx >= 0 && best > 0.0f) {
        res.primary_score = best;
        res.park = false;
    }
    return res;
}

V4_HD SelectionResult v4_eval_t1(const float cand_z[V4_P1_MAX_CANDS][V4_DIM],
                                 const float q_scores[V4_P1_MAX_CANDS],
                                 const uint8_t valid[V4_P1_MAX_CANDS],
                                 uint32_t count,
                                 float alt_margin = 0.15f) {
    SelectionResult res;
    float best_q = -1e30f;
    for (uint32_t i = 0; i < count && i < V4_P1_MAX_CANDS; ++i) {
        if (!valid[i]) continue;
        if (q_scores[i] > best_q) {
            best_q = q_scores[i];
            res.primary_idx = static_cast<int>(i);
        }
    }
    if (res.primary_idx < 0 || best_q <= 0.0f) {
        res.park = true;
        return res;
    }
    res.primary_score = best_q;
    res.park = false;

    // Optional single weak branch: distinct (1 - dot >= 0.1) and within alt_margin score
    float best_alt_q = -1e30f;
    const float* pz = cand_z[res.primary_idx];
    for (uint32_t i = 0; i < count && i < V4_P1_MAX_CANDS; ++i) {
        if (!valid[i] || static_cast<int>(i) == res.primary_idx) continue;
        if (q_scores[i] <= 0.0f) continue;
        if ((best_q - q_scores[i]) > alt_margin) continue;
        float d = v4_vec_dot(pz, cand_z[i], V4_DIM);
        if ((1.0f - d) < 0.1f) continue;
        if (q_scores[i] > best_alt_q) {
            best_alt_q = q_scores[i];
            res.alt_idx = static_cast<int>(i);
        }
    }
    if (res.alt_idx >= 0) res.alt_score = best_alt_q;
    return res;
}

V4_HD float v4_mode_dispersion(const float cand_z[V4_P1_MAX_CANDS][V4_DIM],
                               const uint8_t valid[V4_P1_MAX_CANDS],
                               uint32_t count) {
    float mean[V4_DIM];
    for (uint32_t d = 0; d < V4_DIM; ++d) mean[d] = 0.0f;
    uint32_t n = 0;
    for (uint32_t i = 0; i < count && i < V4_P1_MAX_CANDS; ++i) {
        if (!valid[i]) continue;
        for (uint32_t d = 0; d < V4_DIM; ++d) mean[d] += cand_z[i][d];
        ++n;
    }
    if (n <= 1u) return 0.0f;
    float inv = 1.0f / static_cast<float>(n);
    for (uint32_t d = 0; d < V4_DIM; ++d) mean[d] *= inv;
    return v4_clamp(1.0f - v4_vec_norm(mean, V4_DIM), 0.0f, 1.0f);
}

// ---------------------------------------------------------------------------
// Cadence backoff: next_due_ms = t + c0 * (1 + floor(log2(1 + local_steps))),
// capped at 16 * c0.
// ---------------------------------------------------------------------------
// Cadence backoff: next_due_ms = t + c0 * (1 + floor(log2(1 + local_steps))) * m_scale,
// capped at 16 * c0 (scaled safely and always >= 1ms).
// AUD-V4-003: cadence_q_grant is handled as multi-step quantum by scheduler, NOT multiplied into delay.
// m_persist (m[0]) speeds cadence within [0.5x, 1.5x]; m_overload ([0, 2]) slows up to 2.0x.
V4_HD uint64_t v4_cadence_next_due_ms(uint64_t t_boundary_ms,
                                      uint32_t local_steps,
                                      float c0_ms = V4_CADENCE_C0_MS,
                                      uint32_t cadence_q_grant = 1u,
                                      float m_persist = 0.0f,
                                      float m_overload = 0.0f) {
    (void)cadence_q_grant;
    uint32_t v = 1u + local_steps;
    uint32_t fl_log2 = 0u;
    while (v > 1u) {
        v >>= 1;
        ++fl_log2;
    }
    uint32_t mult = 1u + fl_log2;
    if (mult > V4_CADENCE_MAX_MULT) mult = V4_CADENCE_MAX_MULT;

    float pr = v4_isfinite(m_persist) ? v4_clamp(m_persist, -1.0f, 1.0f) : 0.0f;
    float ov = v4_isfinite(m_overload) ? v4_clamp(m_overload, 0.0f, 2.0f) : 0.0f;
    float p_scale = v4_clamp(1.0f - 0.5f * pr, 0.5f, 1.5f);
    float o_scale = v4_clamp(1.0f + 0.5f * ov, 1.0f, 2.0f);
    float base = v4_isfinite(c0_ms) && c0_ms > 0.0f ? c0_ms : V4_CADENCE_C0_MS;
    float delta_f = base * static_cast<float>(mult) * p_scale * o_scale;
    if (!v4_isfinite(delta_f) || delta_f < 1.0f) delta_f = 1.0f;
    uint64_t delta = static_cast<uint64_t>(delta_f + 0.5f);
    if (delta == 0u) delta = 1u;
    return t_boundary_ms + delta;
}

}  // namespace v4
