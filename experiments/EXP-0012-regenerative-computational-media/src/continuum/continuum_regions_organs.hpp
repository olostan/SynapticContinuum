#pragma once
// ============================================================================
// SynapticContinuum — ContinuumCore Regions, Physical Segments, Quiet
// Endogenous Dynamics, Slow Manifold Consolidation & Replaceable Organs
// ============================================================================
// Implements:
//   - init_regions_segments_organs(ContinuumState&)
//   - step_regions_and_segments(...)
//   - slow_manifold_predict(...) / slow_manifold_update(...)
//   - endogenous_quiet_step(ContinuumState& [, ConsolCallback])
//   - attach_organ(...) / detach_organ(...) / step_organs(...)
// ============================================================================

#include "continuum_morpho.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

namespace so19::continuum {

namespace detail {

// detail::clampf is provided by continuum_morpho.hpp

inline void softmax_laws(const std::array<float, NUM_LAWS>& logits,
                         std::array<float, NUM_LAWS>& out_mix) {
    float max_l = logits[0];
    for (int i = 1; i < NUM_LAWS; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < NUM_LAWS; ++i) {
        float e = std::exp(clampf(logits[i] - max_l, -12.0f, 12.0f));
        out_mix[i] = e;
        sum += e;
    }
    float inv = (sum > 1e-8f) ? (1.0f / sum) : (1.0f / static_cast<float>(NUM_LAWS));
    for (int i = 0; i < NUM_LAWS; ++i) {
        out_mix[i] *= inv;
    }
}

inline void normalize_law_mix_safe(std::array<float, NUM_LAWS>& mix) {
    float sum = 0.0f;
    for (int i = 0; i < NUM_LAWS; ++i) {
        mix[i] = std::max(0.0f, mix[i]);
        sum += mix[i];
    }
    if (sum > 1e-8f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < NUM_LAWS; ++i) mix[i] *= inv;
    } else {
        for (int i = 0; i < NUM_LAWS; ++i) mix[i] = 1.0f / static_cast<float>(NUM_LAWS);
    }
}

inline void init_slow_manifold_weights(SlowManifold& sm, Rng& rng) {
    float sv = 1.0f / std::sqrt(static_cast<float>(D_OBS));
    float sw = 1.0f / std::sqrt(static_cast<float>(D_CTX));
    float su = 1.0f / std::sqrt(static_cast<float>(SLOW_RANK));
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) {
            sm.V[r][i] = rng.normal(0.0f, sv);
            sm.mV[r][i] = 0.0f;
            sm.vV[r][i] = 0.0f;
        }
        for (int j = 0; j < D_CTX; ++j) {
            sm.W[r][j] = rng.normal(0.0f, sw);
            sm.mW[r][j] = 0.0f;
            sm.vW[r][j] = 0.0f;
        }
    }
    for (int o = 0; o < D_OUT; ++o) {
        sm.b[o] = 0.0f;
        sm.mb[o] = 0.0f;
        sm.vb[o] = 0.0f;
        for (int r = 0; r < SLOW_RANK; ++r) {
            sm.U[o][r] = rng.normal(0.0f, su);
            sm.mU[o][r] = 0.0f;
            sm.vU[o][r] = 0.0f;
        }
    }
    sm.step_count = 0;
    sm.maturity = 0.0f;
}

inline bool slow_manifold_is_zero(const SlowManifold& sm) {
    float acc = 0.0f;
    for (int r = 0; r < SLOW_RANK; ++r) {
        acc += std::abs(sm.V[r][0]) + std::abs(sm.W[r][0]) + std::abs(sm.U[0][r]);
    }
    return acc < 1e-12f;
}

inline void adam_step(float& p, float& m, float& v, float g,
                      float lr, float b1_corr, float b2_corr, float wd) {
    g += wd * p;
    m = 0.9f * m + 0.1f * g;
    v = 0.999f * v + 0.001f * g * g;
    float mhat = m / b1_corr;
    float vhat = v / b2_corr;
    p -= lr * mhat / (std::sqrt(std::max(0.0f, vhat)) + 1e-8f);
}

inline void copy_organ_name(char (&dst)[32], std::string_view src) {
    std::memset(dst, 0, sizeof(dst));
    const size_t n = std::min(src.size(), sizeof(dst) - 1);
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

inline const OrganPort* find_attached_organ(const ContinuumState& st, OrganRole role) {
    for (int p = 0; p < MAX_ORGANS; ++p) {
        if (st.organs[p].attached && st.organs[p].role == role) {
            return &st.organs[p];
        }
    }
    return nullptr;
}

} // namespace detail

// ============================================================================
// SlowManifold Forward & Adam Consolidation Helpers
// (slow_manifold_predict is provided by continuum_morpho.hpp)
// ============================================================================

inline void slow_manifold_update(ContinuumState& st,
                                 const std::array<float, D_OBS>& x,
                                 const std::array<float, D_CTX>& c,
                                 const std::array<float, D_OUT>& y_target,
                                 float lr,
                                 float wd = 1e-4f) {
    if (st.cfg.global_plasticity_frozen || lr <= 0.0f) return;
    SlowManifold& sm = st.slow_manifold;
    if (sm.step_count == 0 && detail::slow_manifold_is_zero(sm)) {
        detail::init_slow_manifold_weights(sm, st.rng);
    }

    std::array<float, SLOW_RANK> hx{}, hc{}, z{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float ax = 0.0f;
        for (int i = 0; i < D_OBS; ++i) ax += sm.V[r][i] * x[i];
        float ac = 0.0f;
        for (int j = 0; j < D_CTX; ++j) ac += sm.W[r][j] * c[j];
        hx[r] = ax;
        hc[r] = ac;
        z[r] = ax * ac;
    }

    std::array<float, D_OUT> err{};
    for (int o = 0; o < D_OUT; ++o) {
        float ay = sm.b[o];
        for (int r = 0; r < SLOW_RANK; ++r) ay += sm.U[o][r] * z[r];
        float yt = std::tanh(ay);
        err[o] = (yt - y_target[o]) * (1.0f - yt * yt);
    }

    std::array<float, SLOW_RANK> dhx{}, dhc{};
    for (int r = 0; r < SLOW_RANK; ++r) {
        float g = 0.0f;
        for (int o = 0; o < D_OUT; ++o) g += sm.U[o][r] * err[o];
        dhx[r] = g * hc[r];
        dhc[r] = g * hx[r];
    }

    float gnorm2 = 0.0f;
    for (int o = 0; o < D_OUT; ++o) {
        gnorm2 += err[o] * err[o];
        for (int r = 0; r < SLOW_RANK; ++r) {
            float gu = err[o] * z[r];
            gnorm2 += gu * gu;
        }
    }
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) {
            float gv = dhx[r] * x[i];
            gnorm2 += gv * gv;
        }
        for (int j = 0; j < D_CTX; ++j) {
            float gw = dhc[r] * c[j];
            gnorm2 += gw * gw;
        }
    }

    float gnorm = std::sqrt(std::max(0.0f, gnorm2));
    if (!std::isfinite(gnorm)) return;
    float scale = (gnorm > 5.0f) ? (5.0f / gnorm) : 1.0f;

    sm.step_count++;
    float b1_corr = 1.0f - std::pow(0.9f, static_cast<float>(sm.step_count));
    float b2_corr = 1.0f - std::pow(0.999f, static_cast<float>(sm.step_count));
    b1_corr = std::max(1e-4f, b1_corr);
    b2_corr = std::max(1e-4f, b2_corr);

    for (int o = 0; o < D_OUT; ++o) {
        detail::adam_step(sm.b[o], sm.mb[o], sm.vb[o], scale * err[o], lr, b1_corr, b2_corr, 0.0f);
        for (int r = 0; r < SLOW_RANK; ++r) {
            detail::adam_step(sm.U[o][r], sm.mU[o][r], sm.vU[o][r],
                              scale * err[o] * z[r], lr, b1_corr, b2_corr, wd);
        }
    }
    for (int r = 0; r < SLOW_RANK; ++r) {
        for (int i = 0; i < D_OBS; ++i) {
            detail::adam_step(sm.V[r][i], sm.mV[r][i], sm.vV[r][i],
                              scale * dhx[r] * x[i], lr, b1_corr, b2_corr, wd);
        }
        for (int j = 0; j < D_CTX; ++j) {
            detail::adam_step(sm.W[r][j], sm.mW[r][j], sm.vW[r][j],
                              scale * dhc[r] * c[j], lr, b1_corr, b2_corr, wd);
        }
    }
    sm.maturity = 1.0f - std::exp(-0.005f * static_cast<float>(sm.step_count));
}

// ============================================================================
// Organ Port Lifecycle Helpers
// ============================================================================
inline bool attach_organ(ContinuumState& st,
                         uint32_t port_id,
                         OrganRole role,
                         std::string_view name,
                         uint32_t version = 1) {
    if (port_id >= static_cast<uint32_t>(MAX_ORGANS) || role == OrganRole::NONE) {
        return false;
    }
    OrganPort& port = st.organs[port_id];
    port.attached = true;
    port.port_id = port_id;
    port.role = role;
    detail::copy_organ_name(port.name, name);
    port.version = version;
    port.trust_evidence = 0.5f;
    port.trust_weight = 0.5f;
    port.expr_threshold = 0.62f;
    port.expr_habituation = 0.0f;
    port.emit_count = 0;
    port.quiet_ticks = 0;
    port.consult_count = 0;
    port.align_gain.fill(1.0f);
    port.last_proposal.fill(0.0f);
    port.proposal_pending = false;
    port.proposal_tick = 0;
    return true;
}

inline bool detach_organ(ContinuumState& st, uint32_t port_id) {
    if (port_id >= static_cast<uint32_t>(MAX_ORGANS)) {
        return false;
    }
    OrganPort& port = st.organs[port_id];
    port.attached = false;
    port.role = OrganRole::NONE;
    port.name[0] = '\0';
    port.proposal_pending = false;
    return true;
}

// ============================================================================
// 1. Initialize Overlapping Regions, Physical Segments & Default Organs
// ============================================================================
inline void init_regions_segments_organs(ContinuumState& st) {
    // Heterogeneous initial law logits for R0..R3 (distinct specializations, soft overlap)
    static constexpr std::array<std::array<float, NUM_LAWS>, MAX_REGIONS> kInitLogits{{
        {{ 1.60f, -0.20f,  0.20f, -0.80f, -0.60f}}, // R0: fast sensory-leaning
        {{-0.20f,  1.60f,  0.20f, -0.60f, -0.20f}}, // R1: phase-binding trajectory-leaning
        {{-0.40f, -0.20f,  1.30f, -0.60f,  1.10f}}, // R2: predictive-coding / retrospective-leaning
        {{-0.80f, -0.40f,  0.10f,  1.70f,  0.00f}}  // R3: slow consolidation-leaning
    }};
    static constexpr std::array<float, MAX_REGIONS> kInitOmega{1.60f, 1.25f, 0.90f, 0.45f};
    static constexpr std::array<float, MAX_REGIONS> kInitTauSens{0.25f, 0.85f, 0.55f, 2.40f};
    static constexpr std::array<float, MAX_REGIONS> kInitLrScale{1.15f, 1.00f, 1.05f, 0.65f};

    for (int r = 0; r < MAX_REGIONS; ++r) {
        Region& reg = st.regions[r];
        reg.region_id = static_cast<uint32_t>(r);
        reg.law_logits = kInitLogits[r];
        detail::softmax_laws(reg.law_logits, reg.law_mix);
        reg.hyst_accum = 0.0f;
        reg.investigator_fixed = false;
        reg.plasticity_frozen = false;
        reg.morphology_frozen = false;
        reg.omega = kInitOmega[r];
        reg.tau_sens = kInitTauSens[r];
        reg.lr_scale = kInitLrScale[r];
        reg.mod_local.fill(0.0f);
        reg.ambient_state.fill(0.0f);
        reg.phase_re = 1.0f;
        reg.phase_im = 0.0f;
        reg.err_ema = 0.0f;
        reg.update_count = 0;
    }

    // Physical Segments (MAX_SEGMENTS = 16) with deterministic coarse routing centroids
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        PhysicalSegment& seg = st.segments[s];
        seg.seg_id = static_cast<uint32_t>(s);
        seg.active_node_count = 0;
        seg.activity_energy = 0.0f;
        seg.last_active_score = 0.0f;
        seg.last_active_tick = 0;
        seg.inbox_accum.fill(0.0f);
        seg.inbox_energy = 0.0f;
        for (int d = 0; d < D_EMBED; ++d) {
            seg.centroid[d] = st.rng.normal(0.0f, 1.0f);
        }
        normalize_inplace<D_EMBED>(seg.centroid);
    }
    for (auto& msg : st.seg_queue) {
        msg = SegmentMessage{};
    }
    st.seg_q_head = 0;
    st.seg_q_count = 0;

    // Initialize SlowManifold weights deterministically if still zero
    if (st.slow_manifold.step_count == 0 && detail::slow_manifold_is_zero(st.slow_manifold)) {
        detail::init_slow_manifold_weights(st.slow_manifold, st.rng);
    }

    // 3 default replaceable OrganPorts (ports 0..2), remaining cleared
    for (int p = 0; p < MAX_ORGANS; ++p) {
        st.organs[p] = OrganPort{};
        st.organs[p].port_id = static_cast<uint32_t>(p);
    }
    attach_organ(st, 0, OrganRole::SENSORY, "sensory_stream_v1", 1);
    attach_organ(st, 1, OrganRole::ASSOCIATIVE, "assoc_proposal_v1", 1);
    attach_organ(st, 2, OrganRole::EXPRESSIVE, "expr_initiative_v1", 1);
}

// ============================================================================
// 2. Step Overlapping Fluid Regions, Heterogeneous Laws & Physical Segments
// ============================================================================
inline void step_regions_and_segments(ContinuumState& st,
                                      const std::vector<uint32_t>& active_segs,
                                      uint32_t best_nid,
                                      const std::array<float, D_OBS>& x_obs,
                                      const std::array<float, D_CTX>& c_obs,
                                      float pred_err,
                                      float novelty,
                                      float consequence_mag,
                                      float uncertainty,
                                      bool has_input) {
    // --- (A) Multidimensional Global Modulation Update ---
    const float ov = std::max(0.0f, st.cfg.global_mod_override);
    const float safe_err = std::isfinite(pred_err) ? std::max(0.0f, pred_err) : 0.0f;
    const float safe_nov = std::isfinite(novelty) ? std::max(0.0f, novelty) : 0.0f;
    const float safe_sal = std::isfinite(consequence_mag) ? std::max(0.0f, consequence_mag) : 0.0f;
    const float safe_unc = std::isfinite(uncertainty) ? std::max(0.0f, uncertainty) : 0.0f;

    std::array<float, D_MOD> targets{};
    if (has_input) {
        targets[MOD_SURPRISE] = detail::clampf(safe_err, 0.0f, 2.0f);
        targets[MOD_NOVELTY] = detail::clampf(safe_nov, 0.0f, 2.0f);
        targets[MOD_SALIENCE] = detail::clampf(0.75f * safe_sal + 0.25f * safe_err, 0.0f, 2.5f);
        targets[MOD_CONSOL_DRIVE] = (safe_sal < 0.05f && safe_err < 0.20f) ? 0.25f : 0.08f;
        targets[MOD_UNCERTAINTY] = detail::clampf(safe_unc, 0.0f, 2.0f);
        bool familiar_routine = (safe_nov < 0.25f && safe_err < 0.25f && safe_sal < 0.25f);
        targets[MOD_HABITUATION] = familiar_routine ? 0.65f : 0.05f;
    } else {
        targets[MOD_SURPRISE] = 0.70f * st.global_mod[MOD_SURPRISE];
        targets[MOD_NOVELTY] = 0.65f * st.global_mod[MOD_NOVELTY];
        targets[MOD_SALIENCE] = 0.70f * st.global_mod[MOD_SALIENCE];
        targets[MOD_CONSOL_DRIVE] = 0.85f;
        targets[MOD_UNCERTAINTY] = 0.75f * st.global_mod[MOD_UNCERTAINTY];
        targets[MOD_HABITUATION] = 0.50f * st.global_mod[MOD_HABITUATION];
    }

    static constexpr std::array<float, D_MOD> kModDecay{0.62f, 0.68f, 0.65f, 0.75f, 0.55f, 0.88f};
    for (int d = 0; d < D_MOD; ++d) {
        if (ov == 0.0f) {
            st.global_mod[d] = 0.0f;
        } else {
            float upd = kModDecay[d] * st.global_mod[d] + (1.0f - kModDecay[d]) * (ov * targets[d]);
            st.global_mod[d] = detail::clampf(upd, 0.0f, 3.0f);
        }
    }

    // --- (B) Hardware-Localized Sparse Cross-Segment Message Delivery ---
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        st.segments[s].inbox_accum.fill(0.0f);
        st.segments[s].inbox_energy = 0.0f;
    }

    if (st.seg_q_count > 0) {
        std::array<SegmentMessage, SEG_MSG_CAP> pending{};
        uint32_t pending_count = 0;
        const uint32_t total = std::min(st.seg_q_count, static_cast<uint32_t>(SEG_MSG_CAP));
        for (uint32_t i = 0; i < total; ++i) {
            uint32_t idx = (st.seg_q_head + i) % static_cast<uint32_t>(SEG_MSG_CAP);
            const SegmentMessage& msg = st.seg_queue[idx];
            if (!msg.valid) continue;
            if (msg.delivery_tick <= st.tick && msg.dst_seg < static_cast<uint32_t>(MAX_SEGMENTS)) {
                PhysicalSegment& dst = st.segments[msg.dst_seg];
                for (int d = 0; d < D_CARRY; ++d) {
                    dst.inbox_accum[d] += msg.weight * msg.payload[d];
                }
                dst.inbox_energy += std::abs(msg.weight);
                st.metrics.seg_messages_delivered++;
            } else if (pending_count < static_cast<uint32_t>(SEG_MSG_CAP)) {
                pending[pending_count++] = msg;
            }
        }
        for (uint32_t i = 0; i < pending_count; ++i) {
            st.seg_queue[i] = pending[i];
        }
        for (uint32_t i = pending_count; i < static_cast<uint32_t>(SEG_MSG_CAP); ++i) {
            st.seg_queue[i] = SegmentMessage{};
        }
        st.seg_q_head = 0;
        st.seg_q_count = pending_count;
    }

    // --- (C) Construct Sensory + Contextual + Segment Inbox Drive ---
    const OrganPort* sens_organ = detail::find_attached_organ(st, OrganRole::SENSORY);
    std::array<float, D_CARRY> drive{};
    const uint32_t res_nid = (best_nid < static_cast<uint32_t>(MAX_NODES))
                                 ? st.resolve_node_id(best_nid)
                                 : static_cast<uint32_t>(MAX_NODES);
    const bool valid_best = (res_nid < static_cast<uint32_t>(MAX_NODES)) &&
                            (st.nodes[res_nid].status != NodeStatus::UNUSED);

    if (has_input) {
        for (int i = 0; i < D_CARRY; ++i) {
            float g0 = (sens_organ != nullptr) ? sens_organ->align_gain[i] : 1.0f;
            float xv = g0 * x_obs[i];
            if (i + D_CARRY < D_OBS) {
                float g1 = (sens_organ != nullptr) ? sens_organ->align_gain[i + D_CARRY] : 1.0f;
                xv += 0.5f * g1 * x_obs[i + D_CARRY];
            }
            float cv = c_obs[i % D_CTX];
            drive[i] = std::tanh(0.65f * xv + 0.35f * cv);
        }
    } else {
        drive = st.ambient_ctx;
    }

    if (valid_best) {
        uint32_t bseg = st.nodes[res_nid].segment_id;
        if (bseg < static_cast<uint32_t>(MAX_SEGMENTS) && st.segments[bseg].inbox_energy > 0.0f) {
            const auto& inbox = st.segments[bseg].inbox_accum;
            for (int i = 0; i < D_CARRY; ++i) {
                drive[i] = std::tanh(drive[i] + 0.25f * inbox[i]);
            }
        }
    }

    const float c_norm = norm2<D_CTX>(c_obs);

    // --- (D) Heterogeneous Local Law Execution & Law Gating across Regions ---
    std::array<float, D_CARRY> new_ambient_ctx{};
    float total_reg_weight = 0.0f;

    for (int r = 0; r < MAX_REGIONS; ++r) {
        Region& reg = st.regions[r];
        if (!reg.investigator_fixed) {
            detail::softmax_laws(reg.law_logits, reg.law_mix);
        } else {
            // Preserve investigator-set law_mix strictly (do not overwrite law_logits or law_mix!)
        }

        float rw = valid_best ? detail::clampf(st.nodes[res_nid].region_weights[r], 0.0f, 1.0f) : 0.25f;
        float coupling = 0.25f + 0.75f * rw;

        // Propagate global modulation into regional mod_local
        for (int d = 0; d < D_MOD; ++d) {
            if (ov == 0.0f) {
                reg.mod_local[d] = 0.0f;
            } else {
                reg.mod_local[d] = detail::clampf(
                    0.70f * reg.mod_local[d] + 0.30f * coupling * st.global_mod[d],
                    0.0f, 3.0f);
            }
        }

        const float w_fast = std::max(0.0f, reg.law_mix[LAW_FAST_SENS]);
        const float w_phase = std::max(0.0f, reg.law_mix[LAW_PHASE_BIND]);
        const float w_pred = std::max(0.0f, reg.law_mix[LAW_PRED_CODE]);
        const float w_consol = std::max(0.0f, reg.law_mix[LAW_CONSOL_SLOW]);
        const float w_retro = std::max(0.0f, reg.law_mix[LAW_RETRO_CREDIT]);

        // L0: LAW_FAST_SENS — decoupled sensory leak tau_sens (independent of omega)
        {
            float alpha_sens = 1.0f - std::exp(-1.0f / std::max(0.05f, reg.tau_sens));
            float step_sens = detail::clampf(w_fast * alpha_sens * coupling, 0.0f, 1.0f);
            if (has_input) {
                for (int i = 0; i < D_CARRY; ++i) {
                    reg.ambient_state[i] += step_sens * (drive[i] - reg.ambient_state[i]);
                }
            } else {
                float leak = 1.0f - 0.15f * step_sens;
                for (int i = 0; i < D_CARRY; ++i) {
                    reg.ambient_state[i] *= leak;
                }
            }
        }

        // L1: LAW_PHASE_BIND — complex phase oscillator rotation at omega
        {
            float dtheta = reg.omega * (0.20f + 0.60f * w_phase) * (has_input ? 1.0f : 0.40f);
            float cs = std::cos(dtheta);
            float sn = std::sin(dtheta);
            float nre = reg.phase_re * cs - reg.phase_im * sn;
            float nim = reg.phase_re * sn + reg.phase_im * cs;
            float r_mag = std::sqrt(std::max(1e-12f, nre * nre + nim * nim));
            reg.phase_re = nre / r_mag;
            reg.phase_im = nim / r_mag;

            if (w_phase > 1e-3f) {
                float p_rot = 0.15f * w_phase * dtheta;
                float pc = std::cos(p_rot);
                float ps = std::sin(p_rot);
                for (int i = 0; i + 1 < D_CARRY; i += 2) {
                    float a0 = reg.ambient_state[i];
                    float a1 = reg.ambient_state[i + 1];
                    reg.ambient_state[i] = a0 * pc - a1 * ps;
                    reg.ambient_state[i + 1] = a0 * ps + a1 * pc;
                }
                if (has_input) {
                    float inject = 0.12f * w_phase * coupling;
                    for (int i = 0; i < D_CARRY; ++i) {
                        float mod_ph = (i % 2 == 0) ? reg.phase_re : reg.phase_im;
                        reg.ambient_state[i] = detail::clampf(
                            reg.ambient_state[i] + inject * mod_ph * drive[i], -2.0f, 2.0f);
                    }
                }
            }
        }

        // L2: LAW_PRED_CODE — iterative negative-feedback error refinement under high uncertainty
        {
            float u_drive = std::max(safe_unc, reg.mod_local[MOD_UNCERTAINTY]);
            if (w_pred > 1e-3f && u_drive > 0.15f) {
                float pc_gain = detail::clampf(0.35f * w_pred * std::min(1.5f, u_drive), 0.0f, 0.55f);
                const auto& pc_target = has_input ? drive : st.ambient_ctx;
                for (int iter = 0; iter < 3; ++iter) {
                    for (int i = 0; i < D_CARRY; ++i) {
                        float err_i = pc_target[i] - reg.ambient_state[i];
                        reg.ambient_state[i] = detail::clampf(
                            reg.ambient_state[i] + pc_gain * err_i - 0.08f * pc_gain * reg.ambient_state[i],
                            -2.0f, 2.0f);
                    }
                }
            }
        }

        // L3: LAW_CONSOL_SLOW — boost MOD_CONSOL_DRIVE during low-input / quiet ticks
        {
            if ((!has_input || safe_sal < 0.05f) && w_consol > 1e-3f && ov > 0.0f) {
                float c_boost = w_consol * (has_input ? 0.04f : 0.14f) * ov;
                reg.mod_local[MOD_CONSOL_DRIVE] = detail::clampf(
                    reg.mod_local[MOD_CONSOL_DRIVE] + c_boost, 0.0f, 3.0f);
                st.global_mod[MOD_CONSOL_DRIVE] = detail::clampf(
                    st.global_mod[MOD_CONSOL_DRIVE] + 0.25f * c_boost, 0.0f, 3.0f);
            }
            if (w_consol > 1e-3f) {
                float slow_pull = 0.04f * w_consol;
                for (int i = 0; i < D_CARRY; ++i) {
                    reg.ambient_state[i] += slow_pull * (st.ambient_ctx[i] - reg.ambient_state[i]);
                }
            }
        }

        // L4: LAW_RETRO_CREDIT — amplify retrospective sensitivity on high MOD_SURPRISE
        {
            float surp = std::max(reg.mod_local[MOD_SURPRISE], st.global_mod[MOD_SURPRISE]);
            if (w_retro > 1e-3f && surp > 0.35f && ov > 0.0f) {
                float r_amp = w_retro * 0.14f * std::min(2.0f, surp) * ov;
                reg.mod_local[MOD_SURPRISE] = detail::clampf(reg.mod_local[MOD_SURPRISE] + r_amp, 0.0f, 3.0f);
                reg.mod_local[MOD_SALIENCE] = detail::clampf(reg.mod_local[MOD_SALIENCE] + 0.6f * r_amp, 0.0f, 3.0f);
            }
        }

        reg.err_ema = 0.90f * reg.err_ema + 0.10f * safe_err;
        reg.update_count++;

        // Native learned law gating with transition hysteresis (only when !investigator_fixed)
        if (!reg.investigator_fixed && !reg.plasticity_frozen && !st.cfg.global_plasticity_frozen) {
            std::array<float, NUM_LAWS> adv{};
            adv[LAW_FAST_SENS] = has_input
                ? (0.35f * reg.mod_local[MOD_NOVELTY] + 0.20f - 0.18f * safe_err)
                : -0.25f;
            adv[LAW_PHASE_BIND] = has_input
                ? (0.30f * reg.mod_local[MOD_UNCERTAINTY] + (c_norm < 0.10f ? 0.25f : 0.05f))
                : 0.05f;
            adv[LAW_PRED_CODE] = 0.40f * reg.mod_local[MOD_UNCERTAINTY] +
                                 0.20f * std::max(0.0f, 1.0f - reg.err_ema);
            adv[LAW_CONSOL_SLOW] = (!has_input ? 0.45f : 0.0f) + 0.30f * reg.mod_local[MOD_CONSOL_DRIVE];
            adv[LAW_RETRO_CREDIT] = 0.50f * reg.mod_local[MOD_SURPRISE] + 0.25f * safe_err;

            float mean_adv = 0.0f;
            for (int l = 0; l < NUM_LAWS; ++l) mean_adv += adv[l];
            mean_adv /= static_cast<float>(NUM_LAWS);

            float centered_mag2 = 0.0f;
            for (int l = 0; l < NUM_LAWS; ++l) {
                float d_l = adv[l] - mean_adv;
                centered_mag2 += d_l * d_l;
            }
            float centered_mag = std::sqrt(centered_mag2);
            reg.hyst_accum = 0.85f * reg.hyst_accum + 0.15f * centered_mag;

            static constexpr float kHystThresh = 0.12f;
            if (reg.hyst_accum > kHystThresh) {
                float eff = std::min(1.0f, reg.hyst_accum - kHystThresh);
                float gate_lr = 0.18f * reg.lr_scale * eff;
                for (int l = 0; l < NUM_LAWS; ++l) {
                    reg.law_logits[l] = detail::clampf(
                        0.998f * reg.law_logits[l] + gate_lr * (adv[l] - mean_adv),
                        -2.5f, 2.5f);
                }
                detail::softmax_laws(reg.law_logits, reg.law_mix);
            }
        }

        float mix_w = coupling;
        for (int i = 0; i < D_CARRY; ++i) {
            new_ambient_ctx[i] += mix_w * reg.ambient_state[i];
        }
        total_reg_weight += mix_w;
    }

    if (total_reg_weight > 1e-6f) {
        float inv_rw = 1.0f / total_reg_weight;
        for (int i = 0; i < D_CARRY; ++i) {
            st.ambient_ctx[i] = 0.65f * st.ambient_ctx[i] + 0.35f * (new_ambient_ctx[i] * inv_rw);
        }
    }

    // --- (E) Physical Segment Activity Update & Sparse Cross-Segment Emission ---
    std::array<bool, MAX_SEGMENTS> is_active_seg{};
    for (uint32_t seg_id : active_segs) {
        if (seg_id < static_cast<uint32_t>(MAX_SEGMENTS)) {
            is_active_seg[seg_id] = true;
            PhysicalSegment& seg = st.segments[seg_id];
            seg.last_active_tick = st.tick;
            seg.last_active_score = has_input ? (0.5f + 0.5f * safe_err) : 0.25f;
            seg.activity_energy = 0.75f * seg.activity_energy + 0.25f * seg.last_active_score;
        }
    }
    for (int s = 0; s < MAX_SEGMENTS; ++s) {
        if (!is_active_seg[s]) {
            st.segments[s].activity_energy *= 0.92f;
        }
    }

    // Emit sparse async messages along active CROSS_SEGMENT_SPARSE edges from active segments
    static constexpr uint32_t kMaxMsgsPerTick = 16;
    uint32_t emitted_this_tick = 0;
    const Region& phase_reg = st.regions[1]; // R1 carries phase-binding template

    for (int e = 0; e < MAX_EDGES && emitted_this_tick < kMaxMsgsPerTick; ++e) {
        if (st.seg_q_count >= static_cast<uint32_t>(SEG_MSG_CAP)) break;
        const Edge& edge = st.edges[e];
        if (!edge.active || edge.kind != EdgeKind::CROSS_SEGMENT_SPARSE) continue;
        if (edge.src_node >= static_cast<uint32_t>(MAX_NODES) ||
            edge.dst_node >= static_cast<uint32_t>(MAX_NODES)) {
            continue;
        }
        uint32_t src_nid = st.resolve_node_id(edge.src_node);
        uint32_t dst_nid = st.resolve_node_id(edge.dst_node);
        if (st.nodes[src_nid].status == NodeStatus::UNUSED ||
            st.nodes[dst_nid].status == NodeStatus::UNUSED) {
            continue;
        }
        uint32_t src_seg = st.nodes[src_nid].segment_id;
        uint32_t dst_seg = st.nodes[dst_nid].segment_id;
        if (src_seg >= static_cast<uint32_t>(MAX_SEGMENTS) ||
            dst_seg >= static_cast<uint32_t>(MAX_SEGMENTS)) {
            continue;
        }
        if (!is_active_seg[src_seg] || src_seg == dst_seg) continue;

        uint32_t tail = (st.seg_q_head + st.seg_q_count) % static_cast<uint32_t>(SEG_MSG_CAP);
        SegmentMessage& msg = st.seg_queue[tail];
        msg.valid = true;
        msg.src_seg = src_seg;
        msg.dst_seg = dst_seg;
        msg.act_id = st.last_act_id;
        msg.delivery_tick = st.tick + 1;
        msg.weight = detail::clampf(edge.weight, -2.0f, 2.0f);
        msg.phase_re = phase_reg.phase_re;
        msg.phase_im = phase_reg.phase_im;
        msg.payload = st.ambient_ctx;
        st.seg_q_count++;
        st.metrics.seg_messages_sent++;
        emitted_this_tick++;
    }
}

// ============================================================================
// 3. Endogenous Quiet Step (Reactivation, Recombination & Consolidation)
// ============================================================================
template <typename ConsolCallback>
inline void endogenous_quiet_step(ContinuumState& st, ConsolCallback&& consol_cb) {
    if (!st.cfg.enable_quiet_endogenous) return;

    // 1. Find highest-priority INTERRUPTED or salient historical Activation in [0..OBS_ACT_LIMIT-1]
    int best_slot = -1;
    float best_score = -1.0f;
    int second_slot = -1;
    float second_score = -1.0f;

    for (int s = 0; s < OBS_ACT_LIMIT; ++s) {
        const Activation& act = st.act_slab[s];
        if (act.act_id == 0) continue;
        if (act.provenance == Provenance::IMAGINED_FUTURE ||
            act.provenance == Provenance::RETROSPECTIVE_REVISION) {
            continue;
        }
        const Trajectory* tr = st.find_trajectory(act.traj_id);
        bool traj_interrupted = (tr != nullptr && tr->status == TrajectoryStatus::INTERRUPTED);
        bool traj_dormant = (tr != nullptr && tr->status == TrajectoryStatus::DORMANT);

        float score = 0.40f * std::max(0.0f, act.priority) +
                      0.25f * std::max(0.0f, act.consequence_mag) +
                      0.20f * std::max(0.0f, act.m_snap[MOD_SURPRISE]) +
                      0.15f * std::max(0.0f, act.credit_weight);
        if (act.interrupted || traj_interrupted) score += 0.65f;
        else if (traj_dormant) score += 0.25f;
        if (act.has_outcome) score += 0.15f;

        if (score > best_score) {
            if (best_slot >= 0 && st.act_slab[best_slot].traj_id != act.traj_id) {
                second_slot = best_slot;
                second_score = best_score;
            }
            best_score = score;
            best_slot = s;
        } else if (score > second_score &&
                   (best_slot < 0 || act.traj_id != st.act_slab[best_slot].traj_id)) {
            second_score = score;
            second_slot = s;
        }
    }

    uint32_t img_slot = MAX_ACTIVATIONS;
    if (best_slot >= 0) {
        const Activation& hist = st.act_slab[best_slot];
        // Allocate strictly inside [OBS_ACT_LIMIT .. MAX_ACTIVATIONS - 1]
        img_slot = st.alloc_activation_slot(Provenance::IMAGINED_FUTURE);
        Activation& img = st.act_slab[img_slot];
        img = Activation{};
        img.act_id = st.next_act_id++;
        img.traj_id = hist.traj_id;
        img.parent_act_id = hist.act_id;
        img.alt_parent_act_id = (second_slot >= 0) ? st.act_slab[second_slot].act_id : 0;
        img.tick = st.tick;
        img.phys_time = st.phys_time;
        img.node_id = st.resolve_node_id(hist.node_id);
        img.segment_id = (img.node_id < static_cast<uint32_t>(MAX_NODES))
                             ? st.nodes[img.node_id].segment_id
                             : hist.segment_id;
        img.law_version = st.law_version;
        img.geom_version = st.geom_version;
        img.provenance = Provenance::IMAGINED_FUTURE;
        img.has_input = false;
        img.has_ctx = hist.has_ctx;
        img.has_outcome = false; // Imagined reactivation never fabricates observed outcome
        img.reactivated = true;
        img.energy = detail::clampf(0.65f * hist.energy + 0.35f, 0.1f, 2.0f);
        img.phase_re = st.regions[1].phase_re;
        img.phase_im = st.regions[1].phase_im;
        img.uncertainty = hist.uncertainty;
        img.priority = hist.priority;
        img.consequence_mag = hist.consequence_mag;
        img.credit_weight = hist.credit_weight;
        img.x_obs = hist.x_obs;
        img.c_obs = hist.c_obs;
        img.h_carry = hist.h_carry;
        img.m_snap = st.global_mod;
        img.y_pred = hist.y_pred;
        st.metrics.total_activations++;
    }

    // 2. Cross-trajectory recombination (blend two compatible trajectories' carried contexts)
    int best_ta = -1;
    int best_tb = -1;
    float best_pair_score = -1.0f;
    for (int i = 0; i < MAX_TRAJECTORIES; ++i) {
        const Trajectory& ta = st.trajectories[i];
        if (ta.traj_id == 0 || ta.status == TrajectoryStatus::EMPTY) continue;
        for (int j = i + 1; j < MAX_TRAJECTORIES; ++j) {
            const Trajectory& tb = st.trajectories[j];
            if (tb.traj_id == 0 || tb.status == TrajectoryStatus::EMPTY) continue;
            float sim = cosine_sim<D_CARRY>(ta.carried_ctx, tb.carried_ctx);
            if (sim < -0.2f) continue; // incompatible trajectories skipped
            float pair_score = 0.5f * sim +
                               0.25f * (ta.reactivation_score + tb.reactivation_score) +
                               0.10f * (ta.cumulative_surprise + tb.cumulative_surprise);
            if (pair_score > best_pair_score) {
                best_pair_score = pair_score;
                best_ta = i;
                best_tb = j;
            }
        }
    }

    if (best_ta >= 0 && best_tb >= 0) {
        const Trajectory& ta = st.trajectories[best_ta];
        const Trajectory& tb = st.trajectories[best_tb];
        std::array<float, D_CARRY> recomb{};
        for (int d = 0; d < D_CARRY; ++d) {
            recomb[d] = 0.5f * ta.carried_ctx[d] + 0.5f * tb.carried_ctx[d];
            st.ambient_ctx[d] = 0.70f * st.ambient_ctx[d] + 0.30f * recomb[d];
        }
        if (img_slot < static_cast<uint32_t>(MAX_ACTIVATIONS)) {
            Activation& img = st.act_slab[img_slot];
            if (img.alt_parent_act_id == 0) img.alt_parent_act_id = tb.head_act_id;
            for (int d = 0; d < D_CARRY; ++d) {
                img.h_carry[d] = 0.65f * img.h_carry[d] + 0.35f * recomb[d];
            }
        }
        st.metrics.quiet_recombinations++;
    }

    // 3. SlowManifold consolidation on diverse grounded historical evidence
    // Sample multiple distinct contextual, non-outlier observed activations via st.rng
    // so quiet consolidation extracts reusable conditional structure instead of
    // overfitting to a single high-salience rare exception (which ExceptionBank protects).
    if (!st.cfg.global_plasticity_frozen) {
        int valid_pool[256];
        int pool_n = 0;
        const int scan_window = std::min(OBS_ACT_LIMIT, 1024);
        for (int offset = 0; offset < scan_window && pool_n < 256; ++offset) {
            int s = static_cast<int>((st.obs_act_cursor + OBS_ACT_LIMIT - 1 - offset) % OBS_ACT_LIMIT);
            const Activation& a = st.act_slab[s];
            if (a.act_id == 0 || !a.has_outcome || !a.has_ctx) continue;
            if (a.provenance == Provenance::IMAGINED_FUTURE ||
                a.provenance == Provenance::RETROSPECTIVE_REVISION) continue;
            if (a.credit_weight < 0.40f) continue;
            if (st.mag_stats.zscore(a.consequence_mag) > 1.8f) continue;
            valid_pool[pool_n++] = s;
        }
        const int n_samples = std::min(3, pool_n);
        for (int k = 0; k < n_samples; ++k) {
            int pick = st.rng.randint(0, pool_n);
            const Activation& hist = st.act_slab[valid_pool[pick]];
            float lr = st.cfg.quiet_consol_lr * 0.65f *
                       (0.5f + 0.5f * st.global_mod[MOD_CONSOL_DRIVE]) *
                       detail::clampf(hist.credit_weight, 0.25f, 1.5f);
            if (lr > 0.0f) {
                consol_cb(st, hist.x_obs, hist.c_obs, hist.y_outcome, lr);
            }
        }
    }

    // 4. Check dormant / interrupted trajectories for endogenous reactivation
    const uint64_t reactivated_tid = (best_slot >= 0) ? st.act_slab[best_slot].traj_id : 0;
    for (int i = 0; i < MAX_TRAJECTORIES; ++i) {
        Trajectory& tr = st.trajectories[i];
        if (tr.traj_id == 0) continue;
        if (tr.status != TrajectoryStatus::INTERRUPTED && tr.status != TrajectoryStatus::DORMANT) {
            continue;
        }
        float ctx_align = std::max(0.0f, cosine_sim<D_CARRY>(tr.carried_ctx, st.ambient_ctx));
        float affinity = tr.reactivation_score +
                         0.25f * tr.cumulative_surprise +
                         0.30f * ctx_align +
                         0.20f * st.global_mod[MOD_CONSOL_DRIVE] +
                         ((tr.traj_id == reactivated_tid && tr.status == TrajectoryStatus::INTERRUPTED) ? 0.35f : 0.0f);

        if (affinity >= 0.55f) {
            bool was_interrupted = (tr.status == TrajectoryStatus::INTERRUPTED);
            tr.status = TrajectoryStatus::ACTIVE;
            tr.last_active_tick = st.tick;
            tr.reactivation_score = detail::clampf(affinity, 0.0f, 3.0f);
            st.metrics.reactivated_trajectories++;
            st.metrics.active_trajectories++;
            if (was_interrupted && st.metrics.interrupted_trajectories > 0) {
                st.metrics.interrupted_trajectories--;
            }
            if (st.current_traj_id == 0) {
                st.current_traj_id = tr.traj_id;
            }
        }
    }
}

inline void endogenous_quiet_step(ContinuumState& st) {
    endogenous_quiet_step(st, [](ContinuumState& s,
                                 const std::array<float, D_OBS>& x,
                                 const std::array<float, D_CTX>& c,
                                 const std::array<float, D_OUT>& y,
                                 float lr) {
        slow_manifold_update(s, x, c, y, lr);
    });
}

// ============================================================================
// 4. Replaceable Organ Execution (Sensory / Associative / Expressive)
// ============================================================================
inline void step_organs(ContinuumState& st,
                        const AgentInput& in,
                        const AgentPrediction& pred,
                        float pred_err) {
    if (!st.cfg.enable_organs) return;

    const float safe_err = std::isfinite(pred_err) ? std::max(0.0f, pred_err) : 0.0f;

    for (int p = 0; p < MAX_ORGANS; ++p) {
        OrganPort& port = st.organs[p];
        if (!port.attached) continue;

        switch (port.role) {
            case OrganRole::SENSORY: {
                // Gently adapt receptive alignment gain toward signal scale without altering native state
                if (in.has_input && !st.cfg.global_plasticity_frozen) {
                    for (int i = 0; i < D_OBS; ++i) {
                        float xi = in.x_obs[i];
                        float target_gain = detail::clampf(
                            1.0f / std::sqrt(0.25f + xi * xi), 0.5f, 2.0f);
                        port.align_gain[i] = 0.99f * port.align_gain[i] + 0.01f * target_gain;
                    }
                }
                break;
            }

            case OrganRole::ASSOCIATIVE: {
                // Ground epistemic source trust when delayed/current consequence arrives (I44)
                if (port.proposal_pending && in.has_consequence) {
                    float cos_p = cosine_sim<D_OUT>(port.last_proposal, in.y_obs);
                    float accuracy = detail::clampf(0.5f * (cos_p + 1.0f), 0.0f, 1.0f);
                    port.trust_evidence = detail::clampf(
                        0.90f * port.trust_evidence + 0.10f * accuracy, 0.05f, 1.0f);
                    // Divisive normalization of decoupled linear evidence trace
                    port.trust_weight = port.trust_evidence / (port.trust_evidence + 0.50f);
                    port.proposal_pending = false;
                }

                // Trigger consultation ONLY when native MOD_UNCERTAINTY > 0.55f
                if (st.global_mod[MOD_UNCERTAINTY] > 0.55f) {
                    port.consult_count++;
                    st.metrics.organ_consultations++;
                    port.proposal_pending = true;
                    port.proposal_tick = st.tick;
                    // Synthesize bounded proposal from current prediction / slow manifold (never oracle)
                    if (in.has_input) {
                        auto sm_y = slow_manifold_predict(st.slow_manifold, in.x_obs, in.c_obs);
                        for (int o = 0; o < D_OUT; ++o) {
                            port.last_proposal[o] = 0.50f * pred.y_pred_1[o] + 0.50f * sm_y[o];
                        }
                    } else {
                        for (int o = 0; o < D_OUT; ++o) {
                            port.last_proposal[o] = 0.50f * pred.y_pred_1[o] + 0.50f * pred.y_pred_2[o];
                        }
                    }
                }
                break;
            }

            case OrganRole::EXPRESSIVE: {
                // Native-owned expressive initiative with efference-copy habituation & legitimate silence (I25)
                float endog_drive = std::max(st.global_mod[MOD_SURPRISE], st.global_mod[MOD_SALIENCE]);
                float input_drive = in.has_input
                    ? std::max({0.75f, endog_drive, in.consequence_mag, safe_err})
                    : 0.0f;
                float effective_drive = std::max(input_drive, endog_drive);
                float gate_thresh = port.expr_threshold + port.expr_habituation;

                if (effective_drive > gate_thresh) {
                    port.emit_count++;
                    st.metrics.organ_emissions++;
                    port.last_proposal = pred.y_pred_1;
                    port.proposal_tick = st.tick;
                    // Efference-copy habituation suppresses repetitive emissions into legitimate silence
                    port.expr_habituation = detail::clampf(port.expr_habituation + 0.18f, 0.0f, 1.50f);
                } else {
                    port.quiet_ticks++;
                    // Gradual recovery during genuine silence
                    port.expr_habituation *= 0.88f;
                }
                break;
            }

            case OrganRole::NONE:
            default:
                break;
        }
    }
}

} // namespace so19::continuum
