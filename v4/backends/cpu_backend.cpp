// SynapticContinuum V4 — CPU reference oracle backend implementation.
// Directly executes portable V4_HD math from common/v4_math_hd.hpp.

#include "cpu_backend.hpp"

#include "../common/v4_math_hd.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace v4 {

namespace {

enum class GatherStatus : uint8_t {
    OK        = 0,
    STALE     = 1,
    NONFINITE = 2
};

// Read-only physical hint gather matching CUDA/Metal C5 contract (zero atomics).
GatherStatus cpu_gather_row_ro(const SlabDeviceView& view,
                               const PhysHint& hint,
                               const ActId& expected_id,
                               float out_f32[V4_DIM]) {
    if (!hint.has_hint()) return GatherStatus::STALE;
    if (hint.slab_id >= view.n_slabs) return GatherStatus::STALE;
    if (view.slab_gen[hint.slab_id] != hint.expected_gen) return GatherStatus::STALE;
    if (hint.row_idx >= view.slab_valid_len[hint.slab_id]) return GatherStatus::STALE;
    if (hint.row_idx >= view.rows_per_slab) return GatherStatus::STALE;

    const size_t flat_row =
        static_cast<size_t>(hint.slab_id) * view.rows_per_slab + hint.row_idx;
    if (expected_id.valid() && view.slab_act_ids[flat_row] != expected_id) {
        return GatherStatus::STALE;
    }

    const uint16_t* src = view.slab_z_fp16 + flat_row * V4_DIM;
    bool all_fin = true;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        float v = v4_f16_to_f32(src[d]);
        if (!v4_isfinite(v)) all_fin = false;
        out_f32[d] = v;
    }
    return all_fin ? GatherStatus::OK : GatherStatus::NONFINITE;
}

bool cpu_check_lease_covers(const SlabReadLease* leases,
                            uint32_t lease_count,
                            uint32_t slab_id,
                            uint64_t expected_gen) {
    if (lease_count == 0 || leases == nullptr) return true;  // unmanaged oracle call
    for (uint32_t i = 0; i < lease_count; ++i) {
        if (leases[i].slab_id == slab_id &&
            leases[i].flags != 0 &&
            leases[i].epoch_gen == expected_gen) {
            return true;
        }
    }
    return false;
}

float cpu_ctx_mod_response(const ModulationSnapshot& mod,
                           uint8_t is_novel_or_distant,
                           uint8_t is_recalled) {
    return v4_ctx_mod_response(mod, is_novel_or_distant, is_recalled);
}

void cpu_add_parent_unique(ActId parents[V4_P1_MAX_CANDS], uint32_t& pcnt, ActId id) {
    if (!id.valid() || pcnt >= V4_P1_MAX_CANDS) return;
    for (uint32_t i = 0; i < pcnt; ++i) {
        if (parents[i] == id) return;
    }
    parents[pcnt++] = id;
}

class CpuBatchBackend final : public IBatchBackend {
public:
    ~CpuBatchBackend() override { stop_pool(); }
    const char* name() const override { return "cpu"; }

    bool init(const BackendInitConfig& cfg, std::string* err) override {
        if (cfg.n_slabs == 0 || cfg.rows_per_slab == 0) {
            if (err) *err = "cpu_backend: n_slabs and rows_per_slab must be > 0";
            return false;
        }
        cfg_ = cfg;
        const size_t total_rows =
            static_cast<size_t>(cfg.n_slabs) * static_cast<size_t>(cfg.rows_per_slab);
        const size_t slab_bytes =
            cfg.n_slabs * (sizeof(uint64_t) + sizeof(uint32_t)) +
            total_rows * (sizeof(ActId) + V4_DIM * sizeof(uint16_t));
        const size_t model_bytes =
            static_cast<size_t>(cfg.max_model_slots) * sizeof(ModelWeightsPacket);
        if (cfg.lease_cap_bytes > 0 && (slab_bytes + model_bytes) > cfg.lease_cap_bytes) {
            if (err) *err = "cpu_backend: requested allocation exceeds lease_cap_bytes";
            return false;
        }

        slab_gen_.assign(cfg.n_slabs, 0ULL);
        slab_valid_len_.assign(cfg.n_slabs, 0u);
        slab_act_ids_.assign(total_rows, ActId::zero());
        slab_z_fp16_.assign(total_rows * V4_DIM, 0u);

        models_.resize(cfg.max_model_slots);
        model_loaded_.assign(cfg.max_model_slots, 0u);
        for (auto& m : models_) m.zero_init();

        std::memset(proj32_mat_, 0, sizeof(proj32_mat_));
        std::memset(q16_mat_, 0, sizeof(q16_mat_));
        proj32_is_identity_scaled_ = false;
        proj32_loaded_ = false;
        allocated_bytes_ = slab_bytes + model_bytes + sizeof(proj32_mat_) + sizeof(q16_mat_);
        telemetry_ = BackendTelemetry{};
        telemetry_.alloc_bytes = allocated_bytes_;
        telemetry_.lease_cap_bytes = cfg_.lease_cap_bytes;
        telemetry_.vram_total_bytes = cfg_.lease_cap_bytes;
        telemetry_.vram_free_bytes = (cfg_.lease_cap_bytes > allocated_bytes_)
            ? (cfg_.lease_cap_bytes - allocated_bytes_) : 0ULL;
        start_pool();
        initialized_ = true;
        return true;
    }

    void shutdown() override {
        slab_gen_.clear();
        slab_valid_len_.clear();
        slab_act_ids_.clear();
        slab_z_fp16_.clear();
        models_.clear();
        model_loaded_.clear();
        allocated_bytes_ = 0;
        proj32_loaded_ = false;
        initialized_ = false;
    }

    bool upload_slab_meta_and_rows(uint32_t slab_id,
                                   uint64_t gen,
                                   uint32_t valid_len,
                                   uint32_t row_offset,
                                   uint32_t row_count,
                                   const ActId* act_ids,
                                   const uint16_t* z_fp16,
                                   std::string* err) override {
        if (!initialized_) {
            if (err) *err = "cpu_backend: not initialized";
            return false;
        }
        if (slab_id >= cfg_.n_slabs) {
            if (err) *err = "cpu_backend: slab_id out of range";
            return false;
        }
        if (row_offset > cfg_.rows_per_slab || row_count > (cfg_.rows_per_slab - row_offset)) {
            if (err) *err = "cpu_backend: row range out of bounds";
            return false;
        }
        slab_gen_[slab_id] = gen;
        slab_valid_len_[slab_id] = valid_len > cfg_.rows_per_slab ? cfg_.rows_per_slab : valid_len;
        if (row_count > 0) {
            const size_t base = static_cast<size_t>(slab_id) * cfg_.rows_per_slab + row_offset;
            if (act_ids) {
                std::memcpy(slab_act_ids_.data() + base, act_ids, row_count * sizeof(ActId));
            }
            if (z_fp16) {
                std::memcpy(slab_z_fp16_.data() + base * V4_DIM,
                            z_fp16,
                            static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t));
            }
        }
        return true;
    }

    bool upload_model(uint32_t model_slot_idx,
                      const ModelWeightsPacket& weights,
                      std::string* err) override {
        if (!initialized_) {
            if (err) *err = "cpu_backend: not initialized";
            return false;
        }
        if (model_slot_idx >= cfg_.max_model_slots) {
            if (err) *err = "cpu_backend: model_slot_idx out of range";
            return false;
        }
        models_[model_slot_idx] = weights;
        model_loaded_[model_slot_idx] = 1u;
        return true;
    }

    bool upload_proj32(const GeometryProfile& geom, std::string* err) override {
        if (!initialized_) {
            if (err) *err = "cpu_backend: not initialized";
            return false;
        }
        if (!geom.validate(err)) return false;
        std::memcpy(proj32_mat_, geom.proj32_mat, sizeof(proj32_mat_));
        std::memcpy(q16_mat_, geom.q16_mat, sizeof(q16_mat_));
        proj32_is_identity_scaled_ = (geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED);
        proj32_loaded_ = true;
        return true;
    }

    bool execute_batch(const PreparedWorkQueueDescriptor& desc,
                       const PreparedContextItem* items,
                       const SlabReadLease* leases,
                       uint32_t lease_count,
                       BatchOutputItem* out_items,
                       BatchProfileStats* stats,
                       std::string* err) override {
        if (!initialized_) {
            if (err) *err = "cpu_backend: not initialized";
            return false;
        }
        if (desc.ready_count > 0 && (!items || !out_items)) {
            if (err) *err = "cpu_backend: null items or out_items";
            return false;
        }

        const auto t_start = std::chrono::steady_clock::now();
        BatchProfileStats local_stats;
        local_stats.vram_allocated_bytes = allocated_bytes_;
        local_stats.vram_free_bytes =
            (cfg_.lease_cap_bytes > allocated_bytes_) ? (cfg_.lease_cap_bytes - allocated_bytes_) : 0;

        SlabDeviceView view;
        view.n_slabs = cfg_.n_slabs;
        view.rows_per_slab = cfg_.rows_per_slab;
        view.slab_gen = slab_gen_.data();
        view.slab_valid_len = slab_valid_len_.data();
        view.slab_act_ids = slab_act_ids_.data();
        view.slab_z_fp16 = slab_z_fp16_.data();

        const bool tangent = (desc.tangent_control != 0);
        const bool shadow = (desc.shadow_only != 0);
        const bool can_write_out =
            (!shadow) && (desc.output_slab_id != V4_NO_SLOT) && (desc.output_slab_id < cfg_.n_slabs);
        uint32_t out_cursor = desc.output_row_offset;
        const uint32_t out_limit =
            can_write_out ? v4_minf(static_cast<float>(cfg_.rows_per_slab),
                                    static_cast<float>(desc.output_row_offset + desc.output_capacity))
                          : 0u;
        const uint32_t out_limit_u =
            can_write_out
                ? ((desc.output_row_offset + desc.output_capacity < cfg_.rows_per_slab)
                       ? (desc.output_row_offset + desc.output_capacity)
                       : cfg_.rows_per_slab)
                : 0u;
        (void)out_limit;

        double gather_ms = 0.0;
        double compute_ms = 0.0;
        double publish_ms = 0.0;
        const float alt_margin = v4_clamp(desc.t1_alt_margin + 0.05f * desc.mod.m[1] + 0.10f * desc.mod.m[2], 0.05f, 0.40f);

        std::atomic<uint32_t> par_useful{0u};
        std::atomic<uint32_t> par_nonfinite{0u};
        std::atomic<uint32_t> par_stale{0u};
        std::atomic<uint32_t> par_committed{0u};
        const auto t_par0 = std::chrono::steady_clock::now();

        parallel_for_items(desc.ready_count, [&](uint32_t beg, uint32_t end) {
            uint32_t loc_useful = 0u, loc_nonfinite = 0u, loc_stale = 0u, loc_committed = 0u;
            for (uint32_t bi = beg; bi < end; ++bi) {
            const PreparedContextItem& it = items[bi];
            BatchOutputItem& out = out_items[bi];
            out = BatchOutputItem{};
            out.selected_cand_packed = 0xFFFFFFFFu;
            std::memset(out.primary_z_fp32, 0, sizeof(out.primary_z_fp32));
            std::memset(out.alt_z_fp32, 0, sizeof(out.alt_z_fp32));
            out.primary_row = V4_NO_SLOT;
            out.alt_row = V4_NO_SLOT;
            out.new_status = FrontierStatus::PARKED;
            out.local_steps_after = it.frontier.branch_local_steps;
            out.next_due_ms = v4_cadence_next_due_ms(desc.batch_lifetime_ms, out.local_steps_after,
                                                     desc.cadence_c0_ms, desc.cadence_q_grant,
                                                     desc.mod.m[0], 0.0f);

            // --- Gather stage ---
            float z[V4_DIM];
            bool head_leased = cpu_check_lease_covers(
                leases, lease_count, it.frontier.head_hint.slab_id, it.frontier.head_hint.expected_gen);
            GatherStatus hgs = GatherStatus::STALE;
            if (head_leased) {
                hgs = cpu_gather_row_ro(view, it.frontier.head_hint, it.frontier.head_act_id, z);
            }
            if (hgs == GatherStatus::NONFINITE) {
                out.nonfinite_rejected = 1u;
                loc_nonfinite += 1u;
                out.new_status = FrontierStatus::PARKED;
                continue;
            }
            if (hgs != GatherStatus::OK) {
                out.stale_hint_misses += 1u;
                loc_stale += 1u;
                out.new_status = FrontierStatus::PARKED;
                continue;
            }

            float z_norm = v4_vec_norm(z, V4_DIM);
            if (!v4_isfinite(z_norm) || z_norm < V4_NORM_EPS) {
                out.nonfinite_rejected = 1u;
                loc_nonfinite += 1u;
                continue;
            }

            ContextSlotRef eff_slots[V4_F1_SLOTS];
            float slot_vecs[V4_F1_SLOTS][V4_DIM];
            uint32_t primed_mask = 0u;
            uint8_t has_distant_slot = 0u;
            uint8_t has_recalled_slot = 0u;
            for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
                eff_slots[s] = it.slots[s];
                std::memset(slot_vecs[s], 0, sizeof(slot_vecs[s]));
                if (!it.slots[s].present) continue;
                bool lease_ok = cpu_check_lease_covers(
                    leases, lease_count, it.slots[s].hint.slab_id, it.slots[s].hint.expected_gen);
                GatherStatus sgs = lease_ok
                    ? cpu_gather_row_ro(view, it.slots[s].hint, it.slots[s].act_id, slot_vecs[s])
                    : GatherStatus::STALE;
                if (sgs != GatherStatus::OK) {
                    eff_slots[s].present = 0u;
                    if (sgs == GatherStatus::NONFINITE) {
                        out.nonfinite_rejected = 1u;
                        loc_nonfinite += 1u;
                    } else {
                        out.stale_hint_misses += 1u;
                        loc_stale += 1u;
                    }
                } else {
                    const auto rt = eff_slots[s].discovery_route;
                    if (rt == DiscoveryRoute::A1_PRIMED) {
                        primed_mask |= (1u << s);
                        has_recalled_slot = 1u;
                    }
                    if (rt == DiscoveryRoute::A3_BRIDGE || rt == DiscoveryRoute::COLD_SUMMARY ||
                        rt == DiscoveryRoute::OLDER_ANCHOR || rt == DiscoveryRoute::ANN) {
                        has_distant_slot = 1u;
                    }
                    if (rt == DiscoveryRoute::A3_BRIDGE || rt == DiscoveryRoute::COLD_SUMMARY) {
                        has_recalled_slot = 1u;
                    }
                }
            }
            out.primed_used_mask = primed_mask;

            // --- Compute stage ---
            float f0_vec[V4_F0_DIM];
            float f1_vec[V4_F1_BASE_DIM];
            if (desc.feature_law == FeatureLaw::F0) {
                v4_compute_f0(slot_vecs, eff_slots, q16_mat_, desc.mod,
                              it.horizon_ms, it.horizon_known != 0, f0_vec);
            } else {
                v4_compute_f1_base(slot_vecs, eff_slots, proj32_mat_,
                                   proj32_is_identity_scaled_, desc.mod,
                                   it.horizon_ms, it.horizon_known != 0, f1_vec,
                                   it.rel_summary, it.route_density,
                                   it.horizon_domain_compat, it.frontier_scope_kind,
                                   it.horizon_log_dt, it.horizon_fine_dt);
            }

            float cand_z[V4_P1_MAX_CANDS][V4_DIM];
            float cand_R[V4_P1_MAX_CANDS] = {0, 0, 0, 0};
            float cand_q[V4_P1_MAX_CANDS] = {0, 0, 0, 0};
            uint8_t cand_valid[V4_P1_MAX_CANDS] = {0, 0, 0, 0};
            uint32_t cand_count = 0;

            const bool use_model =
                (it.model_slot_idx != V4_NO_MODEL_SLOT) &&
                (it.model_slot_idx < cfg_.max_model_slots) &&
                (model_loaded_[it.model_slot_idx] != 0);

            auto eval_p1_slot = [&](uint32_t p1_idx, uint32_t dst_idx) {
                const P1CandidateItem& pc = it.p1_candidates[p1_idx];
                if (!pc.valid || !pc.scope_compatible || !pc.domain_compatible) return;
                float zi[V4_DIM], yi[V4_DIM];
                bool z_ok = false, y_ok = false;
                if (pc.z_hint.has_hint()) {
                    bool l_ok = cpu_check_lease_covers(leases, lease_count, pc.z_hint.slab_id, pc.z_hint.expected_gen);
                    GatherStatus gs = l_ok ? cpu_gather_row_ro(view, pc.z_hint, pc.z_act_id, zi) : GatherStatus::STALE;
                    z_ok = (gs == GatherStatus::OK);
                    if (gs == GatherStatus::NONFINITE) {
                        out.nonfinite_rejected = 1u;
                        loc_nonfinite += 1u;
                    } else if (!z_ok) {
                        out.stale_hint_misses += 1u;
                        loc_stale += 1u;
                    }
                } else {
                    std::memcpy(zi, pc.z_inline, sizeof(zi));
                    z_ok = v4_vec_all_finite(zi, V4_DIM);
                }
                if (pc.y_hint.has_hint()) {
                    bool l_ok = cpu_check_lease_covers(leases, lease_count, pc.y_hint.slab_id, pc.y_hint.expected_gen);
                    GatherStatus gs = l_ok ? cpu_gather_row_ro(view, pc.y_hint, pc.y_act_id, yi) : GatherStatus::STALE;
                    y_ok = (gs == GatherStatus::OK);
                    if (gs == GatherStatus::NONFINITE) {
                        out.nonfinite_rejected = 1u;
                        loc_nonfinite += 1u;
                    } else if (!y_ok) {
                        out.stale_hint_misses += 1u;
                        loc_stale += 1u;
                    }
                } else {
                    std::memcpy(yi, pc.y_inline, sizeof(yi));
                    y_ok = v4_vec_all_finite(yi, V4_DIM);
                }
                if (!z_ok || !y_ok) return;

                float dt = (it.p1_dt_ms[p1_idx] > 0.0f) ? it.p1_dt_ms[p1_idx] : pc.dt_ms;
                const DecodeStatus ds = v4_eval_p1_status(
                    z, zi, yi, dt, it.horizon_ms, it.horizon_known != 0,
                    tangent, cand_z[dst_idx]);
                if (ds == DecodeStatus::OK) {
                    const uint8_t is_nov = (dst_idx > 0u || pc.is_summary != 0u || has_distant_slot != 0u) ? 1u : 0u;
                    const uint8_t is_rec = (it.a1_priming[p1_idx] > 0.0f || pc.is_summary != 0u) ? 1u : 0u;
                    const float ctx_m = cpu_ctx_mod_response(desc.mod, is_nov, is_rec);
                    cand_valid[dst_idx] = 1u;
                    cand_R[dst_idx] = pc.score;
                    cand_q[dst_idx] = v4_t1_score(cand_R[dst_idx], it.a1_priming[p1_idx],
                                                  it.a2_rep_hab, ctx_m, it.d1_disp_offset);
                } else if (ds == DecodeStatus::NONFINITE) {
                    out.nonfinite_rejected = 1u;
                    loc_nonfinite += 1u;
                }
            };

            if (desc.pred_law == PredLaw::P0) {
                const DecodeStatus ds = v4_eval_p0_status(
                    z, it.recent_disp, it.has_recent_disp != 0,
                    it.recent_dt_ms, it.horizon_ms, it.horizon_known != 0,
                    tangent, cand_z[0]);
                cand_count = 1u;
                if (ds == DecodeStatus::OK) {
                    const float ctx_m = cpu_ctx_mod_response(desc.mod, has_distant_slot, has_recalled_slot);
                    cand_valid[0] = 1u;
                    cand_R[0] = it.has_recent_disp ? 0.5f : 0.0f;
                    cand_q[0] = v4_t1_score(cand_R[0], it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
                } else if (ds == DecodeStatus::NONFINITE) {
                    out.nonfinite_rejected = 1u;
                    loc_nonfinite += 1u;
                }
            } else if (desc.pred_law == PredLaw::P1) {
                cand_count = V4_P1_MAX_CANDS;
                for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) eval_p1_slot(k, k);
            } else if (desc.pred_law == PredLaw::P2A && use_model) {
                if (desc.feature_law == FeatureLaw::F0) {
                    std::memset(f1_vec, 0, sizeof(f1_vec));
                    std::memcpy(f1_vec, f0_vec, sizeof(f0_vec));
                }
                const DecodeStatus ds = v4_eval_p2a_status(
                    z, f1_vec, models_[it.model_slot_idx], tangent, cand_z[0]);
                cand_count = 1u;
                if (ds == DecodeStatus::OK) {
                    const float ctx_m = cpu_ctx_mod_response(desc.mod, has_distant_slot, has_recalled_slot);
                    cand_valid[0] = 1u;
                    cand_R[0] = 0.75f;
                    cand_q[0] = v4_t1_score(cand_R[0], it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
                } else if (ds == DecodeStatus::NONFINITE) {
                    out.nonfinite_rejected = 1u;
                    loc_nonfinite += 1u;
                }
                bool any_p1 = false;
                for (uint32_t k = 0; k < 3u; ++k) if (it.p1_candidates[k].valid) any_p1 = true;
                if (any_p1 && !out.nonfinite_rejected) {
                    cand_count = V4_P1_MAX_CANDS;
                    for (uint32_t k = 0; k < 3u; ++k) eval_p1_slot(k, k + 1u);
                }
            } else if (desc.pred_law == PredLaw::P2B && use_model) {
                if (desc.feature_law == FeatureLaw::F0) {
                    std::memset(f1_vec, 0, sizeof(f1_vec));
                    std::memcpy(f1_vec, f0_vec, sizeof(f0_vec));
                }
                const DecodeStatus ds = v4_eval_p2b_status(
                    z, f1_vec, it.h_vec, it.h_mask, it.h_dim,
                    models_[it.model_slot_idx], tangent, cand_z[0]);
                cand_count = 1u;
                if (ds == DecodeStatus::OK) {
                    const float ctx_m = cpu_ctx_mod_response(desc.mod, has_distant_slot, has_recalled_slot);
                    cand_valid[0] = 1u;
                    cand_R[0] = 0.75f;
                    cand_q[0] = v4_t1_score(cand_R[0], it.a1_priming[0], it.a2_rep_hab, ctx_m, it.d1_disp_offset);
                } else if (ds == DecodeStatus::NONFINITE) {
                    out.nonfinite_rejected = 1u;
                    loc_nonfinite += 1u;
                }
                bool any_p1 = false;
                for (uint32_t k = 0; k < 3u; ++k) if (it.p1_candidates[k].valid) any_p1 = true;
                if (any_p1 && !out.nonfinite_rejected) {
                    cand_count = V4_P1_MAX_CANDS;
                    for (uint32_t k = 0; k < 3u; ++k) eval_p1_slot(k, k + 1u);
                }
            }

            uint32_t valid_cands = 0;
            for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) {
                if (cand_valid[k]) ++valid_cands;
                out.cand_scores[k] = (desc.sel_law == SelLaw::T0) ? cand_R[k] : cand_q[k];
            }
            loc_useful += valid_cands;
            out.mode_dispersion = v4_mode_dispersion(cand_z, cand_valid, cand_count);

            SelectionResult sel =
                (desc.sel_law == SelLaw::T0)
                    ? v4_eval_t0(cand_R, cand_valid, cand_count)
                    : v4_eval_t1(cand_z, cand_q, cand_valid, cand_count, alt_margin);

            // --- Publish stage ---
            if (!sel.park && sel.primary_idx >= 0) {
                out.emitted_primary = 1u;
                out.new_status = FrontierStatus::DELAYED;
                out.local_steps_after = it.frontier.branch_local_steps + 1u;
                out.next_due_ms = v4_cadence_next_due_ms(desc.batch_lifetime_ms, out.local_steps_after,
                                                         desc.cadence_c0_ms, desc.cadence_q_grant,
                                                         desc.mod.m[0], 0.0f);
                const uint32_t lo_p = static_cast<uint32_t>(sel.primary_idx) & 0xFFFFu;
                const uint32_t hi_a = (sel.alt_idx >= 0) ? (static_cast<uint32_t>(sel.alt_idx) & 0xFFFFu) : 0xFFFFu;
                out.selected_cand_packed = (hi_a << 16) | lo_p;
                std::memcpy(out.primary_z_fp32, cand_z[sel.primary_idx], sizeof(out.primary_z_fp32));
                // AUD-V4-009a: contributing_parents[0]=head, [1..3]=non-OWN material contributors
                uint32_t pcnt = 0u;
                for (uint32_t k = 0; k < V4_P1_MAX_CANDS; ++k) out.contributing_parents[k] = ActId::zero();
                cpu_add_parent_unique(out.contributing_parents, pcnt, it.frontier.head_act_id);
                int sel_p1 = -1;
                if (desc.pred_law == PredLaw::P1) sel_p1 = sel.primary_idx;
                else if ((desc.pred_law == PredLaw::P2A || desc.pred_law == PredLaw::P2B) && sel.primary_idx > 0) sel_p1 = sel.primary_idx - 1;
                if (sel_p1 >= 0 && sel_p1 < static_cast<int>(V4_P1_MAX_CANDS) && it.p1_candidates[sel_p1].valid) {
                    const ActId sp_id = it.p1_candidates[sel_p1].y_act_id.valid()
                        ? it.p1_candidates[sel_p1].y_act_id
                        : it.p1_candidates[sel_p1].z_act_id;
                    cpu_add_parent_unique(out.contributing_parents, pcnt, sp_id);
                }
                for (uint32_t s = 0; s < V4_F1_SLOTS && pcnt < V4_P1_MAX_CANDS; ++s) {
                    if (eff_slots[s].present &&
                        eff_slots[s].discovery_route != DiscoveryRoute::OWN &&
                        (eff_slots[s].score + eff_slots[s].priming_val) > 0.15f) {
                        cpu_add_parent_unique(out.contributing_parents, pcnt, eff_slots[s].act_id);
                    }
                }

                const ActId res_pid = (desc.reserved_id_ns_epoch != 0ULL)
                    ? ActId{desc.reserved_id_ns_epoch, desc.reserved_id_base_seq + static_cast<uint64_t>(bi) * 2ULL}
                    : ActId{desc.batch_id + 1u, static_cast<uint64_t>(bi) * 2ULL + 1ULL};
                out.primary_act_id = res_pid;
                if (!shadow) {
                    loc_committed += 1u;
                }

                if (sel.alt_idx >= 0) {
                    out.emitted_alt = 1u;
                    std::memcpy(out.alt_z_fp32, cand_z[sel.alt_idx], sizeof(out.alt_z_fp32));
                    const ActId res_aid = (desc.reserved_id_ns_epoch != 0ULL)
                        ? ActId{desc.reserved_id_ns_epoch, desc.reserved_id_base_seq + static_cast<uint64_t>(bi) * 2ULL + 1ULL}
                        : ActId{desc.batch_id + 1u, static_cast<uint64_t>(bi) * 2ULL + 2ULL};
                    out.alt_act_id = res_aid;
                    if (!shadow) {
                        loc_committed += 1u;
                    }
                }
            }
            }  // for bi
            par_useful.fetch_add(loc_useful, std::memory_order_relaxed);
            par_nonfinite.fetch_add(loc_nonfinite, std::memory_order_relaxed);
            par_stale.fetch_add(loc_stale, std::memory_order_relaxed);
            par_committed.fetch_add(loc_committed, std::memory_order_relaxed);
        });

        const auto t_par1 = std::chrono::steady_clock::now();
        compute_ms = std::chrono::duration<double, std::milli>(t_par1 - t_par0).count();
        local_stats.useful_candidates = par_useful.load(std::memory_order_relaxed);
        local_stats.nonfinite_rejects = par_nonfinite.load(std::memory_order_relaxed);
        local_stats.stale_hint_misses = par_stale.load(std::memory_order_relaxed);
        local_stats.committed_occurrences = par_committed.load(std::memory_order_relaxed);

        const auto tp_ser0 = std::chrono::steady_clock::now();
        if (can_write_out) {
            for (uint32_t bi = 0; bi < desc.ready_count; ++bi) {
                BatchOutputItem& out = out_items[bi];
                if (out.emitted_primary && out_cursor < out_limit_u) {
                    const uint32_t row = out_cursor++;
                    const size_t flat = static_cast<size_t>(desc.output_slab_id) * cfg_.rows_per_slab + row;
                    slab_act_ids_[flat] = out.primary_act_id;
                    uint16_t* dst = slab_z_fp16_.data() + flat * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) dst[d] = v4_f32_to_f16(out.primary_z_fp32[d]);
                    if (row + 1u > slab_valid_len_[desc.output_slab_id]) {
                        slab_valid_len_[desc.output_slab_id] = row + 1u;
                    }
                    out.primary_row = row;
                }
                if (out.emitted_alt && out_cursor < out_limit_u) {
                    const uint32_t row = out_cursor++;
                    const size_t flat = static_cast<size_t>(desc.output_slab_id) * cfg_.rows_per_slab + row;
                    slab_act_ids_[flat] = out.alt_act_id;
                    uint16_t* dst = slab_z_fp16_.data() + flat * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) dst[d] = v4_f32_to_f16(out.alt_z_fp32[d]);
                    if (row + 1u > slab_valid_len_[desc.output_slab_id]) {
                        slab_valid_len_[desc.output_slab_id] = row + 1u;
                    }
                    out.alt_row = row;
                }
            }
        }
        const auto tp_ser1 = std::chrono::steady_clock::now();
        publish_ms = std::chrono::duration<double, std::milli>(tp_ser1 - tp_ser0).count();

        const auto t_end = std::chrono::steady_clock::now();
        local_stats.stage_gather_ms = gather_ms;
        local_stats.stage_compute_ms = compute_ms;
        local_stats.stage_publish_ms = publish_ms;
        local_stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        // Update bounded cumulative telemetry
        telemetry_.batches_submitted += 1u;
        telemetry_.batches_completed += 1u;
        if (telemetry_.batches_inflight_max < 1u) telemetry_.batches_inflight_max = 1u;
        telemetry_.submitted_items += desc.ready_count;
        telemetry_.evaluated_candidates += local_stats.useful_candidates;
        telemetry_.discarded_nonfinite += local_stats.nonfinite_rejects;
        telemetry_.discarded_stale += local_stats.stale_hint_misses;
        if (desc.ready_count > 0u) {
            telemetry_.batch_size_hist[v4_batch_hist_bucket(desc.ready_count)] += 1u;
        }
        for (uint32_t bi = 0; bi < desc.ready_count; ++bi) {
            if (out_items[bi].emitted_primary) ++telemetry_.emitted_primary;
            if (out_items[bi].emitted_alt) ++telemetry_.emitted_alt;
            if (out_items[bi].new_status == FrontierStatus::PARKED) ++telemetry_.parked_items;
        }
        telemetry_.host_prep_ms += gather_ms;
        telemetry_.kernel_ms += compute_ms;
        telemetry_.d2h_ms += publish_ms;
        telemetry_.alloc_bytes = allocated_bytes_;

        if (stats) *stats = local_stats;
        return true;
    }

    DeviceMetrics query_device_metrics() const override {
        DeviceMetrics m;
        m.backend_name = "cpu";
        m.device_name = "host-cpu-oracle";
        m.vram_allocated_bytes = allocated_bytes_;
        m.lease_cap_bytes = cfg_.lease_cap_bytes;
        m.vram_total_bytes = cfg_.lease_cap_bytes;
        m.vram_free_bytes =
            (cfg_.lease_cap_bytes > allocated_bytes_) ? (cfg_.lease_cap_bytes - allocated_bytes_) : 0;
        m.unified_memory = true;
        m.max_model_slots = cfg_.max_model_slots;
        m.max_slabs = cfg_.n_slabs;
        m.rows_per_slab = cfg_.rows_per_slab;
        return m;
    }

    BackendTelemetry query_telemetry() const override { return telemetry_; }
    void reset_telemetry() override {
        uint64_t alloc = telemetry_.alloc_bytes;
        uint64_t cap = telemetry_.lease_cap_bytes;
        telemetry_ = BackendTelemetry{};
        telemetry_.alloc_bytes = alloc;
        telemetry_.lease_cap_bytes = cap;
        telemetry_.vram_total_bytes = cap;
        telemetry_.vram_free_bytes = (cap > alloc) ? (cap - alloc) : 0ULL;
    }

    bool download_slab_rows(uint32_t slab_id,
                            uint32_t row_offset,
                            uint32_t row_count,
                            ActId* out_act_ids,
                            uint16_t* out_z_fp16,
                            std::string* err) override {
        if (!initialized_) {
            if (err) *err = "cpu_backend: not initialized";
            return false;
        }
        if (slab_id >= cfg_.n_slabs) {
            if (err) *err = "cpu_backend: slab_id out of range";
            return false;
        }
        if (row_offset > cfg_.rows_per_slab || row_count > (cfg_.rows_per_slab - row_offset)) {
            if (err) *err = "cpu_backend: row range out of bounds";
            return false;
        }
        const size_t base = static_cast<size_t>(slab_id) * cfg_.rows_per_slab + row_offset;
        if (out_act_ids && row_count > 0) {
            std::memcpy(out_act_ids, slab_act_ids_.data() + base, row_count * sizeof(ActId));
        }
        if (out_z_fp16 && row_count > 0) {
            std::memcpy(out_z_fp16,
                        slab_z_fp16_.data() + base * V4_DIM,
                        static_cast<size_t>(row_count) * V4_DIM * sizeof(uint16_t));
        }
        return true;
    }

private:
    void start_pool() {
        stop_pool();
        const unsigned hw = std::thread::hardware_concurrency();
        pool_num_threads_ = std::min<uint32_t>(6u, std::max<uint32_t>(1u, hw / 2u));
        pool_stop_ = false;
        pool_epoch_ = 0ULL;
        if (pool_num_threads_ > 1u) {
            const uint32_t n_bg = pool_num_threads_ - 1u;
            pool_workers_.reserve(n_bg);
            for (uint32_t wi = 0u; wi < n_bg; ++wi) {
                const uint32_t widx = wi + 1u;
                pool_workers_.emplace_back([this, widx]() {
                    uint64_t my_ep = 0ULL;
                    while (true) {
                        uint32_t beg = 0u, end = 0u;
                        const std::function<void(uint32_t, uint32_t)>* fn = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(pool_mu_);
                            pool_cv_start_.wait(lk, [&]() { return pool_stop_ || pool_epoch_ != my_ep; });
                            if (pool_stop_) return;
                            my_ep = pool_epoch_;
                            const uint32_t total = pool_total_;
                            const uint32_t nw = pool_active_nw_;
                            fn = pool_fn_;
                            if (widx < nw && fn && total > 0u) {
                                beg = (total * widx) / nw;
                                end = (total * (widx + 1u)) / nw;
                            }
                        }
                        if (fn && beg < end) (*fn)(beg, end);
                        {
                            std::lock_guard<std::mutex> lk(pool_mu_);
                            if (pool_remaining_ > 0u && --pool_remaining_ == 0u) {
                                pool_cv_done_.notify_one();
                            }
                        }
                    }
                });
            }
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
        }
        pool_cv_start_.notify_all();
        for (auto& t : pool_workers_) {
            if (t.joinable()) t.join();
        }
        pool_workers_.clear();
    }

    void parallel_for_items(uint32_t total, const std::function<void(uint32_t, uint32_t)>& fn) {
        if (total == 0u) return;
        if (pool_workers_.empty() || total < 4u) {
            fn(0u, total);
            return;
        }
        const uint32_t nw = std::min<uint32_t>(pool_num_threads_, total);
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_total_ = total;
            pool_active_nw_ = nw;
            pool_fn_ = &fn;
            pool_remaining_ = static_cast<uint32_t>(pool_workers_.size());
            pool_epoch_ += 1ULL;
        }
        pool_cv_start_.notify_all();
        const uint32_t end0 = total / nw;
        if (end0 > 0u) fn(0u, end0);
        {
            std::unique_lock<std::mutex> lk(pool_mu_);
            pool_cv_done_.wait(lk, [&]() { return pool_remaining_ == 0u; });
            pool_fn_ = nullptr;
        }
    }

    BackendInitConfig cfg_;
    bool initialized_ = false;
    bool proj32_loaded_ = false;
    bool proj32_is_identity_scaled_ = false;
    uint64_t allocated_bytes_ = 0;

    std::vector<std::thread> pool_workers_;
    std::mutex               pool_mu_;
    std::condition_variable  pool_cv_start_;
    std::condition_variable  pool_cv_done_;
    uint64_t                 pool_epoch_ = 0ULL;
    uint32_t                 pool_total_ = 0u;
    uint32_t                 pool_active_nw_ = 1u;
    uint32_t                 pool_remaining_ = 0u;
    uint32_t                 pool_num_threads_ = 1u;
    bool                     pool_stop_ = false;
    const std::function<void(uint32_t, uint32_t)>* pool_fn_ = nullptr;

    std::vector<uint64_t> slab_gen_;
    std::vector<uint32_t> slab_valid_len_;
    std::vector<ActId>    slab_act_ids_;
    std::vector<uint16_t> slab_z_fp16_;

    std::vector<ModelWeightsPacket> models_;
    std::vector<uint8_t>            model_loaded_;

    float proj32_mat_[V4_PROJ32_DIM * V4_DIM]{};
    float q16_mat_[V4_Q16_DIM * V4_DIM]{};
    BackendTelemetry telemetry_{};
};

}  // namespace

std::unique_ptr<IBatchBackend> create_cpu_backend() {
    return std::make_unique<CpuBatchBackend>();
}

}  // namespace v4
