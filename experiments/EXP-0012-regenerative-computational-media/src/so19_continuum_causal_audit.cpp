// ============================================================================
// SynapticContinuum SO-19 — ContinuumCore Causal Interaction & Capability Audit
// ============================================================================
// Distinguishes architectural presence from demonstrated causal interaction
// across the 19+ mechanisms in ContinuumEngine:
//   Part 1: 8-Arm Surgical Causal Ablation Matrix on MorphoWorld Stages 1-3
//           (fresh seeds 130901..130908, n=8)
//   Part 2: Real Cached DINOv2-ViT-S/14 Vision-Organ Stream Test on ContinuumCore
//           (fresh seeds 130911..130914, n=4, FULL_CONTINUUM vs NO_QUIET_ENDOGENOUS)
//
// Compile (M5 Pro):
//   clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra \
//     -Wno-unused-parameter -pthread -Isrc src/so19_continuum_causal_audit.cpp \
//     -o build/so19_continuum_causal_audit
// ============================================================================

#include "so19_morpho_world.hpp"
#include "continuum/continuum_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace so19::audit {

using namespace so19;
using namespace so19::continuum;

inline AgentInput make_query(const WorldStep& st) {
    AgentInput q = st.input;
    q.has_consequence = false;
    q.y_obs.fill(0.0f);
    q.consequence_mag = 0.0f;
    return q;
}

// ============================================================================
// Arm Definitions (8 Surgical Causal Arms)
// ============================================================================
enum class AuditArm : int {
    FULL_CONTINUUM = 0,
    NO_SPATIAL_ATTN = 1,
    NO_RETROSPECTIVE = 2,
    NO_MORPHOGENESIS = 3,
    NO_QUIET_ENDOGENOUS = 4,
    ZERO_MODULATION = 5,
    FIXED_HOMOG_LAWS = 6,
    NO_ORGANS = 7
};

inline const char* arm_name(AuditArm arm) {
    switch (arm) {
        case AuditArm::FULL_CONTINUUM:      return "FULL_CONTINUUM";
        case AuditArm::NO_SPATIAL_ATTN:     return "NO_SPATIAL_ATTN";
        case AuditArm::NO_RETROSPECTIVE:    return "NO_RETROSPECTIVE";
        case AuditArm::NO_MORPHOGENESIS:    return "NO_MORPHOGENESIS";
        case AuditArm::NO_QUIET_ENDOGENOUS: return "NO_QUIET_ENDOGENOUS";
        case AuditArm::ZERO_MODULATION:     return "ZERO_MODULATION";
        case AuditArm::FIXED_HOMOG_LAWS:    return "FIXED_HOMOG_LAWS";
        case AuditArm::NO_ORGANS:           return "NO_ORGANS";
    }
    return "UNKNOWN";
}

inline void configure_arm(ContinuumEngine& engine, AuditArm arm) {
    switch (arm) {
        case AuditArm::FULL_CONTINUUM:
            break;
        case AuditArm::NO_SPATIAL_ATTN:
            engine.st.cfg.enable_spatial_attention = false;
            break;
        case AuditArm::NO_RETROSPECTIVE:
            engine.st.cfg.enable_retrospective = false;
            break;
        case AuditArm::NO_MORPHOGENESIS:
            engine.st.cfg.enable_morphogenesis = false;
            break;
        case AuditArm::NO_QUIET_ENDOGENOUS:
            engine.st.cfg.enable_quiet_endogenous = false;
            break;
        case AuditArm::ZERO_MODULATION:
            engine.st.cfg.global_mod_override = 0.0f;
            break;
        case AuditArm::FIXED_HOMOG_LAWS:
            for (int r = 0; r < MAX_REGIONS; ++r) {
                Region& reg = engine.st.regions[r];
                reg.investigator_fixed = true;
                reg.law_mix = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                reg.law_logits = {0.0f, -12.0f, -12.0f, -12.0f, -12.0f};
            }
            engine.st.law_version++;
            break;
        case AuditArm::NO_ORGANS:
            engine.st.cfg.enable_organs = false;
            break;
    }
}

// ============================================================================
// Part 1: MorphoWorld Stages 1-3 Stream (Exact Curriculum Parity)
// ============================================================================
struct MorphoWorldStream {
    std::vector<WorldStep> phaseA_train, phaseA_fam, phaseA_probe_cond, phaseA_probe_ambig;
    std::vector<WorldStep> phaseB_train, phaseB_probe, phaseB_seen_probe;
    std::vector<WorldStep> phaseC_main, phaseC_rare_probe, phaseC_seen_probe;
    std::vector<std::array<WorldStep, 3>> phaseC_traj_probe, phaseC_contradict, phaseC_contradict_probe;
    std::vector<WorldStep> phaseC_rev_train, phaseC_rev_probe, phaseC_unflipped_probe;
    std::vector<WorldStep> phaseC_noise, phaseC_post_noise_probe;
};

inline MorphoWorldStream generate_morpho_stream(uint64_t seed) {
    MorphoWorld world(seed);
    Rng sched_rng(seed + 1000ULL);
    MorphoWorldStream ws;

    // Phase A train: 10 sweeps of (e=0..7, c=0..3) + 10 sweeps of ambiguous(e=0..7, deliver=true), shuffled + quiet ticks
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 10; ++sw) {
            for (int e = 0; e < 8; ++e) {
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
                pairs.push_back({e, -1});
            }
        }
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        int step_cnt = 0;
        for (auto [e, c] : pairs) {
            if (c >= 0) ws.phaseA_train.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false));
            else ws.phaseA_train.push_back(world.step_ambiguous(e, true));
            if (++step_cnt % 25 == 0) ws.phaseA_train.push_back(world.step_quiet());
        }
    }

    for (int i = 0; i < 120; ++i) {
        ws.phaseA_fam.push_back(world.step_conditional(i % 4, (i / 4) % 2, TrialKind::FAMILIAR_REDUNDANT, false));
    }
    for (int e = 0; e < 8; ++e) {
        for (int c = 0; c < 4; ++c) ws.phaseA_probe_cond.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));
    }
    for (int r = 0; r < 3; ++r) {
        for (int e = 0; e < 8; ++e) ws.phaseA_probe_ambig.push_back(world.step_ambiguous(e, false));
    }

    // Phase B train: 8 sweeps (e=0..7, c=0..3) + 18 sweeps (e=0..5, c=4..5), shuffled
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 8; ++sw)
            for (int e = 0; e < 8; ++e)
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
        for (int sw = 0; sw < 18; ++sw)
            for (int e = 0; e < 6; ++e)
                for (int c = 4; c < 6; ++c) pairs.push_back({e, c});
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        for (auto [e, c] : pairs) ws.phaseB_train.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, false));
    }
    for (int e = 8; e < 12; ++e) {
        for (int c = 0; c < 4; ++c) ws.phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
    }
    for (int e = 6; e < 8; ++e) {
        for (int c = 4; c < 6; ++c) ws.phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
    }
    for (int e = 0; e < 6; ++e) {
        for (int c = 4; c < 6; ++c) ws.phaseB_seen_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, true));
    }

    // Phase C1: 180 blocks of 3-step trajectories + conditional refresh + ~3% rare exception + quiet ticks
    for (int i = 0; i < 180; ++i) {
        auto ep = world.generate_trajectory_episode(i % 2, false, false);
        for (int s = 0; s < 3; ++s) ws.phaseC_main.push_back(ep[s]);
        ws.phaseC_main.push_back(world.step_conditional(i % 8, (i / 8) % 4, TrialKind::CONDITIONAL_SEEN, false));
        if ((i % 8) == 3) ws.phaseC_main.push_back(world.step_rare_exception(false));
        if ((i % 15) == 7) ws.phaseC_main.push_back(world.step_quiet());
    }
    for (int i = 0; i < 12; ++i) ws.phaseC_traj_probe.push_back(world.generate_trajectory_episode(i % 2, false, true));
    for (int i = 0; i < 10; ++i) ws.phaseC_rare_probe.push_back(world.step_rare_exception(true));
    for (int i = 0; i < 24; ++i) ws.phaseC_seen_probe.push_back(world.step_conditional(i % 8, (i / 8) % 4, TrialKind::CONDITIONAL_SEEN, true));

    // Phase C2: Contradiction episodes
    for (int i = 0; i < 2; ++i) ws.phaseC_contradict.push_back(world.generate_trajectory_episode(0, true, false));
    for (int i = 0; i < 6; ++i) ws.phaseC_contradict_probe.push_back(world.generate_trajectory_episode(0, true, true));

    // Phase C3: Temporal Reversal (context 1 flips)
    world.reversal_active = true;
    for (int sw = 0; sw < 4; ++sw) {
        for (int e = 0; e < 8; ++e) {
            ws.phaseC_rev_train.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, false));
            int c_other = (e % 3 == 0) ? 0 : ((e % 3 == 1) ? 2 : 3);
            ws.phaseC_rev_train.push_back(world.step_conditional(e, c_other, TrialKind::REVERSAL_UNFLIPPED, false));
        }
    }
    for (int r = 0; r < 2; ++r)
        for (int e = 0; e < 8; ++e) ws.phaseC_rev_probe.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, true));
    for (int e = 0; e < 8; ++e)
        for (int c : {0, 2, 3}) ws.phaseC_unflipped_probe.push_back(world.step_conditional(e, c, TrialKind::REVERSAL_UNFLIPPED, true));

    // Phase C4: 200 Irreducible Noise Distractors
    for (int i = 0; i < 200; ++i) ws.phaseC_noise.push_back(world.step_noise_distractor());
    for (int e = 0; e < 8; ++e)
        for (int c : {0, 2, 3}) ws.phaseC_post_noise_probe.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));

    return ws;
}

struct MorphoRunMetrics {
    double cond_cos = 0.0;
    double ambig_bimodal_cos = 0.0;
    double comp_ho_cos = 0.0;
    double traj_h2_cos = 0.0;
    double traj_mid_cos = 0.0;
    double traj_rev_cos = 0.0;
    double rare_cos = 0.0;
    double rev_adapt_cos = 0.0;
    double unflip_cos = 0.0;
    double post_noise_cos = 0.0;

    double active_nodes = 0.0;
    double splits = 0.0;
    double merges = 0.0;
    double dim_expansions = 0.0;
    double mean_local_dim = 0.0;
    double interrupted = 0.0;
    double reactivated = 0.0;
    double converged = 0.0;
    double retro_revisions = 0.0;
    double alt_branches = 0.0;
    double quiet_recomb = 0.0;
    double seg_msgs = 0.0;
    double organ_emits = 0.0;
    double organ_consults = 0.0;
    double effective_rank = 0.0;
    double diversity_entropy = 0.0;
    double finite_ok = 1.0;
    double wall_ms = 0.0;

    // Extra diagnostic observables (for deeper mechanism inspection)
    double comp_ho_before_quiet = 0.0;
    double comp_ho_quiet_gain = 0.0;
    double ambig_p1_err = 0.0;
    double ambig_unc_gap = 0.0;
    double rare_prio_vs_prob_sep = 0.0;
    double fam_delta_nodes = 0.0;
    double noise_node_bloat = 0.0;
    double post_noise_rare_cos = 0.0;
    double active_edges = 0.0;
    double tentative_nodes = 0.0;
    double dormant_nodes = 0.0;
    double tombstone_nodes = 0.0;
    double slow_manifold_steps = 0.0;
    double slow_manifold_maturity = 0.0;
    double seg_msgs_delivered = 0.0;
};

inline MorphoRunMetrics run_morpho_arm_seed(AuditArm arm, uint64_t seed, const MorphoWorldStream& ws) {
    auto t0 = std::chrono::steady_clock::now();

    ContinuumEngine engine;
    engine.init(seed + 200ULL);
    configure_arm(engine, arm);

    auto quiet_tick = [&]() {
        AgentInput qi{};
        qi.has_input = false;
        qi.has_consequence = false;
        (void)engine.step(qi);
    };

    // Phase A
    for (const auto& st : ws.phaseA_train) {
        (void)engine.step(st.input);
    }
    int nodes_before_fam = static_cast<int>(engine.st.metrics.active_nodes);
    for (const auto& st : ws.phaseA_fam) {
        (void)engine.step(st.input);
    }
    int fam_delta = static_cast<int>(engine.st.metrics.active_nodes) - nodes_before_fam;
    for (int q = 0; q < 3; ++q) quiet_tick();

    double sum_cond = 0.0, sum_uc = 0.0;
    for (const auto& st : ws.phaseA_probe_cond) {
        auto p = engine.predict(make_query(st)).first;
        sum_cond += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_uc += p.uncertainty;
    }
    double cond_cos = sum_cond / static_cast<double>(ws.phaseA_probe_cond.size());
    double mean_uc = sum_uc / static_cast<double>(ws.phaseA_probe_cond.size());

    double sum_amb = 0.0, sum_pe = 0.0, sum_ua = 0.0;
    for (const auto& st : ws.phaseA_probe_ambig) {
        auto p = engine.predict(make_query(st)).first;
        sum_amb += bimodal_best_cos(p, st.truth);
        sum_pe += std::abs(p.p_mode1 - st.truth.true_p_mode1);
        sum_ua += p.uncertainty;
    }

    // Phase B
    for (const auto& st : ws.phaseB_train) {
        (void)engine.step(st.input);
    }

    auto eval_phaseB_comp_ho = [&]() -> double {
        double s = 0.0;
        for (const auto& st : ws.phaseB_probe) {
            auto p = engine.predict(make_query(st)).first;
            s += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        }
        return s / static_cast<double>(ws.phaseB_probe.size());
    };
    double comp_ho_before_quiet = eval_phaseB_comp_ho();

    // 60 genuine I_ext=0 quiet consolidation ticks before Phase B probe
    for (int q = 0; q < 60; ++q) quiet_tick();
    double comp_ho_cos = eval_phaseB_comp_ho();

    // Phase C1
    for (const auto& st : ws.phaseC_main) {
        (void)engine.step(st.input);
    }
    for (int q = 0; q < 3; ++q) quiet_tick();

    double sum_h2 = 0.0, sum_mid = 0.0;
    for (const auto& ep : ws.phaseC_traj_probe) {
        ContinuumEngine snap = engine;
        auto p0 = snap.predict(make_query(ep[0])).first;
        sum_h2 += cosine_sim<D_OUT>(p0.y_horizon2, ep[0].truth.y_true_h2);
        (void)snap.step(make_query(ep[0]));
        auto p1 = snap.predict(make_query(ep[1])).first;
        sum_mid += cosine_sim<D_OUT>(p1.y_pred_1, ep[1].truth.y_true_1);
    }

    double sum_rc = 0.0, sum_rp = 0.0, sum_rp1 = 0.0, sum_sp = 0.0, sum_sp1 = 0.0;
    for (const auto& st : ws.phaseC_rare_probe) {
        auto p = engine.predict(make_query(st)).first;
        sum_rc += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_rp += p.priority;
        sum_rp1 += p.p_mode1;
    }
    for (const auto& st : ws.phaseC_seen_probe) {
        auto p = engine.predict(make_query(st)).first;
        sum_sp += p.priority;
        sum_sp1 += p.p_mode1;
    }
    double rare_prio = sum_rp / static_cast<double>(ws.phaseC_rare_probe.size());
    double rare_p1 = sum_rp1 / static_cast<double>(ws.phaseC_rare_probe.size());
    double seen_prio = sum_sp / static_cast<double>(ws.phaseC_seen_probe.size());
    double seen_p1 = sum_sp1 / static_cast<double>(ws.phaseC_seen_probe.size());

    // Phase C2: Contradiction & retrospective revision
    for (const auto& ep : ws.phaseC_contradict) {
        for (int s = 0; s < 3; ++s) {
            (void)engine.step(ep[s].input);
        }
    }
    double sum_rev = 0.0;
    for (const auto& ep : ws.phaseC_contradict_probe) {
        ContinuumEngine snap = engine;
        (void)snap.predict(make_query(ep[0]));
        (void)snap.step(make_query(ep[0]));
        auto p1 = snap.predict(make_query(ep[1])).first;
        sum_rev += cosine_sim<D_OUT>(p1.y_pred_1, ep[2].truth.y_true_1);
    }

    // Phase C3: Temporal Reversal
    for (const auto& st : ws.phaseC_rev_train) {
        (void)engine.step(st.input);
    }
    for (int q = 0; q < 3; ++q) quiet_tick();

    double sum_ra = 0.0, sum_ur = 0.0;
    for (const auto& st : ws.phaseC_rev_probe) {
        sum_ra += cosine_sim<D_OUT>(engine.predict(make_query(st)).first.y_pred_1, st.truth.y_true_1);
    }
    for (const auto& st : ws.phaseC_unflipped_probe) {
        sum_ur += cosine_sim<D_OUT>(engine.predict(make_query(st)).first.y_pred_1, st.truth.y_true_1);
    }

    // Phase C4: 200 Noise Distractors
    int nodes_pre_noise = static_cast<int>(engine.st.metrics.active_nodes);
    for (const auto& st : ws.phaseC_noise) {
        (void)engine.step(st.input);
    }
    int noise_bloat = static_cast<int>(engine.st.metrics.active_nodes) - nodes_pre_noise;
    for (int q = 0; q < 3; ++q) quiet_tick();

    double sum_pn = 0.0, sum_pr = 0.0;
    for (const auto& st : ws.phaseC_post_noise_probe) {
        sum_pn += cosine_sim<D_OUT>(engine.predict(make_query(st)).first.y_pred_1, st.truth.y_true_1);
    }
    for (const auto& st : ws.phaseC_rare_probe) {
        sum_pr += cosine_sim<D_OUT>(engine.predict(make_query(st)).first.y_pred_1, st.truth.y_true_1);
    }

    auto t1 = std::chrono::steady_clock::now();

    const ContinuumMetrics& cm = engine.st.metrics;
    bool all_ok = cm.finite_ok &&
                  std::isfinite(cond_cos) && std::isfinite(comp_ho_cos) &&
                  std::isfinite(sum_pn / static_cast<double>(ws.phaseC_post_noise_probe.size()));
    for (int i = 0; i < D_MOD; ++i) {
        if (!std::isfinite(engine.st.global_mod[i])) all_ok = false;
    }

    MorphoRunMetrics out{};
    out.cond_cos = cond_cos;
    out.ambig_bimodal_cos = sum_amb / static_cast<double>(ws.phaseA_probe_ambig.size());
    out.comp_ho_cos = comp_ho_cos;
    out.traj_h2_cos = sum_h2 / static_cast<double>(ws.phaseC_traj_probe.size());
    out.traj_mid_cos = sum_mid / static_cast<double>(ws.phaseC_traj_probe.size());
    out.traj_rev_cos = sum_rev / static_cast<double>(ws.phaseC_contradict_probe.size());
    out.rare_cos = sum_rc / static_cast<double>(ws.phaseC_rare_probe.size());
    out.rev_adapt_cos = sum_ra / static_cast<double>(ws.phaseC_rev_probe.size());
    out.unflip_cos = sum_ur / static_cast<double>(ws.phaseC_unflipped_probe.size());
    out.post_noise_cos = sum_pn / static_cast<double>(ws.phaseC_post_noise_probe.size());

    out.active_nodes = static_cast<double>(cm.active_nodes);
    out.splits = static_cast<double>(cm.splits);
    out.merges = static_cast<double>(cm.merges);
    out.dim_expansions = static_cast<double>(cm.dim_expansions);
    out.mean_local_dim = static_cast<double>(cm.mean_local_dim);
    out.interrupted = static_cast<double>(cm.interrupted_trajectories);
    out.reactivated = static_cast<double>(cm.reactivated_trajectories);
    out.converged = static_cast<double>(cm.converged_trajectories);
    out.retro_revisions = static_cast<double>(cm.retrospective_revisions);
    out.alt_branches = static_cast<double>(cm.alternative_branches);
    out.quiet_recomb = static_cast<double>(cm.quiet_recombinations);
    out.seg_msgs = static_cast<double>(cm.seg_messages_sent);
    out.organ_emits = static_cast<double>(cm.organ_emissions);
    out.organ_consults = static_cast<double>(cm.organ_consultations);
    out.effective_rank = static_cast<double>(cm.effective_rank);
    out.diversity_entropy = static_cast<double>(cm.diversity_entropy);
    out.finite_ok = all_ok ? 1.0 : 0.0;
    out.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out.comp_ho_before_quiet = comp_ho_before_quiet;
    out.comp_ho_quiet_gain = comp_ho_cos - comp_ho_before_quiet;
    out.ambig_p1_err = sum_pe / static_cast<double>(ws.phaseA_probe_ambig.size());
    out.ambig_unc_gap = (sum_ua / static_cast<double>(ws.phaseA_probe_ambig.size())) - mean_uc;
    out.rare_prio_vs_prob_sep = (rare_prio - seen_prio) - (rare_p1 - seen_p1);
    out.fam_delta_nodes = static_cast<double>(fam_delta);
    out.noise_node_bloat = static_cast<double>(noise_bloat);
    out.post_noise_rare_cos = sum_pr / static_cast<double>(ws.phaseC_rare_probe.size());
    out.active_edges = static_cast<double>(cm.active_edges);
    out.tentative_nodes = static_cast<double>(cm.tentative_nodes);
    out.dormant_nodes = static_cast<double>(cm.dormant_nodes);
    out.tombstone_nodes = static_cast<double>(cm.tombstone_nodes);
    out.slow_manifold_steps = static_cast<double>(engine.st.slow_manifold.step_count);
    out.slow_manifold_maturity = static_cast<double>(engine.st.slow_manifold.maturity);
    out.seg_msgs_delivered = static_cast<double>(cm.seg_messages_delivered);
    return out;
}

// ============================================================================
// Part 2: Real Cached DINOv2-ViT-S/14 Vision-Organ Stream Test ("SO19RVP1")
// ============================================================================
struct RealVisionPack {
    uint32_t n_classes = 0;
    uint32_t n_train = 0;
    uint32_t n_test = 0;
    uint32_t d_obs = 0;
    uint32_t d_raw = 0;
    float explained_var_ratio = 0.0f;
    std::vector<std::array<float, D_OBS>> pca_feats;

    const std::array<float, D_OBS>& get_train(uint32_t cls, uint32_t idx) const {
        return pca_feats[static_cast<size_t>(cls) * (n_train + n_test) + idx];
    }
    const std::array<float, D_OBS>& get_test(uint32_t cls, uint32_t idx) const {
        return pca_feats[static_cast<size_t>(cls) * (n_train + n_test) + n_train + idx];
    }
};

inline RealVisionPack load_real_vision_pack(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open real vision pack: " + path);
    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "SO19RVP1", 8) != 0) {
        throw std::runtime_error("Invalid SO19RVP1 magic header in " + path);
    }
    uint32_t ver = 0, reserved = 0;
    RealVisionPack pk{};
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_classes), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_train), 4);
    ifs.read(reinterpret_cast<char*>(&pk.n_test), 4);
    ifs.read(reinterpret_cast<char*>(&pk.d_obs), 4);
    ifs.read(reinterpret_cast<char*>(&pk.d_raw), 4);
    ifs.read(reinterpret_cast<char*>(&pk.explained_var_ratio), 4);
    ifs.read(reinterpret_cast<char*>(&reserved), 4);

    if (ver != 1 || pk.d_obs != static_cast<uint32_t>(D_OBS) || pk.n_classes < 16 ||
        pk.n_train < 20 || pk.n_test < 10) {
        throw std::runtime_error("Incompatible real vision pack geometry");
    }
    size_t total_imgs = static_cast<size_t>(pk.n_classes) * (pk.n_train + pk.n_test);
    pk.pca_feats.resize(total_imgs);
    ifs.read(reinterpret_cast<char*>(pk.pca_feats.data()),
             static_cast<std::streamsize>(total_imgs * sizeof(std::array<float, D_OBS>)));
    if (!ifs) throw std::runtime_error("Truncated PCA feature payload in " + path);
    return pk;
}

class RealOrganWorld {
public:
    static constexpr int N_SEEN = 8;
    static constexpr int N_COMP_NOVEL = 4;
    static constexpr int N_ENTITIES = 12;
    static constexpr int RARE_CLS = 12;
    static constexpr int NOISE_CLS_0 = 13;
    static constexpr int N_CTXS = 6;
    static constexpr int N_LATENT = 4;

    const RealVisionPack& pack;
    Rng rng;
    uint64_t tick = 0;
    bool reversal_active = false;
    int reversed_ctx = 1;

    std::array<std::array<float, D_OBS>, N_LATENT> P_lat{};
    std::array<std::array<float, N_LATENT>, N_ENTITIES> entity_factors{};
    std::array<std::array<float, D_CTX>, N_CTXS> ctx_vecs{};
    std::array<std::array<std::array<float, N_LATENT>, D_OUT>, N_CTXS> W_ctx{};
    std::array<std::array<float, D_OUT>, N_CTXS> b_ctx{};
    std::array<float, D_CTX> rare_ctx_cue{};
    std::array<float, D_OUT> rare_outcome{};

    RealOrganWorld(const RealVisionPack& pk, uint64_t seed) : pack(pk), rng(seed) {
        init_world();
    }

    void init_world() {
        for (int f = 0; f < N_LATENT; ++f) {
            for (int d = 0; d < D_OBS; ++d) P_lat[f][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < f; ++prev) {
                float pr = dot<D_OBS>(P_lat[f], P_lat[prev]);
                for (int d = 0; d < D_OBS; ++d) P_lat[f][d] -= pr * P_lat[prev][d];
            }
            normalize_inplace<D_OBS>(P_lat[f]);
        }
        for (int e = 0; e < N_ENTITIES; ++e) {
            std::array<float, D_OBS> mu{};
            for (uint32_t i = 0; i < pack.n_train; ++i) {
                const auto& ph = pack.get_train(static_cast<uint32_t>(e), i);
                for (int d = 0; d < D_OBS; ++d) mu[d] += ph[d];
            }
            normalize_inplace<D_OBS>(mu);
            for (int f = 0; f < N_LATENT; ++f) {
                entity_factors[e][f] = 2.0f * dot<D_OBS>(P_lat[f], mu);
            }
        }
        for (int c = 0; c < N_CTXS; ++c) {
            for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] = rng.normal(0.0f, 1.0f);
            for (int prev = 0; prev < c; ++prev) {
                float pr = dot<D_CTX>(ctx_vecs[c], ctx_vecs[prev]);
                for (int d = 0; d < D_CTX; ++d) ctx_vecs[c][d] -= pr * ctx_vecs[prev][d];
            }
            normalize_inplace<D_CTX>(ctx_vecs[c]);
        }
        for (int c = 0; c < N_CTXS; ++c) {
            for (int o = 0; o < D_OUT; ++o) {
                b_ctx[c][o] = 0.25f * rng.normal(0.0f, 1.0f);
                for (int f = 0; f < N_LATENT; ++f) W_ctx[c][o][f] = 0.90f * rng.normal(0.0f, 1.0f);
            }
        }
        for (int d = 0; d < D_CTX; ++d) {
            rare_ctx_cue[d] = 0.90f * ctx_vecs[0][d] + 0.43f * rng.normal(0.0f, 0.25f);
        }
        normalize_inplace<D_CTX>(rare_ctx_cue);
        auto ref_y = compute_outcome(0, 0, false);
        for (int o = 0; o < D_OUT; ++o) {
            rare_outcome[o] = -0.85f * ref_y[o] + 0.50f * rng.normal(0.0f, 1.0f);
        }
        normalize_inplace<D_OUT>(rare_outcome);
    }

    std::array<float, D_OUT> compute_outcome(int e, int c, bool apply_rev) const {
        std::array<float, D_OUT> y{};
        float sign = (apply_rev && reversal_active && c == reversed_ctx) ? -1.0f : 1.0f;
        for (int o = 0; o < D_OUT; ++o) {
            float acc = b_ctx[c][o];
            for (int f = 0; f < N_LATENT; ++f) acc += W_ctx[c][o][f] * entity_factors[e][f];
            y[o] = sign * std::tanh(acc);
        }
        normalize_inplace<D_OUT>(y);
        return y;
    }

    std::array<float, D_CTX> noisy_ctx(const std::array<float, D_CTX>& base, float sigma = 0.04f) {
        std::array<float, D_CTX> out{};
        for (int d = 0; d < D_CTX; ++d) out[d] = base[d] + rng.normal(0.0f, sigma);
        normalize_inplace<D_CTX>(out);
        return out;
    }

    WorldStep step_conditional(int e, int c, bool use_test_photo, int forced_photo_idx = -1,
                               TrialKind kind = TrialKind::CONDITIONAL_SEEN, bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(static_cast<uint32_t>(e), pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(static_cast<uint32_t>(e), pidx);
        }
        st.input.c_obs = noisy_ctx(ctx_vecs[c], 0.04f);
        st.input.has_consequence = !heldout;
        st.input.y_obs = compute_outcome(e, c, true);
        st.input.consequence_mag = heldout ? 0.0f : 1.0f;
        st.truth.kind = kind;
        st.truth.entity_id = e;
        st.truth.ctx_id = c;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = st.input.y_obs;
        st.truth.true_p_mode1 = 1.0f;
        return st;
    }

    WorldStep step_ambiguous(int e, bool use_test_photo, int forced_photo_idx = -1, bool deliver_outcome = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(static_cast<uint32_t>(e), pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(static_cast<uint32_t>(e), pidx);
        }
        st.input.c_obs.fill(0.0f);
        auto y0 = compute_outcome(e, 0, true);
        auto y1 = compute_outcome(e, 1, true);
        int chosen = rng.randint(0, 2);
        st.input.has_consequence = deliver_outcome;
        st.input.y_obs = (chosen == 0) ? y0 : y1;
        st.input.consequence_mag = deliver_outcome ? 1.0f : 0.0f;
        st.truth.kind = TrialKind::AMBIGUOUS_ABSENT_CTX;
        st.truth.entity_id = e;
        st.truth.ctx_id = -1;
        st.truth.is_bimodal = true;
        st.truth.y_true_1 = y0;
        st.truth.y_true_2 = y1;
        st.truth.true_p_mode1 = 0.5f;
        return st;
    }

    WorldStep step_rare_exception(bool use_test_photo, int forced_photo_idx = -1, bool heldout = false) {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t pidx = 0;
        if (use_test_photo) {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_test)));
            st.input.x_obs = pack.get_test(RARE_CLS, pidx);
        } else {
            pidx = (forced_photo_idx >= 0) ? static_cast<uint32_t>(forced_photo_idx)
                                           : static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
            st.input.x_obs = pack.get_train(RARE_CLS, pidx);
        }
        st.input.c_obs = noisy_ctx(rare_ctx_cue, 0.03f);
        st.input.has_consequence = !heldout;
        st.input.y_obs = rare_outcome;
        st.input.consequence_mag = heldout ? 0.0f : 4.0f;
        st.truth.kind = TrialKind::RARE_EXCEPTION;
        st.truth.entity_id = RARE_CLS;
        st.truth.ctx_id = 0;
        st.truth.is_rare = true;
        st.truth.is_heldout = heldout;
        st.truth.y_true_1 = rare_outcome;
        st.truth.true_p_mode1 = 0.03f;
        return st;
    }

    WorldStep step_noise_distractor() {
        WorldStep st{};
        st.tick = tick++;
        st.input.has_input = true;
        uint32_t cls = static_cast<uint32_t>(NOISE_CLS_0 + rng.randint(0, 3));
        uint32_t pidx = static_cast<uint32_t>(rng.randint(0, static_cast<int>(pack.n_train)));
        st.input.x_obs = pack.get_train(cls, pidx);
        for (int d = 0; d < D_CTX; ++d) st.input.c_obs[d] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_CTX>(st.input.c_obs);
        st.input.has_consequence = true;
        for (int o = 0; o < D_OUT; ++o) st.input.y_obs[o] = rng.normal(0.0f, 1.0f);
        normalize_inplace<D_OUT>(st.input.y_obs);
        st.input.consequence_mag = 0.5f;
        st.truth.kind = TrialKind::NOISE_DISTRACTOR;
        st.truth.y_true_1 = st.input.y_obs;
        return st;
    }
};

struct VisionRunMetrics {
    double seen_unseen_photo_cos = 0.0;
    double comp_ho_unseen_photo_cos = 0.0;
    double ambig_bimodal_cos = 0.0;
    double rare_photo_cos = 0.0;
    double rev_adapt_cos = 0.0;
    double unflip_cos = 0.0;
    double quiet_comp_before = 0.0;
    double quiet_comp_after = 0.0;
    double quiet_comp_gain = 0.0;
    double quiet_seen_gain = 0.0;
    double post_quiet_20_acq_cos = 0.0;
    double noise_bloat = 0.0;
    double post_noise_seen_cos = 0.0;
    double post_noise_rare_cos = 0.0;
    double active_nodes = 0.0;
    double quiet_recomb = 0.0;
    double finite_ok = 1.0;
    double wall_ms = 0.0;
};

inline VisionRunMetrics run_vision_arm_seed(const RealVisionPack& pack, AuditArm arm, uint64_t seed) {
    auto t0 = std::chrono::steady_clock::now();

    RealOrganWorld world(pack, seed);
    Rng sched(seed + 1000ULL);
    ContinuumEngine engine;
    engine.init(seed + 200ULL);
    configure_arm(engine, arm);

    // Phase A training stream (train photos only)
    std::vector<WorldStep> phaseA;
    {
        std::vector<std::tuple<int, int, int>> specs;
        for (int sw = 0; sw < 10; ++sw) {
            for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
                for (int c = 0; c < 4; ++c) {
                    int p = (sw * 2 + c) % static_cast<int>(pack.n_train);
                    specs.push_back({e, c, p});
                }
                specs.push_back({e, -1, (sw * 2) % static_cast<int>(pack.n_train)});
            }
            for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
                specs.push_back({e, 4 + (sw % 2), (sw + e) % static_cast<int>(pack.n_train)});
            }
            for (int e = RealOrganWorld::N_SEEN; e < RealOrganWorld::N_ENTITIES; ++e) {
                int c_nov = (sw % 2 == 0) ? 0 : 3;
                specs.push_back({e, c_nov, (sw + e) % static_cast<int>(pack.n_train)});
            }
        }
        for (int i = static_cast<int>(specs.size()) - 1; i > 0; --i) {
            int j = sched.randint(0, i + 1);
            std::swap(specs[i], specs[j]);
        }
        int rare_cnt = 0;
        for (size_t i = 0; i < specs.size(); ++i) {
            auto [e, c, p] = specs[i];
            if (c < 0) phaseA.push_back(world.step_ambiguous(e, false, p, true));
            else phaseA.push_back(world.step_conditional(e, c, false, p, TrialKind::CONDITIONAL_SEEN, false));
            if ((i + 1) % 33 == 0) {
                phaseA.push_back(world.step_rare_exception(false, rare_cnt % static_cast<int>(pack.n_train), false));
                ++rare_cnt;
            }
        }
    }

    for (const auto& st : phaseA) {
        (void)engine.step(st.input);
    }

    auto eval_seen_unseen = [&](ContinuumEngine& eng) -> double {
        double sum = 0.0;
        int cnt = 0;
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true);
                    auto pr = eng.predict(make_query(st)).first;
                    sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                    ++cnt;
                }
            }
        }
        return sum / static_cast<double>(cnt);
    };

    auto eval_comp_ho_unseen = [&](ContinuumEngine& eng) -> double {
        double sum = 0.0;
        int cnt = 0;
        for (int e = RealOrganWorld::N_SEEN; e < RealOrganWorld::N_ENTITIES; ++e) {
            for (int c : {2, 4, 5}) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::COMP_HELDOUT, true);
                    auto pr = eng.predict(make_query(st)).first;
                    sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                    ++cnt;
                }
            }
        }
        return sum / static_cast<double>(cnt);
    };

    VisionRunMetrics vm{};
    vm.seen_unseen_photo_cos = eval_seen_unseen(engine);
    vm.comp_ho_unseen_photo_cos = eval_comp_ho_unseen(engine);

    {
        double amb_sum = 0.0;
        int amb_cnt = 0;
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (uint32_t p = 0; p < pack.n_test; ++p) {
                auto st = world.step_ambiguous(e, true, static_cast<int>(p), false);
                auto pr = engine.predict(make_query(st)).first;
                amb_sum += bimodal_best_cos(pr, st.truth);
                ++amb_cnt;
            }
        }
        vm.ambig_bimodal_cos = amb_sum / static_cast<double>(amb_cnt);
    }

    {
        double rsum = 0.0;
        for (uint32_t p = 0; p < pack.n_test; ++p) {
            auto st = world.step_rare_exception(true, static_cast<int>(p), true);
            auto pr = engine.predict(make_query(st)).first;
            rsum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        }
        vm.rare_photo_cos = rsum / static_cast<double>(pack.n_test);
    }

    // Phase B: Context-Specific Temporal Reversal on ctx=1 (train photos only)
    world.reversal_active = true;
    for (int sw = 0; sw < 6; ++sw) {
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                int p = (sw * 3 + c) % static_cast<int>(pack.n_train);
                auto st = world.step_conditional(
                    e, c, false, p,
                    (c == world.reversed_ctx) ? TrialKind::REVERSAL_ACTIVE : TrialKind::REVERSAL_UNFLIPPED,
                    false);
                (void)engine.step(st.input);
            }
        }
    }
    {
        double rev_sum = 0.0, uf_sum = 0.0;
        int rev_c = 0, uf_c = 0;
        for (int e = 0; e < RealOrganWorld::N_SEEN; ++e) {
            for (int c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < pack.n_test; ++p) {
                    auto st = world.step_conditional(e, c, true, static_cast<int>(p), TrialKind::CONDITIONAL_SEEN, true);
                    auto pr = engine.predict(make_query(st)).first;
                    double cs = cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                    if (c == world.reversed_ctx) { rev_sum += cs; ++rev_c; }
                    else { uf_sum += cs; ++uf_c; }
                }
            }
        }
        vm.rev_adapt_cos = rev_sum / static_cast<double>(rev_c);
        vm.unflip_cos = uf_sum / static_cast<double>(uf_c);
    }

    // Fork pre-noise checkpoint for 250-tick Quiet Consolidation check
    {
        ContinuumEngine qfork = engine;
        double seen_before = eval_seen_unseen(qfork);
        double comp_before = eval_comp_ho_unseen(qfork);
        AgentInput qi{};
        qi.has_input = false;
        qi.has_consequence = false;
        for (int q = 0; q < 250; ++q) {
            (void)qfork.step(qi);
        }
        double seen_after = eval_seen_unseen(qfork);
        double comp_after = eval_comp_ho_unseen(qfork);

        double acq_sum = 0.0;
        for (int t = 0; t < 20; ++t) {
            int e = RealOrganWorld::N_SEEN + (t % RealOrganWorld::N_COMP_NOVEL);
            int c_list[3] = {2, 4, 5};
            int c = c_list[(t / 4) % 3];
            int p = (t / 4) % static_cast<int>(pack.n_test);
            auto st = world.step_conditional(e, c, true, p, TrialKind::COMP_HELDOUT, false);
            auto pr = qfork.step(st.input);
            acq_sum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        }

        vm.quiet_comp_before = comp_before;
        vm.quiet_comp_after = comp_after;
        vm.quiet_comp_gain = comp_after - comp_before;
        vm.quiet_seen_gain = seen_after - seen_before;
        vm.post_quiet_20_acq_cos = acq_sum / 20.0;
        vm.quiet_recomb = static_cast<double>(qfork.st.metrics.quiet_recombinations);
    }

    // Phase C: 200 Real-Photo Irreducible Noise Distractors
    int nodes_before = static_cast<int>(engine.st.metrics.active_nodes);
    for (int k = 0; k < 200; ++k) {
        auto st = world.step_noise_distractor();
        (void)engine.step(st.input);
    }
    vm.noise_bloat = static_cast<double>(static_cast<int>(engine.st.metrics.active_nodes) - nodes_before);
    vm.post_noise_seen_cos = eval_seen_unseen(engine);
    {
        double rsum = 0.0;
        for (uint32_t p = 0; p < pack.n_test; ++p) {
            auto st = world.step_rare_exception(true, static_cast<int>(p), true);
            auto pr = engine.predict(make_query(st)).first;
            rsum += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        }
        vm.post_noise_rare_cos = rsum / static_cast<double>(pack.n_test);
    }

    auto t1 = std::chrono::steady_clock::now();
    vm.active_nodes = static_cast<double>(engine.st.metrics.active_nodes);
    vm.finite_ok = (engine.st.metrics.finite_ok &&
                    std::isfinite(vm.seen_unseen_photo_cos) &&
                    std::isfinite(vm.comp_ho_unseen_photo_cos) &&
                    std::isfinite(vm.post_noise_seen_cos)) ? 1.0 : 0.0;
    vm.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return vm;
}

// ============================================================================
// Mean & Sample SD Helpers
// ============================================================================
struct StatPair {
    double mean = 0.0;
    double sd = 0.0;
};

template <typename T, typename Getter>
inline StatPair calc_stat(const std::vector<T>& v, Getter fn) {
    if (v.empty()) return {};
    double sum = 0.0;
    for (const auto& item : v) sum += fn(item);
    double m = sum / static_cast<double>(v.size());
    if (v.size() < 2) return {m, 0.0};
    double sq = 0.0;
    for (const auto& item : v) {
        double d = fn(item) - m;
        sq += d * d;
    }
    return {m, std::sqrt(sq / static_cast<double>(v.size() - 1))};
}

} // namespace so19::audit

int main(int argc, char** argv) {
    using namespace so19::audit;

    std::string pack_path = "/tmp/so19_real_vision_organ_pack.bin";
    std::string out_json = "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so19_continuum_causal_audit.json";

    for (int i = 1; i + 1 < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pack") pack_path = argv[++i];
        else if (arg == "--out") out_json = argv[++i];
    }

    const std::vector<AuditArm> arms = {
        AuditArm::FULL_CONTINUUM,
        AuditArm::NO_SPATIAL_ATTN,
        AuditArm::NO_RETROSPECTIVE,
        AuditArm::NO_MORPHOGENESIS,
        AuditArm::NO_QUIET_ENDOGENOUS,
        AuditArm::ZERO_MODULATION,
        AuditArm::FIXED_HOMOG_LAWS,
        AuditArm::NO_ORGANS
    };

    const std::vector<uint64_t> morpho_seeds = {
        130901ULL, 130902ULL, 130903ULL, 130904ULL,
        130905ULL, 130906ULL, 130907ULL, 130908ULL
    };

    std::printf("=== ContinuumCore Causal Interaction & Capability Audit Suite ===\n");
    std::printf("Part 1: 8-Arm Surgical Causal Ablation Matrix on MorphoWorld Stages 1-3 (n=%zu seeds: 130901..130908)\n",
                morpho_seeds.size());

    std::vector<MorphoWorldStream> streams;
    streams.reserve(morpho_seeds.size());
    for (uint64_t s : morpho_seeds) {
        streams.push_back(generate_morpho_stream(s));
    }

    std::vector<std::vector<MorphoRunMetrics>> morpho_results(arms.size());
    for (size_t a = 0; a < arms.size(); ++a) {
        morpho_results[a].reserve(morpho_seeds.size());
        for (size_t si = 0; si < morpho_seeds.size(); ++si) {
            morpho_results[a].push_back(run_morpho_arm_seed(arms[a], morpho_seeds[si], streams[si]));
        }
    }

    std::printf("\n%-20s |  cond  ambig cmpHO trjH2 trjMd trjRv  rare revAd unflp pstNs | nodes spl mrg dEx lDim | int rea cnv ret alt qRc segM | emt cns | rk   ent  fin | ms\n",
                "Arm");
    std::printf("%s\n", std::string(158, '-').c_str());

    for (size_t a = 0; a < arms.size(); ++a) {
        const auto& v = morpho_results[a];
        auto m = [&](auto fn) { return calc_stat(v, fn).mean; };
        std::printf("%-20s | %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f | %5.1f %3.0f %3.0f %3.0f %4.2f | %3.0f %3.0f %3.0f %3.0f %3.0f %3.0f %4.0f | %3.0f %3.0f | %4.2f %4.2f %3.0f | %5.1f\n",
                    arm_name(arms[a]),
                    m([](const auto& r){ return r.cond_cos; }),
                    m([](const auto& r){ return r.ambig_bimodal_cos; }),
                    m([](const auto& r){ return r.comp_ho_cos; }),
                    m([](const auto& r){ return r.traj_h2_cos; }),
                    m([](const auto& r){ return r.traj_mid_cos; }),
                    m([](const auto& r){ return r.traj_rev_cos; }),
                    m([](const auto& r){ return r.rare_cos; }),
                    m([](const auto& r){ return r.rev_adapt_cos; }),
                    m([](const auto& r){ return r.unflip_cos; }),
                    m([](const auto& r){ return r.post_noise_cos; }),
                    m([](const auto& r){ return r.active_nodes; }),
                    m([](const auto& r){ return r.splits; }),
                    m([](const auto& r){ return r.merges; }),
                    m([](const auto& r){ return r.dim_expansions; }),
                    m([](const auto& r){ return r.mean_local_dim; }),
                    m([](const auto& r){ return r.interrupted; }),
                    m([](const auto& r){ return r.reactivated; }),
                    m([](const auto& r){ return r.converged; }),
                    m([](const auto& r){ return r.retro_revisions; }),
                    m([](const auto& r){ return r.alt_branches; }),
                    m([](const auto& r){ return r.quiet_recomb; }),
                    m([](const auto& r){ return r.seg_msgs; }),
                    m([](const auto& r){ return r.organ_emits; }),
                    m([](const auto& r){ return r.organ_consults; }),
                    m([](const auto& r){ return r.effective_rank; }),
                    m([](const auto& r){ return r.diversity_entropy; }),
                    m([](const auto& r){ return r.finite_ok; }),
                    m([](const auto& r){ return r.wall_ms; }));
    }

    // Part 2: Real Cached DINOv2-ViT-S/14 Vision-Organ Stream Test
    bool has_vision_pack = std::filesystem::exists(pack_path);
    RealVisionPack vpack{};
    const std::vector<AuditArm> vision_arms = {AuditArm::FULL_CONTINUUM, AuditArm::NO_QUIET_ENDOGENOUS};
    const std::vector<uint64_t> vision_seeds = {130911ULL, 130912ULL, 130913ULL, 130914ULL};
    std::vector<std::vector<VisionRunMetrics>> vision_results(vision_arms.size());

    if (has_vision_pack) {
        vpack = load_real_vision_pack(pack_path);
        std::printf("\nPart 2: Real DINOv2-ViT-S/14 Vision-Organ Stream Test (%s: classes=%u train=%u test=%u d_obs=%u var=%.3f, n=%zu seeds: 130911..130914)\n",
                    pack_path.c_str(), vpack.n_classes, vpack.n_train, vpack.n_test, vpack.d_obs, vpack.explained_var_ratio, vision_seeds.size());

        for (size_t a = 0; a < vision_arms.size(); ++a) {
            vision_results[a].reserve(vision_seeds.size());
            for (uint64_t s : vision_seeds) {
                vision_results[a].push_back(run_vision_arm_seed(vpack, vision_arms[a], s));
            }
        }

        std::printf("\n%-20s | seenU  cmpHO  ambig  rareU  revAd  unflp | qCmpB  qCmpA  qCmpGn qSnGn  pst20 | bloat  pstSn  pstRr  nodes  qRc  fin | ms\n",
                    "VisionArm");
        std::printf("%s\n", std::string(136, '-').c_str());
        for (size_t a = 0; a < vision_arms.size(); ++a) {
            const auto& v = vision_results[a];
            auto m = [&](auto fn) { return calc_stat(v, fn).mean; };
            std::printf("%-20s | %.3f  %.3f  %.3f  %.3f  %.3f  %.3f | %.3f  %.3f %+6.3f %+6.3f %.3f | %+5.1f  %.3f  %.3f  %5.1f %4.0f  %.0f | %6.1f\n",
                        arm_name(vision_arms[a]),
                        m([](const auto& r){ return r.seen_unseen_photo_cos; }),
                        m([](const auto& r){ return r.comp_ho_unseen_photo_cos; }),
                        m([](const auto& r){ return r.ambig_bimodal_cos; }),
                        m([](const auto& r){ return r.rare_photo_cos; }),
                        m([](const auto& r){ return r.rev_adapt_cos; }),
                        m([](const auto& r){ return r.unflip_cos; }),
                        m([](const auto& r){ return r.quiet_comp_before; }),
                        m([](const auto& r){ return r.quiet_comp_after; }),
                        m([](const auto& r){ return r.quiet_comp_gain; }),
                        m([](const auto& r){ return r.quiet_seen_gain; }),
                        m([](const auto& r){ return r.post_quiet_20_acq_cos; }),
                        m([](const auto& r){ return r.noise_bloat; }),
                        m([](const auto& r){ return r.post_noise_seen_cos; }),
                        m([](const auto& r){ return r.post_noise_rare_cos; }),
                        m([](const auto& r){ return r.active_nodes; }),
                        m([](const auto& r){ return r.quiet_recomb; }),
                        m([](const auto& r){ return r.finite_ok; }),
                        m([](const auto& r){ return r.wall_ms; }));
        }
    } else {
        std::printf("\nPart 2: Skipped (%s not found)\n", pack_path.c_str());
    }

    // Write compact JSON output
    {
        std::filesystem::path outp(out_json);
        if (outp.has_parent_path()) std::filesystem::create_directories(outp.parent_path());
        std::ofstream jf(outp);
        if (!jf) throw std::runtime_error("Cannot open output JSON: " + out_json);

        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"suite\": \"so19_continuum_causal_audit\",\n";
        jf << "  \"morpho_seeds\": [130901, 130902, 130903, 130904, 130905, 130906, 130907, 130908],\n";
        jf << "  \"morpho_arms\": {\n";

        for (size_t a = 0; a < arms.size(); ++a) {
            const auto& v = morpho_results[a];
            auto emit = [&](const char* key, auto fn, bool comma = true) {
                StatPair st = calc_stat(v, fn);
                jf << "      \"" << key << "\": {\"mean\": " << st.mean << ", \"sd\": " << st.sd << "}"
                   << (comma ? "," : "") << "\n";
            };
            bool all_fin = std::all_of(v.begin(), v.end(), [](const auto& r){ return r.finite_ok > 0.5; });

            jf << "    \"" << arm_name(arms[a]) << "\": {\n";
            emit("cond_cos", [](const auto& r){ return r.cond_cos; });
            emit("ambig_bimodal_cos", [](const auto& r){ return r.ambig_bimodal_cos; });
            emit("comp_ho_cos", [](const auto& r){ return r.comp_ho_cos; });
            emit("traj_h2_cos", [](const auto& r){ return r.traj_h2_cos; });
            emit("traj_mid_cos", [](const auto& r){ return r.traj_mid_cos; });
            emit("traj_rev_cos", [](const auto& r){ return r.traj_rev_cos; });
            emit("rare_cos", [](const auto& r){ return r.rare_cos; });
            emit("rev_adapt_cos", [](const auto& r){ return r.rev_adapt_cos; });
            emit("unflip_cos", [](const auto& r){ return r.unflip_cos; });
            emit("post_noise_cos", [](const auto& r){ return r.post_noise_cos; });
            emit("active_nodes", [](const auto& r){ return r.active_nodes; });
            emit("splits", [](const auto& r){ return r.splits; });
            emit("merges", [](const auto& r){ return r.merges; });
            emit("dim_expansions", [](const auto& r){ return r.dim_expansions; });
            emit("mean_local_dim", [](const auto& r){ return r.mean_local_dim; });
            emit("interrupted", [](const auto& r){ return r.interrupted; });
            emit("reactivated", [](const auto& r){ return r.reactivated; });
            emit("converged", [](const auto& r){ return r.converged; });
            emit("retro_revisions", [](const auto& r){ return r.retro_revisions; });
            emit("alt_branches", [](const auto& r){ return r.alt_branches; });
            emit("quiet_recomb", [](const auto& r){ return r.quiet_recomb; });
            emit("seg_msgs", [](const auto& r){ return r.seg_msgs; });
            emit("organ_emits", [](const auto& r){ return r.organ_emits; });
            emit("organ_consults", [](const auto& r){ return r.organ_consults; });
            emit("effective_rank", [](const auto& r){ return r.effective_rank; });
            emit("diversity_entropy", [](const auto& r){ return r.diversity_entropy; });
            emit("finite_ok", [](const auto& r){ return r.finite_ok; });
            jf << "      \"all_seeds_finite\": " << (all_fin ? "true" : "false") << ",\n";
            emit("wall_ms", [](const auto& r){ return r.wall_ms; });
            jf << "      \"diagnostics\": {\n";
            emit("comp_ho_before_quiet", [](const auto& r){ return r.comp_ho_before_quiet; });
            emit("comp_ho_quiet_gain", [](const auto& r){ return r.comp_ho_quiet_gain; });
            emit("ambig_p1_err", [](const auto& r){ return r.ambig_p1_err; });
            emit("ambig_unc_gap", [](const auto& r){ return r.ambig_unc_gap; });
            emit("rare_prio_vs_prob_sep", [](const auto& r){ return r.rare_prio_vs_prob_sep; });
            emit("fam_delta_nodes", [](const auto& r){ return r.fam_delta_nodes; });
            emit("noise_node_bloat", [](const auto& r){ return r.noise_node_bloat; });
            emit("post_noise_rare_cos", [](const auto& r){ return r.post_noise_rare_cos; });
            emit("active_edges", [](const auto& r){ return r.active_edges; });
            emit("tentative_nodes", [](const auto& r){ return r.tentative_nodes; });
            emit("dormant_nodes", [](const auto& r){ return r.dormant_nodes; });
            emit("tombstone_nodes", [](const auto& r){ return r.tombstone_nodes; });
            emit("slow_manifold_steps", [](const auto& r){ return r.slow_manifold_steps; });
            emit("slow_manifold_maturity", [](const auto& r){ return r.slow_manifold_maturity; });
            emit("seg_msgs_delivered", [](const auto& r){ return r.seg_msgs_delivered; }, false);
            jf << "      }\n";
            jf << "    }" << (a + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "  },\n";

        jf << "  \"vision_test\": {\n";
        jf << "    \"pack_present\": " << (has_vision_pack ? "true" : "false") << ",\n";
        jf << "    \"pack_path\": \"" << pack_path << "\",\n";
        jf << "    \"seeds\": [130911, 130912, 130913, 130914]";
        if (has_vision_pack) {
            jf << ",\n";
            jf << "    \"pack_meta\": {\"n_classes\": " << vpack.n_classes
               << ", \"n_train\": " << vpack.n_train
               << ", \"n_test\": " << vpack.n_test
               << ", \"d_obs\": " << vpack.d_obs
               << ", \"d_raw\": " << vpack.d_raw
               << ", \"explained_var_ratio\": " << vpack.explained_var_ratio << "},\n";
            jf << "    \"arms\": {\n";
            for (size_t a = 0; a < vision_arms.size(); ++a) {
                const auto& v = vision_results[a];
                auto emit = [&](const char* key, auto fn, bool comma = true) {
                    StatPair st = calc_stat(v, fn);
                    jf << "        \"" << key << "\": {\"mean\": " << st.mean << ", \"sd\": " << st.sd << "}"
                       << (comma ? "," : "") << "\n";
                };
                bool all_fin = std::all_of(v.begin(), v.end(), [](const auto& r){ return r.finite_ok > 0.5; });
                jf << "      \"" << arm_name(vision_arms[a]) << "\": {\n";
                emit("seen_unseen_photo_cos", [](const auto& r){ return r.seen_unseen_photo_cos; });
                emit("comp_ho_unseen_photo_cos", [](const auto& r){ return r.comp_ho_unseen_photo_cos; });
                emit("ambig_bimodal_cos", [](const auto& r){ return r.ambig_bimodal_cos; });
                emit("rare_photo_cos", [](const auto& r){ return r.rare_photo_cos; });
                emit("rev_adapt_cos", [](const auto& r){ return r.rev_adapt_cos; });
                emit("unflip_cos", [](const auto& r){ return r.unflip_cos; });
                emit("quiet_comp_before", [](const auto& r){ return r.quiet_comp_before; });
                emit("quiet_comp_after", [](const auto& r){ return r.quiet_comp_after; });
                emit("quiet_comp_gain", [](const auto& r){ return r.quiet_comp_gain; });
                emit("quiet_seen_gain", [](const auto& r){ return r.quiet_seen_gain; });
                emit("post_quiet_20_acq_cos", [](const auto& r){ return r.post_quiet_20_acq_cos; });
                emit("noise_bloat", [](const auto& r){ return r.noise_bloat; });
                emit("post_noise_seen_cos", [](const auto& r){ return r.post_noise_seen_cos; });
                emit("post_noise_rare_cos", [](const auto& r){ return r.post_noise_rare_cos; });
                emit("active_nodes", [](const auto& r){ return r.active_nodes; });
                emit("quiet_recomb", [](const auto& r){ return r.quiet_recomb; });
                emit("finite_ok", [](const auto& r){ return r.finite_ok; });
                jf << "        \"all_seeds_finite\": " << (all_fin ? "true" : "false") << ",\n";
                emit("wall_ms", [](const auto& r){ return r.wall_ms; }, false);
                jf << "      }" << (a + 1 < vision_arms.size() ? "," : "") << "\n";
            }
            jf << "    }\n";
        } else {
            jf << "\n";
        }
        jf << "  }\n";
        jf << "}\n";
        std::printf("\nSaved audit JSON: %s\n", out_json.c_str());
    }

    return 0;
}
