// SynapticContinuum V4 (Gen-2) — Experiment E1: Real 256D EG2 Zero-Leak Evaluation Harness.
// Evaluates 12 arms across n=8 seeds (20261223..20261230) on real EG2 embeddings from
// v4_world_dev_c02_eg2.bin + configs/v4_world_dev_c02_items.json:
//   train_dev -> holdout_relation, holdout_scope, holdout_time, holdout_suffix_swap (38 pairs).
// Also measures held-out epistemic revision sensitivity (CONTRADICT vs CORROBORATE vs ablated).
// Strictly zero edits to runtime/common/backend files.

#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../learning/learner_ridge.hpp"
#include "../runtime/context_builder.hpp"
#include "../runtime/relation_store.hpp"
#include "../world_organs/dev_world_c02.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t kNumSeeds = 8u;
constexpr uint64_t kSeedBase = 20261223ULL;

enum ArmId : int {
    ARM_NO_MOTION = 0,
    ARM_NN_ORDERED,
    ARM_P0_SECANT,
    ARM_P1_UNSAFE,
    ARM_P1_SCOPE_SAFE,
    ARM_P2A_FULL,
    ARM_P2B_FULL,
    ARM_P2B_ABL_REL,
    ARM_P2B_ABL_EPI,
    ARM_P2B_ABL_SCOPE,
    ARM_P2B_ABL_TIME,
    ARM_P2B_ABL_HIST,
    ARM_P2B_ALIGNED,
    ARM_P2B_ALIGNED_ABL_EPI,
    ARM_P2B_ALIGNED_ABL_SCOPE,
    ARM_COUNT
};

const char* kArmNames[ARM_COUNT] = {
    "NO_MOTION",
    "NEAREST_ORDERED_WINDOW",
    "P0_SECANT",
    "P1_UNSAFE",
    "P1_SCOPE_SAFE",
    "P2a_FULL",
    "P2b_FULL",
    "P2b_ABL_REL",
    "P2b_ABL_EPI",
    "P2b_ABL_SCOPE",
    "P2b_ABL_TIME",
    "P2b_ABL_HIST",
    "P2b_ALIGNED",
    "P2b_ALIGNED_ABL_EPI",
    "P2b_ALIGNED_ABL_SCOPE"
};

float cos_err(const float a[V4_DIM], const float b[V4_DIM]) {
    double na = 0.0, nb = 0.0, dot = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double x = a[i];
        const double y = b[i];
        na += x * x;
        nb += y * y;
        dot += x * y;
    }
    const double den = std::sqrt(na * nb);
    if (den <= 1e-12) return 1.0f;
    return v4_clamp(static_cast<float>(1.0 - dot / den), 0.0f, 2.0f);
}

float vec_l2(const float a[V4_DIM], const float b[V4_DIM]) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return static_cast<float>(std::sqrt(s));
}

int split_bucket(const std::string& sp) {
    if (sp == "holdout_relation")    return 0;
    if (sp == "holdout_scope")       return 1;
    if (sp == "holdout_time")        return 2;
    if (sp == "holdout_suffix_swap") return 3;
    return -1;
}

const char* kSplitNames[4] = {
    "holdout_relation",
    "holdout_scope",
    "holdout_time",
    "holdout_suffix_swap"
};

int family_bucket(const std::string& fam) {
    if (fam.size() >= 2 && fam[0] == 'F' && fam[1] >= '1' && fam[1] <= '5') {
        return fam[1] - '1';
    }
    return -1;
}

struct EpStep {
    C02ObservationPacket pkt;
    C02ScientistTruth    truth;
};

struct TransitionCase {
    std::string split;
    std::string family;
    std::string episode_id;
    uint32_t    group_key = 0;
    bool        has_prev  = false;
    float       z_prev[V4_DIM]{};
    float       z_head[V4_DIM]{};
    float       z_target[V4_DIM]{};
    float       recent_dt_ms = 1000.0f;
    float       horizon_ms   = 1000.0f;
    EpStep      anchor;
    EpStep      prev_step;
    bool        is_suffix_swap = false;
    std::string pair_id;
    float       z_wrong[V4_DIM]{};
    // History pool (strictly <= anchor step in same episode, zero future leakage!)
    std::vector<EpStep> history_steps;
};

struct StatAccum {
    double sum = 0.0;
    uint64_t n = 0;
    void add(double v) { sum += v; ++n; }
    double mean() const { return n ? (sum / static_cast<double>(n)) : 0.0; }
};

struct SeedMetrics {
    StatAccum overall[ARM_COUNT];
    StatAccum by_split[ARM_COUNT][4];
    StatAccum by_family[ARM_COUNT][5];
    // Suffix-swap pair diagnostics
    StatAccum ss_true_err[ARM_COUNT];
    StatAccum ss_wrong_err[ARM_COUNT];
    StatAccum ss_margin[ARM_COUNT];
    StatAccum ss_acc[ARM_COUNT];
    // Epistemic revision sensitivity on held-out pairs
    double epi_shift_full    = 0.0;
    double epi_shift_abl_epi = 0.0;
    double epi_err_clean     = 0.0;
    double epi_err_contra    = 0.0;
    double epi_err_corrob    = 0.0;
    uint64_t epi_n           = 0;
    // P1 scope-safe rejection counts
    uint64_t p1_rejected_count = 0;
    uint64_t p1_total_eval     = 0;
};

ContextBuilderConfig arm_cb_cfg(ArmId arm) {
    ContextBuilderConfig cfg{};
    cfg.law = ContextLaw::C2_DIVERSE;
    cfg.shortlist_cap = 16u;
    switch (arm) {
        case ARM_P2B_ABL_REL:   cfg.ablate_relations       = true; break;
        case ARM_P2B_ABL_EPI:
        case ARM_P2B_ALIGNED_ABL_EPI:   cfg.ablate_epistemic = true; break;
        case ARM_P2B_ABL_SCOPE:
        case ARM_P2B_ALIGNED_ABL_SCOPE: cfg.ablate_scope     = true; break;
        case ARM_P2B_ABL_TIME:  cfg.ablate_multiscale_time = true; break;
        case ARM_P2B_ABL_HIST:  cfg.ablate_history         = true; break;
        default: break;
    }
    return cfg;
}

void build_case_features(const TransitionCase& tc,
                         const ContextBuilderConfig& cfg,
                         const GeometryProfile& geom,
                         const ScopeStore& scopes,
                         const RelationStore& rels,
                         const EpistemicRevisionStore& revs,
                         ContextBuildOutput& out,
                         float f1_out[V4_F1_BASE_DIM]) {
    ContextBuilder cb(cfg);
    ContextBuildInput in{};
    in.frontier.traj_id        = tc.anchor.pkt.traj_id;
    in.frontier.head_act_id    = tc.anchor.pkt.act_id;
    in.frontier.scope_id       = tc.anchor.pkt.scope.scope_id;
    in.frontier.scope_kind     = static_cast<uint8_t>(tc.anchor.pkt.scope.kind);
    in.frontier.time_domain_id = tc.anchor.pkt.rep_time.time_domain_id ? tc.anchor.pkt.rep_time.time_domain_id : 1u;
    in.frontier_scope_id       = tc.anchor.pkt.scope.scope_id;
    in.frontier_time_domain_id = in.frontier.time_domain_id;
    in.horizon_time_domain_id  = in.frontier_time_domain_id;
    in.horizon_ms              = tc.horizon_ms;
    in.horizon_known           = 1u;
    in.now_ms                  = tc.anchor.pkt.sim_time_ms;
    in.head_release_seq        = tc.anchor.pkt.public_release_seq;
    in.scope_view              = scopes.snapshot();
    in.rel_view                = rels.snapshot();
    in.interp_view             = revs.snapshot();
    std::memcpy(in.z_head, tc.z_head, sizeof(in.z_head));
    if (tc.has_prev && !cfg.ablate_history) {
        in.has_prev = 1u;
        std::memcpy(in.z_prev, tc.z_prev, sizeof(in.z_prev));
    }

    // Populate strictly causal prior history candidates (<= anchor step!)
    if (!cfg.ablate_history) {
        for (size_t i = 0; i < tc.history_steps.size(); ++i) {
            const auto& hs = tc.history_steps[i];
            CandidateWindow cw{};
            cw.anchor_act_id      = hs.pkt.act_id;
            cw.window_id          = WindowId{hs.pkt.act_id.id.ns_epoch, hs.pkt.act_id.id.local_seq};
            cw.group_id           = hs.pkt.group_id;
            cw.role               = hs.pkt.role;
            cw.route              = (i + 1u == tc.history_steps.size()) ? DiscoveryRoute::OWN : DiscoveryRoute::OLDER_ANCHOR;
            cw.public_release_seq = hs.pkt.public_release_seq;
            cw.scope_id           = hs.pkt.scope.scope_id;
            cw.scope_kind         = static_cast<uint8_t>(hs.pkt.scope.kind);
            cw.time_domain_id     = hs.pkt.rep_time.time_domain_id ? hs.pkt.rep_time.time_domain_id : 1u;
            cw.time_known         = hs.pkt.rep_time.rep_time_known;
            if (tc.anchor.pkt.rep_time.rep_time_known && hs.pkt.rep_time.rep_time_known &&
                in.frontier_time_domain_id == cw.time_domain_id) {
                cw.rel_time_ms = hs.pkt.rep_time.rep_time_ms - tc.anchor.pkt.rep_time.rep_time_ms;
            } else {
                cw.rel_time_ms = static_cast<int64_t>(hs.pkt.sim_time_ms) - static_cast<int64_t>(tc.anchor.pkt.sim_time_ms);
            }
            if (hs.pkt.has_relation) cw.relation_role_match = 1u;
            std::memcpy(cw.z_anchor, hs.pkt.z256, sizeof(cw.z_anchor));
            in.pool.push_back(cw);
        }
    }

    // Build slot_vecs map keyed by ActId for exact F2 computation
    std::unordered_map<uint64_t, const float*> vec_map;
    vec_map[hash_logical_id(tc.anchor.pkt.act_id.id)] = tc.z_head;
    for (const auto& hs : tc.history_steps) {
        vec_map[hash_logical_id(hs.pkt.act_id.id)] = hs.pkt.z256;
    }

    // Build lookup list so RELATION_REF / REVISION_TARGET resolve real vectors
    std::vector<CandidateWindow> retained;
    retained.reserve(tc.history_steps.size() + 1u);
    for (const auto& hs : tc.history_steps) {
        CandidateWindow cw{};
        cw.anchor_act_id      = hs.pkt.act_id;
        cw.window_id          = WindowId{hs.pkt.act_id.id.ns_epoch, hs.pkt.act_id.id.local_seq};
        cw.role               = hs.pkt.role;
        cw.scope_id           = hs.pkt.scope.scope_id;
        cw.scope_kind         = static_cast<uint8_t>(hs.pkt.scope.kind);
        cw.time_domain_id     = hs.pkt.rep_time.time_domain_id ? hs.pkt.rep_time.time_domain_id : 1u;
        cw.time_known         = hs.pkt.rep_time.rep_time_known;
        cw.rel_time_ms        = (tc.anchor.pkt.rep_time.rep_time_known && hs.pkt.rep_time.rep_time_known &&
                                 in.frontier_time_domain_id == cw.time_domain_id)
                                    ? (hs.pkt.rep_time.rep_time_ms - tc.anchor.pkt.rep_time.rep_time_ms)
                                    : (static_cast<int64_t>(hs.pkt.sim_time_ms) - static_cast<int64_t>(tc.anchor.pkt.sim_time_ms));
        std::memcpy(cw.z_anchor, hs.pkt.z256, sizeof(cw.z_anchor));
        retained.push_back(cw);
    }

    out = cb.build(in, nullptr, nullptr, nullptr, &retained);

    float slot_vecs[V4_F1_SLOTS][V4_DIM]{};
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (!out.item.slots[s].present) continue;
        auto it = vec_map.find(hash_logical_id(out.item.slots[s].act_id.id));
        if (it != vec_map.end()) {
            std::memcpy(slot_vecs[s], it->second, sizeof(slot_vecs[s]));
        } else {
            std::memcpy(slot_vecs[s], tc.z_head, sizeof(slot_vecs[s]));
        }
    }
    ModulationSnapshot mod{};
    v4_compute_f1_base(slot_vecs, out.item.slots, geom.proj32_mat,
                       geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       mod, in.horizon_ms, in.horizon_known != 0, f1_out,
                       out.item.rel_summary, out.item.route_density,
                       out.item.horizon_domain_compat, out.item.frontier_scope_kind,
                       out.item.horizon_log_dt, out.item.horizon_fine_dt);
}

void mean_std(const std::vector<double>& xs, double& mean_out, double& std_out) {
    mean_out = std_out = 0.0;
    if (xs.empty()) return;
    for (double v : xs) mean_out += v;
    mean_out /= static_cast<double>(xs.size());
    double var = 0.0;
    for (double v : xs) {
        const double d = v - mean_out;
        var += d * d;
    }
    std_out = std::sqrt(var / static_cast<double>(xs.size()));
}

}  // namespace

int main(int argc, char** argv) {
    std::string bin_path   = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    std::string items_path = "configs/v4_world_dev_c02_items.json";
    std::string out_json   = "/mnt/work/v4_scratch/campaign02/eval_c02_real.json";
    for (int i = 1; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--fixture") bin_path = argv[++i];
        else if (a == "--items") items_path = argv[++i];
        else if (a == "--out") out_json = argv[++i];
    }

    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);

    std::printf("=== SynapticContinuum V4 (Gen-2) Experiment E1: Real 256D EG2 Evaluation ===\n");
    std::printf("Fixture: %s\nItems:   %s\nSeeds:   %u (%llu..%llu)\n",
                bin_path.c_str(), items_path.c_str(), kNumSeeds,
                static_cast<unsigned long long>(kSeedBase),
                static_cast<unsigned long long>(kSeedBase + kNumSeeds - 1));

    // Load full catalog once to discover episode lists and suffix-swap pair IDs
    DevWorldC02 world;
    C02WorldConfig wcfg{};
    wcfg.seed = kSeedBase;
    wcfg.geom_key = geom.key;
    wcfg.split = C02Split::ALL;
    wcfg.record_truths = true;
    if (!world.load(bin_path, items_path, wcfg)) {
        std::fprintf(stderr, "ERROR: failed to load DevWorldC02 (%s, %s)\n",
                     bin_path.c_str(), items_path.c_str());
        return 1;
    }

    // Drain ALL packets once in order to group by episode
    std::map<std::string, std::vector<EpStep>> episodes;
    std::vector<std::string> pair_ids;
    std::unordered_map<std::string, bool> seen_pairs;
    std::vector<EpStep> all_steps;
    C02ObservationPacket pkt{};
    uint64_t sim_t = 1000ULL;
    while (world.emit_next(pkt, sim_t)) {
        sim_t += 1000ULL;
        const auto& tr = world.truths().back();
        EpStep st{pkt, tr};
        all_steps.push_back(st);
        episodes[tr.episode_id].push_back(st);
        if (!tr.suffix_swap_pair_id.empty() && !seen_pairs[tr.suffix_swap_pair_id]) {
            seen_pairs[tr.suffix_swap_pair_id] = true;
            pair_ids.push_back(tr.suffix_swap_pair_id);
        }
    }
    std::sort(pair_ids.begin(), pair_ids.end());

    // Build train & holdout sequential transition lists
    std::vector<TransitionCase> train_cases;
    std::vector<TransitionCase> holdout_cases;
    uint32_t gkey = 1u;
    for (const auto& kv : episodes) {
        const auto& ep = kv.second;
        if (ep.size() < 2u) continue;
        const std::string& sp = ep[0].truth.split;
        if (sp == "holdout_suffix_swap") continue;
        for (size_t i = 0; i + 1u < ep.size(); ++i) {
            TransitionCase tc{};
            tc.split      = sp;
            tc.family     = ep[i].truth.family;
            tc.episode_id = kv.first;
            tc.group_key  = gkey++;
            tc.anchor     = ep[i];
            std::memcpy(tc.z_head, ep[i].pkt.z256, sizeof(tc.z_head));
            std::memcpy(tc.z_target, ep[i + 1u].pkt.z256, sizeof(tc.z_target));
            if (i >= 1u) {
                tc.has_prev = true;
                tc.prev_step = ep[i - 1u];
                std::memcpy(tc.z_prev, ep[i - 1u].pkt.z256, sizeof(tc.z_prev));
                tc.recent_dt_ms = static_cast<float>(ep[i].pkt.sim_time_ms - ep[i - 1u].pkt.sim_time_ms);
            }
            tc.horizon_ms = static_cast<float>(ep[i + 1u].pkt.sim_time_ms - ep[i].pkt.sim_time_ms);
            // Strictly causal history: only steps [0 .. i]
            for (size_t h = 0; h <= i; ++h) tc.history_steps.push_back(ep[h]);
            if (sp == "train_dev") train_cases.push_back(tc);
            else holdout_cases.push_back(tc);
        }
    }

    // Build all 38 suffix-swap pair cases via official emit_suffix_swap_pair() API
    std::vector<TransitionCase> ss_cases;
    for (const auto& pid : pair_ids) {
        C02ObservationPacket pre_a{}, out_a{}, pre_b{}, out_b{};
        if (!world.emit_suffix_swap_pair(pid, 0u, 50000ULL, pre_a, out_a)) continue;
        if (!world.emit_suffix_swap_pair(pid, 1u, 50000ULL, pre_b, out_b)) continue;
        // Find family from catalog item metadata
        const auto* imeta = world.item_meta(out_a.item_idx);
        const std::string fam = imeta ? imeta->family : "F1";
        C02ScientistTruth fake_tr{};
        fake_tr.split = "holdout_suffix_swap";
        fake_tr.family = fam;
        fake_tr.suffix_swap_pair_id = pid;

        // Arm A target (B wrong)
        TransitionCase ca{};
        ca.split = "holdout_suffix_swap"; ca.family = fam; ca.pair_id = pid;
        ca.is_suffix_swap = true; ca.anchor = EpStep{pre_a, fake_tr};
        std::memcpy(ca.z_head, pre_a.z256, sizeof(ca.z_head));
        std::memcpy(ca.z_target, out_a.z256, sizeof(ca.z_target));
        std::memcpy(ca.z_wrong, out_b.z256, sizeof(ca.z_wrong));
        ca.history_steps.push_back(ca.anchor);
        ss_cases.push_back(ca);

        // Arm B target (A wrong)
        TransitionCase cb{};
        cb.split = "holdout_suffix_swap"; cb.family = fam; cb.pair_id = pid;
        cb.is_suffix_swap = true; cb.anchor = EpStep{pre_b, fake_tr};
        std::memcpy(cb.z_head, pre_b.z256, sizeof(cb.z_head));
        std::memcpy(cb.z_target, out_b.z256, sizeof(cb.z_target));
        std::memcpy(cb.z_wrong, out_a.z256, sizeof(cb.z_wrong));
        cb.history_steps.push_back(cb.anchor);
        ss_cases.push_back(cb);
    }

    std::printf("Transitions: train_dev=%zu, holdout_seq=%zu, suffix_swap_pairs=%zu (arm_evals=%zu)\n",
                train_cases.size(), holdout_cases.size(), pair_ids.size(), ss_cases.size());

    // Populate stores once per seed (strictly causal: only train_dev relations/revisions for training)
    auto populate_stores = [&](const std::vector<EpStep>& steps,
                               bool include_holdout,
                               ScopeStore& scopes,
                               RelationStore& rels,
                               EpistemicRevisionStore& revs) {
        for (const auto& st : steps) {
            if (!include_holdout && st.truth.split != "train_dev") continue;
            if (st.pkt.has_scope && st.pkt.scope.scope_id.valid()) scopes.register_scope(st.pkt.scope);
            if (st.pkt.has_relation && st.pkt.relation.rel_id.valid()) rels.add_relation(st.pkt.relation, &scopes);
            if (st.pkt.has_revision && st.pkt.revision.rev_id.valid()) revs.append_revision(st.pkt.revision);
        }
    };

    std::vector<SeedMetrics> all_sm(kNumSeeds);
    for (uint32_t si = 0; si < kNumSeeds; ++si) {
        const uint64_t seed = kSeedBase + si;
        std::mt19937_64 rng(seed);
        SeedMetrics& sm = all_sm[si];

        // Shuffled order of train_dev episodes across seeds (internal step order strictly preserved!)
        std::vector<size_t> tr_order(train_cases.size());
        for (size_t i = 0; i < tr_order.size(); ++i) tr_order[i] = i;
        std::shuffle(tr_order.begin(), tr_order.end(), rng);

        ScopeStore train_scopes, eval_scopes;
        RelationStore train_rels, eval_rels;
        EpistemicRevisionStore train_revs, eval_revs;
        populate_stores(all_steps, false, train_scopes, train_rels, train_revs);
        populate_stores(all_steps, true,  eval_scopes,  eval_rels,  eval_revs);

        // Train P2a & P2b variants strictly on train_dev (heap-allocated: ~1.17 MiB/packet!)
        std::vector<ModelWeightsPacket> models(ARM_COUNT);
        bool model_ok[ARM_COUNT]{};
        static const ArmId kLearnedArms[] = {
            ARM_P2A_FULL, ARM_P2B_FULL, ARM_P2B_ABL_REL, ARM_P2B_ABL_EPI,
            ARM_P2B_ABL_SCOPE, ARM_P2B_ABL_TIME, ARM_P2B_ABL_HIST,
            ARM_P2B_ALIGNED, ARM_P2B_ALIGNED_ABL_EPI, ARM_P2B_ALIGNED_ABL_SCOPE
        };
        LearnerRidge learner;
        for (ArmId arm : kLearnedArms) {
            const auto cb_cfg = arm_cb_cfg(arm);
            std::vector<StoredSample> samples;
            samples.reserve(train_cases.size());
            for (size_t k = 0; k < tr_order.size(); ++k) {
                const auto& tc = train_cases[tr_order[k]];
                ContextBuildOutput cbo{};
                StoredSample ss{};
                build_case_features(tc, cb_cfg, geom, train_scopes, train_rels, train_revs, cbo, ss.base_f1);
                ss.recipe.anchor_act_id = tc.anchor.pkt.act_id;
                ss.recipe.independent_group_key = tc.group_key;
                ss.recipe.effective_credit = 1.0f;
                ss.recipe.max_public_release_seq = tc.anchor.pkt.public_release_seq;
                ss.target_release_seq = tc.anchor.pkt.public_release_seq + 1u;
                ss.sample_time_ms = 1000ULL + static_cast<uint64_t>(k) * 100ULL;
                ss.anchor_role = tc.anchor.pkt.role;
                ss.has_f1 = 1u;
                std::memcpy(ss.anchor_z, tc.z_head, sizeof(ss.anchor_z));
                std::memcpy(ss.target_y, tc.z_target, sizeof(ss.target_y));
                samples.push_back(ss);
            }
            RidgeFitConfig rcfg{};
            rcfg.fit_p2b = (arm != ARM_P2A_FULL);
            rcfg.align_p2b_uv = (arm == ARM_P2B_ALIGNED ||
                                 arm == ARM_P2B_ALIGNED_ABL_EPI ||
                                 arm == ARM_P2B_ALIGNED_ABL_SCOPE);
            rcfg.model_version = 1u;
            rcfg.seed = static_cast<uint32_t>(seed ^ (static_cast<uint64_t>(arm) * 0x9E3779B9u));
            auto fm = learner.fit(samples, rcfg, models[arm]);
            model_ok[arm] = fm.accepted;
        }

        auto record_eval = [&](const TransitionCase& tc, ArmId arm, const float pred[V4_DIM]) {
            const float e = cos_err(pred, tc.z_target);
            sm.overall[arm].add(e);
            const int sb = split_bucket(tc.split);
            if (sb >= 0) sm.by_split[arm][sb].add(e);
            const int fb = family_bucket(tc.family);
            if (fb >= 0) sm.by_family[arm][fb].add(e);
            if (tc.is_suffix_swap) {
                const float ew = cos_err(pred, tc.z_wrong);
                const float mg = ew - e;
                sm.ss_true_err[arm].add(e);
                sm.ss_wrong_err[arm].add(ew);
                sm.ss_margin[arm].add(mg);
                sm.ss_acc[arm].add(mg > 0.0f ? 1.0 : 0.0);
            }
        };

        auto is_scope_domain_ok = [&](const TransitionCase& q, const TransitionCase& cand) -> bool {
            const uint32_t qtd = q.anchor.pkt.rep_time.time_domain_id ? q.anchor.pkt.rep_time.time_domain_id : 1u;
            const uint32_t ctd = cand.anchor.pkt.rep_time.time_domain_id ? cand.anchor.pkt.rep_time.time_domain_id : 1u;
            if (qtd != ctd) return false;
            const auto qk = q.anchor.pkt.scope.kind;
            const auto ck = cand.anchor.pkt.scope.kind;
            const bool q_dep = (qk == ScopeKind::DEPICTED_MEDIA || qk == ScopeKind::FICTIONAL_WORLD);
            const bool c_dep = (ck == ScopeKind::DEPICTED_MEDIA || ck == ScopeKind::FICTIONAL_WORLD);
            const bool q_dir = (qk == ScopeKind::DIRECT_OBSERVED);
            const bool c_dir = (ck == ScopeKind::DIRECT_OBSERVED);
            if ((q_dep && c_dir) || (c_dep && q_dir)) return false;
            return true;
        };

        // Evaluate all holdout sequential + suffix-swap cases
        std::vector<const TransitionCase*> eval_ptrs;
        for (const auto& c : holdout_cases) eval_ptrs.push_back(&c);
        for (const auto& c : ss_cases)      eval_ptrs.push_back(&c);

        for (const TransitionCase* tp : eval_ptrs) {
            const TransitionCase& tc = *tp;
            float pred[V4_DIM]{};

            // 1. NO_MOTION
            record_eval(tc, ARM_NO_MOTION, tc.z_head);

            // 2. NEAREST_ORDERED_WINDOW & 4. P1_UNSAFE
            int best_nn = -1;
            float best_cos = -2.0f;
            for (size_t k = 0; k < train_cases.size(); ++k) {
                const float c = v4_vec_dot(tc.z_head, train_cases[k].z_head, V4_DIM);
                if (c > best_cos) { best_cos = c; best_nn = static_cast<int>(k); }
            }
            if (best_nn >= 0) {
                const auto& nc = train_cases[best_nn];
                v4_eval_p1(tc.z_head, nc.z_head, nc.z_target, nc.horizon_ms, tc.horizon_ms, true, false, pred);
                record_eval(tc, ARM_NN_ORDERED, pred);
                record_eval(tc, ARM_P1_UNSAFE, pred);
            } else {
                record_eval(tc, ARM_NN_ORDERED, tc.z_head);
                record_eval(tc, ARM_P1_UNSAFE, tc.z_head);
            }

            // 3. P0_SECANT
            float rdisp[V4_DIM]{};
            if (tc.has_prev) {
                for (uint32_t d = 0; d < V4_DIM; ++d) rdisp[d] = tc.z_head[d] - tc.z_prev[d];
            }
            v4_eval_p0(tc.z_head, rdisp, tc.has_prev, tc.recent_dt_ms, tc.horizon_ms, true, false, pred);
            record_eval(tc, ARM_P0_SECANT, pred);

            // 5. P1_SCOPE_SAFE
            int best_safe = -1;
            float best_safe_cos = -2.0f;
            for (size_t k = 0; k < train_cases.size(); ++k) {
                if (!is_scope_domain_ok(tc, train_cases[k])) continue;
                const float c = v4_vec_dot(tc.z_head, train_cases[k].z_head, V4_DIM);
                if (c > best_safe_cos) { best_safe_cos = c; best_safe = static_cast<int>(k); }
            }
            sm.p1_total_eval += 1u;
            if (best_nn >= 0 && !is_scope_domain_ok(tc, train_cases[best_nn])) sm.p1_rejected_count += 1u;
            if (best_safe >= 0) {
                const auto& sc = train_cases[best_safe];
                v4_eval_p1(tc.z_head, sc.z_head, sc.z_target, sc.horizon_ms, tc.horizon_ms, true, false, pred);
                record_eval(tc, ARM_P1_SCOPE_SAFE, pred);
            } else {
                record_eval(tc, ARM_P1_SCOPE_SAFE, tc.z_head);
            }

            // 6..12. Learned P2a / P2b + ablations
            for (ArmId arm : kLearnedArms) {
                if (!model_ok[arm]) {
                    record_eval(tc, arm, tc.z_head);
                    continue;
                }
                ContextBuildOutput cbo{};
                float f1[V4_F1_BASE_DIM]{};
                build_case_features(tc, arm_cb_cfg(arm), geom, eval_scopes, eval_rels, eval_revs, cbo, f1);
                if (arm == ARM_P2A_FULL) {
                    v4_eval_p2a(tc.z_head, f1, models[arm], false, pred);
                } else {
                    v4_eval_p2b(tc.z_head, f1, nullptr, 0ULL, 0u, models[arm], false, pred);
                }
                record_eval(tc, arm, pred);
            }
        }

        // Held-out epistemic revision sensitivity on real EG2 pairs (hold head/history fixed!)
        if (model_ok[ARM_P2B_FULL]) {
            const auto cfg_full = arm_cb_cfg(ARM_P2B_FULL);
            const auto cfg_ab   = arm_cb_cfg(ARM_P2B_ABL_EPI);
            for (const auto& tc : holdout_cases) {
                if (tc.split != "holdout_relation") continue;
                EpistemicRevisionStore r_clean, r_con, r_cor;
                EpistemicRevision er{};
                er.rev_id = RevId{9, 100000 + sm.epi_n};
                er.target_ref = TaggedRef{tc.anchor.pkt.act_id.id, RefKind::ACT, {}};
                if (!tc.history_steps.empty()) {
                    er.target_ref = TaggedRef{tc.history_steps[0].pkt.act_id.id, RefKind::ACT, {}};
                }
                er.independent_group_key = 9000ULL + sm.epi_n;
                er.public_release_seq = tc.anchor.pkt.public_release_seq;
                er.confidence = 1.0f;
                er.weight = 1.0f;
                er.kind = RevisionKind::CONTRADICT;
                r_con.append_revision(er);
                er.rev_id = RevId{9, 200000 + sm.epi_n};
                er.kind = RevisionKind::CORROBORATE;
                r_cor.append_revision(er);

                ContextBuildOutput o_cl{}, o_co{}, o_cr{}, o_ac{}, o_ar{};
                float f_cl[V4_F1_BASE_DIM]{}, f_co[V4_F1_BASE_DIM]{}, f_cr[V4_F1_BASE_DIM]{};
                float f_ac[V4_F1_BASE_DIM]{}, f_ar[V4_F1_BASE_DIM]{};
                build_case_features(tc, cfg_full, geom, eval_scopes, eval_rels, r_clean, o_cl, f_cl);
                build_case_features(tc, cfg_full, geom, eval_scopes, eval_rels, r_con,   o_co, f_co);
                build_case_features(tc, cfg_full, geom, eval_scopes, eval_rels, r_cor,   o_cr, f_cr);
                build_case_features(tc, cfg_ab,   geom, eval_scopes, eval_rels, r_con,   o_ac, f_ac);
                build_case_features(tc, cfg_ab,   geom, eval_scopes, eval_rels, r_cor,   o_ar, f_ar);

                float p_cl[V4_DIM]{}, p_co[V4_DIM]{}, p_cr[V4_DIM]{}, p_ac[V4_DIM]{}, p_ar[V4_DIM]{};
                v4_eval_p2b(tc.z_head, f_cl, nullptr, 0ULL, 0u, models[ARM_P2B_FULL], false, p_cl);
                v4_eval_p2b(tc.z_head, f_co, nullptr, 0ULL, 0u, models[ARM_P2B_FULL], false, p_co);
                v4_eval_p2b(tc.z_head, f_cr, nullptr, 0ULL, 0u, models[ARM_P2B_FULL], false, p_cr);
                v4_eval_p2b(tc.z_head, f_ac, nullptr, 0ULL, 0u, models[ARM_P2B_FULL], false, p_ac);
                v4_eval_p2b(tc.z_head, f_ar, nullptr, 0ULL, 0u, models[ARM_P2B_FULL], false, p_ar);

                sm.epi_shift_full    += vec_l2(p_co, p_cr);
                sm.epi_shift_abl_epi += vec_l2(p_ac, p_ar);
                sm.epi_err_clean     += cos_err(p_cl, tc.z_target);
                sm.epi_err_contra    += cos_err(p_co, tc.z_target);
                sm.epi_err_corrob    += cos_err(p_cr, tc.z_target);
                sm.epi_n             += 1u;
            }
            if (sm.epi_n > 0) {
                const double inv = 1.0 / static_cast<double>(sm.epi_n);
                sm.epi_shift_full    *= inv;
                sm.epi_shift_abl_epi *= inv;
                sm.epi_err_clean     *= inv;
                sm.epi_err_contra    *= inv;
                sm.epi_err_corrob    *= inv;
            }
        }
    }

    // Aggregate across 8 seeds
    double ov_mean[ARM_COUNT]{}, ov_std[ARM_COUNT]{};
    double sp_mean[ARM_COUNT][4]{}, sp_std[ARM_COUNT][4]{};
    double fm_mean[ARM_COUNT][5]{};
    double ss_t_mean[ARM_COUNT]{}, ss_w_mean[ARM_COUNT]{}, ss_m_mean[ARM_COUNT]{}, ss_a_mean[ARM_COUNT]{};

    for (int a = 0; a < ARM_COUNT; ++a) {
        std::vector<double> ov, spt[4], sst, ssw, ssm, ssa;
        for (uint32_t si = 0; si < kNumSeeds; ++si) {
            ov.push_back(all_sm[si].overall[a].mean());
            for (int s = 0; s < 4; ++s) spt[s].push_back(all_sm[si].by_split[a][s].mean());
            sst.push_back(all_sm[si].ss_true_err[a].mean());
            ssw.push_back(all_sm[si].ss_wrong_err[a].mean());
            ssm.push_back(all_sm[si].ss_margin[a].mean());
            ssa.push_back(all_sm[si].ss_acc[a].mean());
        }
        mean_std(ov, ov_mean[a], ov_std[a]);
        for (int s = 0; s < 4; ++s) mean_std(spt[s], sp_mean[a][s], sp_std[a][s]);
        double dummy = 0.0;
        mean_std(sst, ss_t_mean[a], dummy);
        mean_std(ssw, ss_w_mean[a], dummy);
        mean_std(ssm, ss_m_mean[a], dummy);
        mean_std(ssa, ss_a_mean[a], dummy);
        for (int f = 0; f < 5; ++f) {
            std::vector<double> fv;
            for (uint32_t si = 0; si < kNumSeeds; ++si) fv.push_back(all_sm[si].by_family[a][f].mean());
            mean_std(fv, fm_mean[a][f], dummy);
        }
    }

    std::vector<double> es_f, es_a, ee_cl, ee_co, ee_cr;
    for (uint32_t si = 0; si < kNumSeeds; ++si) {
        es_f.push_back(all_sm[si].epi_shift_full);
        es_a.push_back(all_sm[si].epi_shift_abl_epi);
        ee_cl.push_back(all_sm[si].epi_err_clean);
        ee_co.push_back(all_sm[si].epi_err_contra);
        ee_cr.push_back(all_sm[si].epi_err_corrob);
    }
    double es_f_m, es_f_s, es_a_m, es_a_s, ee_cl_m, ee_co_m, ee_cr_m, dmy;
    mean_std(es_f, es_f_m, es_f_s);
    mean_std(es_a, es_a_m, es_a_s);
    mean_std(ee_cl, ee_cl_m, dmy);
    mean_std(ee_co, ee_co_m, dmy);
    mean_std(ee_cr, ee_cr_m, dmy);

    // Print clean summary tables
    std::printf("\n--- Overall & Per-Split Mean Cosine Error (8 seeds, lower = better) ---\n");
    std::printf("%-24s %15s %10s %10s | %9s %9s %9s %9s\n",
                "Arm", "Overall (mean+-std)", "d_vs_P0", "d_vs_NN",
                "h_rel", "h_scope", "h_time", "h_sswap");
    for (int a = 0; a < ARM_COUNT; ++a) {
        std::printf("%-24s %7.4f+-%6.4f %+10.4f %+10.4f | %9.4f %9.4f %9.4f %9.4f\n",
                    kArmNames[a], ov_mean[a], ov_std[a],
                    ov_mean[a] - ov_mean[ARM_P0_SECANT],
                    ov_mean[a] - ov_mean[ARM_NN_ORDERED],
                    sp_mean[a][0], sp_mean[a][1], sp_mean[a][2], sp_mean[a][3]);
    }

    std::printf("\n--- Suffix-Swap Pairs (38 identical-prefix pairs, A vs B) ---\n");
    std::printf("%-24s %10s %10s %10s %9s\n", "Arm", "err_true", "err_wrong", "margin", "pair_acc");
    for (int a = 0; a < ARM_COUNT; ++a) {
        std::printf("%-24s %10.4f %10.4f %+10.4f %9.3f\n",
                    kArmNames[a], ss_t_mean[a], ss_w_mean[a], ss_m_mean[a], ss_a_mean[a]);
    }

    std::printf("\n--- Per-Family Mean Cosine Error (holdout) ---\n");
    std::printf("%-24s %9s %9s %9s %9s %9s\n", "Arm", "F1", "F2", "F3", "F4", "F5");
    for (int a = 0; a < ARM_COUNT; ++a) {
        std::printf("%-24s %9.4f %9.4f %9.4f %9.4f %9.4f\n",
                    kArmNames[a], fm_mean[a][0], fm_mean[a][1], fm_mean[a][2], fm_mean[a][3], fm_mean[a][4]);
    }

    std::printf("\n--- P1 Scope-Safe Guard ---\n");
    std::printf("p1_rejected_on_nearest_neighbor: %llu / %llu (%.1f%%)\n",
                static_cast<unsigned long long>(all_sm[0].p1_rejected_count),
                static_cast<unsigned long long>(all_sm[0].p1_total_eval),
                all_sm[0].p1_total_eval ? 100.0 * all_sm[0].p1_rejected_count / all_sm[0].p1_total_eval : 0.0);

    std::printf("\n--- Held-Out Epistemic Revision Sensitivity (holdout_relation, n=%llu/seed) ---\n",
                static_cast<unsigned long long>(all_sm[0].epi_n));
    std::printf("L2 shift (CONTRADICT vs CORROBORATE): full=%.5f+-%.5f, ablate_epi=%.5f+-%.5f\n",
                es_f_m, es_f_s, es_a_m, es_a_s);
    std::printf("Mean cos_err: clean=%.4f, contradict=%.4f, corroborate=%.4f\n",
                ee_cl_m, ee_co_m, ee_cr_m);

    // Emit compact JSON report
    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"E1_c02_real_eg2\",\n"
           << "  \"fixture\": \"" << bin_path << "\",\n"
           << "  \"n_seeds\": " << kNumSeeds << ",\n"
           << "  \"train_transitions\": " << train_cases.size() << ",\n"
           << "  \"holdout_seq_transitions\": " << holdout_cases.size() << ",\n"
           << "  \"suffix_swap_pairs\": " << pair_ids.size() << ",\n"
           << "  \"p1_scope_rejected_nn\": " << all_sm[0].p1_rejected_count << ",\n"
           << "  \"p1_total_eval\": " << all_sm[0].p1_total_eval << ",\n"
           << "  \"epistemic_sensitivity\": {\n"
           << "    \"n_per_seed\": " << all_sm[0].epi_n << ",\n"
           << "    \"shift_l2_full_mean\": " << es_f_m << ",\n"
           << "    \"shift_l2_full_std\": " << es_f_s << ",\n"
           << "    \"shift_l2_abl_epi_mean\": " << es_a_m << ",\n"
           << "    \"shift_l2_abl_epi_std\": " << es_a_s << ",\n"
           << "    \"cos_err_clean\": " << ee_cl_m << ",\n"
           << "    \"cos_err_contradict\": " << ee_co_m << ",\n"
           << "    \"cos_err_corroborate\": " << ee_cr_m << "\n  },\n"
           << "  \"arms\": {\n";
        for (int a = 0; a < ARM_COUNT; ++a) {
            jf << "    \"" << kArmNames[a] << "\": {\n"
               << "      \"overall_mean\": " << ov_mean[a] << ",\n"
               << "      \"overall_std\": " << ov_std[a] << ",\n"
               << "      \"delta_vs_p0\": " << (ov_mean[a] - ov_mean[ARM_P0_SECANT]) << ",\n"
               << "      \"delta_vs_nn\": " << (ov_mean[a] - ov_mean[ARM_NN_ORDERED]) << ",\n"
               << "      \"splits\": {";
            for (int s = 0; s < 4; ++s) {
                jf << (s ? ", " : "") << "\"" << kSplitNames[s] << "\": " << sp_mean[a][s];
            }
            jf << "},\n      \"families\": {";
            for (int f = 0; f < 5; ++f) {
                jf << (f ? ", " : "") << "\"F" << (f + 1) << "\": " << fm_mean[a][f];
            }
            jf << "},\n      \"suffix_swap\": {\"err_true\": " << ss_t_mean[a]
               << ", \"err_wrong\": " << ss_w_mean[a]
               << ", \"margin\": " << ss_m_mean[a]
               << ", \"pair_acc\": " << ss_a_mean[a] << "}\n"
               << "    }" << (a + 1 < ARM_COUNT ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
        std::printf("\nWrote JSON report: %s\n", out_json.c_str());
    } else {
        std::fprintf(stderr, "WARNING: failed to write JSON report to %s\n", out_json.c_str());
    }
    return 0;
}
