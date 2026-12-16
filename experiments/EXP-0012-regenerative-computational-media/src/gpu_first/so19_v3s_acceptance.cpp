// ============================================================================
// ContinuumGPU v3 Semantic Foundation — 16-Test Integrated & Adversarial Suite
// ============================================================================
// Verifies T01..T16 on the frozen contract (continuum_v3_semantic_contract.hpp)
// and CPU reference engine (continuum_v3s_ref.hpp), emitting a clean JSON
// report with pass/fail status and measured metrics.
// ============================================================================

#include "continuum_v3s_ref.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <set>

using namespace so19::v3s;

struct TestResult {
    std::string id;
    std::string name;
    bool passed = false;
    std::string detail;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static void make_basis_vec(float out[S3_DIM], uint32_t dim_idx, float scale = 1.0f) {
    vec_zero(out);
    out[dim_idx % S3_DIM] = scale;
}

// ----------------------------------------------------------------------------
// T01: Real CLIP Embedding Ingress & 32D Geometry Preservation
// ----------------------------------------------------------------------------
static TestResult run_t01_clip_ingress(const std::string& clip_path, ClipEmbeddingDataset& ds, bool& clip_loaded) {
    TestResult tr{"T01", "clip_ingress_and_32d_geometry", false, ""};
    clip_loaded = load_cached_clip_dataset(clip_path, ds);
    if (!clip_loaded) {
        tr.detail = "Failed to load CLIP cache at " + clip_path;
        return tr;
    }

    bool unit_ok = true;
    for (uint32_t i = 0; i < std::min(ds.n, 64u); ++i) {
        float n = vec_norm(&ds.proj_vecs[size_t(i) * S3_DIM]);
        if (std::fabs(n - 1.0f) > 1e-3f) { unit_ok = false; break; }
    }

    ContinuumV3SRefEngine eng;
    eng.init(128, 16, 64, 64, 101ULL, &ds);
    bool key_ok = (eng.geom_meta.key.space_id == 1u && eng.geom_meta.key.version == 1u);
    bool metrics_ok = (ds.src_dim == 512u && ds.meta.proj_knn_recall > 0.15f && ds.meta.rel_unrel_sep > 0.05f);

    tr.passed = unit_ok && key_ok && metrics_ok;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "n=%u src_dim=%u proj_knn_recall=%.4f rel_unrel_sep=%.4f unit_ok=%d",
                  ds.n, ds.src_dim, ds.meta.proj_knn_recall, ds.meta.rel_unrel_sep, int(unit_ok));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T02: 64-Bit Logical Keys — Zero Reserved, Near-Wrap Epoch & Fork Namespace
// ----------------------------------------------------------------------------
static TestResult run_t02_logical_keys() {
    TestResult tr{"T02", "logical_keys_near_wrap_and_fork", false, ""};
    LineageNamespace parent{};
    parent.lineage_id = 1ULL;
    parent.epoch = 0u;
    parent.next_act_seq = 0ULL;

    uint64_t k0 = alloc_logical_key(parent, parent.next_act_seq);
    bool nonzero_ok = (k0 != KEY_NONE);

    // Near-wrap boundary test: strictly monotonic refusal (KEY_NONE at 0x0000FFFFFFFFFFFEULL, no XOR alias)
    parent.next_act_seq = 0x0000FFFFFFFFFFFDULL;
    uint64_t k_last     = alloc_logical_key(parent, parent.next_act_seq); // local = 0x0000FFFFFFFFFFFE
    uint64_t k_exhaust1 = alloc_logical_key(parent, parent.next_act_seq); // refused -> KEY_NONE
    uint64_t k_exhaust2 = alloc_logical_key(parent, parent.next_act_seq); // stays refused -> KEY_NONE
    bool wrap_ok = (k_last != KEY_NONE) && (k_last != k0) &&
                   (k_exhaust1 == KEY_NONE) && (k_exhaust2 == KEY_NONE) &&
                   (parent.next_act_seq == 0x0000FFFFFFFFFFFEULL);

    // Fork namespace disjointness
    LineageNamespace child = fork_lineage(parent, 42ULL);
    std::set<uint64_t> pkeys, ckeys;
    for (int i = 0; i < 64; ++i) {
        pkeys.insert(alloc_logical_key(parent, parent.next_node_seq));
        ckeys.insert(alloc_logical_key(child, child.next_node_seq));
    }
    bool disjoint_ok = (pkeys.size() == 64 && ckeys.size() == 64);
    for (uint64_t k : ckeys) {
        if (k == KEY_NONE || pkeys.count(k)) { disjoint_ok = false; break; }
    }

    tr.passed = nonzero_ok && wrap_ok && disjoint_ok;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "nonzero=%d exhaust_refused=%d disjoint=%d",
                  int(nonzero_ok), int(wrap_ok), int(disjoint_ok));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T03: Generation-Safe HotRef & ResolveStatus (Zero Aliasing + Pub Guard)
// ----------------------------------------------------------------------------
static TestResult run_t03_hotref_zero_aliasing() {
    TestResult tr{"T03", "hotref_zero_aliasing_and_pub_guard", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 16, 16, 303ULL, nullptr);

    ActRecordV3S r{};
    r.orig_geom_key = eng.geom_meta.key;
    r.salience = 0.10f; // low salience -> expires cleanly on overwrite
    r.provenance = PROV_IMAGINED;
    make_basis_vec(r.z_visit, 0);

    // 1. Unpublished guard
    HotRef href = eng.publish_activation(r, false);
    ActRecordV3S out{};
    ResolveStatus st_unpub = eng.resolve_hot_ref(href, &out);

    // 2. Finalize publish -> EXACT
    bool fin_ok = eng.finalize_publish(href);
    ResolveStatus st_exact = eng.resolve_hot_ref(href, &out);
    bool exact_key_ok = (out.act_key == href.expected_key);

    // 3. Overwrite hot ring completely (32 > 16) -> must resolve EXPIRED, NEVER alias!
    for (int i = 0; i < 32; ++i) {
        ActRecordV3S noise{};
        noise.orig_geom_key = eng.geom_meta.key;
        noise.salience = 0.05f;
        noise.provenance = PROV_IMAGINED;
        make_basis_vec(noise.z_visit, uint32_t(i % S3_DIM));
        eng.publish_activation(noise, true);
    }
    ActRecordV3S out_exp{};
    ResolveStatus st_exp = eng.resolve_hot_ref(href, &out_exp);

    tr.passed = (st_unpub == RESOLVE_NOT_YET_PUBLISHED) && fin_ok &&
                (st_exact == RESOLVE_EXACT) && exact_key_ok &&
                (st_exp == RESOLVE_EXPIRED) && (eng.stats.unpublished_guards >= 1u);
    char buf[192];
    std::snprintf(buf, sizeof(buf), "unpub=%u exact=%u expired=%u guards=%llu",
                  uint32_t(st_unpub), uint32_t(st_exact), uint32_t(st_exp),
                  (unsigned long long)eng.stats.unpublished_guards);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T04: Multi-Tier Memory Hierarchy (Protected Rare & Pending + Cold Summary)
// ----------------------------------------------------------------------------
static TestResult run_t04_multitier_memory() {
    TestResult tr{"T04", "multitier_protected_rare_pending_and_cold", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 16, 32, 404ULL, nullptr);

    // (a) Pinned rare activation
    ActRecordV3S rare{};
    rare.orig_geom_key = eng.geom_meta.key;
    rare.provenance = PROV_OBSERVED | PROV_PINNED_RARE;
    rare.salience = 0.95f;
    make_basis_vec(rare.z_visit, 1);
    HotRef ref_rare = eng.publish_activation(rare, true);

    // (b) Active pending-referenced activation
    ActRecordV3S pend_act{};
    pend_act.orig_geom_key = eng.geom_meta.key;
    pend_act.provenance = PROV_IMAGINED;
    pend_act.salience = 0.15f; // low salience, but referenced by active pending!
    make_basis_vec(pend_act.z_visit, 2);
    HotRef ref_pend = eng.publish_activation(pend_act, true);

    uint32_t ps = eng.alloc_pending_slot();
    eng.pending_preds[ps].pred_key = alloc_logical_key(eng.ns, eng.ns.next_pred_seq);
    eng.pending_preds[ps].source_act_key = ref_pend.expected_key;
    eng.pending_preds[ps].lifecycle = PEND_COMMITTED;
    eng.pending_preds[ps].committed = 1u;
    eng.pending_preds[ps].grounded = 0u;
    eng.pending_preds[ps].expired = 0u;

    // (c) Salient grounded activation -> should compress into cold_summaries
    ActRecordV3S sal{};
    sal.orig_geom_key = eng.geom_meta.key;
    sal.provenance = PROV_OBSERVED | PROV_GROUNDED;
    sal.salience = 0.80f;
    make_basis_vec(sal.z_visit, 3);
    make_basis_vec(sal.vel_out, 4);
    HotRef ref_sal = eng.publish_activation(sal, true);

    // Force 3x ring wrap with low-salience noise
    for (int i = 0; i < 48; ++i) {
        ActRecordV3S noise{};
        noise.orig_geom_key = eng.geom_meta.key;
        noise.provenance = PROV_IMAGINED;
        noise.salience = 0.05f;
        make_basis_vec(noise.z_visit, uint32_t((i + 5) % S3_DIM));
        eng.publish_activation(noise, true);
    }

    ActRecordV3S out_rare{}, out_pend{}, out_sal{};
    ColdSummaryV3S cs_out{};
    ResolveStatus st_rare = eng.resolve_hot_ref(ref_rare, &out_rare);
    ResolveStatus st_pend = eng.resolve_hot_ref(ref_pend, &out_pend);
    ResolveStatus st_sal  = eng.resolve_hot_ref(ref_sal, &out_sal, &cs_out);

    tr.passed = (st_rare == RESOLVE_EXACT && out_rare.act_key == ref_rare.expected_key) &&
                (st_pend == RESOLVE_EXACT && out_pend.act_key == ref_pend.expected_key) &&
                (st_sal  == RESOLVE_SUMMARY && cs_out.rep_act_key == ref_sal.expected_key) &&
                (eng.stats.protected_rare_saved >= 2u) &&
                (eng.stats.cold_summaries_written >= 1u);
    char buf[220];
    std::snprintf(buf, sizeof(buf), "rare=%u pend=%u sal=%u protected=%llu cold_written=%llu",
                  uint32_t(st_rare), uint32_t(st_pend), uint32_t(st_sal),
                  (unsigned long long)eng.stats.protected_rare_saved,
                  (unsigned long long)eng.stats.cold_summaries_written);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T05: Bounded NodeHistEntry[8] Utility Eviction (Preserves Rare & High-Salience)
// ----------------------------------------------------------------------------
static TestResult run_t05_node_hist_utility() {
    TestResult tr{"T05", "bounded_node_hist_utility_eviction", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 64, 32, 505ULL, nullptr);

    ActRecordV3S r_rare{};
    r_rare.orig_geom_key = eng.geom_meta.key;
    r_rare.provenance = PROV_PINNED_RARE;
    r_rare.salience = 0.90f;
    make_basis_vec(r_rare.z_visit, 0);
    HotRef href_rare = eng.publish_activation(r_rare, true);
    eng.insert_node_hist_ref(0u, href_rare, PROV_PINNED_RARE, 0.90f, 1ULL);

    ActRecordV3S r_high{};
    r_high.orig_geom_key = eng.geom_meta.key;
    r_high.provenance = PROV_GROUNDED;
    r_high.salience = 0.95f;
    make_basis_vec(r_high.z_visit, 1);
    HotRef href_high = eng.publish_activation(r_high, true);
    eng.insert_node_hist_ref(0u, href_high, PROV_GROUNDED, 0.95f, 2ULL);

    // Flood node 0 with 24 low-salience entries
    for (uint64_t t = 3; t < 27; ++t) {
        ActRecordV3S low{};
        low.orig_geom_key = eng.geom_meta.key;
        low.provenance = PROV_IMAGINED;
        low.salience = 0.08f;
        make_basis_vec(low.z_visit, uint32_t(t % S3_DIM));
        HotRef hr = eng.publish_activation(low, true);
        eng.insert_node_hist_ref(0u, hr, PROV_IMAGINED, 0.08f, t);
    }

    bool found_rare = false, found_high = false;
    for (uint32_t i = 0; i < S3_NODE_HIST_REFS; ++i) {
        ActKey k = eng.nodes[0].hist_refs[i].hot_ref.expected_key;
        if (k == href_rare.expected_key) found_rare = true;
        if (k == href_high.expected_key) found_high = true;
    }

    tr.passed = found_rare && found_high;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "found_rare=%d found_high=%d", int(found_rare), int(found_high));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T06: Cross-Tile Semantic LSH Neighbor Retrieval
// ----------------------------------------------------------------------------
static TestResult run_t06_cross_tile_semantic_lsh(const ClipEmbeddingDataset* ds) {
    TestResult tr{"T06", "cross_tile_semantic_lsh_retrieval", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(512, 16, 128, 64, 606ULL, ds); // 2 tiles of 256 nodes!

    // Place node 300 (Tile 1) at nearly identical z_proto to node 0 (Tile 0)
    vec_copy(eng.nodes[300].z_proto, eng.nodes[0].z_proto);
    eng.nodes[300].z_proto[0] += 0.02f;
    vec_normalize(eng.nodes[300].z_proto);
    eng.nodes[300].maturity = NODE_MATURE;
    eng.nodes[300].tile_id = 1u;
    eng.index_node_semantic(300u);

    // Attach strong historical velocity to Tile 1 node 300
    ActRecordV3S tile1_rec{};
    tile1_rec.orig_node_key = eng.nodes[300].node_key;
    tile1_rec.orig_geom_key = eng.geom_meta.key;
    tile1_rec.provenance = PROV_OBSERVED;
    tile1_rec.salience = 0.90f;
    vec_copy(tile1_rec.z_visit, eng.nodes[300].z_proto);
    make_basis_vec(tile1_rec.vel_out, 7, 1.0f);
    vec_copy(tile1_rec.ctx_carry, eng.nodes[0].z_proto);
    HotRef t1_ref = eng.publish_activation(tile1_rec, true);
    eng.insert_node_hist_ref(300u, t1_ref, PROV_OBSERVED, 0.90f, 1ULL);

    float zero_v[S3_DIM]{};
    uint32_t fi = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, zero_v, eng.nodes[0].z_proto, 1ULL);
    PendingPredV3S pred{};
    eng.step_frontier(fi, 2ULL, 0ULL, true, &pred);

    tr.passed = (eng.stats.cross_tile_nearby_hits > 0u && eng.stats.cross_tile_msgs > 0u);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "cross_tile_hits=%llu cross_tile_msgs=%llu",
                  (unsigned long long)eng.stats.cross_tile_nearby_hits,
                  (unsigned long long)eng.stats.cross_tile_msgs);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T07: Causal History Ablations (Own, Nearby, Other-Traj, Cold, Shuffle)
//      + Conditional 2-Step Rollout z_hat_h2 + env_likelihood != priority
// ----------------------------------------------------------------------------
struct T07Metrics {
    float l2_own = 0.0f;
    float l2_nearby = 0.0f;
    float l2_other = 0.0f;
    float l2_cold = 0.0f;
    float l2_shuffle = 0.0f;
    float l2_h2_vs_linear = 0.0f;
    float env_vs_prio_diff = 0.0f;
};

static TestResult run_t07_causal_history_ablation(const ClipEmbeddingDataset* ds, T07Metrics& m) {
    TestResult tr{"T07", "causal_history_ablation_and_h2_rollout", false, ""};

    auto build_fixture = [&](ContinuumV3SRefEngine& eng, uint32_t& out_fi) {
        eng.init(64, 16, 32, 32, 707ULL, ds);
        // Ensure node 1 is nearby node 0 in the same semantic bucket
        vec_copy(eng.nodes[1].z_proto, eng.nodes[0].z_proto);
        eng.nodes[1].z_proto[1] += 0.03f;
        vec_normalize(eng.nodes[1].z_proto);
        eng.index_node_semantic(1u);

        // Source 5 (Cold summary): publish first, then cycle ring to compress to cold_summaries
        ActRecordV3S cold_src{};
        cold_src.orig_node_key = eng.nodes[0].node_key;
        cold_src.orig_geom_key = eng.geom_meta.key;
        cold_src.provenance = PROV_OBSERVED | PROV_GROUNDED;
        cold_src.salience = 0.90f;
        vec_copy(cold_src.z_visit, eng.nodes[0].z_proto);
        make_basis_vec(cold_src.vel_out, 4, 1.0f); // dim 4
        vec_copy(cold_src.ctx_carry, eng.nodes[0].z_proto);
        eng.publish_activation(cold_src, true);
        for (int i = 0; i < 36; ++i) {
            ActRecordV3S pad{};
            pad.orig_geom_key = eng.geom_meta.key;
            pad.provenance = PROV_IMAGINED;
            pad.salience = 0.05f;
            make_basis_vec(pad.z_visit, uint32_t((i + 10) % S3_DIM));
            eng.publish_activation(pad, true);
        }

        // Spawn frontier at node 0
        float init_v[S3_DIM]{};
        make_basis_vec(init_v, 0, 0.25f);
        out_fi = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, init_v, eng.nodes[0].z_proto, 10ULL);
        TrajKey f_traj = eng.frontiers[out_fi].traj_key;

        // Source 1 (Own causal ancestry): dim 1
        ActRecordV3S own_rec{};
        own_rec.traj_key = f_traj;
        own_rec.orig_node_key = eng.nodes[0].node_key;
        own_rec.orig_geom_key = eng.geom_meta.key;
        own_rec.provenance = PROV_OBSERVED;
        own_rec.salience = 0.85f;
        vec_copy(own_rec.z_visit, eng.nodes[0].z_proto);
        make_basis_vec(own_rec.vel_out, 1, 1.0f);
        vec_copy(own_rec.ctx_carry, eng.nodes[0].z_proto);
        HotRef own_ref = eng.publish_activation(own_rec, true);
        eng.frontiers[out_fi].head_ref = own_ref;

        // Source 3 (Nearby node 1, same traj_key so only disable_nearby_hist ablates it): dim 2
        ActRecordV3S nb_rec{};
        nb_rec.traj_key = f_traj;
        nb_rec.orig_node_key = eng.nodes[1].node_key;
        nb_rec.orig_geom_key = eng.geom_meta.key;
        nb_rec.provenance = PROV_OBSERVED;
        nb_rec.salience = 0.85f;
        vec_copy(nb_rec.z_visit, eng.nodes[1].z_proto);
        make_basis_vec(nb_rec.vel_out, 2, 1.0f);
        vec_copy(nb_rec.ctx_carry, eng.nodes[0].z_proto);
        HotRef nb_ref = eng.publish_activation(nb_rec, true);
        eng.insert_node_hist_ref(1u, nb_ref, PROV_OBSERVED, 0.85f, 10ULL);

        // Source 4 (Other trajectory fragment + shared-parent dedup): dim 3
        TrajKey other_traj = alloc_logical_key(eng.ns, eng.ns.next_traj_seq);
        ActKey shared_p = alloc_logical_key(eng.ns, eng.ns.next_act_seq);
        for (int k = 0; k < 2; ++k) {
            ActRecordV3S ot{};
            ot.parent_a = shared_p; // same parent_a -> deduped!
            ot.traj_key = other_traj;
            ot.orig_node_key = eng.nodes[0].node_key;
            ot.orig_geom_key = eng.geom_meta.key;
            ot.provenance = PROV_OBSERVED;
            ot.salience = 0.85f;
            vec_copy(ot.z_visit, eng.nodes[0].z_proto);
            make_basis_vec(ot.vel_out, 3, 1.0f);
            vec_copy(ot.ctx_carry, eng.nodes[0].z_proto);
            eng.publish_activation(ot, true);
        }
    };

    auto run_variant = [&](CausalAblationConfig abl, PendingPredV3S& pred_out, float& prio_out, uint64_t& other_used_out) {
        ContinuumV3SRefEngine e;
        uint32_t fi = 0;
        build_fixture(e, fi);
        e.ablation = abl;
        // Boost novelty_bias to verify env_likelihood != priority
        e.regions[0].mod_vec[0] = 2.0f;
        e.regions[0].mod_vec[5] = 1.5f;
        e.step_frontier(fi, 11ULL, 0ULL, true, &pred_out);
        prio_out = e.frontiers[fi].priority;
        other_used_out = e.stats.other_traj_factors_used;
    };

    PendingPredV3S p_base{}, p_own{}, p_nb{}, p_other{}, p_cold{}, p_shuf{};
    float prio_base = 0.0f, tmp_p = 0.0f;
    uint64_t other_cnt = 0, tmp_o = 0;

    run_variant(CausalAblationConfig{}, p_base, prio_base, other_cnt);
    { CausalAblationConfig a{}; a.disable_own_hist = 1u;        run_variant(a, p_own, tmp_p, tmp_o); }
    { CausalAblationConfig a{}; a.disable_nearby_hist = 1u;     run_variant(a, p_nb, tmp_p, tmp_o); }
    { CausalAblationConfig a{}; a.disable_other_traj_hist = 1u; run_variant(a, p_other, tmp_p, tmp_o); }
    { CausalAblationConfig a{}; a.disable_cold_hist = 1u;       run_variant(a, p_cold, tmp_p, tmp_o); }
    { CausalAblationConfig a{}; a.shuffle_hist_factors = 1u;    run_variant(a, p_shuf, tmp_p, tmp_o); }

    m.l2_own     = vec_dist(p_base.z_hat_h1, p_own.z_hat_h1);
    m.l2_nearby  = vec_dist(p_base.z_hat_h1, p_nb.z_hat_h1);
    m.l2_other   = vec_dist(p_base.z_hat_h1, p_other.z_hat_h1);
    m.l2_cold    = vec_dist(p_base.z_hat_h1, p_cold.z_hat_h1);
    m.l2_shuffle = vec_dist(p_base.z_hat_h1, p_shuf.z_hat_h1);

    // Verify z_hat_h2 differs from naive linear extrapolation from z_head -> z_hat_h1
    ContinuumV3SRefEngine ref_e;
    uint32_t rfi = 0;
    build_fixture(ref_e, rfi);
    float z_lin[S3_DIM];
    for (uint32_t d = 0; d < S3_DIM; ++d) z_lin[d] = 2.0f * p_base.z_hat_h1[d] - ref_e.nodes[0].z_proto[d];
    vec_normalize(z_lin);
    m.l2_h2_vs_linear = vec_dist(p_base.z_hat_h2, z_lin);
    m.env_vs_prio_diff = std::fabs(p_base.env_likelihood - prio_base);

    // Shared-ancestry dedup check: 2 fragments with same parent_a -> only 1 counted!
    bool dedup_ok = (other_cnt == 1u);

    tr.passed = (m.l2_own > 1e-4f) && (m.l2_nearby > 1e-4f) &&
                (m.l2_other > 1e-4f) && (m.l2_cold > 1e-4f) &&
                (m.l2_shuffle > 1e-4f) && (m.l2_h2_vs_linear > 1e-4f) &&
                (m.env_vs_prio_diff > 0.05f) && dedup_ok;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "L2(own=%.4f,nb=%.4f,other=%.4f,cold=%.4f,shuf=%.4f) h2_lin=%.4f env_prio=%.4f dedup=%d",
                  m.l2_own, m.l2_nearby, m.l2_other, m.l2_cold, m.l2_shuffle,
                  m.l2_h2_vs_linear, m.env_vs_prio_diff, int(dedup_ok));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T08: Optional Candidate Resolution, Explicit UNMATCHED & TENTATIVE->MATURE
// ----------------------------------------------------------------------------
static TestResult run_t08_unmatched_and_maturation() {
    TestResult tr{"T08", "unmatched_prediction_and_node_maturation", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 64, 32, 808ULL, nullptr);

    // Place all existing mature nodes near +e_0, then predict near -e_0 (distance^2 ~ 4.0 >> 0.65)
    float pos_e0[S3_DIM], neg_e0[S3_DIM], zero_v[S3_DIM]{};
    make_basis_vec(pos_e0, 0, 1.0f);
    make_basis_vec(neg_e0, 0, -1.0f);
    for (uint32_t i = 0; i < eng.num_nodes; ++i) {
        if (eng.nodes[i].maturity == NODE_MATURE) {
            vec_copy(eng.nodes[i].z_proto, pos_e0);
            eng.index_node_semantic(i);
        }
    }

    uint32_t fi = eng.spawn_frontier(FRONTIER_ACTIVE, S3_INVALID_SLOT, neg_e0, zero_v, neg_e0, 1ULL);
    PendingPredV3S p1{};
    eng.step_frontier(fi, 2ULL, 0ULL, true, &p1);
    bool unmatched_ok = (p1.committed == 1u && p1.resolved_node_key == KEY_NONE &&
                         eng.stats.unmatched_predictions >= 1u &&
                         eng.stats.nodes_sprouted_tentative >= 1u &&
                         vec_norm(p1.z_hat_h1) > 0.99f);

    // Revisit sprouted tentative node until it matures (useful_hits >= 3)
    for (uint64_t t = 4; t <= 12; t += 2) {
        eng.frontiers[fi].energy = 1.0f;
        eng.step_frontier(fi, t, 0ULL, true);
    }
    bool matured_ok = (eng.stats.nodes_matured >= 1u);

    tr.passed = unmatched_ok && matured_ok;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "unmatched=%llu sprouted=%llu matured=%llu",
                  (unsigned long long)eng.stats.unmatched_predictions,
                  (unsigned long long)eng.stats.nodes_sprouted_tentative,
                  (unsigned long long)eng.stats.nodes_matured);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T09: Protected One-Shot Delayed Grounding (Wrong/Dup/Expired + FreezeMask)
// ----------------------------------------------------------------------------
static TestResult run_t09_delayed_grounding_adversarial() {
    TestResult tr{"T09", "delayed_grounding_wrong_dup_expired_freeze", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 64, 32, 909ULL, nullptr);

    float zero_v[S3_DIM]{};
    uint32_t fi = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, zero_v, eng.nodes[0].z_proto, 10ULL);
    PendingPredV3S p1{};
    eng.step_frontier(fi, 10ULL, 777ULL, true, &p1);

    // 1. Wrong corr_id -> rejected
    OrganPacketV3S pkt_wrong{};
    pkt_wrong.corr_id = 999ULL;
    pkt_wrong.geom_key = eng.geom_meta.key;
    pkt_wrong.direction = 1u;
    pkt_wrong.obs_time = p1.expected_time;
    vec_copy(pkt_wrong.z_vec, p1.z_hat_h1);
    bool r_wrong = !eng.ingest_organ_packet(pkt_wrong);

    // 2. Valid corr_id within window -> accepted
    OrganPacketV3S pkt_ok = pkt_wrong;
    pkt_ok.corr_id = 777ULL;
    pkt_ok.z_vec[1] += 0.25f;
    vec_normalize(pkt_ok.z_vec);
    bool r_ok = eng.ingest_organ_packet(pkt_ok);

    // Snapshot immutable z_observed
    float z_obs_snap[S3_DIM]{};
    for (const auto& pp : eng.pending_preds) {
        if (pp.corr_id == 777ULL) { vec_copy(z_obs_snap, pp.z_observed); break; }
    }

    // 3. Duplicate corr_id -> rejected & z_observed unchanged
    OrganPacketV3S pkt_dup = pkt_ok;
    make_basis_vec(pkt_dup.z_vec, 15, 1.0f);
    bool r_dup = !eng.ingest_organ_packet(pkt_dup);
    bool immut_ok = true;
    for (const auto& pp : eng.pending_preds) {
        if (pp.corr_id == 777ULL) {
            if (vec_dist(z_obs_snap, pp.z_observed) > 1e-7f) immut_ok = false;
            break;
        }
    }

    // 4. Expired observation -> rejected
    PendingPredV3S p2{};
    eng.step_frontier(fi, 20ULL, 888ULL, true, &p2);
    OrganPacketV3S pkt_exp = pkt_ok;
    pkt_exp.corr_id = 888ULL;
    pkt_exp.obs_time = p2.expected_time + p2.accept_window + 10ULL;
    bool r_exp = !eng.ingest_organ_packet(pkt_exp);

    // 5. FreezeMask (FREEZE_GEOM | FREEZE_EDGES) prevents plasticity on valid grounding
    ControlDeltaV3S freeze_d{};
    freeze_d.op = SCTRL_SET_FREEZE;
    freeze_d.target_region = 0xFFFFFFFFu;
    freeze_d.mask_or_flag = FREEZE_GEOM | FREEZE_EDGES;
    eng.apply_control_delta(freeze_d);

    PendingPredV3S p3{};
    eng.step_frontier(fi, 30ULL, 889ULL, true, &p3);
    uint32_t ns3 = eng.find_node_by_key(p3.resolved_node_key);
    float z_before[S3_DIM]{}, dz_before[S3_DIM]{};
    if (ns3 != S3_INVALID_SLOT) {
        vec_copy(z_before, eng.nodes[ns3].z_proto);
        vec_copy(dz_before, eng.nodes[ns3].edges[0].delta_z);
    }
    OrganPacketV3S pkt_frz = pkt_ok;
    pkt_frz.corr_id = 889ULL;
    pkt_frz.obs_time = p3.expected_time;
    make_basis_vec(pkt_frz.z_vec, 20, 1.0f);
    eng.ingest_organ_packet(pkt_frz);
    bool freeze_ok = (ns3 == S3_INVALID_SLOT) ||
                     (vec_dist(z_before, eng.nodes[ns3].z_proto) < 1e-7f &&
                      vec_dist(dz_before, eng.nodes[ns3].edges[0].delta_z) < 1e-7f);

    // 6. Unbridged foreign-organ packet & NaN packet -> cleanly rejected
    OrganPacketV3S pkt_foreign{};
    pkt_foreign.corr_id = 777ULL;
    pkt_foreign.geom_key = eng.geom_meta.key;
    pkt_foreign.organ_space_key = GeometryKey{99u, 1u};
    pkt_foreign.needs_learned_bridge = 1u;
    pkt_foreign.direction = 1u;
    pkt_foreign.obs_time = p1.expected_time;
    vec_copy(pkt_foreign.z_vec, p1.z_hat_h1);
    bool r_foreign = !eng.ingest_organ_packet(pkt_foreign);

    OrganPacketV3S pkt_nan{};
    pkt_nan.corr_id = 777ULL;
    pkt_nan.geom_key = eng.geom_meta.key;
    pkt_nan.direction = 1u;
    pkt_nan.obs_time = p1.expected_time;
    vec_copy(pkt_nan.z_vec, p1.z_hat_h1);
    pkt_nan.z_vec[0] = std::numeric_limits<float>::quiet_NaN();
    bool r_nan = !eng.ingest_organ_packet(pkt_nan);

    // 7. Wrong prompt_profile_hash -> rejected
    PendingPredV3S p4{};
    eng.step_frontier(fi, 40ULL, 5555ULL, true, &p4);
    OrganPacketV3S pkt_bad_prof{};
    pkt_bad_prof.target_pred_key = p4.pred_key;
    pkt_bad_prof.target_horizon = 1u;
    pkt_bad_prof.prompt_profile_hash = eng.geom_meta.prompt_profile_hash ^ 0xDEADBEEFu;
    pkt_bad_prof.geom_key = eng.geom_meta.key;
    pkt_bad_prof.direction = 1u;
    pkt_bad_prof.obs_time = p4.expected_time;
    vec_copy(pkt_bad_prof.z_vec, p4.z_hat_h1);
    bool r_bad_prof = !eng.ingest_organ_packet(pkt_bad_prof);

    // 8. Wrong target_horizon (h=2 on h=1 pred, and h=3 > 2) -> rejected
    OrganPacketV3S pkt_bad_h2 = pkt_bad_prof;
    pkt_bad_h2.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    pkt_bad_h2.target_horizon = 2u;
    bool r_bad_h2 = !eng.ingest_organ_packet(pkt_bad_h2);

    OrganPacketV3S pkt_bad_h3 = pkt_bad_h2;
    pkt_bad_h3.target_horizon = 3u;
    bool r_bad_h3 = !eng.ingest_organ_packet(pkt_bad_h3);

    // 9. Ambiguous legacy corr_id (>1 PEND_COMMITTED sharing corr_id=5555ULL) -> rejected,
    //    while exact target_pred_key grounds cleanly!
    PendingPredV3S p5{};
    eng.step_frontier(fi, 41ULL, 5555ULL, true, &p5);
    OrganPacketV3S pkt_ambig{};
    pkt_ambig.corr_id = 5555ULL;
    pkt_ambig.target_pred_key = KEY_NONE;
    pkt_ambig.target_horizon = 1u;
    pkt_ambig.prompt_profile_hash = eng.geom_meta.prompt_profile_hash;
    pkt_ambig.geom_key = eng.geom_meta.key;
    pkt_ambig.direction = 1u;
    pkt_ambig.obs_time = p4.expected_time;
    vec_copy(pkt_ambig.z_vec, p4.z_hat_h1);
    bool r_ambig = !eng.ingest_organ_packet(pkt_ambig);

    OrganPacketV3S pkt_exact = pkt_ambig;
    pkt_exact.target_pred_key = p4.pred_key;
    bool r_exact_key = eng.ingest_organ_packet(pkt_exact);

    tr.passed = r_wrong && r_ok && r_dup && immut_ok && r_exp && freeze_ok &&
                r_foreign && r_nan && r_bad_prof && r_bad_h2 && r_bad_h3 && r_ambig && r_exact_key &&
                (eng.stats.evid_rejected_wrong == 7u) &&
                (eng.stats.evid_rejected_dup == 1u) &&
                (eng.stats.evid_rejected_expired == 1u) &&
                (eng.stats.outcomes_grounded == 3u);
    char buf[300];
    std::snprintf(buf, sizeof(buf),
                  "grounded=%llu rej_wrong=%llu rej_dup=%llu rej_exp=%llu immut=%d freeze=%d prof=%d h2=%d ambig=%d exact=%d",
                  (unsigned long long)eng.stats.outcomes_grounded,
                  (unsigned long long)eng.stats.evid_rejected_wrong,
                  (unsigned long long)eng.stats.evid_rejected_dup,
                  (unsigned long long)eng.stats.evid_rejected_expired,
                  int(immut_ok), int(freeze_ok), int(r_bad_prof), int(r_bad_h2 && r_bad_h3),
                  int(r_ambig), int(r_exact_key));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T10: Endogenous Silence (I_ext = 0 -> Zero Fabricated Ground Truth)
// ----------------------------------------------------------------------------
static TestResult run_t10_endogenous_silence() {
    TestResult tr{"T10", "endogenous_silence_zero_fabricated_truth", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 64, 32, 1010ULL, nullptr);

    float zero_v[S3_DIM]{};
    uint32_t fi = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, zero_v, eng.nodes[0].z_proto, 1ULL);
    eng.frontiers[fi].energy = 0.25f;

    for (uint64_t t = 1; t <= 40; ++t) {
        eng.step_silence(t);
    }

    tr.passed = (eng.stats.silence_transitions > 0u) &&
                (eng.stats.outcomes_grounded == 0u) &&
                (eng.frontiers[fi].status == FRONTIER_QUIESCENT);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "silence_trans=%llu grounded=%llu final_status=%u",
                  (unsigned long long)eng.stats.silence_transitions,
                  (unsigned long long)eng.stats.outcomes_grounded,
                  eng.frontiers[fi].status);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T11: Decoupled Timing, Independent Weak Branches & True 2-Parent Convergence
// ----------------------------------------------------------------------------
static TestResult run_t11_timing_weak_and_convergence() {
    TestResult tr{"T11", "decoupled_timing_weak_branches_and_dag_convergence", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(64, 16, 128, 64, 1111ULL, nullptr);

    // 1. Decoupled timing via SCTRL_SET_TIMING
    ControlDeltaV3S td{};
    td.op = SCTRL_SET_TIMING;
    td.target_region = 0xFFFFFFFFu;
    td.values[0] = 1.0f; // cadence_dt
    td.values[1] = 2.5f; // tau_sens
    td.values[2] = 0.7f; // omega_phase
    eng.apply_control_delta(td);

    float zero_v[S3_DIM]{};
    uint32_t f_main = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, zero_v, eng.nodes[0].z_proto, 1ULL);
    bool timing_ok = (std::fabs(eng.frontiers[f_main].cadence_dt - 1.0f) < 1e-5f &&
                      std::fabs(eng.frontiers[f_main].tau_sens - 2.5f) < 1e-5f &&
                      std::fabs(eng.frontiers[f_main].omega_phase - 0.7f) < 1e-5f);

    // Boost fork_bias so primary forks a weak branch at slower cadence
    eng.regions[0].mod_vec[4] = 1.5f;
    eng.step_frontier(f_main, 1ULL, 0ULL, true);

    uint32_t f_weak = S3_INVALID_SLOT;
    for (uint32_t i = 0; i < eng.num_frontiers; ++i) {
        if (eng.frontiers[i].status == FRONTIER_WEAK) { f_weak = i; break; }
    }
    bool weak_spawned = (f_weak != S3_INVALID_SLOT && eng.stats.weak_branches_spawned >= 1u);

    // Advance clock for 12 ticks: weak branch has 2.5x slower cadence so fewer steps!
    for (uint64_t t = 2; t <= 13; ++t) {
        eng.frontiers[f_main].energy = 1.0f;
        if (f_weak != S3_INVALID_SLOT) eng.frontiers[f_weak].energy = 0.8f;
        for (uint32_t i = 0; i < eng.num_frontiers; ++i) eng.step_frontier(i, t, 0ULL, false);
    }
    bool cadence_diff_ok = weak_spawned &&
                           (eng.frontiers[f_main].steps_done > eng.frontiers[f_weak].steps_done) &&
                           (eng.frontiers[f_weak].steps_done >= 1u);

    // 2. True 2-parent DAG convergence between two independent trajectories
    //    Give f_b nonzero velocity so its published activation genuinely contributes to f_a's weighted_vel!
    float vel_b[S3_DIM]{};
    make_basis_vec(vel_b, 5, 0.55f);
    uint32_t f_a = eng.spawn_frontier(FRONTIER_ACTIVE, 2u, eng.nodes[2].z_proto, zero_v, eng.nodes[2].z_proto, 20ULL);
    uint32_t f_b = eng.spawn_frontier(FRONTIER_ACTIVE, 2u, eng.nodes[2].z_proto, vel_b,  eng.nodes[2].z_proto, 20ULL);
    eng.step_frontier(f_a, 20ULL, 0ULL, true);
    eng.step_frontier(f_b, 20ULL, 0ULL, true);
    // Snapshot parents before convergence step
    ActKey pa_before = eng.frontiers[f_a].head_ref.expected_key;
    ActKey pb_before = eng.frontiers[f_b].head_ref.expected_key;
    ActRecordV3S pa_rec{}, pb_rec{};
    eng.resolve_hot_ref(eng.frontiers[f_a].head_ref, &pa_rec, nullptr, false);
    eng.resolve_hot_ref(eng.frontiers[f_b].head_ref, &pb_rec, nullptr, false);

    // Step f_a: f_b's published head genuinely contributes nonzero weight to weighted_vel BEFORE forecasting
    eng.step_frontier(f_a, 22ULL, 0ULL, true);

    ActRecordV3S conv_rec{};
    eng.resolve_hot_ref(eng.frontiers[f_a].head_ref, &conv_rec, nullptr, false);
    bool conv_ok = ((conv_rec.provenance & PROV_CONVERGENCE) != 0u) &&
                   (conv_rec.parent_a != KEY_NONE && conv_rec.parent_b != KEY_NONE) &&
                   (conv_rec.parent_a != conv_rec.parent_b) &&
                   (eng.stats.convergences_created >= 1u);

    // Verify neither parent was mutated
    ActRecordV3S pa_after{}, pb_after{};
    eng.resolve_act_key(pa_before, &pa_after, nullptr, false);
    eng.resolve_act_key(pb_before, &pb_after, nullptr, false);
    bool parents_immut = (pa_after.parent_b == pa_rec.parent_b && pb_after.parent_b == pb_rec.parent_b);

    // 3. Adversarial check: close proximity WITHOUT causal contribution -> parent_b MUST be KEY_NONE!
    ContinuumV3SRefEngine eng_prox;
    eng_prox.init(32, 8, 64, 32, 1112ULL, nullptr);
    uint32_t fp_a = eng_prox.spawn_frontier(FRONTIER_ACTIVE, 2u, eng_prox.nodes[2].z_proto, zero_v, eng_prox.nodes[2].z_proto, 1ULL);
    uint32_t fp_b = eng_prox.spawn_frontier(FRONTIER_ACTIVE, 2u, eng_prox.nodes[2].z_proto, vel_b,  eng_prox.nodes[2].z_proto, 1ULL);
    eng_prox.step_frontier(fp_a, 1ULL, 0ULL, true);
    eng_prox.step_frontier(fp_b, 1ULL, 0ULL, true);
    vec_copy(eng_prox.frontiers[fp_b].z_head, eng_prox.frontiers[fp_a].z_head);
    eng_prox.ablation.disable_other_traj_hist = 1u; // identical position, zero causal contribution!
    eng_prox.step_frontier(fp_a, 3ULL, 0ULL, true);
    ActRecordV3S prox_rec{};
    eng_prox.resolve_hot_ref(eng_prox.frontiers[fp_a].head_ref, &prox_rec, nullptr, false);
    bool no_spurious_conv = (prox_rec.parent_b == KEY_NONE) &&
                            ((prox_rec.provenance & PROV_CONVERGENCE) == 0u);

    tr.passed = timing_ok && weak_spawned && cadence_diff_ok && conv_ok && parents_immut && no_spurious_conv;
    char buf[240];
    std::snprintf(buf, sizeof(buf), "timing=%d weak=%d main_steps=%u weak_steps=%u conv=%d immut=%d no_prox_conv=%d",
                  int(timing_ok), int(weak_spawned),
                  eng.frontiers[f_main].steps_done,
                  weak_spawned ? eng.frontiers[f_weak].steps_done : 0u,
                  int(conv_ok), int(parents_immut), int(no_spurious_conv));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T12: Read-Only Retrospective Reactivation & Explicit EXPIRED Miss
// ----------------------------------------------------------------------------
static TestResult run_t12_retrospective_reactivation() {
    TestResult tr{"T12", "retrospective_reactivation_and_expired_miss", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 16, 16, 16, 1212ULL, nullptr);

    float zero_v[S3_DIM]{};
    uint32_t fi = eng.spawn_frontier(FRONTIER_ACTIVE, 0u, eng.nodes[0].z_proto, zero_v, eng.nodes[0].z_proto, 1ULL);
    PendingPredV3S p1{};
    eng.step_frontier(fi, 1ULL, 1201ULL, true, &p1);

    // Snapshot original activation before contradiction
    ActRecordV3S orig_act{};
    eng.resolve_act_key(p1.source_act_key, &orig_act, nullptr, false);

    // Contradictory observation (-z_hat_h1 -> L2 = 2.0 >> retro_thresh)
    OrganPacketV3S contra{};
    contra.corr_id = 1201ULL;
    contra.geom_key = eng.geom_meta.key;
    contra.direction = 1u;
    contra.obs_time = p1.expected_time;
    for (uint32_t d = 0; d < S3_DIM; ++d) contra.z_vec[d] = -p1.z_hat_h1[d];
    eng.ingest_organ_packet(contra);

    // Verify FRONTIER_RETRO spawned AND original activation immutable
    ActRecordV3S after_act{};
    eng.resolve_act_key(p1.source_act_key, &after_act, nullptr, false);
    bool orig_immut = (vec_dist(orig_act.z_visit, after_act.z_visit) < 1e-7f &&
                       orig_act.evid_key == after_act.evid_key);
    bool retro_ok = (eng.stats.retro_branches_created >= 1u) && orig_immut;

    // Part B: Expired ancestor miss -> retro_expired_misses++
    ActRecordV3S low_anc{};
    low_anc.orig_geom_key = eng.geom_meta.key;
    low_anc.provenance = PROV_IMAGINED;
    low_anc.salience = 0.05f;
    make_basis_vec(low_anc.z_visit, 5);
    HotRef exp_ref = eng.publish_activation(low_anc, true);
    for (int i = 0; i < 32; ++i) {
        ActRecordV3S n{};
        n.orig_geom_key = eng.geom_meta.key;
        n.provenance = PROV_IMAGINED;
        n.salience = 0.05f;
        make_basis_vec(n.z_visit, uint32_t((i + 6) % S3_DIM));
        eng.publish_activation(n, true);
    }

    PendingPredV3S p2{};
    eng.step_frontier(fi, 5ULL, 1202ULL, true, &p2);
    // Point committed pending prediction's source_act_key to the expired activation
    for (auto& pp : eng.pending_preds) {
        if (pp.corr_id == 1202ULL) { pp.source_act_key = exp_ref.expected_key; break; }
    }
    OrganPacketV3S contra2 = contra;
    contra2.corr_id = 1202ULL;
    contra2.obs_time = p2.expected_time;
    for (uint32_t d = 0; d < S3_DIM; ++d) contra2.z_vec[d] = -p2.z_hat_h1[d];
    eng.ingest_organ_packet(contra2);

    bool miss_ok = (eng.stats.retro_expired_misses >= 1u);

    tr.passed = retro_ok && miss_ok;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "retro_created=%llu orig_immut=%d retro_expired_misses=%llu",
                  (unsigned long long)eng.stats.retro_branches_created, int(orig_immut),
                  (unsigned long long)eng.stats.retro_expired_misses);
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T13: Morphogenesis Prune & NodeRemapRecord Preserving Immutable orig_node_key
// ----------------------------------------------------------------------------
static TestResult run_t13_prune_remap_immutable_orig_key() {
    TestResult tr{"T13", "morphogenesis_prune_remap_immutable_orig_key", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(16, 8, 64, 32, 1313ULL, nullptr);

    NodeKey key_a = eng.nodes[0].node_key;
    NodeKey key_b = eng.nodes[1].node_key;

    ActRecordV3S rec{};
    rec.orig_node_key = key_a;
    rec.orig_geom_key = eng.geom_meta.key;
    rec.provenance = PROV_OBSERVED;
    rec.salience = 0.85f;
    vec_copy(rec.z_visit, eng.nodes[0].z_proto);
    HotRef href = eng.publish_activation(rec, true);

    // Prune & remap node 0 -> node 1
    bool pruned = eng.prune_and_remap_node(0u, 1u, 50ULL);
    bool remap_recorded = (!eng.remaps.empty() && eng.remaps.back().old_key == key_a &&
                           eng.remaps.back().new_key == key_b);

    // Fill all empty slots so sprouting reuses pruned slot 0
    for (uint32_t i = 0; i < eng.num_nodes; ++i) {
        if (eng.nodes[i].maturity == NODE_EMPTY) eng.nodes[i].maturity = NODE_MATURE;
    }
    float new_z[S3_DIM];
    make_basis_vec(new_z, 9, 1.0f);
    uint32_t reused = eng.sprout_tentative_node(new_z, eng.geom_meta.key, 0u);
    bool reused_ok = (reused == 0u && eng.nodes[0].node_key != key_a);

    // Historical activation MUST still have orig_node_key == key_a!
    ActRecordV3S resolved{};
    ResolveStatus st = eng.resolve_hot_ref(href, &resolved);
    bool orig_preserved = (st == RESOLVE_EXACT && resolved.orig_node_key == key_a);

    tr.passed = pruned && remap_recorded && reused_ok && orig_preserved;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "pruned=%d remap=%d reused_slot=%u orig_preserved=%d",
                  int(pruned), int(remap_recorded), reused, int(orig_preserved));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T14: 6D Modulation Effect & Verified Design D MicroProgramV3S Rejection
// ----------------------------------------------------------------------------
static TestResult run_t14_modulation_and_microprogram_verify() {
    TestResult tr{"T14", "modulation_effect_and_microprogram_verification", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 64, 32, 1414ULL, nullptr);

    // 1. Invalid MicroProgramV3S (bad opcode + 2 SMOP_EMIT_ACT) -> MUST reject!
    ControlDeltaV3S bad_d{};
    bad_d.op = SCTRL_SWAP_PROGRAM;
    bad_d.target_region = 0u;
    bad_d.custom_prog = make_default_program_s3(5u, 2u);
    bad_d.custom_prog.code[1].opcode = 99u; // invalid opcode
    bool rej1 = !eng.apply_control_delta(bad_d);

    ControlDeltaV3S bad_d2 = bad_d;
    bad_d2.custom_prog = make_default_program_s3(5u, 2u);
    bad_d2.custom_prog.code[1].opcode = SMOP_EMIT_ACT; // duplicate emit
    bool rej2 = !eng.apply_control_delta(bad_d2);

    // 2. Valid custom MicroProgramV3S + 6D modulation -> measurable behavioral change
    auto run_with = [&](bool custom) -> std::pair<PendingPredV3S, uint64_t> {
        ContinuumV3SRefEngine e;
        e.init(32, 8, 64, 32, 1414ULL, nullptr);
        float v[S3_DIM];
        make_basis_vec(v, 3, 0.8f);
        uint32_t fi = e.spawn_frontier(FRONTIER_ACTIVE, 0u, e.nodes[0].z_proto, v, e.nodes[0].z_proto, 1ULL);
        if (custom) {
            ControlDeltaV3S gd{};
            gd.op = SCTRL_SWAP_PROGRAM;
            gd.target_region = 0xFFFFFFFFu;
            gd.custom_prog = make_default_program_s3(6u, 2u);
            gd.custom_prog.vel_weight = 0.90f;
            gd.custom_prog.cadence_scale = 2.5f;
            e.apply_control_delta(gd);

            ControlDeltaV3S md{};
            md.op = SCTRL_SET_MODULATION;
            md.target_region = 0xFFFFFFFFu;
            md.values[0] = 2.0f; md.values[1] = 0.05f; md.values[2] = 0.5f;
            md.values[3] = 1.5f; md.values[4] = 0.1f;  md.values[5] = 0.8f;
            e.apply_control_delta(md);
        }
        PendingPredV3S p{};
        e.step_frontier(fi, 2ULL, 0ULL, true, &p);
        return {p, e.frontiers[fi].next_ready_time};
    };

    auto [p_def, t_def] = run_with(false);
    auto [p_cus, t_cus] = run_with(true);
    float l2_shift = vec_dist(p_def.z_hat_h1, p_cus.z_hat_h1);
    bool beh_ok = (l2_shift > 1e-3f && t_cus != t_def);

    // 3. Genuine code[] execution: omitting SMOP_EMIT_ACT omits activation publication
    ContinuumV3SRefEngine e_no_emit;
    e_no_emit.init(32, 8, 64, 32, 1414ULL, nullptr);
    float v0[S3_DIM]{};
    uint32_t fi_ne = e_no_emit.spawn_frontier(FRONTIER_ACTIVE, 0u, e_no_emit.nodes[0].z_proto, v0, e_no_emit.nodes[0].z_proto, 1ULL);
    ControlDeltaV3S ne_d{};
    ne_d.op = SCTRL_SWAP_PROGRAM;
    ne_d.target_region = 0xFFFFFFFFu;
    ne_d.custom_prog = make_default_program_s3(7u, 2u);
    ne_d.custom_prog.code[4].opcode = SMOP_NOP; // replace SMOP_EMIT_ACT with SMOP_NOP
    bool ne_swap_ok = e_no_emit.apply_control_delta(ne_d);
    e_no_emit.step_frontier(fi_ne, 2ULL, 0ULL, true);
    bool omit_emit_ok = ne_swap_ok && (e_no_emit.stats.published_activations == 0u) &&
                        (e_no_emit.stats.predictions_committed == 1u);

    tr.passed = rej1 && rej2 && (eng.stats.invalid_prog_rejected == 2u) && beh_ok && omit_emit_ok;
    char buf[220];
    std::snprintf(buf, sizeof(buf), "rej=%llu l2_shift=%.4f next_t_def=%llu next_t_cus=%llu omit_emit=%d",
                  (unsigned long long)eng.stats.invalid_prog_rejected, l2_shift,
                  (unsigned long long)t_def, (unsigned long long)t_cus, int(omit_emit_ok));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T15: Offline Orthogonal GeometryBridge Migration (Real CLIP Held-Out Recall)
// ----------------------------------------------------------------------------
static TestResult run_t15_geometry_bridge(const ClipEmbeddingDataset& ds, bool clip_loaded,
                                          float& out_knn_recall, float& out_rel_cos) {
    TestResult tr{"T15", "offline_orthogonal_geometry_bridge", false, ""};
    const uint32_t N_ANCH = 160u;
    const uint32_t N_HELD = 160u;
    std::vector<float> src_all((N_ANCH + N_HELD) * S3_DIM, 0.0f);

    uint64_t rng = 0x1515ABCDULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return float(int32_t(rng >> 33)) / float(1u << 30) - 1.0f;
    };

    if (clip_loaded && ds.n >= N_ANCH + N_HELD) {
        std::memcpy(src_all.data(), ds.proj_vecs.data(), src_all.size() * sizeof(float));
    } else {
        for (uint32_t i = 0; i < N_ANCH + N_HELD; ++i) {
            for (uint32_t d = 0; d < S3_DIM; ++d) src_all[size_t(i) * S3_DIM + d] = next_f();
            vec_normalize(&src_all[size_t(i) * S3_DIM]);
        }
    }

    // Construct a deterministic 32x32 random orthogonal matrix Q via Gram-Schmidt
    float Q[S3_DIM][S3_DIM]{};
    for (uint32_t i = 0; i < S3_DIM; ++i) {
        for (uint32_t j = 0; j < S3_DIM; ++j) Q[i][j] = next_f();
        for (uint32_t k = 0; k < i; ++k) {
            float dot = vec_dot(Q[i], Q[k]);
            for (uint32_t j = 0; j < S3_DIM; ++j) Q[i][j] -= dot * Q[k][j];
        }
        vec_normalize(Q[i]);
    }

    std::vector<float> dst_all((N_ANCH + N_HELD) * S3_DIM, 0.0f);
    for (uint32_t i = 0; i < N_ANCH + N_HELD; ++i) {
        const float* x = &src_all[size_t(i) * S3_DIM];
        float* y = &dst_all[size_t(i) * S3_DIM];
        for (uint32_t r = 0; r < S3_DIM; ++r) y[r] = vec_dot(Q[r], x);
        vec_normalize(y);
    }

    GeometryBridge br = fit_orthogonal_bridge(
        src_all.data(), dst_all.data(), N_ANCH,
        src_all.data() + size_t(N_ANCH) * S3_DIM,
        dst_all.data() + size_t(N_ANCH) * S3_DIM, N_HELD,
        GeometryKey{1u, 1u}, GeometryKey{2u, 1u});

    out_knn_recall = br.heldout_knn_recall;
    out_rel_cos    = br.heldout_rel_disp_cos;

    // Also verify unmigrated cross-geometry packet is strictly rejected
    ContinuumV3SRefEngine eng;
    eng.init(32, 8, 32, 32, 1515ULL, clip_loaded ? &ds : nullptr);
    OrganPacketV3S wrong_geom{};
    wrong_geom.geom_key = GeometryKey{2u, 1u};
    wrong_geom.direction = 0u;
    bool geom_guard_ok = !eng.ingest_organ_packet(wrong_geom);

    tr.passed = (br.valid == 1u) && (br.heldout_knn_recall >= 0.95f) &&
                (br.heldout_rel_disp_cos >= 0.99f) && geom_guard_ok;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "heldout_knn_recall=%.4f heldout_rel_disp_cos=%.4f geom_guard=%d",
                  br.heldout_knn_recall, br.heldout_rel_disp_cos, int(geom_guard_ok));
    tr.detail = buf;
    return tr;
}

// ----------------------------------------------------------------------------
// T16: Coherent-Cut SC19V4S Save/Restore, Malformed Reject & Resident Smoke
// ----------------------------------------------------------------------------
static TestResult run_t16_checkpoint_and_resident_smoke(const ClipEmbeddingDataset* ds) {
    TestResult tr{"T16", "sc19v4s_checkpoint_malformed_reject_and_resident_smoke", false, ""};
    ContinuumV3SRefEngine eng;
    eng.init(128, 32, 64, 64, 1616ULL, ds);

    // Seed 6 active frontiers across tiles/regions
    float zero_v[S3_DIM]{};
    for (uint32_t k = 0; k < 6u; ++k) {
        uint32_t ns = (k * 17u) % 96u;
        eng.spawn_frontier(FRONTIER_ACTIVE, ns, eng.nodes[ns].z_proto, zero_v, eng.nodes[ns].z_proto, 1ULL);
    }

    // Short resident smoke: 120 clock ticks with mixed sensory, grounding, silence, rare & remap
    uint64_t saved_corr_id = 0ULL;
    uint64_t saved_exp_t = 0ULL;
    float saved_z_hat[S3_DIM]{};

    for (uint64_t t = 1; t <= 120; ++t) {
        if (t % 25 == 0) {
            OrganPacketV3S sp{};
            sp.geom_key = eng.geom_meta.key;
            sp.direction = 0u;
            sp.is_rare_exception = (t == 50) ? 1u : 0u;
            sp.obs_time = t;
            vec_copy(sp.z_vec, eng.nodes[(t * 3u) % 96u].z_proto);
            make_basis_vec(sp.vel_obs, uint32_t(t % S3_DIM), 0.3f);
            eng.ingest_organ_packet(sp);
        } else if (t == 120) {
            OrganPacketV3S wake{};
            wake.origin_traj_key = eng.frontiers[0].traj_key;
            wake.geom_key = eng.geom_meta.key;
            wake.direction = 0u;
            wake.obs_time = t;
            vec_copy(wake.z_vec, eng.nodes[0].z_proto);
            make_basis_vec(wake.vel_obs, 2u, 0.25f);
            eng.ingest_organ_packet(wake);
            PendingPredV3S pp{};
            if (eng.step_frontier(0u, t, 161601ULL, true, &pp)) {
                saved_corr_id = 161601ULL;
                saved_exp_t = pp.expected_time;
                vec_copy(saved_z_hat, pp.z_hat_h1);
            }
        } else {
            eng.step_silence(t);
        }
        if (t == 60) {
            eng.prune_and_remap_node(10u, 11u, t);
        }
    }

    const std::string ckpt_path = "/tmp/so19_v3s_t16_smoke.sc19v4s";
    bool save_ok = eng.save_sc19v4s(ckpt_path);

    // Load into fresh engine & verify exact preservation
    ContinuumV3SRefEngine restored;
    bool load_ok = restored.load_sc19v4s(ckpt_path);
    bool match_ok = load_ok &&
                    (restored.stats.useful_transitions == eng.stats.useful_transitions) &&
                    (restored.stats.protected_rare_saved == eng.stats.protected_rare_saved) &&
                    (restored.remaps.size() == eng.remaps.size()) &&
                    (restored.world_cursor == eng.world_cursor) &&
                    (restored.stats.finite_ok == 1u);

    // Verify pending prediction survived save/restore and grounds cleanly!
    bool post_ground_ok = false;
    if (match_ok && saved_corr_id != 0ULL) {
        OrganPacketV3S gp{};
        gp.corr_id = saved_corr_id;
        gp.geom_key = restored.geom_meta.key;
        gp.direction = 1u;
        gp.obs_time = saved_exp_t;
        vec_copy(gp.z_vec, saved_z_hat);
        post_ground_ok = restored.ingest_organ_packet(gp);
    }

    // Adversarial checkpoint rejections: (1) bit-flip, (2) truncated, (3) bad magic
    std::ifstream in(ckpt_path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();

    auto write_bytes = [](const std::string& p, const uint8_t* data, size_t len) {
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(data), std::streamsize(len));
    };

    bool rej_corrupt = false, rej_trunc = false, rej_magic = false, rej_hdr_tamper = false;
    if (raw.size() > sizeof(Sc19V4SHeader) + 32) {
        // 1. Corrupted payload byte (FNV-1a64 mismatch)
        auto corrupt = raw;
        corrupt[sizeof(Sc19V4SHeader) + 17] ^= 0x5Au;
        write_bytes("/tmp/so19_v3s_bad_corrupt.sc19v4s", corrupt.data(), corrupt.size());
        ContinuumV3SRefEngine e1;
        rej_corrupt = !e1.load_sc19v4s("/tmp/so19_v3s_bad_corrupt.sc19v4s");

        // 2. Truncated file
        write_bytes("/tmp/so19_v3s_bad_trunc.sc19v4s", raw.data(), raw.size() - 64);
        ContinuumV3SRefEngine e2;
        rej_trunc = !e2.load_sc19v4s("/tmp/so19_v3s_bad_trunc.sc19v4s");

        // 3. Bad magic
        auto badm = raw;
        badm[0] ^= 0xFFu;
        write_bytes("/tmp/so19_v3s_bad_magic.sc19v4s", badm.data(), badm.size());
        ContinuumV3SRefEngine e3;
        rej_magic = !e3.load_sc19v4s("/tmp/so19_v3s_bad_magic.sc19v4s");

        // 4. Header tampering (world_cursor bit-flip with intact magic & payload)
        auto badh = raw;
        size_t wc_off = offsetof(Sc19V4SHeader, world_cursor);
        badh[wc_off] ^= 0x01u;
        write_bytes("/tmp/so19_v3s_bad_hdr.sc19v4s", badh.data(), badh.size());
        ContinuumV3SRefEngine e4;
        rej_hdr_tamper = !e4.load_sc19v4s("/tmp/so19_v3s_bad_hdr.sc19v4s");
    }

    // 5. Atomic save on bad path fails cleanly & leaves last good checkpoint intact
    bool bad_path_fail = !eng.save_sc19v4s("/nonexistent_dir_so19_v3s_atomic/bad.sc19v4s");
    ContinuumV3SRefEngine still_good;
    bool good_intact = bad_path_fail && still_good.load_sc19v4s(ckpt_path) &&
                       (still_good.world_cursor == eng.world_cursor);

    tr.passed = save_ok && match_ok && post_ground_ok && rej_corrupt && rej_trunc && rej_magic && rej_hdr_tamper && good_intact;
    char buf[280];
    std::snprintf(buf, sizeof(buf),
                  "trans=%llu finite=%u save=%d load=%d post_ground=%d rej(corrupt=%d,trunc=%d,magic=%d,hdr=%d) atomic_intact=%d",
                  (unsigned long long)eng.stats.useful_transitions, eng.stats.finite_ok,
                  int(save_ok), int(match_ok), int(post_ground_ok),
                  int(rej_corrupt), int(rej_trunc), int(rej_magic), int(rej_hdr_tamper), int(good_intact));
    tr.detail = buf;
    return tr;
}

int main(int argc, char** argv) {
    std::string clip_path = "/Users/olostan/.cache/synaptic-continuum/so10_e35_cifar100/pixel_single_zca.bin";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--clip-bin") == 0) {
            clip_path = argv[i + 1];
        }
    }

    ClipEmbeddingDataset ds{};
    bool clip_loaded = false;
    T07Metrics t07m{};
    float bridge_knn = 0.0f, bridge_cos = 0.0f;

    std::vector<TestResult> results;
    results.reserve(16);
    results.push_back(run_t01_clip_ingress(clip_path, ds, clip_loaded));
    const ClipEmbeddingDataset* ds_ptr = clip_loaded ? &ds : nullptr;
    results.push_back(run_t02_logical_keys());
    results.push_back(run_t03_hotref_zero_aliasing());
    results.push_back(run_t04_multitier_memory());
    results.push_back(run_t05_node_hist_utility());
    results.push_back(run_t06_cross_tile_semantic_lsh(ds_ptr));
    results.push_back(run_t07_causal_history_ablation(ds_ptr, t07m));
    results.push_back(run_t08_unmatched_and_maturation());
    results.push_back(run_t09_delayed_grounding_adversarial());
    results.push_back(run_t10_endogenous_silence());
    results.push_back(run_t11_timing_weak_and_convergence());
    results.push_back(run_t12_retrospective_reactivation());
    results.push_back(run_t13_prune_remap_immutable_orig_key());
    results.push_back(run_t14_modulation_and_microprogram_verify());
    results.push_back(run_t15_geometry_bridge(ds, clip_loaded, bridge_knn, bridge_cos));
    results.push_back(run_t16_checkpoint_and_resident_smoke(ds_ptr));

    int passed_count = 0;
    for (const auto& r : results) if (r.passed) ++passed_count;

    // Emit clean JSON report
    std::printf("{\n");
    std::printf("  \"suite\": \"so19_v3s_acceptance\",\n");
    std::printf("  \"clip_bin\": \"%s\",\n", json_escape(clip_path).c_str());
    std::printf("  \"clip_loaded\": %s,\n", clip_loaded ? "true" : "false");
    std::printf("  \"passed\": %d,\n", passed_count);
    std::printf("  \"total\": %zu,\n", results.size());
    std::printf("  \"all_passed\": %s,\n", (passed_count == int(results.size())) ? "true" : "false");
    std::printf("  \"metrics\": {\n");
    std::printf("    \"proj_knn_recall\": %.6f,\n", clip_loaded ? ds.meta.proj_knn_recall : 0.0f);
    std::printf("    \"rel_unrel_sep\": %.6f,\n", clip_loaded ? ds.meta.rel_unrel_sep : 0.0f);
    std::printf("    \"causal_ablation_l2\": {\n");
    std::printf("      \"own_hist\": %.6f,\n", t07m.l2_own);
    std::printf("      \"nearby_hist\": %.6f,\n", t07m.l2_nearby);
    std::printf("      \"other_traj_hist\": %.6f,\n", t07m.l2_other);
    std::printf("      \"cold_hist\": %.6f,\n", t07m.l2_cold);
    std::printf("      \"shuffle_hist\": %.6f,\n", t07m.l2_shuffle);
    std::printf("      \"h2_vs_linear\": %.6f,\n", t07m.l2_h2_vs_linear);
    std::printf("      \"env_likelihood_vs_priority\": %.6f\n", t07m.env_vs_prio_diff);
    std::printf("    },\n");
    std::printf("    \"bridge_heldout_knn_recall\": %.6f,\n", bridge_knn);
    std::printf("    \"bridge_heldout_rel_disp_cos\": %.6f\n", bridge_cos);
    std::printf("  },\n");
    std::printf("  \"tests\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf("    {\"id\": \"%s\", \"name\": \"%s\", \"passed\": %s, \"detail\": \"%s\"}%s\n",
                    r.id.c_str(), r.name.c_str(), r.passed ? "true" : "false",
                    json_escape(r.detail).c_str(), (i + 1 < results.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");

    return (passed_count == int(results.size())) ? 0 : 1;
}
