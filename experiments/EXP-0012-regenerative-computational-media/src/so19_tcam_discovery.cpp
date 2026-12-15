// SO-19 Family A Discovery: TCAM (Trajectory-Centric Associative Morphogenesis)
// Compares TCAM against fair baselines (BASE_FLAT_KNN, BASE_BAYES_SMOOTHER)
// and ablations (TCAM_NO_SPATIAL, TCAM_NO_REVERSE, TCAM_NO_CONSOL),
// plus a 5-arm Endogenous Quiet Yield Factorial from an identical checkpoint.
//
// Strict epistemic boundary: agents only ever receive AgentInput (never EvalTruth).
// Discovery seed band: 230101..230104.

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace so19_tcam {

using namespace so19;

// ============================================================================
// Common Agent Interface
// ============================================================================
struct IAgent {
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) = 0;
    virtual void observe(const AgentInput& full_input, uint64_t tick) = 0;
    virtual void quiet_step(uint64_t tick) = 0;
    virtual AgentStats stats() const = 0;
};

template <int N>
inline float sq_dist(const std::array<float, N>& a, const std::array<float, N>& b) {
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

// ============================================================================
// Family A: TCAM (Trajectory-Centric Associative Morphogenesis)
// ============================================================================
struct TCAMConfig {
    bool use_spatial_neigh = true;   // false -> TCAM_NO_SPATIAL (K_NEIGH = 1)
    bool use_reverse_rev = true;     // false -> TCAM_NO_REVERSE
    bool use_quiet_consol = true;    // false -> TCAM_NO_CONSOL
    bool quiet_freeze_plast = false; // true -> FROZEN_PLAST_STRUCT
    bool quiet_conv_replay = false;  // true -> CONVENTIONAL_REPLAY (uniform FIFO, W_loc only)
};

class TCAMAgent : public IAgent {
public:
    static constexpr int MAX_EVENTS = 2048;
    static constexpr int MAX_OBS_EVENTS = 1792; // [0..1791] reserved for OBSERVED/INFERRED
    static constexpr int MAX_IMG_SLOTS = 256;   // [1792..2047] reserved for IMAGINED (never overwrites OBSERVED!)
    static constexpr int N_0 = 4;
    static constexpr int N_MAX = 128;
    static constexpr int K_NEIGH = 4;
    static constexpr int NODE_LIST_CAP = 32;
    static constexpr int MAX_EXCEPTIONS = 64;
    static constexpr int MAX_CAND = 128;
    static constexpr int K_FAC = 6; // Adaptive sensory factor subspace capacity

    enum Provenance : uint8_t {
        PROV_OBSERVED = 0,
        PROV_INFERRED = 1,
        PROV_IMAGINED = 2
    };

    // Bounded SoA Causal Event DAG Slab
    struct EventSlab {
        std::array<uint32_t, MAX_EVENTS> node_id{};
        std::array<int32_t, MAX_EVENTS> parent_id{};
        std::array<uint64_t, MAX_EVENTS> parent_uid{};
        std::array<int32_t, MAX_EVENTS> child_id{};
        std::array<uint64_t, MAX_EVENTS> child_uid{};
        std::array<uint64_t, MAX_EVENTS> uid{};
        std::array<std::array<float, D_OBS>, MAX_EVENTS> z_obs{};
        std::array<std::array<float, D_CTX>, MAX_EVENTS> c_obs{};
        std::array<float, MAX_EVENTS> m_t{};
        std::array<uint64_t, MAX_EVENTS> tick{};
        std::array<uint8_t, MAX_EVENTS> provenance{};
        std::array<bool, MAX_EVENTS> has_outcome{};
        std::array<std::array<float, D_OUT>, MAX_EVENTS> y_outcome{};
        std::array<float, MAX_EVENTS> consequence_mag{};
        std::array<float, MAX_EVENTS> credit_weight{};

        int obs_head = 0;
        int obs_count = 0;
        int img_head = 0;
        int img_count = 0;
        uint64_t next_uid = 1;

        void reset() {
            node_id.fill(UINT32_MAX);
            parent_id.fill(-1);
            parent_uid.fill(0);
            child_id.fill(-1);
            child_uid.fill(0);
            uid.fill(0);
            m_t.fill(0.0f);
            tick.fill(0);
            provenance.fill(PROV_OBSERVED);
            has_outcome.fill(false);
            consequence_mag.fill(0.0f);
            credit_weight.fill(1.0f);
            obs_head = 0;
            obs_count = 0;
            img_head = 0;
            img_count = 0;
            next_uid = 1;
        }
    };

    struct SpatialNode {
        bool active = false;
        std::array<float, D_OBS> w_x{};
        std::array<float, D_CTX> w_c{};
        bool has_ctx = false;
        float visit_count = 0.0f;
        float irreducible_var_ema = 0.05f;
        float surprise_ema = 0.0f;
        float mean_conseq_ema = 1.0f;

        // Bounded local inverted index (up to 32 recent event handles + uids)
        std::array<int32_t, NODE_LIST_CAP> ev_idx{};
        std::array<uint64_t, NODE_LIST_CAP> ev_uid{};
        int list_head = 0;
        int list_count = 0;

        // Local consolidated predictor: y = normalize(tanh(W_loc * [phi(x), 1]))
        std::array<std::array<float, K_FAC + 1>, D_OUT> W_loc{};

        void add_handle(int32_t idx, uint64_t u, const EventSlab& slab) {
            for (int i = 0; i < list_count; ++i) {
                if (ev_idx[i] == idx && ev_uid[i] == u) return;
            }
            if (list_count < NODE_LIST_CAP) {
                ev_idx[list_count] = idx;
                ev_uid[list_count] = u;
                ++list_count;
                return;
            }
            // When full, first look for an invalid or near-duplicate redundant slot to replace in-place
            // so a familiar redundant stream never evicts distinct entities from the 32-slot index!
            int repl = -1;
            float best_dup_d2 = 0.08f;
            for (int i = 0; i < NODE_LIST_CAP; ++i) {
                int old_i = ev_idx[i];
                if (old_i < 0 || old_i >= MAX_EVENTS || slab.uid[old_i] != ev_uid[i]) {
                    repl = i;
                    break;
                }
                float d2 = sq_dist<D_OBS>(slab.z_obs[idx], slab.z_obs[old_i]) +
                           sq_dist<D_CTX>(slab.c_obs[idx], slab.c_obs[old_i]);
                // Do not treat different-parent trajectory steps as duplicates!
                bool same_parent_kind = true;
                if (!slab.has_outcome[idx] && slab.parent_id[idx] >= 0 && slab.parent_id[old_i] >= 0 &&
                    slab.uid[slab.parent_id[idx]] == slab.parent_uid[idx] &&
                    slab.uid[slab.parent_id[old_i]] == slab.parent_uid[old_i]) {
                    float dp = sq_dist<D_OBS>(slab.z_obs[slab.parent_id[idx]], slab.z_obs[slab.parent_id[old_i]]);
                    if (dp > 0.25f) same_parent_kind = false;
                }
                if (same_parent_kind && d2 < best_dup_d2 && slab.has_outcome[idx] == slab.has_outcome[old_i] &&
                    (!slab.has_outcome[idx] || cosine_sim<D_OUT>(slab.y_outcome[idx], slab.y_outcome[old_i]) > 0.95f)) {
                    best_dup_d2 = d2;
                    repl = i;
                }
            }
            if (repl < 0) {
                repl = list_head;
                list_head = (list_head + 1) % NODE_LIST_CAP;
            }
            ev_idx[repl] = idx;
            ev_uid[repl] = u;
        }
    };

    struct ExceptionEntry {
        bool valid = false;
        int32_t ev_idx = -1;
        uint64_t ev_uid = 0;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_outcome{};
        float consequence_mag = 0.0f;
    };

    struct CandidateResidual {
        bool valid = false;
        std::array<float, D_OBS> x_obs{};
        std::array<float, D_CTX> c_obs{};
        std::array<float, D_OUT> y_obs{};
        float err = 0.0f;
        float consequence_mag = 0.0f;
    };

    TCAMConfig cfg{};
    Rng rng;
    EventSlab slab{};
    std::array<SpatialNode, N_MAX> nodes{};
    int num_nodes = 0;
    int num_splits = 0;
    int num_merges = 0;
    int num_prunes = 0;

    std::array<ExceptionEntry, MAX_EXCEPTIONS> exc_bank{};
    int exc_head = 0;
    int exc_count = 0;

    std::array<CandidateResidual, MAX_CAND> cand_buf{};
    int cand_head = 0;

    // Shared online sensory factor basis U (K_FAC x D_OBS), empirical covariance C_xx, & factor variance
    std::array<std::array<float, D_OBS>, K_FAC> U{};
    std::array<std::array<float, D_OBS>, D_OBS> C_xx{};
    std::array<float, K_FAC> fac_var{};

    // O(1) deterministic deduplication stamps for spatial neighborhood retrieval
    std::array<uint32_t, MAX_EVENTS> seen_stamp{};
    uint32_t query_stamp = 1;

    // Last observed event tracking for DAG parent linking
    int32_t last_ev_idx = -1;
    uint64_t last_ev_uid = 0;
    uint64_t last_ev_tick = 0;
    bool last_pred_valid = false;
    AgentPrediction last_pred{};
    bool prev_unres_pred_valid = false;
    AgentPrediction prev_unres_pred{};

    // Accounting
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    explicit TCAMAgent(uint64_t seed = 230001ULL, TCAMConfig config = {})
        : cfg(config), rng(seed) {
        slab.reset();
        seen_stamp.fill(0);
        init_subspace();
        init_seed_nodes();
    }

    std::string name() const override {
        if (!cfg.use_spatial_neigh) return "TCAM_NO_SPATIAL";
        if (!cfg.use_reverse_rev) return "TCAM_NO_REVERSE";
        if (!cfg.use_quiet_consol) return "TCAM_NO_CONSOL";
        return "TCAM";
    }

    void init_subspace() {
        for (int i = 0; i < D_OBS; ++i) {
            C_xx[i].fill(0.0f);
            C_xx[i][i] = 0.05f;
        }
        for (int k = 0; k < K_FAC; ++k) {
            for (int d = 0; d < D_OBS; ++d) U[k][d] = rng.normal(0.0f, 1.0f);
            for (int p = 0; p < k; ++p) {
                float proj = dot<D_OBS>(U[k], U[p]);
                for (int d = 0; d < D_OBS; ++d) U[k][d] -= proj * U[p][d];
            }
            normalize_inplace<D_OBS>(U[k]);
            fac_var[k] = 0.1f;
        }
    }

    void init_seed_nodes() {
        num_nodes = N_0;
        for (int i = 0; i < N_0; ++i) {
            nodes[i] = SpatialNode{};
            nodes[i].active = true;
            for (int d = 0; d < D_OBS; ++d) nodes[i].w_x[d] = rng.normal(0.0f, 0.1f);
            normalize_inplace<D_OBS>(nodes[i].w_x);
            nodes[i].w_c.fill(0.0f);
            nodes[i].has_ctx = false;
            for (int o = 0; o < D_OUT; ++o) {
                for (int k = 0; k <= K_FAC; ++k) {
                    nodes[i].W_loc[o][k] = rng.normal(0.0f, 0.05f);
                }
            }
        }
    }

    // Project sensory observation onto shared subspace [U^T x, 1.0]
    std::array<float, K_FAC + 1> project_phi(const std::array<float, D_OBS>& x) {
        std::array<float, K_FAC + 1> phi{};
        for (int k = 0; k < K_FAC; ++k) {
            phi[k] = dot<D_OBS>(U[k], x);
        }
        phi[K_FAC] = 1.0f;
        total_ops += K_FAC * D_OBS * 2;
        return phi;
    }

    // Unsupervised sensory subspace update: running covariance C_xx + orthogonal power iteration on U
    void record_cov_obs(const std::array<float, D_OBS>& x, float eta_cov) {
        for (int i = 0; i < D_OBS; ++i) {
            for (int j = 0; j < D_OBS; ++j) {
                C_xx[i][j] = (1.0f - eta_cov) * C_xx[i][j] + eta_cov * (x[i] * x[j]);
            }
        }
        total_ops += D_OBS * D_OBS * 3;
    }

    void subspace_power_step(int iters) {
        for (int it = 0; it < iters; ++it) {
            for (int k = 0; k < K_FAC; ++k) {
                std::array<float, D_OBS> next_u{};
                for (int i = 0; i < D_OBS; ++i) {
                    next_u[i] = dot<D_OBS>(C_xx[i], U[k]);
                }
                for (int p = 0; p < k; ++p) {
                    float proj = dot<D_OBS>(next_u, U[p]);
                    for (int d = 0; d < D_OBS; ++d) next_u[d] -= proj * U[p][d];
                }
                float lam = norm2<D_OBS>(next_u);
                fac_var[k] = std::max(1e-4f, lam);
                U[k] = next_u;
                normalize_inplace<D_OBS>(U[k]);
            }
        }
        total_ops += iters * K_FAC * D_OBS * D_OBS * 2;
    }

    // Node-local consolidated predictor forward pass
    std::array<float, D_OUT> eval_node_predictor(
        const SpatialNode& nd, const std::array<float, K_FAC + 1>& phi) const {
        std::array<float, D_OUT> out{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = 0.0f;
            for (int k = 0; k <= K_FAC; ++k) acc += nd.W_loc[o][k] * phi[k];
            out[o] = acc;
        }
        normalize_inplace<D_OUT>(out);
        return out;
    }

    // Train node-local predictor on (phi(x), y) using variance-regularized normalized LMS
    void train_node_predictor(
        SpatialNode& nd, const std::array<float, K_FAC + 1>& phi,
        const std::array<float, D_OUT>& y_target, float lr_w) {
        float phi_n2 = 0.0f;
        for (int k = 0; k <= K_FAC; ++k) phi_n2 += phi[k] * phi[k];
        float inv_scale = 1.0f / std::max(0.5f, phi_n2);

        for (int o = 0; o < D_OUT; ++o) {
            float pred = 0.0f;
            for (int k = 0; k <= K_FAC; ++k) pred += nd.W_loc[o][k] * phi[k];
            float err = pred - y_target[o];
            for (int k = 0; k < K_FAC; ++k) {
                float reg = 0.0008f / (fac_var[k] + 0.015f);
                nd.W_loc[o][k] -= lr_w * (err * phi[k] * inv_scale + reg * nd.W_loc[o][k]);
            }
            nd.W_loc[o][K_FAC] -= lr_w * (err * inv_scale + 0.0003f * nd.W_loc[o][K_FAC]);
        }
        total_ops += D_OUT * (K_FAC + 1) * 4;
    }

    // Distance between query (x, c) and node prototype
    float node_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                     bool q_has_ctx, const SpatialNode& nd) const {
        float dx = sq_dist<D_OBS>(x, nd.w_x);
        if (q_has_ctx && nd.has_ctx) {
            float dc = sq_dist<D_CTX>(c, nd.w_c);
            return 0.85f * dx + 1.15f * dc;
        }
        if (!q_has_ctx && !nd.has_ctx) {
            return dx;
        }
        if (q_has_ctx && !nd.has_ctx) {
            // Query has context, node does not: equivalent to full context mismatch so novel contexts sprout!
            return 0.85f * dx + 2.30f;
        }
        // Query has absent context, node has context: match on sensory x_obs
        return 0.80f * dx + 0.30f;
    }

    // Distance between query (x, c) and event in slab
    float event_dist2(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                      bool q_has_ctx, int ev_idx) const {
        float dx = sq_dist<D_OBS>(x, slab.z_obs[ev_idx]);
        bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[ev_idx]) > 0.1f);
        if (q_has_ctx) {
            if (ev_has_ctx) {
                float dc = sq_dist<D_CTX>(c, slab.c_obs[ev_idx]);
                return dx + dc;
            }
            return dx + 1.5f;
        } else {
            // Absent context: match on x_obs; small bonus if stored event also had absent context
            return dx + (ev_has_ctx ? 0.12f : 0.0f);
        }
    }

    int find_top_k_nodes(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                         bool q_has_ctx, int k_req, int* out_ids, float* out_d2) const {
        std::array<std::pair<float, int>, N_MAX> cands{};
        int cnt = 0;
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) continue;
            float d2 = node_dist2(x, c, q_has_ctx, nodes[i]);
            cands[cnt++] = {d2, i};
        }
        int take = std::min(k_req, cnt);
        std::partial_sort(cands.begin(), cands.begin() + take, cands.begin() + cnt,
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < take; ++i) {
            out_d2[i] = cands[i].first;
            out_ids[i] = cands[i].second;
        }
        return take;
    }

    struct RetrievedItem {
        float sharp_w;
        float broad_w;
        float d2;
        float mag;
        float credit;
        std::array<float, D_OUT> y;
    };

    AgentPrediction predict(const AgentInput& obs_only, uint64_t tick) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input) {
            last_pred_valid = false;
            return pred;
        }

        const auto& x = obs_only.x_obs;
        const auto& c = obs_only.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;
        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found_nodes = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
        total_ops += num_nodes * (D_OBS + D_CTX) * 2;

        // Check ongoing unresolved trajectory context from immediate previous step
        bool ongoing_traj = (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
                             tick <= last_ev_tick + 2 && !slab.has_outcome[last_ev_idx]);

        // Strictly deduplicated spatial neighborhood retrieval
        ++query_stamp;
        if (query_stamp == 0) {
            seen_stamp.fill(0);
            query_stamp = 1;
        }

        std::vector<RetrievedItem> items;
        items.reserve(128);
        std::array<float, D_OUT> h2_acc{};
        float h2_wsum = 0.0f;
        float min_d2 = 1e9f;

        auto process_event = [&](int ev_idx, float node_atten) {
            if (ev_idx < 0 || ev_idx >= MAX_EVENTS) return;
            if (slab.uid[ev_idx] == 0) return;
            if (seen_stamp[ev_idx] == query_stamp) return; // STRICT DEDUPLICATION!
            seen_stamp[ev_idx] = query_stamp;

            float d2 = event_dist2(x, c, q_has_ctx, ev_idx);

            // Combine with backward prefix (parent_id) when in an unresolved trajectory and context is absent
            int32_t p_idx = slab.parent_id[ev_idx];
            bool p_valid = (p_idx >= 0 && p_idx < MAX_EVENTS && slab.uid[p_idx] == slab.parent_uid[ev_idx]);
            if (ongoing_traj && !q_has_ctx) {
                if (p_valid && !slab.has_outcome[p_idx]) {
                    float d2_prev = sq_dist<D_OBS>(slab.z_obs[last_ev_idx], slab.z_obs[p_idx]) +
                                    0.6f * sq_dist<D_CTX>(slab.c_obs[last_ev_idx], slab.c_obs[p_idx]);
                    d2 += 2.2f * d2_prev;
                } else {
                    d2 += 2.5f;
                }
            }

            if (d2 < min_d2) min_d2 = d2;

            float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
            float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
            float w_sharp = node_atten * sharp_k;
            float w_broad = node_atten * broad_k;

            // Follow 2-step DAG successors (event -> s1 -> s2) for y_horizon2
            int32_t s1 = slab.child_id[ev_idx];
            if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx]) {
                int32_t s2 = slab.child_id[s1];
                if (s2 >= 0 && s2 < MAX_EVENTS && slab.uid[s2] == slab.child_uid[s1] && slab.has_outcome[s2]) {
                    float w2 = w_sharp * slab.credit_weight[s2] * (1.0f + 0.3f * slab.consequence_mag[s2]);
                    if (w2 > 1e-6f) {
                        for (int o = 0; o < D_OUT; ++o) h2_acc[o] += w2 * slab.y_outcome[s2][o];
                        h2_wsum += w2;
                    }
                }
            }

            // Determine 1-step target outcome (either directly at ev_idx or 1-step forward successor s1)
            int32_t out_ev = -1;
            if (slab.has_outcome[ev_idx]) {
                out_ev = ev_idx;
            } else if (s1 >= 0 && s1 < MAX_EVENTS && slab.uid[s1] == slab.child_uid[ev_idx] && slab.has_outcome[s1]) {
                out_ev = s1;
            }

            if (out_ev >= 0) {
                float cr = slab.credit_weight[out_ev] * (out_ev == ev_idx ? 1.0f : slab.credit_weight[ev_idx]);
                float mag = slab.consequence_mag[out_ev];
                float mag_boost = (mag > 3.0f) ? (1.0f + 0.8f * mag) : 1.0f;
                items.push_back({
                    w_sharp * cr * mag_boost + 1e-8f,
                    w_broad * std::min(cr, 1.0f) + 1e-8f,
                    d2,
                    mag,
                    cr,
                    slab.y_outcome[out_ev]
                });
            }
            total_ops += (D_OBS + D_CTX + D_OUT) * 2;
        };

        for (int i = 0; i < found_nodes; ++i) {
            int nid = top_nodes[i];
            float atten = std::exp(-top_d2[i] / (2.0f * 0.65f * 0.65f));
            const auto& nd = nodes[nid];
            for (int j = 0; j < nd.list_count; ++j) {
                if (slab.uid[nd.ev_idx[j]] == nd.ev_uid[j]) {
                    process_event(nd.ev_idx[j], atten);
                }
            }
        }

        // Also scan ExceptionBank (protected rare high-significance episodes), deduplicated via seen_stamp!
        for (int i = 0; i < exc_count; ++i) {
            if (!exc_bank[i].valid) continue;
            int ev = exc_bank[i].ev_idx;
            if (ev >= 0 && slab.uid[ev] == exc_bank[i].ev_uid) {
                process_event(ev, 1.0f);
            } else {
                // Even if slab slot wrapped, exception bank retains the rare memory!
                float d2 = sq_dist<D_OBS>(x, exc_bank[i].x_obs);
                if (q_has_ctx) d2 += sq_dist<D_CTX>(c, exc_bank[i].c_obs);
                else d2 += 0.12f;
                if (ongoing_traj) d2 += 2.5f;
                if (d2 < min_d2) min_d2 = d2;
                float sharp_k = std::exp(-d2 / (2.0f * 0.13f * 0.13f));
                float broad_k = std::exp(-d2 / (2.0f * 0.48f * 0.48f));
                float mag = exc_bank[i].consequence_mag;
                items.push_back({
                    sharp_k * (1.0f + 0.8f * mag) + 1e-8f,
                    broad_k + 1e-8f,
                    d2,
                    mag,
                    1.0f,
                    exc_bank[i].y_outcome
                });
            }
        }

        // Compute consolidated node-local predictor y_consol across c-matched active nodes
        auto phi = project_phi(x);
        std::array<float, D_OUT> y_consol{};
        float c_wsum = 0.0f;
        if (q_has_ctx) {
            for (int i = 0; i < N_MAX; ++i) {
                if (!nodes[i].active || !nodes[i].has_ctx) continue;
                float dc = sq_dist<D_CTX>(c, nodes[i].w_c);
                float cw = std::exp(-dc / (2.0f * 0.25f * 0.25f)) * (0.2f + std::min(nodes[i].visit_count, 5.0f));
                if (cw < 1e-5f) continue;
                auto yn = eval_node_predictor(nodes[i], phi);
                for (int o = 0; o < D_OUT; ++o) y_consol[o] += cw * yn[o];
                c_wsum += cw;
            }
        } else if (found_nodes > 0) {
            y_consol = eval_node_predictor(nodes[top_nodes[0]], phi);
            c_wsum = 1.0f;
        }
        if (c_wsum > 1e-6f) normalize_inplace<D_OUT>(y_consol);

        // Cluster retrieved outcomes into Mode 1 and Mode 2
        std::array<float, D_OUT> y_ep1{};
        std::array<float, D_OUT> y_ep2{};
        float p_mode1 = 1.0f;
        float dispersion = 0.0f;
        float max_mag = 1.0f;
        float top_w_sum = 0.0f;

        if (!items.empty()) {
            // Pick anchor = highest sharp_w item
            int best_i = 0;
            for (int i = 1; i < static_cast<int>(items.size()); ++i) {
                if (items[i].sharp_w > items[best_i].sharp_w) best_i = i;
            }
            const auto& anchor = items[best_i].y;

            std::array<float, D_OUT> m1_acc{}, m2_acc{}, mean_all{};
            float w1_sharp = 0.0f, w2_sharp = 0.0f;
            float w1_broad = 0.0f, w2_broad = 0.0f;
            float w_all_sharp = 0.0f;
            float mag_num = 0.0f, mag_den = 0.0f;

            // Find best secondary anchor (far from mode 1)
            int best_2 = -1;
            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                if (cosine_sim<D_OUT>(items[i].y, anchor) < 0.35f) {
                    if (best_2 < 0 || items[i].sharp_w > items[best_2].sharp_w) best_2 = i;
                }
            }

            for (int i = 0; i < static_cast<int>(items.size()); ++i) {
                float c1 = cosine_sim<D_OUT>(items[i].y, anchor);
                float c2 = (best_2 >= 0) ? cosine_sim<D_OUT>(items[i].y, items[best_2].y) : -1.0f;
                for (int o = 0; o < D_OUT; ++o) mean_all[o] += items[i].sharp_w * items[i].y[o];
                w_all_sharp += items[i].sharp_w;

                mag_num += items[i].sharp_w * items[i].mag;
                mag_den += items[i].sharp_w;

                if (c1 >= 0.35f || c1 >= c2) {
                    w1_sharp += items[i].sharp_w;
                    w1_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m1_acc[o] += items[i].sharp_w * items[i].y[o];
                } else {
                    w2_sharp += items[i].sharp_w;
                    w2_broad += items[i].broad_w;
                    for (int o = 0; o < D_OUT; ++o) m2_acc[o] += items[i].sharp_w * items[i].y[o];
                }
            }

            if (w1_sharp > 1e-8f) {
                y_ep1 = m1_acc;
                normalize_inplace<D_OUT>(y_ep1);
            } else {
                y_ep1 = anchor;
            }

            if (w2_sharp > 1e-8f) {
                y_ep2 = m2_acc;
                normalize_inplace<D_OUT>(y_ep2);
            } else {
                y_ep2 = y_ep1;
            }

            if (w_all_sharp > 1e-8f) {
                for (int o = 0; o < D_OUT; ++o) mean_all[o] /= w_all_sharp;
                dispersion = std::clamp(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
            }
            if (w1_broad + w2_broad > 1e-8f) {
                p_mode1 = std::clamp(w1_broad / (w1_broad + w2_broad), 0.0f, 1.0f);
            }
            if (mag_den > 1e-8f) {
                max_mag = mag_num / mag_den;
            }
            top_w_sum = w1_sharp;
        } else {
            y_ep1 = y_consol;
            y_ep2 = y_consol;
        }

        // Gate between sharp episodic/DAG retrieval and consolidated smooth factor predictor
        float ep_gate = 1.0f;
        if (q_has_ctx && !ongoing_traj && c_wsum > 1e-5f) {
            // High when close match in (x, c) exists; smoothly yields to y_consol on held-out combos!
            ep_gate = std::exp(-std::max(0.0f, min_d2 - 0.20f) / 0.10f);
            if (items.empty() || top_w_sum < 1e-6f) ep_gate = 0.0f;
        }

        for (int o = 0; o < D_OUT; ++o) {
            pred.y_pred_1[o] = ep_gate * y_ep1[o] + (1.0f - ep_gate) * y_consol[o];
        }
        normalize_inplace<D_OUT>(pred.y_pred_1);
        pred.y_pred_2 = y_ep2;
        pred.p_mode1 = p_mode1;

        // Calibrated uncertainty: dispersion + novelty + local node irreducible variance
        float novelty = (min_d2 > 1e5f) ? 1.0f : (1.0f - std::exp(-min_d2 / 0.45f));
        float node_var = (found_nodes > 0) ? nodes[top_nodes[0]].irreducible_var_ema : 0.1f;
        pred.uncertainty = std::clamp(0.65f * dispersion + 0.25f * novelty + 0.10f * node_var, 0.0f, 1.5f);

        // Separate modulatory priority (reflects consequence_mag & surprise, NOT probability!)
        float node_surp = (found_nodes > 0) ? nodes[top_nodes[0]].surprise_ema : 0.0f;
        float mag_sig = std::clamp((max_mag - 0.5f) / 3.5f, 0.0f, 1.0f);
        pred.priority = std::clamp(0.65f * mag_sig + 0.25f * node_surp + 0.10f * dispersion, 0.0f, 1.0f);

        // 2-step ahead continuation
        if (h2_wsum > 1e-6f) {
            pred.y_horizon2 = h2_acc;
            normalize_inplace<D_OUT>(pred.y_horizon2);
        } else {
            pred.y_horizon2 = pred.y_pred_1;
        }

        last_pred = pred;
        last_pred_valid = true;
        return pred;
    }

    int alloc_observed_slot() {
        int idx = slab.obs_head;
        slab.obs_head = (slab.obs_head + 1) % MAX_OBS_EVENTS;
        if (slab.obs_count < MAX_OBS_EVENTS) ++slab.obs_count;
        return idx;
    }

    int alloc_imagined_slot() {
        int idx = MAX_OBS_EVENTS + slab.img_head;
        slab.img_head = (slab.img_head + 1) % MAX_IMG_SLOTS;
        if (slab.img_count < MAX_IMG_SLOTS) ++slab.img_count;
        return idx;
    }

    void retrospective_revise(int curr_idx, const std::array<float, D_OBS>& x,
                              const std::array<float, D_CTX>& c, bool q_has_ctx,
                              const std::array<float, D_OUT>& y_obs, float mag) {
        if (!cfg.use_reverse_rev) return;

        // Walk back parent_id pointers (up to 3 hops) without rewriting OBSERVED y_outcome!
        std::vector<int> chain;
        int cur = curr_idx;
        for (int hop = 0; hop < 3 && cur >= 0; ++hop) {
            chain.push_back(cur);
            int p = slab.parent_id[cur];
            if (p >= 0 && p < MAX_EVENTS && slab.uid[p] == slab.parent_uid[cur]) {
                cur = p;
            } else {
                break;
            }
        }

        // Check whether this contradiction occurred at the end of a non-outcome prefix chain
        bool has_prefix = (chain.size() >= 2 && !slab.has_outcome[chain[1]]);
        int p1 = has_prefix ? chain[1] : -1;
        int p2 = (chain.size() >= 3 && !slab.has_outcome[chain[2]]) ? chain[2] : -1;

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int k_use = cfg.use_spatial_neigh ? K_NEIGH : 1;

        ++query_stamp;
        if (query_stamp == 0) {
            seen_stamp.fill(0);
            query_stamp = 1;
        }

        if (has_prefix && p1 >= 0) {
            // Trajectory contradiction: search nodes around intermediate state p1 (TRAJ_MID),
            // walk forward to its outcome child, and downweight disagreeing old branch chains!
            bool p1_has_ctx = (norm2<D_CTX>(slab.c_obs[p1]) > 0.1f);
            int found = find_top_k_nodes(slab.z_obs[p1], slab.c_obs[p1], p1_has_ctx, k_use, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev_mid = nd.ev_idx[j];
                    if (ev_mid < 0 || ev_mid == p1 || slab.uid[ev_mid] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev_mid] == query_stamp) continue;
                    seen_stamp[ev_mid] = query_stamp;

                    if (slab.has_outcome[ev_mid]) continue;
                    if (sq_dist<D_OBS>(slab.z_obs[p1], slab.z_obs[ev_mid]) > 0.25f) continue;

                    if (p2 >= 0) {
                        int ev_pre = slab.parent_id[ev_mid];
                        if (ev_pre < 0 || slab.uid[ev_pre] != slab.parent_uid[ev_mid]) continue;
                        if (sq_dist<D_OBS>(slab.z_obs[p2], slab.z_obs[ev_pre]) > 0.25f) continue;
                    }

                    int ev_out = slab.child_id[ev_mid];
                    if (ev_out < 0 || ev_out == curr_idx || slab.uid[ev_out] != slab.child_uid[ev_mid]) continue;
                    if (!slab.has_outcome[ev_out]) continue;

                    if (cosine_sim<D_OUT>(slab.y_outcome[ev_out], y_obs) < 0.25f) {
                        slab.credit_weight[ev_mid] *= 0.12f;
                        slab.credit_weight[ev_out] *= 0.12f;
                    } else {
                        slab.credit_weight[ev_mid] = std::min(2.5f, slab.credit_weight[ev_mid] * 1.4f);
                        slab.credit_weight[ev_out] = std::min(2.5f, slab.credit_weight[ev_out] * 1.4f);
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        } else if (q_has_ctx) {
            // Contextual reversal / contradiction: downweight disagreeing same-context events
            int found = find_top_k_nodes(x, c, q_has_ctx, k_use, top_nodes, top_d2);
            for (int i = 0; i < found; ++i) {
                const auto& nd = nodes[top_nodes[i]];
                for (int j = 0; j < nd.list_count; ++j) {
                    int ev = nd.ev_idx[j];
                    if (ev < 0 || ev == curr_idx || slab.uid[ev] != nd.ev_uid[j]) continue;
                    if (seen_stamp[ev] == query_stamp) continue;
                    seen_stamp[ev] = query_stamp;

                    if (sq_dist<D_OBS>(x, slab.z_obs[ev]) > 0.30f) continue;
                    float d2_c = sq_dist<D_CTX>(c, slab.c_obs[ev]);
                    if (d2_c < 0.20f && slab.has_outcome[ev] &&
                        cosine_sim<D_OUT>(slab.y_outcome[ev], y_obs) < 0.20f) {
                        slab.credit_weight[ev] *= 0.12f;
                    }
                }
            }
            total_ops += found * NODE_LIST_CAP * D_OBS;
        }
        // Boost reliability of the new corrective evidence
        slab.credit_weight[curr_idx] = 1.0f + 0.5f * std::min(mag, 3.0f);
        if (p1 >= 0) slab.credit_weight[p1] = std::max(slab.credit_weight[p1], 1.5f);
    }

    void maybe_sprout_node(const std::array<float, D_OBS>& x, const std::array<float, D_CTX>& c,
                           bool q_has_ctx, bool has_conseq, const std::array<float, D_OUT>& y_obs,
                           float err, float mag, int nearest_nid, float nearest_d2) {
        if (num_nodes >= N_MAX) return;
        // Require at least 3 consistent repeatable hits (or 2 for rare high-significance / unsupervised novelty)
        // Also sprout a new context-manifold node if >= 3 samples share an uncovered context (dc < 0.20f)!
        bool novelty_trigger = (!has_conseq && nearest_d2 > 0.45f);
        bool ctx_uncovered = (q_has_ctx && ( !nodes[nearest_nid].has_ctx || sq_dist<D_CTX>(c, nodes[nearest_nid].w_c) > 0.50f ));
        bool residual_trigger = (has_conseq && err >= 0.30f);
        if (!novelty_trigger && !residual_trigger && !ctx_uncovered) return;

        // Store in bounded candidate residual buffer
        cand_buf[cand_head] = {true, x, c, y_obs, has_conseq ? err : 1.0f, mag};
        cand_head = (cand_head + 1) % MAX_CAND;

        // Check repeatability: growth ONLY triggers on reducible repeatable residual/context/novelty, NOT Gaussian noise!
        int match_cnt = 0;
        int ctx_match_cnt = 0;
        std::array<float, D_OBS> mean_x = x;
        std::array<float, D_CTX> mean_c = c;
        std::array<float, D_OBS> ctx_mean_x = x;
        std::array<float, D_CTX> ctx_mean_c = c;
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs)
                                 : (norm2<D_CTX>(cand_buf[i].c_obs) < 0.1f ? 0.0f : 1.0f);
            bool y_ok = !has_conseq || (cosine_sim<D_OUT>(y_obs, cand_buf[i].y_obs) > 0.65f);
            if (dx + dc < 0.25f && y_ok) {
                ++match_cnt;
                if (match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
            if (ctx_uncovered && q_has_ctx && norm2<D_CTX>(cand_buf[i].c_obs) > 0.1f && dc < 0.20f) {
                ++ctx_match_cnt;
                if (ctx_match_cnt > 1) {
                    for (int d = 0; d < D_OBS; ++d) ctx_mean_x[d] += cand_buf[i].x_obs[d];
                    for (int d = 0; d < D_CTX; ++d) ctx_mean_c[d] += cand_buf[i].c_obs[d];
                }
            }
        }

        bool do_ctx_sprout = (ctx_uncovered && ctx_match_cnt >= 3);
        int req_hits = (mag > 2.0f || novelty_trigger) ? 2 : 3;
        if (!do_ctx_sprout && match_cnt < req_hits) return;

        if (do_ctx_sprout && match_cnt < req_hits) {
            mean_x = ctx_mean_x;
            mean_c = ctx_mean_c;
        }
        normalize_inplace<D_OBS>(mean_x);
        if (q_has_ctx) normalize_inplace<D_CTX>(mean_c);
        else mean_c.fill(0.0f);

        // If an unvisited seed node exists, claim it cleanly instead of staying uninitialized!
        int slot = -1;
        for (int i = 0; i < N_MAX; ++i) {
            if (nodes[i].active && nodes[i].visit_count < 0.5f) {
                nodes[i].w_x = mean_x;
                nodes[i].w_c = mean_c;
                nodes[i].has_ctx = q_has_ctx;
                nodes[i].visit_count = 1.0f;
                return;
            }
        }

        // Ensure not duplicating an existing very close node
        float d_nearest = node_dist2(mean_x, mean_c, q_has_ctx, nodes[nearest_nid]);
        float min_sep = (mag > 2.0f) ? 0.03f : 0.10f;
        if (!do_ctx_sprout && d_nearest < min_sep) return;

        // Sprout new node in first inactive slot
        for (int i = 0; i < N_MAX; ++i) {
            if (!nodes[i].active) {
                slot = i;
                break;
            }
        }
        if (slot < 0) return;

        nodes[slot] = SpatialNode{};
        nodes[slot].active = true;
        nodes[slot].w_x = mean_x;
        nodes[slot].w_c = mean_c;
        nodes[slot].has_ctx = q_has_ctx;
        nodes[slot].W_loc = nodes[nearest_nid].W_loc;
        nodes[slot].visit_count = 1.0f;
        ++num_nodes;
        ++num_splits;

        // Clear consumed candidates
        for (int i = 0; i < MAX_CAND; ++i) {
            if (!cand_buf[i].valid) continue;
            float dx = sq_dist<D_OBS>(x, cand_buf[i].x_obs);
            float dc = q_has_ctx ? sq_dist<D_CTX>(c, cand_buf[i].c_obs) : 0.0f;
            if ((do_ctx_sprout && dc < 0.20f) || (dx + dc < 0.25f)) {
                cand_buf[i].valid = false;
            }
        }
    }

    void observe(const AgentInput& full_input, uint64_t tick) override {
        if (!full_input.has_input) return;

        const auto& x = full_input.x_obs;
        const auto& c = full_input.c_obs;
        bool q_has_ctx = (norm2<D_CTX>(c) > 0.1f);

        // Update shared unsupervised sensory covariance C_xx & power-iterate subspace U
        record_cov_obs(x, 0.015f);
        subspace_power_step(1);

        // Allocate event in OBSERVED ring [0..MAX_OBS_EVENTS-1]
        int ev_idx = alloc_observed_slot();
        uint64_t ev_uid = slab.next_uid++;

        int top_nodes[K_NEIGH]{};
        float top_d2[K_NEIGH]{};
        int found = find_top_k_nodes(x, c, q_has_ctx, K_NEIGH, top_nodes, top_d2);
        int best_n = (found > 0) ? top_nodes[0] : 0;

        slab.node_id[ev_idx] = static_cast<uint32_t>(best_n);
        slab.uid[ev_idx] = ev_uid;
        slab.z_obs[ev_idx] = x;
        slab.c_obs[ev_idx] = c;
        slab.tick[ev_idx] = tick;
        slab.provenance[ev_idx] = PROV_OBSERVED;
        slab.has_outcome[ev_idx] = full_input.has_consequence;
        slab.consequence_mag[ev_idx] = full_input.consequence_mag;
        slab.credit_weight[ev_idx] = 1.0f;
        slab.child_id[ev_idx] = -1;
        slab.child_uid[ev_idx] = 0;

        if (full_input.has_consequence) {
            slab.y_outcome[ev_idx] = full_input.y_obs;
        } else {
            slab.y_outcome[ev_idx].fill(0.0f);
        }

        // Link parent_id / child_id DAG pointers if contiguous in time
        if (last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid && tick <= last_ev_tick + 2) {
            slab.parent_id[ev_idx] = last_ev_idx;
            slab.parent_uid[ev_idx] = last_ev_uid;
            slab.child_id[last_ev_idx] = ev_idx;
            slab.child_uid[last_ev_idx] = ev_uid;
        } else {
            slab.parent_id[ev_idx] = -1;
            slab.parent_uid[ev_idx] = 0;
        }

        float pred_err = 0.0f;
        if (full_input.has_consequence && last_pred_valid) {
            pred_err = std::clamp(1.0f - cosine_sim<D_OUT>(last_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        // Also measure contradiction against the immediate unresolved trajectory step's prediction!
        float traj_pred_err = 0.0f;
        if (full_input.has_consequence && prev_unres_pred_valid &&
            last_ev_idx >= 0 && slab.uid[last_ev_idx] == last_ev_uid &&
            !slab.has_outcome[last_ev_idx] && tick <= last_ev_tick + 2) {
            traj_pred_err = std::clamp(1.0f - cosine_sim<D_OUT>(prev_unres_pred.y_pred_1, full_input.y_obs), 0.0f, 2.0f);
        }
        float max_err = std::max(pred_err, traj_pred_err);
        slab.m_t[ev_idx] = std::max(full_input.consequence_mag * 0.25f, max_err);

        // Register event handle in best matching spatial node (and very close neighbor)
        if (found > 0) {
            auto& nd = nodes[best_n];
            // Seed initial dummy prototypes cleanly on first visits
            if (nd.visit_count < 0.5f) {
                nd.w_x = x;
                nd.w_c = c;
                nd.has_ctx = q_has_ctx;
            } else if (!q_has_ctx || (nd.has_ctx && sq_dist<D_CTX>(c, nd.w_c) < 0.45f)) {
                float eta = 0.06f / (1.0f + 0.1f * nd.visit_count);
                for (int d = 0; d < D_OBS; ++d) nd.w_x[d] = (1.0f - eta) * nd.w_x[d] + eta * x[d];
                normalize_inplace<D_OBS>(nd.w_x);
                if (q_has_ctx && nd.has_ctx) {
                    for (int d = 0; d < D_CTX; ++d) nd.w_c[d] = (1.0f - eta) * nd.w_c[d] + eta * c[d];
                    normalize_inplace<D_CTX>(nd.w_c);
                }
            }
            nd.visit_count += 1.0f;
            nd.add_handle(ev_idx, ev_uid, slab);
            if (found > 1 && top_d2[1] < 0.25f) {
                nodes[top_nodes[1]].add_handle(ev_idx, ev_uid, slab);
            }

            if (full_input.has_consequence) {
                nd.irreducible_var_ema = 0.90f * nd.irreducible_var_ema + 0.10f * std::min(pred_err, 1.0f);
                nd.surprise_ema = 0.85f * nd.surprise_ema + 0.15f * std::clamp(pred_err * 0.6f, 0.0f, 1.0f);
                nd.mean_conseq_ema = 0.90f * nd.mean_conseq_ema + 0.10f * full_input.consequence_mag;
            }
        }

        if (full_input.has_consequence) {
            // Protect rare high-significance episodes (consequence_mag > 2.0) in dedicated exception bank
            if (full_input.consequence_mag > 2.0f) {
                exc_bank[exc_head] = {true, ev_idx, ev_uid, x, c, full_input.y_obs, full_input.consequence_mag};
                exc_head = (exc_head + 1) % MAX_EXCEPTIONS;
                if (exc_count < MAX_EXCEPTIONS) ++exc_count;
            }

            // Online step on node-local consolidated predictor (only when context matches node!)
            if (q_has_ctx && full_input.consequence_mag < 3.0f && found > 0 &&
                nodes[best_n].has_ctx && sq_dist<D_CTX>(c, nodes[best_n].w_c) < 0.40f) {
                auto phi = project_phi(x);
                train_node_predictor(nodes[best_n], phi, full_input.y_obs, 0.16f);
            }

            // Reverse-message retrospective revision on high error / contradiction
            if (max_err > 0.65f) {
                retrospective_revise(ev_idx, x, c, q_has_ctx, full_input.y_obs, full_input.consequence_mag);
            }
        }

        // Reducible-variance / novelty node sprouting (rejects random Gaussian noise!)
        float best_d2 = (found > 0) ? top_d2[0] : 10.0f;
        maybe_sprout_node(x, c, q_has_ctx, full_input.has_consequence, full_input.y_obs,
                          pred_err, full_input.consequence_mag, best_n, best_d2);

        if (!full_input.has_consequence && last_pred_valid) {
            prev_unres_pred = last_pred;
            prev_unres_pred_valid = true;
        } else {
            prev_unres_pred_valid = false;
        }
        last_ev_idx = ev_idx;
        last_ev_uid = ev_uid;
        last_ev_tick = tick;
        last_pred_valid = false;
    }

    void quiet_step(uint64_t tick) override {
        ++total_ticks;
        if (!cfg.use_quiet_consol) return;
        if (slab.obs_count == 0) return;

        // Conventional replay arm: uniform random FIFO replay updating W_loc ONLY (no priority, no U, no morphogenesis)
        if (cfg.quiet_conv_replay) {
            for (int r = 0; r < 2; ++r) {
                int idx = rng.randint(0, slab.obs_count);
                if (slab.uid[idx] == 0 || !slab.has_outcome[idx]) continue;
                bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[idx]) > 0.1f);
                if (!ev_has_ctx) continue;
                int top_n[1]{};
                float top_d[1]{};
                if (find_top_k_nodes(slab.z_obs[idx], slab.c_obs[idx], true, 1, top_n, top_d) > 0) {
                    auto phi = project_phi(slab.z_obs[idx]);
                    train_node_predictor(nodes[top_n[0]], phi, slab.y_outcome[idx], 0.10f);
                }
            }
            return;
        }

        if (!cfg.quiet_freeze_plast) {
            subspace_power_step(2);
        }

        // Priority-guided endogenous reactivation (marked IMAGINED in reserved slab slots!)
        // Selects high-priority / underrepresented-context OBSERVED episodes without ever overwriting OBSERVED truth.
        for (int r = 0; r < 5; ++r) {
            int best_idx = -1;
            float best_score = -1.0f;
            for (int probe = 0; probe < 8; ++probe) {
                int cand = rng.randint(0, slab.obs_count);
                if (slab.uid[cand] == 0 || !slab.has_outcome[cand]) continue;
                int nid = static_cast<int>(slab.node_id[cand]);
                float rare_ctx_bonus = (nid < N_MAX && nodes[nid].active)
                                           ? (1.0f / (1.0f + 0.15f * nodes[nid].visit_count))
                                           : 0.5f;
                float score = (0.5f + slab.m_t[cand] + 0.3f * slab.consequence_mag[cand]) *
                              slab.credit_weight[cand] * (0.4f + rare_ctx_bonus);
                if (score > best_score) {
                    best_score = score;
                    best_idx = cand;
                }
            }
            if (best_idx < 0) continue;

            // Record endogenous reactivation in IMAGINED partition [MAX_OBS_EVENTS .. MAX_EVENTS-1]
            int img_idx = alloc_imagined_slot();
            uint64_t img_uid = slab.next_uid++;
            slab.node_id[img_idx] = slab.node_id[best_idx];
            slab.uid[img_idx] = img_uid;
            slab.parent_id[img_idx] = -1;
            slab.parent_uid[img_idx] = 0;
            slab.child_id[img_idx] = -1;
            slab.child_uid[img_idx] = 0;
            slab.z_obs[img_idx] = slab.z_obs[best_idx];
            slab.c_obs[img_idx] = slab.c_obs[best_idx];
            slab.m_t[img_idx] = slab.m_t[best_idx];
            slab.tick[img_idx] = tick;
            slab.provenance[img_idx] = PROV_IMAGINED; // NEVER overwrites OBSERVED!
            slab.has_outcome[img_idx] = true;
            slab.y_outcome[img_idx] = slab.y_outcome[best_idx];
            slab.consequence_mag[img_idx] = slab.consequence_mag[best_idx];
            slab.credit_weight[img_idx] = slab.credit_weight[best_idx];

            if (cfg.quiet_freeze_plast) continue; // FROZEN_PLAST_STRUCT stops before plasticity/structural updates!

            // Consolidate node-local predictors across c-matched nodes
            bool ev_has_ctx = (norm2<D_CTX>(slab.c_obs[best_idx]) > 0.1f);
            if (ev_has_ctx && slab.consequence_mag[best_idx] < 3.0f && slab.credit_weight[best_idx] > 0.5f) {
                auto phi = project_phi(slab.z_obs[best_idx]);
                for (int n = 0; n < N_MAX; ++n) {
                    if (!nodes[n].active || !nodes[n].has_ctx) continue;
                    float dc = sq_dist<D_CTX>(slab.c_obs[best_idx], nodes[n].w_c);
                    if (dc < 0.22f) {
                        float lr = 0.36f * std::exp(-dc / 0.10f);
                        train_node_predictor(nodes[n], phi, slab.y_outcome[best_idx], lr);
                    }
                }
            }
        }

        if (cfg.quiet_freeze_plast) return;

        // Periodic structural consolidation (merge predictively-equivalent close nodes)
        if ((tick % 20) == 0 && num_nodes > N_0) {
            for (int a = 0; a < N_MAX; ++a) {
                if (!nodes[a].active) continue;
                for (int b = a + 1; b < N_MAX; ++b) {
                    if (!nodes[b].active) continue;
                    if (nodes[a].has_ctx != nodes[b].has_ctx) continue;
                    float d2 = node_dist2(nodes[a].w_x, nodes[a].w_c, nodes[a].has_ctx, nodes[b]);
                    if (d2 < 0.04f) {
                        auto phi = project_phi(nodes[a].w_x);
                        auto ya = eval_node_predictor(nodes[a], phi);
                        auto yb = eval_node_predictor(nodes[b], phi);
                        if (cosine_sim<D_OUT>(ya, yb) > 0.94f) {
                            for (int j = 0; j < nodes[b].list_count; ++j) {
                                nodes[a].add_handle(nodes[b].ev_idx[j], nodes[b].ev_uid[j], slab);
                            }
                            nodes[a].visit_count += nodes[b].visit_count;
                            nodes[b].active = false;
                            --num_nodes;
                            ++num_merges;
                            break;
                        }
                    }
                }
            }
        }
    }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_nodes;
        int edges = 0;
        for (int i = 0; i < slab.obs_count; ++i) {
            if (slab.uid[i] != 0 && slab.parent_id[i] >= 0) ++edges;
        }
        st.num_edges = edges;
        st.mean_local_dim = static_cast<float>(K_FAC);
        st.total_params = static_cast<size_t>(K_FAC * D_OBS + num_nodes * (D_OBS + D_CTX + D_OUT * (K_FAC + 1)));
        st.state_bytes = sizeof(TCAMAgent);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        st.num_splits = num_splits;
        st.num_merges = num_merges;
        st.num_prunes = num_prunes;
        // Effective rank of factor variances
        float sum_v = 0.0f, sum_v2 = 0.0f;
        for (int k = 0; k < K_FAC; ++k) {
            sum_v += fac_var[k];
            sum_v2 += fac_var[k] * fac_var[k];
        }
        st.effective_rank = (sum_v2 > 1e-12f) ? (sum_v * sum_v / sum_v2) : 0.0f;
        return st;
    }
};

// ============================================================================
// Baseline 1: BASE_FLAT_KNN (Bounded 512-event episodic k-NN, no growth/consol)
// ============================================================================
class BaseFlatKNN : public IAgent {
public:
    static constexpr int CAP = 512;

    struct Ep {
        bool valid = false;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
        std::array<float, D_OUT> y{};
        float mag = 0.0f;
    };

    std::array<Ep, CAP> buf{};
    int head = 0;
    int count = 0;
    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    std::string name() const override { return "BASE_FLAT_KNN"; }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input || count == 0) return pred;

        bool q_has_ctx = (norm2<D_CTX>(obs_only.c_obs) > 0.1f);
        std::array<float, D_OUT> y1{}, y2{}, mean_all{};
        float wsum = 0.0f, best_w = -1.0f;
        int best_i = -1;

        std::array<float, CAP> ws{};
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float d2 = sq_dist<D_OBS>(obs_only.x_obs, buf[i].x);
            bool ev_has_ctx = (norm2<D_CTX>(buf[i].c) > 0.1f);
            if (q_has_ctx) {
                d2 += ev_has_ctx ? sq_dist<D_CTX>(obs_only.c_obs, buf[i].c) : 1.5f;
            } else {
                d2 += ev_has_ctx ? 0.10f : 0.0f;
            }
            float w = std::exp(-d2 / (2.0f * 0.25f * 0.25f)) + 1e-8f;
            ws[i] = w;
            wsum += w;
            for (int o = 0; o < D_OUT; ++o) y1[o] += w * buf[i].y[o];
            if (w > best_w) {
                best_w = w;
                best_i = i;
            }
        }
        total_ops += count * (D_OBS + D_CTX + D_OUT) * 2;

        if (wsum > 1e-8f) {
            for (int o = 0; o < D_OUT; ++o) mean_all[o] = y1[o] / wsum;
            normalize_inplace<D_OUT>(y1);
        }
        // Simple secondary mode: farthest significant neighbor
        int sec_i = best_i;
        float sec_score = -1.0f;
        for (int i = 0; i < count; ++i) {
            if (!buf[i].valid) continue;
            float sc = ws[i] * (1.0f - cosine_sim<D_OUT>(buf[i].y, y1));
            if (sc > sec_score) {
                sec_score = sc;
                sec_i = i;
            }
        }
        y2 = (sec_i >= 0) ? buf[sec_i].y : y1;

        pred.y_pred_1 = y1;
        pred.y_pred_2 = y2;
        pred.y_horizon2 = y1;
        float disp = std::clamp(1.0f - norm2<D_OUT>(mean_all), 0.0f, 1.0f);
        pred.p_mode1 = std::clamp(1.0f - 0.5f * disp, 0.5f, 1.0f);
        pred.uncertainty = disp;
        pred.priority = disp; // naive uncertainty-conflated priority
        return pred;
    }

    void observe(const AgentInput& full_input, uint64_t) override {
        if (!full_input.has_input || !full_input.has_consequence) return;
        buf[head] = {true, full_input.x_obs, full_input.c_obs, full_input.y_obs, full_input.consequence_mag};
        head = (head + 1) % CAP;
        if (count < CAP) ++count;
    }

    void quiet_step(uint64_t) override { ++total_ticks; }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = count;
        st.state_bytes = sizeof(BaseFlatKNN);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        return st;
    }
};

// ============================================================================
// Baseline 2: BASE_BAYES_SMOOTHER (Forward-Backward Bayesian Mixture Smoother)
// ============================================================================
class BaseBayesSmoother : public IAgent {
public:
    static constexpr int M = 96; // Mixture states
    static constexpr int L_WIN = 4;

    struct StateComp {
        bool active = false;
        std::array<float, D_OBS> mu_x{};
        std::array<float, D_CTX> mu_c{};
        bool has_ctx = false;
        float count = 0.0f;
        // Bayesian linear ridge outcome model: y = normalize(W * [x, 1])
        std::array<std::array<float, D_OBS + 1>, D_OUT> W{};
        float out_var = 0.2f;
    };

    struct WinStep {
        bool valid = false;
        std::array<float, D_OBS> x{};
        std::array<float, D_CTX> c{};
        std::array<float, M> bel{};
        std::array<float, M> lik{};
    };

    Rng rng;
    std::array<StateComp, M> comps{};
    int num_active = 0;
    std::array<std::array<float, M>, M> T{}; // transition matrix T[prev][curr]
    std::array<float, M> bel_curr{};
    std::array<WinStep, L_WIN> win{};
    int win_head = 0;

    double total_ops = 0.0;
    uint64_t total_ticks = 0;

    explicit BaseBayesSmoother(uint64_t seed = 230001ULL) : rng(seed) {
        for (int i = 0; i < M; ++i) {
            bel_curr[i] = 1.0f / static_cast<float>(M);
            for (int j = 0; j < M; ++j) T[i][j] = 1.0f / static_cast<float>(M);
        }
    }

    std::string name() const override { return "BASE_BAYES_SMOOTHER"; }

    std::array<float, D_OUT> comp_pred(const StateComp& comp, const std::array<float, D_OBS>& x) const {
        std::array<float, D_OUT> y{};
        for (int o = 0; o < D_OUT; ++o) {
            float acc = comp.W[o][D_OBS];
            for (int d = 0; d < D_OBS; ++d) acc += comp.W[o][d] * x[d];
            y[o] = acc;
        }
        normalize_inplace<D_OUT>(y);
        return y;
    }

    std::array<float, M> compute_lik(const AgentInput& in) const {
        std::array<float, M> lik{};
        bool q_has_ctx = (norm2<D_CTX>(in.c_obs) > 0.1f);
        float max_log = -1e9f;
        std::array<float, M> logs{};
        for (int i = 0; i < num_active; ++i) {
            float d2 = sq_dist<D_OBS>(in.x_obs, comps[i].mu_x) / 0.12f;
            if (q_has_ctx && comps[i].has_ctx) {
                d2 += sq_dist<D_CTX>(in.c_obs, comps[i].mu_c) / 0.08f;
            } else if (q_has_ctx != comps[i].has_ctx) {
                d2 += 3.0f;
            }
            logs[i] = -0.5f * d2;
            if (logs[i] > max_log) max_log = logs[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < num_active; ++i) {
            lik[i] = std::exp(logs[i] - max_log);
            sum += lik[i];
        }
        if (sum > 1e-12f) {
            for (int i = 0; i < num_active; ++i) lik[i] /= sum;
        }
        return lik;
    }

    AgentPrediction predict(const AgentInput& obs_only, uint64_t) override {
        ++total_ticks;
        AgentPrediction pred{};
        if (!obs_only.has_input || num_active == 0) return pred;

        // Forward filtering step: balanced uniform + transition prior so IID queries stay accurate while trajectories track
        std::array<float, M> prior{};
        float uni = 0.35f / static_cast<float>(std::max(1, num_active));
        for (int k = 0; k < num_active; ++k) {
            float acc = 0.0f;
            for (int j = 0; j < num_active; ++j) acc += bel_curr[j] * T[j][k];
            prior[k] = uni + 0.65f * acc + 1e-4f;
        }
        auto lik = compute_lik(obs_only);
        std::array<float, M> post{};
        float psum = 0.0f;
        for (int k = 0; k < num_active; ++k) {
            post[k] = prior[k] * lik[k] + 1e-9f;
            psum += post[k];
        }
        for (int k = 0; k < num_active; ++k) post[k] /= psum;
        total_ops += num_active * (num_active + D_OBS + D_CTX) * 2;

        // Rank components by posterior
        int top1 = 0, top2 = 0;
        for (int k = 1; k < num_active; ++k) {
            if (post[k] > post[top1]) {
                top2 = top1;
                top1 = k;
            } else if (k != top1 && (top2 == top1 || post[k] > post[top2])) {
                top2 = k;
            }
        }

        auto y1 = comp_pred(comps[top1], obs_only.x_obs);
        auto y2 = comp_pred(comps[top2], obs_only.x_obs);

        // Posterior-weighted mixture mean & entropy
        std::array<float, D_OUT> y_mix{};
        float ent = 0.0f;
        for (int k = 0; k < num_active; ++k) {
            if (post[k] < 1e-4f) continue;
            ent -= post[k] * std::log(post[k]);
            auto yk = comp_pred(comps[k], obs_only.x_obs);
            for (int o = 0; o < D_OUT; ++o) y_mix[o] += post[k] * yk[o];
        }
        normalize_inplace<D_OUT>(y_mix);

        // If sharp dominant component, use MAP mode for bimodal clarity
        pred.y_pred_1 = (post[top1] > 0.25f) ? y1 : y_mix;
        pred.y_pred_2 = y2;
        float p1 = post[top1] / std::max(post[top1] + post[top2], 1e-6f);
        pred.p_mode1 = std::clamp(p1, 0.0f, 1.0f);
        pred.uncertainty = std::clamp(ent / std::log(static_cast<float>(std::max(2, num_active))), 0.0f, 1.0f);
        pred.priority = pred.uncertainty;

        // 2-step rollout via T^2
        std::array<float, M> bel1{}, bel2{};
        for (int k = 0; k < num_active; ++k) {
            for (int j = 0; j < num_active; ++j) bel1[k] += post[j] * T[j][k];
        }
        for (int k = 0; k < num_active; ++k) {
            for (int j = 0; j < num_active; ++j) bel2[k] += bel1[j] * T[j][k];
        }
        std::array<float, D_OUT> yh2{};
        for (int k = 0; k < num_active; ++k) {
            if (bel2[k] < 1e-4f) continue;
            auto yk = comp_pred(comps[k], comps[k].mu_x);
            for (int o = 0; o < D_OUT; ++o) yh2[o] += bel2[k] * yk[o];
        }
        normalize_inplace<D_OUT>(yh2);
        pred.y_horizon2 = yh2;

        return pred;
    }

    void observe(const AgentInput& full_input, uint64_t) override {
        if (!full_input.has_input) return;
        bool q_has_ctx = (norm2<D_CTX>(full_input.c_obs) > 0.1f);

        // Allocate component if empty or far from existing
        int best = -1;
        float best_d2 = 1e9f;
        for (int i = 0; i < num_active; ++i) {
            float d2 = sq_dist<D_OBS>(full_input.x_obs, comps[i].mu_x);
            if (q_has_ctx && comps[i].has_ctx) d2 += sq_dist<D_CTX>(full_input.c_obs, comps[i].mu_c);
            else if (q_has_ctx != comps[i].has_ctx) d2 += 1.5f;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = i;
            }
        }
        if ((best < 0 || best_d2 > 0.22f) && num_active < M) {
            best = num_active++;
            comps[best].active = true;
            comps[best].mu_x = full_input.x_obs;
            comps[best].mu_c = full_input.c_obs;
            comps[best].has_ctx = q_has_ctx;
            comps[best].count = 1.0f;
            for (int o = 0; o < D_OUT; ++o) {
                for (int d = 0; d <= D_OBS; ++d) comps[best].W[o][d] = rng.normal(0.0f, 0.05f);
            }
        }

        // Forward filter update
        std::array<float, M> prior{};
        for (int k = 0; k < num_active; ++k) {
            float acc = 1e-4f;
            for (int j = 0; j < num_active; ++j) acc += bel_curr[j] * T[j][k];
            prior[k] = acc;
        }
        auto lik = compute_lik(full_input);
        std::array<float, M> new_bel{};
        float psum = 0.0f;
        for (int k = 0; k < num_active; ++k) {
            new_bel[k] = prior[k] * lik[k] + 1e-9f;
            psum += new_bel[k];
        }
        for (int k = 0; k < num_active; ++k) new_bel[k] /= psum;

        // Update transition matrix T from prev -> new_bel
        for (int j = 0; j < num_active; ++j) {
            if (bel_curr[j] < 1e-3f) continue;
            float row_sum = 0.0f;
            for (int k = 0; k < num_active; ++k) {
                T[j][k] = 0.92f * T[j][k] + 0.08f * (bel_curr[j] * new_bel[k] * num_active);
                row_sum += T[j][k];
            }
            if (row_sum > 1e-9f) {
                for (int k = 0; k < num_active; ++k) T[j][k] /= row_sum;
            }
        }
        bel_curr = new_bel;

        win[win_head] = {true, full_input.x_obs, full_input.c_obs, bel_curr, lik};
        win_head = (win_head + 1) % L_WIN;

        // Update best matching component statistics
        if (best >= 0) {
            auto& cp = comps[best];
            float eta = 0.05f / (1.0f + 0.05f * cp.count);
            for (int d = 0; d < D_OBS; ++d) cp.mu_x[d] = (1.0f - eta) * cp.mu_x[d] + eta * full_input.x_obs[d];
            if (q_has_ctx && cp.has_ctx) {
                for (int d = 0; d < D_CTX; ++d) cp.mu_c[d] = (1.0f - eta) * cp.mu_c[d] + eta * full_input.c_obs[d];
            }
            cp.count += 1.0f;

            if (full_input.has_consequence) {
                // Clean normalized LMS update on component Bayesian linear outcome model
                float lr = 0.25f * std::min(full_input.consequence_mag, 2.0f);
                float inv_x = 1.0f / (dot<D_OBS>(full_input.x_obs, full_input.x_obs) + 1.0f);
                for (int o = 0; o < D_OUT; ++o) {
                    float pred = cp.W[o][D_OBS];
                    for (int d = 0; d < D_OBS; ++d) pred += cp.W[o][d] * full_input.x_obs[d];
                    float err = pred - full_input.y_obs[o];
                    for (int d = 0; d < D_OBS; ++d) {
                        cp.W[o][d] -= lr * (err * full_input.x_obs[d] * inv_x + 0.002f * cp.W[o][d]);
                    }
                    cp.W[o][D_OBS] -= lr * (err * inv_x + 0.001f * cp.W[o][D_OBS]);
                }
            }
        }
        total_ops += num_active * num_active * 4;
    }

    void quiet_step(uint64_t) override { ++total_ticks; }

    AgentStats stats() const override {
        AgentStats st{};
        st.num_nodes = num_active;
        st.total_params = static_cast<size_t>(num_active * (D_OBS + D_CTX + D_OUT * (D_OBS + 1)) + M * M);
        st.state_bytes = sizeof(BaseBayesSmoother);
        st.active_ops_per_tick = (total_ticks > 0) ? (total_ops / static_cast<double>(total_ticks)) : 0.0;
        return st;
    }
};

// ============================================================================
// Curriculum Metrics & Runner
// ============================================================================
struct CurriculumMetrics {
    std::string agent_name;
    double wall_ms = 0.0;

    // Phase A
    float cond_cos = 0.0f;
    float ambig_bimodal_cos = 0.0f;
    float ambig_p1_err = 0.0f;
    float ambig_unc_gap = 0.0f;
    int nodes_before_fam = 0;
    int nodes_after_fam = 0;
    int fam_delta_nodes = 0;

    // Phase B
    float comp_ho_entity_cos = 0.0f;
    float comp_ho_combo_cos = 0.0f;
    float comp_ho_cos = 0.0f;

    // Phase C
    float traj_h2_cos = 0.0f;
    float traj_mid_cos = 0.0f;
    float traj_rev_cos = 0.0f;
    float rare_cos = 0.0f;
    float rare_prio = 0.0f;
    float rare_p1 = 0.0f;
    float seen_prio = 0.0f;
    float seen_p1 = 0.0f;
    float rare_prio_vs_prob_sep = 0.0f;
    float rev_adapt_cos = 0.0f;
    float unflipped_ret_cos = 0.0f;
    int noise_node_bloat = 0;
    float post_noise_cond_cos = 0.0f;

    AgentStats final_stats{};
};

struct QuietArmMetrics {
    std::string arm_name;
    float post_quiet_comp_ho_cos = 0.0f;
    float acq20_online_cos = 0.0f;
    float acq20_late_cos = 0.0f;
    float acq20_post_probe_cos = 0.0f;
    float yield_comp_vs_paused = 0.0f;
    float yield_acq_vs_paused = 0.0f;
    int final_nodes = 0;
    int imagined_events = 0;
};

struct SeedResult {
    uint64_t seed = 0;
    std::vector<CurriculumMetrics> agents;
    std::vector<QuietArmMetrics> quiet_arms;
};

// Strip consequence fields so predict() can never access labels
inline AgentInput make_query(const WorldStep& st) {
    AgentInput q = st.input;
    q.has_consequence = false;
    q.y_obs.fill(0.0f);
    q.consequence_mag = 0.0f;
    return q;
}

template <typename TAgent>
CurriculumMetrics run_agent_curriculum(uint64_t seed, TAgent& agent,
                                       const std::vector<WorldStep>& phaseA_train,
                                       const std::vector<WorldStep>& phaseA_fam,
                                       const std::vector<WorldStep>& phaseA_probe_cond,
                                       const std::vector<WorldStep>& phaseA_probe_ambig,
                                       const std::vector<WorldStep>& phaseB_train,
                                       const std::vector<WorldStep>& phaseB_probe,
                                       const std::vector<WorldStep>& phaseC_main,
                                       const std::vector<std::array<WorldStep, 3>>& phaseC_traj_probe,
                                       const std::vector<WorldStep>& phaseC_rare_probe,
                                       const std::vector<WorldStep>& phaseC_seen_probe,
                                       const std::vector<std::array<WorldStep, 3>>& phaseC_contradict,
                                       const std::vector<std::array<WorldStep, 3>>& phaseC_contradict_probe,
                                       const std::vector<WorldStep>& phaseC_rev_train,
                                       const std::vector<WorldStep>& phaseC_rev_probe,
                                       const std::vector<WorldStep>& phaseC_unflipped_probe,
                                       const std::vector<WorldStep>& phaseC_noise,
                                       const std::vector<WorldStep>& phaseC_post_noise_probe,
                                       TAgent* out_phaseB_ckpt = nullptr) {
    (void)seed;
    auto t0 = std::chrono::steady_clock::now();
    CurriculumMetrics m{};
    m.agent_name = agent.name();
    uint64_t clk = 0;

    // Phase A train
    for (const auto& st : phaseA_train) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    m.nodes_before_fam = agent.stats().num_nodes;

    // Phase A familiar redundant stream
    for (const auto& st : phaseA_fam) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    m.nodes_after_fam = agent.stats().num_nodes;
    m.fam_delta_nodes = m.nodes_after_fam - m.nodes_before_fam;

    // Phase A probes (non-destructive)
    double sum_cond_cos = 0.0, sum_unc_cond = 0.0;
    for (const auto& st : phaseA_probe_cond) {
        auto p = agent.predict(make_query(st), clk);
        sum_cond_cos += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_unc_cond += p.uncertainty;
    }
    m.cond_cos = static_cast<float>(sum_cond_cos / phaseA_probe_cond.size());
    float mean_unc_cond = static_cast<float>(sum_unc_cond / phaseA_probe_cond.size());

    double sum_amb_cos = 0.0, sum_p1_err = 0.0, sum_unc_amb = 0.0;
    for (const auto& st : phaseA_probe_ambig) {
        auto p = agent.predict(make_query(st), clk);
        sum_amb_cos += bimodal_best_cos(p, st.truth);
        sum_p1_err += std::abs(p.p_mode1 - st.truth.true_p_mode1);
        sum_unc_amb += p.uncertainty;
    }
    m.ambig_bimodal_cos = static_cast<float>(sum_amb_cos / phaseA_probe_ambig.size());
    m.ambig_p1_err = static_cast<float>(sum_p1_err / phaseA_probe_ambig.size());
    m.ambig_unc_gap = static_cast<float>(sum_unc_amb / phaseA_probe_ambig.size()) - mean_unc_cond;

    // Phase B train
    for (const auto& st : phaseB_train) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }

    // Save exact checkpoint right after Phase B training (for Phase D 5-arm factorial!)
    if (out_phaseB_ckpt) {
        *out_phaseB_ckpt = agent;
    }

    // Brief natural quiet consolidation window (40 ticks) before Phase B probe
    for (int q = 0; q < 40; ++q) agent.quiet_step(clk++);

    double sum_ent = 0.0, sum_cmb = 0.0;
    int cnt_ent = 0, cnt_cmb = 0;
    for (const auto& st : phaseB_probe) {
        auto p = agent.predict(make_query(st), clk);
        float cs = cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        if (st.truth.entity_id >= 8) {
            sum_ent += cs;
            ++cnt_ent;
        } else {
            sum_cmb += cs;
            ++cnt_cmb;
        }
    }
    m.comp_ho_entity_cos = static_cast<float>(sum_ent / std::max(1, cnt_ent));
    m.comp_ho_combo_cos = static_cast<float>(sum_cmb / std::max(1, cnt_cmb));
    m.comp_ho_cos = static_cast<float>((sum_ent + sum_cmb) / std::max(1, cnt_ent + cnt_cmb));

    // Phase C1: Trajectories + 3% rare exceptions
    for (const auto& st : phaseC_main) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }

    // Trajectory probe (per-episode clean snapshot copy so probe episodes don't mutate main state or bleed into each other)
    {
        double sum_h2 = 0.0, sum_mid = 0.0;
        for (const auto& ep : phaseC_traj_probe) {
            TAgent snap = agent;
            uint64_t pclk = clk;
            auto p0 = snap.predict(make_query(ep[0]), pclk);
            sum_h2 += cosine_sim<D_OUT>(p0.y_horizon2, ep[0].truth.y_true_h2);
            snap.observe(make_query(ep[0]), pclk++); // Step 0 without consequence so Step 1 has prefix context!
            auto p1 = snap.predict(make_query(ep[1]), pclk);
            sum_mid += cosine_sim<D_OUT>(p1.y_pred_1, ep[1].truth.y_true_1);
            snap.observe(make_query(ep[1]), pclk++);
        }
        m.traj_h2_cos = static_cast<float>(sum_h2 / phaseC_traj_probe.size());
        m.traj_mid_cos = static_cast<float>(sum_mid / phaseC_traj_probe.size());
    }

    // Rare exception vs seen probability-priority separation
    double sum_rc = 0.0, sum_rp = 0.0, sum_rp1 = 0.0;
    for (const auto& st : phaseC_rare_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_rc += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        sum_rp += p.priority;
        sum_rp1 += p.p_mode1;
    }
    double sum_sp = 0.0, sum_sp1 = 0.0;
    for (const auto& st : phaseC_seen_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_sp += p.priority;
        sum_sp1 += p.p_mode1;
    }
    m.rare_cos = static_cast<float>(sum_rc / phaseC_rare_probe.size());
    m.rare_prio = static_cast<float>(sum_rp / phaseC_rare_probe.size());
    m.rare_p1 = static_cast<float>(sum_rp1 / phaseC_rare_probe.size());
    m.seen_prio = static_cast<float>(sum_sp / phaseC_seen_probe.size());
    m.seen_p1 = static_cast<float>(sum_sp1 / phaseC_seen_probe.size());
    // Double dissociation metric: priority elevation on rare minus probability shift
    m.rare_prio_vs_prob_sep = (m.rare_prio - m.seen_prio) + (m.seen_p1 - m.rare_p1) * 0.5f;

    // Phase C2: Contradiction & retrospective revision
    for (const auto& ep : phaseC_contradict) {
        for (int s = 0; s < 3; ++s) {
            agent.predict(make_query(ep[s]), clk);
            agent.observe(ep[s].input, clk++);
        }
    }
    {
        double sum_rev = 0.0;
        for (const auto& ep : phaseC_contradict_probe) {
            TAgent snap = agent;
            uint64_t pclk = clk;
            snap.predict(make_query(ep[0]), pclk);
            snap.observe(make_query(ep[0]), pclk++);
            auto p1 = snap.predict(make_query(ep[1]), pclk);
            // Note: in MorphoWorld::generate_trajectory_episode, ep[2].truth.y_true_1 holds the
            // revised target_branch outcome (traj_out[1 - branch]) while ep[1].truth holds old branch.
            sum_rev += cosine_sim<D_OUT>(p1.y_pred_1, ep[2].truth.y_true_1);
            snap.observe(make_query(ep[1]), pclk++);
        }
        m.traj_rev_cos = static_cast<float>(sum_rev / phaseC_contradict_probe.size());
    }

    // Phase C3: Temporal Reversal
    for (const auto& st : phaseC_rev_train) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    double sum_ra = 0.0, sum_ur = 0.0;
    for (const auto& st : phaseC_rev_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_ra += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
    }
    for (const auto& st : phaseC_unflipped_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_ur += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
    }
    m.rev_adapt_cos = static_cast<float>(sum_ra / phaseC_rev_probe.size());
    m.unflipped_ret_cos = static_cast<float>(sum_ur / phaseC_unflipped_probe.size());

    // Phase C4: 200 Irreducible Noise Distractors
    int nodes_pre_noise = agent.stats().num_nodes;
    for (const auto& st : phaseC_noise) {
        agent.predict(make_query(st), clk);
        agent.observe(st.input, clk++);
    }
    int nodes_post_noise = agent.stats().num_nodes;
    m.noise_node_bloat = nodes_post_noise - nodes_pre_noise;

    double sum_pn = 0.0;
    for (const auto& st : phaseC_post_noise_probe) {
        auto p = agent.predict(make_query(st), clk);
        sum_pn += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
    }
    m.post_noise_cond_cos = static_cast<float>(sum_pn / phaseC_post_noise_probe.size());
    m.final_stats = agent.stats();

    auto t1 = std::chrono::steady_clock::now();
    m.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return m;
}

// ============================================================================
// Phase D: 5-Arm Endogenous Quiet Yield Factorial
// ============================================================================
std::vector<QuietArmMetrics> run_phaseD_factorial(
    const TCAMAgent& base_ckpt,
    const std::vector<WorldStep>& phaseB_probe,
    const std::vector<WorldStep>& quiet_shuffled_noise,
    const std::vector<WorldStep>& acq20_trials,
    const std::vector<WorldStep>& acq20_probe) {

    struct ArmSpec {
        std::string name;
        int quiet_ticks;
        bool freeze_plast;
        bool conv_replay;
        bool use_noise;
        bool use_consol;
    };

    const std::vector<ArmSpec> specs = {
        {"SILENT_ACTIVE",       120, false, false, false, true},
        {"PAUSED_CTRL",           0, false, false, false, false},
        {"FROZEN_PLAST_STRUCT", 120, true,  false, false, true},
        {"SHUFFLED_NOISE_QUIET",120, false, false, true,  false},
        {"CONVENTIONAL_REPLAY", 120, false, true,  false, true}
    };

    std::vector<QuietArmMetrics> results;
    float paused_comp = 0.0f, paused_acq = 0.0f;

    for (const auto& sp : specs) {
        // Exact deep copy from identical developed checkpoint!
        TCAMAgent fork = base_ckpt;
        fork.cfg.use_quiet_consol = sp.use_consol;
        fork.cfg.quiet_freeze_plast = sp.freeze_plast;
        fork.cfg.quiet_conv_replay = sp.conv_replay;

        uint64_t clk = 5000;
        for (int t = 0; t < sp.quiet_ticks; ++t) {
            if (sp.use_noise) {
                fork.predict(make_query(quiet_shuffled_noise[t]), clk);
                fork.observe(quiet_shuffled_noise[t].input, clk++);
            } else {
                fork.quiet_step(clk++);
            }
        }

        // Restore full online capability for post-quiet testing
        fork.cfg.quiet_freeze_plast = false;
        fork.cfg.quiet_conv_replay = false;
        fork.cfg.use_quiet_consol = true;

        // 1. Held-out compositional generalization right after quiet interval
        double sum_comp = 0.0;
        for (const auto& st : phaseB_probe) {
            auto p = fork.predict(make_query(st), clk);
            sum_comp += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        }
        float post_comp = static_cast<float>(sum_comp / phaseB_probe.size());

        // 2. Post-quiet fast acquisition of 20 new trials (predict BEFORE observe!)
        double sum_acq_all = 0.0, sum_acq_late = 0.0;
        for (int i = 0; i < static_cast<int>(acq20_trials.size()); ++i) {
            auto p = fork.predict(make_query(acq20_trials[i]), clk);
            float cs = cosine_sim<D_OUT>(p.y_pred_1, acq20_trials[i].truth.y_true_1);
            sum_acq_all += cs;
            if (i >= 10) sum_acq_late += cs;
            fork.observe(acq20_trials[i].input, clk++);
        }
        double sum_post_probe = 0.0;
        for (const auto& st : acq20_probe) {
            auto p = fork.predict(make_query(st), clk);
            sum_post_probe += cosine_sim<D_OUT>(p.y_pred_1, st.truth.y_true_1);
        }

        QuietArmMetrics qm{};
        qm.arm_name = sp.name;
        qm.post_quiet_comp_ho_cos = post_comp;
        qm.acq20_online_cos = static_cast<float>(sum_acq_all / acq20_trials.size());
        qm.acq20_late_cos = static_cast<float>(sum_acq_late / std::max(1, static_cast<int>(acq20_trials.size()) - 10));
        qm.acq20_post_probe_cos = static_cast<float>(sum_post_probe / acq20_probe.size());
        qm.final_nodes = fork.stats().num_nodes;
        qm.imagined_events = fork.slab.img_count;

        if (sp.name == "PAUSED_CTRL") {
            paused_comp = qm.post_quiet_comp_ho_cos;
            paused_acq = qm.acq20_online_cos;
        }
        results.push_back(qm);
    }

    for (auto& r : results) {
        r.yield_comp_vs_paused = r.post_quiet_comp_ho_cos - paused_comp;
        r.yield_acq_vs_paused = r.acq20_online_cos - paused_acq;
    }
    return results;
}

// ============================================================================
// Seed Experiment Driver
// ============================================================================
SeedResult run_seed(uint64_t seed) {
    MorphoWorld world(seed);
    Rng sched_rng(seed + 1000ULL);

    // Pre-generate deterministic streams so every comparator sees identical inputs
    // Phase A train: 6 sweeps of (e=0..7, c=0..3) + 6 sweeps of ambiguous(e=0..7, deliver=true)
    std::vector<WorldStep> phaseA_train;
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 6; ++sw) {
            for (int e = 0; e < 8; ++e) {
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
                pairs.push_back({e, -1}); // ambiguous training experience
            }
        }
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        for (auto [e, c] : pairs) {
            if (c >= 0) phaseA_train.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false));
            else phaseA_train.push_back(world.step_ambiguous(e, true));
        }
    }

    // Phase A familiar redundant stream (120 steps on e=0..3, c=0..1)
    std::vector<WorldStep> phaseA_fam;
    for (int i = 0; i < 120; ++i) {
        int e = i % 4;
        int c = (i / 4) % 2;
        phaseA_fam.push_back(world.step_conditional(e, c, TrialKind::FAMILIAR_REDUNDANT, false));
    }

    // Phase A probes
    std::vector<WorldStep> phaseA_probe_cond;
    for (int e = 0; e < 8; ++e) {
        for (int c = 0; c < 4; ++c) {
            phaseA_probe_cond.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));
        }
    }
    std::vector<WorldStep> phaseA_probe_ambig;
    for (int r = 0; r < 3; ++r) {
        for (int e = 0; e < 8; ++e) phaseA_probe_ambig.push_back(world.step_ambiguous(e, false));
    }

    // Phase B train: (e=0..7, c=0..3) x3 + (e=0..3, c=4..5) x13
    std::vector<WorldStep> phaseB_train;
    {
        std::vector<std::pair<int, int>> pairs;
        for (int sw = 0; sw < 3; ++sw) {
            for (int e = 0; e < 8; ++e)
                for (int c = 0; c < 4; ++c) pairs.push_back({e, c});
        }
        for (int sw = 0; sw < 13; ++sw) {
            for (int e = 0; e < 4; ++e)
                for (int c = 4; c < 6; ++c) pairs.push_back({e, c});
        }
        for (int i = static_cast<int>(pairs.size()) - 1; i > 0; --i) {
            int j = sched_rng.randint(0, i + 1);
            std::swap(pairs[i], pairs[j]);
        }
        for (auto [e, c] : pairs) {
            phaseB_train.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, false));
        }
    }

    // Phase B held-out compositional probes: (e=8..11, c=0..3) and (e=4..7, c=4..5)
    std::vector<WorldStep> phaseB_probe;
    for (int e = 8; e < 12; ++e) {
        for (int c = 0; c < 4; ++c) {
            phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
        }
    }
    for (int e = 4; e < 8; ++e) {
        for (int c = 4; c < 6; ++c) {
            phaseB_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
        }
    }

    // Phase D datasets: 120 shuffled noise + 20 new acquisition trials on novel (e=8..11, c=4..5)
    std::vector<WorldStep> quiet_shuffled_noise;
    for (int i = 0; i < 120; ++i) quiet_shuffled_noise.push_back(world.step_noise_distractor());

    std::vector<WorldStep> acq20_trials;
    for (int i = 0; i < 20; ++i) {
        int e = 8 + (i % 4);
        int c = 4 + ((i / 4) % 2);
        acq20_trials.push_back(world.step_conditional(e, c, TrialKind::COMP_TRAIN, false));
    }
    std::vector<WorldStep> acq20_probe;
    for (int e = 8; e < 12; ++e) {
        for (int c = 4; c < 6; ++c) {
            acq20_probe.push_back(world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true));
        }
    }

    // Phase C1: Interleaved 3-step trajectories (180 eps = 540 steps), conditional refresh (180 steps), ~3% rare (22 steps)
    std::vector<WorldStep> phaseC_main;
    for (int i = 0; i < 180; ++i) {
        int br = i % 2;
        auto ep = world.generate_trajectory_episode(br, false, false);
        for (int s = 0; s < 3; ++s) phaseC_main.push_back(ep[s]);
        // Conditional refresh
        int e = i % 8;
        int c = (i / 8) % 4;
        phaseC_main.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false));
        // ~3% rare exception (22 out of ~742 steps = 2.96%)
        if ((i % 8) == 3) {
            phaseC_main.push_back(world.step_rare_exception(false));
        }
    }

    std::vector<std::array<WorldStep, 3>> phaseC_traj_probe;
    for (int i = 0; i < 10; ++i) {
        phaseC_traj_probe.push_back(world.generate_trajectory_episode(i % 2, false, true));
    }

    std::vector<WorldStep> phaseC_rare_probe;
    for (int i = 0; i < 10; ++i) phaseC_rare_probe.push_back(world.step_rare_exception(true));

    std::vector<WorldStep> phaseC_seen_probe;
    for (int i = 0; i < 20; ++i) {
        phaseC_seen_probe.push_back(world.step_conditional(i % 8, (i / 8) % 4, TrialKind::CONDITIONAL_SEEN, true));
    }

    // Phase C2: 2 contradiction episodes on branch 0 -> test retrospective revision
    std::vector<std::array<WorldStep, 3>> phaseC_contradict;
    for (int i = 0; i < 2; ++i) {
        phaseC_contradict.push_back(world.generate_trajectory_episode(0, true, false));
    }
    std::vector<std::array<WorldStep, 3>> phaseC_contradict_probe;
    for (int i = 0; i < 6; ++i) {
        phaseC_contradict_probe.push_back(world.generate_trajectory_episode(0, true, true));
    }

    // Phase C3: Temporal reversal (ctx 1 flips!)
    world.reversal_active = true;
    std::vector<WorldStep> phaseC_rev_train;
    for (int sw = 0; sw < 3; ++sw) {
        for (int e = 0; e < 8; ++e) {
            phaseC_rev_train.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, false));
            int c_other = (e % 3 == 0) ? 0 : ((e % 3 == 1) ? 2 : 3);
            phaseC_rev_train.push_back(world.step_conditional(e, c_other, TrialKind::REVERSAL_UNFLIPPED, false));
        }
    }
    std::vector<WorldStep> phaseC_rev_probe;
    for (int r = 0; r < 2; ++r) {
        for (int e = 0; e < 8; ++e) {
            phaseC_rev_probe.push_back(world.step_conditional(e, 1, TrialKind::REVERSAL_ACTIVE, true));
        }
    }
    std::vector<WorldStep> phaseC_unflipped_probe;
    for (int e = 0; e < 8; ++e) {
        for (int c : {0, 2, 3}) {
            phaseC_unflipped_probe.push_back(world.step_conditional(e, c, TrialKind::REVERSAL_UNFLIPPED, true));
        }
    }

    // Phase C4: 200 Irreducible noise distractors + post-noise conditional stability probe
    std::vector<WorldStep> phaseC_noise;
    for (int i = 0; i < 200; ++i) phaseC_noise.push_back(world.step_noise_distractor());
    std::vector<WorldStep> phaseC_post_noise_probe;
    for (int e = 0; e < 8; ++e) {
        for (int c : {0, 2}) {
            phaseC_post_noise_probe.push_back(world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true));
        }
    }

    // Instantiate all 6 agents
    TCAMAgent tcam(seed + 11, {true, true, true, false, false});
    TCAMAgent tcam_ckpt(seed + 11, {true, true, true, false, false});
    BaseFlatKNN flat_knn;
    BaseBayesSmoother bayes_smoother(seed + 22);
    TCAMAgent tcam_no_spatial(seed + 11, {false, true, true, false, false});
    TCAMAgent tcam_no_reverse(seed + 11, {true, false, true, false, false});
    TCAMAgent tcam_no_consol(seed + 11, {true, true, false, false, false});

    SeedResult res{};
    res.seed = seed;

    auto run_one = [&](auto& ag, auto* ckpt_ptr) {
        res.agents.push_back(run_agent_curriculum(
            seed, ag,
            phaseA_train, phaseA_fam, phaseA_probe_cond, phaseA_probe_ambig,
            phaseB_train, phaseB_probe,
            phaseC_main, phaseC_traj_probe, phaseC_rare_probe, phaseC_seen_probe,
            phaseC_contradict, phaseC_contradict_probe,
            phaseC_rev_train, phaseC_rev_probe, phaseC_unflipped_probe,
            phaseC_noise, phaseC_post_noise_probe, ckpt_ptr));
    };

    run_one(tcam, &tcam_ckpt);
    run_one(flat_knn, static_cast<BaseFlatKNN*>(nullptr));
    run_one(bayes_smoother, static_cast<BaseBayesSmoother*>(nullptr));
    run_one(tcam_no_spatial, static_cast<TCAMAgent*>(nullptr));
    run_one(tcam_no_reverse, static_cast<TCAMAgent*>(nullptr));
    run_one(tcam_no_consol, static_cast<TCAMAgent*>(nullptr));

    res.quiet_arms = run_phaseD_factorial(tcam_ckpt, phaseB_probe, quiet_shuffled_noise, acq20_trials, acq20_probe);
    return res;
}

} // namespace so19_tcam

// ============================================================================
// Main Aggregation, Console Report, and JSON Export
// ============================================================================
int main() {
    using namespace so19_tcam;
    const std::vector<uint64_t> seeds = {230101ULL, 230102ULL, 230103ULL, 230104ULL};
    std::vector<SeedResult> all_res;

    auto t_start = std::chrono::steady_clock::now();
    for (uint64_t s : seeds) {
        all_res.push_back(run_seed(s));
    }
    auto t_end = std::chrono::steady_clock::now();
    double total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    const int n_seeds = static_cast<int>(all_res.size());
    const int n_agents = static_cast<int>(all_res[0].agents.size());
    const int n_arms = static_cast<int>(all_res[0].quiet_arms.size());

    auto mean_agent_field = [&](int a_idx, auto getter) {
        double s = 0.0;
        for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(getter(all_res[i].agents[a_idx]));
        return s / n_seeds;
    };

    auto std_agent_field = [&](int a_idx, auto getter) {
        double m = mean_agent_field(a_idx, getter);
        double v = 0.0;
        for (int i = 0; i < n_seeds; ++i) {
            double d = static_cast<double>(getter(all_res[i].agents[a_idx])) - m;
            v += d * d;
        }
        return std::sqrt(v / std::max(1, n_seeds - 1));
    };

    std::printf("=== SO-19 Family A Discovery: TCAM (4 seeds: 230101..230104) | total wall: %.1f ms ===\n\n",
                total_wall_ms);

    std::printf("%-19s | cond  ambig uncGap famdN | compHO entHO cmbHO | trajH2 trajMd trajRv | rare  prioSep | revAd unflip noisedN | nodes  ops/tk  KB\n",
                "Agent");
    std::printf("%s\n", std::string(142, '-').c_str());

    for (int a = 0; a < n_agents; ++a) {
        const auto& nm = all_res[0].agents[a].agent_name;
        std::printf("%-19s | %.3f %.3f %+.3f %+5.1f | %.3f  %.3f %.3f | %.3f  %.3f  %.3f  | %.3f %+.3f  | %.3f %.3f  %+6.1f  | %5.1f %7.0f %5.0f\n",
            nm.c_str(),
            mean_agent_field(a, [](const auto& m){ return m.cond_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.ambig_bimodal_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.ambig_unc_gap; }),
            mean_agent_field(a, [](const auto& m){ return m.fam_delta_nodes; }),
            mean_agent_field(a, [](const auto& m){ return m.comp_ho_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.comp_ho_entity_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.comp_ho_combo_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.traj_h2_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.traj_mid_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.traj_rev_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.rare_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.rare_prio_vs_prob_sep; }),
            mean_agent_field(a, [](const auto& m){ return m.rev_adapt_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.unflipped_ret_cos; }),
            mean_agent_field(a, [](const auto& m){ return m.noise_node_bloat; }),
            mean_agent_field(a, [](const auto& m){ return m.final_stats.num_nodes; }),
            mean_agent_field(a, [](const auto& m){ return m.final_stats.active_ops_per_tick; }),
            mean_agent_field(a, [](const auto& m){ return m.final_stats.state_bytes / 1024.0; }));
    }

    std::printf("\n=== Phase D: 5-Arm Endogenous Quiet Yield Factorial (120 quiet ticks from identical Phase B checkpoint) ===\n");
    std::printf("%-22s | postQ_compHO | acq20_all acq20_late acq20_post | yield_comp yield_acq | nodes  img_ev\n", "Arm");
    std::printf("%s\n", std::string(106, '-').c_str());
    for (int k = 0; k < n_arms; ++k) {
        auto mean_q = [&](auto getter) {
            double s = 0.0;
            for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(getter(all_res[i].quiet_arms[k]));
            return s / n_seeds;
        };
        std::printf("%-22s |    %.4f    |   %.4f    %.4f     %.4f   |   %+.4f   %+.4f  | %5.1f  %5.1f\n",
            all_res[0].quiet_arms[k].arm_name.c_str(),
            mean_q([](const auto& q){ return q.post_quiet_comp_ho_cos; }),
            mean_q([](const auto& q){ return q.acq20_online_cos; }),
            mean_q([](const auto& q){ return q.acq20_late_cos; }),
            mean_q([](const auto& q){ return q.acq20_post_probe_cos; }),
            mean_q([](const auto& q){ return q.yield_comp_vs_paused; }),
            mean_q([](const auto& q){ return q.yield_acq_vs_paused; }),
            mean_q([](const auto& q){ return q.final_nodes; }),
            mean_q([](const auto& q){ return q.imagined_events; }));
    }

    // Save compact JSON summary
    const std::string out_path =
        "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so19_tcam_discovery.json";
    std::ofstream jf(out_path);
    if (!jf) {
        std::fprintf(stderr, "ERROR: failed to open %s for writing\n", out_path.c_str());
        return 1;
    }
    jf << std::fixed << std::setprecision(5);
    jf << "{\n";
    jf << "  \"experiment\": \"SO-19_FamilyA_TCAM_Discovery\",\n";
    jf << "  \"seeds\": [230101, 230102, 230103, 230104],\n";
    jf << "  \"total_wall_ms\": " << total_wall_ms << ",\n";
    jf << "  \"agents_summary\": [\n";
    for (int a = 0; a < n_agents; ++a) {
        const auto& m0 = all_res[0].agents[a];
        jf << "    {\n";
        jf << "      \"name\": \"" << m0.agent_name << "\",\n";
        auto emit_ms = [&](const char* key, auto getter, bool comma = true) {
            jf << "      \"" << key << "\": {\"mean\": " << mean_agent_field(a, getter)
               << ", \"sd\": " << std_agent_field(a, getter) << "}" << (comma ? "," : "") << "\n";
        };
        emit_ms("cond_cos", [](const auto& m){ return m.cond_cos; });
        emit_ms("ambig_bimodal_cos", [](const auto& m){ return m.ambig_bimodal_cos; });
        emit_ms("ambig_p1_err", [](const auto& m){ return m.ambig_p1_err; });
        emit_ms("ambig_unc_gap", [](const auto& m){ return m.ambig_unc_gap; });
        emit_ms("fam_delta_nodes", [](const auto& m){ return m.fam_delta_nodes; });
        emit_ms("comp_ho_cos", [](const auto& m){ return m.comp_ho_cos; });
        emit_ms("comp_ho_entity_cos", [](const auto& m){ return m.comp_ho_entity_cos; });
        emit_ms("comp_ho_combo_cos", [](const auto& m){ return m.comp_ho_combo_cos; });
        emit_ms("traj_h2_cos", [](const auto& m){ return m.traj_h2_cos; });
        emit_ms("traj_mid_cos", [](const auto& m){ return m.traj_mid_cos; });
        emit_ms("traj_rev_cos", [](const auto& m){ return m.traj_rev_cos; });
        emit_ms("rare_cos", [](const auto& m){ return m.rare_cos; });
        emit_ms("rare_prio", [](const auto& m){ return m.rare_prio; });
        emit_ms("rare_p1", [](const auto& m){ return m.rare_p1; });
        emit_ms("seen_prio", [](const auto& m){ return m.seen_prio; });
        emit_ms("seen_p1", [](const auto& m){ return m.seen_p1; });
        emit_ms("rare_prio_vs_prob_sep", [](const auto& m){ return m.rare_prio_vs_prob_sep; });
        emit_ms("rev_adapt_cos", [](const auto& m){ return m.rev_adapt_cos; });
        emit_ms("unflipped_ret_cos", [](const auto& m){ return m.unflipped_ret_cos; });
        emit_ms("noise_node_bloat", [](const auto& m){ return m.noise_node_bloat; });
        emit_ms("post_noise_cond_cos", [](const auto& m){ return m.post_noise_cond_cos; });
        emit_ms("wall_ms", [](const auto& m){ return m.wall_ms; });
        jf << "      \"resources\": {\"nodes\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.num_nodes; })
           << ", \"edges\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.num_edges; })
           << ", \"splits\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.num_splits; })
           << ", \"merges\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.num_merges; })
           << ", \"total_params\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.total_params; })
           << ", \"state_bytes\": " << m0.final_stats.state_bytes
           << ", \"active_ops_per_tick\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.active_ops_per_tick; })
           << ", \"effective_rank\": " << mean_agent_field(a, [](const auto& m){ return m.final_stats.effective_rank; }) << "}\n";
        jf << "    }" << (a + 1 < n_agents ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"phase_d_quiet_factorial\": [\n";
    for (int k = 0; k < n_arms; ++k) {
        auto mean_q = [&](auto getter) {
            double s = 0.0;
            for (int i = 0; i < n_seeds; ++i) s += static_cast<double>(getter(all_res[i].quiet_arms[k]));
            return s / n_seeds;
        };
        auto sd_q = [&](auto getter) {
            double m = mean_q(getter);
            double v = 0.0;
            for (int i = 0; i < n_seeds; ++i) {
                double d = static_cast<double>(getter(all_res[i].quiet_arms[k])) - m;
                v += d * d;
            }
            return std::sqrt(v / std::max(1, n_seeds - 1));
        };
        jf << "    {\n";
        jf << "      \"arm\": \"" << all_res[0].quiet_arms[k].arm_name << "\",\n";
        jf << "      \"post_quiet_comp_ho_cos\": {\"mean\": " << mean_q([](const auto& q){ return q.post_quiet_comp_ho_cos; })
           << ", \"sd\": " << sd_q([](const auto& q){ return q.post_quiet_comp_ho_cos; }) << "},\n";
        jf << "      \"acq20_online_cos\": {\"mean\": " << mean_q([](const auto& q){ return q.acq20_online_cos; })
           << ", \"sd\": " << sd_q([](const auto& q){ return q.acq20_online_cos; }) << "},\n";
        jf << "      \"acq20_late_cos\": {\"mean\": " << mean_q([](const auto& q){ return q.acq20_late_cos; })
           << ", \"sd\": " << sd_q([](const auto& q){ return q.acq20_late_cos; }) << "},\n";
        jf << "      \"acq20_post_probe_cos\": {\"mean\": " << mean_q([](const auto& q){ return q.acq20_post_probe_cos; })
           << ", \"sd\": " << sd_q([](const auto& q){ return q.acq20_post_probe_cos; }) << "},\n";
        jf << "      \"yield_comp_vs_paused\": " << mean_q([](const auto& q){ return q.yield_comp_vs_paused; }) << ",\n";
        jf << "      \"yield_acq_vs_paused\": " << mean_q([](const auto& q){ return q.yield_acq_vs_paused; }) << ",\n";
        jf << "      \"final_nodes\": " << mean_q([](const auto& q){ return q.final_nodes; }) << ",\n";
        jf << "      \"imagined_events\": " << mean_q([](const auto& q){ return q.imagined_events; }) << "\n";
        jf << "    }" << (k + 1 < n_arms ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::printf("\nSaved JSON summary to %s\n", out_path.c_str());
    return 0;
}
