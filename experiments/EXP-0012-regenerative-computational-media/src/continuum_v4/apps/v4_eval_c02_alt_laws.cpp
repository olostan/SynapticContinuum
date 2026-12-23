// SynapticContinuum V4 (Gen-2) — Experiment E2: Alternative Contextual Laws on Real 256D EG2.
// Explores 3 genuinely distinct mathematical laws (n=8 seeds, zero leakage, train-only fit):
//   1. Anisotropy-centered / cone-removed prediction (P2a_CENTERED, P2b_CENTERED)
//   2. Explicit Contextual-Applicability Gating (P2g_GATED): z + sigmoid(w^T c_meta + b) * d_sem
//   3. Cross-Slot Attention Pooling (F2_ATTN_P2a, F2_ATTN_P2g): 704D -> 88D compact context
// Reports BOTH standard cos_err AND centered cos_err (removing the ~0.79 shared EG2 cone).
// Zero edits to common/, backends/, runtime/, or learning/.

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
#include <string>
#include <unordered_map>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t kNumSeeds  = 8u;
uint64_t g_seed_base = 20261223ULL;

bool load_real_prefix_vecs(const std::string& bin_path,
                           const std::string& manifest_path,
                           std::unordered_map<std::string, std::array<float, V4_DIM>>& out_map) {
    out_map.clear();
    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, src_dim = 0;
    bf.read(reinterpret_cast<char*>(&n), sizeof(n));
    bf.read(reinterpret_cast<char*>(&src_dim), sizeof(src_dim));
    if (!bf || n == 0 || src_dim < V4_DIM || n > 10000u || src_dim > 8192u) return false;
    std::vector<float> raw(static_cast<size_t>(n) * src_dim);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    if (!bf) return false;

    std::ifstream mf(manifest_path);
    if (!mf) return false;
    std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    // Parse entries matching "id": <int> followed by "suffix_swap_pair_id": "<str>"
    size_t pos = text.find("\"prefixes\"");
    if (pos == std::string::npos) return false;
    while (true) {
        size_t id_pos = text.find("\"id\"", pos);
        if (id_pos == std::string::npos) break;
        size_t colon = text.find(':', id_pos);
        if (colon == std::string::npos) break;
        size_t num_start = colon + 1;
        while (num_start < text.size() && (text[num_start] == ' ' || text[num_start] == '\t')) ++num_start;
        char* endp = nullptr;
        unsigned long idx = std::strtoul(text.c_str() + num_start, &endp, 10);
        size_t pid_pos = text.find("\"suffix_swap_pair_id\"", static_cast<size_t>(endp - text.c_str()));
        if (pid_pos == std::string::npos) break;
        size_t q1 = text.find('"', text.find(':', pid_pos) + 1);
        size_t q2 = (q1 != std::string::npos) ? text.find('"', q1 + 1) : std::string::npos;
        if (q1 == std::string::npos || q2 == std::string::npos) break;
        std::string pid = text.substr(q1 + 1, q2 - q1 - 1);
        pos = q2 + 1;
        if (idx < n) {
            std::array<float, V4_DIM> v{};
            const float* src = raw.data() + static_cast<size_t>(idx) * src_dim;
            std::memcpy(v.data(), src, sizeof(float) * V4_DIM);
            if (v4_normalize_safe(v.data(), v.data(), V4_DIM)) {
                out_map[pid] = v;
            }
        }
    }
    return out_map.size() == n;
}
constexpr uint32_t kAttnDim   = V4_F1_SLOT_WIDTH + 32u;  // 56 + 32 = 88D
constexpr uint32_t kMetaDim   = 44u;  // pooled Gen-2 metadata: 24 slot meta + 20 tail meta

enum AltArm : int {
    A_NO_MOTION = 0,
    A_P0_SECANT,
    A_P2A_FULL,
    A_P2B_FULL,
    A_P2A_CENTERED,
    A_P2B_CENTERED,
    A_P2G_GATED,
    A_F2_ATTN_P2A,
    A_F2_ATTN_P2G,
    A_COUNT
};

const char* kArmNames[A_COUNT] = {
    "NO_MOTION",
    "P0_SECANT",
    "P2a_FULL",
    "P2b_FULL",
    "P2a_CENTERED",
    "P2b_CENTERED",
    "P2g_GATED",
    "F2_ATTN_P2a",
    "F2_ATTN_P2g"
};

float cos_err(const float a[V4_DIM], const float b[V4_DIM]) {
    double na = 0.0, nb = 0.0, dot = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double x = a[i], y = b[i];
        na += x * x; nb += y * y; dot += x * y;
    }
    const double den = std::sqrt(na * nb);
    if (den <= 1e-12) return 1.0f;
    return v4_clamp(static_cast<float>(1.0 - dot / den), 0.0f, 2.0f);
}

float centered_cos_err(const float a[V4_DIM], const float b[V4_DIM], const float mu[V4_DIM]) {
    double na = 0.0, nb = 0.0, dot = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double x = static_cast<double>(a[i]) - static_cast<double>(mu[i]);
        const double y = static_cast<double>(b[i]) - static_cast<double>(mu[i]);
        na += x * x; nb += y * y; dot += x * y;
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

inline float sigmoid_f(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// Cholesky solver for SPD matrix A[n x n] and RHS B[n x k] (in-place).
bool solve_chol(std::vector<double>& A, uint32_t n, std::vector<double>& B, uint32_t k) {
    std::vector<double> L(static_cast<size_t>(n) * n, 0.0);
    bool ok = false;
    for (int att = 0; att < 5; ++att) {
        const double jit = (att == 0) ? 0.0 : std::pow(10.0, -9.0 + att * 2.0);
        ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double sum = A[static_cast<size_t>(i) * n + j];
                if (i == j) sum += jit;
                for (uint32_t p = 0; p < j; ++p) {
                    sum -= L[static_cast<size_t>(i) * n + p] * L[static_cast<size_t>(j) * n + p];
                }
                if (i == j) {
                    if (sum <= 1e-12 || !std::isfinite(sum)) { ok = false; break; }
                    L[static_cast<size_t>(i) * n + j] = std::sqrt(sum);
                } else {
                    L[static_cast<size_t>(i) * n + j] = sum / L[static_cast<size_t>(j) * n + j];
                }
            }
            if (!ok) break;
        }
        if (ok) break;
    }
    if (!ok) return false;
    std::vector<double> y(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            double s = B[static_cast<size_t>(i) * k + c];
            for (uint32_t p = 0; p < i; ++p) s -= L[static_cast<size_t>(i) * n + p] * y[p];
            y[i] = s / L[static_cast<size_t>(i) * n + i];
        }
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
            const uint32_t ui = static_cast<uint32_t>(i);
            double s = y[ui];
            for (uint32_t p = ui + 1u; p < n; ++p) s -= L[static_cast<size_t>(p) * n + ui] * B[static_cast<size_t>(p) * k + c];
            B[static_cast<size_t>(ui) * k + c] = s / L[static_cast<size_t>(ui) * n + ui];
        }
    }
    return true;
}

// General multi-output ridge solver (dual when N < F, primal when N >= F).
void fit_ridge_general(const std::vector<double>& X, const std::vector<double>& Y,
                       uint32_t n, uint32_t f, uint32_t out_d, double lam,
                       std::vector<double>& W_out) {
    W_out.assign(static_cast<size_t>(f) * out_d, 0.0);
    if (n == 0 || f == 0) return;
    if (n < f) {
        std::vector<double> G(static_cast<size_t>(n) * n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const double* xi = X.data() + static_cast<size_t>(i) * f;
            for (uint32_t j = i; j < n; ++j) {
                const double* xj = X.data() + static_cast<size_t>(j) * f;
                double d = 0.0;
                for (uint32_t c = 0; c < f; ++c) d += xi[c] * xj[c];
                G[static_cast<size_t>(i) * n + j] = d;
                G[static_cast<size_t>(j) * n + i] = d;
            }
            G[static_cast<size_t>(i) * n + i] += lam;
        }
        std::vector<double> rhs = Y;
        if (!solve_chol(G, n, rhs, out_d)) return;
        for (uint32_t c = 0; c < f; ++c) {
            double* wr = W_out.data() + static_cast<size_t>(c) * out_d;
            for (uint32_t i = 0; i < n; ++i) {
                const double xc = X[static_cast<size_t>(i) * f + c];
                if (xc == 0.0) continue;
                const double* ar = rhs.data() + static_cast<size_t>(i) * out_d;
                for (uint32_t d = 0; d < out_d; ++d) wr[d] += xc * ar[d];
            }
        }
    } else {
        std::vector<double> H(static_cast<size_t>(f) * f, 0.0);
        std::vector<double> rhs(static_cast<size_t>(f) * out_d, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const double* xi = X.data() + static_cast<size_t>(i) * f;
            const double* yi = Y.data() + static_cast<size_t>(i) * out_d;
            for (uint32_t a = 0; a < f; ++a) {
                if (xi[a] == 0.0) continue;
                double* hr = H.data() + static_cast<size_t>(a) * f;
                for (uint32_t b = a; b < f; ++b) hr[b] += xi[a] * xi[b];
                double* rr = rhs.data() + static_cast<size_t>(a) * out_d;
                for (uint32_t d = 0; d < out_d; ++d) rr[d] += xi[a] * yi[d];
            }
        }
        for (uint32_t a = 0; a < f; ++a) {
            H[static_cast<size_t>(a) * f + a] += lam;
            for (uint32_t b = 0; b < a; ++b) H[static_cast<size_t>(a) * f + b] = H[static_cast<size_t>(b) * f + a];
        }
        if (solve_chol(H, f, rhs, out_d)) W_out.swap(rhs);
    }
}

struct EpStep {
    C02ObservationPacket pkt;
    C02ScientistTruth    truth;
};

struct TransitionCase {
    std::string split;
    std::string family;
    uint32_t    group_key = 0;
    bool        has_prev  = false;
    bool        is_sswap  = false;
    float       z_prev[V4_DIM]{};
    float       z_head[V4_DIM]{};
    float       z_target[V4_DIM]{};
    float       z_wrong[V4_DIM]{};
    float       recent_dt_ms = 1000.0f;
    float       horizon_ms   = 1000.0f;
    EpStep      anchor;
    std::vector<EpStep> history;
};

struct BuiltFeat {
    ContextBuildOutput cbo;
    float f2_704[V4_F1_BASE_DIM]{};
    float attn_88[kAttnDim]{};
    float meta_44[kMetaDim]{};
};

// Cross-slot attention pooling: 12x56 -> 56D + 32D tail = 88D
void compute_attn_and_meta(const float z_head[V4_DIM],
                           const ContextBuildOutput& cbo,
                           const float f2_704[V4_F1_BASE_DIM],
                           const float slot_vecs[V4_F1_SLOTS][V4_DIM],
                           float attn_out[kAttnDim],
                           float meta_out[kMetaDim]) {
    std::memset(attn_out, 0, sizeof(float) * kAttnDim);
    std::memset(meta_out, 0, sizeof(float) * kMetaDim);

    float logits[V4_F1_SLOTS]{};
    bool present[V4_F1_SLOTS]{};
    float max_l = -1e30f;
    uint32_t n_pres = 0;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        const auto& sl = cbo.item.slots[s];
        if (!sl.present) continue;
        present[s] = true;
        const float dot = v4_vec_dot(z_head, slot_vecs[s], V4_DIM);
        logits[s] = 2.0f * dot
                  + 1.0f * (sl.is_revision_target ? 1.0f : 0.0f)
                  + 0.7f * (sl.relation_role_match ? 1.0f : 0.0f)
                  + 0.5f * (sl.same_scope ? 1.0f : 0.0f);
        if (logits[s] > max_l) max_l = logits[s];
        ++n_pres;
    }
    if (n_pres > 0) {
        float w[V4_F1_SLOTS]{};
        float wsum = 0.0f;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!present[s]) continue;
            w[s] = std::exp(logits[s] - max_l);
            wsum += w[s];
        }
        const float inv = (wsum > 1e-12f) ? (1.0f / wsum) : 0.0f;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!present[s]) continue;
            const float ws = w[s] * inv;
            const float* src = f2_704 + s * V4_F1_SLOT_WIDTH;
            for (uint32_t j = 0; j < V4_F1_SLOT_WIDTH; ++j) attn_out[j] += ws * src[j];
        }
    }
    // Copy 32D Gen-2 tail into attn_out[56..87]
    const uint32_t tail = V4_F1_SLOTS * V4_F1_SLOT_WIDTH;  // 672
    for (uint32_t j = 0; j < 32u; ++j) attn_out[V4_F1_SLOT_WIDTH + j] = f2_704[tail + j];

    // Extract pure Gen-2 metadata vector (44D): pooled slot meta [32..55] + tail [678..697]
    for (uint32_t j = 0; j < 24u; ++j) meta_out[j] = attn_out[32u + j];
    for (uint32_t j = 0; j < 20u; ++j) meta_out[24u + j] = f2_704[tail + 6u + j];
}

void build_feat(const TransitionCase& tc,
                const ContextBuilderConfig& cfg,
                const GeometryProfile& geom,
                const ScopeStore& scopes,
                const RelationStore& rels,
                const EpistemicRevisionStore& revs,
                BuiltFeat& bf) {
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

    std::unordered_map<uint64_t, const float*> vmap;
    vmap[hash_logical_id(tc.anchor.pkt.act_id.id)] = tc.z_head;
    std::vector<CandidateWindow> retained;
    for (size_t i = 0; i < tc.history.size(); ++i) {
        const auto& hs = tc.history[i];
        vmap[hash_logical_id(hs.pkt.act_id.id)] = hs.pkt.z256;
        CandidateWindow cw{};
        cw.anchor_act_id      = hs.pkt.act_id;
        cw.window_id          = WindowId{hs.pkt.act_id.id.ns_epoch, hs.pkt.act_id.id.local_seq};
        cw.group_id           = hs.pkt.group_id;
        cw.role               = hs.pkt.role;
        cw.route              = (i + 1u == tc.history.size()) ? DiscoveryRoute::OWN : DiscoveryRoute::OLDER_ANCHOR;
        cw.public_release_seq = hs.pkt.public_release_seq;
        cw.scope_id           = hs.pkt.scope.scope_id;
        cw.scope_kind         = static_cast<uint8_t>(hs.pkt.scope.kind);
        cw.time_domain_id     = hs.pkt.rep_time.time_domain_id ? hs.pkt.rep_time.time_domain_id : 1u;
        cw.time_known         = hs.pkt.rep_time.rep_time_known;
        cw.rel_time_ms        = (tc.anchor.pkt.rep_time.rep_time_known && hs.pkt.rep_time.rep_time_known &&
                                 in.frontier_time_domain_id == cw.time_domain_id)
                                    ? (hs.pkt.rep_time.rep_time_ms - tc.anchor.pkt.rep_time.rep_time_ms)
                                    : (static_cast<int64_t>(hs.pkt.sim_time_ms) - static_cast<int64_t>(tc.anchor.pkt.sim_time_ms));
        if (hs.pkt.has_relation) cw.relation_role_match = 1u;
        std::memcpy(cw.z_anchor, hs.pkt.z256, sizeof(cw.z_anchor));
        retained.push_back(cw);
        if (!cfg.ablate_history) in.pool.push_back(cw);
    }

    bf.cbo = cb.build(in, nullptr, nullptr, nullptr, &retained);
    float svecs[V4_F1_SLOTS][V4_DIM]{};
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (!bf.cbo.item.slots[s].present) continue;
        auto it = vmap.find(hash_logical_id(bf.cbo.item.slots[s].act_id.id));
        if (it != vmap.end()) std::memcpy(svecs[s], it->second, sizeof(svecs[s]));
        else std::memcpy(svecs[s], tc.z_head, sizeof(svecs[s]));
    }
    ModulationSnapshot mod{};
    v4_compute_f1_base(svecs, bf.cbo.item.slots, geom.proj32_mat,
                       geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       mod, in.horizon_ms, in.horizon_known != 0, bf.f2_704,
                       bf.cbo.item.rel_summary, bf.cbo.item.route_density,
                       bf.cbo.item.horizon_domain_compat, bf.cbo.item.frontier_scope_kind,
                       bf.cbo.item.horizon_log_dt, bf.cbo.item.horizon_fine_dt);
    compute_attn_and_meta(tc.z_head, bf.cbo, bf.f2_704, svecs, bf.attn_88, bf.meta_44);
}

// Generic ridge model wrapper for Centered, Gated, and Attention models.
struct GenericRidge {
    uint32_t f_dim = 0;
    std::vector<double> mean_x, std_x, b_y, W;  // W: [f_dim x V4_DIM]
    double lam = 1.0;

    void fit(const std::vector<std::vector<float>>& Xs,
             const std::vector<std::vector<float>>& Ys,
             const double* lam_grid, size_t n_lam) {
        const uint32_t n = static_cast<uint32_t>(Xs.size());
        f_dim = static_cast<uint32_t>(Xs[0].size());
        const uint32_t n_val = std::max<uint32_t>(8u, n / 5u);
        const uint32_t n_tr  = n - n_val;

        mean_x.assign(f_dim, 0.0);
        std_x.assign(f_dim, 1.0);
        b_y.assign(V4_DIM, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < f_dim; ++j) mean_x[j] += Xs[i][j];
            for (uint32_t d = 0; d < V4_DIM; ++d) b_y[d] += Ys[i][d];
        }
        for (uint32_t j = 0; j < f_dim; ++j) mean_x[j] /= n_tr;
        for (uint32_t d = 0; d < V4_DIM; ++d) b_y[d] /= n_tr;

        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < f_dim; ++j) {
                const double df = Xs[i][j] - mean_x[j];
                std_x[j] += df * df;
            }
        }
        for (uint32_t j = 0; j < f_dim; ++j) {
            const double sd = std::sqrt((std_x[j] - 1.0) / n_tr);
            std_x[j] = (sd > 1e-3) ? sd : 1.0;
        }

        std::vector<double> X_tr(static_cast<size_t>(n_tr) * f_dim, 0.0);
        std::vector<double> Y_tr(static_cast<size_t>(n_tr) * V4_DIM, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < f_dim; ++j) X_tr[static_cast<size_t>(i) * f_dim + j] = (Xs[i][j] - mean_x[j]) / std_x[j];
            for (uint32_t d = 0; d < V4_DIM; ++d) Y_tr[static_cast<size_t>(i) * V4_DIM + d] = Ys[i][d] - b_y[d];
        }

        double best_mse = 1e30;
        std::vector<double> best_W;
        double best_l = lam_grid[0];
        for (size_t li = 0; li < n_lam; ++li) {
            std::vector<double> Wc;
            fit_ridge_general(X_tr, Y_tr, n_tr, f_dim, V4_DIM, lam_grid[li] * (static_cast<double>(f_dim) / n_tr), Wc);
            double mse = 0.0;
            for (uint32_t i = n_tr; i < n; ++i) {
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    double p = b_y[d];
                    for (uint32_t j = 0; j < f_dim; ++j) {
                        p += ((Xs[i][j] - mean_x[j]) / std_x[j]) * Wc[static_cast<size_t>(j) * V4_DIM + d];
                    }
                    const double e = p - Ys[i][d];
                    mse += e * e;
                }
            }
            if (mse < best_mse) { best_mse = mse; best_W.swap(Wc); best_l = lam_grid[li]; }
        }
        W.swap(best_W);
        lam = best_l;
    }

    void predict_disp(const float* x, float out_d[V4_DIM]) const {
        for (uint32_t d = 0; d < V4_DIM; ++d) out_d[d] = static_cast<float>(b_y[d]);
        for (uint32_t j = 0; j < f_dim; ++j) {
            const float xj = static_cast<float>((x[j] - mean_x[j]) / std_x[j]);
            if (xj == 0.0f) continue;
            const double* wr = W.data() + static_cast<size_t>(j) * V4_DIM;
            for (uint32_t d = 0; d < V4_DIM; ++d) out_d[d] += static_cast<float>(xj * wr[d]);
        }
    }
};

// Explicit Contextual-Applicability Gating model:
//   pred = N(z_head + sigmoid(w_g^T meta_norm + b_g) * d_sem(x))
struct GatedApplicabilityModel {
    GenericRidge sem;
    double mean_m[kMetaDim]{}, std_m[kMetaDim]{};
    double w_g[kMetaDim]{};
    double b_g = 0.0;

    void fit(const std::vector<std::vector<float>>& X_sem,
             const std::vector<std::vector<float>>& X_meta,
             const std::vector<std::vector<float>>& Y_disp) {
        static constexpr double kLams[5] = {0.1, 1.0, 10.0, 100.0, 500.0};
        sem.fit(X_sem, Y_disp, kLams, 5u);

        const size_t n = X_sem.size();
        for (uint32_t j = 0; j < kMetaDim; ++j) { mean_m[j] = 0.0; std_m[j] = 1.0; w_g[j] = 0.0; }
        for (size_t i = 0; i < n; ++i) for (uint32_t j = 0; j < kMetaDim; ++j) mean_m[j] += X_meta[i][j];
        for (uint32_t j = 0; j < kMetaDim; ++j) mean_m[j] /= n;
        for (size_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j < kMetaDim; ++j) {
                const double df = X_meta[i][j] - mean_m[j];
                std_m[j] += df * df;
            }
        }
        for (uint32_t j = 0; j < kMetaDim; ++j) {
            const double sd = std::sqrt((std_m[j] - 1.0) / n);
            std_m[j] = (sd > 1e-3) ? sd : 1.0;
        }

        // Precompute d_sem and optimal scalar gate g*_i = clamp(<d_sem_i, y_i> / (||d_sem_i||^2 + eps), 0, 1)
        std::vector<std::array<double, kMetaDim>> M(n);
        std::vector<double> g_star(n, 0.5);
        std::vector<double> d_norm2(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            float ds[V4_DIM]{};
            sem.predict_disp(X_sem[i].data(), ds);
            double dot = 0.0, n2 = 0.0;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                dot += static_cast<double>(ds[d]) * static_cast<double>(Y_disp[i][d]);
                n2  += static_cast<double>(ds[d]) * static_cast<double>(ds[d]);
            }
            d_norm2[i] = n2;
            g_star[i] = (n2 > 1e-6) ? v4_clamp(static_cast<float>(dot / n2), 0.0f, 1.0f) : 0.5;
            for (uint32_t j = 0; j < kMetaDim; ++j) M[i][j] = (X_meta[i][j] - mean_m[j]) / std_m[j];
        }

        // L2-regularized gradient descent for (w_g, b_g) minimizing weighted MSE(sigmoid(m^T w + b), g_star)
        b_g = 0.0;
        const double lr = 0.05;
        const double reg = 0.1;
        for (int ep = 0; ep < 200; ++ep) {
            double grad_w[kMetaDim]{}, grad_b = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double z = b_g;
                for (uint32_t j = 0; j < kMetaDim; ++j) z += w_g[j] * M[i][j];
                const double g = sigmoid_f(static_cast<float>(z));
                const double err = (g - g_star[i]) * g * (1.0 - g) * (d_norm2[i] + 0.01);
                grad_b += err;
                for (uint32_t j = 0; j < kMetaDim; ++j) grad_w[j] += err * M[i][j];
            }
            const double inv = 1.0 / static_cast<double>(n);
            b_g -= lr * grad_b * inv;
            for (uint32_t j = 0; j < kMetaDim; ++j) w_g[j] -= lr * (grad_w[j] * inv + reg * w_g[j]);
        }
    }

    float eval_gate(const float meta[kMetaDim]) const {
        double z = b_g;
        for (uint32_t j = 0; j < kMetaDim; ++j) z += w_g[j] * ((meta[j] - mean_m[j]) / std_m[j]);
        return sigmoid_f(static_cast<float>(z));
    }

    void predict(const float z_head[V4_DIM], const float* x_sem, const float meta[kMetaDim],
                 float out_z[V4_DIM], float* out_g = nullptr) const {
        float ds[V4_DIM]{};
        sem.predict_disp(x_sem, ds);
        const float g = eval_gate(meta);
        if (out_g) *out_g = g;
        for (uint32_t d = 0; d < V4_DIM; ++d) ds[d] *= g;
        v4_decode_ambient(z_head, ds, out_z);
    }
};

struct StatAccum {
    double sum = 0.0;
    uint64_t n = 0;
    void add(double v) { sum += v; ++n; }
    double mean() const { return n ? (sum / static_cast<double>(n)) : 0.0; }
};

struct SeedRes {
    StatAccum std_ov[A_COUNT], cen_ov[A_COUNT];
    StatAccum std_sp[A_COUNT][4], cen_sp[A_COUNT][4];
    StatAccum ss_acc[A_COUNT], ss_margin[A_COUNT];
    double epi_shift[A_COUNT]{};
    double epi_shift_abl[A_COUNT]{};
    double mean_gate_contra = 0.0, mean_gate_corrob = 0.0;
};

int split_id(const std::string& s) {
    if (s == "holdout_relation")    return 0;
    if (s == "holdout_scope")       return 1;
    if (s == "holdout_time")        return 2;
    if (s == "holdout_suffix_swap") return 3;
    return -1;
}

void mean_std(const std::vector<double>& xs, double& m, double& sd) {
    m = sd = 0.0;
    if (xs.empty()) return;
    for (double v : xs) m += v;
    m /= xs.size();
    double v2 = 0.0;
    for (double v : xs) { double d = v - m; v2 += d * d; }
    sd = std::sqrt(v2 / xs.size());
}

}  // namespace

int main(int argc, char** argv) {
    std::string bin_path        = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    std::string items_path      = "configs/v4_world_dev_c02_items.json";
    std::string prefix_bin      = "";
    std::string prefix_manifest = "";
    std::string out_json        = "/mnt/work/v4_scratch/campaign02/eval_c02_alt_laws.json";
    for (int i = 1; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--fixture") bin_path = argv[++i];
        else if (a == "--items") items_path = argv[++i];
        else if (a == "--prefix-bin") prefix_bin = argv[++i];
        else if (a == "--prefix-manifest") prefix_manifest = argv[++i];
        else if (a == "--seed-base") g_seed_base = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out") out_json = argv[++i];
    }

    std::unordered_map<std::string, std::array<float, V4_DIM>> real_prefix_vecs;
    const bool use_real_prefixes = (!prefix_bin.empty() && !prefix_manifest.empty());
    if (use_real_prefixes) {
        if (!load_real_prefix_vecs(prefix_bin, prefix_manifest, real_prefix_vecs)) {
            std::fprintf(stderr, "ERROR: failed to load real prefix EG2 vectors (%s, %s)\n",
                         prefix_bin.c_str(), prefix_manifest.c_str());
            return 1;
        }
        std::printf("Loaded %zu real EG2 released-prefix vectors (zero suffix text).\n", real_prefix_vecs.size());
    }

    GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);

    DevWorldC02 world;
    C02WorldConfig wcfg{};
    wcfg.seed = g_seed_base;
    wcfg.geom_key = geom.key;
    wcfg.split = C02Split::ALL;
    wcfg.record_truths = true;
    if (!world.load(bin_path, items_path, wcfg)) {
        std::fprintf(stderr, "ERROR: failed to load DevWorldC02\n");
        return 1;
    }

    std::map<std::string, std::vector<EpStep>> episodes;
    std::vector<std::string> pair_ids;
    std::unordered_map<std::string, bool> seen_p;
    std::vector<EpStep> all_steps;
    C02ObservationPacket pkt{};
    uint64_t sim_t = 1000ULL;
    while (world.emit_next(pkt, sim_t)) {
        sim_t += 1000ULL;
        EpStep st{pkt, world.truths().back()};
        all_steps.push_back(st);
        episodes[st.truth.episode_id].push_back(st);
        if (!st.truth.suffix_swap_pair_id.empty() && !seen_p[st.truth.suffix_swap_pair_id]) {
            seen_p[st.truth.suffix_swap_pair_id] = true;
            pair_ids.push_back(st.truth.suffix_swap_pair_id);
        }
    }
    std::sort(pair_ids.begin(), pair_ids.end());

    std::vector<TransitionCase> train_cases, holdout_cases, ss_cases;
    uint32_t gkey = 1u;
    for (const auto& kv : episodes) {
        const auto& ep = kv.second;
        if (ep.size() < 2u || ep[0].truth.split == "holdout_suffix_swap") continue;
        for (size_t i = 0; i + 1u < ep.size(); ++i) {
            TransitionCase tc{};
            tc.split = ep[i].truth.split;
            tc.family = ep[i].truth.family;
            tc.group_key = gkey++;
            tc.anchor = ep[i];
            std::memcpy(tc.z_head, ep[i].pkt.z256, sizeof(tc.z_head));
            std::memcpy(tc.z_target, ep[i + 1u].pkt.z256, sizeof(tc.z_target));
            if (i >= 1u) {
                tc.has_prev = true;
                std::memcpy(tc.z_prev, ep[i - 1u].pkt.z256, sizeof(tc.z_prev));
                tc.recent_dt_ms = static_cast<float>(ep[i].pkt.sim_time_ms - ep[i - 1u].pkt.sim_time_ms);
            }
            tc.horizon_ms = static_cast<float>(ep[i + 1u].pkt.sim_time_ms - ep[i].pkt.sim_time_ms);
            for (size_t h = 0; h <= i; ++h) tc.history.push_back(ep[h]);
            if (tc.split == "train_dev") train_cases.push_back(tc);
            else holdout_cases.push_back(tc);
        }
    }
    for (const auto& pid : pair_ids) {
        C02ObservationPacket pa{}, oa{}, pb{}, ob{};
        if (!world.emit_suffix_swap_pair(pid, 0u, 50000ULL, pa, oa)) continue;
        if (!world.emit_suffix_swap_pair(pid, 1u, 50000ULL, pb, ob)) continue;
        if (use_real_prefixes) {
            auto pit = real_prefix_vecs.find(pid);
            if (pit != real_prefix_vecs.end()) {
                std::memcpy(pa.z256, pit->second.data(), sizeof(pa.z256));
                std::memcpy(pb.z256, pit->second.data(), sizeof(pb.z256));
            }
        }
        C02ScientistTruth tr{}; tr.split = "holdout_suffix_swap";
        TransitionCase ca{}; ca.split = tr.split; ca.is_sswap = true; ca.anchor = EpStep{pa, tr};
        std::memcpy(ca.z_head, pa.z256, sizeof(ca.z_head)); std::memcpy(ca.z_target, oa.z256, sizeof(ca.z_target)); std::memcpy(ca.z_wrong, ob.z256, sizeof(ca.z_wrong));
        ca.history.push_back(ca.anchor); ss_cases.push_back(ca);
        TransitionCase cb{}; cb.split = tr.split; cb.is_sswap = true; cb.anchor = EpStep{pb, tr};
        std::memcpy(cb.z_head, pb.z256, sizeof(cb.z_head)); std::memcpy(cb.z_target, ob.z256, sizeof(cb.z_target)); std::memcpy(cb.z_wrong, oa.z256, sizeof(cb.z_wrong));
        cb.history.push_back(cb.anchor); ss_cases.push_back(cb);
    }

    std::printf("=== SynapticContinuum V4 (Gen-2) Experiment E2: Alternative Contextual Laws ===\n");
    std::printf("train_dev=%zu, holdout_seq=%zu, suffix_swap_pairs=%zu, seeds=%u\n",
                train_cases.size(), holdout_cases.size(), pair_ids.size(), kNumSeeds);

    std::vector<SeedRes> all_sr(kNumSeeds);
    const ContextBuilderConfig cfg_full = []() {
        ContextBuilderConfig c{}; c.law = ContextLaw::C2_DIVERSE; c.shortlist_cap = 16u; return c;
    }();
    const ContextBuilderConfig cfg_ab_epi = []() {
        ContextBuilderConfig c{}; c.law = ContextLaw::C2_DIVERSE; c.shortlist_cap = 16u; c.ablate_epistemic = true; return c;
    }();

    for (uint32_t si = 0; si < kNumSeeds; ++si) {
        const uint64_t seed = g_seed_base + si;
        std::mt19937_64 rng(seed);
        SeedRes& sr = all_sr[si];

        std::vector<size_t> tr_ord(train_cases.size());
        for (size_t i = 0; i < tr_ord.size(); ++i) tr_ord[i] = i;
        std::shuffle(tr_ord.begin(), tr_ord.end(), rng);

        ScopeStore tr_sc, ev_sc;
        RelationStore tr_rl, ev_rl;
        EpistemicRevisionStore tr_rv, ev_rv;
        for (const auto& st : all_steps) {
            if (st.pkt.has_scope && st.pkt.scope.scope_id.valid()) ev_sc.register_scope(st.pkt.scope);
            if (st.pkt.has_relation && st.pkt.relation.rel_id.valid()) ev_rl.add_relation(st.pkt.relation, &ev_sc);
            if (st.pkt.has_revision && st.pkt.revision.rev_id.valid()) ev_rv.append_revision(st.pkt.revision);
            if (st.truth.split != "train_dev") continue;
            if (st.pkt.has_scope && st.pkt.scope.scope_id.valid()) tr_sc.register_scope(st.pkt.scope);
            if (st.pkt.has_relation && st.pkt.relation.rel_id.valid()) tr_rl.add_relation(st.pkt.relation, &tr_sc);
            if (st.pkt.has_revision && st.pkt.revision.rev_id.valid()) tr_rv.append_revision(st.pkt.revision);
        }

        // Train-only mean EG2 embedding mu_z (for anisotropy centering & centered cos_err!)
        float mu_z[V4_DIM]{};
        for (const auto& tc : train_cases) for (uint32_t d = 0; d < V4_DIM; ++d) mu_z[d] += tc.z_head[d];
        for (uint32_t d = 0; d < V4_DIM; ++d) mu_z[d] /= static_cast<float>(train_cases.size());

        // Precompute train features
        std::vector<StoredSample> s_raw, s_cen;
        std::vector<std::vector<float>> X_z_only, X_attn, X_meta, Y_disp;
        s_raw.reserve(train_cases.size());
        s_cen.reserve(train_cases.size());
        for (size_t k = 0; k < tr_ord.size(); ++k) {
            const auto& tc = train_cases[tr_ord[k]];
            BuiltFeat bf{};
            build_feat(tc, cfg_full, geom, tr_sc, tr_rl, tr_rv, bf);

            StoredSample ss{};
            ss.recipe.anchor_act_id = tc.anchor.pkt.act_id;
            ss.recipe.independent_group_key = tc.group_key;
            ss.recipe.effective_credit = 1.0f;
            ss.recipe.max_public_release_seq = tc.anchor.pkt.public_release_seq;
            ss.target_release_seq = tc.anchor.pkt.public_release_seq + 1u;
            ss.sample_time_ms = 1000ULL + k * 100ULL;
            ss.anchor_role = tc.anchor.pkt.role;
            ss.has_f1 = 1u;
            std::memcpy(ss.anchor_z, tc.z_head, sizeof(ss.anchor_z));
            std::memcpy(ss.target_y, tc.z_target, sizeof(ss.target_y));
            std::memcpy(ss.base_f1, bf.f2_704, sizeof(ss.base_f1));
            s_raw.push_back(ss);

            StoredSample sc = ss;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                sc.anchor_z[d] = tc.z_head[d] - mu_z[d];
                sc.target_y[d] = tc.z_target[d] - mu_z[d];
            }
            s_cen.push_back(sc);

            std::vector<float> xz(V4_DIM), xa(V4_DIM + kAttnDim), xm(kMetaDim), yd(V4_DIM);
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                xz[d] = tc.z_head[d] - mu_z[d];
                xa[d] = xz[d];
                yd[d] = tc.z_target[d] - tc.z_head[d];
            }
            for (uint32_t j = 0; j < kAttnDim; ++j) xa[V4_DIM + j] = bf.attn_88[j];
            for (uint32_t j = 0; j < kMetaDim; ++j) xm[j] = bf.meta_44[j];
            X_z_only.push_back(std::move(xz));
            X_attn.push_back(std::move(xa));
            X_meta.push_back(std::move(xm));
            Y_disp.push_back(std::move(yd));
        }

        // Fit models (all heap-allocated!)
        LearnerRidge lr;
        auto w_p2a = std::make_unique<ModelWeightsPacket>();
        auto w_p2b = std::make_unique<ModelWeightsPacket>();
        auto w_p2a_c = std::make_unique<ModelWeightsPacket>();
        auto w_p2b_c = std::make_unique<ModelWeightsPacket>();
        RidgeFitConfig rc{}; rc.model_version = 1u; rc.seed = static_cast<uint32_t>(seed);
        rc.fit_p2b = false; lr.fit(s_raw, rc, *w_p2a);
        rc.fit_p2b = true;  lr.fit(s_raw, rc, *w_p2b);
        rc.fit_p2b = false; lr.fit(s_cen, rc, *w_p2a_c);
        rc.fit_p2b = true;  lr.fit(s_cen, rc, *w_p2b_c);

        GatedApplicabilityModel p2g;
        p2g.fit(X_z_only, X_meta, Y_disp);

        GenericRidge attn_p2a;
        static constexpr double kLams[5] = {0.1, 1.0, 10.0, 100.0, 500.0};
        attn_p2a.fit(X_attn, Y_disp, kLams, 5u);

        GatedApplicabilityModel attn_p2g;
        attn_p2g.fit(X_attn, X_meta, Y_disp);

        auto eval_centered_model = [&](const float z_head[V4_DIM], const float f2[V4_F1_BASE_DIM],
                                       const ModelWeightsPacket& wm, bool is_p2b, float out_z[V4_DIM]) {
            float zc[V4_DIM], pc[V4_DIM], raw_out[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) zc[d] = z_head[d] - mu_z[d];
            if (is_p2b) v4_eval_p2b(zc, f2, nullptr, 0ULL, 0u, wm, false, pc);
            else        v4_eval_p2a(zc, f2, wm, false, pc);
            // Re-scale displacement onto original sphere around mu_z
            float zn = v4_vec_norm(zc, V4_DIM);
            for (uint32_t d = 0; d < V4_DIM; ++d) raw_out[d] = mu_z[d] + pc[d] * zn;
            v4_normalize_safe(raw_out, out_z, V4_DIM);
        };

        auto record = [&](const TransitionCase& tc, AltArm a, const float pred[V4_DIM]) {
            const float es = cos_err(pred, tc.z_target);
            const float ec = centered_cos_err(pred, tc.z_target, mu_z);
            sr.std_ov[a].add(es);
            sr.cen_ov[a].add(ec);
            const int sp = split_id(tc.split);
            if (sp >= 0) {
                sr.std_sp[a][sp].add(es);
                sr.cen_sp[a][sp].add(ec);
            }
            if (tc.is_sswap) {
                const float ew = cos_err(pred, tc.z_wrong);
                sr.ss_margin[a].add(ew - es);
                sr.ss_acc[a].add((ew - es) > 0.0f ? 1.0 : 0.0);
            }
        };

        std::vector<const TransitionCase*> evals;
        for (const auto& c : holdout_cases) evals.push_back(&c);
        for (const auto& c : ss_cases)      evals.push_back(&c);

        for (const TransitionCase* tp : evals) {
            const TransitionCase& tc = *tp;
            BuiltFeat bf{};
            build_feat(tc, cfg_full, geom, ev_sc, ev_rl, ev_rv, bf);
            float pred[V4_DIM]{}, disp[V4_DIM]{};

            // NO_MOTION & P0_SECANT
            record(tc, A_NO_MOTION, tc.z_head);
            float rd[V4_DIM]{};
            if (tc.has_prev) for (uint32_t d = 0; d < V4_DIM; ++d) rd[d] = tc.z_head[d] - tc.z_prev[d];
            v4_eval_p0(tc.z_head, rd, tc.has_prev, tc.recent_dt_ms, tc.horizon_ms, true, false, pred);
            record(tc, A_P0_SECANT, pred);

            // P2a_FULL & P2b_FULL
            v4_eval_p2a(tc.z_head, bf.f2_704, *w_p2a, false, pred);
            record(tc, A_P2A_FULL, pred);
            v4_eval_p2b(tc.z_head, bf.f2_704, nullptr, 0ULL, 0u, *w_p2b, false, pred);
            record(tc, A_P2B_FULL, pred);

            // P2a_CENTERED & P2b_CENTERED
            eval_centered_model(tc.z_head, bf.f2_704, *w_p2a_c, false, pred);
            record(tc, A_P2A_CENTERED, pred);
            eval_centered_model(tc.z_head, bf.f2_704, *w_p2b_c, true, pred);
            record(tc, A_P2B_CENTERED, pred);

            // Build x_z & x_attn
            float xz[V4_DIM]{}, xa[V4_DIM + kAttnDim]{};
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                xz[d] = tc.z_head[d] - mu_z[d];
                xa[d] = xz[d];
            }
            for (uint32_t j = 0; j < kAttnDim; ++j) xa[V4_DIM + j] = bf.attn_88[j];

            // P2g_GATED
            p2g.predict(tc.z_head, xz, bf.meta_44, pred);
            record(tc, A_P2G_GATED, pred);

            // F2_ATTN_P2a
            attn_p2a.predict_disp(xa, disp);
            v4_decode_ambient(tc.z_head, disp, pred);
            record(tc, A_F2_ATTN_P2A, pred);

            // F2_ATTN_P2g
            attn_p2g.predict(tc.z_head, xa, bf.meta_44, pred);
            record(tc, A_F2_ATTN_P2G, pred);
        }

        // Epistemic sensitivity check on holdout_relation
        uint64_t en = 0;
        for (const auto& tc : holdout_cases) {
            if (tc.split != "holdout_relation") continue;
            EpistemicRevisionStore r_con, r_cor;
            EpistemicRevision er{};
            er.target_ref = TaggedRef{(tc.history.empty() ? tc.anchor : tc.history[0]).pkt.act_id.id, RefKind::ACT, {}};
            er.independent_group_key = 7000ULL + en;
            er.public_release_seq = tc.anchor.pkt.public_release_seq;
            er.confidence = 1.0f; er.weight = 1.0f;
            er.rev_id = RevId{8, 100000 + en}; er.kind = RevisionKind::CONTRADICT;  r_con.append_revision(er);
            er.rev_id = RevId{8, 200000 + en}; er.kind = RevisionKind::CORROBORATE; r_cor.append_revision(er);

            BuiltFeat bco{}, bcr{}, baco{}, bacr{};
            build_feat(tc, cfg_full, geom, ev_sc, ev_rl, r_con, bco);
            build_feat(tc, cfg_full, geom, ev_sc, ev_rl, r_cor, bcr);
            build_feat(tc, cfg_ab_epi, geom, ev_sc, ev_rl, r_con, baco);
            build_feat(tc, cfg_ab_epi, geom, ev_sc, ev_rl, r_cor, bacr);

            float xz[V4_DIM]{}, xa_co[V4_DIM + kAttnDim]{}, xa_cr[V4_DIM + kAttnDim]{};
            float xa_aco[V4_DIM + kAttnDim]{}, xa_acr[V4_DIM + kAttnDim]{};
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                xz[d] = tc.z_head[d] - mu_z[d];
                xa_co[d] = xz[d]; xa_cr[d] = xz[d]; xa_aco[d] = xz[d]; xa_acr[d] = xz[d];
            }
            for (uint32_t j = 0; j < kAttnDim; ++j) {
                xa_co[V4_DIM + j] = bco.attn_88[j]; xa_cr[V4_DIM + j] = bcr.attn_88[j];
                xa_aco[V4_DIM + j] = baco.attn_88[j]; xa_acr[V4_DIM + j] = bacr.attn_88[j];
            }

            float pco[V4_DIM]{}, pcr[V4_DIM]{}, paco[V4_DIM]{}, pacr[V4_DIM]{}, dtmp[V4_DIM]{};
            v4_eval_p2a(tc.z_head, bco.f2_704, *w_p2a, false, pco);
            v4_eval_p2a(tc.z_head, bcr.f2_704, *w_p2a, false, pcr);
            sr.epi_shift[A_P2A_FULL] += vec_l2(pco, pcr);

            float gco = 0.0f, gcr = 0.0f;
            p2g.predict(tc.z_head, xz, bco.meta_44, pco, &gco);
            p2g.predict(tc.z_head, xz, bcr.meta_44, pcr, &gcr);
            p2g.predict(tc.z_head, xz, baco.meta_44, paco);
            p2g.predict(tc.z_head, xz, bacr.meta_44, pacr);
            sr.epi_shift[A_P2G_GATED] += vec_l2(pco, pcr);
            sr.epi_shift_abl[A_P2G_GATED] += vec_l2(paco, pacr);
            sr.mean_gate_contra += gco;
            sr.mean_gate_corrob += gcr;

            attn_p2a.predict_disp(xa_co, dtmp); v4_decode_ambient(tc.z_head, dtmp, pco);
            attn_p2a.predict_disp(xa_cr, dtmp); v4_decode_ambient(tc.z_head, dtmp, pcr);
            attn_p2a.predict_disp(xa_aco, dtmp); v4_decode_ambient(tc.z_head, dtmp, paco);
            attn_p2a.predict_disp(xa_acr, dtmp); v4_decode_ambient(tc.z_head, dtmp, pacr);
            sr.epi_shift[A_F2_ATTN_P2A] += vec_l2(pco, pcr);
            sr.epi_shift_abl[A_F2_ATTN_P2A] += vec_l2(paco, pacr);

            attn_p2g.predict(tc.z_head, xa_co, bco.meta_44, pco);
            attn_p2g.predict(tc.z_head, xa_cr, bcr.meta_44, pcr);
            attn_p2g.predict(tc.z_head, xa_aco, baco.meta_44, paco);
            attn_p2g.predict(tc.z_head, xa_acr, bacr.meta_44, pacr);
            sr.epi_shift[A_F2_ATTN_P2G] += vec_l2(pco, pcr);
            sr.epi_shift_abl[A_F2_ATTN_P2G] += vec_l2(paco, pacr);
            ++en;
        }
        if (en > 0) {
            const double inv = 1.0 / en;
            for (int a = 0; a < A_COUNT; ++a) { sr.epi_shift[a] *= inv; sr.epi_shift_abl[a] *= inv; }
            sr.mean_gate_contra *= inv; sr.mean_gate_corrob *= inv;
        }
    }

    // Aggregate and print
    std::printf("\n--- Standard Cosine Error (8 seeds, lower = better) ---\n");
    std::printf("%-16s %15s %9s | %8s %8s %8s %8s | %8s\n",
                "Arm", "Overall (m+-s)", "d_P2a", "h_rel", "h_scope", "h_time", "h_sswap", "ss_acc");
    double st_m[A_COUNT]{}, st_s[A_COUNT]{}, ce_m[A_COUNT]{}, ce_s[A_COUNT]{};
    double st_sp[A_COUNT][4]{}, ce_sp[A_COUNT][4]{}, ssa_m[A_COUNT]{};
    for (int a = 0; a < A_COUNT; ++a) {
        std::vector<double> ov, cov, ssa, ssp[4], csp[4];
        for (uint32_t si = 0; si < kNumSeeds; ++si) {
            ov.push_back(all_sr[si].std_ov[a].mean());
            cov.push_back(all_sr[si].cen_ov[a].mean());
            ssa.push_back(all_sr[si].ss_acc[a].mean());
            for (int s = 0; s < 4; ++s) {
                ssp[s].push_back(all_sr[si].std_sp[a][s].mean());
                csp[s].push_back(all_sr[si].cen_sp[a][s].mean());
            }
        }
        double d;
        mean_std(ov, st_m[a], st_s[a]);
        mean_std(cov, ce_m[a], ce_s[a]);
        mean_std(ssa, ssa_m[a], d);
        for (int s = 0; s < 4; ++s) { mean_std(ssp[s], st_sp[a][s], d); mean_std(csp[s], ce_sp[a][s], d); }
    }
    for (int a = 0; a < A_COUNT; ++a) {
        std::printf("%-16s %7.4f+-%6.4f %+9.4f | %8.4f %8.4f %8.4f %8.4f | %8.3f\n",
                    kArmNames[a], st_m[a], st_s[a], st_m[a] - st_m[A_P2A_FULL],
                    st_sp[a][0], st_sp[a][1], st_sp[a][2], st_sp[a][3], ssa_m[a]);
    }

    std::printf("\n--- Anisotropy-Centered Cosine Error (cone removed via train-only mu_z) ---\n");
    std::printf("%-16s %15s %9s | %8s %8s %8s %8s\n",
                "Arm", "Overall (m+-s)", "d_P2a", "h_rel", "h_scope", "h_time", "h_sswap");
    for (int a = 0; a < A_COUNT; ++a) {
        std::printf("%-16s %7.4f+-%6.4f %+9.4f | %8.4f %8.4f %8.4f %8.4f\n",
                    kArmNames[a], ce_m[a], ce_s[a], ce_m[a] - ce_m[A_P2A_FULL],
                    ce_sp[a][0], ce_sp[a][1], ce_sp[a][2], ce_sp[a][3]);
    }

    std::printf("\n--- Held-Out Epistemic Sensitivity (CONTRADICT vs CORROBORATE) ---\n");
    for (int a : {A_P2A_FULL, A_P2G_GATED, A_F2_ATTN_P2A, A_F2_ATTN_P2G}) {
        double sm = 0, ss = 0, am = 0, as = 0;
        std::vector<double> vs, va;
        for (uint32_t si = 0; si < kNumSeeds; ++si) { vs.push_back(all_sr[si].epi_shift[a]); va.push_back(all_sr[si].epi_shift_abl[a]); }
        mean_std(vs, sm, ss); mean_std(va, am, as);
        std::printf("  %-16s shift_full=%.5f+-%.5f  shift_abl_epi=%.5f+-%.5f\n", kArmNames[a], sm, ss, am, as);
    }
    double gc = 0, gr = 0, dmy = 0;
    std::vector<double> vgc, vgr;
    for (uint32_t si = 0; si < kNumSeeds; ++si) { vgc.push_back(all_sr[si].mean_gate_contra); vgr.push_back(all_sr[si].mean_gate_corrob); }
    mean_std(vgc, gc, dmy); mean_std(vgr, gr, dmy);
    std::printf("  P2g_GATED mean gate: contradict=%.4f corroborate=%.4f\n", gc, gr);

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"E2_c02_alt_laws\",\n  \"n_seeds\": " << kNumSeeds
           << ",\n  \"p2g_gate_contra\": " << gc << ",\n  \"p2g_gate_corrob\": " << gr
           << ",\n  \"arms\": {\n";
        for (int a = 0; a < A_COUNT; ++a) {
            jf << "    \"" << kArmNames[a] << "\": {"
               << "\"std_overall\": " << st_m[a] << ", \"std_std\": " << st_s[a]
               << ", \"cen_overall\": " << ce_m[a] << ", \"cen_std\": " << ce_s[a]
               << ", \"std_splits\": [" << st_sp[a][0] << ", " << st_sp[a][1] << ", " << st_sp[a][2] << ", " << st_sp[a][3] << "]"
               << ", \"cen_splits\": [" << ce_sp[a][0] << ", " << ce_sp[a][1] << ", " << ce_sp[a][2] << ", " << ce_sp[a][3] << "]"
               << ", \"ss_acc\": " << ssa_m[a] << "}" << (a + 1 < A_COUNT ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
        std::printf("\nWrote JSON report: %s\n", out_json.c_str());
    }
    return 0;
}
