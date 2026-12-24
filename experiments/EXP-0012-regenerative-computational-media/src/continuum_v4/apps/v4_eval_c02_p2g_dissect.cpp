// SynapticContinuum V4 (Gen-2) — Experiment E2c: Mechanistic Dissection of P2g_GATED.
// Tests whether P2g_GATED's win comes from the learned Gen-2 metadata gate vs uniform
// dampening (GATE_FIXED_0.5, GATE_FIXED_MEAN, GATE_1.0) or arbitrary variance (GATE_SHUFFLED),
// plus leave-one-out channel ablations, top-10 learned gate weights, and mean gate by
// ScopeKind, epistemic state, and time range.

#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../runtime/context_builder.hpp"
#include "../runtime/relation_store.hpp"
#include "../world_organs/dev_world_c02.hpp"

#include <algorithm>
#include <array>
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

constexpr uint32_t kNumSeeds = 8u;
constexpr uint32_t kAttnDim  = V4_F1_SLOT_WIDTH + 32u;  // 88D
constexpr uint32_t kMetaDim  = 44u;

const char* kMetaNames[kMetaDim] = {
    // slot pooled [32..55] (24 dims)
    "slot.present", "slot.time_known", "slot.domain_compat", "slot.signed_log_dt", "slot.fine_lag_dt",
    "slot.role_obs", "slot.role_img", "slot.role_rec", "slot.role_int", "slot.role_oth",
    "slot.same_track", "slot.track_known", "slot.same_scope", "slot.scope_nested",
    "slot.sk_direct", "slot.sk_reported", "slot.sk_depict_fict", "slot.sk_hypo_recoll",
    "slot.support_mass", "slot.contradict_mass", "slot.ambiguity_mass", "slot.eff_applicability",
    "slot.rel_role_match", "slot.is_rev_target",
    // tail [678..697] (20 dims)
    "tail.horizon_log_dt", "tail.horizon_fine_dt", "tail.horizon_known", "tail.horizon_dom_compat",
    "tail.fsk_direct", "tail.fsk_reported", "tail.fsk_depict_fict", "tail.fsk_hypo_recoll",
    "tail.rel_count_norm", "tail.max_support", "tail.max_contradict", "tail.max_ambiguity",
    "tail.min_applicability", "tail.has_ref_split", "tail.has_ref_unify", "tail.has_nested_depict",
    "tail.rt_own", "tail.rt_older", "tail.rt_ann", "tail.rt_a1"
};

enum DArm : int {
    D_NO_MOTION = 0,
    D_GATE_1_0,
    D_GATE_FIXED_0_5,
    D_GATE_FIXED_MEAN,
    D_GATE_SHUFFLED,
    D_P2G_FULL,
    D_P2G_ABL_REL,
    D_P2G_ABL_EPI,
    D_P2G_ABL_SCOPE,
    D_P2G_ABL_TIME,
    D_P2G_ABL_HIST,
    D_COUNT
};

const char* kArmNames[D_COUNT] = {
    "NO_MOTION",
    "P2g_GATE_1.0",
    "P2g_GATE_FIXED_0.5",
    "P2g_GATE_FIXED_MEAN",
    "P2g_GATE_SHUFFLED",
    "P2g_FULL",
    "P2g_ABL_REL",
    "P2g_ABL_EPI",
    "P2g_ABL_SCOPE",
    "P2g_ABL_TIME",
    "P2g_ABL_HIST"
};

float cos_err(const float a[V4_DIM], const float b[V4_DIM]) {
    double na = 0.0, nb = 0.0, dot = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) { na += a[i]*a[i]; nb += b[i]*b[i]; dot += a[i]*b[i]; }
    const double den = std::sqrt(na * nb);
    return den <= 1e-12 ? 1.0f : v4_clamp(static_cast<float>(1.0 - dot / den), 0.0f, 2.0f);
}

float cen_cos_err(const float a[V4_DIM], const float b[V4_DIM], const float mu[V4_DIM]) {
    double na = 0.0, nb = 0.0, dot = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const double x = a[i] - mu[i], y = b[i] - mu[i];
        na += x*x; nb += y*y; dot += x*y;
    }
    const double den = std::sqrt(na * nb);
    return den <= 1e-12 ? 1.0f : v4_clamp(static_cast<float>(1.0 - dot / den), 0.0f, 2.0f);
}

inline float sigmoid_f(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

bool solve_chol(std::vector<double>& A, uint32_t n, std::vector<double>& B, uint32_t k) {
    std::vector<double> L(static_cast<size_t>(n) * n, 0.0);
    bool ok = false;
    for (int att = 0; att < 5; ++att) {
        const double jit = (att == 0) ? 0.0 : std::pow(10.0, -9.0 + att * 2.0);
        ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double s = A[static_cast<size_t>(i) * n + j] + (i == j ? jit : 0.0);
                for (uint32_t p = 0; p < j; ++p) s -= L[static_cast<size_t>(i)*n+p] * L[static_cast<size_t>(j)*n+p];
                if (i == j) { if (s <= 1e-12 || !std::isfinite(s)) { ok = false; break; } L[static_cast<size_t>(i)*n+j] = std::sqrt(s); }
                else L[static_cast<size_t>(i)*n+j] = s / L[static_cast<size_t>(j)*n+j];
            }
            if (!ok) break;
        }
        if (ok) break;
    }
    if (!ok) return false;
    std::vector<double> y(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            double s = B[static_cast<size_t>(i)*k+c];
            for (uint32_t p = 0; p < i; ++p) s -= L[static_cast<size_t>(i)*n+p] * y[p];
            y[i] = s / L[static_cast<size_t>(i)*n+i];
        }
        for (int i = static_cast<int>(n)-1; i >= 0; --i) {
            const uint32_t ui = static_cast<uint32_t>(i);
            double s = y[ui];
            for (uint32_t p = ui+1u; p < n; ++p) s -= L[static_cast<size_t>(p)*n+ui] * B[static_cast<size_t>(p)*k+c];
            B[static_cast<size_t>(ui)*k+c] = s / L[static_cast<size_t>(ui)*n+ui];
        }
    }
    return true;
}

void fit_ridge_primal(const std::vector<double>& X, const std::vector<double>& Y,
                      uint32_t n, uint32_t f, uint32_t od, double lam, std::vector<double>& W) {
    W.assign(static_cast<size_t>(f) * od, 0.0);
    if (n < f) {
        std::vector<double> G(static_cast<size_t>(n) * n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = i; j < n; ++j) {
                double d = 0.0;
                for (uint32_t c = 0; c < f; ++c) d += X[static_cast<size_t>(i)*f+c] * X[static_cast<size_t>(j)*f+c];
                G[static_cast<size_t>(i)*n+j] = G[static_cast<size_t>(j)*n+i] = d;
            }
            G[static_cast<size_t>(i)*n+i] += lam;
        }
        std::vector<double> rhs = Y;
        if (!solve_chol(G, n, rhs, od)) return;
        for (uint32_t c = 0; c < f; ++c) {
            for (uint32_t i = 0; i < n; ++i) {
                const double xc = X[static_cast<size_t>(i)*f+c];
                for (uint32_t d = 0; d < od; ++d) W[static_cast<size_t>(c)*od+d] += xc * rhs[static_cast<size_t>(i)*od+d];
            }
        }
    } else {
        std::vector<double> H(static_cast<size_t>(f) * f, 0.0), rhs(static_cast<size_t>(f) * od, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t a = 0; a < f; ++a) {
                const double xa = X[static_cast<size_t>(i)*f+a];
                if (xa == 0.0) continue;
                for (uint32_t b = a; b < f; ++b) H[static_cast<size_t>(a)*f+b] += xa * X[static_cast<size_t>(i)*f+b];
                for (uint32_t d = 0; d < od; ++d) rhs[static_cast<size_t>(a)*od+d] += xa * Y[static_cast<size_t>(i)*od+d];
            }
        }
        for (uint32_t a = 0; a < f; ++a) {
            H[static_cast<size_t>(a)*f+a] += lam;
            for (uint32_t b = 0; b < a; ++b) H[static_cast<size_t>(a)*f+b] = H[static_cast<size_t>(b)*f+a];
        }
        if (solve_chol(H, f, rhs, od)) W.swap(rhs);
    }
}

struct EpStep { C02ObservationPacket pkt; C02ScientistTruth truth; };
struct TransitionCase {
    std::string split, family;
    bool is_sswap = false, has_prev = false;
    float z_head[V4_DIM]{}, z_target[V4_DIM]{}, z_wrong[V4_DIM]{};
    float horizon_ms = 1000.0f;
    EpStep anchor;
    std::vector<EpStep> history;
    int64_t rep_dt_ms = 0;
    bool domain_compat = true;
};

struct GatedModel {
    double mean_x[V4_DIM]{}, std_x[V4_DIM]{}, b_y[V4_DIM]{};
    std::vector<double> W;
    double mean_m[kMetaDim]{}, std_m[kMetaDim]{}, w_g[kMetaDim]{}, b_g = 0.0;
    double train_mean_g = 0.5;

    void fit(const std::vector<std::vector<float>>& Xz,
             const std::vector<std::vector<float>>& Xm,
             const std::vector<std::vector<float>>& Yd) {
        const uint32_t n = static_cast<uint32_t>(Xz.size());
        const uint32_t n_val = std::max<uint32_t>(8u, n / 5u);
        const uint32_t n_tr = n - n_val;
        for (uint32_t j = 0; j < V4_DIM; ++j) { mean_x[j] = 0; std_x[j] = 1; b_y[j] = 0; }
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < V4_DIM; ++j) { mean_x[j] += Xz[i][j]; b_y[j] += Yd[i][j]; }
        }
        for (uint32_t j = 0; j < V4_DIM; ++j) { mean_x[j] /= n_tr; b_y[j] /= n_tr; }
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < V4_DIM; ++j) { double df = Xz[i][j] - mean_x[j]; std_x[j] += df * df; }
        }
        for (uint32_t j = 0; j < V4_DIM; ++j) {
            double sd = std::sqrt((std_x[j] - 1.0) / n_tr);
            std_x[j] = (sd > 1e-3) ? sd : 1.0;
        }
        std::vector<double> X_tr(static_cast<size_t>(n_tr) * V4_DIM), Y_tr(static_cast<size_t>(n_tr) * V4_DIM);
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t j = 0; j < V4_DIM; ++j) {
                X_tr[static_cast<size_t>(i)*V4_DIM+j] = (Xz[i][j] - mean_x[j]) / std_x[j];
                Y_tr[static_cast<size_t>(i)*V4_DIM+j] = Yd[i][j] - b_y[j];
            }
        }
        static constexpr double kLams[5] = {0.1, 1.0, 10.0, 100.0, 500.0};
        double best_mse = 1e30;
        for (double lm : kLams) {
            std::vector<double> Wc;
            fit_ridge_primal(X_tr, Y_tr, n_tr, V4_DIM, V4_DIM, lm * (static_cast<double>(V4_DIM) / n_tr), Wc);
            double mse = 0.0;
            for (uint32_t i = n_tr; i < n; ++i) {
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    double p = b_y[d];
                    for (uint32_t j = 0; j < V4_DIM; ++j) p += ((Xz[i][j] - mean_x[j]) / std_x[j]) * Wc[static_cast<size_t>(j)*V4_DIM+d];
                    double e = p - Yd[i][d]; mse += e * e;
                }
            }
            if (mse < best_mse) { best_mse = mse; W.swap(Wc); }
        }
        for (uint32_t j = 0; j < kMetaDim; ++j) { mean_m[j] = 0; std_m[j] = 1; w_g[j] = 0; }
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < kMetaDim; ++j) mean_m[j] += Xm[i][j];
        for (uint32_t j = 0; j < kMetaDim; ++j) mean_m[j] /= n;
        for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j < kMetaDim; ++j) {
            double df = Xm[i][j] - mean_m[j]; std_m[j] += df * df;
        }
        for (uint32_t j = 0; j < kMetaDim; ++j) {
            double sd = std::sqrt((std_m[j] - 1.0) / n);
            std_m[j] = (sd > 1e-3) ? sd : 1.0;
        }
        std::vector<std::array<double, kMetaDim>> M(n);
        std::vector<double> gs(n, 0.5), dn2(n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            float ds[V4_DIM]{}; pred_sem(Xz[i].data(), ds);
            double dot = 0.0, n2 = 0.0;
            for (uint32_t d = 0; d < V4_DIM; ++d) { dot += ds[d] * Yd[i][d]; n2 += ds[d] * ds[d]; }
            dn2[i] = n2;
            gs[i] = (n2 > 1e-6) ? v4_clamp(static_cast<float>(dot / n2), 0.0f, 1.0f) : 0.5;
            for (uint32_t j = 0; j < kMetaDim; ++j) M[i][j] = (Xm[i][j] - mean_m[j]) / std_m[j];
        }
        b_g = 0.0;
        for (int ep = 0; ep < 200; ++ep) {
            double gw[kMetaDim]{}, gb = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                double z = b_g;
                for (uint32_t j = 0; j < kMetaDim; ++j) z += w_g[j] * M[i][j];
                double g = sigmoid_f(static_cast<float>(z));
                double err = (g - gs[i]) * g * (1.0 - g) * (dn2[i] + 0.01);
                gb += err;
                for (uint32_t j = 0; j < kMetaDim; ++j) gw[j] += err * M[i][j];
            }
            const double inv = 1.0 / n;
            b_g -= 0.05 * gb * inv;
            for (uint32_t j = 0; j < kMetaDim; ++j) w_g[j] -= 0.05 * (gw[j] * inv + 0.1 * w_g[j]);
        }
        double gsum = 0.0;
        for (uint32_t i = 0; i < n; ++i) gsum += eval_g(Xm[i].data());
        train_mean_g = gsum / n;
    }

    void pred_sem(const float* xz, float out_d[V4_DIM]) const {
        for (uint32_t d = 0; d < V4_DIM; ++d) out_d[d] = static_cast<float>(b_y[d]);
        for (uint32_t j = 0; j < V4_DIM; ++j) {
            const float xj = static_cast<float>((xz[j] - mean_x[j]) / std_x[j]);
            const double* wr = W.data() + static_cast<size_t>(j) * V4_DIM;
            for (uint32_t d = 0; d < V4_DIM; ++d) out_d[d] += static_cast<float>(xj * wr[d]);
        }
    }
    float eval_g(const float* xm) const {
        double z = b_g;
        for (uint32_t j = 0; j < kMetaDim; ++j) z += w_g[j] * ((xm[j] - mean_m[j]) / std_m[j]);
        return sigmoid_f(static_cast<float>(z));
    }
};

void extract_meta(const TransitionCase& tc,
                  const ContextBuilderConfig& cfg,
                  const GeometryProfile& geom,
                  const ScopeStore& scopes,
                  const RelationStore& rels,
                  const EpistemicRevisionStore& revs,
                  float meta_out[kMetaDim]) {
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

    auto cbo = cb.build(in, nullptr, nullptr, nullptr, &retained);
    float svecs[V4_F1_SLOTS][V4_DIM]{}, f2[V4_F1_BASE_DIM]{};
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        if (!cbo.item.slots[s].present) continue;
        auto it = vmap.find(hash_logical_id(cbo.item.slots[s].act_id.id));
        std::memcpy(svecs[s], (it != vmap.end()) ? it->second : tc.z_head, sizeof(svecs[s]));
    }
    ModulationSnapshot mod{};
    v4_compute_f1_base(svecs, cbo.item.slots, geom.proj32_mat,
                       geom.proj32_mode == Proj32Mode::IDENTITY_SLICE_SCALED,
                       mod, in.horizon_ms, in.horizon_known != 0, f2,
                       cbo.item.rel_summary, cbo.item.route_density,
                       cbo.item.horizon_domain_compat, cbo.item.frontier_scope_kind,
                       cbo.item.horizon_log_dt, cbo.item.horizon_fine_dt);

    std::memset(meta_out, 0, sizeof(float) * kMetaDim);
    float logits[V4_F1_SLOTS]{}, wsum = 0.0f, max_l = -1e30f;
    bool pres[V4_F1_SLOTS]{};
    uint32_t np = 0;
    for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
        const auto& sl = cbo.item.slots[s];
        if (!sl.present) continue;
        pres[s] = true; ++np;
        logits[s] = 2.0f * v4_vec_dot(tc.z_head, svecs[s], V4_DIM)
                  + 1.0f * (sl.is_revision_target ? 1.0f : 0.0f)
                  + 0.7f * (sl.relation_role_match ? 1.0f : 0.0f)
                  + 0.5f * (sl.same_scope ? 1.0f : 0.0f);
        if (logits[s] > max_l) max_l = logits[s];
    }
    if (np > 0) {
        float w[V4_F1_SLOTS]{};
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) if (pres[s]) { w[s] = std::exp(logits[s] - max_l); wsum += w[s]; }
        const float inv = (wsum > 1e-12f) ? (1.0f / wsum) : 0.0f;
        for (uint32_t s = 0; s < V4_F1_SLOTS; ++s) {
            if (!pres[s]) continue;
            const float ws = w[s] * inv;
            const float* src = f2 + s * V4_F1_SLOT_WIDTH + 32u;
            for (uint32_t j = 0; j < 24u; ++j) meta_out[j] += ws * src[j];
        }
    }
    const uint32_t tail = V4_F1_SLOTS * V4_F1_SLOT_WIDTH;
    for (uint32_t j = 0; j < 20u; ++j) meta_out[24u + j] = f2[tail + 6u + j];
}

bool load_real_prefix_vecs(const std::string& bin_path,
                           const std::string& manifest_path,
                           std::unordered_map<std::string, std::array<float, V4_DIM>>& out_map) {
    out_map.clear();
    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, src_dim = 0;
    bf.read(reinterpret_cast<char*>(&n), sizeof(n));
    bf.read(reinterpret_cast<char*>(&src_dim), sizeof(src_dim));
    if (!bf || n == 0 || src_dim < V4_DIM) return false;
    std::vector<float> raw(static_cast<size_t>(n) * src_dim);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    std::ifstream mf(manifest_path);
    if (!mf) return false;
    std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    size_t pos = text.find("\"prefixes\"");
    if (pos == std::string::npos) return false;
    while (true) {
        size_t id_pos = text.find("\"id\"", pos);
        if (id_pos == std::string::npos) break;
        size_t colon = text.find(':', id_pos);
        size_t ns = colon + 1;
        while (ns < text.size() && (text[ns] == ' ' || text[ns] == '\t')) ++ns;
        char* endp = nullptr;
        unsigned long idx = std::strtoul(text.c_str() + ns, &endp, 10);
        size_t pp = text.find("\"suffix_swap_pair_id\"", static_cast<size_t>(endp - text.c_str()));
        if (pp == std::string::npos) break;
        size_t q1 = text.find('"', text.find(':', pp) + 1);
        size_t q2 = text.find('"', q1 + 1);
        std::string pid = text.substr(q1 + 1, q2 - q1 - 1);
        pos = q2 + 1;
        if (idx < n) {
            std::array<float, V4_DIM> v{};
            std::memcpy(v.data(), raw.data() + static_cast<size_t>(idx) * src_dim, sizeof(float) * V4_DIM);
            if (v4_normalize_safe(v.data(), v.data(), V4_DIM)) out_map[pid] = v;
        }
    }
    return out_map.size() == n;
}

void mean_std(const std::vector<double>& xs, double& m, double& sd) {
    m = sd = 0.0; if (xs.empty()) return;
    for (double v : xs) m += v; m /= xs.size();
    double v2 = 0.0; for (double v : xs) { double d = v - m; v2 += d * d; }
    sd = std::sqrt(v2 / xs.size());
}

const char* sk_name(ScopeKind k) {
    switch (k) {
        case ScopeKind::DIRECT_OBSERVED:     return "DIRECT_OBSERVED";
        case ScopeKind::REPORTED_CLAIM:      return "REPORTED_CLAIM";
        case ScopeKind::DEPICTED_MEDIA:      return "DEPICTED_MEDIA";
        case ScopeKind::FICTIONAL_WORLD:     return "FICTIONAL_WORLD";
        case ScopeKind::RECORDING_ARCHIVE:   return "RECORDING_ARCHIVE";
        case ScopeKind::HYPOTHETICAL_NATIVE: return "HYPOTHETICAL_NATIVE";
        case ScopeKind::RECOLLECTION:        return "RECOLLECTION";
        default:                             return "UNKNOWN";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string bin_path = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin";
    std::string items_path = "configs/v4_world_dev_c02_items.json";
    std::string prefix_bin = "/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_prefixes_eg2.bin";
    std::string prefix_manifest = "configs/v4_world_dev_c02_prefixes_manifest.json";
    std::string out_json = "/mnt/work/v4_scratch/campaign02/eval_c02_p2g_dissect.json";
    uint64_t seed_base = 20262001ULL;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-base") seed_base = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out") out_json = argv[++i];
    }

    std::unordered_map<std::string, std::array<float, V4_DIM>> pvecs;
    if (!load_real_prefix_vecs(prefix_bin, prefix_manifest, pvecs)) {
        std::fprintf(stderr, "ERROR: failed to load real prefix EG2 vectors\n"); return 1;
    }
    GeometryProfile geom; geom.init_matryoshka_identity_scaled(1ULL, 1u);
    DevWorldC02 world;
    C02WorldConfig wc{}; wc.seed = seed_base; wc.geom_key = geom.key; wc.split = C02Split::ALL; wc.record_truths = true;
    if (!world.load(bin_path, items_path, wc)) {
        std::fprintf(stderr, "ERROR: failed to load DevWorldC02\n"); return 1;
    }

    std::map<std::string, std::vector<EpStep>> episodes;
    std::vector<std::string> pair_ids;
    std::unordered_map<std::string, bool> seen_p;
    std::vector<EpStep> all_steps;
    C02ObservationPacket pkt{}; uint64_t sim_t = 1000ULL;
    while (world.emit_next(pkt, sim_t)) {
        sim_t += 1000ULL;
        EpStep st{pkt, world.truths().back()};
        all_steps.push_back(st);
        episodes[st.truth.episode_id].push_back(st);
        if (!st.truth.suffix_swap_pair_id.empty() && !seen_p[st.truth.suffix_swap_pair_id]) {
            seen_p[st.truth.suffix_swap_pair_id] = true; pair_ids.push_back(st.truth.suffix_swap_pair_id);
        }
    }
    std::sort(pair_ids.begin(), pair_ids.end());

    std::vector<TransitionCase> train_cases, eval_cases;
    for (const auto& kv : episodes) {
        const auto& ep = kv.second;
        if (ep.size() < 2u || ep[0].truth.split == "holdout_suffix_swap") continue;
        for (size_t i = 0; i + 1u < ep.size(); ++i) {
            TransitionCase tc{};
            tc.split = ep[i].truth.split; tc.family = ep[i].truth.family; tc.anchor = ep[i];
            std::memcpy(tc.z_head, ep[i].pkt.z256, sizeof(tc.z_head));
            std::memcpy(tc.z_target, ep[i + 1u].pkt.z256, sizeof(tc.z_target));
            tc.horizon_ms = static_cast<float>(ep[i + 1u].pkt.sim_time_ms - ep[i].pkt.sim_time_ms);
            for (size_t h = 0; h <= i; ++h) tc.history.push_back(ep[h]);
            if (i >= 1u) {
                const auto& pr = ep[i - 1u].pkt;
                const auto& cu = ep[i].pkt;
                if (pr.rep_time.time_domain_id != 0 && cu.rep_time.time_domain_id != 0 &&
                    pr.rep_time.time_domain_id == cu.rep_time.time_domain_id &&
                    pr.rep_time.rep_time_known && cu.rep_time.rep_time_known) {
                    tc.domain_compat = true;
                    tc.rep_dt_ms = pr.rep_time.rep_time_ms - cu.rep_time.rep_time_ms;
                } else {
                    tc.domain_compat = false;
                }
            }
            if (tc.split == "train_dev") train_cases.push_back(tc);
            else eval_cases.push_back(tc);
        }
    }
    for (const auto& pid : pair_ids) {
        C02ObservationPacket pa{}, oa{}, pb{}, ob{};
        if (!world.emit_suffix_swap_pair(pid, 0u, 50000ULL, pa, oa)) continue;
        if (!world.emit_suffix_swap_pair(pid, 1u, 50000ULL, pb, ob)) continue;
        auto pit = pvecs.find(pid);
        if (pit != pvecs.end()) { std::memcpy(pa.z256, pit->second.data(), sizeof(pa.z256)); std::memcpy(pb.z256, pit->second.data(), sizeof(pb.z256)); }
        C02ScientistTruth tr{}; tr.split = "holdout_suffix_swap";
        TransitionCase ca{}; ca.split = tr.split; ca.is_sswap = true; ca.anchor = EpStep{pa, tr};
        std::memcpy(ca.z_head, pa.z256, sizeof(ca.z_head)); std::memcpy(ca.z_target, oa.z256, sizeof(ca.z_target)); std::memcpy(ca.z_wrong, ob.z256, sizeof(ca.z_wrong));
        ca.history.push_back(ca.anchor); eval_cases.push_back(ca);
        TransitionCase cb{}; cb.split = tr.split; cb.is_sswap = true; cb.anchor = EpStep{pb, tr};
        std::memcpy(cb.z_head, pb.z256, sizeof(cb.z_head)); std::memcpy(cb.z_target, ob.z256, sizeof(cb.z_target)); std::memcpy(cb.z_wrong, oa.z256, sizeof(cb.z_wrong));
        cb.history.push_back(cb.anchor); eval_cases.push_back(cb);
    }

    auto mk_cfg = [](DArm a) {
        ContextBuilderConfig c{}; c.law = ContextLaw::C2_DIVERSE; c.shortlist_cap = 16u;
        if (a == D_P2G_ABL_REL)   c.ablate_relations       = true;
        if (a == D_P2G_ABL_EPI)   c.ablate_epistemic       = true;
        if (a == D_P2G_ABL_SCOPE) c.ablate_scope           = true;
        if (a == D_P2G_ABL_TIME)  c.ablate_multiscale_time = true;
        if (a == D_P2G_ABL_HIST)  c.ablate_history         = true;
        return c;
    };

    std::vector<double> std_ov[D_COUNT], cen_ov[D_COUNT], std_rel[D_COUNT], std_scope[D_COUNT], std_time[D_COUNT], std_ss[D_COUNT];
    double w_g_sum[kMetaDim]{}, w_g_abs_sum[kMetaDim]{};
    std::map<int, std::pair<double, uint64_t>> gate_by_scope;
    std::map<std::string, std::pair<double, uint64_t>> gate_by_time, gate_by_epi;

    for (uint32_t si = 0; si < kNumSeeds; ++si) {
        std::mt19937_64 rng(seed_base + si);
        std::vector<size_t> ord(train_cases.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
        std::shuffle(ord.begin(), ord.end(), rng);

        ScopeStore tr_sc, ev_sc; RelationStore tr_rl, ev_rl; EpistemicRevisionStore tr_rv, ev_rv;
        for (const auto& st : all_steps) {
            if (st.pkt.has_scope && st.pkt.scope.scope_id.valid()) ev_sc.register_scope(st.pkt.scope);
            if (st.pkt.has_relation && st.pkt.relation.rel_id.valid()) ev_rl.add_relation(st.pkt.relation, &ev_sc);
            if (st.pkt.has_revision && st.pkt.revision.rev_id.valid()) ev_rv.append_revision(st.pkt.revision);
            if (st.truth.split != "train_dev") continue;
            if (st.pkt.has_scope && st.pkt.scope.scope_id.valid()) tr_sc.register_scope(st.pkt.scope);
            if (st.pkt.has_relation && st.pkt.relation.rel_id.valid()) tr_rl.add_relation(st.pkt.relation, &tr_sc);
            if (st.pkt.has_revision && st.pkt.revision.rev_id.valid()) tr_rv.append_revision(st.pkt.revision);
        }

        float mu_z[V4_DIM]{};
        for (const auto& tc : train_cases) for (uint32_t d = 0; d < V4_DIM; ++d) mu_z[d] += tc.z_head[d];
        for (uint32_t d = 0; d < V4_DIM; ++d) mu_z[d] /= static_cast<float>(train_cases.size());

        // Fit full & ablated P2g models
        auto fit_arm = [&](DArm a, GatedModel& gm) {
            const auto cfg = mk_cfg(a);
            std::vector<std::vector<float>> Xz, Xm, Yd;
            for (size_t k : ord) {
                const auto& tc = train_cases[k];
                std::vector<float> xz(V4_DIM), xm(kMetaDim), yd(V4_DIM);
                for (uint32_t d = 0; d < V4_DIM; ++d) { xz[d] = tc.z_head[d] - mu_z[d]; yd[d] = tc.z_target[d] - tc.z_head[d]; }
                extract_meta(tc, cfg, geom, tr_sc, tr_rl, tr_rv, xm.data());
                Xz.push_back(std::move(xz)); Xm.push_back(std::move(xm)); Yd.push_back(std::move(yd));
            }
            gm.fit(Xz, Xm, Yd);
        };

        GatedModel gm_full, gm_ar, gm_ae, gm_as, gm_at, gm_ah;
        fit_arm(D_P2G_FULL,      gm_full);
        fit_arm(D_P2G_ABL_REL,   gm_ar);
        fit_arm(D_P2G_ABL_EPI,   gm_ae);
        fit_arm(D_P2G_ABL_SCOPE, gm_as);
        fit_arm(D_P2G_ABL_TIME,  gm_at);
        fit_arm(D_P2G_ABL_HIST,  gm_ah);

        for (uint32_t j = 0; j < kMetaDim; ++j) {
            w_g_sum[j] += gm_full.w_g[j];
            w_g_abs_sum[j] += std::fabs(gm_full.w_g[j]);
        }

        // Precompute shuffled gate vector for D_GATE_SHUFFLED
        std::vector<float> eval_gates(eval_cases.size(), 0.5f);
        std::vector<std::array<float, kMetaDim>> eval_metas(eval_cases.size());
        for (size_t i = 0; i < eval_cases.size(); ++i) {
            extract_meta(eval_cases[i], mk_cfg(D_P2G_FULL), geom, ev_sc, ev_rl, ev_rv, eval_metas[i].data());
            eval_gates[i] = gm_full.eval_g(eval_metas[i].data());
            // Breakdowns
            const int sk = static_cast<int>(eval_cases[i].anchor.pkt.scope.kind);
            gate_by_scope[sk].first += eval_gates[i]; gate_by_scope[sk].second += 1u;
            std::string tk = "incompatible";
            if (eval_cases[i].domain_compat) {
                const int64_t adt = std::llabs(eval_cases[i].rep_dt_ms);
                if (adt <= 60000LL) tk = "short_<=60s";
                else if (adt >= 365LL * 86400LL * 1000LL) tk = "long_>=1y";
                else tk = "mid_60s..1y";
            }
            gate_by_time[tk].first += eval_gates[i]; gate_by_time[tk].second += 1u;
        }
        std::vector<float> shuf_gates = eval_gates;
        std::shuffle(shuf_gates.begin(), shuf_gates.end(), rng);

        // Epistemic state gate breakdown on holdout_relation
        uint64_t en = 0;
        for (const auto& tc : eval_cases) {
            if (tc.split != "holdout_relation") continue;
            EpistemicRevisionStore r_cl, r_co, r_cr;
            EpistemicRevision er{};
            er.target_ref = TaggedRef{(tc.history.empty() ? tc.anchor : tc.history[0]).pkt.act_id.id, RefKind::ACT, {}};
            er.independent_group_key = 5000ULL + en; er.public_release_seq = tc.anchor.pkt.public_release_seq;
            er.confidence = 1.0f; er.weight = 1.0f;
            er.rev_id = RevId{7, 10000 + en}; er.kind = RevisionKind::CONTRADICT;  r_co.append_revision(er);
            er.rev_id = RevId{7, 20000 + en}; er.kind = RevisionKind::CORROBORATE; r_cr.append_revision(er);
            float m_cl[kMetaDim]{}, m_co[kMetaDim]{}, m_cr[kMetaDim]{};
            extract_meta(tc, mk_cfg(D_P2G_FULL), geom, ev_sc, ev_rl, r_cl, m_cl);
            extract_meta(tc, mk_cfg(D_P2G_FULL), geom, ev_sc, ev_rl, r_co, m_co);
            extract_meta(tc, mk_cfg(D_P2G_FULL), geom, ev_sc, ev_rl, r_cr, m_cr);
            gate_by_epi["clean"].first       += gm_full.eval_g(m_cl); gate_by_epi["clean"].second       += 1u;
            gate_by_epi["corroborate"].first += gm_full.eval_g(m_cr); gate_by_epi["corroborate"].second += 1u;
            gate_by_epi["contradict"].first  += gm_full.eval_g(m_co); gate_by_epi["contradict"].second  += 1u;
            ++en;
        }

        double s_ov[D_COUNT]{}, c_ov[D_COUNT]{}, s_rel[D_COUNT]{}, s_scp[D_COUNT]{}, s_tim[D_COUNT]{}, s_ss[D_COUNT]{};
        uint64_t n_rel = 0, n_scp = 0, n_tim = 0, n_ss = 0;

        auto rec = [&](const TransitionCase& tc, DArm a, const float p[V4_DIM]) {
            const float es = cos_err(p, tc.z_target), ec = cen_cos_err(p, tc.z_target, mu_z);
            s_ov[a] += es; c_ov[a] += ec;
            if (tc.split == "holdout_relation") s_rel[a] += es;
            else if (tc.split == "holdout_scope") s_scp[a] += es;
            else if (tc.split == "holdout_time") s_tim[a] += es;
            else if (tc.split == "holdout_suffix_swap") s_ss[a] += es;
        };

        auto eval_gm = [&](const TransitionCase& tc, const GatedModel& gm, DArm a, float g_override = -1.0f) {
            float xz[V4_DIM]{}, xm[kMetaDim]{}, ds[V4_DIM]{}, p[V4_DIM]{};
            for (uint32_t d = 0; d < V4_DIM; ++d) xz[d] = tc.z_head[d] - mu_z[d];
            gm.pred_sem(xz, ds);
            float g = g_override;
            if (g < 0.0f) {
                extract_meta(tc, mk_cfg(a), geom, ev_sc, ev_rl, ev_rv, xm);
                g = gm.eval_g(xm);
            }
            for (uint32_t d = 0; d < V4_DIM; ++d) ds[d] *= g;
            v4_decode_ambient(tc.z_head, ds, p);
            rec(tc, a, p);
        };

        for (size_t i = 0; i < eval_cases.size(); ++i) {
            const auto& tc = eval_cases[i];
            if (tc.split == "holdout_relation") ++n_rel;
            else if (tc.split == "holdout_scope") ++n_scp;
            else if (tc.split == "holdout_time") ++n_tim;
            else if (tc.split == "holdout_suffix_swap") ++n_ss;

            rec(tc, D_NO_MOTION, tc.z_head);
            eval_gm(tc, gm_full, D_GATE_1_0, 1.0f);
            eval_gm(tc, gm_full, D_GATE_FIXED_0_5, 0.5f);
            eval_gm(tc, gm_full, D_GATE_FIXED_MEAN, static_cast<float>(gm_full.train_mean_g));
            eval_gm(tc, gm_full, D_GATE_SHUFFLED, shuf_gates[i]);
            eval_gm(tc, gm_full, D_P2G_FULL, eval_gates[i]);
            eval_gm(tc, gm_ar,   D_P2G_ABL_REL);
            eval_gm(tc, gm_ae,   D_P2G_ABL_EPI);
            eval_gm(tc, gm_as,   D_P2G_ABL_SCOPE);
            eval_gm(tc, gm_at,   D_P2G_ABL_TIME);
            eval_gm(tc, gm_ah,   D_P2G_ABL_HIST);
        }

        const double n_tot = static_cast<double>(eval_cases.size());
        for (int a = 0; a < D_COUNT; ++a) {
            std_ov[a].push_back(s_ov[a] / n_tot);
            cen_ov[a].push_back(c_ov[a] / n_tot);
            std_rel[a].push_back(n_rel ? s_rel[a] / n_rel : 0.0);
            std_scope[a].push_back(n_scp ? s_scp[a] / n_scp : 0.0);
            std_time[a].push_back(n_tim ? s_tim[a] / n_tim : 0.0);
            std_ss[a].push_back(n_ss ? s_ss[a] / n_ss : 0.0);
        }
    }

    double full_std_m = 0, full_std_s = 0;
    mean_std(std_ov[D_P2G_FULL], full_std_m, full_std_s);

    std::printf("=== Experiment E2c: P2g_GATED Mechanistic Dissection (seed_base=%llu, n=8) ===\n",
                static_cast<unsigned long long>(seed_base));
    std::printf("%-22s %15s %9s %15s | %8s %8s %8s %8s\n",
                "Arm", "Std (m+-s)", "d_FULL", "Cen (m+-s)", "h_rel", "h_scope", "h_time", "h_sswap");
    for (int a = 0; a < D_COUNT; ++a) {
        double sm, ss, cm, cs, rm, scm, tm, ssm, d;
        mean_std(std_ov[a], sm, ss); mean_std(cen_ov[a], cm, cs);
        mean_std(std_rel[a], rm, d); mean_std(std_scope[a], scm, d);
        mean_std(std_time[a], tm, d); mean_std(std_ss[a], ssm, d);
        std::printf("%-22s %7.4f+-%6.4f %+9.4f %7.4f+-%6.4f | %8.4f %8.4f %8.4f %8.4f\n",
                    kArmNames[a], sm, ss, sm - full_std_m, cm, cs, rm, scm, tm, ssm);
    }

    // Top-10 learned gate weights
    std::vector<std::pair<double, uint32_t>> ranked;
    for (uint32_t j = 0; j < kMetaDim; ++j) ranked.push_back({w_g_abs_sum[j] / kNumSeeds, j});
    std::sort(ranked.rbegin(), ranked.rend());
    std::printf("\n--- Top-10 Learned Gate Weights (mean across 8 seeds) ---\n");
    for (size_t i = 0; i < 10 && i < ranked.size(); ++i) {
        const uint32_t j = ranked[i].second;
        std::printf("  %2zu. %-24s  mean_w=%+.5f  mean_abs=%.5f\n",
                    i + 1, kMetaNames[j], w_g_sum[j] / kNumSeeds, ranked[i].first);
    }

    std::printf("\n--- Mean Gate g(c) by ScopeKind ---\n");
    for (const auto& kv : gate_by_scope) {
        std::printf("  %-20s  g=%.4f  (n=%llu)\n", sk_name(static_cast<ScopeKind>(kv.first)),
                    kv.second.first / kv.second.second, static_cast<unsigned long long>(kv.second.second));
    }
    std::printf("\n--- Mean Gate g(c) by Epistemic State (holdout_relation) ---\n");
    for (const auto& kv : gate_by_epi) {
        std::printf("  %-20s  g=%.4f  (n=%llu)\n", kv.first.c_str(),
                    kv.second.first / kv.second.second, static_cast<unsigned long long>(kv.second.second));
    }
    std::printf("\n--- Mean Gate g(c) by Time Range ---\n");
    for (const auto& kv : gate_by_time) {
        std::printf("  %-20s  g=%.4f  (n=%llu)\n", kv.first.c_str(),
                    kv.second.first / kv.second.second, static_cast<unsigned long long>(kv.second.second));
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"E2c_p2g_dissect\",\n  \"seed_base\": " << seed_base
           << ",\n  \"arms\": {\n";
        for (int a = 0; a < D_COUNT; ++a) {
            double sm, ss, cm, cs, rm, scm, tm, ssm, d;
            mean_std(std_ov[a], sm, ss); mean_std(cen_ov[a], cm, cs);
            mean_std(std_rel[a], rm, d); mean_std(std_scope[a], scm, d);
            mean_std(std_time[a], tm, d); mean_std(std_ss[a], ssm, d);
            jf << "    \"" << kArmNames[a] << "\": {\"std\": " << sm << ", \"std_sd\": " << ss
               << ", \"cen\": " << cm << ", \"cen_sd\": " << cs
               << ", \"h_rel\": " << rm << ", \"h_scope\": " << scm
               << ", \"h_time\": " << tm << ", \"h_sswap\": " << ssm << "}"
               << (a + 1 < D_COUNT ? "," : "") << "\n";
        }
        jf << "  },\n  \"top10_gate_weights\": [\n";
        for (size_t i = 0; i < 10 && i < ranked.size(); ++i) {
            const uint32_t j = ranked[i].second;
            jf << "    {\"name\": \"" << kMetaNames[j] << "\", \"mean_w\": " << (w_g_sum[j] / kNumSeeds)
               << ", \"mean_abs\": " << ranked[i].first << "}" << (i + 1 < 10 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
        std::printf("\nWrote JSON report: %s\n", out_json.c_str());
    }
    return 0;
}
