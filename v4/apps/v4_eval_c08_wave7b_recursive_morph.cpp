// Campaign 08 Wave 7B — I72-R: Recursive Contrastive Morphogenesis Cascade
//
// Tests whether a single unified recursive silence law:
//   Extract(MP) -> Active Self-Experiment(Hits vs Misses) -> Cross-Validated Split(Welch t>=2.8) -> Recurse
// automatically adapts its developmental tree depth to the true hidden causal complexity
// of an O(64)-rotated world buried under high-variance irrelevant clutter:
//   - World 0 (Null Isotropic):   0 regimes -> should yield ~0 splits, ~0 ops, 0 FP
//   - World 1 (Single Law):       1 regime  -> should yield ~0 splits, 1 op (no over-splitting!)
//   - World 2 (2 Hidden Regimes): 2 regimes -> should yield ~1 split,  2 ops
//   - World 3 (3 Hidden Regimes): 3 regimes -> should yield ~2 splits, 3 ops (recursive child split!)
//
// Compares against STATIC_GLOBAL_OP on World 3 (paired world seeds).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

struct Vec { float v[D]{}; };

inline float dot(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i];
    return s;
}
inline float norm(const Vec& a) { return std::sqrt(std::max(0.0f, dot(a, a))); }
inline Vec normalize(const Vec& a) {
    Vec r = a; float n = norm(r);
    if (n > 1e-8f) { float inv = 1.0f / n; for (int i = 0; i < D; ++i) r.v[i] *= inv; }
    return r;
}
inline Vec add_scaled(const Vec& a, const Vec& b, float sb) {
    Vec r; for (int i = 0; i < D; ++i) r.v[i] = a.v[i] + sb * b.v[i]; return r;
}
inline Vec sub(const Vec& a, const Vec& b) { return add_scaled(a, b, -1.0f); }

Vec rand_gauss(std::mt19937& rng, float sigma = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sigma);
    Vec r; for (int i = 0; i < D; ++i) r.v[i] = nd(rng); return r;
}
Vec rand_unit(std::mt19937& rng) { return normalize(rand_gauss(rng, 1.0f)); }

std::vector<Vec> random_orthonormal_frame(std::mt19937& rng, int k) {
    std::vector<Vec> basis; basis.reserve(k);
    for (int i = 0; i < k; ++i) {
        Vec u = rand_gauss(rng, 1.0f);
        for (const auto& b : basis) u = add_scaled(u, b, -dot(u, b));
        basis.push_back(normalize(u));
    }
    return basis;
}

bool extract_mp_operator(const std::vector<Vec>& deltas, Vec& out_op) {
    out_op = Vec{};
    const int N = static_cast<int>(deltas.size());
    if (N < 8) return false;
    Vec v = normalize(deltas[0]);
    if (norm(v) < 1e-6f) return false;
    float lam = 0.0f;
    for (int it = 0; it < 20; ++it) {
        Vec w{};
        for (int i = 0; i < N; ++i) {
            float c = dot(deltas[i], v);
            for (int j = 0; j < D; ++j) w.v[j] += c * deltas[i].v[j];
        }
        for (int j = 0; j < D; ++j) w.v[j] /= static_cast<float>(N);
        lam = norm(w);
        if (lam < 1e-8f) return false;
        v = normalize(w);
    }
    float s = 0.0f;
    for (int i = 0; i < N; ++i) s += dot(deltas[i], v);
    if (s < 0.0f) for (int j = 0; j < D; ++j) v.v[j] = -v.v[j];
    const float gamma = static_cast<float>(D) / static_cast<float>(N);
    const float mp_edge = (1.0f / static_cast<float>(D)) * (1.0f + std::sqrt(gamma)) * (1.0f + std::sqrt(gamma));
    if (lam / std::max(1e-8f, mp_edge) < 1.25f) return false;
    out_op = v;
    return true;
}

float welch_t_stat(const std::vector<Vec>& A, const std::vector<Vec>& B, const Vec& u) {
    if (A.size() < 4 || B.size() < 4) return 0.0f;
    auto st = [&](const std::vector<Vec>& S) {
        double m = 0.0; for (const auto& x : S) m += dot(x, u); m /= S.size();
        double v = 0.0; for (const auto& x : S) { double d = dot(x, u) - m; v += d * d; }
        v /= std::max<size_t>(1, S.size() - 1);
        return std::pair<double, double>(m, v);
    };
    auto [ma, va] = st(A);
    auto [mb, vb] = st(B);
    return static_cast<float>(std::fabs(ma - mb) / std::sqrt(va / A.size() + vb / B.size() + 1e-9));
}

struct Transition {
    Vec src, dst, delta;
    int regime;
};

struct HierWorld {
    int n_regimes = 0;
    Vec c1, c2;              // Orthogonal hidden causal context axes
    std::vector<Vec> ops;    // True operators for regimes 0..n_regimes-1
    std::vector<Transition> obs;
    std::vector<Transition> heldout_c; // Deepest regime (regime 2) held-out test
    std::vector<Vec> witness_bank_c;
};

HierWorld make_hier_world(std::mt19937& rng, int n_regimes) {
    HierWorld w;
    w.n_regimes = n_regimes;
    // 0,1 = context axes c1, c2; 2,3,4 = ops T0, T1, T2; 5,6,7 = high-variance clutter
    auto basis = random_orthonormal_frame(rng, 8);
    w.c1 = basis[0];
    w.c2 = basis[1];
    w.ops = {basis[2], basis[3], basis[4]};

    auto sample_anchor = [&](int reg) -> Vec {
        Vec x = rand_gauss(rng, 0.12f);
        if (n_regimes > 0) {
            if (reg == 0) {
                x = add_scaled(x, w.c1, +0.62f);
            } else if (reg == 1) {
                x = add_scaled(x, w.c1, -0.62f);
                if (n_regimes == 3) x = add_scaled(x, w.c2, +0.62f);
            } else {
                x = add_scaled(x, w.c1, -0.62f);
                x = add_scaled(x, w.c2, -0.62f);
            }
            // High-variance irrelevant clutter (std=1.20 >> 0.62)
            std::normal_distribution<float> clutter(0.0f, 1.20f);
            for (int k = 5; k <= 7; ++k) x = add_scaled(x, basis[k], clutter(rng));
        }
        return normalize(x);
    };

    auto make_tr = [&](int reg) -> Transition {
        Transition tr;
        tr.regime = reg;
        tr.src = sample_anchor(reg);
        if (n_regimes == 0) {
            tr.dst = rand_unit(rng);
        } else {
            Vec noise = rand_gauss(rng, 0.11f);
            tr.dst = normalize(add_scaled(add_scaled(tr.src, w.ops[reg], 0.92f), noise, 1.0f));
        }
        tr.delta = normalize(sub(tr.dst, tr.src));
        return tr;
    };

    if (n_regimes == 0) {
        for (int i = 0; i < 84; ++i) w.obs.push_back(make_tr(0));
    } else if (n_regimes == 1) {
        for (int i = 0; i < 84; ++i) w.obs.push_back(make_tr(0));
    } else if (n_regimes == 2) {
        for (int i = 0; i < 52; ++i) w.obs.push_back(make_tr(0));
        for (int i = 0; i < 32; ++i) w.obs.push_back(make_tr(1));
    } else {
        // 3 nested regimes: 48 in R0, 26 in R1, 18 in R2 (hierarchical dilution!)
        for (int i = 0; i < 48; ++i) w.obs.push_back(make_tr(0));
        for (int i = 0; i < 26; ++i) w.obs.push_back(make_tr(1));
        for (int i = 0; i < 18; ++i) w.obs.push_back(make_tr(2));
    }

    int target_reg = std::max(0, n_regimes - 1);
    for (int i = 0; i < 20; ++i) {
        auto tr = make_tr(target_reg);
        w.heldout_c.push_back(tr);
        w.witness_bank_c.push_back(tr.dst);
    }
    for (int i = 0; i < 40; ++i) w.witness_bank_c.push_back(rand_unit(rng));
    return w;
}

struct MorphNode {
    bool has_op = false;
    Vec  op{};
    bool is_split = false;
    Vec  u_split{};
    float thresh = 0.0f;
    std::unique_ptr<MorphNode> pos_child; // Hit branch
    std::unique_ptr<MorphNode> neg_child; // Miss branch
};

void develop_node(MorphNode& node, const std::vector<Transition>& data, int depth, int max_depth,
                  int& n_splits, int& n_ops, std::vector<Vec>& discovered_ops) {
    if (data.size() < 8) return;
    std::vector<Vec> deltas;
    deltas.reserve(data.size());
    for (const auto& tr : data) deltas.push_back(tr.delta);

    if (!extract_mp_operator(deltas, node.op)) return;
    node.has_op = true;
    ++n_ops;
    discovered_ops.push_back(node.op);

    if (depth >= max_depth) return;

    // Active internal self-experimentation: apply node.op across this region's memories
    std::vector<Transition> hits, misses;
    for (const auto& tr : data) {
        Vec pred = normalize(add_scaled(tr.src, node.op, 0.92f));
        if (dot(tr.delta, node.op) >= 0.35f && dot(pred, tr.dst) >= 0.65f) hits.push_back(tr);
        else misses.push_back(tr);
    }
    if (hits.size() < 8 || misses.size() < 8) return;

    // Cross-validated Welch t-test on hit vs miss anchor geometry
    std::vector<Vec> h_tr, h_te, m_tr, m_te;
    for (size_t i = 0; i < hits.size(); ++i) ((i % 2 == 0) ? h_tr : h_te).push_back(hits[i].src);
    for (size_t i = 0; i < misses.size(); ++i) ((i % 2 == 0) ? m_tr : m_te).push_back(misses[i].src);

    Vec mu_htr{}, mu_mtr{};
    for (const auto& x : h_tr) for (int d = 0; d < D; ++d) mu_htr.v[d] += x.v[d] / h_tr.size();
    for (const auto& x : m_tr) for (int d = 0; d < D; ++d) mu_mtr.v[d] += x.v[d] / m_tr.size();
    Vec u_cv = normalize(sub(mu_htr, mu_mtr));
    float t_cv = welch_t_stat(h_te, m_te, u_cv);
    if (t_cv < 2.8f) return;

    // Full contrastive axis
    Vec mu_h{}, mu_m{};
    for (const auto& tr : hits)   for (int d = 0; d < D; ++d) mu_h.v[d] += tr.src.v[d] / hits.size();
    for (const auto& tr : misses) for (int d = 0; d < D; ++d) mu_m.v[d] += tr.src.v[d] / misses.size();
    node.u_split = normalize(sub(mu_h, mu_m));
    node.thresh  = 0.5f * (dot(mu_h, node.u_split) + dot(mu_m, node.u_split));
    node.is_split = true;
    ++n_splits;

    std::vector<Transition> d_pos, d_neg;
    for (const auto& tr : data) {
        if (dot(tr.src, node.u_split) >= node.thresh) d_pos.push_back(tr);
        else d_neg.push_back(tr);
    }
    // Only recurse into the MISS manifold (where node.op failed!) and keep Hit manifold as a specialized leaf
    node.pos_child = std::make_unique<MorphNode>();
    node.pos_child->has_op = true;
    node.pos_child->op = node.op;
    node.neg_child = std::make_unique<MorphNode>();
    develop_node(*node.neg_child, d_neg, depth + 1, max_depth, n_splits, n_ops, discovered_ops);
}

bool route_op(const MorphNode& node, const Vec& x, Vec& out_op) {
    if (node.is_split) {
        const auto& ch = (dot(x, node.u_split) >= node.thresh) ? node.pos_child : node.neg_child;
        if (ch && route_op(*ch, x, out_op)) return true;
    }
    if (node.has_op) { out_op = node.op; return true; }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--json-out") json_out = argv[i + 1];

    const int n_trials = 32;
    std::cout << "=== Campaign 08 Wave 7B: I72-R Recursive Morphogenesis Cascade (n=" << n_trials << ") ===\n";
    std::cout << std::left << std::setw(26) << "Condition"
              << std::right << std::setw(9) << "Splits"
              << std::setw(9) << "OpsDisc"
              << std::setw(11) << "DeepOpCos"
              << std::setw(11) << "DeepAcc"
              << std::setw(10) << "NullFP\n";

    std::ofstream jfs;
    if (!json_out.empty()) {
        jfs.open(json_out);
        jfs << "{\n  \"experiment\": \"c08_wave7b_i72r_recursive_morphogenesis\",\n"
            << "  \"n_trials\": " << n_trials << ",\n  \"conditions\": {\n";
    }

    struct Cond { std::string name; int n_reg; bool use_morph; };
    std::vector<Cond> conds = {
        {"WORLD0_NULL_ISOTROPIC", 0, true},
        {"WORLD1_SINGLE_LAW",     1, true},
        {"WORLD2_TWO_REGIMES",    2, true},
        {"WORLD3_THREE_REGIMES",  3, true},
        {"WORLD3_STATIC_GLOBAL",  3, false}
    };

    for (size_t ci = 0; ci < conds.size(); ++ci) {
        const auto& c = conds[ci];
        double s_spl = 0, s_ops = 0, s_dcos = 0, s_dacc = 0, s_fp = 0;
        for (int t = 0; t < n_trials; ++t) {
            std::mt19937 rng(72500u + static_cast<uint32_t>(t) * 137u + static_cast<uint32_t>(c.n_reg) * 19u);
            HierWorld w = make_hier_world(rng, c.n_reg);
            MorphNode root;
            int n_splits = 0, n_ops = 0;
            std::vector<Vec> disc_ops;
            develop_node(root, w.obs, 0, c.use_morph ? 4 : 0, n_splits, n_ops, disc_ops);

            s_spl += n_splits;
            s_ops += n_ops;

            float best_deep_cos = 0.0f;
            if (c.n_reg > 0) {
                const Vec& true_deep = w.ops[c.n_reg - 1];
                for (const auto& op : disc_ops) best_deep_cos = std::max(best_deep_cos, dot(op, true_deep));
            }
            s_dcos += best_deep_cos;

            int ok = 0;
            for (size_t i = 0; i < w.heldout_c.size(); ++i) {
                const auto& tr = w.heldout_c[i];
                Vec op_use{};
                if (!route_op(root, tr.src, op_use)) continue;
                Vec pred = normalize(add_scaled(tr.src, op_use, 0.92f));
                int best_j = -1; float best_sc = 0.45f;
                for (size_t j = 0; j < w.witness_bank_c.size(); ++j) {
                    float sc = dot(pred, w.witness_bank_c[j]);
                    if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
                }
                if (c.n_reg == 0) { if (best_j >= 0) ++ok; }
                else { if (best_j == static_cast<int>(i)) ++ok; }
            }
            double acc = static_cast<double>(ok) / w.heldout_c.size();
            if (c.n_reg == 0) s_fp += acc;
            else s_dacc += acc;
        }
        s_spl /= n_trials; s_ops /= n_trials; s_dcos /= n_trials; s_dacc /= n_trials; s_fp /= n_trials;
        std::cout << std::left << std::setw(26) << c.name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(9) << s_spl
                  << std::setw(9) << s_ops
                  << std::setw(11) << s_dcos
                  << std::setw(11) << s_dacc
                  << std::setw(10) << s_fp << "\n";
        if (jfs.is_open()) {
            jfs << "    \"" << c.name << "\": {"
                << "\"splits\": " << s_spl
                << ", \"ops_discovered\": " << s_ops
                << ", \"deepest_op_cos\": " << s_dcos
                << ", \"deepest_heldout_acc\": " << s_dacc
                << ", \"null_fp\": " << s_fp
                << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
        }
    }
    if (jfs.is_open()) jfs << "  }\n}\n";
    return 0;
}
