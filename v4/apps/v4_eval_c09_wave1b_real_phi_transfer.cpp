// SynapticContinuum V4 — Campaign 09 Wave 1B: Real-Corpus Transfer of Bilinear
// Domain-Coupled Operators (A_m = u_m v_m^T) + Functional Coordinates (Phi(x))
// + Online Phi-Space Adaptation + Commutator (J_{m,n} = <v_n, u_m>) 2-Hop Prediction
//
// Strictly prospective, zero-leakage evaluation on real narrative embeddings:
//   Direction 1: c08_clean_multistory (165 items, 129 trans) -> unseen storyworld_c05 (83 non-silence, 65 trans)
//   Direction 2: storyworld_c05 (83 non-silence, 65 trans)   -> unseen c08_clean_multistory (165 items, 129 trans)
//   Direction 3: Null World Control (isotropic random 256D matched to c08_clean_multistory, 5 seeds)
//
// Evaluates BOTH 256D (full embedding space) and 64D (exact V4 4-fold orthonormal Hadamard proj_c).
// Does NOT modify v4/runtime/.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Corpus loading (matches v4/apps/v4_eval_c08_live_trace.cpp + is_silence)
// ============================================================================
struct ItemMeta {
    int id = 0;
    int is_silence = 0;
    std::string episode_id;
    std::string source_corpus;
    std::string text;
};

struct Corpus {
    std::string name;
    uint32_t dim = 256;
    std::vector<ItemMeta> meta;          // non-silence items only
    std::vector<float> raw_vecs;         // [n_items * 256] L2-normalized raw 256D
    std::vector<std::pair<int, int>> t1; // within-episode 1-step (i -> i+1)
    std::vector<std::tuple<int, int, int>> t2; // within-episode 2-step (i -> i+1 -> i+2)
};

static bool load_mv_bin(const std::string& path, uint32_t& out_n, uint32_t& out_d, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&out_d), 4);
    if (!f || out_d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * out_d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}

static std::vector<ItemMeta> load_meta(const std::string& path) {
    std::ifstream f(path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<ItemMeta> out;
    size_t pos = 0;
    while (true) {
        size_t p_id = s.find("\"id\":", pos);
        if (p_id == std::string::npos) break;
        size_t p_end = s.find('}', p_id);
        if (p_end == std::string::npos) break;
        std::string blk = s.substr(p_id, p_end - p_id);
        ItemMeta m{};
        m.id = std::atoi(blk.c_str() + 5);
        auto get_str = [&](const char* k) -> std::string {
            size_t pk = blk.find(k);
            if (pk == std::string::npos) return "";
            size_t q1 = blk.find('"', pk + std::strlen(k));
            if (q1 == std::string::npos) return "";
            size_t q2 = q1 + 1;
            while (q2 < blk.size() && !(blk[q2] == '"' && blk[q2 - 1] != '\\')) ++q2;
            return blk.substr(q1 + 1, q2 - q1 - 1);
        };
        auto get_bool_or_int = [&](const char* k) -> int {
            size_t pk = blk.find(k);
            if (pk == std::string::npos) return 0;
            size_t p = pk + std::strlen(k);
            while (p < blk.size() && (blk[p] == ' ' || blk[p] == '\t')) ++p;
            if (blk.compare(p, 4, "true") == 0) return 1;
            if (blk.compare(p, 5, "false") == 0) return 0;
            return std::atoi(blk.c_str() + p);
        };
        m.episode_id = get_str("\"episode_id\":");
        m.source_corpus = get_str("\"source_corpus\":");
        m.text = get_str("\"text\":");
        m.is_silence = get_bool_or_int("\"is_silence\":");
        out.push_back(m);
        pos = p_end + 1;
    }
    return out;
}

static float vec_dot(const float* a, const float* b, uint32_t d) {
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

static float vec_norm(const float* a, uint32_t d) {
    return std::sqrt(std::max(0.0f, vec_dot(a, a, d)));
}

static void vec_normalize(float* a, uint32_t d) {
    float n = vec_norm(a, d);
    if (n > 1e-8f) {
        float inv = 1.0f / n;
        for (uint32_t i = 0; i < d; ++i) a[i] *= inv;
    }
}

static float vec_cos(const float* a, const float* b, uint32_t d) {
    float na = vec_norm(a, d);
    float nb = vec_norm(b, d);
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return vec_dot(a, b, d) / (na * nb);
}

static bool load_corpus(const std::string& name,
                        const std::string& bin_path,
                        const std::string& js_path,
                        Corpus& out) {
    uint32_t n = 0, d = 0;
    std::vector<float> all_v;
    if (!load_mv_bin(bin_path, n, d, all_v)) {
        std::fprintf(stderr, "[ERR] Failed to load %s\n", bin_path.c_str());
        return false;
    }
    auto all_m = load_meta(js_path);
    if (all_m.size() != n) {
        std::fprintf(stderr, "[ERR] Meta size %zu != bin count %u for %s\n", all_m.size(), n, name.c_str());
        return false;
    }
    out = Corpus{};
    out.name = name;
    out.dim = d;
    for (uint32_t i = 0; i < n; ++i) {
        if (all_m[i].is_silence) continue;
        out.meta.push_back(all_m[i]);
        std::vector<float> v(all_v.begin() + static_cast<size_t>(i) * d,
                             all_v.begin() + static_cast<size_t>(i + 1) * d);
        vec_normalize(v.data(), d);
        out.raw_vecs.insert(out.raw_vecs.end(), v.begin(), v.end());
    }
    const int m = static_cast<int>(out.meta.size());
    for (int i = 0; i + 1 < m; ++i) {
        if (out.meta[i].episode_id == out.meta[i + 1].episode_id) {
            out.t1.emplace_back(i, i + 1);
        }
        if (i + 2 < m &&
            out.meta[i].episode_id == out.meta[i + 1].episode_id &&
            out.meta[i + 1].episode_id == out.meta[i + 2].episode_id) {
            out.t2.emplace_back(i, i + 1, i + 2);
        }
    }
    return true;
}

static Corpus make_isotropic_null_corpus(const Corpus& ref, uint32_t seed) {
    Corpus out;
    out.name = "isotropic_null";
    out.dim = ref.dim;
    out.meta = ref.meta;
    out.t1 = ref.t1;
    out.t2 = ref.t2;
    const size_t n = ref.meta.size();
    out.raw_vecs.resize(n * ref.dim);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        float* v = out.raw_vecs.data() + i * ref.dim;
        for (uint32_t j = 0; j < ref.dim; ++j) v[j] = nd(rng);
        vec_normalize(v, ref.dim);
    }
    return out;
}

// ============================================================================
// Exact V4 4-fold orthonormal Hadamard projection (significance_field.cpp:220)
// ============================================================================
static std::vector<float> compute_mean(const std::vector<float>& vecs, uint32_t n, uint32_t d) {
    std::vector<float> mu(d, 0.0f);
    if (n == 0) return mu;
    for (uint32_t i = 0; i < n; ++i) {
        const float* v = vecs.data() + static_cast<size_t>(i) * d;
        for (uint32_t j = 0; j < d; ++j) mu[j] += v[j];
    }
    float inv = 1.0f / static_cast<float>(n);
    for (uint32_t j = 0; j < d; ++j) mu[j] *= inv;
    return mu;
}

static std::vector<float> project_corpus(const Corpus& c,
                                         const std::vector<float>& mu256,
                                         bool use_hadamard64,
                                         std::vector<float>& out_radii) {
    const uint32_t n = static_cast<uint32_t>(c.meta.size());
    const uint32_t out_d = use_hadamard64 ? 64u : 256u;
    std::vector<float> out(static_cast<size_t>(n) * out_d, 0.0f);
    out_radii.assign(n, 1.0f);
    for (uint32_t i = 0; i < n; ++i) {
        const float* z = c.raw_vecs.data() + static_cast<size_t>(i) * 256u;
        float* dst = out.data() + static_cast<size_t>(i) * out_d;
        if (!use_hadamard64) {
            for (uint32_t j = 0; j < 256u; ++j) dst[j] = z[j] - mu256[j];
            out_radii[i] = vec_norm(dst, 256u);
            vec_normalize(dst, 256u);
        } else {
            for (uint32_t j = 0; j < 64u; ++j) {
                const float a = z[j]        - mu256[j];
                const float c1 = z[j + 64u]  - mu256[j + 64u];
                const float d1 = z[j + 128u] - mu256[j + 128u];
                const float e1 = z[j + 192u] - mu256[j + 192u];
                const float s1 = ((j & 1u) == 0u) ? 1.0f : -1.0f;
                const float s2 = ((j & 2u) == 0u) ? 1.0f : -1.0f;
                const float s3 = (((j ^ (j >> 1u)) & 1u) == 0u) ? 1.0f : -1.0f;
                dst[j] = 0.5f * (a + s1 * c1 + s2 * d1 + s3 * e1);
            }
            out_radii[i] = vec_norm(dst, 64u);
            vec_normalize(dst, 64u);
        }
    }
    return out;
}

// Compute tangential delta: d_perp = (x1 - x0) - <(x1 - x0), x0> x0
static void tangential_delta(const float* x0, const float* x1, uint32_t d, float* out) {
    float dot01 = vec_dot(x0, x1, d);
    // x1 - x0 - (dot01 - ||x0||^2) x0 = x1 - dot01 * x0 (when ||x0|| == 1)
    for (uint32_t i = 0; i < d; ++i) out[i] = x1[i] - dot01 * x0[i];
}

static void project_tangent(float* delta, const float* x0, uint32_t d) {
    float dot = vec_dot(delta, x0, d);
    for (uint32_t i = 0; i < d; ++i) delta[i] -= dot * x0[i];
}

// ============================================================================
// Linear algebra: exact deflated SVD of C (d x d) & top singular value
// ============================================================================
static void matvec(const std::vector<float>& C, uint32_t d, const float* x, float* y) {
    for (uint32_t i = 0; i < d; ++i) {
        const float* row = C.data() + static_cast<size_t>(i) * d;
        float s = 0.0f;
        for (uint32_t j = 0; j < d; ++j) s += row[j] * x[j];
        y[i] = s;
    }
}

static void matvec_t(const std::vector<float>& C, uint32_t d, const float* x, float* y) {
    std::fill(y, y + d, 0.0f);
    for (uint32_t i = 0; i < d; ++i) {
        const float xi = x[i];
        const float* row = C.data() + static_cast<size_t>(i) * d;
        for (uint32_t j = 0; j < d; ++j) y[j] += row[j] * xi;
    }
}

static float top_singular_triplet(const std::vector<float>& C,
                                  uint32_t d,
                                  std::vector<float>& u_out,
                                  std::vector<float>& v_out,
                                  int iters,
                                  uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    v_out.resize(d);
    u_out.resize(d);
    for (uint32_t i = 0; i < d; ++i) v_out[i] = nd(rng);
    vec_normalize(v_out.data(), d);
    float sigma = 0.0f;
    for (int it = 0; it < iters; ++it) {
        matvec(C, d, v_out.data(), u_out.data());
        sigma = vec_norm(u_out.data(), d);
        if (sigma < 1e-10f) return 0.0f;
        float inv = 1.0f / sigma;
        for (uint32_t i = 0; i < d; ++i) u_out[i] *= inv;
        matvec_t(C, d, u_out.data(), v_out.data());
        float vn = vec_norm(v_out.data(), d);
        if (vn < 1e-10f) return 0.0f;
        float inv_v = 1.0f / vn;
        for (uint32_t i = 0; i < d; ++i) v_out[i] *= inv_v;
    }
    matvec(C, d, v_out.data(), u_out.data());
    sigma = vec_norm(u_out.data(), d);
    if (sigma > 1e-10f) {
        float inv = 1.0f / sigma;
        for (uint32_t i = 0; i < d; ++i) u_out[i] *= inv;
    }
    return sigma;
}

static void build_cross_cov(const std::vector<float>& X,
                            const std::vector<float>& Y,
                            uint32_t n_trans,
                            uint32_t d,
                            std::vector<float>& C_out,
                            const std::vector<int>* perm = nullptr) {
    C_out.assign(static_cast<size_t>(d) * d, 0.0f);
    if (n_trans == 0) return;
    const float inv_n = 1.0f / static_cast<float>(n_trans);
    for (uint32_t t = 0; t < n_trans; ++t) {
        const float* x = X.data() + static_cast<size_t>(t) * d;
        const uint32_t ty = perm ? static_cast<uint32_t>((*perm)[t]) : t;
        const float* y = Y.data() + static_cast<size_t>(ty) * d;
        for (uint32_t i = 0; i < d; ++i) {
            const float yi = y[i] * inv_n;
            float* row = C_out.data() + static_cast<size_t>(i) * d;
            for (uint32_t j = 0; j < d; ++j) row[j] += yi * x[j];
        }
    }
}

// ============================================================================
// Bilinear operator bank extracted during source silence
// ============================================================================
struct BilinearOp {
    std::vector<float> u; // effect direction (unit norm, d)
    std::vector<float> v; // domain/applicability direction (unit norm, d)
    float sigma = 0.0f;
    float scale_src = 0.0f; // optimal source ridge scale <u, Y_t> ~ s * <v, X_t>
    float loo_ep_coh = 0.0f; // leave-one-episode-out coherence
    float null_ratio = 0.0f; // sigma / perm_null_p95
    // Human-readable top supporting transitions (indices into source corpus t1)
    int top_a = -1, top_b = -1;
    float top_a_dom = 0.0f, top_a_eff = 0.0f, top_a_score = 0.0f;
    float top_b_dom = 0.0f, top_b_eff = 0.0f, top_b_score = 0.0f;
};

struct ExtractedBank {
    uint32_t dim = 0;
    float perm_null_p95 = 0.0f;
    float mp_bound = 0.0f;
    std::vector<float> all_sigmas;   // top 16 raw singular values
    std::vector<float> perm_sigmas;  // mode-by-mode 95th percentile permutation null
    uint32_t n_mode_gated = 0;       // how many modes pass sigma_m > perm_sigmas[m] * margin
    uint32_t n_global_gated = 0;     // how many modes pass sigma_m > perm_null_p95 * margin
    std::vector<BilinearOp> ops;     // extracted operators (up to max_ops)
    std::vector<float> J;            // [M * M] commutator J[m*M + n] = <v_n, u_m>
    std::vector<float> mean_delta;   // C08 additive shift baseline
};

static ExtractedBank extract_bilinear_operators(const Corpus& src,
                                                const std::vector<float>& X_src_nodes,
                                                uint32_t d,
                                                uint32_t max_ops,
                                                int n_perms,
                                                float gate_margin,
                                                uint32_t seed,
                                                uint32_t force_min_ops = 0) {
    ExtractedBank bank;
    bank.dim = d;
    const uint32_t N = static_cast<uint32_t>(src.t1.size());
    std::vector<float> X(static_cast<size_t>(N) * d), Y(static_cast<size_t>(N) * d);
    bank.mean_delta.assign(d, 0.0f);
    double sum_x2 = 0.0, sum_y2 = 0.0;
    for (uint32_t t = 0; t < N; ++t) {
        const auto [i0, i1] = src.t1[t];
        const float* x0 = X_src_nodes.data() + static_cast<size_t>(i0) * d;
        const float* x1 = X_src_nodes.data() + static_cast<size_t>(i1) * d;
        float* xt = X.data() + static_cast<size_t>(t) * d;
        float* yt = Y.data() + static_cast<size_t>(t) * d;
        std::memcpy(xt, x0, d * sizeof(float));
        tangential_delta(x0, x1, d, yt);
        for (uint32_t j = 0; j < d; ++j) {
            bank.mean_delta[j] += yt[j];
            sum_x2 += static_cast<double>(xt[j]) * xt[j];
            sum_y2 += static_cast<double>(yt[j]) * yt[j];
        }
    }
    if (N > 0) {
        float inv_n = 1.0f / static_cast<float>(N);
        for (uint32_t j = 0; j < d; ++j) bank.mean_delta[j] *= inv_n;
    }

    // Marchenko-Pastur rough theoretical reference bound
    const double rms_x = std::sqrt(sum_x2 / std::max(1.0, static_cast<double>(N) * d));
    const double rms_y = std::sqrt(sum_y2 / std::max(1.0, static_cast<double>(N) * d));
    bank.mp_bound = static_cast<float>(
        rms_x * rms_y * std::sqrt(static_cast<double>(d)) *
        (1.0 + std::sqrt(static_cast<double>(d) / std::max(1u, N))) / std::max(1u, N)
    );

    // Mode-by-mode exact permutation-null bound (preserves exact marginal norms & spectra)
    const uint32_t K = std::max(max_ops, 12u);
    const uint32_t K_perm = std::min(K, 8u);
    std::vector<std::vector<float>> perm_svs(K_perm);
    std::vector<int> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(seed);
    std::vector<float> Cperm, u_tmp, v_tmp, Cv_tmp(d);
    for (int p = 0; p < n_perms; ++p) {
        std::shuffle(perm.begin(), perm.end(), rng);
        build_cross_cov(X, Y, N, d, Cperm, &perm);
        for (uint32_t m = 0; m < K_perm; ++m) {
            float sm = top_singular_triplet(Cperm, d, u_tmp, v_tmp, 16, seed + 101u + p * 31u + m);
            perm_svs[m].push_back(sm);
            if (m + 1 < K_perm) {
                for (uint32_t i = 0; i < d; ++i) {
                    const float sui = sm * u_tmp[i];
                    float* row = Cperm.data() + static_cast<size_t>(i) * d;
                    for (uint32_t j = 0; j < d; ++j) row[j] -= sui * v_tmp[j];
                }
            }
        }
    }
    bank.perm_sigmas.resize(K, 0.0f);
    for (uint32_t m = 0; m < K; ++m) {
        if (m < K_perm) {
            auto& pv = perm_svs[m];
            std::sort(pv.begin(), pv.end());
            size_t idx95 = std::min(pv.size() - 1,
                                    static_cast<size_t>(std::floor(0.95 * (pv.size() - 1))));
            bank.perm_sigmas[m] = pv[idx95];
        } else {
            bank.perm_sigmas[m] = bank.perm_sigmas[K_perm - 1];
        }
    }
    bank.perm_null_p95 = bank.perm_sigmas[0];
    const float global_gate = bank.perm_null_p95 * gate_margin;

    // Build real cross-covariance C = (1/N) sum_t Y_t X_t^T and deflate top SVD modes
    std::vector<float> C;
    build_cross_cov(X, Y, N, d, C, nullptr);
    std::vector<float> C_work = C;
    for (uint32_t m = 0; m < K; ++m) {
        std::vector<float> u, v;
        float sigma = top_singular_triplet(C_work, d, u, v, 55, seed + 1009u + m);
        // Re-orthogonalize against previous u, v to keep exact orthonormality
        for (const auto& prev : bank.ops) {
            float du = vec_dot(u.data(), prev.u.data(), d);
            float dv = vec_dot(v.data(), prev.v.data(), d);
            for (uint32_t j = 0; j < d; ++j) {
                u[j] -= du * prev.u[j];
                v[j] -= dv * prev.v[j];
            }
        }
        vec_normalize(u.data(), d);
        vec_normalize(v.data(), d);
        // Recompute Rayleigh quotient on C_work
        std::vector<float> Cv(d);
        matvec(C_work, d, v.data(), Cv.data());
        sigma = std::max(0.0f, vec_dot(u.data(), Cv.data(), d));
        bank.all_sigmas.push_back(sigma);

        if (sigma > global_gate && sigma > 1e-6f) ++bank.n_global_gated;
        const bool pass_mode = (sigma > bank.perm_sigmas[m] * gate_margin && sigma > 1e-6f);
        if (pass_mode) ++bank.n_mode_gated;

        // Deflate C_work -= sigma * u v^T
        for (uint32_t i = 0; i < d; ++i) {
            const float sui = sigma * u[i];
            float* row = C_work.data() + static_cast<size_t>(i) * d;
            for (uint32_t j = 0; j < d; ++j) row[j] -= sui * v[j];
        }

        if (m < max_ops && (pass_mode || m < force_min_ops) && sigma > 1e-6f) {
            BilinearOp op;
            op.u = std::move(u);
            op.v = std::move(v);
            op.sigma = sigma;
            op.null_ratio = sigma / std::max(1e-8f, bank.perm_sigmas[m]);

            // Compute optimal source ridge scale s_m for <u, Y> ~ s * <v, X>
            double num = 0.0, den = 0.0;
            for (uint32_t t = 0; t < N; ++t) {
                const float* xt = X.data() + static_cast<size_t>(t) * d;
                const float* yt = Y.data() + static_cast<size_t>(t) * d;
                float vx = vec_dot(op.v.data(), xt, d);
                float uy = vec_dot(op.u.data(), yt, d);
                num += static_cast<double>(vx) * uy;
                den += static_cast<double>(vx) * vx;
            }
            op.scale_src = static_cast<float>(num / (den + 0.05 * N));

            // Leave-one-episode-out coherence: hold out each episode's transitions, check sign/corr
            std::vector<std::string> eps;
            for (uint32_t t = 0; t < N; ++t) {
                const std::string& ep = src.meta[src.t1[t].first].episode_id;
                if (std::find(eps.begin(), eps.end(), ep) == eps.end()) eps.push_back(ep);
            }
            double loo_sum = 0.0;
            int loo_cnt = 0;
            for (const auto& ep : eps) {
                double n_in = 0.0, d_in = 0.0, prod_out = 0.0;
                int c_out = 0;
                for (uint32_t t = 0; t < N; ++t) {
                    const float* xt = X.data() + static_cast<size_t>(t) * d;
                    const float* yt = Y.data() + static_cast<size_t>(t) * d;
                    float vx = vec_dot(op.v.data(), xt, d);
                    float uy = vec_dot(op.u.data(), yt, d);
                    if (src.meta[src.t1[t].first].episode_id == ep) {
                        prod_out += static_cast<double>(vx) * uy;
                        ++c_out;
                    } else {
                        n_in += static_cast<double>(vx) * uy;
                        d_in += static_cast<double>(vx) * vx;
                    }
                }
                if (c_out > 0 && d_in > 1e-8) {
                    double s_in = n_in / d_in;
                    if (s_in * prod_out > 0.0) ++loo_sum;
                    ++loo_cnt;
                }
            }
            op.loo_ep_coh = (loo_cnt > 0) ? static_cast<float>(loo_sum / loo_cnt) : 0.0f;

            // Top 2 supporting transitions by joint alignment (<v, x> * <u, d_perp>)
            std::vector<std::tuple<float, float, float, int>> ranked;
            for (uint32_t t = 0; t < N; ++t) {
                const float* xt = X.data() + static_cast<size_t>(t) * d;
                const float* yt = Y.data() + static_cast<size_t>(t) * d;
                float dom = vec_dot(op.v.data(), xt, d);
                float eff = vec_dot(op.u.data(), yt, d);
                float sc = dom * eff;
                ranked.emplace_back(sc, dom, eff, static_cast<int>(t));
            }
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
            if (ranked.size() >= 1) {
                std::tie(op.top_a_score, op.top_a_dom, op.top_a_eff, op.top_a) = ranked[0];
            }
            if (ranked.size() >= 2) {
                std::tie(op.top_b_score, op.top_b_dom, op.top_b_eff, op.top_b) = ranked[1];
            }
            bank.ops.push_back(std::move(op));
        }
    }

    // Build operator-affordance commutator matrix J[m, n] = <v_n, u_m>
    const uint32_t M = static_cast<uint32_t>(bank.ops.size());
    bank.J.assign(static_cast<size_t>(M) * M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < M; ++n) {
            bank.J[m * M + n] = vec_dot(bank.ops[n].v.data(), bank.ops[m].u.data(), d);
        }
    }
    return bank;
}

static ExtractedBank make_sham_bank(const ExtractedBank& real_bank, uint32_t seed) {
    ExtractedBank sham;
    sham.dim = real_bank.dim;
    const uint32_t d = real_bank.dim;
    const uint32_t M = static_cast<uint32_t>(real_bank.ops.size());
    sham.ops.resize(M);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t m = 0; m < M; ++m) {
        sham.ops[m].u.resize(d);
        sham.ops[m].v.resize(d);
        for (uint32_t j = 0; j < d; ++j) {
            sham.ops[m].u[j] = nd(rng);
            sham.ops[m].v[j] = nd(rng);
        }
        // Gram-Schmidt orthonormalize u and v separately
        for (uint32_t p = 0; p < m; ++p) {
            float du = vec_dot(sham.ops[m].u.data(), sham.ops[p].u.data(), d);
            float dv = vec_dot(sham.ops[m].v.data(), sham.ops[p].v.data(), d);
            for (uint32_t j = 0; j < d; ++j) {
                sham.ops[m].u[j] -= du * sham.ops[p].u[j];
                sham.ops[m].v[j] -= dv * sham.ops[p].v[j];
            }
        }
        vec_normalize(sham.ops[m].u.data(), d);
        vec_normalize(sham.ops[m].v.data(), d);
        sham.ops[m].sigma = real_bank.ops[m].sigma;
        sham.ops[m].scale_src = real_bank.ops[m].scale_src;
    }
    sham.J.assign(static_cast<size_t>(M) * M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < M; ++n) {
            sham.J[m * M + n] = vec_dot(sham.ops[n].v.data(), sham.ops[m].u.data(), d);
        }
    }
    return sham;
}

// ============================================================================
// Exact Online RLS / Ridge Learner (predicts y = W x, Sherman-Morrison update)
// ============================================================================
struct OnlineRLS {
    uint32_t d = 0;
    std::vector<float> W; // [d * d], row-major
    std::vector<float> P; // [d * d], inverse regularized covariance (lambda I + X X^T)^-1

    void init(uint32_t dim, float lambda) {
        d = dim;
        W.assign(static_cast<size_t>(d) * d, 0.0f);
        P.assign(static_cast<size_t>(d) * d, 0.0f);
        float inv_l = 1.0f / std::max(1e-6f, lambda);
        for (uint32_t i = 0; i < d; ++i) P[static_cast<size_t>(i) * d + i] = inv_l;
    }

    void predict(const float* x, float* y_out) const {
        for (uint32_t i = 0; i < d; ++i) {
            const float* row = W.data() + static_cast<size_t>(i) * d;
            float s = 0.0f;
            for (uint32_t j = 0; j < d; ++j) s += row[j] * x[j];
            y_out[i] = s;
        }
    }

    void update(const float* x, const float* y_true) {
        std::vector<float> Px(d, 0.0f);
        for (uint32_t i = 0; i < d; ++i) {
            const float* row = P.data() + static_cast<size_t>(i) * d;
            float s = 0.0f;
            for (uint32_t j = 0; j < d; ++j) s += row[j] * x[j];
            Px[i] = s;
        }
        float denom = 1.0f + vec_dot(x, Px.data(), d);
        float inv_den = 1.0f / std::max(1e-8f, denom);
        std::vector<float> err(d, 0.0f);
        predict(x, err.data());
        for (uint32_t i = 0; i < d; ++i) err[i] = y_true[i] - err[i];

        // W += (err * inv_den) * Px^T
        for (uint32_t i = 0; i < d; ++i) {
            const float ei = err[i] * inv_den;
            float* row = W.data() + static_cast<size_t>(i) * d;
            for (uint32_t j = 0; j < d; ++j) row[j] += ei * Px[j];
        }
        // P -= (Px * inv_den) * Px^T
        for (uint32_t i = 0; i < d; ++i) {
            const float pi = Px[i] * inv_den;
            float* row = P.data() + static_cast<size_t>(i) * d;
            for (uint32_t j = 0; j < d; ++j) row[j] -= pi * Px[j];
        }
    }
};

// Fit closed-form-equivalent ridge W_src on source transitions (using exact RLS pass or Cholesky)
static OnlineRLS fit_source_ridge(const Corpus& src,
                                  const std::vector<float>& X_src_nodes,
                                  uint32_t d,
                                  float lambda) {
    OnlineRLS rls;
    rls.init(d, lambda);
    std::vector<float> yt(d);
    for (const auto& [i0, i1] : src.t1) {
        const float* x0 = X_src_nodes.data() + static_cast<size_t>(i0) * d;
        const float* x1 = X_src_nodes.data() + static_cast<size_t>(i1) * d;
        tangential_delta(x0, x1, d, yt.data());
        rls.update(x0, yt.data());
    }
    return rls;
}

// ============================================================================
// Metric accumulator
// ============================================================================
struct MetricAgg {
    double err1_sum = 0.0;
    double raw_err1_sum = 0.0;
    double dcos1_sum = 0.0;
    int n1 = 0;
    int dcos1_n = 0;

    double err2_sum = 0.0;
    double raw_err2_sum = 0.0;
    double dcos2_sum = 0.0;
    int n2 = 0;
    int dcos2_n = 0;

    void add1(float err, float raw_err, float dcos, bool valid_dcos) {
        err1_sum += err;
        raw_err1_sum += raw_err;
        ++n1;
        if (valid_dcos) {
            dcos1_sum += dcos;
            ++dcos1_n;
        }
    }
    void add2(float err, float raw_err, float dcos, bool valid_dcos) {
        err2_sum += err;
        raw_err2_sum += raw_err;
        ++n2;
        if (valid_dcos) {
            dcos2_sum += dcos;
            ++dcos2_n;
        }
    }
    double err1() const { return n1 ? err1_sum / n1 : 0.0; }
    double raw_err1() const { return n1 ? raw_err1_sum / n1 : 0.0; }
    double dcos1() const { return dcos1_n ? dcos1_sum / dcos1_n : 0.0; }
    double err2() const { return n2 ? err2_sum / n2 : 0.0; }
    double raw_err2() const { return n2 ? raw_err2_sum / n2 : 0.0; }
    double dcos2() const { return dcos2_n ? dcos2_sum / dcos2_n : 0.0; }
};

// Reconstruct raw 256D forecast from centered unit vector x_hat (for 256D raw error)
static float raw_cos_err_256(const float* x_hat, float radius, const float* mu256, const float* z_true) {
    float z_hat[256];
    for (uint32_t j = 0; j < 256u; ++j) z_hat[j] = x_hat[j] * radius + mu256[j];
    vec_normalize(z_hat, 256u);
    return 1.0f - vec_cos(z_hat, z_true, 256u);
}

// ============================================================================
// Phi-space bilinear predictor helper
// ============================================================================
struct PhiLearner {
    uint32_t M = 0;
    uint32_t d = 0;
    const ExtractedBank* bank = nullptr;
    OnlineRLS rls_phi; // M x M RLS predicting phi_eff from phi_app
    // Diagonal 1D RLS per mode (only M parameters total!)
    std::vector<float> diag_w;
    std::vector<float> diag_num;
    std::vector<float> diag_den;
    bool use_diag = false;

    void init(const ExtractedBank& b, float lambda_phi, bool init_from_source, bool diag_mode) {
        bank = &b;
        M = static_cast<uint32_t>(b.ops.size());
        d = b.dim;
        use_diag = diag_mode;
        rls_phi.init(std::max(1u, M), lambda_phi);
        diag_w.assign(M, 0.0f);
        diag_num.assign(M, 0.0f);
        diag_den.assign(M, lambda_phi);
        if (init_from_source) {
            for (uint32_t m = 0; m < M; ++m) {
                rls_phi.W[static_cast<size_t>(m) * std::max(1u, M) + m] = b.ops[m].scale_src;
                diag_w[m] = b.ops[m].scale_src;
                diag_num[m] = b.ops[m].scale_src * lambda_phi;
            }
        }
    }

    void encode_app(const float* x, std::vector<float>& phi) const {
        phi.resize(M);
        for (uint32_t m = 0; m < M; ++m) phi[m] = vec_dot(bank->ops[m].v.data(), x, d);
    }

    void encode_eff(const float* dy, std::vector<float>& eff) const {
        eff.resize(M);
        for (uint32_t m = 0; m < M; ++m) eff[m] = vec_dot(bank->ops[m].u.data(), dy, d);
    }

    void predict_delta_from_phi(const std::vector<float>& phi,
                                std::vector<float>& a_out,
                                float* dy_out) const {
        a_out.assign(M, 0.0f);
        std::fill(dy_out, dy_out + d, 0.0f);
        if (M == 0) return;
        if (use_diag) {
            for (uint32_t m = 0; m < M; ++m) a_out[m] = diag_w[m] * phi[m];
        } else {
            rls_phi.predict(phi.data(), a_out.data());
        }
        for (uint32_t m = 0; m < M; ++m) {
            const float am = a_out[m];
            const float* u = bank->ops[m].u.data();
            for (uint32_t j = 0; j < d; ++j) dy_out[j] += am * u[j];
        }
    }

    void predict_1step(const float* x, float* dy_out) const {
        if (M == 0) { std::fill(dy_out, dy_out + d, 0.0f); return; }
        std::vector<float> phi, a;
        encode_app(x, phi);
        predict_delta_from_phi(phi, a, dy_out);
        project_tangent(dy_out, x, d);
    }

    void predict_2step_commutator(const float* x0,
                                  bool use_commutator,
                                  float* x2_hat_out,
                                  float* d2_hat_out) const {
        if (M == 0) {
            std::memcpy(x2_hat_out, x0, d * sizeof(float));
            std::fill(d2_hat_out, d2_hat_out + d, 0.0f);
            return;
        }
        std::vector<float> phi1, a1;
        std::vector<float> dy1(d), x1_hat(d), dy2(d);
        encode_app(x0, phi1);
        predict_delta_from_phi(phi1, a1, dy1.data());
        project_tangent(dy1.data(), x0, d);
        for (uint32_t j = 0; j < d; ++j) x1_hat[j] = x0[j] + dy1[j];
        vec_normalize(x1_hat.data(), d);

        // Step 2 domain activations via commutator J[m, n] = <v_n, u_m>:
        //   phi2[n] = phi1[n] + sum_m a1[m] * J[m, n]
        std::vector<float> phi2 = phi1;
        if (use_commutator) {
            for (uint32_t n = 0; n < M; ++n) {
                float delta_phi = 0.0f;
                for (uint32_t m = 0; m < M; ++m) delta_phi += a1[m] * bank->J[m * M + n];
                phi2[n] += delta_phi;
            }
        }
        std::vector<float> a2;
        predict_delta_from_phi(phi2, a2, dy2.data());
        project_tangent(dy2.data(), x1_hat.data(), d);
        for (uint32_t j = 0; j < d; ++j) x2_hat_out[j] = x1_hat[j] + dy2[j];
        vec_normalize(x2_hat_out, d);
        tangential_delta(x0, x2_hat_out, d, d2_hat_out);
    }

    void update(const float* x, const float* dy_true) {
        if (M == 0) return;
        std::vector<float> phi, eff;
        encode_app(x, phi);
        encode_eff(dy_true, eff);
        if (use_diag) {
            for (uint32_t m = 0; m < M; ++m) {
                diag_num[m] += phi[m] * eff[m];
                diag_den[m] += phi[m] * phi[m];
                diag_w[m] = diag_num[m] / std::max(1e-6f, diag_den[m]);
            }
        } else {
            rls_phi.update(phi.data(), eff.data());
        }
    }
};

// ============================================================================
// Direction runner (strictly prospective: predict FIRST, then update online!)
// ============================================================================
struct DirResult {
    std::string label;
    uint32_t dim = 0;
    uint32_t src_n_trans = 0;
    uint32_t tgt_n_trans1 = 0;
    uint32_t tgt_n_trans2 = 0;
    uint32_t n_ops_extracted = 0;
    float perm_null_p95 = 0.0f;
    float mp_bound = 0.0f;
    double elapsed_ms = 0.0;
    std::vector<std::pair<std::string, MetricAgg>> metrics;
    ExtractedBank bank;
};

static DirResult run_direction(const std::string& label,
                               const Corpus& src,
                               const Corpus& tgt,
                               bool use_hadamard64,
                               uint32_t max_ops = 8,
                               uint32_t force_min_ops = 6,
                               float lambda_raw = 4.0f,
                               float lambda_phi = 1.5f) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t d = use_hadamard64 ? 64u : 256u;

    // Fit mean strictly on SOURCE corpus (zero target leakage!)
    std::vector<float> mu_src = compute_mean(src.raw_vecs, static_cast<uint32_t>(src.meta.size()), 256u);
    std::vector<float> r_src, r_tgt;
    std::vector<float> X_src = project_corpus(src, mu_src, use_hadamard64, r_src);
    std::vector<float> X_tgt = project_corpus(tgt, mu_src, use_hadamard64, r_tgt);

    // Source silence development: extract bilinear operators + commutator J
    // Note: pass mode-by-mode permutation null (and force_min_ops=6 only for evaluating
    // multi-operator commutator/Phi-adapt; raw gated counts are reported separately!).
    ExtractedBank bank = extract_bilinear_operators(
        src, X_src, d, max_ops, /*n_perms=*/20, /*gate_margin=*/1.02f, /*seed=*/0xC091B001u + d,
        /*force_min_ops=*/force_min_ops);

    // Source prior linear ridge (C08 W_endo style)
    OnlineRLS prior_c08 = fit_source_ridge(src, X_src, d, lambda_raw);
    OnlineRLS warm_rls = prior_c08; // warm-started online ridge control

    // Ensure non-empty rank for sham control even if 0 ops passed
    const uint32_t M_eff = static_cast<uint32_t>(bank.ops.size());

    // Online learners on target
    OnlineRLS cold_rls;
    cold_rls.init(d, lambda_raw);

    PhiLearner phi_zs, phi_adapt, phi_diag_adapt, phi_cold_adapt;
    phi_zs.init(bank, lambda_phi, /*init_from_source=*/true, /*diag=*/true);
    phi_adapt.init(bank, lambda_phi, /*init_from_source=*/true, /*diag=*/false);
    phi_diag_adapt.init(bank, lambda_phi, /*init_from_source=*/true, /*diag=*/true);
    phi_cold_adapt.init(bank, lambda_phi, /*init_from_source=*/false, /*diag=*/false);

    // 5 sham banks of identical rank M_eff
    constexpr int kNSham = 5;
    std::vector<ExtractedBank> sham_banks(kNSham);
    std::vector<PhiLearner> sham_learners(kNSham);
    for (int s = 0; s < kNSham; ++s) {
        sham_banks[s] = make_sham_bank(bank, 0x54A30001u + s * 97u + d);
        sham_learners[s].init(sham_banks[s], lambda_phi, /*init_from_source=*/false, /*diag=*/false);
    }

    // Metrics
    MetricAgg m_pers, m_cold, m_warm, m_prior_c08, m_prior_add, m_phi_zs, m_phi_adapt, m_phi_diag, m_phi_noj, m_sham, m_hybrid;

    // Track 2-step anchors: map start_idx -> (i1, i2)
    std::vector<int> t2_next(tgt.meta.size(), -1);
    for (const auto& [i0, i1, i2] : tgt.t2) t2_next[i0] = i2;

    std::vector<float> dy(d), dtrue(d), xhat(d), d2hat(d), x2hat(d), d2true(d), x1tmp(d), dy2tmp(d);

    auto eval_1 = [&](MetricAgg& agg, const float* x0, const float* x1, const float* z1_raw,
                      float rad0, const float* dy_pred) {
        for (uint32_t j = 0; j < d; ++j) xhat[j] = x0[j] + dy_pred[j];
        vec_normalize(xhat.data(), d);
        float err = 1.0f - vec_cos(xhat.data(), x1, d);
        float rerr = use_hadamard64 ? err : raw_cos_err_256(xhat.data(), rad0, mu_src.data(), z1_raw);
        float n_pred = vec_norm(dy_pred, d);
        float n_true = vec_norm(dtrue.data(), d);
        bool valid = (n_pred > 1e-6f && n_true > 1e-6f);
        float dc = valid ? (vec_dot(dy_pred, dtrue.data(), d) / (n_pred * n_true)) : 0.0f;
        agg.add1(err, rerr, dc, valid);
    };

    auto eval_2 = [&](MetricAgg& agg, const float* /*x0*/, const float* x2, const float* z2_raw,
                      float rad0, const float* x2p, const float* d2p) {
        float err = 1.0f - vec_cos(x2p, x2, d);
        float rerr = use_hadamard64 ? err : raw_cos_err_256(x2p, rad0, mu_src.data(), z2_raw);
        float n_pred = vec_norm(d2p, d);
        float n_true = vec_norm(d2true.data(), d);
        bool valid = (n_pred > 1e-6f && n_true > 1e-6f);
        float dc = valid ? (vec_dot(d2p, d2true.data(), d) / (n_pred * n_true)) : 0.0f;
        agg.add2(err, rerr, dc, valid);
    };

    // Strictly prospective online pass over target within-episode transitions
    for (const auto& [i0, i1] : tgt.t1) {
        const float* x0 = X_tgt.data() + static_cast<size_t>(i0) * d;
        const float* x1 = X_tgt.data() + static_cast<size_t>(i1) * d;
        const float* z1_raw = tgt.raw_vecs.data() + static_cast<size_t>(i1) * 256u;
        const float rad0 = r_tgt[i0];
        tangential_delta(x0, x1, d, dtrue.data());

        // 1. PERSISTENCE
        std::fill(dy.begin(), dy.end(), 0.0f);
        eval_1(m_pers, x0, x1, z1_raw, rad0, dy.data());

        // 2. COLD_RIDGE_ONLINE
        cold_rls.predict(x0, dy.data());
        project_tangent(dy.data(), x0, d);
        eval_1(m_cold, x0, x1, z1_raw, rad0, dy.data());
        std::vector<float> dy_cold = dy;

        // 2b. WARM_RIDGE_ONLINE (source prior ridge + online target adaptation)
        warm_rls.predict(x0, dy.data());
        project_tangent(dy.data(), x0, d);
        eval_1(m_warm, x0, x1, z1_raw, rad0, dy.data());

        // 3. PRIOR_W_ENDO_C08 (frozen source ridge)
        prior_c08.predict(x0, dy.data());
        project_tangent(dy.data(), x0, d);
        eval_1(m_prior_c08, x0, x1, z1_raw, rad0, dy.data());

        // 3b. PRIOR_ADDITIVE_C08 (C08 constant additive shift OpNode)
        std::memcpy(dy.data(), bank.mean_delta.data(), d * sizeof(float));
        project_tangent(dy.data(), x0, d);
        eval_1(m_prior_add, x0, x1, z1_raw, rad0, dy.data());

        // 4. BILINEAR_PHI_ZERO_SHOT
        phi_zs.predict_1step(x0, dy.data());
        eval_1(m_phi_zs, x0, x1, z1_raw, rad0, dy.data());

        // 5. BILINEAR_PHI_ADAPT (full M x M RLS with source prior)
        phi_adapt.predict_1step(x0, dy.data());
        eval_1(m_phi_adapt, x0, x1, z1_raw, rad0, dy.data());
        std::vector<float> dy_phi = dy;

        // 5b. BILINEAR_PHI_DIAG_ADAPT (diagonal M-dim adaptation only)
        phi_diag_adapt.predict_1step(x0, dy.data());
        eval_1(m_phi_diag, x0, x1, z1_raw, rad0, dy.data());

        // 5c. HYBRID: Bilinear Phi-Adapt + orthogonal-complement Cold Ridge
        std::vector<float> dy_hyb(d);
        for (uint32_t j = 0; j < d; ++j) dy_hyb[j] = 0.5f * dy_phi[j] + 0.5f * dy_cold[j];
        project_tangent(dy_hyb.data(), x0, d);
        eval_1(m_hybrid, x0, x1, z1_raw, rad0, dy_hyb.data());

        // 6. SHAM_PHI_ADAPT (averaged over 5 random orthonormal sham banks)
        for (int s = 0; s < kNSham; ++s) {
            sham_learners[s].predict_1step(x0, dy.data());
            eval_1(m_sham, x0, x1, z1_raw, rad0, dy.data());
        }

        // 7. 2-STEP AHEAD PROSPECTIVE EVALUATION (when i0 -> i1 -> i2 exists)
        if (t2_next[i0] >= 0) {
            const int i2 = t2_next[i0];
            const float* x2 = X_tgt.data() + static_cast<size_t>(i2) * d;
            const float* z2_raw = tgt.raw_vecs.data() + static_cast<size_t>(i2) * 256u;
            tangential_delta(x0, x2, d, d2true.data());

            // PERSISTENCE 2-step
            std::fill(d2hat.begin(), d2hat.end(), 0.0f);
            eval_2(m_pers, x0, x2, z2_raw, rad0, x0, d2hat.data());

            // COLD_RIDGE_ONLINE 2-step rollout
            cold_rls.predict(x0, dy.data());
            project_tangent(dy.data(), x0, d);
            for (uint32_t j = 0; j < d; ++j) x1tmp[j] = x0[j] + dy[j];
            vec_normalize(x1tmp.data(), d);
            cold_rls.predict(x1tmp.data(), dy2tmp.data());
            project_tangent(dy2tmp.data(), x1tmp.data(), d);
            for (uint32_t j = 0; j < d; ++j) x2hat[j] = x1tmp[j] + dy2tmp[j];
            vec_normalize(x2hat.data(), d);
            tangential_delta(x0, x2hat.data(), d, d2hat.data());
            eval_2(m_cold, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // WARM_RIDGE_ONLINE 2-step rollout
            warm_rls.predict(x0, dy.data());
            project_tangent(dy.data(), x0, d);
            for (uint32_t j = 0; j < d; ++j) x1tmp[j] = x0[j] + dy[j];
            vec_normalize(x1tmp.data(), d);
            warm_rls.predict(x1tmp.data(), dy2tmp.data());
            project_tangent(dy2tmp.data(), x1tmp.data(), d);
            for (uint32_t j = 0; j < d; ++j) x2hat[j] = x1tmp[j] + dy2tmp[j];
            vec_normalize(x2hat.data(), d);
            tangential_delta(x0, x2hat.data(), d, d2hat.data());
            eval_2(m_warm, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // PRIOR_W_ENDO_C08 2-step rollout
            prior_c08.predict(x0, dy.data());
            project_tangent(dy.data(), x0, d);
            for (uint32_t j = 0; j < d; ++j) x1tmp[j] = x0[j] + dy[j];
            vec_normalize(x1tmp.data(), d);
            prior_c08.predict(x1tmp.data(), dy2tmp.data());
            project_tangent(dy2tmp.data(), x1tmp.data(), d);
            for (uint32_t j = 0; j < d; ++j) x2hat[j] = x1tmp[j] + dy2tmp[j];
            vec_normalize(x2hat.data(), d);
            tangential_delta(x0, x2hat.data(), d, d2hat.data());
            eval_2(m_prior_c08, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // PRIOR_ADDITIVE_C08 2-step rollout
            std::memcpy(dy.data(), bank.mean_delta.data(), d * sizeof(float));
            project_tangent(dy.data(), x0, d);
            for (uint32_t j = 0; j < d; ++j) x1tmp[j] = x0[j] + dy[j];
            vec_normalize(x1tmp.data(), d);
            std::memcpy(dy2tmp.data(), bank.mean_delta.data(), d * sizeof(float));
            project_tangent(dy2tmp.data(), x1tmp.data(), d);
            for (uint32_t j = 0; j < d; ++j) x2hat[j] = x1tmp[j] + dy2tmp[j];
            vec_normalize(x2hat.data(), d);
            tangential_delta(x0, x2hat.data(), d, d2hat.data());
            eval_2(m_prior_add, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // BILINEAR_PHI_ZERO_SHOT commutator 2-hop
            phi_zs.predict_2step_commutator(x0, true, x2hat.data(), d2hat.data());
            eval_2(m_phi_zs, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // BILINEAR_PHI_ADAPT commutator 2-hop
            phi_adapt.predict_2step_commutator(x0, true, x2hat.data(), d2hat.data());
            eval_2(m_phi_adapt, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // BILINEAR_PHI_ADAPT WITHOUT commutator (J = 0 ablation!)
            phi_adapt.predict_2step_commutator(x0, false, x2hat.data(), d2hat.data());
            eval_2(m_phi_noj, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // BILINEAR_PHI_DIAG_ADAPT commutator 2-hop
            phi_diag_adapt.predict_2step_commutator(x0, true, x2hat.data(), d2hat.data());
            eval_2(m_phi_diag, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());

            // SHAM_PHI_ADAPT commutator 2-hop
            for (int s = 0; s < kNSham; ++s) {
                sham_learners[s].predict_2step_commutator(x0, true, x2hat.data(), d2hat.data());
                eval_2(m_sham, x0, x2, z2_raw, rad0, x2hat.data(), d2hat.data());
            }
        }

        // NOW (strictly AFTER predicting!) update online learners with true transition
        cold_rls.update(x0, dtrue.data());
        warm_rls.update(x0, dtrue.data());
        phi_adapt.update(x0, dtrue.data());
        phi_diag_adapt.update(x0, dtrue.data());
        for (int s = 0; s < kNSham; ++s) {
            sham_learners[s].update(x0, dtrue.data());
        }
    }

    // Copy 1-step metrics of phi_adapt to phi_noj just so table stays neat
    m_phi_noj.err1_sum = m_phi_adapt.err1_sum;
    m_phi_noj.raw_err1_sum = m_phi_adapt.raw_err1_sum;
    m_phi_noj.dcos1_sum = m_phi_adapt.dcos1_sum;
    m_phi_noj.n1 = m_phi_adapt.n1;
    m_phi_noj.dcos1_n = m_phi_adapt.dcos1_n;

    auto t1 = std::chrono::steady_clock::now();
    DirResult res;
    res.label = label;
    res.dim = d;
    res.src_n_trans = static_cast<uint32_t>(src.t1.size());
    res.tgt_n_trans1 = static_cast<uint32_t>(tgt.t1.size());
    res.tgt_n_trans2 = static_cast<uint32_t>(tgt.t2.size());
    res.n_ops_extracted = M_eff;
    res.perm_null_p95 = bank.perm_null_p95;
    res.mp_bound = bank.mp_bound;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.metrics = {
        {"PERSISTENCE", m_pers},
        {"COLD_RIDGE_ONLINE", m_cold},
        {"WARM_RIDGE_ONLINE", m_warm},
        {"PRIOR_ADDITIVE_C08", m_prior_add},
        {"PRIOR_W_ENDO_C08", m_prior_c08},
        {"BILINEAR_PHI_ZERO_SHOT", m_phi_zs},
        {"BILINEAR_PHI_DIAG_ADAPT", m_phi_diag},
        {"BILINEAR_PHI_ADAPT", m_phi_adapt},
        {"BILINEAR_PHI_NO_J", m_phi_noj},
        {"BILINEAR_PHI_HYBRID", m_hybrid},
        {"SHAM_PHI_ADAPT", m_sham},
    };
    res.bank = std::move(bank);
    return res;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') {}
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

static void print_result(const DirResult& r) {
    std::printf("\n=== %s (dim=%uD, src_t1=%u, tgt_t1=%u, tgt_t2=%u, global_gated=%u, mode_gated=%u, M_eval=%u, %.1f ms) ===\n",
                r.label.c_str(), r.dim, r.src_n_trans, r.tgt_n_trans1, r.tgt_n_trans2,
                r.bank.n_global_gated, r.bank.n_mode_gated, r.n_ops_extracted, r.elapsed_ms);
    std::printf("  Spectrum (real vs perm95):");
    for (size_t k = 0; k < std::min<size_t>(8, r.bank.all_sigmas.size()); ++k) {
        std::printf(" [m%zu: %.4f/%.4f%s]", k, r.bank.all_sigmas[k], r.bank.perm_sigmas[k],
                    r.bank.all_sigmas[k] > r.bank.perm_sigmas[k] * 1.02f ? "*" : "");
    }
    std::printf("\n");
    std::printf("  %-24s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                "Method", "err1", "raw_err1", "dcos1", "err2", "raw_err2", "dcos2");
    std::printf("  -------------------------+----------+----------+----------+----------+----------+----------\n");
    for (const auto& [name, m] : r.metrics) {
        std::printf("  %-24s | %8.4f | %8.4f | %+8.4f | %8.4f | %8.4f | %+8.4f\n",
                    name.c_str(), m.err1(), m.raw_err1(), m.dcos1(), m.err2(), m.raw_err2(), m.dcos2());
    }
}

static void print_top_ops(const Corpus& src, const ExtractedBank& bank, int limit = 5) {
    const int k = std::min(limit, static_cast<int>(bank.ops.size()));
    std::printf("\n--- Top %d Bilinear Operators on %s (%uD, %zu gated / perm95=%.4f) ---\n",
                k, src.name.c_str(), bank.dim, bank.ops.size(), bank.perm_null_p95);
    auto snip = [&](int idx) -> std::string {
        if (idx < 0 || idx >= static_cast<int>(src.meta.size())) return "<none>";
        const auto& m = src.meta[idx];
        return "[" + m.episode_id + "] " + m.text.substr(0, 62);
    };
    for (int m = 0; m < k; ++m) {
        const auto& op = bank.ops[m];
        std::printf("  Op#%d (sigma=%.4f, %.2fx perm95, s_src=%.3f, LOO_ep_coh=%.2f):\n",
                    m, op.sigma, op.null_ratio, op.scale_src, op.loo_ep_coh);
        if (op.top_a >= 0) {
            auto [i0, i1] = src.t1[op.top_a];
            std::printf("    A (dom=%+.3f, eff=%+.3f): %s  -->  %s\n",
                        op.top_a_dom, op.top_a_eff, snip(i0).c_str(), snip(i1).c_str());
        }
        if (op.top_b >= 0) {
            auto [i0, i1] = src.t1[op.top_b];
            std::printf("    B (dom=%+.3f, eff=%+.3f): %s  -->  %s\n",
                        op.top_b_dom, op.top_b_eff, snip(i0).c_str(), snip(i1).c_str());
        }
    }
    // Top commutator entries J[m, n] = <v_n, u_m>
    const uint32_t M = static_cast<uint32_t>(bank.ops.size());
    std::vector<std::tuple<float, uint32_t, uint32_t>> jlist;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < M; ++n) {
            if (m == n) continue;
            jlist.emplace_back(bank.J[m * M + n], m, n);
        }
    }
    std::sort(jlist.begin(), jlist.end(),
              [](const auto& a, const auto& b) { return std::fabs(std::get<0>(a)) > std::fabs(std::get<0>(b)); });
    std::printf("  Top commutator links J[m->n] = <v_n, u_m>:\n");
    for (size_t i = 0; i < std::min<size_t>(5, jlist.size()); ++i) {
        auto [val, m, n] = jlist[i];
        std::printf("    Op#%u -> Op#%u: J=%+.4f (%s)\n",
                    m, n, val, val > 0 ? "unlocker/precondition" : "inhibitor/resolver");
    }
}

}  // namespace

int main() {
    Corpus c08, c05, c06;
    if (!load_corpus("c08_clean_multistory",
                     "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin",
                     "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json",
                     c08) ||
        !load_corpus("storyworld_c05",
                     "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin",
                     "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json",
                     c05) ||
        !load_corpus("storyworld_c06",
                     "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin",
                     "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_items.json",
                     c06)) {
        return 1;
    }

    std::printf("=== Campaign 09 Wave 1B: Real-Corpus Bilinear Phi-Space Transfer ===\n");
    std::printf("Corpora loaded (non-silence only):\n");
    std::printf("  c08_clean_multistory: %zu items, %zu 1-step, %zu 2-step\n", c08.meta.size(), c08.t1.size(), c08.t2.size());
    std::printf("  storyworld_c05:       %zu items, %zu 1-step, %zu 2-step\n", c05.meta.size(), c05.t1.size(), c05.t2.size());
    std::printf("  storyworld_c06:       %zu items, %zu 1-step, %zu 2-step (note: overlaps c08, diagnostic only)\n",
                c06.meta.size(), c06.t1.size(), c06.t2.size());

    std::vector<DirResult> all_results;
    // Direction 1: c08 -> unseen c05 (256D and 64D Hadamard)
    all_results.push_back(run_direction("DIR1_C08_TO_C05_256D", c08, c05, false));
    all_results.push_back(run_direction("DIR1_C08_TO_C05_64D",  c08, c05, true));
    // Direction 2: c05 -> unseen c08 (256D and 64D Hadamard)
    all_results.push_back(run_direction("DIR2_C05_TO_C08_256D", c05, c08, false));
    all_results.push_back(run_direction("DIR2_C05_TO_C08_64D",  c05, c08, true));

    for (const auto& r : all_results) print_result(r);

    // Human-readable operator vignettes
    print_top_ops(c08, all_results[0].bank, 5);
    print_top_ops(c05, all_results[2].bank, 3);

    // Direction 3: Isotropic Null World Control (5 seeds, matched to c08_clean_multistory)
    std::printf("\n=== DIR3_NULL_WORLD_CONTROL (5 seeds, matched to c08_clean_multistory) ===\n");
    double null_ops_256 = 0.0, null_ops_64 = 0.0;
    std::vector<int> null_counts_256, null_counts_64;
    for (int s = 0; s < 5; ++s) {
        Corpus nc = make_isotropic_null_corpus(c08, 0x99110001u + s * 31u);
        auto mu256 = compute_mean(nc.raw_vecs, static_cast<uint32_t>(nc.meta.size()), 256u);
        std::vector<float> r256, r64;
        auto X256 = project_corpus(nc, mu256, false, r256);
        auto X64  = project_corpus(nc, mu256, true,  r64);
        auto b256 = extract_bilinear_operators(nc, X256, 256u, 8, 20, 1.02f, 0x77710001u + s, 0);
        auto b64  = extract_bilinear_operators(nc, X64,  64u,  8, 20, 1.02f, 0x77720001u + s, 0);
        null_counts_256.push_back(static_cast<int>(b256.ops.size()));
        null_counts_64.push_back(static_cast<int>(b64.ops.size()));
        null_ops_256 += b256.ops.size();
        null_ops_64  += b64.ops.size();
        std::printf("  seed %d: 256D ops=%zu (top_s=%.4f vs perm95=%.4f) | 64D ops=%zu (top_s=%.4f vs perm95=%.4f)\n",
                    s, b256.ops.size(), b256.all_sigmas[0], b256.perm_null_p95,
                    b64.ops.size(), b64.all_sigmas[0], b64.perm_null_p95);
    }
    null_ops_256 /= 5.0;
    null_ops_64  /= 5.0;
    std::printf("  MEAN null ops extracted: 256D=%.2f, 64D=%.2f (expected ~0)\n", null_ops_256, null_ops_64);

    // Save compact JSON evidence
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave1b_real_phi_transfer.json";
    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n";
    jf << "  \"experiment\": \"c09_wave1b_real_phi_transfer\",\n";
    jf << "  \"protocol\": \"strictly_prospective_zero_leakage_source_mu_perm_null_gate\",\n";
    jf << "  \"corpora\": {\n";
    jf << "    \"c08_clean_multistory\": {\"items\": " << c08.meta.size() << ", \"t1\": " << c08.t1.size() << ", \"t2\": " << c08.t2.size() << "},\n";
    jf << "    \"storyworld_c05\": {\"items\": " << c05.meta.size() << ", \"t1\": " << c05.t1.size() << ", \"t2\": " << c05.t2.size() << "},\n";
    jf << "    \"storyworld_c06\": {\"items\": " << c06.meta.size() << ", \"t1\": " << c06.t1.size() << ", \"t2\": " << c06.t2.size() << ", \"note\": \"overlaps c08\"}\n";
    jf << "  },\n";
    jf << "  \"null_world_control\": {\n";
    jf << "    \"seeds\": 5,\n";
    jf << "    \"mean_ops_256d\": " << null_ops_256 << ",\n";
    jf << "    \"mean_ops_64d\": " << null_ops_64 << ",\n";
    jf << "    \"counts_256d\": [";
    for (size_t i = 0; i < null_counts_256.size(); ++i) jf << (i ? ", " : "") << null_counts_256[i];
    jf << "],\n";
    jf << "    \"counts_64d\": [";
    for (size_t i = 0; i < null_counts_64.size(); ++i) jf << (i ? ", " : "") << null_counts_64[i];
    jf << "]\n";
    jf << "  },\n";
    jf << "  \"directions\": {\n";
    for (size_t r = 0; r < all_results.size(); ++r) {
        const auto& dr = all_results[r];
        jf << "    \"" << dr.label << "\": {\n";
        jf << "      \"dim\": " << dr.dim << ",\n";
        jf << "      \"src_t1\": " << dr.src_n_trans << ",\n";
        jf << "      \"tgt_t1\": " << dr.tgt_n_trans1 << ",\n";
        jf << "      \"tgt_t2\": " << dr.tgt_n_trans2 << ",\n";
        jf << "      \"n_ops_eval\": " << dr.n_ops_extracted << ",\n";
        jf << "      \"n_global_gated\": " << dr.bank.n_global_gated << ",\n";
        jf << "      \"n_mode_gated\": " << dr.bank.n_mode_gated << ",\n";
        jf << "      \"perm_null_p95\": " << dr.perm_null_p95 << ",\n";
        jf << "      \"mp_bound\": " << dr.mp_bound << ",\n";
        jf << "      \"elapsed_ms\": " << dr.elapsed_ms << ",\n";
        jf << "      \"top_sigmas\": [";
        for (size_t k = 0; k < std::min<size_t>(8, dr.bank.all_sigmas.size()); ++k) {
            jf << (k ? ", " : "") << dr.bank.all_sigmas[k];
        }
        jf << "],\n";
        jf << "      \"perm_sigmas\": [";
        for (size_t k = 0; k < std::min<size_t>(8, dr.bank.perm_sigmas.size()); ++k) {
            jf << (k ? ", " : "") << dr.bank.perm_sigmas[k];
        }
        jf << "],\n";
        jf << "      \"methods\": {\n";
        for (size_t m = 0; m < dr.metrics.size(); ++m) {
            const auto& [name, met] = dr.metrics[m];
            jf << "        \"" << name << "\": {"
               << "\"err1\": " << met.err1()
               << ", \"raw_err1\": " << met.raw_err1()
               << ", \"dcos1\": " << met.dcos1()
               << ", \"err2\": " << met.err2()
               << ", \"raw_err2\": " << met.raw_err2()
               << ", \"dcos2\": " << met.dcos2()
               << "}" << (m + 1 < dr.metrics.size() ? "," : "") << "\n";
        }
        jf << "      }\n";
        jf << "    }" << (r + 1 < all_results.size() ? "," : "") << "\n";
    }
    jf << "  }\n";
    jf << "}\n";
    std::printf("\n[OK] Saved %s\n", out_path.c_str());
    return 0;
}
