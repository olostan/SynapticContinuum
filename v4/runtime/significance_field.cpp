// SynapticContinuum V4 — Campaign 04 (Reopened) Unified SignificanceField (V4SF v2).
// Direct-256D retrograde residual memory, Hot-64 + Budgeted Deep-1024 associative reservoir,
// native revision-free epistemic conflict discovery (Familiarity x PredErr),
// and GPU-native warp-uniform Learned Heterogeneous Law Router (MetaLawRouter).

#include "significance_field.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

inline float dot_n(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

inline float norm_n(const float* a, uint32_t n) {
    return std::sqrt(v4_maxf(dot_n(a, a, n), 0.0f));
}

inline void normalize_n(float* a, uint32_t n) {
    const float l = norm_n(a, n);
    if (l > 1e-8f) {
        const float inv = 1.0f / l;
        for (uint32_t i = 0; i < n; ++i) a[i] *= inv;
    } else {
        std::memset(a, 0, sizeof(float) * n);
    }
}

inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void rand_unit_vec(uint64_t& rng, float* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t rv = splitmix64_next(rng);
        out[i] = static_cast<float>(static_cast<int32_t>(rv & 0xFFFFu) - 32768) / 32768.0f;
    }
    normalize_n(out, n);
}

inline void append_bytes(std::vector<uint8_t>& out, const void* ptr, size_t n) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    out.insert(out.end(), p, p + n);
}

template <typename T>
inline bool read_pod(const uint8_t* data, size_t len, size_t& off, T& dst) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&dst, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

constexpr uint32_t kV4SFMagic   = 0x46533456u;  // "V4SF"
constexpr uint32_t kV4SFVersion = 17u;          // V4SF v17: C11 — I104 reflective interference, I105 real-time metabolic quiet, I103 physical-time SHY & SimHash novelty, I107 audited v16->v17 migration
constexpr uint32_t kV4SFPrevVer = 16u;          // Explicitly migratable when cfg_.c11_allow_v16_migration == true

// C09 (I83): Polar/Procrustes Partial-Isometry Parallel Transport (up to 8x8).
// Given empirical overlap R [m x n] = V_new^T V_old, decomposes R^T R = V Sigma^2 V^T via
// symmetric Jacobi eigensolver and forms P = U_keep V_keep^T [m x n] (sigma_k > sigma_cut)
// and retained subspace projector Pi_keep = V_keep V_keep^T [n x n].
// Eliminates O(sigma^{-2T}) exponential scale blowup of raw pseudoinverse R^+ across lifelong eras.
inline uint32_t polar_partial_isometry_small(
    const float* R_ov, uint32_t m, uint32_t n, float sigma_cut,
    float* P_out, float* Pi_out) {
    if (m == 0u || n == 0u || m > 8u || n > 8u) return 0u;
    std::memset(P_out, 0, sizeof(float) * m * n);
    std::memset(Pi_out, 0, sizeof(float) * n * n);
    double G[8][8]{};
    double V[8][8]{};
    for (uint32_t i = 0; i < n; ++i) {
        V[i][i] = 1.0;
        for (uint32_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (uint32_t a = 0; a < m; ++a)
                s += static_cast<double>(R_ov[a * n + i]) * static_cast<double>(R_ov[a * n + j]);
            G[i][j] = s;
        }
    }
    // Symmetric Jacobi eigensolver (n <= 8 -> converges to ~1e-13 in <= 40 sweeps)
    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < n; ++p)
            for (uint32_t q = p + 1u; q < n; ++q)
                off += std::fabs(G[p][q]);
        if (off < 1e-13) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double gpq = G[p][q];
                if (std::fabs(gpq) < 1e-15) continue;
                const double tau = (G[q][q] - G[p][p]) / (2.0 * gpq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double gpp = G[p][p], gqq = G[q][q];
                G[p][p] = gpp - t * gpq;
                G[q][q] = gqq + t * gpq;
                G[p][q] = G[q][p] = 0.0;
                for (uint32_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double grp = G[r][p], grq = G[r][q];
                    G[r][p] = G[p][r] = c * grp - s * grq;
                    G[r][q] = G[q][r] = s * grp + c * grq;
                }
                for (uint32_t r = 0; r < n; ++r) {
                    const double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    uint32_t kept = 0u;
    const double cut2 = std::max(static_cast<double>(sigma_cut) * static_cast<double>(sigma_cut), 1e-12);
    for (uint32_t k = 0; k < n; ++k) {
        if (!std::isfinite(G[k][k]) || G[k][k] <= cut2) continue;
        const double inv_sig = 1.0 / std::sqrt(G[k][k]);
        double u_k[8]{};
        for (uint32_t a = 0; a < m; ++a) {
            double s = 0.0;
            for (uint32_t c = 0; c < n; ++c)
                s += static_cast<double>(R_ov[a * n + c]) * V[c][k];
            u_k[a] = s * inv_sig;
        }
        for (uint32_t a = 0; a < m; ++a)
            for (uint32_t c = 0; c < n; ++c)
                P_out[a * n + c] += static_cast<float>(u_k[a] * V[c][k]);
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < n; ++j)
                Pi_out[i * n + j] += static_cast<float>(V[i][k] * V[j][k]);
        ++kept;
    }
    return kept;
}

// C08 (I67): Rotation-invariant subspace-weighted cosine <a, b>_{G} where G = (1-alpha)*I + alpha * U U^T
inline float subspace_cos_n(const float U[2][64], float alpha, const float* a, const float* b, uint32_t n) {
    const float dab = dot_n(a, b, n);
    const float daa = dot_n(a, a, n);
    const float dbb = dot_n(b, b, n);
    float pab = 0.0f, paa = 0.0f, pbb = 0.0f;
    for (int r = 0; r < 2; ++r) {
        const float pa = dot_n(U[r], a, n);
        const float pb = dot_n(U[r], b, n);
        pab += pa * pb;
        paa += pa * pa;
        pbb += pb * pb;
    }
    const float num = (1.0f - alpha) * dab + alpha * pab;
    const float na  = (1.0f - alpha) * daa + alpha * paa;
    const float nb  = (1.0f - alpha) * dbb + alpha * pbb;
    return num / std::sqrt(v4_maxf(1e-8f, na * nb));
}

// C08 (I67): Online Sanger (GHA) update for per-assembly rank-2 orthonormal subspace U[2][64]
inline void update_subspace_sanger(float U[2][64], float& lp_ema, uint8_t& init_flag,
                                   const float* x, float eta, uint64_t& rng) {
    if (!init_flag) {
        for (int d = 0; d < 64; ++d) U[0][d] = x[d];
        normalize_n(U[0], 64u);
        rand_unit_vec(rng, U[1], 64u);
        const float p = dot_n(U[1], U[0], 64u);
        for (int d = 0; d < 64; ++d) U[1][d] -= p * U[0][d];
        normalize_n(U[1], 64u);
        lp_ema = 0.5f;
        init_flag = 1u;
        return;
    }
    float old0[64], old1[64];
    std::memcpy(old0, U[0], sizeof(old0));
    std::memcpy(old1, U[1], sizeof(old1));
    const float y0 = dot_n(x, U[0], 64u);
    const float y1 = dot_n(x, U[1], 64u);
    for (int d = 0; d < 64; ++d) {
        U[0][d] += eta * y0 * (x[d] - y0 * U[0][d]);
        U[1][d] += eta * y1 * (x[d] - y0 * U[0][d] - y1 * U[1][d]);
    }
    normalize_n(U[0], 64u);
    const float pr = dot_n(U[1], U[0], 64u);
    for (int d = 0; d < 64; ++d) U[1][d] -= pr * U[0][d];
    normalize_n(U[1], 64u);
    float dsq = 0.0f;
    for (int d = 0; d < 64; ++d) {
        const float d0 = U[0][d] - old0[d];
        const float d1 = U[1][d] - old1[d];
        dsq += d0 * d0 + d1 * d1;
    }
    lp_ema = 0.88f * lp_ema + 0.12f * v4_minf(1.0f, std::sqrt(v4_maxf(0.0f, dsq)) * 6.0f);
}

}  // namespace

SignificanceField::SignificanceField(const SignificanceConfig& cfg)
    : cfg_(cfg), sham_rng_(cfg.sham_seed ? cfg.sham_seed : 0xC04516F1ULL) {}

void SignificanceField::set_config(const SignificanceConfig& cfg) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    cfg_ = cfg;
    bank_version_.fetch_add(1ULL, std::memory_order_release);
}

SignificanceConfig SignificanceField::config() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return cfg_;
}

uint8_t SignificanceField::scope_bucket_of(uint8_t scope_kind) {
    switch (scope_kind) {
        case 1u: return 1u;  // DIRECT_OBSERVED
        case 2u: return 2u;  // REPORTED_CLAIM
        case 3u:             // DEPICTED_MEDIA
        case 4u: return 3u;  // FICTIONAL_WORLD
        case 5u: return 4u;  // RECORDING_ARCHIVE
        default: return 0u;  // UNKNOWN / HYPOTHETICAL / RECOLLECTION
    }
}

SignificanceField::ContextBank* SignificanceField::find_bank_locked(uint8_t sb, uint32_t td) {
    for (auto& b : banks_) {
        if (b.scope_bucket == sb && b.time_domain_id == td) return &b;
    }
    return nullptr;
}

const SignificanceField::ContextBank* SignificanceField::find_bank_locked(uint8_t sb, uint32_t td) const {
    for (const auto& b : banks_) {
        if (b.scope_bucket == sb && b.time_domain_id == td) return &b;
    }
    return nullptr;
}

SignificanceField::ContextBank* SignificanceField::get_or_create_bank_locked(uint8_t sb, uint32_t td) {
    if (auto* b = find_bank_locked(sb, td)) return b;
    if (banks_.size() >= kMaxBanks) {
        size_t victim = 0u;
        for (size_t i = 1u; i < banks_.size(); ++i) {
            const bool v_dir = (banks_[victim].scope_bucket == 1u);
            const bool i_dir = (banks_[i].scope_bucket == 1u);
            if (v_dir && !i_dir) { victim = i; continue; }
            if (!v_dir && i_dir) continue;
            if (banks_[i].obs_writes < banks_[victim].obs_writes) victim = i;
        }
        banks_[victim] = ContextBank{};
        banks_[victim].scope_bucket = sb;
        banks_[victim].time_domain_id = td;
        for (uint32_t l = 0; l < kSigMetaOps; ++l) banks_[victim].last_meta_w[l] = 1.0f / static_cast<float>(kSigMetaOps);
        return &banks_[victim];
    }
    ContextBank nb{};
    nb.scope_bucket = sb;
    nb.time_domain_id = td;
    for (uint32_t l = 0; l < kSigMetaOps; ++l) nb.last_meta_w[l] = 1.0f / static_cast<float>(kSigMetaOps);
    banks_.push_back(std::move(nb));
    return &banks_.back();
}

void SignificanceField::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    banks_.clear();
    sham_rng_ = cfg_.sham_seed ? cfg_.sham_seed : 0xC04516F1ULL;
    last_sweep_ms_ = 0;
    stats_ = SignificanceStats{};
    atomic_queries_.store(0ULL, std::memory_order_relaxed);
    atomic_query_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_scope_rejects_.store(0ULL, std::memory_order_relaxed);
    atomic_bilin_pred_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_durable_read_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_meta_phi_pred_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_c11_refl_pred_hits_.store(0ULL, std::memory_order_relaxed);
}

void SignificanceField::update_mu(ContextBank& b, const float z[V4_DIM]) {
    b.mu_count += 1ULL;
    const float alpha = (b.mu_count < 32ULL) ? (1.0f / static_cast<float>(b.mu_count)) : 0.03f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        b.mu256[i] = (1.0f - alpha) * b.mu256[i] + alpha * z[i];
    }
}

void SignificanceField::proj_c(const ContextBank& b, const float z[V4_DIM], float out[kCDim]) const {
    const bool use_c = (b.mu_count >= 2ULL);
    if (!cfg_.use_full256_proj) {
        for (uint32_t i = 0; i < kCDim; ++i) {
            out[i] = use_c ? (z[i] - b.mu256[i]) : z[i];
        }
        normalize_n(out, kCDim);
        return;
    }
    // C05: Exact-isometry O(256) 4-fold Hadamard projection covering ALL 256 dimensions
    // equally (preserving both halves of multiview [single_sent | ctx_prefix] embeddings!).
    for (uint32_t i = 0; i < kCDim; ++i) {
        const float a = use_c ? (z[i]          - b.mu256[i])          : z[i];
        const float c = use_c ? (z[i + 64u]    - b.mu256[i + 64u])    : z[i + 64u];
        const float d = use_c ? (z[i + 128u]   - b.mu256[i + 128u])   : z[i + 128u];
        const float e = use_c ? (z[i + 192u]   - b.mu256[i + 192u])   : z[i + 192u];
        const float s1 = ((i & 1u) == 0u) ? 1.0f : -1.0f;
        const float s2 = ((i & 2u) == 0u) ? 1.0f : -1.0f;
        const float s3 = (((i ^ (i >> 1u)) & 1u) == 0u) ? 1.0f : -1.0f;
        out[i] = 0.5f * (a + s1 * c + s2 * d + s3 * e);
    }
    normalize_n(out, kCDim);
}

void SignificanceField::refresh_cue_keys(const ContextBank& b, DormantCue& q) const {
    proj_c(b, q.z_from, q.key_from);
    proj_c(b, q.z_to, q.key_to);
    q.cached_mu_count = b.mu_count;
}

void SignificanceField::cue_keys_readonly(const ContextBank& b, const DormantCue& q,
                                          float kf[kCDim], float kt[kCDim]) const {
    if (q.cached_mu_count > 0ULL) {
        std::memcpy(kf, q.key_from, sizeof(float) * kCDim);
        std::memcpy(kt, q.key_to, sizeof(float) * kCDim);
    } else {
        proj_c(b, q.z_from, kf);
        proj_c(b, q.z_to, kt);
    }
}

void SignificanceField::center_256(const ContextBank& b, const float z[V4_DIM], float out[V4_DIM]) {
    const bool use_c = (b.mu_count >= 2ULL);
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        out[i] = use_c ? (z[i] - b.mu256[i]) : z[i];
    }
    normalize_n(out, V4_DIM);
}

float SignificanceField::mat_vec(const float* W, const float* x, float* out, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = W + r * cols;
        float s = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) s += row[c] * x[c];
        out[r] = s;
    }
    return norm_n(out, rows);
}

void SignificanceField::gated_delta_write(float* W, const float* key, const float* val,
                                          uint32_t rows, uint32_t cols, float alpha, float beta) {
    float cur[V4_DIM]{};
    mat_vec(W, key, cur, rows, cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const float err = val[r] - alpha * cur[r];
        float* row = W + r * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            row[c] = alpha * row[c] + beta * err * key[c];
        }
    }
}

float SignificanceField::frob_norm(const float* W, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(W[i]) * static_cast<double>(W[i]);
    return static_cast<float>(std::sqrt(s));
}

void SignificanceField::cap_frob(float* W, uint32_t n, float max_f) {
    const float f = frob_norm(W, n);
    if (f > max_f && f > 1e-8f) {
        const float sc = max_f / f;
        for (uint32_t i = 0; i < n; ++i) W[i] *= sc;
    }
}

void SignificanceField::lift_to_256(const ContextBank& b, const float y64[kCDim],
                                    const float fallback_head[V4_DIM], float out_z256[V4_DIM]) const {
    float c256[V4_DIM]{};
    const float ln = mat_vec(b.L_up, y64, c256, V4_DIM, kCDim);
    const bool use_c = (b.mu_count >= 2ULL);
    if (ln > 1e-4f) {
        normalize_n(c256, V4_DIM);
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            out_z256[i] = use_c ? (b.mu256[i] + 0.46f * c256[i]) : c256[i];
        }
    } else {
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            out_z256[i] = (i < kCDim) ? (use_c ? (b.mu256[i] + 0.46f * y64[i]) : y64[i])
                                      : (fallback_head ? 0.50f * fallback_head[i] : 0.0f);
        }
    }
    v4_normalize_safe(out_z256, out_z256, V4_DIM);
}

float SignificanceField::detect_native_conflict_locked(const ContextBank& b,
                                                       const float z_curr[V4_DIM],
                                                       float& out_fam,
                                                       float& out_pred_err) const {
    out_fam = 0.0f;
    out_pred_err = 0.0f;
    if (b.cues.empty() && b.deep_cues.empty()) return 0.0f;
    float xc[kCDim]{};
    proj_c(b, z_curr, xc);

    float best_fam = -1.0f;
    float best_err = 0.0f;
    auto scan = [&](const std::vector<DormantCue>& pool, size_t max_n) {
        const size_t n = std::min(pool.size(), max_n);
        for (size_t i = 0; i < n; ++i) {
            float xf[kCDim]{}, xt[kCDim]{};
            cue_keys_readonly(b, pool[i], xf, xt);
            const float sf = dot_n(xc, xf, kCDim);
            const float st = dot_n(xc, xt, kCDim);
            const float fam = v4_maxf(sf, st);
            if (fam > best_fam) {
                best_fam = fam;
                float pred[kCDim]{};
                const float pn = mat_vec(b.W_fwd, sf >= st ? xf : xt, pred, kCDim, kCDim);
                if (pn > 1e-4f) {
                    normalize_n(pred, kCDim);
                    best_err = v4_clamp(1.0f - dot_n(pred, xc, kCDim), 0.0f, 2.0f);
                } else {
                    best_err = v4_clamp(1.0f - v4_minf(sf, st), 0.0f, 2.0f);
                }
            }
        }
    };
    scan(b.cues, b.cues.size());
    if (cfg_.enable_deep_reservoir && !b.deep_cues.empty()) {
        scan(b.deep_cues, std::min<size_t>(b.deep_cues.size(), 64u));
    }
    out_fam = v4_clamp(best_fam, 0.0f, 1.0f);
    out_pred_err = v4_clamp(best_err, 0.0f, 2.0f);
    return out_fam * out_pred_err;
}

void SignificanceField::build_cond_vec_locked(const ContextBank& b,
                                              const float z_head[V4_DIM],
                                              bool in_silence,
                                              float out_cond[kSigMetaCond],
                                              float* out_xq,
                                              float* out_y_endo,
                                              float* out_ne) const {
    std::memset(out_cond, 0, sizeof(float) * kSigMetaCond);
    float xq[kCDim]{};
    proj_c(b, z_head, xq);
    if (out_xq) std::memcpy(out_xq, xq, sizeof(xq));

    float fam = 0.0f, perr = 0.0f;
    const float conf = detect_native_conflict_locked(b, z_head, fam, perr);

    float con_sig = 0.0f, con_hab = 0.0f;
    for (const auto& c : b.concerns) {
        const float sim = dot_n(xq, c.dir, kCDim);
        if (sim > 0.30f) {
            con_sig = v4_maxf(con_sig, sim * c.sig);
            con_hab = v4_maxf(con_hab, sim * c.hab);
        }
    }

    // Cause posterior entropy (ambiguity signal)
    float cause_ent = 0.0f;
    if (b.causes.size() >= 2u) {
        float wsum = 0.0f;
        float cw[kMaxCauses]{};
        for (size_t m = 0; m < b.causes.size(); ++m) {
            float s = v4_maxf(0.0f, dot_n(xq, b.causes[m].key, kCDim));
            cw[m] = std::exp(2.0f * s + 0.3f * b.causes[m].log_pi);
            wsum += cw[m];
        }
        if (wsum > 1e-6f) {
            float h = 0.0f;
            for (size_t m = 0; m < b.causes.size(); ++m) {
                const float p = cw[m] / wsum;
                if (p > 1e-5f) h -= p * std::log(p);
            }
            cause_ent = v4_clamp(h / std::log(static_cast<float>(b.causes.size())), 0.0f, 1.0f);
        }
    }

    float y_endo[V4_DIM]{};
    const float retro_n = mat_vec(b.W_endo_256, xq, y_endo, V4_DIM, kCDim);
    if (out_y_endo) std::memcpy(out_y_endo, y_endo, sizeof(y_endo));
    if (out_ne) *out_ne = retro_n;
    const float retro_conf = v4_clamp(retro_n, 0.0f, 1.0f);

    // Zero-centered features [-0.5, +0.5] + bias=0.25 prevent single-bias collapse!
    out_cond[0] = fam - 0.5f;
    out_cond[1] = v4_clamp(perr * 0.5f, 0.0f, 1.0f) - 0.5f;
    out_cond[2] = v4_clamp(conf, 0.0f, 1.0f) - 0.5f;
    out_cond[3] = v4_clamp(con_sig, 0.0f, 1.0f) - 0.5f;
    out_cond[4] = cause_ent - 0.5f;
    out_cond[5] = retro_conf - 0.5f;
    out_cond[6] = v4_clamp(con_hab, 0.0f, 1.0f) - 0.5f;
    out_cond[7] = (b.scope_bucket == 1u) ? 0.5f : -0.5f;
    out_cond[8] = in_silence ? 0.5f : -0.5f;
    out_cond[9] = 0.25f;  // small bias
    // C06: Evoked 4D functional disposition coordinates [10..13]
    DispositionReadout disp{};
    eval_disposition_locked(b, xq, disp);
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        out_cond[10u + d] = v4_clamp(disp.m_local[d] * 0.5f, -0.5f, 0.5f);
    }
}

void SignificanceField::route_meta_locked(const ContextBank& b,
                                          const float cond[kSigMetaCond],
                                          float out_w[kSigMetaOps]) const {
    float logits[kSigMetaOps]{};
    float mx = -1e9f;
    // C06: Shine-inspired dynamic attractor temperature from evoked disposition cond[10..11]
    // High volatility (cond[11] > 0) or negative momentum (cond[10] < 0) flattens attractor landscape!
    float temp = v4_maxf(cfg_.meta_temp, 0.1f);
    if (cfg_.disp_law != DispositionLaw::OFF) {
        const float m_mom = cond[10] * 2.0f;
        const float m_vol = cond[11] * 2.0f;
        temp = v4_clamp(temp * std::exp(0.45f * m_vol - 0.30f * m_mom), 0.35f, 1.60f);
    }
    for (uint32_t l = 0; l < kSigMetaOps; ++l) {
        float s = 0.0f;
        for (uint32_t j = 0; j < kSigMetaCond; ++j) s += b.theta_meta[l * kSigMetaCond + j] * cond[j];
        logits[l] = s / temp;
        if (logits[l] > mx) mx = logits[l];
    }
    float sum = 0.0f;
    for (uint32_t l = 0; l < kSigMetaOps; ++l) {
        out_w[l] = std::exp(logits[l] - mx);
        sum += out_w[l];
    }
    constexpr float eps = 0.04f;
    for (uint32_t l = 0; l < kSigMetaOps; ++l) {
        out_w[l] = (1.0f - eps) * (out_w[l] / v4_maxf(sum, 1e-8f)) + (eps / static_cast<float>(kSigMetaOps));
    }
}

void SignificanceField::eval_basis_ops_locked(const ContextBank& b,
                                              const float z_head[V4_DIM],
                                              float out_ops[kSigMetaOps][V4_DIM],
                                              float& out_concern_bias,
                                              const float* pre_xq,
                                              const float* pre_y_endo,
                                              float pre_ne,
                                              const float* active_w) const {
    out_concern_bias = 0.0f;
    // OP 0 (INERT): stay at z_head (legitimate quiet / persistence)
    std::memcpy(out_ops[0], z_head, sizeof(float) * V4_DIM);

    // OP 1 (ROUTINE): smooth damped pull toward bank mean (consolidated slow baseline)
    if (!active_w || active_w[1] >= 0.04f) {
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            out_ops[1][i] = (b.mu_count >= 2ULL) ? (0.75f * z_head[i] + 0.25f * b.mu256[i]) : z_head[i];
        }
        v4_normalize_safe(out_ops[1], out_ops[1], V4_DIM);
    } else {
        std::memcpy(out_ops[1], z_head, sizeof(float) * V4_DIM);
    }

    float xq[kCDim]{};
    if (pre_xq) std::memcpy(xq, pre_xq, sizeof(xq));
    else proj_c(b, z_head, xq);

    // Router-first sparse dispatch: only compute expensive W_fwd + L_up if OP 2/3/4/5 needs it!
    const bool need_op2 = !active_w || (active_w[2] >= 0.04f) || (active_w[3] >= 0.04f) ||
                          (active_w[4] >= 0.04f) || (active_w[5] >= 0.04f) ||
                          (cfg_.c09_func_geom && b.bilin_op_count > 0u);
    if (need_op2) {
        float y_fwd[kCDim]{};
        const float nf = mat_vec(b.W_fwd, xq, y_fwd, kCDim, kCDim);
        if (nf > 0.10f) {
            normalize_n(y_fwd, kCDim);
            lift_to_256(b, y_fwd, z_head, out_ops[2]);
        } else {
            std::memcpy(out_ops[2], z_head, sizeof(float) * V4_DIM);
        }
        // C09 (I76): Active Functional Geometry — foreground bilinear operator prior!
        // Projects xq onto acquired receptive domains v_dom, scales by online-adapted phi_w * sigma,
        // and applies blur-free 256D tangential shift u_eff_256 (0 distortion when M=0 or low alignment).
        if (cfg_.c09_func_geom && b.bilin_op_count > 0u) {
            // Stationary unwarped Hadamard-64 query coordinates (exact match to C09 ObsTransition!)
            float xq_raw[kCDim]{};
            for (uint32_t d = 0; d < kCDim; ++d) {
                xq_raw[d] = 0.5f * (z_head[d] + z_head[d + 64u] + z_head[d + 128u] + z_head[d + 192u]);
            }
            normalize_n(xq_raw, kCDim);
            float d_bilin[V4_DIM]{};
            float tot_app = 0.0f;
            for (uint32_t m = 0; m < b.bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                const auto& bo = b.bilin_ops[m];
                if (!bo.active || bo.is_observed != 0u) continue;
                const float app = dot_n(bo.v_dom, xq_raw, kCDim);
                const float coeff = bo.phi_w * v4_minf(2.0f, bo.mp_ratio * 0.45f) * app;
                if (std::fabs(coeff) > 1e-4f) {
                    tot_app += std::fabs(coeff);
                    for (uint32_t d = 0; d < V4_DIM; ++d) d_bilin[d] += coeff * bo.u_eff_256[d];
                }
            }
            // C09 (V4SF v13.1): Add Stage-2 Meta-Phi nonlinear contribution inside OP 2 (ASSOC)
            // alongside bilinear ops so MetaLawRouter learns when to trust it (zero forced uncentered overshoot!).
            if (b.meta_phi_count > 0u && b.bilin_op_count >= 2u) {
                float phi_q[ContextBank::kMaxBilinOps]{};
                const uint32_t M_b = std::min<uint32_t>(b.bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
                for (uint32_t m = 0; m < M_b; ++m)
                    phi_q[m] = b.bilin_ops[m].active ? dot_n(b.bilin_ops[m].v_dom, xq_raw, kCDim) : 0.0f;
                bool any_mp = false;
                for (uint32_t mp = 0; mp < b.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
                    const auto& mo = b.meta_phi_ops[mp];
                    if (!mo.active || mo.is_observed != 0u) continue;
                    double qval = 0.0;
                    for (uint32_t a = 0; a < M_b; ++a)
                        for (uint32_t c = 0; c < M_b; ++c)
                            qval += static_cast<double>(phi_q[a]) * static_cast<double>(mo.Q_form[a * ContextBank::kMaxBilinOps + c]) * static_cast<double>(phi_q[c]);
                    const float mc = v4_clamp(static_cast<float>(qval) * 0.65f, -0.8f, 0.8f);
                    if (std::fabs(mc) > 0.02f) {
                        any_mp = true;
                        tot_app += std::fabs(mc);
                        for (uint32_t d = 0; d < V4_DIM; ++d) d_bilin[d] += mc * mo.u_meta_256[d];
                    }
                }
                if (any_mp) atomic_meta_phi_pred_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            // C11 (I104/B1/I118): Add bifurcated ReflectiveBifurcNode contribution inside OP 2 (ASSOC)
            // using the EXACT training-frame centered coordinates (xq_c = xq_raw - rf.c_mx)!
            if (cfg_.c11_reflective && !cfg_.c09_op_sham && b.c11_refl_count > 0u) {
                bool any_rf = false;
                for (uint32_t rn = 0; rn < b.c11_refl_count && rn < ContextBank::kMaxReflNodes; ++rn) {
                    const auto& rf = b.c11_refl_nodes[rn];
                    if (!rf.active || rf.is_observed != 0u || rf.regime != 1u) continue;
                    float xq_c[kCDim];
                    for (uint32_t d = 0; d < kCDim; ++d) xq_c[d] = xq_raw[d] - rf.c_mx[d];
                    float parent_gate = 1.0f;
                    if (rf.depth == 2u && rf.parent_op_id != 0ULL) {
                        bool found_parent = false;
                        for (uint32_t pn = 0; pn < b.c11_refl_count && pn < ContextBank::kMaxReflNodes; ++pn) {
                            const auto& prf = b.c11_refl_nodes[pn];
                            if (prf.active && prf.op_id == rf.parent_op_id) {
                                float pxq_c[kCDim];
                                for (uint32_t d = 0; d < kCDim; ++d) pxq_c[d] = xq_raw[d] - prf.c_mx[d];
                                const float pz = (dot_n(prf.c_sep, pxq_c, kCDim) - prf.c_mean) / v4_maxf(1e-4f, prf.c_std);
                                const float pg = 1.0f / (1.0f + std::exp(-v4_clamp(2.2f * pz, -12.0f, 12.0f)));
                                parent_gate = (rf.parent_side == 0u) ? pg : (1.0f - pg);
                                found_parent = true;
                                break;
                            }
                        }
                        if (!found_parent) continue; // Fail-closed: never globally activate an orphaned Depth-2 child!
                    }
                    const float z_ctx = (dot_n(rf.c_sep, xq_c, kCDim) - rf.c_mean) / v4_maxf(1e-4f, rf.c_std);
                    const float g_a = 1.0f / (1.0f + std::exp(-v4_clamp(2.2f * z_ctx, -12.0f, 12.0f)));
                    const float g_b = 1.0f - g_a;
                    const float ca = v4_clamp(parent_gate * g_a * dot_n(rf.v_a, xq_c, kCDim) * 0.55f, -0.7f, 0.7f);
                    const float cb = v4_clamp(parent_gate * g_b * dot_n(rf.v_b, xq_c, kCDim) * 0.55f, -0.7f, 0.7f);
                    if (std::fabs(ca) > 0.015f || std::fabs(cb) > 0.015f) {
                        any_rf = true;
                        tot_app += std::fabs(ca) + std::fabs(cb);
                        for (uint32_t d = 0; d < V4_DIM; ++d) {
                            d_bilin[d] += ca * rf.u_a_256[d] + cb * rf.u_b_256[d];
                        }
                    }
                }
                if (any_rf) atomic_c11_refl_pred_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            const float dn = norm_n(d_bilin, V4_DIM);
            if (dn > 0.02f) {
                const float inv_dn = 1.0f / dn;
                // C10 (I90): Calibrated tangential step magnitude (NO forced unit-norm 0.55f inflation on weak ops!)
                const float step_mag = v4_clamp(0.42f * dn, 0.0f, 0.55f);
                const float blend = v4_clamp(0.18f + 0.30f * v4_minf(1.0f, tot_app), 0.15f, 0.45f);
                float z_bil[V4_DIM]{};
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    z_bil[d] = z_head[d] + step_mag * (d_bilin[d] * inv_dn);
                }
                v4_normalize_safe(z_bil, z_bil, V4_DIM);
                // Keep OP 1 (ROUTINE) pure so MetaLawRouter can cleanly arbitrate between conservative ROUTINE
                // and acquired functional geometry in OP 2 (ASSOC) without corrupting the routine fallback!
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    out_ops[2][d] = (1.0f - blend) * out_ops[2][d] + blend * z_bil[d];
                }
                v4_normalize_safe(out_ops[2], out_ops[2], V4_DIM);
                atomic_bilin_pred_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
    } else {
        std::memcpy(out_ops[2], z_head, sizeof(float) * V4_DIM);
    }

    // OP 3 (RETRO): Reuse precomputed W_endo_256 * xq when available!
    float c256[V4_DIM]{};
    float ne = 0.0f;
    if (pre_y_endo && pre_ne >= 0.0f) {
        std::memcpy(c256, pre_y_endo, sizeof(c256));
        ne = pre_ne;
    } else if (!active_w || active_w[3] >= 0.04f || active_w[5] >= 0.04f) {
        ne = mat_vec(b.W_endo_256, xq, c256, V4_DIM, kCDim);
    }
    bool has_retro = false;
    if (ne > 0.12f) {
        normalize_n(c256, V4_DIM);
        const bool uc = (b.mu_count >= 2ULL);
        for (uint32_t i = 0; i < V4_DIM; ++i) out_ops[3][i] = uc ? (b.mu256[i] + 0.46f * c256[i]) : c256[i];
        v4_normalize_safe(out_ops[3], out_ops[3], V4_DIM);
        has_retro = true;
    } else {
        std::memcpy(out_ops[3], out_ops[2], sizeof(float) * V4_DIM);
    }
    // C09 (I76): Sparse Content-Addressed Durable Consolidation Bank Readout (breaks write-only silence museum!)
    if (cfg_.c09_func_geom && b.durable_count > 0u && (!active_w || active_w[3] >= 0.04f || active_w[5] >= 0.04f)) {
        int best_ds = -1;
        float best_dsim = 0.52f;
        for (uint32_t si = 0; si < b.durable_count && si < ContextBank::kMaxDurableTraces; ++si) {
            const auto& dt = b.durable_bank[si];
            if (!dt.active || dt.is_observed != 0u) continue;
            const float sim = dot_n(xq, dt.key, kCDim);
            if (sim > best_dsim) { best_dsim = sim; best_ds = static_cast<int>(si); }
        }
        if (best_ds >= 0) {
            float z_dur[V4_DIM]{};
            lift_to_256(b, b.durable_bank[best_ds].val, z_head, z_dur);
            const float gd = v4_clamp(0.28f + 0.32f * (best_dsim - 0.50f), 0.25f, 0.48f);
            if (has_retro) {
                for (uint32_t i = 0; i < V4_DIM; ++i) out_ops[3][i] = (1.0f - gd) * out_ops[3][i] + gd * z_dur[i];
            } else {
                std::memcpy(out_ops[3], z_dur, sizeof(z_dur));
                has_retro = true;
            }
            v4_normalize_safe(out_ops[3], out_ops[3], V4_DIM);
            atomic_durable_read_hits_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    float best_cw = 0.0f;
    const ConcernSlot* matched_c = nullptr;
    for (const auto& c : b.concerns) {
        const float sim = dot_n(xq, c.dir, kCDim);
        if (sim > 0.35f) {
            const float w = (sim - 0.28f) * c.sig;
            if (w > best_cw) { best_cw = w; matched_c = &c; }
        }
    }
    if (matched_c && matched_c->has_target && cfg_.mode != SigLawMode::SHAM_CMOD) {
        const float g = v4_clamp(0.45f + 0.50f * matched_c->sig, 0.40f, 0.92f);
        if (has_retro) {
            for (uint32_t i = 0; i < V4_DIM; ++i) out_ops[3][i] = (1.0f - g) * out_ops[3][i] + g * matched_c->z_target[i];
        } else {
            std::memcpy(out_ops[3], matched_c->z_target, sizeof(float) * V4_DIM);
        }
        v4_normalize_safe(out_ops[3], out_ops[3], V4_DIM);
    }

    // OP 4 (LATENT): Situational Latent-Cause posterior attractor (uses contiguous cached member_key!)
    float best_lw = 0.0f;
    float second_lw = 0.0f;
    const LatentCauseSlot* matched_lc = nullptr;
    const LatentCauseSlot* second_lc = nullptr;
    for (const auto& lc : b.causes) {
        float sim = dot_n(xq, lc.key, kCDim);
        for (uint32_t j = 0; j < lc.member_count; ++j) {
            if (lc.cached_mu_count > 0ULL) {
                sim = v4_maxf(sim, dot_n(xq, lc.member_key[j], kCDim));
            } else {
                float mk[kCDim]{};
                proj_c(b, lc.member_z[j], mk);
                sim = v4_maxf(sim, dot_n(xq, mk, kCDim));
            }
        }
        if (sim > 0.32f) {
            const float w = (sim - 0.25f) * (0.30f + lc.sig) * (1.0f + 0.25f * lc.log_pi);
            if (w > best_lw) {
                second_lw = best_lw;
                second_lc = matched_lc;
                best_lw = w;
                matched_lc = &lc;
            } else if (w > second_lw) {
                second_lw = w;
                second_lc = &lc;
            }
        }
    }
    if (matched_lc) {
        std::memcpy(out_ops[4], matched_lc->delta_full, sizeof(float) * V4_DIM);
    } else {
        std::memcpy(out_ops[4], out_ops[2], sizeof(float) * V4_DIM);
    }

    // OP 5 (EXPLORE): Non-averaging competing hypothesis! If a 2nd competing LatentCause has
    // meaningful posterior support, emit it directly instead of blurring two modes together.
    if (cfg_.enable_tension_dynamics && second_lc && second_lw >= 0.40f * best_lw) {
        std::memcpy(out_ops[5], second_lc->delta_full, sizeof(float) * V4_DIM);
    } else {
        float diff[V4_DIM]{};
        for (uint32_t i = 0; i < V4_DIM; ++i) diff[i] = out_ops[4][i] - out_ops[2][i];
        if (norm_n(diff, V4_DIM) > 0.05f) {
            for (uint32_t i = 0; i < V4_DIM; ++i) out_ops[5][i] = z_head[i] + 0.50f * diff[i];
            v4_normalize_safe(out_ops[5], out_ops[5], V4_DIM);
        } else {
            std::memcpy(out_ops[5], out_ops[3], sizeof(float) * V4_DIM);
        }
    }

    out_concern_bias = v4_clamp(v4_maxf(best_cw, best_lw) * 1.5f, 0.0f, 1.0f);
}

void SignificanceField::deposit_concern_locked(ContextBank& b,
                                               const float z_anchor[V4_DIM],
                                               const float dir[kCDim],
                                               float sig_boost,
                                               float cred_val,
                                               const float* z_target,
                                               bool is_secondary,
                                               uint64_t lifetime_ms,
                                               uint64_t release_seq,
                                               float tension_boost) {
    int best = -1;
    float best_sim = 0.55f;
    for (size_t i = 0; i < b.concerns.size(); ++i) {
        const float sim = dot_n(b.concerns[i].dir, dir, kCDim);
        if (sim > best_sim) { best_sim = sim; best = static_cast<int>(i); }
    }
    if (best >= 0) {
        ConcernSlot& c = b.concerns[static_cast<size_t>(best)];
        for (uint32_t i = 0; i < kCDim; ++i) c.dir[i] = 0.70f * c.dir[i] + 0.30f * dir[i];
        normalize_n(c.dir, kCDim);
        if (z_anchor) std::memcpy(c.z_anchor, z_anchor, sizeof(c.z_anchor));
        c.sig = v4_clamp(c.sig + sig_boost, 0.0f, 1.0f);
        c.cred = v4_clamp(0.50f * c.cred + 0.50f * cred_val, -1.0f, 1.0f);
        if (tension_boost > 0.0f) {
            c.tension = v4_clamp(c.tension + tension_boost, 0.0f, 1.0f);
            c.resolution *= 0.35f;
            c.revisit_count = 0u;
        }
        if (sig_boost > 0.25f) c.hab *= 0.25f;
        if (z_target) { std::memcpy(c.z_target, z_target, sizeof(c.z_target)); c.has_target = 1u; }
        c.is_secondary = is_secondary ? 1u : 0u;
        c.last_ms = lifetime_ms;
        c.last_decay_ms = lifetime_ms;
        if (release_seq > c.release_seq) c.release_seq = release_seq;
        return;
    }

    ConcernSlot nc{};
    std::memcpy(nc.dir, dir, sizeof(nc.dir));
    if (z_anchor) std::memcpy(nc.z_anchor, z_anchor, sizeof(nc.z_anchor));
    nc.sig = v4_clamp(sig_boost, 0.0f, 1.0f);
    nc.cred = v4_clamp(cred_val, -1.0f, 1.0f);
    nc.hab = is_secondary ? 0.25f : 0.0f;
    nc.tension = v4_clamp(tension_boost, 0.0f, 1.0f);
    nc.resolution = 0.0f;
    nc.revisit_count = 0u;
    if (z_target) { std::memcpy(nc.z_target, z_target, sizeof(nc.z_target)); nc.has_target = 1u; }
    nc.is_secondary = is_secondary ? 1u : 0u;
    nc.last_ms = lifetime_ms;
    nc.last_decay_ms = lifetime_ms;
    nc.release_seq = release_seq;

    if (b.concerns.size() < kMaxConcerns) {
        b.concerns.push_back(nc);
    } else {
        size_t vic = 0u;
        float low = 1e9f;
        for (size_t i = 0; i < b.concerns.size(); ++i) {
            const float eff = (b.concerns[i].sig + 0.5f * b.concerns[i].tension * (1.0f - b.concerns[i].resolution)) *
                              (1.0f - b.concerns[i].hab);
            if (eff < low) { low = eff; vic = i; }
        }
        b.concerns[vic] = nc;
    }
}

void SignificanceField::update_latent_causes_locked(ContextBank& b,
                                                    const float z_from[V4_DIM],
                                                    const float z_to[V4_DIM],
                                                    const float xf[kCDim],
                                                    const float xt[kCDim],
                                                    float surprise,
                                                    bool is_revision,
                                                    float revision_sign,
                                                    uint64_t lifetime_ms,
                                                    uint64_t release_seq) {
    int best_m = -1;
    float best_sim = 0.40f;
    for (size_t m = 0; m < b.causes.size(); ++m) {
        float s = v4_maxf(dot_n(b.causes[m].key, xf, kCDim), dot_n(b.causes[m].key, xt, kCDim));
        for (uint32_t j = 0; j < b.causes[m].member_count; ++j) {
            if (b.causes[m].cached_mu_count > 0ULL) {
                s = v4_maxf(s, dot_n(b.causes[m].member_key[j], xf, kCDim));
            } else {
                float mk[kCDim]{};
                proj_c(b, b.causes[m].member_z[j], mk);
                s = v4_maxf(s, dot_n(mk, xf, kCDim));
            }
        }
        if (s > best_sim) { best_sim = s; best_m = static_cast<int>(m); }
    }

    if (best_m >= 0) {
        LatentCauseSlot& lc = b.causes[static_cast<size_t>(best_m)];
        lc.log_pi = v4_minf(3.0f, lc.log_pi + (is_revision ? 1.2f : 0.25f));
        if (is_revision) {
            lc.cred = v4_clamp(revision_sign, -1.0f, 1.0f);
            lc.sig  = 0.90f;
            lc.hab  = 0.0f;
            std::memcpy(lc.delta, xt, sizeof(lc.delta));
            std::memcpy(lc.delta_full, z_to, sizeof(lc.delta_full));
        } else {
            if (surprise < 0.45f) lc.hab = v4_minf(0.95f, lc.hab + 0.25f);
            for (uint32_t i = 0; i < kCDim; ++i) lc.delta[i] = 0.60f * lc.delta[i] + 0.40f * xt[i];
            normalize_n(lc.delta, kCDim);
            for (uint32_t i = 0; i < V4_DIM; ++i) lc.delta_full[i] = 0.50f * lc.delta_full[i] + 0.50f * z_to[i];
            v4_normalize_safe(lc.delta_full, lc.delta_full, V4_DIM);
        }
        if (lc.member_count < kMaxMembers) {
            std::memcpy(lc.member_z[lc.member_count], z_from, sizeof(float) * V4_DIM);
            std::memcpy(lc.member_key[lc.member_count], xf, sizeof(float) * kCDim);
            lc.cached_mu_count = b.mu_count;
            lc.member_count += 1u;
        }
        lc.last_ms = lifetime_ms;
        lc.last_decay_ms = lifetime_ms;
        if (release_seq > lc.release_seq) lc.release_seq = release_seq;
        return;
    }

    LatentCauseSlot nc{};
    std::memcpy(nc.key, xt, sizeof(nc.key));
    std::memcpy(nc.delta, xt, sizeof(nc.delta));
    std::memcpy(nc.delta_full, z_to, sizeof(nc.delta_full));
    nc.log_pi = 0.5f;
    nc.cred = is_revision ? v4_clamp(revision_sign, -1.0f, 1.0f) : 0.2f;
    nc.sig = (is_revision || surprise > 0.75f) ? 0.80f : 0.15f;
    nc.hab = 0.0f;
    nc.last_ms = lifetime_ms;
    nc.last_decay_ms = lifetime_ms;
    nc.release_seq = release_seq;
    nc.member_count = 1u;
    nc.cached_mu_count = b.mu_count;
    std::memcpy(nc.member_z[0], z_from, sizeof(float) * V4_DIM);
    std::memcpy(nc.member_key[0], xf, sizeof(float) * kCDim);

    if (b.causes.size() < kMaxCauses) {
        b.causes.push_back(nc);
    } else {
        size_t vic = 0u;
        float low = 1e9f;
        for (size_t m = 0; m < b.causes.size(); ++m) {
            const float sc = b.causes[m].sig * (1.0f - b.causes[m].hab);
            if (sc < low) { low = sc; vic = m; }
        }
        b.causes[vic] = nc;
    }
}

void SignificanceField::eval_disposition_locked(const ContextBank& b,
                                                const float xq[kCDim],
                                                DispositionReadout& out,
                                                uint64_t now_ms) const {
    out = DispositionReadout{};
    out.eff_meta_temp = v4_maxf(cfg_.meta_temp, 0.1f);
    // Wave 4 (PI B2): Read-only analytical lazy decay of M_wide when now_ms > last_wide_decay_ms
    float m_wide_now[kSigDispDim]{};
    const float w_dec = (now_ms > 0ULL && b.last_wide_decay_ms > 0ULL && now_ms > b.last_wide_decay_ms)
                            ? std::exp(-static_cast<float>(now_ms - b.last_wide_decay_ms) * 0.001f / 30.0f)
                            : 1.0f;
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        m_wide_now[d] = b.M_wide[d] * w_dec;
        out.m_wide[d] = m_wide_now[d];
    }
    if (cfg_.disp_law == DispositionLaw::OFF) return;

    if (cfg_.disp_law == DispositionLaw::GLOBAL_ONLY) {
        out.valid = true;
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            out.m_local[d]  = m_wide_now[d];
            out.m_slow[d]   = m_wide_now[d];
            out.m_return[d] = m_wide_now[d];
        }
    } else if (!b.assemblies.empty()) {
        float weights[kSigMaxAssemblies]{};
        float wsum = 0.0f;
        float best_s = -1e9f;
        int best_k = -1;
        uint32_t overlap = 0u;
        const size_t K = std::min(b.assemblies.size(), kSigMaxAssemblies);
        for (size_t k = 0; k < K; ++k) {
            const float s = dot_n(xq, b.assemblies[k].proto, kCDim);
            if (s > best_s) { best_s = s; best_k = static_cast<int>(k); }
            if (s > 0.25f) {
                weights[k] = std::exp(4.0f * (s - 0.25f));
                wsum += weights[k];
                overlap += 1u;
            }
        }
        if (wsum <= 1e-6f && best_k >= 0 && best_s > 0.12f) {
            weights[static_cast<size_t>(best_k)] = 1.0f;
            wsum = 1.0f;
            overlap = 1u;
        }
        out.top_assembly = best_k;
        out.active_overlap = overlap;
        if (wsum > 1e-6f) {
            out.valid = true;
            for (size_t k = 0; k < K; ++k) {
                if (weights[k] <= 0.0f) continue;
                const float wk = weights[k] / wsum;
                const auto& a = b.assemblies[k];
                // Read-only lazy decay of fast/slow states (m_hist NEVER decays!)
                float df = 1.0f, ds = 1.0f;
                if (now_ms > 0ULL && a.last_decay_ms > 0ULL && now_ms > a.last_decay_ms) {
                    const float dt_s = static_cast<float>(now_ms - a.last_decay_ms) * 0.001f;
                    df = std::exp(-dt_s / 20.0f);
                    ds = std::exp(-dt_s / 600.0f);
                }
                for (uint32_t d = 0; d < kSigDispDim; ++d) {
                    if (cfg_.disp_law == DispositionLaw::RECEPTOR_ONLY) {
                        const float rv = std::tanh(a.rec_r[d] * m_wide_now[d]);
                        out.m_local[d]  += wk * rv;
                        out.m_slow[d]   += wk * rv;
                        out.m_return[d] += wk * rv;
                    } else {
                        const float mf = a.m_fast[d] * df;
                        const float ms = a.m_slow[d] * ds;
                        const float ret_d = cfg_.sever_coupling
                                                ? std::tanh(a.rec_r[d] * m_wide_now[d])
                                                : (a.m_ret[d] * df);
                        const float eff_d = v4_clamp(0.45f * mf + 0.55f * ms + 0.30f * ret_d,
                                                     -1.0f, 1.0f);
                        out.m_local[d]  += wk * eff_d;
                        out.m_slow[d]   += wk * ms;
                        out.m_hist[d]   += wk * (a.has_hist ? a.m_hist[d] : ms);
                        out.m_return[d] += wk * ret_d;
                    }
                }
            }
            if (cfg_.disp_law == DispositionLaw::SHAM_DISP) {
                uint64_t h = static_cast<uint64_t>(b.obs_writes * 2654435761ULL) ^
                             static_cast<uint64_t>(std::fabs(xq[0]) * 1e6f);
                for (uint32_t d = kSigDispDim - 1u; d > 0u; --d) {
                    uint32_t j = static_cast<uint32_t>(splitmix64_next(h) % (d + 1u));
                    std::swap(out.m_local[d], out.m_local[j]);
                }
                const float flip = ((splitmix64_next(h) & 1ULL) == 0ULL) ? 1.0f : -1.0f;
                for (uint32_t d = 0; d < kSigDispDim; ++d) out.m_local[d] *= flip;
            }
        }
    }

    double hd_sq = 0.0;
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        const double diff = static_cast<double>(out.m_slow[d]) - static_cast<double>(out.m_hist[d]);
        hd_sq += diff * diff;
    }
    out.hist_divergence = static_cast<float>(std::sqrt(hd_sq));
    out.eff_meta_temp = v4_clamp(
        v4_maxf(cfg_.meta_temp, 0.1f) * std::exp(0.45f * out.m_local[1] - 0.30f * out.m_local[0]),
        0.35f, 1.60f);
    out.priority_boost = v4_clamp(
        0.38f * v4_maxf(0.0f, out.m_local[1] - 0.35f * out.m_local[0] + 0.30f * out.m_local[3]),
        0.0f, 0.50f);
    out.inquiry_mult = v4_clamp(
        1.0f + 0.65f * out.m_local[1] - 0.45f * out.m_local[0] + 0.30f * out.m_local[3],
        0.35f, 1.85f);
}

void SignificanceField::update_assemblies_locked(ContextBank& b,
                                                 const float z_from[V4_DIM],
                                                 const float z_to[V4_DIM],
                                                 const float xf[kCDim],
                                                 const float xt[kCDim],
                                                 float surprise,
                                                 float pre_fam,
                                                 bool eff_rev,
                                                 float eff_sign,
                                                 uint64_t lifetime_ms,
                                                 uint64_t release_seq) {
    if (cfg_.disp_law == DispositionLaw::OFF || cfg_.freeze_disposition) return;
    (void)xt;

    // 1. Decay wider field M_wide and existing assembly fast/slow/hab states
    if (b.last_wide_decay_ms > 0ULL && lifetime_ms > b.last_wide_decay_ms) {
        const float dt_s = static_cast<float>(lifetime_ms - b.last_wide_decay_ms) * 0.001f;
        const float dec_w = std::exp(-dt_s / 30.0f);
        for (uint32_t d = 0; d < kSigDispDim; ++d) b.M_wide[d] *= dec_w;
    }
    b.last_wide_decay_ms = lifetime_ms;

    float prev_act[kSigMaxAssemblies]{};
    float prev_eff[kSigMaxAssemblies][kSigDispDim]{};
    const size_t K0 = std::min(b.assemblies.size(), kSigMaxAssemblies);
    for (size_t k = 0; k < K0; ++k) {
        auto& a = b.assemblies[k];
        if (a.last_decay_ms > 0ULL && lifetime_ms > a.last_decay_ms) {
            const float dt_s = static_cast<float>(lifetime_ms - a.last_decay_ms) * 0.001f;
            const float df = std::exp(-dt_s / 20.0f);
            const float ds = std::exp(-dt_s / 600.0f);
            const float da = std::exp(-dt_s / 15.0f);
            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                a.m_fast[d] *= df;
                a.m_slow[d] *= ds;
                a.m_ret[d]  *= df;
            }
            // Wave 4 (PI B2): expr_hab does NOT decay on wall-clock time; it recovers ONLY on native events!
            a.activity_ema *= da;
        }
        a.last_decay_ms = lifetime_ms;
        prev_act[k] = a.activity_ema;
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            prev_eff[k][d] = v4_clamp(0.45f * a.m_fast[d] + 0.55f * a.m_slow[d] + 0.30f * a.m_ret[d], -1.0f, 1.0f);
        }
    }

    // 2. Soft overlapping recruitment by radial prototype similarity (+ C09 Phi(x) functional coordinates!)
    float max_sim = -1.0f;
    float act_w[kSigMaxAssemblies]{};
    float act_sum = 0.0f;
    // C09 (I76): Compute acquired functional coordinates Phi(xf) in R^(2M) if bilinear operators have matured
    float phi_x[ContextBank::kMaxBilinOps * 2u]{};
    uint32_t n_phi_ops = 0u;
    float phi_x_norm = 0.0f;
    if (cfg_.c09_func_geom && b.bilin_op_count > 0u) {
        for (uint32_t m = 0; m < b.bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
            if (!b.bilin_ops[m].active || b.bilin_ops[m].is_observed != 0u) continue;
            const float pa = dot_n(b.bilin_ops[m].v_dom, xf, kCDim);
            const float pe = dot_n(b.bilin_ops[m].u_eff, xf, kCDim);
            phi_x[2u * n_phi_ops]      = pa;
            phi_x[2u * n_phi_ops + 1u] = pe;
            phi_x_norm += pa * pa + pe * pe;
            ++n_phi_ops;
        }
        phi_x_norm = std::sqrt(phi_x_norm);
    }
    const float alpha_phi = (n_phi_ops > 0u && phi_x_norm > 1e-4f)
        ? v4_clamp(0.32f * static_cast<float>(n_phi_ops) / 4.0f, 0.08f, 0.32f)
        : 0.0f;
    size_t best_raw_k = K0, best_eff_k = K0;
    float best_raw_s = -1e9f, best_eff_s = -1e9f;
    for (size_t k = 0; k < K0; ++k) {
        const float s_raw = dot_n(xf, b.assemblies[k].proto, kCDim);
        float s = s_raw;
        if (alpha_phi > 0.0f) {
            float pd = 0.0f, pn = 0.0f;
            uint32_t pi = 0u;
            for (uint32_t m = 0; m < b.bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                if (!b.bilin_ops[m].active || b.bilin_ops[m].is_observed != 0u) continue;
                const float ka = dot_n(b.bilin_ops[m].v_dom, b.assemblies[k].proto, kCDim);
                const float ke = dot_n(b.bilin_ops[m].u_eff, b.assemblies[k].proto, kCDim);
                pd += phi_x[2u * pi] * ka + phi_x[2u * pi + 1u] * ke;
                pn += ka * ka + ke * ke;
                ++pi;
            }
            pn = std::sqrt(pn);
            if (pn > 1e-4f) {
                const float s_phi = pd / (phi_x_norm * pn);
                s = (1.0f - alpha_phi) * s_raw + alpha_phi * s_phi;
            }
        }
        if (s_raw > best_raw_s) { best_raw_s = s_raw; best_raw_k = k; }
        if (s > best_eff_s) { best_eff_s = s; best_eff_k = k; }
        if (s > max_sim) max_sim = s;
        if (s > 0.32f) {
            act_w[k] = std::exp(4.0f * (s - 0.32f));
            act_sum += act_w[k];
        }
    }
    if (alpha_phi > 0.0f && K0 > 0u && (best_eff_k != best_raw_k || std::fabs(best_eff_s - best_raw_s) > 0.04f)) {
        stats_.c09_phi_recruits += 1ULL;
    }

    // Spawn a new assembly if the cue is distinct from existing radial prototypes
    if (max_sim < 0.48f) {
        AssemblySlot na{};
        std::memcpy(na.proto, xf, sizeof(na.proto));
        if (z_from) std::memcpy(na.z_anchor, z_from, sizeof(na.z_anchor));
        // Seed weakly heterogeneous receptors (Marder-style diversity, deterministic from prototype hash)
        uint64_t rh = static_cast<uint64_t>(b.assemblies.size() + 1u) * 0x9E3779B97F4A7C15ULL ^
                      static_cast<uint64_t>(std::fabs(xf[0]) * 1e6f);
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            const float rv = static_cast<float>(static_cast<int32_t>(splitmix64_next(rh) & 0xFFFFu) - 32768) / 32768.0f;
            na.rec_r[d] = 0.35f * rv;
        }
        na.last_ms = lifetime_ms;
        na.last_decay_ms = lifetime_ms;
        na.anchor_release_seq = release_seq;
        na.release_seq = release_seq;
        size_t slot_idx = b.assemblies.size();
        constexpr float kSlotTwoPi = 6.283185307f;
        if (b.assemblies.size() < kSigMaxAssemblies) {
            b.assemblies.push_back(na);
            b.asm_ids[slot_idx] = b.next_asm_id++;
            // Initialize per-slot Kuramoto phase state deterministically so late-added slots never sit at 0!
            b.asm_omega[slot_idx] = 0.11f + 0.13f * (static_cast<float>((slot_idx * 7u + 1u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
            b.asm_phase[slot_idx] = kSlotTwoPi * (static_cast<float>((b.asm_ids[slot_idx] * 13u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
            b.asm_fatigue[slot_idx] = 0.0f;
            b.asm_slot_init[slot_idx] = 1u;
        } else {
            size_t vic = 0u;
            float low = 1e9f;
            for (size_t k = 0; k < kSigMaxAssemblies; ++k) {
                const float score = b.assemblies[k].activity_ema + 0.5f * norm_n(b.assemblies[k].m_slow, kSigDispDim);
                if (score < low) { low = score; vic = k; }
            }
            // Wave 4 (PI B4) + C07 Closeout (PI B2): Cleanly excise victim's old weight, prev_act,
            // prev_eff, coupling, phase state, and any relational nodes referencing this slot!
            act_sum -= act_w[vic];
            act_w[vic] = 0.0f;
            prev_act[vic] = 0.0f;
            std::memset(prev_eff[vic], 0, sizeof(prev_eff[vic]));
            slot_idx = vic;
            b.assemblies[vic] = na;
            b.asm_ids[vic] = b.next_asm_id++;
            b.asm_omega[vic] = 0.11f + 0.13f * (static_cast<float>((vic * 7u + 1u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
            b.asm_phase[vic] = kSlotTwoPi * (static_cast<float>((b.asm_ids[vic] * 13u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
            b.asm_fatigue[vic] = 0.0f;
            b.asm_slot_init[vic] = 1u;
            // C08 Closeout Integrity: Reset evicted region's local subspace, WLC fatigue, and per-region metaregulation
            b.asm_subspaces[vic] = ContextBank::AsmSubspace{};
            b.asm_wlc_fatigue[vic] = 0.0f;
            std::memset(b.asm_theta_reg[vic], 0, sizeof(b.asm_theta_reg[vic]));
            std::memset(b.asm_m_endo[vic], 0, sizeof(b.asm_m_endo[vic]));
            b.asm_lp_base[vic] = 0.0f;
            b.asm_resting[vic] = 0u;
            b.asm_reg_init[vic] = 0u;
            b.asm_wake_cooldown[vic] = 0u;
            for (size_t j = 0; j < kSigMaxAssemblies; ++j) {
                b.C_couple[vic * kSigMaxAssemblies + j] = 0.0f;
                b.C_couple[j * kSigMaxAssemblies + vic] = 0.0f;
            }
            // Invalidate dependent relational nodes & clear their bits from all surviving g2_mask entries
            for (uint32_t r = 0; r < b.rel_node_count; ++r) {
                auto& rn = b.rel_nodes[r];
                if (rn.active && (rn.src_a == vic || rn.src_b == vic)) {
                    std::memset(rn.proto_delta, 0, sizeof(rn.proto_delta));
                    rn.src_id_a = 0ULL;
                    rn.src_id_b = 0ULL;
                    rn.active = 0u;
                    rn.g2_mask = 0u;
                    const uint32_t clear_bit = ~(1u << r);
                    for (uint32_t q = 0; q < b.rel_node_count; ++q) {
                        b.rel_nodes[q].g2_mask &= clear_bit;
                    }
                }
            }
        }
        act_w[slot_idx] = 1.0f;
        act_sum += 1.0f;
    }

    const size_t K = std::min(b.assemblies.size(), kSigMaxAssemblies);
    if (act_sum <= 1e-6f) return;

    // 3. Update recruited assemblies: local 4D functional drive, macro->micro return, m_hist preservation, C_couple
    float emit_wide[kSigDispDim]{};
    for (size_t k = 0; k < K; ++k) {
        if (act_w[k] <= 0.0f) continue;
        const float ak = act_w[k] / act_sum;
        auto& a = b.assemblies[k];

        // Gentle radial prototype drift toward cue
        for (uint32_t i = 0; i < kCDim; ++i) a.proto[i] = (1.0f - 0.12f * ak) * a.proto[i] + (0.12f * ak) * xf[i];
        normalize_n(a.proto, kCDim);
        if (z_to && ak > 0.45f) {
            std::memcpy(a.z_anchor, z_to, sizeof(a.z_anchor));
            a.anchor_release_seq = release_seq; // Wave 4 (PI B3): exact anchor origin!
            a.has_endo_synth = 0u;              // new direct observation supersedes old silence synthesis
        }

        // 4D unnamed functional drive u[0..3] — self-calibrated against bank baseline ema_meta_err!
        //   u[0]: Eldar predictability momentum (positive when calmer/more predictable than baseline, negative when erratic)
        //   u[1]: Volatility / epistemic tension (high on surprising familiar breaks or contradictions; cools on calm predictability)
        //   u[2]: Grounded familiarity / comfort
        //   u[3]: Macro->micro + sparse cross-assembly reciprocal return
        const float base_err = v4_clamp(0.50f * b.ema_meta_err + 0.50f * a.pred_err_ema, 0.25f, 0.90f);
        const float err_delta = base_err - surprise; // >0 = calmer/more predictable than baseline; <0 = erratic!
        const float mom_raw = 2.20f * err_delta + (eff_rev ? 0.55f * eff_sign : 0.0f);
        const float u0 = v4_clamp(mom_raw, -1.0f, 1.0f);
        const float vol_raw = (eff_rev && eff_sign <= 0.0f ? 0.85f : 0.0f) +
                              2.00f * v4_maxf(0.0f, -err_delta) * (0.45f + 0.55f * pre_fam) -
                              1.40f * v4_maxf(0.0f, err_delta);
        const float u1 = v4_clamp(vol_raw, -0.70f, 1.0f);
        const float u2 = v4_clamp((0.35f + 0.65f * pre_fam) * (err_delta >= 0.0f ? 0.90f : 0.15f), 0.0f, 1.0f);

        // Compute macro->micro + sparse cross-assembly return modulation
        float cross_ret[kSigDispDim]{};
        if (cfg_.disp_law == DispositionLaw::MULTISCALE_FULL && !cfg_.sever_coupling) {
            for (size_t j = 0; j < K0; ++j) {
                if (j == k || prev_act[j] < 0.05f) continue;
                const float ckj = b.C_couple[k * kSigMaxAssemblies + j];
                if (std::fabs(ckj) < 0.03f) continue;
                for (uint32_t d = 0; d < kSigDispDim; ++d) {
                    cross_ret[d] += ckj * prev_act[j] * prev_eff[j][d];
                }
            }
        }
        const float cross_norm = norm_n(cross_ret, kSigDispDim);
        if (cross_norm > 0.06f) stats_.reciprocal_cascades += 1ULL;
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            a.m_ret[d] = std::tanh(a.rec_r[d] * b.M_wide[d] + 0.55f * cross_ret[d]);
        }
        const float u3 = v4_clamp(0.50f * (a.m_ret[1] - a.m_ret[0]) + 0.50f * cross_norm, -1.0f, 1.0f);
        const float u[kSigDispDim] = {u0, u1, u2, u3};

        const float af = v4_clamp(0.45f * ak, 0.05f, 0.55f);
        const float as = v4_clamp(0.24f * ak, 0.04f, 0.32f);
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            a.m_fast[d] = v4_clamp((1.0f - af) * a.m_fast[d] + af * u[d], -1.0f, 1.0f);
            a.m_slow[d] = v4_clamp((1.0f - as) * a.m_slow[d] + as * u[d], -1.0f, 1.0f);
            // Adapt receptor weights r_k online from correlation of M_wide with local predictability momentum
            a.rec_r[d] = v4_clamp(0.995f * a.rec_r[d] + 0.10f * ak * u0 * b.M_wide[d], -1.0f, 1.0f);
        }
        a.pred_err_ema = 0.80f * a.pred_err_ema + 0.20f * v4_clamp(surprise, 0.0f, 1.5f);
        a.activity_ema = v4_clamp(0.65f * a.activity_ema + 0.35f * ak, 0.0f, 1.0f);
        // Event-driven efference-copy recovery: new experience on this assembly restores expressive readiness!
        a.expr_hab *= (1.0f - 0.65f * ak);
        a.exposure_count += 1u;
        a.last_ms = lifetime_ms;
        if (release_seq > a.release_seq) a.release_seq = release_seq;

        // Preserve earliest strong acquired disposition in m_hist (NEVER overwritten on later revision!)
        if (!a.has_hist && a.exposure_count >= 3u && norm_n(a.m_slow, kSigDispDim) >= 0.18f) {
            std::memcpy(a.m_hist, a.m_slow, sizeof(a.m_hist));
            a.has_hist = 1u;
        }

        // Compact micro->macro emission into wider collective field
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            const float eff_d = v4_clamp(0.45f * a.m_fast[d] + 0.55f * a.m_slow[d] + 0.30f * a.m_ret[d], -1.0f, 1.0f);
            emit_wide[d] += ak * eff_d;
        }

        // Sparse lagged Hebbian cross-assembly coupling C[k <- j]
        if (cfg_.disp_law == DispositionLaw::MULTISCALE_FULL && !cfg_.sever_coupling && ak >= 0.15f) {
            for (size_t j = 0; j < K0; ++j) {
                if (j == k) continue;
                float& ckj = b.C_couple[k * kSigMaxAssemblies + j];
                ckj *= 0.992f;
                if (prev_act[j] >= 0.06f) {
                    ckj = v4_clamp(ckj + 0.22f * ak * prev_act[j], -0.85f, 0.85f);
                }
                if (std::fabs(ckj) < 0.02f) ckj = 0.0f;
            }
        }
    }

    // Update wider collective field M_wide
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        b.M_wide[d] = v4_clamp(0.84f * b.M_wide[d] + 0.16f * emit_wide[d], -1.0f, 1.0f);
    }
}

// Wave 4 (Valentyn's Endogenous Silence Cascade):
// Revisiting an old experience during genuine silence (ZERO new external input!)
// perturbs recruited assembly modulation, emits into M_wide & sparse C_couple, evokes
// receptive partner assemblies, receives reciprocal return influence back onto the
// original assembly, bridges W_endo_256, and synthesizes a non-copied payload z_endo_synth!
void SignificanceField::endo_update_assemblies_locked(ContextBank& b,
                                                      const float z_revived[V4_DIM],
                                                      const float xr[kCDim],
                                                      float con_sig,
                                                      float open_tension,
                                                      uint64_t lifetime_ms,
                                                      uint64_t seq_watermark) {
    if (cfg_.disp_law == DispositionLaw::OFF || cfg_.freeze_disposition || b.assemblies.empty()) return;

    // 1. Advance M_wide and assembly clocks cleanly (NEVER decaying expr_hab on wall clock!)
    if (b.last_wide_decay_ms > 0ULL && lifetime_ms > b.last_wide_decay_ms) {
        const float dt_s = static_cast<float>(lifetime_ms - b.last_wide_decay_ms) * 0.001f;
        const float dec_w = std::exp(-dt_s / 30.0f);
        for (uint32_t d = 0; d < kSigDispDim; ++d) b.M_wide[d] *= dec_w;
    }
    b.last_wide_decay_ms = lifetime_ms;

    const size_t K = std::min(b.assemblies.size(), kSigMaxAssemblies);
    for (size_t k = 0; k < K; ++k) {
        auto& a = b.assemblies[k];
        if (a.last_decay_ms > 0ULL && lifetime_ms > a.last_decay_ms) {
            const float dt_s = static_cast<float>(lifetime_ms - a.last_decay_ms) * 0.001f;
            const float df = std::exp(-dt_s / 20.0f);
            const float ds = std::exp(-dt_s / 600.0f);
            const float da = std::exp(-dt_s / 15.0f);
            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                a.m_fast[d] *= df;
                a.m_slow[d] *= ds;
                a.m_ret[d]  *= df;
            }
            a.activity_ema *= da;
        }
        a.last_decay_ms = lifetime_ms;
    }

    // 2. Recruit overlapping assemblies matching the silence-revived memory xr
    float act_w[kSigMaxAssemblies]{};
    float act_sum = 0.0f;
    int top_k = -1;
    float top_s = -1e9f;
    for (size_t k = 0; k < K; ++k) {
        const float s = dot_n(xr, b.assemblies[k].proto, kCDim);
        if (s > top_s) { top_s = s; top_k = static_cast<int>(k); }
        if (s > 0.25f) {
            act_w[k] = std::exp(4.0f * (s - 0.25f));
            act_sum += act_w[k];
        }
    }
    if (act_sum <= 1e-6f && top_k >= 0 && top_s > 0.12f) {
        act_w[static_cast<size_t>(top_k)] = 1.0f;
        act_sum = 1.0f;
    }
    if (act_sum <= 1e-6f) return;

    // 3. Coupled Multi-Assembly Dynamical Field Relaxation (T=5 steps, ZERO hardcoded reinterpretation rule!):
    // An active silence revival excites overlapping assemblies, propagates across BOTH learned C_couple
    // and semantic prototype affinity S_jk, relaxes the 4D disposition manifold via coupled self-anchored
    // equilibrium dynamics, durably consolidates coherent cross-assembly shifts into m_slow (NEVER modifying
    // write-once m_hist!), forms transitive C_couple & W_endo_256 associations, and produces an emergent
    // coalition-weighted non-copied expressive payload z_endo_synth.
    constexpr int kRelaxSteps = 5;
    float a_cur[kSigMaxAssemblies]{};
    float h_cur[kSigMaxAssemblies][kSigDispDim]{};
    float h_init[kSigMaxAssemblies][kSigDispDim]{};
    float w_self[kSigMaxAssemblies]{};
    float W_eff[kSigMaxAssemblies * kSigMaxAssemblies]{};
    float m_wide_cur[kSigDispDim]{};
    std::memcpy(m_wide_cur, b.M_wide, sizeof(m_wide_cur));

    const bool allow_cross = (cfg_.disp_law == DispositionLaw::MULTISCALE_FULL && !cfg_.sever_coupling);

    for (size_t k = 0; k < K; ++k) {
        const auto& a = b.assemblies[k];
        a_cur[k] = (act_w[k] > 0.0f) ? (act_w[k] / act_sum) : 0.0f;
        w_self[k] = 0.28f + 0.52f * v4_clamp(static_cast<float>(a.exposure_count) / 8.0f, 0.0f, 1.0f);
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            h_cur[k][d] = v4_clamp(0.45f * a.m_fast[d] + 0.55f * a.m_slow[d] + 0.25f * a.m_ret[d], -1.0f, 1.0f);
            h_init[k][d] = h_cur[k][d];
        }
        // Light initial spark from the revived unresolved tension on directly matched assemblies
        if (a_cur[k] > 0.0f) {
            h_cur[k][0] = v4_clamp(h_cur[k][0] - 0.12f * a_cur[k] * open_tension, -1.0f, 1.0f);
            h_cur[k][1] = v4_clamp(h_cur[k][1] + 0.15f * a_cur[k] * (0.40f * con_sig + 0.60f * open_tension), -1.0f, 1.0f);
        }
        if (allow_cross) {
            for (size_t j = 0; j < K; ++j) {
                if (j == k) continue;
                const float ckj = b.C_couple[k * kSigMaxAssemblies + j];
                const float sim_kj = v4_maxf(0.0f, dot_n(a.proto, b.assemblies[j].proto, kCDim) - 0.28f);
                W_eff[k * kSigMaxAssemblies + j] = ckj + 0.75f * sim_kj;
            }
        }
    }

    float last_pull[kSigMaxAssemblies][kSigDispDim]{};
    float last_pull_w[kSigMaxAssemblies]{};
    for (int step = 0; step < kRelaxSteps; ++step) {
        // 3a. Update wider collective field M_wide from active coalition
        float emit_wide[kSigDispDim]{};
        for (size_t k = 0; k < K; ++k) {
            if (a_cur[k] <= 1e-4f) continue;
            for (uint32_t d = 0; d < kSigDispDim; ++d) emit_wide[d] += a_cur[k] * h_cur[k][d];
        }
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            m_wide_cur[d] = v4_clamp(0.85f * m_wide_cur[d] + 0.15f * emit_wide[d], -1.0f, 1.0f);
        }

        // 3b. Multi-hop activity propagation with lateral normalization
        float a_next[kSigMaxAssemblies]{};
        float a_next_sum = 0.0f;
        for (size_t j = 0; j < K; ++j) {
            float drive_j = 0.0f;
            if (allow_cross) {
                for (size_t k = 0; k < K; ++k) {
                    if (k == j || a_cur[k] <= 1e-4f) continue;
                    const float wjk = W_eff[j * kSigMaxAssemblies + k];
                    if (wjk > 0.01f) drive_j += wjk * a_cur[k];
                }
                float wide_res = 0.0f;
                for (uint32_t d = 0; d < kSigDispDim; ++d) wide_res += b.assemblies[j].rec_r[d] * m_wide_cur[d];
                drive_j += 0.20f * v4_maxf(0.0f, wide_res);
            }
            const float raw = 0.58f * a_cur[j] + 0.42f * std::tanh(v4_maxf(0.0f, 2.20f * drive_j));
            if (raw > 0.08f) {
                a_next[j] = raw;
                a_next_sum += raw;
            }
        }
        if (a_next_sum > 1e-6f) {
            for (size_t j = 0; j < K; ++j) a_cur[j] = a_next[j] / a_next_sum;
        }

        // 3c. Coupled disposition settling (self-anchored + reciprocal coalition pull + wide receptor)
        float h_next[kSigMaxAssemblies][kSigDispDim]{};
        for (size_t k = 0; k < K; ++k) {
            std::memcpy(h_next[k], h_cur[k], sizeof(h_next[k]));
            last_pull_w[k] = 0.0f;
            for (uint32_t d = 0; d < kSigDispDim; ++d) last_pull[k][d] = 0.0f;
            if (a_cur[k] <= 0.04f) continue;

            float pull[kSigDispDim]{};
            float pw = 0.0f;
            if (allow_cross) {
                for (size_t j = 0; j < K; ++j) {
                    if (j == k || a_cur[j] <= 0.04f) continue;
                    const float wkj = W_eff[k * kSigMaxAssemblies + j];
                    if (std::fabs(wkj) < 0.01f) continue;
                    const float wt = wkj * a_cur[j];
                    pw += std::fabs(wt);
                    for (uint32_t d = 0; d < kSigDispDim; ++d) pull[d] += wt * h_cur[j][d];
                }
            }
            last_pull_w[k] = pw;
            std::memcpy(last_pull[k], pull, sizeof(pull));

            const auto& ak = b.assemblies[k];
            const float denom = w_self[k] + 1.35f * pw + 0.25f;
            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                const float num = w_self[k] * ak.m_slow[d] + 1.35f * pull[d] + 0.25f * ak.rec_r[d] * m_wide_cur[d];
                const float h_eq = std::tanh(num / denom);
                h_next[k][d] = v4_clamp(0.55f * h_cur[k][d] + 0.45f * h_eq, -1.0f, 1.0f);
            }
        }
        std::memcpy(h_cur, h_next, sizeof(h_cur));
    }

    // Commit settled M_wide
    std::memcpy(b.M_wide, m_wide_cur, sizeof(b.M_wide));

    // 4. Post-Settling Durable Consolidation (m_hist NEVER modified!), Transitive Discovery & Coalition Payload
    int best_partner = -1;
    float best_partner_score = 0.06f;
    uint32_t n_coalition = 0u;
    float delta_norm[kSigMaxAssemblies]{};

    for (size_t k = 0; k < K; ++k) {
        if (a_cur[k] <= 0.05f) continue;
        ++n_coalition;
        auto& ak = b.assemblies[k];
        float d2 = 0.0f;
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            const float dd = h_cur[k][d] - h_init[k][d];
            d2 += dd * dd;
        }
        delta_norm[k] = std::sqrt(d2);

        const float pw = last_pull_w[k];
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            const float ret_d = std::tanh(last_pull[k][d] + 0.35f * ak.rec_r[d] * b.M_wide[d]);
            ak.m_ret[d] = v4_clamp(0.45f * ak.m_ret[d] + 0.55f * ret_d, -1.0f, 1.0f);
            ak.m_fast[d] = v4_clamp(0.40f * ak.m_fast[d] + 0.60f * h_cur[k][d], -1.0f, 1.0f);
        }
        // Durable m_slow consolidation ONLY when genuine cross-assembly reciprocal pull occurred!
        // Note: ak.m_hist is write-once immutable and is NEVER overwritten here!
        if (allow_cross && pw > 0.05f) {
            const float cons_rate = v4_clamp(0.35f * a_cur[k] * v4_clamp(pw, 0.0f, 1.0f), 0.0f, 0.32f);
            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                ak.m_slow[d] = v4_clamp((1.0f - cons_rate) * ak.m_slow[d] + cons_rate * h_cur[k][d], -1.0f, 1.0f);
            }
            if (static_cast<int>(k) != top_k && a_cur[k] > 0.08f) {
                stats_.endo_silence_cascades += 1ULL;
                const float pscore = a_cur[k] * (0.50f + delta_norm[k] + pw);
                if (pscore > best_partner_score) {
                    best_partner_score = pscore;
                    best_partner = static_cast<int>(k);
                }
            }
        }
        ak.activity_ema = v4_clamp(ak.activity_ema + 0.35f * a_cur[k], 0.0f, 1.0f);
        // Native silence cascade is a genuine internal event -> recovers expressive readiness
        ak.expr_hab *= (1.0f - 0.45f * a_cur[k]);
        ak.last_ms = lifetime_ms;
        if (seq_watermark > ak.release_seq) ak.release_seq = seq_watermark;
    }

    // 5. Emergent Transitive Association Discovery (new C_couple edges + W_endo_256 bridge) & Coalition Payload
    if (allow_cross && top_k >= 0 && n_coalition >= 2u && best_partner >= 0) {
        // Hebbian co-activity plasticity during silence forms NEW transitive C_couple edges!
        for (size_t k = 0; k < K; ++k) {
            if (a_cur[k] <= 0.08f) continue;
            for (size_t j = 0; j < K; ++j) {
                if (j == k || a_cur[j] <= 0.08f) continue;
                float& ckj = b.C_couple[k * kSigMaxAssemblies + j];
                ckj = v4_clamp(ckj + 0.18f * a_cur[k] * a_cur[j], -0.85f, 0.85f);
            }
        }
        auto& ak = b.assemblies[static_cast<size_t>(top_k)];
        const auto& aj = b.assemblies[static_cast<size_t>(best_partner)];
        // Bridge W_endo_256 from revived cue -> newly recruited partner anchor
        if (z_revived) {
            float zp_c256[V4_DIM]{};
            center_256(b, aj.z_anchor, zp_c256);
            gated_delta_write(b.W_endo_256, xr, zp_c256, V4_DIM, kCDim, cfg_.alpha_endo,
                              v4_clamp(0.40f * best_partner_score, 0.05f, 0.45f));
            cap_frob(b.W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
        }
        // Emergent coalition-attractor payload weighted by settled activity * (0.30 + ||Delta_j||)
        float z_coal[V4_DIM]{};
        float w_sum = 0.0f;
        for (size_t j = 0; j < K; ++j) {
            if (a_cur[j] <= 0.06f) continue;
            const float wj = a_cur[j] * (0.30f + delta_norm[j]);
            w_sum += wj;
            for (uint32_t i = 0; i < V4_DIM; ++i) z_coal[i] += wj * b.assemblies[j].z_anchor[i];
        }
        if (w_sum > 1e-6f) {
            v4_normalize_safe(z_coal, ak.z_endo_synth, V4_DIM);
            ak.has_endo_synth = 1u;
            ak.endo_partner_id = best_partner;
            ak.endo_partner_seq = aj.anchor_release_seq;
        }
    }
}

bool SignificanceField::inspect_bank_assemblies(uint32_t time_domain_id,
                                                uint8_t scope_kind,
                                                BankAssemblyDiag& out) const {
    out = BankAssemblyDiag{};
    std::shared_lock<std::shared_mutex> lk(mu_);
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* b = find_bank_locked(sb, time_domain_id);
    if (!b) return false;
    const size_t K = std::min(b->assemblies.size(), kSigMaxAssemblies);
    out.n_assemblies = static_cast<uint32_t>(K);
    for (size_t k = 0; k < K; ++k) {
        const auto& a = b->assemblies[k];
        auto& dst = out.slots[k];
        dst.exposure_count = a.exposure_count;
        dst.has_hist = a.has_hist;
        dst.has_endo_synth = a.has_endo_synth;
        dst.endo_partner_id = a.endo_partner_id;
        dst.anchor_release_seq = a.anchor_release_seq;
        std::memcpy(dst.m_slow, a.m_slow, sizeof(dst.m_slow));
        std::memcpy(dst.m_hist, a.m_hist, sizeof(dst.m_hist));
        for (size_t j = 0; j < K; ++j) {
            if (j == k) continue;
            const float c = std::fabs(b->C_couple[k * kSigMaxAssemblies + j]);
            if (c >= 0.02f) {
                out.n_nonzero_couplings += 1u;
                out.sum_abs_coupling += c;
            }
        }
    }
    return true;
}

void SignificanceField::refresh_stats_locked() {
    bank_version_.fetch_add(1ULL, std::memory_order_release);
    double s_rev = 0.0, s_endo = 0.0, sig_sum = 0.0, ten_sum = 0.0;
    double eta_sum = 0.0, hab_sum = 0.0;
    uint32_t n_con = 0u, n_cau = 0u, n_deep = 0u, n_ten = 0u;
    float mw_sum[kSigMetaOps]{};
    uint32_t mw_cnt = 0u;
    for (const auto& b : banks_) {
        const double fr = static_cast<double>(frob_norm(b.W_rev, kCDim * kCDim));
        const double fe = static_cast<double>(frob_norm(b.W_endo_256, V4_DIM * kCDim));
        s_rev += fr * fr;
        s_endo += fe * fe;
        n_deep += static_cast<uint32_t>(b.deep_cues.size());
        for (const auto& c : b.concerns) {
            const float eff = c.sig * (1.0f - c.hab);
            if (eff >= cfg_.priority_threshold) { n_con += 1u; sig_sum += static_cast<double>(eff); }
            const float open_t = c.tension * (1.0f - c.resolution) * (1.0f - c.hab);
            if (open_t >= 0.05f) { n_ten += 1u; ten_sum += static_cast<double>(open_t); }
        }
        for (const auto& lc : b.causes) {
            if (lc.sig * (1.0f - lc.hab) >= cfg_.priority_threshold) n_cau += 1u;
        }
        if (b.obs_writes > 0ULL) {
            for (uint32_t l = 0; l < kSigMetaOps; ++l) mw_sum[l] += b.last_meta_w[l];
            eta_sum += static_cast<double>(b.last_eta_scale);
            hab_sum += static_cast<double>(b.last_hab_scale);
            mw_cnt += 1u;
        }
    }
    stats_.w_rev_frob = static_cast<float>(std::sqrt(s_rev));
    stats_.w_endo_frob = static_cast<float>(std::sqrt(s_endo));
    stats_.active_concerns = n_con;
    stats_.active_causes = n_cau;
    stats_.deep_reservoir_size = n_deep;
    stats_.mean_active_sig = (n_con > 0u) ? static_cast<float>(sig_sum / static_cast<double>(n_con)) : 0.0f;
    stats_.mean_open_tension = (n_ten > 0u) ? static_cast<float>(ten_sum / static_cast<double>(n_ten)) : 0.0f;
    if (mw_cnt > 0u) {
        for (uint32_t l = 0; l < kSigMetaOps; ++l) stats_.meta_law_w[l] = mw_sum[l] / static_cast<float>(mw_cnt);
        stats_.meta_eta_scale = static_cast<float>(eta_sum / static_cast<double>(mw_cnt));
        stats_.meta_hab_scale = static_cast<float>(hab_sum / static_cast<double>(mw_cnt));
    }
    // C06: Aggregate assembly & disposition statistics
    uint32_t n_asm = 0u, n_hist = 0u, n_cpl = 0u;
    double hd_sum = 0.0, cpl_sum = 0.0;
    float wide_sum[kSigDispDim]{};
    uint32_t wide_cnt = 0u;
    for (const auto& b : banks_) {
        n_asm += static_cast<uint32_t>(b.assemblies.size());
        if (b.obs_writes > 0ULL) {
            for (uint32_t d = 0; d < kSigDispDim; ++d) wide_sum[d] += b.M_wide[d];
            wide_cnt += 1u;
        }
        for (const auto& a : b.assemblies) {
            if (a.has_hist) {
                double sq = 0.0;
                for (uint32_t d = 0; d < kSigDispDim; ++d) {
                    const double df = static_cast<double>(a.m_slow[d]) - static_cast<double>(a.m_hist[d]);
                    sq += df * df;
                }
                hd_sum += std::sqrt(sq);
                n_hist += 1u;
            }
        }
        for (size_t i = 0; i < kSigMaxAssemblies * kSigMaxAssemblies; ++i) {
            const float av = std::fabs(b.C_couple[i]);
            if (av >= 0.03f) { cpl_sum += static_cast<double>(av); n_cpl += 1u; }
        }
    }
    stats_.active_assemblies = n_asm;
    stats_.mean_hist_divergence = (n_hist > 0u) ? static_cast<float>(hd_sum / static_cast<double>(n_hist)) : 0.0f;
    stats_.mean_coupling_strength = (n_cpl > 0u) ? static_cast<float>(cpl_sum / static_cast<double>(n_cpl)) : 0.0f;
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        stats_.wide_disp[d] = (wide_cnt > 0u) ? (wide_sum[d] / static_cast<float>(wide_cnt)) : 0.0f;
    }
    // C07 + C08: Aggregate sustained-interest & operator-proposal statistics
    uint64_t cb = 0, cw = 0, crs = 0, cfl = 0, cse = 0, cdi = 0, cew = 0;
    uint64_t chp = 0, chw = 0;
    for (const auto& b : banks_) {
        const auto& rs = b.recon.stats();
        cb += rs.births; cw += rs.wakes; crs += rs.recon_sweeps;
        cfl += rs.stance_flips; cse += rs.settled_count; cdi += rs.disengaged_count;
        cew += rs.endo_coll_wakes;
        chp += rs.op_hyp_proposals; chw += rs.op_hyp_wins;
    }
    stats_.c07_births = cb; stats_.c07_wakes = cw; stats_.c07_recon_sweeps = crs;
    stats_.c07_stance_flips = cfl; stats_.c07_settled = cse; stats_.c07_disengaged = cdi;
    stats_.c07_endo_coll_wakes = cew;
    stats_.c08_op_hyp_proposals = chp; stats_.c08_op_hyp_wins = chw;
    // C08 Wave 5 (I69): Export latest 4D reciprocal modulation & active regime from primary bank
    if (!banks_.empty()) {
        const auto& b0 = banks_[0];
        // C08 Wave 5 (I69) + C10 (I103): Export mean active-region 4D modulation under c09_func_geom
        // (falls back to bank-global b0.m_endo when regions are uninitialized)
        float m_sum[4]{0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t m_cnt = 0u;
        if (cfg_.c09_func_geom) {
            const size_t nK0 = std::min<size_t>(b0.assemblies.size(), kSigMaxAssemblies);
            for (size_t k = 0; k < nK0; ++k) {
                if (!b0.asm_reg_init[k]) continue;
                for (int d = 0; d < 4; ++d) m_sum[d] += b0.asm_m_endo[k][d];
                ++m_cnt;
            }
        }
        stats_.c08_mod_ten = (m_cnt > 0u) ? (m_sum[0] / static_cast<float>(m_cnt)) : b0.m_endo[0];
        stats_.c08_mod_lp  = (m_cnt > 0u) ? (m_sum[1] / static_cast<float>(m_cnt)) : b0.m_endo[1];
        stats_.c08_mod_sat = (m_cnt > 0u) ? (m_sum[2] / static_cast<float>(m_cnt)) : b0.m_endo[2];
        stats_.c08_mod_ap  = (m_cnt > 0u) ? (m_sum[3] / static_cast<float>(m_cnt)) : b0.m_endo[3];
        uint32_t best_r = 0u;
        for (uint32_t r = 1u; r < 4u; ++r) if (b0.w_reg[r] > b0.w_reg[best_r]) best_r = r;
        stats_.c08_active_regime = best_r;
        // C08 Wave 9 (I71): Export nominal learned metaregulatory preference of plastic theta_reg[3x4]
        const float m_nom[4] = {0.50f, 0.30f, 0.30f, 0.50f};
        float plg[3]{}, pml = -1e9f;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) plg[r] += b0.theta_reg[r][c] * m_nom[c];
            pml = v4_maxf(pml, plg[r]);
        }
        float pes = 0.0f, pw[3]{};
        for (int r = 0; r < 3; ++r) { pw[r] = std::exp(plg[r] - pml); pes += pw[r]; }
        stats_.c08_reg_pref_0 = pw[0] / v4_maxf(1e-8f, pes);
        stats_.c08_reg_pref_1 = pw[1] / v4_maxf(1e-8f, pes);
        stats_.c08_reg_pref_2 = pw[2] / v4_maxf(1e-8f, pes);
        // C08 Wave 12 (V4SF v11, I74 + I75): Durable consolidation count, asynchronous rest & per-region law divergence
        uint32_t tot_dur = 0u, tot_rst = 0u;
        for (const auto& bk : banks_) {
            tot_dur += bk.durable_count;
            const size_t nK = std::min<size_t>(bk.assemblies.size(), kSigMaxAssemblies);
            for (size_t k = 0; k < nK; ++k) if (bk.asm_reg_init[k] && bk.asm_resting[k]) ++tot_rst;
        }
        stats_.c08_durable_slots = tot_dur;
        stats_.c08_regions_resting = tot_rst;
        // Mean pairwise TV divergence across independently evolved per-region asm_theta_reg[k] in primary bank
        const size_t nK0 = std::min<size_t>(b0.assemblies.size(), kSigMaxAssemblies);
        float rpw[kSigMaxAssemblies][3]{};
        size_t init_ids[kSigMaxAssemblies]{};
        size_t n_init = 0u;
        for (size_t k = 0; k < nK0; ++k) {
            if (!b0.asm_reg_init[k]) continue;
            float rlg[3]{}, rml = -1e9f, res = 0.0f;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) rlg[r] += b0.asm_theta_reg[k][r][c] * m_nom[c];
                rml = v4_maxf(rml, rlg[r]);
            }
            for (int r = 0; r < 3; ++r) { rpw[k][r] = std::exp(rlg[r] - rml); res += rpw[k][r]; }
            for (int r = 0; r < 3; ++r) rpw[k][r] /= v4_maxf(1e-8f, res);
            init_ids[n_init++] = k;
        }
        double tv_sum = 0.0;
        size_t tv_cnt = 0u;
        for (size_t i = 0; i < n_init; ++i) {
            for (size_t j = i + 1; j < n_init; ++j) {
                const size_t ki = init_ids[i], kj = init_ids[j];
                tv_sum += 0.5 * (std::fabs(rpw[ki][0] - rpw[kj][0]) +
                                 std::fabs(rpw[ki][1] - rpw[kj][1]) +
                                 std::fabs(rpw[ki][2] - rpw[kj][2]));
                ++tv_cnt;
            }
        }
        stats_.c08_region_law_tv = (tv_cnt > 0u) ? static_cast<float>(tv_sum / static_cast<double>(tv_cnt)) : 0.0f;
        // C09 (V4SF v12): Export active bilinear operator count, Phi(x) dimension & max |J[m,n]|
        uint32_t tot_bop = 0u;
        float max_cj = 0.0f;
        for (const auto& bk : banks_) {
            for (uint32_t m = 0; m < bk.bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                if (bk.bilin_ops[m].active) ++tot_bop;
            }
            for (uint32_t m = 0; m < bk.bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                if (!bk.bilin_ops[m].active) continue;
                for (uint32_t n = 0; n < bk.bilin_op_count && n < ContextBank::kMaxBilinOps; ++n) {
                    if (m == n || !bk.bilin_ops[n].active) continue;
                    const float av = std::fabs(bk.comm_J[m * ContextBank::kMaxBilinOps + n]);
                    if (av > max_cj) max_cj = av;
                }
            }
        }
        stats_.c09_bilin_ops = tot_bop;
        stats_.c09_phi_dim   = 2u * tot_bop;
        stats_.c09_max_comm_j = max_cj;
        // C09 (V4SF v13, I79+I80+I87): Export active Stage-2 Meta-Phi ops, mean Grassmannian curvature, & I87 blind spot
        uint32_t tot_mphi = 0u;
        double tloss_sum = 0.0;
        float max_bs_score = 0.0f;
        uint32_t bs_act = 0u, cf_act = 0u;
        for (const auto& bk : banks_) {
            if (bk.c09_blind_spot_active && bk.c10_bs_basis_gen == bk.c10_geom_basis_gen) {
                bs_act = 1u;
                if (bk.c09_blind_spot_score > max_bs_score) max_bs_score = bk.c09_blind_spot_score;
            }
            if (bk.c10_cf_hole_active && bk.c10_cf_basis_gen == bk.c10_geom_basis_gen) cf_act = 1u;
            for (uint32_t m = 0; m < bk.meta_phi_count && m < ContextBank::kMaxMetaPhiOps; ++m) {
                if (bk.meta_phi_ops[m].active) {
                    ++tot_mphi;
                    tloss_sum += static_cast<double>(bk.meta_phi_ops[m].trans_loss);
                }
            }
        }
        stats_.c09_meta_phi_ops = tot_mphi;
        stats_.c09_mean_transport_loss = (tot_mphi > 0u) ? static_cast<float>(tloss_sum / static_cast<double>(tot_mphi)) : 0.0f;
        stats_.c09_blind_spot_score = max_bs_score;
        stats_.c09_blind_spot_active = bs_act;
        stats_.c10_cf_hole_active = cf_act;
        // C11 (I104/I118): Export active reflective bifurcations (Depth-1 & Depth-2) & epistemic inadequacy
        uint32_t tot_refl = 0u, tot_d2 = 0u, inad_act = 0u;
        for (const auto& bk : banks_) {
            if (bk.c11_refl_inadequacy_active && bk.c11_refl_basis_gen == bk.c10_geom_basis_gen) inad_act = 1u;
            for (uint32_t r = 0; r < bk.c11_refl_count && r < ContextBank::kMaxReflNodes; ++r) {
                if (bk.c11_refl_nodes[r].active && bk.c11_refl_nodes[r].regime == 1u) {
                    ++tot_refl;
                    if (bk.c11_refl_nodes[r].depth >= 2u) ++tot_d2;
                }
            }
        }
        stats_.c11_refl_bifurcations = tot_refl;
        stats_.c11_depth2_bifurcations = tot_d2;
        stats_.c11_refl_inadequacy = inad_act;
        // C10 (I94): Export current P(ASK_NOW) from primary bank's learned epistemic disposition
        {
            const auto& b0 = banks_[0];
            const float beta = v4_clamp(6.0f / (1.0f + 5.0f * b0.c10_epist_surp_ema), 1.0f, 6.0f);
            const float qmax = v4_maxf(b0.c10_epist_q[0], v4_maxf(b0.c10_epist_q[1], b0.c10_epist_q[2]));
            const float e0 = std::exp(beta * (b0.c10_epist_q[0] - qmax));
            const float e1 = std::exp(beta * (b0.c10_epist_q[1] - qmax));
            const float e2 = std::exp(beta * (b0.c10_epist_q[2] - qmax));
            stats_.c10_epist_ask_prob = cfg_.c10_learned_epist_disp ? (e0 / v4_maxf(1e-8f, e0 + e1 + e2)) : 1.0f;
        }
    }
}

float SignificanceField::observe_transition(const float z_prev[V4_DIM],
                                            const float z_curr[V4_DIM],
                                            uint32_t prev_time_domain_id,
                                            uint8_t prev_scope_kind,
                                            uint32_t curr_time_domain_id,
                                            uint8_t curr_scope_kind,
                                            bool is_revision,
                                            float revision_sign,
                                            uint64_t lifetime_ms,
                                            uint64_t public_release_seq) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || !z_prev || !z_curr) return 0.0f;

    const uint32_t ptd = (prev_time_domain_id == 0u) ? 1u : prev_time_domain_id;
    const uint32_t ctd = (curr_time_domain_id == 0u) ? 1u : curr_time_domain_id;
    const uint8_t psb = scope_bucket_of(prev_scope_kind);
    const uint8_t csb = scope_bucket_of(curr_scope_kind);
    if (psb != csb || ptd != ctd) {
        stats_.scope_domain_rejects += 1ULL;
        return 0.0f;
    }

    ContextBank* bank = get_or_create_bank_locked(csb, ctd);

    // 1. Online prospective MetaLawRouter + Metaplasticity update BEFORE learning from z_curr (zero future leak!)
    float eta_scale = 1.0f;
    float hab_scale = 1.0f;
    if ((cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) &&
        !cfg_.freeze_meta_router && bank->obs_writes >= 2ULL) {
        float cond[kSigMetaCond]{};
        build_cond_vec_locked(*bank, z_prev, false, cond);
        if (cfg_.mode == SigLawMode::META_SHAM) {
            // Wave 4 (PI B4): Shuffle non-bias features {0..8, 10..13}, preserving constant bias cond[9]=0.25f!
            const uint32_t idx_nb[kSigMetaCond - 1u] = {0,1,2,3,4,5,6,7,8,10,11,12,13};
            for (uint32_t i = kSigMetaCond - 2u; i > 0u; --i) {
                uint32_t j = static_cast<uint32_t>(splitmix64_next(sham_rng_) % (i + 1u));
                std::swap(cond[idx_nb[i]], cond[idx_nb[j]]);
            }
        }
        float w[kSigMetaOps]{};
        route_meta_locked(*bank, cond, w);
        std::memcpy(bank->last_meta_w, w, sizeof(w));

        float ops[kSigMetaOps][V4_DIM]{};
        float dummy_bias = 0.0f;
        eval_basis_ops_locked(*bank, z_prev, ops, dummy_bias);

        float zc_ref[V4_DIM]{};
        center_256(*bank, z_curr, zc_ref);
        float err_l[kSigMetaOps]{};
        float mean_e = 0.0f;
        for (uint32_t l = 0; l < kSigMetaOps; ++l) {
            float op_c[V4_DIM]{};
            center_256(*bank, ops[l], op_c);
            err_l[l] = v4_clamp(1.0f - dot_n(op_c, zc_ref, V4_DIM), 0.0f, 2.0f);
            mean_e += w[l] * err_l[l];
        }
        // C05: Continuity- & concern-weighted contextual Hedge (downweights cold cross-story jumps!)
        float w_cont = 1.0f;
        if (cfg_.enable_metaplasticity) {
            const float fam_est = v4_clamp(cond[0] + 0.5f, 0.0f, 1.0f);
            const float con_est = v4_clamp(cond[3] + 0.5f, 0.0f, 1.0f);
            w_cont = v4_clamp(0.25f + 0.75f * fam_est + 0.50f * con_est, 0.25f, 1.50f);
        }
        for (uint32_t l = 0; l < kSigMetaOps; ++l) {
            const float adv = mean_e - err_l[l];
            for (uint32_t j = 0; j < kSigMetaCond; ++j) {
                // Wave 4 (PI B4): Constant bias is index 9 (NOT kSigMetaCond-1 = 13)!
                const float lr = ((j == 9u) ? (0.35f * cfg_.eta_meta) : cfg_.eta_meta) * w_cont;
                bank->theta_meta[l * kSigMetaCond + j] = v4_clamp(
                    0.998f * bank->theta_meta[l * kSigMetaCond + j] + lr * adv * cond[j],
                    -4.0f, 4.0f);
            }
        }
        // C05: Metaplastic modulation of plasticity gain (eta_scale) & habituation speed (hab_scale)
        if (cfg_.enable_metaplasticity) {
            float s_eta = 0.0f, s_hab = 0.0f;
            for (uint32_t j = 0; j < kSigMetaCond; ++j) {
                s_eta += bank->theta_plast[j] * cond[j];
                s_hab += bank->theta_plast[kSigMetaCond + j] * cond[j];
            }
            eta_scale = v4_clamp(1.0f + 0.55f * std::tanh(s_eta), 0.45f, 1.80f);
            hab_scale = v4_clamp(1.0f + 0.50f * std::tanh(s_hab), 0.50f, 2.00f);
            bank->last_eta_scale = eta_scale;
            bank->last_hab_scale = hab_scale;
            const float err_adv = bank->ema_meta_err - mean_e;
            bank->ema_meta_err = 0.92f * bank->ema_meta_err + 0.08f * mean_e;
            for (uint32_t j = 0; j < kSigMetaCond; ++j) {
                const float lr_p = 0.20f * cfg_.eta_meta * w_cont;
                // Reinforce higher eta when error exceeds EMA (need faster adaptation) or when current eta beats EMA
                const float eta_sig = (mean_e > bank->ema_meta_err) ? 0.35f : err_adv;
                const float hab_sig = (mean_e < bank->ema_meta_err) ? 0.35f : -0.35f;
                bank->theta_plast[j] = v4_clamp(0.996f * bank->theta_plast[j] + lr_p * eta_sig * cond[j], -3.0f, 3.0f);
                bank->theta_plast[kSigMetaCond + j] = v4_clamp(
                    0.996f * bank->theta_plast[kSigMetaCond + j] + lr_p * hab_sig * cond[j], -3.0f, 3.0f);
            }
        }
        stats_.meta_updates += 1ULL;
    }

    // 2. Native revision-free epistemic conflict detection BEFORE updating W_fwd!
    bool native_conflict_fired = false;
    float pre_fam = 0.0f, pre_perr = 0.0f;
    if (cfg_.enable_native_conflict && !is_revision && bank->obs_writes >= 4ULL) {
        const float conf = detect_native_conflict_locked(*bank, z_curr, pre_fam, pre_perr);
        if (pre_fam >= 0.52f && pre_perr >= 0.62f && conf >= 0.38f) {
            native_conflict_fired = true;
            stats_.native_conflicts += 1ULL;
        }
    }

    update_mu(*bank, z_prev);
    update_mu(*bank, z_curr);

    // Refresh cached DormantCue & LatentCauseSlot keys on power-of-2 mu_count milestones!
    const uint64_t mc = bank->mu_count;
    if (mc == 4ULL || mc == 8ULL || mc == 16ULL || mc == 32ULL || mc == 64ULL ||
        mc == 128ULL || mc == 256ULL || mc == 512ULL || mc == 1024ULL) {
        for (auto& q : bank->cues) refresh_cue_keys(*bank, q);
        for (auto& q : bank->deep_cues) refresh_cue_keys(*bank, q);
        for (auto& lc : bank->causes) {
            for (uint32_t j = 0; j < lc.member_count; ++j) proj_c(*bank, lc.member_z[j], lc.member_key[j]);
            lc.cached_mu_count = mc;
        }
    }

    float xf[kCDim]{}, xt[kCDim]{};
    proj_c(*bank, z_prev, xf);
    proj_c(*bank, z_curr, xt);

    float zc_256[V4_DIM]{};
    center_256(*bank, z_curr, zc_256);
    gated_delta_write(bank->L_up, xt, zc_256, V4_DIM, kCDim, 0.996f, 0.75f);
    cap_frob(bank->L_up, V4_DIM * kCDim, 14.0f);

    float pred[kCDim]{};
    const float pn = mat_vec(bank->W_fwd, xf, pred, kCDim, kCDim);
    float surprise = 0.5f;
    if (pn > 1e-4f) {
        normalize_n(pred, kCDim);
        surprise = v4_clamp(1.0f - dot_n(pred, xt, kCDim), 0.0f, 2.0f);
    }

    // C06: Local disposition causally modulates write plasticity (volatile => faster adaptation; calm => consolidation)
    if (cfg_.disp_law != DispositionLaw::OFF && bank->obs_writes >= 2ULL) {
        DispositionReadout dr_p{};
        eval_disposition_locked(*bank, xf, dr_p);
        eta_scale = v4_clamp(eta_scale * (1.0f + 0.35f * dr_p.m_local[1] - 0.25f * dr_p.m_local[0]), 0.40f, 1.95f);
    }

    const float gate = v4_clamp(0.40f + 0.60f * surprise, 0.30f, 1.0f) * eta_scale;
    gated_delta_write(bank->W_fwd, xf, xt, kCDim, kCDim, cfg_.alpha_fwd, v4_clamp(cfg_.eta_fwd * gate, 0.15f, 1.15f));
    cap_frob(bank->W_fwd, kCDim * kCDim, cfg_.max_frob_norm);

    gated_delta_write(bank->W_rev, xt, xf, kCDim, kCDim, cfg_.alpha_rev, v4_clamp(cfg_.eta_rev * eta_scale, 0.20f, 1.15f));
    cap_frob(bank->W_rev, kCDim * kCDim, cfg_.max_frob_norm);

    // Push to Hot-64 ring with cached full-256D keys; graduate evicted cues into Deep-1024!
    DormantCue dc{};
    std::memcpy(dc.z_from, z_prev, sizeof(dc.z_from));
    std::memcpy(dc.z_to, z_curr, sizeof(dc.z_to));
    std::memcpy(dc.key_from, xf, sizeof(dc.key_from));
    std::memcpy(dc.key_to, xt, sizeof(dc.key_to));
    dc.cached_mu_count = bank->mu_count;
    dc.hab = 0.0f;
    dc.salience = (is_revision || native_conflict_fired) ? 0.90f : v4_clamp(0.40f * surprise, 0.05f, 0.60f);
    dc.release_seq = public_release_seq;
    dc.last_ms = lifetime_ms;
    dc.last_decay_ms = lifetime_ms;
    if (bank->cues.size() < kHotCues) {
        bank->cues.push_back(dc);
    } else {
        const DormantCue evicted = bank->cues[bank->cue_cursor % kHotCues];
        bank->cues[bank->cue_cursor % kHotCues] = dc;
        if (cfg_.enable_deep_reservoir) {
            if (bank->deep_cues.size() < kDeepCues) {
                bank->deep_cues.push_back(evicted);
            } else {
                const size_t idx = static_cast<size_t>(splitmix64_next(sham_rng_) % kDeepCues);
                if (evicted.salience >= bank->deep_cues[idx].salience * 0.5f) {
                    bank->deep_cues[idx] = evicted;
                }
            }
        }
    }
    bank->cue_cursor = (bank->cue_cursor + 1u) % kHotCues;

    // C05: Selective tension closure when a resolving/corroborating observation matches an open concern!
    if (cfg_.enable_tension_dynamics && !bank->concerns.empty()) {
        for (auto& c : bank->concerns) {
            if (c.tension <= 0.10f || c.resolution >= 0.85f) continue;
            const float sim_t = v4_maxf(dot_n(c.dir, xt, kCDim), dot_n(c.dir, xf, kCDim));
            const bool pos_rev = (is_revision && revision_sign > 0.0f);
            const bool low_surp_match = (!is_revision && sim_t > 0.42f && surprise < 0.42f);
            if ((pos_rev && sim_t > 0.30f) || low_surp_match) {
                c.resolution = v4_clamp(c.resolution + (pos_rev ? 0.65f : 0.40f), 0.0f, 1.0f);
                c.tension *= (pos_rev ? 0.20f : 0.45f);
                stats_.tension_closures += 1ULL;
            }
        }
    }

    const bool eff_rev = is_revision || native_conflict_fired;
    const float eff_sign = is_revision ? revision_sign : (native_conflict_fired ? -0.75f : 0.0f);
    // C05: Strictly separate UNRESOLVED TENSION from PURE NOVELTY!
    // Pure novelty (low familiarity or unformed W_fwd expectation) updates weights with ZERO tension.
    // Open epistemic tension requires EITHER a familiar-context predictive break OR an epistemic contradiction!
    const bool fam_break = cfg_.enable_tension_dynamics &&
                           (pre_fam >= 0.35f && pn >= 0.15f && surprise >= 0.50f);
    const bool is_conseq = eff_rev || (surprise > 0.78f) || fam_break;

    if (cfg_.mode == SigLawMode::CMOD_BIAST || cfg_.mode == SigLawMode::HYBRID_DYN ||
        cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) {
        if (is_conseq) {
            const float sig_b = eff_rev ? 0.85f : v4_clamp(0.45f * surprise, 0.22f, 0.72f);
            const float cred_v = eff_rev ? eff_sign : 0.15f;
            float ten_b = 0.0f;
            if (cfg_.enable_tension_dynamics) {
                if (is_revision && revision_sign > 0.0f) {
                    ten_b = 0.0f; // positive corroboration resolves rather than opening new tension
                } else if (eff_rev) {
                    ten_b = 0.85f;
                } else if (fam_break) {
                    ten_b = v4_clamp(0.65f * surprise * pre_fam, 0.35f, 0.85f);
                }
                // Note: pure novelty (surprise > 0.78 without pre_fam >= 0.35) gets ten_b = 0.0f!
            }
            deposit_concern_locked(*bank, z_prev, xf, sig_b, cred_v, z_curr, false,
                                   lifetime_ms, public_release_seq, ten_b);
        } else {
            for (auto& c : bank->concerns) {
                if (dot_n(c.dir, xf, kCDim) > 0.50f) {
                    c.hab = v4_minf(0.95f, c.hab + 0.30f * hab_scale);
                    c.sig *= 0.82f;
                }
            }
        }
    } else if (cfg_.mode == SigLawMode::SHAM_CMOD && is_conseq) {
        float rdir[kCDim]{};
        rand_unit_vec(sham_rng_, rdir, kCDim);
        deposit_concern_locked(*bank, z_prev, rdir, 0.85f, eff_sign, z_curr, false, lifetime_ms, public_release_seq, 0.0f);
    }

    if (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN ||
        cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) {
        update_latent_causes_locked(*bank, z_prev, z_curr, xf, xt, surprise,
                                    eff_rev, eff_sign, lifetime_ms, public_release_seq);
    }

    // C06: Update overlapping dynamic assemblies & multiscale reciprocal disposition field
    if (cfg_.disp_law != DispositionLaw::OFF) {
        update_assemblies_locked(*bank, z_prev, z_curr, xf, xt, surprise, pre_fam,
                                 eff_rev, eff_sign, lifetime_ms, public_release_seq);
    }

    // C07 (I56) + C08 (I68): Feed strictly observed transition into scope-isolated ReflectiveInterestField
    if (cfg_.c07_recon_law != ReconLaw::OFF) {
        ReconConfig rcfg{};
        rcfg.law = cfg_.c07_recon_law;
        rcfg.birth_conflict = 0.28f;
        rcfg.wake_sim = 0.34f;
        rcfg.calibrated_fixed_point = (cfg_.c08_calibrated_recon || cfg_.c08_self_dev) ? 1u : 0u;
        bank->recon.set_config(rcfg);
        bank->recon.observe_event(xf, xt, bank->obs_writes > 0ULL, 1u, bank->time_domain_id,
                                  public_release_seq, lifetime_ms, surprise, v4_maxf(pre_fam, 0.30f));
    }

    // C08 (I66 + I67): Record strictly OBSERVED temporally oriented transition & update local assembly subspace!
    bank->last_real_obs_ms = lifetime_ms;
    bank->sensory_drive_ema = 1.0f;
    if (cfg_.c08_self_dev && prev_time_domain_id == curr_time_domain_id &&
        scope_bucket_of(prev_scope_kind) == scope_bucket_of(curr_scope_kind) && bank->obs_writes > 0ULL) {
        // C09 (I84): Separately record stationary unwarped Hadamard-64 coordinates in c09_raw_obs
        // for Stage-1 Bilinear & Stage-2 Meta-Phi extraction (avoids center_256 cone distortion without
        // mixing frames with C08 proj_c consumers!).
        if (cfg_.c09_func_geom) {
            float xp_raw[kCDim]{}, xc_raw[kCDim]{}, del_raw[kCDim]{};
            for (uint32_t d = 0; d < kCDim; ++d) {
                xp_raw[d] = 0.5f * (z_prev[d] + z_prev[d + 64u] + z_prev[d + 128u] + z_prev[d + 192u]);
                xc_raw[d] = 0.5f * (z_curr[d] + z_curr[d + 64u] + z_curr[d + 128u] + z_curr[d + 192u]);
            }
            normalize_n(xp_raw, kCDim);
            normalize_n(xc_raw, kCDim);
            for (uint32_t d = 0; d < kCDim; ++d) del_raw[d] = xc_raw[d] - xp_raw[d];
            if (norm_n(del_raw, kCDim) > 0.25f) {
                normalize_n(del_raw, kCDim);
                ContextBank::RawObsPair ro{};
                std::memcpy(ro.x_prev, xp_raw, sizeof(ro.x_prev));
                std::memcpy(ro.delta, del_raw, sizeof(ro.delta));
                for (uint32_t d = 0; d < V4_DIM; ++d) ro.z_delta_256[d] = z_curr[d] - z_prev[d];
                normalize_n(ro.z_delta_256, V4_DIM);
                ro.src_seq = bank->max_public_release_seq;
                ro.dst_seq = public_release_seq;
                ro.is_observed = 1u;
                ro.leverage = 1.0f; // Recomputed at archiving time against acquired Era Stage-1 bilin_ops!
                if (bank->c09_raw_obs.size() < ContextBank::kMaxObsTransitions) {
                    bank->c09_raw_obs.push_back(ro);
                    // Only maintain parallel 256D raw buffer when aligned from start (never zero-pad v17->v18 forks!)
                    if (cfg_.c12_self_transform && bank->c12_raw_z_prev_256.size() + 1u == bank->c09_raw_obs.size()) {
                        std::array<float, V4_DIM> zp256{};
                        std::memcpy(zp256.data(), z_prev, sizeof(zp256));
                        bank->c12_raw_z_prev_256.push_back(zp256);
                    }
                } else {
                    // C09 (I85) + C10 (I91): Stratified Leverage-Preserving Episodic Reservoir!
                    // Compute unexplained residual leverage of `displaced` AT ARCHIVING TIME against current bilin_ops
                    // (after Stage-1 has formed on that era, using exact orthogonal projection onto span(u_eff)).
                    const size_t widx = bank->c09_raw_cursor % ContextBank::kMaxObsTransitions;
                    auto displaced = bank->c09_raw_obs[widx];
                    {
                        float r64[kCDim]{};
                        std::memcpy(r64, displaced.delta, sizeof(r64));
                        for (uint32_t m = 0; m < bank->bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                            const auto& bo = bank->bilin_ops[m];
                            if (!bo.active || bo.is_observed != 0u) continue;
                            const float proj_u = dot_n(r64, bo.u_eff, kCDim);
                            for (uint32_t d = 0; d < kCDim; ++d) r64[d] -= proj_u * bo.u_eff[d];
                        }
                        displaced.leverage = norm_n(r64, kCDim);
                    }
                    if (bank->c09_retro_archive.size() < ContextBank::kMaxObsTransitions) {
                        bank->c09_retro_archive.push_back(displaced);
                    } else {
                        constexpr size_t kLongCap = 224u;
                        size_t min_i = 0u;
                        float min_lev = bank->c09_retro_archive[0].leverage;
                        for (size_t k = 1u; k < kLongCap; ++k) {
                            if (bank->c09_retro_archive[k].leverage < min_lev) {
                                min_lev = bank->c09_retro_archive[k].leverage;
                                min_i = k;
                            }
                        }
                        // 5% deterministic diversity turnover prevents permanent lock-in by an unlearnable Noisy-TV era
                        const bool diversity_slot = ((bank->c09_retro_cursor % 20u) == 0u);
                        if (displaced.leverage > min_lev || diversity_slot) {
                            bank->c09_retro_archive[min_i] = displaced;
                        } else {
                            const size_t rslot = kLongCap + (bank->c09_retro_cursor % (ContextBank::kMaxObsTransitions - kLongCap));
                            bank->c09_retro_archive[rslot] = displaced;
                        }
                        bank->c09_retro_cursor += 1u;
                    }
                    bank->c09_raw_obs[widx] = ro;
                    if (cfg_.c12_self_transform && bank->c12_raw_z_prev_256.size() == ContextBank::kMaxObsTransitions) {
                        std::array<float, V4_DIM> zp256{};
                        std::memcpy(zp256.data(), z_prev, sizeof(zp256));
                        bank->c12_raw_z_prev_256[widx] = zp256;
                    }
                    bank->c09_raw_cursor += 1u;
                    bank->c09_retro_dirty = 1u;
                }
                // Wave 15 longevity fix: gently age durable_bank strengths ONLY on real incoming experience
                // so a genuinely new era can evict stale traces without causing infinite silence thrashing!
                for (uint32_t si = 0; si < bank->durable_count && si < ContextBank::kMaxDurableTraces; ++si) {
                    if (bank->durable_bank[si].active) {
                        bank->durable_bank[si].strength *= 0.995f;
                    }
                }
                bank->bilin_dirty = 1u;
                bank->c11_refl_dirty = 1u;
                bank->c12_subspace_drift_acc = 0.0f;
                bank->c12_sloop_active = 0u;
                bank->c12_endo_ready = 1u;
                bank->c12_last_novel_ms = lifetime_ms;
                if (!cfg_.c09_op_sham && bank->bilin_op_count > 0u) {
                    float d_orth[kCDim]{};
                    const float proj_xf = dot_n(del_raw, xp_raw, kCDim);
                    for (uint32_t d = 0; d < kCDim; ++d) d_orth[d] = del_raw[d] - proj_xf * xp_raw[d];
                    if (norm_n(d_orth, kCDim) > 1e-4f) {
                        normalize_n(d_orth, kCDim);
                        for (uint32_t m = 0; m < bank->bilin_op_count && m < ContextBank::kMaxBilinOps; ++m) {
                            auto& bo = bank->bilin_ops[m];
                            if (!bo.active || bo.is_observed != 0u) continue;
                            const float app = dot_n(bo.v_dom, xp_raw, kCDim);
                            if (std::fabs(app) < 0.06f) continue;
                            const float eff = dot_n(bo.u_eff, d_orth, kCDim);
                            const float target = eff / (app * v4_maxf(0.05f, bo.sigma) * 3.5f);
                            const float err = v4_clamp(target - bo.phi_w, -1.5f, 1.5f);
                            bo.phi_w = v4_clamp(0.96f * bo.phi_w + 0.08f * err * std::fabs(app), -1.2f, 2.0f);
                        }
                    }
                }
            }
        }
        // Keep ObsTransition strictly in proj_c (xf/xt) frame for C08 op_nodes, W_endo_256, remote awakening & mitosis!
        float del[kCDim]{};
        for (uint32_t d = 0; d < kCDim; ++d) del[d] = xt[d] - xf[d];
        const float dmag = norm_n(del, kCDim);
        if (dmag > 0.25f) {
            normalize_n(del, kCDim);
            ContextBank::ObsTransition ot{};
            std::memcpy(ot.x_prev, xf, sizeof(ot.x_prev));
            std::memcpy(ot.x_curr, xt, sizeof(ot.x_curr));
            std::memcpy(ot.delta, del, sizeof(ot.delta));
            float zc_prev[V4_DIM]{}, zc_curr[V4_DIM]{};
            center_256(*bank, z_prev, zc_prev);
            center_256(*bank, z_curr, zc_curr);
            for (uint32_t d = 0; d < V4_DIM; ++d) ot.z_delta_256[d] = zc_curr[d] - zc_prev[d];
            normalize_n(ot.z_delta_256, V4_DIM);
            ot.src_seq = bank->max_public_release_seq;
            ot.dst_seq = public_release_seq;
            ot.is_observed = 1u;
            if (bank->obs_transitions.size() < ContextBank::kMaxObsTransitions) {
                bank->obs_transitions.push_back(ot);
            } else {
                bank->obs_transitions[bank->obs_trans_cursor % ContextBank::kMaxObsTransitions] = ot;
                bank->obs_trans_cursor += 1u;
            }
            bank->op_dirty = 1u;
            bank->op_quiet = 0u;

            // Update winning assembly's rotation-invariant local rank-2 subspace (I67)
            if (!bank->assemblies.empty()) {
                size_t best_k = 0u;
                float best_s = -1e9f;
                const size_t K = std::min(bank->assemblies.size(), kSigMaxAssemblies);
                for (size_t k = 0; k < K; ++k) {
                    const float s = dot_n(bank->assemblies[k].proto, xt, kCDim);
                    if (s > best_s) { best_s = s; best_k = k; }
                }
                auto& sub = bank->asm_subspaces[best_k];
                if (cfg_.c08_op_sham) {
                    if (!sub.init) {
                        rand_unit_vec(sham_rng_, sub.U[0], kCDim);
                        rand_unit_vec(sham_rng_, sub.U[1], kCDim);
                        const float p = dot_n(sub.U[1], sub.U[0], kCDim);
                        for (uint32_t d = 0; d < kCDim; ++d) sub.U[1][d] -= p * sub.U[0][d];
                        normalize_n(sub.U[1], kCDim);
                        sub.init = 1u;
                    }
                } else {
                    update_subspace_sanger(sub.U, sub.lp_ema, sub.init, del, 0.22f, sham_rng_);
                }
            }
        }
    }

    // Wave 6: Native developmental learning for theta_epist[3x4] from lived subsequent evidence!
    // Strictly zero-oracle: updates only when a later lived observation resonates with an
    // inquiry-derived concern, comparing lived surprise against running baseline ema_meta_err.
    if (bank->has_last_epist && !cfg_.freeze_meta_router) {
        bool touched_inq_con = false;
        for (const auto& c : bank->concerns) {
            if (c.from_inquiry && (dot_n(xt, c.dir, kCDim) > 0.35f || dot_n(xf, c.dir, kCDim) > 0.35f)) {
                touched_inq_con = true;
                break;
            }
        }
        if (touched_inq_con) {
            const float adv = v4_clamp(bank->ema_meta_err - surprise, -0.50f, 0.50f);
            constexpr float lr_ep = 0.08f;
            float d_settle = 0.0f, d_deepen = 0.0f, d_dis = 0.0f;
            if (surprise > 0.55f) {
                // World is still surprising on this inquiry concern -> penalize premature settle, boost deepen!
                d_settle = -lr_ep;
                d_deepen = +lr_ep;
            } else if (adv > 0.02f) {
                // Inquiry appraisal reduced subsequent surprise -> reinforce active gate!
                d_settle = lr_ep * adv * (bank->last_epist_gates[0] - 0.5f);
                d_deepen = lr_ep * adv * (bank->last_epist_gates[1] - 0.5f);
                d_dis    = lr_ep * adv * (bank->last_epist_gates[2] - 0.5f);
            }
            const float dg[3] = {d_settle, d_deepen, d_dis};
            for (uint32_t r = 0; r < 3u; ++r) {
                for (uint32_t j = 0; j < 4u; ++j) {
                    bank->theta_epist[r * 4u + j] = v4_clamp(
                        bank->theta_epist[r * 4u + j] + dg[r] * bank->last_epist_cond[j],
                        -3.5f, 3.5f);
                }
            }
            bank->has_last_epist = 0u;
            stats_.epist_law_updates += 1ULL;
        }
    }

    bank->obs_writes += 1ULL;
    if (public_release_seq > bank->max_public_release_seq) bank->max_public_release_seq = public_release_seq;
    stats_.obs_writes += 1ULL;
    if (is_revision) stats_.revision_updates += 1ULL;
    if (public_release_seq > stats_.max_public_release_seq) stats_.max_public_release_seq = public_release_seq;
    refresh_stats_locked();
    return surprise;
}

void SignificanceField::observe_epistemic_event(const float z_anchor[V4_DIM],
                                                const float z_outcome[V4_DIM],
                                                uint32_t time_domain_id,
                                                uint8_t scope_kind,
                                                float sig_boost,
                                                float cred_signal,
                                                uint64_t lifetime_ms,
                                                uint64_t public_release_seq) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || !z_anchor) return;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    ContextBank* bank = get_or_create_bank_locked(sb, td);
    update_mu(*bank, z_anchor);
    if (z_outcome) update_mu(*bank, z_outcome);

    float xa[kCDim]{};
    proj_c(*bank, z_anchor, xa);
    if (cfg_.mode == SigLawMode::SHAM_CMOD) rand_unit_vec(sham_rng_, xa, kCDim);
    const float ep_tension = (cfg_.enable_tension_dynamics && cred_signal <= 0.1f)
                                 ? v4_clamp(sig_boost, 0.0f, 0.90f)
                                 : 0.0f;
    deposit_concern_locked(*bank, z_anchor, xa, sig_boost, cred_signal, z_outcome,
                           false, lifetime_ms, public_release_seq, ep_tension);

    if (z_outcome && (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN ||
                      cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM)) {
        float xo[kCDim]{};
        proj_c(*bank, z_outcome, xo);
        update_latent_causes_locked(*bank, z_anchor, z_outcome, xa, xo, 1.0f,
                                    true, cred_signal, lifetime_ms, public_release_seq);
    }
    stats_.revision_updates += 1ULL;
    if (public_release_seq > bank->max_public_release_seq) bank->max_public_release_seq = public_release_seq;
    if (public_release_seq > stats_.max_public_release_seq) stats_.max_public_release_seq = public_release_seq;
    refresh_stats_locked();
}

bool SignificanceField::observe_cross_traj_transfer(const float z_self[V4_DIM],
                                                    const float z_other_from[V4_DIM],
                                                    const float z_other_to[V4_DIM],
                                                    uint32_t self_time_domain_id,
                                                    uint8_t self_scope_kind,
                                                    uint32_t other_time_domain_id,
                                                    uint8_t other_scope_kind,
                                                    uint64_t lifetime_ms,
                                                    uint64_t max_public_release_seq) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || !z_self || !z_other_from || !z_other_to) return false;
    const uint32_t std_id = (self_time_domain_id == 0u) ? 1u : self_time_domain_id;
    const uint32_t otd_id = (other_time_domain_id == 0u) ? 1u : other_time_domain_id;
    const uint8_t ssb = scope_bucket_of(self_scope_kind);
    const uint8_t osb = scope_bucket_of(other_scope_kind);
    if (ssb != osb || std_id != otd_id) {
        stats_.scope_domain_rejects += 1ULL;
        stats_.cross_traj_rejects += 1ULL;
        return false;
    }
    ContextBank* bank = find_bank_locked(ssb, std_id);
    if (!bank || bank->obs_writes < 2ULL) {
        stats_.cross_traj_rejects += 1ULL;
        return false;
    }

    float xs[kCDim]{}, xof[kCDim]{}, xot[kCDim]{};
    proj_c(*bank, z_self, xs);
    proj_c(*bank, z_other_from, xof);
    proj_c(*bank, z_other_to, xot);

    const float meet_sim = dot_n(xs, xof, kCDim);
    if (meet_sim < 0.35f || dot_n(xof, xot, kCDim) > 0.985f) {
        stats_.cross_traj_rejects += 1ULL;
        return false;
    }

    float zot_c256[V4_DIM]{};
    if (cfg_.mode == SigLawMode::SHAM_CMOD) {
        rand_unit_vec(sham_rng_, zot_c256, V4_DIM);
    } else {
        center_256(*bank, z_other_to, zot_c256);
    }
    gated_delta_write(bank->W_endo_256, xs, zot_c256, V4_DIM, kCDim, cfg_.alpha_endo, cfg_.eta_cross_traj * meet_sim);
    cap_frob(bank->W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
    // PI B3: Propagate incoming causal parent release watermark BEFORE any mutation or derived event!
    if (max_public_release_seq > bank->max_public_release_seq) bank->max_public_release_seq = max_public_release_seq;
    if (max_public_release_seq > stats_.max_public_release_seq) stats_.max_public_release_seq = max_public_release_seq;
    // Wave 9 (Closed Endogenous Loop):
    // Connect internal cross-trajectory rendezvous collisions BACK into modulation, assemblies,
    // concern re-sensitization, and ReflectiveInterestField (ZERO external input, ZERO wall-clock timer,
    // strictly cooldown-gated & non-circular: W_fwd/W_rev/m_hist untouched!).
    if (cfg_.mode != SigLawMode::SHAM_CMOD && cfg_.c07_recon_law != ReconLaw::OFF &&
        cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
        const float coll_tension = meet_sim * (1.0f - v4_clamp(dot_n(xs, xot, kCDim), -1.0f, 1.0f));
        if (coll_tension >= 0.35f &&
            (bank->last_coll_mod_ms == 0ULL || lifetime_ms >= bank->last_coll_mod_ms + 4000ULL)) {
            bool touched = false;
            // 1. Re-sensitize resonant dormant concerns (collision-driven, NOT wall-clock!)
            for (auto& c : bank->concerns) {
                if (dot_n(c.dir, xot, kCDim) > 0.35f || dot_n(c.dir, xs, kCDim) > 0.35f) {
                    c.hab *= (1.0f - 0.35f * v4_clamp(coll_tension, 0.0f, 1.0f));
                    touched = true;
                }
            }
            // 2. Wake/re-open at most 1 matching dormant interest (strictly is_observed=0!)
            const uint32_t rw = bank->recon.on_internal_collision(xs, xot, coll_tension, 1u, lifetime_ms);
            if (rw > 0u) touched = true;
            // 3. Perturb overlapping assemblies & M_wide via the colliding state (m_hist immutable!)
            if (touched && cfg_.disp_law != DispositionLaw::OFF) {
                endo_update_assemblies_locked(*bank, z_other_to, xot, coll_tension, coll_tension,
                                              lifetime_ms, bank->max_public_release_seq);
            }
            if (touched) {
                bank->last_coll_mod_ms = lifetime_ms;
                bank_version_.fetch_add(1ULL, std::memory_order_release);
            }
        }
    }
    stats_.cross_traj_transfers += 1ULL;
    refresh_stats_locked();
    return true;
}

RetroRevivalResult SignificanceField::maybe_retrograde_sweep(uint64_t lifetime_ms, uint64_t seq_cap, bool fast_lane_only) {
    RetroRevivalResult out{};
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || cfg_.inhibit_silence || banks_.empty()) return out;
    stats_.retro_checks += 1ULL;

    ContextBank* best_bank = nullptr;
    int best_c_idx = -1;
    float best_prio = 0.0f;

    const float tau = v4_maxf(cfg_.hab_tau_sec, 1.0f);
    for (auto& b : banks_) {
        for (size_t ci = 0; ci < b.concerns.size(); ++ci) {
            auto& c = b.concerns[ci];
            if (lifetime_ms > c.last_decay_ms) {
                const float dt_s = static_cast<float>(lifetime_ms - c.last_decay_ms) * 0.001f;
                // C05: High-tension unresolved concerns recover slower during silence (persist across chapters!)
                const float open_t = cfg_.enable_tension_dynamics ? (c.tension * (1.0f - c.resolution)) : 0.0f;
                const float eff_tau = tau * (1.0f + 2.5f * open_t);
                c.hab *= std::exp(-dt_s / eff_tau);
                c.last_decay_ms = lifetime_ms;
            }
            if (seq_cap > 0ULL && c.release_seq > seq_cap) continue;
            if (c.is_secondary) continue;
            const float open_t = cfg_.enable_tension_dynamics ? (c.tension * (1.0f - c.resolution)) : 0.0f;
            const float sat = cfg_.enable_tension_dynamics
                                  ? std::exp(-static_cast<float>(c.revisit_count) / 10.0f)
                                  : 1.0f;
            const float pr = (c.sig + 0.60f * open_t) * (1.0f - v4_clamp(c.hab, 0.0f, 0.95f)) * sat;
            if (pr > best_prio) { best_prio = pr; best_bank = &b; best_c_idx = static_cast<int>(ci); }
        }
        for (auto& q : b.cues) {
            if (lifetime_ms > q.last_decay_ms) {
                const float dt_s = static_cast<float>(lifetime_ms - q.last_decay_ms) * 0.001f;
                q.hab *= std::exp(-dt_s / tau);
                q.last_decay_ms = lifetime_ms;
            }
        }
    }

    if (cfg_.mode == SigLawMode::LATENT_INTERP) {
        ContextBank* cb = nullptr;
        int best_m = -1;
        float best_p = 0.0f;
        for (auto& b : banks_) {
            for (size_t m = 0; m < b.causes.size(); ++m) {
                auto& lc = b.causes[m];
                if (lifetime_ms > lc.last_decay_ms) {
                    const float dt_s = static_cast<float>(lifetime_ms - lc.last_decay_ms) * 0.001f;
                    lc.hab *= std::exp(-dt_s / tau);
                    lc.last_decay_ms = lifetime_ms;
                }
                if (seq_cap > 0ULL && lc.release_seq > seq_cap) continue;
                const float pr = lc.sig * (1.0f - v4_clamp(lc.hab, 0.0f, 0.95f));
                if (pr > best_p) { best_p = pr; cb = &b; best_m = static_cast<int>(m); }
            }
        }
        if (!cb || best_m < 0 || best_p < cfg_.priority_threshold) {
            stats_.retro_quiet_skips += 1ULL;
            return out;
        }
        auto& lc = cb->causes[static_cast<size_t>(best_m)];
        float zt_c256[V4_DIM]{};
        center_256(*cb, lc.delta_full, zt_c256);
        for (uint32_t j = 0; j < lc.member_count; ++j) {
            float mk[kCDim]{};
            proj_c(*cb, lc.member_z[j], mk);
            gated_delta_write(cb->W_endo_256, mk, zt_c256, V4_DIM, kCDim, cfg_.alpha_endo, 0.70f);
        }
        cap_frob(cb->W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
        lc.hab = v4_minf(0.95f, lc.hab + 0.50f);
        last_sweep_ms_ = lifetime_ms;
        stats_.retro_sweeps += 1ULL;
        if (lc.member_count > 0u) {
            out.revived = true;
            out.scope_bucket = cb->scope_bucket;
            out.time_domain_id = cb->time_domain_id;
            out.max_public_rel_seq = cb->max_public_release_seq;
            out.revival_score = best_p;
            std::memcpy(out.revived_z, lc.member_z[0], sizeof(out.revived_z));
            std::memcpy(out.target_z, lc.delta_full, sizeof(out.target_z));
        }
        refresh_stats_locked();
        return out;
    }

    // C10 Wave 6A: Fair 50/50 alternating time-slice so C04 retrograde cues NEVER starve C08/C09
    // silence extraction, durable consolidation, cross-region waking, or I88 blind-spot monitoring!
    const bool c08_fair_slice = cfg_.c08_self_dev && ((stats_.retro_checks & 1ULL) == 0ULL);
    if (c08_fair_slice || !best_bank || best_c_idx < 0 || best_prio < cfg_.priority_threshold ||
        (best_bank->cues.empty() && best_bank->deep_cues.empty())) {
        bool c08_acted = false;
        // C08 (I66 + I67 + I68): Intrinsic sensory-drive decay + First-Class Temporal Operator Extraction,
        // Remote Assembly Awakening (rotation-invariant subspace metric), Endogenous Hypothesis Proposal,
        // and Unstarved Reflective Sweeps!
        if (cfg_.c08_self_dev) {
            for (auto& b : banks_) {
                if (seq_cap > 0ULL && b.max_public_release_seq > seq_cap) continue;
                // C11 (B2): On fast-lane sweeps, strictly skip ineligible/active-intake banks so
                // one quiet bank can never drag an active-intake bank into unthrottled sweeps!
                if (fast_lane_only) {
                    uint8_t reason = 0u;
                    if (!bank_has_lawful_work_locked(b, lifetime_ms, &reason)) continue;
                    if (reason < 5u) stats_.c11_elig_reason_counts[reason] += 1ULL;
                    if (cfg_.c12_self_transform) b.c12_endo_ready = 0u;
                } else if (cfg_.c12_self_transform) {
                    // C12 (I129d): Pure event-driven execution — never step a settled bank!
                    if (!b.c12_endo_ready && !bank_has_lawful_work_locked(b, lifetime_ms, nullptr)) {
                        continue;
                    }
                    b.c12_endo_ready = 0u;
                }
                const uint64_t c12_prev_wlc_ms = b.c12_last_wlc_ms;
                if (cfg_.c12_self_transform) {
                    b.c12_last_wlc_ms = lifetime_ms;
                }
                // Smooth Hasselmo-style intrinsic sensory-drive decay (zero external silence flag required!)
                if (lifetime_ms > b.last_real_obs_ms) {
                    const float dt_s = static_cast<float>(lifetime_ms - b.last_real_obs_ms) * 0.001f;
                    b.sensory_drive_ema = std::exp(-dt_s / 4.0f);
                }
                // 1. Online rotation-invariant operator extraction with normalized residual deflation + LOO gate
                const size_t Ntr = b.obs_transitions.size();
                if (b.op_dirty && !b.op_quiet && Ntr >= 4u) {
                    // Build deflated residual pool against already-extracted active operators
                    std::vector<float> res(Ntr * kCDim, 0.0f);
                    std::vector<uint8_t> valid(Ntr, 0u);
                    uint32_t n_valid = 0u;
                    for (size_t i = 0; i < Ntr; ++i) {
                        float v[kCDim];
                        std::memcpy(v, b.obs_transitions[i].delta, sizeof(v));
                        for (uint32_t m = 0; m < b.op_node_count; ++m) {
                            if (!b.op_nodes[m].active) continue;
                            const float p = dot_n(v, b.op_nodes[m].dir, kCDim);
                            for (uint32_t d = 0; d < kCDim; ++d) v[d] -= p * b.op_nodes[m].dir[d];
                        }
                        const float en = norm_n(v, kCDim);
                        if (en > 0.25f) {
                            normalize_n(v, kCDim);
                            std::memcpy(res.data() + i * kCDim, v, sizeof(v));
                            valid[i] = 1u;
                            n_valid++;
                        }
                    }
                    bool extracted_one = false;
                    if (n_valid >= 3u) {
                        // Seed from latest valid residual
                        float cand[kCDim]{};
                        for (size_t i = Ntr; i-- > 0;) {
                            if (valid[i]) { std::memcpy(cand, res.data() + i * kCDim, sizeof(cand)); break; }
                        }
                        // Linear top-eigenvector power iteration (rotation-invariant, unbiased by N=64 cherry-picking!)
                        for (int it = 0; it < 20; ++it) {
                            float nxt[kCDim]{};
                            for (size_t i = 0; i < Ntr; ++i) {
                                if (!valid[i]) continue;
                                const float p = dot_n(res.data() + i * kCDim, cand, kCDim);
                                for (uint32_t d = 0; d < kCDim; ++d) nxt[d] += p * res[i * kCDim + d];
                            }
                            if (norm_n(nxt, kCDim) < 1e-6f) break;
                            normalize_n(nxt, kCDim);
                            std::memcpy(cand, nxt, sizeof(cand));
                        }
                        // Canonical temporal sign orientation
                        float ssum = 0.0f;
                        for (size_t i = 0; i < Ntr; ++i) if (valid[i]) ssum += dot_n(res.data() + i * kCDim, cand, kCDim);
                        if (ssum < 0.0f) for (uint32_t d = 0; d < kCDim; ++d) cand[d] = -cand[d];

                        // Marchenko-Pastur Random-Matrix Excess Eigenvalue Gate!
                        // For n_valid isotropic unit vectors in D=64, top sample eigenvalue <= (1 + sqrt(n_valid/D))^2 * (n_valid/D) * (1/n_valid)
                        // Specifically sum_i (r_i . v)^2 <= (1 + sqrt(n_valid/D))^2 * (n_valid / D).
                        // Require EXCESS ratio > 1.45 above Marchenko-Pastur upper edge => 0 spurious ops on isotropic null worlds!
                        float sum_sq = 0.0f;
                        uint32_t n_sup = 0u;
                        int top_a = -1, top_b = -1;
                        float sa = -1e9f, sb = -1e9f;
                        for (size_t i = 0; i < Ntr; ++i) {
                            if (!valid[i]) continue;
                            const float al = dot_n(res.data() + i * kCDim, cand, kCDim);
                            sum_sq += al * al;
                            if (std::fabs(al) > 0.30f) {
                                n_sup++;
                                if (al > sa) { sb = sa; top_b = top_a; sa = al; top_a = static_cast<int>(i); }
                                else if (al > sb) { sb = al; top_b = static_cast<int>(i); }
                            }
                        }
                        const float ratio_nd = static_cast<float>(n_valid) / static_cast<float>(kCDim);
                        const float mp_edge = (1.0f + std::sqrt(ratio_nd)) * (1.0f + std::sqrt(ratio_nd));
                        const float mp_norm = sum_sq / v4_maxf(1.0f, mp_edge);
                        const float loo_coh = (n_sup >= 3u && mp_norm >= 1.35f)
                            ? v4_clamp(std::sqrt(sum_sq / static_cast<float>(n_valid)), 0.0f, 1.0f)
                            : 0.0f;
                        if (loo_coh >= 0.28f) {
                            // Orthogonalize against existing active operators
                            for (uint32_t m = 0; m < b.op_node_count; ++m) {
                                if (!b.op_nodes[m].active) continue;
                                const float p = dot_n(cand, b.op_nodes[m].dir, kCDim);
                                for (uint32_t d = 0; d < kCDim; ++d) cand[d] -= p * b.op_nodes[m].dir[d];
                            }
                            if (norm_n(cand, kCDim) >= 0.50f) {
                                normalize_n(cand, kCDim);
                                // Lifelong slot allocation: use free slot, or recycle lowest-coherence fully-applied slot!
                                uint32_t target_slot = ContextBank::kMaxOpNodes;
                                if (b.op_node_count < ContextBank::kMaxOpNodes) {
                                    target_slot = b.op_node_count++;
                                } else {
                                    float worst_c = loo_coh - 0.02f;
                                    for (uint32_t m = 0; m < ContextBank::kMaxOpNodes; ++m) {
                                        if (b.op_nodes[m].proposed_recon && b.op_nodes[m].loo_coh < worst_c) {
                                            worst_c = b.op_nodes[m].loo_coh;
                                            target_slot = m;
                                        }
                                    }
                                }
                                if (target_slot < ContextBank::kMaxOpNodes) {
                                auto& op = b.op_nodes[target_slot];
                                op = ContextBank::OpNode{};
                                if (cfg_.c08_op_sham) {
                                    rand_unit_vec(sham_rng_, op.dir, kCDim);
                                    rand_unit_vec(sham_rng_, op.dir_256, V4_DIM);
                                } else {
                                    std::memcpy(op.dir, cand, sizeof(op.dir));
                                    for (size_t i = 0; i < Ntr; ++i) {
                                        if (!valid[i]) continue;
                                        const float al = dot_n(res.data() + i * kCDim, cand, kCDim);
                                        if (al > 0.30f) {
                                            for (uint32_t d = 0; d < V4_DIM; ++d)
                                                op.dir_256[d] += al * b.obs_transitions[i].z_delta_256[d];
                                        }
                                    }
                                    normalize_n(op.dir_256, V4_DIM);
                                }
                                op.loo_coh = loo_coh;
                                op.support_count = n_sup;
                                op.op_id = b.next_op_id++;
                                if (top_a >= 0) {
                                    op.top_src_seq_a = b.obs_transitions[top_a].src_seq;
                                    op.top_dst_seq_a = b.obs_transitions[top_a].dst_seq;
                                    // Direct first-class predictive transfer: wire matured operator into W_endo_256!
                                    gated_delta_write(b.W_endo_256, b.obs_transitions[top_a].x_prev, op.dir_256,
                                                      V4_DIM, kCDim, cfg_.alpha_endo, 0.28f * op.loo_coh);
                                    cap_frob(b.W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
                                    stats_.c08_op_pred_hits += 1ULL;
                                }
                                if (top_b >= 0) {
                                    op.top_src_seq_b = b.obs_transitions[top_b].src_seq;
                                    op.top_dst_seq_b = b.obs_transitions[top_b].dst_seq;
                                }
                                op.applied_mask = 0u;
                                op.proposed_recon = 0u;
                                op.is_observed = 0u; // STRICT non-circularity invariant!
                                op.active = 1u;
                                stats_.c08_ops_extracted += 1ULL;
                                extracted_one = true;
                                c08_acted = true;
                                bank_version_.fetch_add(1ULL, std::memory_order_release);
                                } // end if (target_slot < kMaxOpNodes)
                            }
                        }
                    }
                    if (!extracted_one) {
                        // No more operators above LOO noise floor -> earn quiet!
                        b.op_dirty = 0u;
                        b.op_quiet = 1u;
                    }
                }

                // 2. First-Class Participation: apply matured operators to awaken REMOTE assemblies & propose hypotheses!
                const size_t K = std::min(b.assemblies.size(), kSigMaxAssemblies);
                bool any_op_work = false;
                for (uint32_t m = 0; m < b.op_node_count; ++m) {
                    auto& op = b.op_nodes[m];
                    if (!op.active) continue;
                    // 2a. Apply operator to unprobed assemblies (bounded O(1): 1 assembly per sweep)
                    for (size_t k = 0; k < K; ++k) {
                        if ((op.applied_mask & (1u << k)) != 0u) continue;
                        if (seq_cap > 0ULL && b.assemblies[k].release_seq > seq_cap) continue;
                        op.applied_mask |= (1u << k);
                        any_op_work = true;

                        float pred_k[kCDim]{};
                        for (uint32_t d = 0; d < kCDim; ++d)
                            pred_k[d] = 0.72f * b.assemblies[k].proto[d] + 0.68f * op.dir[d];
                        normalize_n(pred_k, kCDim);

                        // Search for a REMOTE assembly j (low raw cosine < 0.30!) that collides under local subspace G_k!
                        int best_j = -1;
                        float best_sub = 0.40f;
                        float best_raw = 0.0f;
                        const auto& sub_k = b.asm_subspaces[k];
                        for (size_t j = 0; j < K; ++j) {
                            if (j == k) continue;
                            if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                            const float raw_c = dot_n(b.assemblies[k].proto, b.assemblies[j].proto, kCDim);
                            if (raw_c >= 0.30f) continue; // Only genuinely remote memories!
                            const float sub_c = sub_k.init
                                ? subspace_cos_n(sub_k.U, 0.75f, pred_k, b.assemblies[j].proto, kCDim)
                                : dot_n(pred_k, b.assemblies[j].proto, kCDim);
                            if (sub_c > best_sub) {
                                best_sub = sub_c;
                                best_raw = raw_c;
                                best_j = static_cast<int>(j);
                            }
                        }
                        if (best_j >= 0) {
                            // Genuine operator-mediated remote awakening! Wire directly into W_endo_256 (is_observed=0)!
                            float zj_c256[V4_DIM]{};
                            center_256(b, b.assemblies[best_j].z_anchor, zj_c256);
                            gated_delta_write(b.W_endo_256, b.assemblies[k].proto, zj_c256,
                                              V4_DIM, kCDim, cfg_.alpha_endo, 0.45f * op.loo_coh);
                            cap_frob(b.W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
                            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                                b.assemblies[k].m_ret[d] = v4_clamp(
                                    0.72f * b.assemblies[k].m_ret[d] + 0.28f * b.assemblies[best_j].m_slow[d], -1.0f, 1.0f);
                            }
                            for (auto& c : b.concerns) {
                                if (dot_n(c.dir, b.assemblies[k].proto, kCDim) > 0.22f ||
                                    dot_n(c.dir, b.assemblies[best_j].proto, kCDim) > 0.22f) {
                                    c.hab *= 0.55f;
                                }
                            }
                            if (b.remote_trace_count < ContextBank::kMaxRemoteTraces) {
                                auto& tr = b.remote_traces[b.remote_trace_count++];
                                tr.op_id = op.op_id;
                                tr.seq_from = b.assemblies[k].anchor_release_seq;
                                tr.seq_to = b.assemblies[best_j].anchor_release_seq;
                                tr.raw_cos = best_raw;
                                tr.sub_cos = best_sub;
                                tr.lifetime_ms = lifetime_ms;
                            }
                            stats_.c08_remote_awakenings += 1ULL;
                            c08_acted = true;
                            bank_version_.fetch_add(1ULL, std::memory_order_release);
                            endo_update_assemblies_locked(b, b.assemblies[best_j].z_anchor, pred_k,
                                                          0.45f * op.loo_coh, 0.35f, lifetime_ms, b.max_public_release_seq);
                        }
                        break; // Bounded O(1) work per sweep
                    }

                    // 2b. Propose endogenous operator hypothesis to ReflectiveInterestField (I68, is_observed=0!)
                    if (!op.proposed_recon && cfg_.c07_recon_law != ReconLaw::OFF &&
                        cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                        op.proposed_recon = 1u;
                        const uint32_t prop_n = b.recon.propose_endogenous_hypothesis(
                            op.dir, op.op_id, b.scope_bucket, lifetime_ms);
                        if (prop_n > 0u) {
                            any_op_work = true;
                            c08_acted = true;
                        }
                    }
                }
                if (!any_op_work && b.op_quiet) {
                    stats_.c08_op_quiet_skips += 1ULL;

                    // =========================================================================
                    // C08 Wave 5 (I69 + I70): Self-Regulated Long-Horizon Endogenous Dynamics!
                    // Runs ONLY after initial 1-hop extraction settles (b.op_quiet == 1u).
                    // Deterministic (zero RNG), O(1)/tick, strictly is_observed=0, witness-gated!
                    //   - Empty/null world (op_node_count < 2): stays in legitimate Rest (0 FP!)
                    //   - Structured world: 4D reciprocal modulation M=[ten, lp, sat, ap] drives
                    //     organic sleep/wake waves across Concrete -> Compositional/Inverse ->
                    //     2nd-Order Meta-Operators & Tethered Subspace Re-Framing -> Rest!
                    // =========================================================================
                    b.wlc_tick += 1ULL;
                    // Heterogeneous fatigue recovery across assemblies & operators
                    for (size_t k = 0; k < K; ++k) {
                        const float tau = 0.93f + 0.055f * static_cast<float>((k * 7u + 3u) % 11u) / 11.0f;
                        b.asm_wlc_fatigue[k] *= tau;
                    }
                    for (uint32_t m = 0; m < b.op_node_count; ++m) b.op_fatigue[m] *= 0.96f;

                    float& m_ten = b.m_endo[0];
                    float& m_lp  = b.m_endo[1];
                    float& m_sat = b.m_endo[2];
                    float& m_ap  = b.m_endo[3];
                    const float has_struct = (b.op_node_count >= 2u && K >= 3u) ? 1.0f : 0.0f;
                    const float has_synth  = (b.synth_count > 0u) ? 1.0f : 0.0f;

                    // C09 (I76+I77): Extract Bilinear Domain-Coupled Operators (u_m v_m^T) & Gauge-Invariant Commutator J[m,n]
                    // Runs ONLY during genuine silence (sensory_drive_ema < 0.25f) using stationary c09_raw_obs!
                    if (cfg_.c09_func_geom && b.bilin_dirty && b.sensory_drive_ema < 0.25f && b.c09_raw_obs.size() >= 10u) {
                        b.bilin_dirty = 0u;
                        const size_t Ntr = b.c09_raw_obs.size();
                        std::vector<float> X_prev(Ntr * kCDim, 0.0f);
                        std::vector<float> D_orth(Ntr * kCDim, 0.0f);
                        std::vector<uint8_t> valid_tr(Ntr, 0u);
                        size_t n_valid = 0u;
                        // PI Concern 2: Iterate in strict oldest->newest chronological order even after ring-buffer wrap!
                        const size_t raw_start = (Ntr == ContextBank::kMaxObsTransitions)
                            ? (b.c09_raw_cursor % ContextBank::kMaxObsTransitions) : 0u;
                        for (size_t k_ord = 0; k_ord < Ntr; ++k_ord) {
                            const size_t i = (raw_start + k_ord) % Ntr;
                            const auto& ot = b.c09_raw_obs[i];
                            if (ot.is_observed == 0u) continue;
                            if (seq_cap > 0ULL && ot.dst_seq > seq_cap) continue;
                            const float p = dot_n(ot.delta, ot.x_prev, kCDim);
                            float dor[kCDim]{};
                            for (uint32_t d = 0; d < kCDim; ++d) dor[d] = ot.delta[d] - p * ot.x_prev[d];
                            if (norm_n(dor, kCDim) < 0.15f) continue;
                            normalize_n(dor, kCDim);
                            std::memcpy(&X_prev[i * kCDim], ot.x_prev, sizeof(float) * kCDim);
                            std::memcpy(&D_orth[i * kCDim], dor, sizeof(float) * kCDim);
                            valid_tr[i] = 1u;
                            ++n_valid;
                        }
                        if (n_valid >= 10u) {
                            // Build 64x64 empirical cross-covariance C = (1/n_valid) sum_i d_orth_i x_prev_i^T
                            float C_mat[kCDim * kCDim]{};
                            const float inv_n = 1.0f / static_cast<float>(n_valid);
                            for (size_t i = 0; i < Ntr; ++i) {
                                if (!valid_tr[i]) continue;
                                const float* dp = &D_orth[i * kCDim];
                                const float* xp = &X_prev[i * kCDim];
                                for (uint32_t r = 0; r < kCDim; ++r) {
                                    const float dr = dp[r] * inv_n;
                                    float* row = &C_mat[r * kCDim];
                                    for (uint32_t c = 0; c < kCDim; ++c) row[c] += dr * xp[c];
                                }
                            }
                            const float ginibre_edge = 2.0f / std::sqrt(static_cast<float>(n_valid * kCDim));
                            const float sigma_gate = 1.28f * ginibre_edge;
                            uint32_t new_cnt = 0u;
                            ContextBank::BilinOpNode new_ops[ContextBank::kMaxBilinOps]{};
                            for (uint32_t m = 0; m < ContextBank::kMaxBilinOps; ++m) {
                                float v[kCDim]{}, u[kCDim]{};
                                // Deterministic seed vector for power iteration
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    v[d] = std::sin(static_cast<float>((m + 1u) * 17u + d * 7u) * 0.314159f);
                                }
                                normalize_n(v, kCDim);
                                float sig = 0.0f;
                                for (int it = 0; it < 18; ++it) {
                                    // u = C v
                                    for (uint32_t r = 0; r < kCDim; ++r) u[r] = dot_n(&C_mat[r * kCDim], v, kCDim);
                                    sig = norm_n(u, kCDim);
                                    if (sig < 1e-7f) break;
                                    normalize_n(u, kCDim);
                                    // v = C^T u
                                    std::memset(v, 0, sizeof(v));
                                    for (uint32_t r = 0; r < kCDim; ++r) {
                                        const float ur = u[r];
                                        const float* row = &C_mat[r * kCDim];
                                        for (uint32_t c = 0; c < kCDim; ++c) v[c] += ur * row[c];
                                    }
                                    sig = norm_n(v, kCDim);
                                    if (sig < 1e-7f) break;
                                    normalize_n(v, kCDim);
                                }
                                if (sig < sigma_gate) break; // Null-world safe!
                                // Deflate C <- C - sig * u v^T
                                for (uint32_t r = 0; r < kCDim; ++r) {
                                    const float su = sig * u[r];
                                    float* row = &C_mat[r * kCDim];
                                    for (uint32_t c = 0; c < kCDim; ++c) row[c] -= su * v[c];
                                }
                                // Count empirical support and build 256D tangential effect u_eff_256
                                uint32_t sup = 0u;
                                float u256[V4_DIM]{};
                                float best_a = -1.0f, best_b = -1.0f;
                                uint64_t sa = 0ULL, da = 0ULL, sb = 0ULL, db = 0ULL;
                                for (size_t i = 0; i < Ntr; ++i) {
                                    if (!valid_tr[i]) continue;
                                    const float av = dot_n(&X_prev[i * kCDim], v, kCDim);
                                    const float au = dot_n(&D_orth[i * kCDim], u, kCDim);
                                    const float prod = av * au;
                                    if (prod > 0.04f) {
                                        ++sup;
                                        for (uint32_t d = 0; d < V4_DIM; ++d) {
                                            u256[d] += av * b.c09_raw_obs[i].z_delta_256[d];
                                        }
                                        if (prod > best_a) {
                                            best_b = best_a; sb = sa; db = da;
                                            best_a = prod; sa = b.c09_raw_obs[i].src_seq; da = b.c09_raw_obs[i].dst_seq;
                                        } else if (prod > best_b) {
                                            best_b = prod; sb = b.c09_raw_obs[i].src_seq; db = b.c09_raw_obs[i].dst_seq;
                                        }
                                    }
                                }
                                if (sup < 3u) continue;
                                normalize_n(u256, V4_DIM);
                                auto& bo = new_ops[new_cnt];
                                if (cfg_.c09_op_sham) {
                                    rand_unit_vec(sham_rng_, bo.v_dom, kCDim);
                                    rand_unit_vec(sham_rng_, bo.u_eff, kCDim);
                                    rand_unit_vec(sham_rng_, bo.u_eff_256, V4_DIM);
                                } else {
                                    std::memcpy(bo.v_dom, v, sizeof(bo.v_dom));
                                    std::memcpy(bo.u_eff, u, sizeof(bo.u_eff));
                                    std::memcpy(bo.u_eff_256, u256, sizeof(bo.u_eff_256));
                                }
                                bo.sigma = sig;
                                bo.mp_ratio = sig / v4_maxf(1e-6f, ginibre_edge);
                                bo.phi_w = 1.0f;
                                bo.support_count = sup;
                                bo.op_id = b.next_op_id++;
                                bo.top_src_seq_a = sa; bo.top_dst_seq_a = da;
                                bo.top_src_seq_b = sb; bo.top_dst_seq_b = db;
                                bo.is_observed = 0u; // STRICT non-circularity invariant!
                                bo.active = 1u;
                                ++new_cnt;
                            }
                            if (new_cnt > 0u) {
                                // C09 (I80+I83): Polar/Procrustes Partial-Isometry Covariant Parallel Transport
                                // across Stage-1 basis evolution V_old -> V_new:
                                //   R = V_new^T V_old = U Sigma V^T,  P = U_keep V_keep^T (sigma > 0.25),
                                //   Q_new = P Q_old P^T  (exact partial isometry: ||Q_new||_F <= ||Q_old||_F,
                                //   zero O(sigma^{-2T}) scale blowup across lifelong eras),
                                //   tau_grass = 1 - ||Pi_keep Q_old Pi_keep||_F^2 / ||Q_old||_F^2.
                                const uint32_t old_cnt = std::min<uint32_t>(b.bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
                                if (!cfg_.c09_op_sham && old_cnt >= 2u && new_cnt >= 2u && b.meta_phi_count > 0u) {
                                    float R_ov[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{}; // [new_cnt x old_cnt]
                                    for (uint32_t a = 0; a < new_cnt; ++a)
                                        for (uint32_t c = 0; c < old_cnt; ++c)
                                            R_ov[a * old_cnt + c] = dot_n(new_ops[a].v_dom, b.bilin_ops[c].v_dom, kCDim);
                                    float P_iso[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{}; // [new_cnt x old_cnt]
                                    float Pi_keep[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{}; // [old_cnt x old_cnt]
                                    const uint32_t kept = polar_partial_isometry_small(R_ov, new_cnt, old_cnt, 0.25f, P_iso, Pi_keep);
                                    if (kept > 0u) {
                                        for (uint32_t mp = 0; mp < b.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
                                            auto& mo = b.meta_phi_ops[mp];
                                            if (!mo.active) continue;
                                            float Q_new[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{};
                                            for (uint32_t a = 0; a < new_cnt; ++a) {
                                                for (uint32_t c = 0; c < new_cnt; ++c) {
                                                    double s = 0.0;
                                                    for (uint32_t i = 0; i < old_cnt; ++i)
                                                        for (uint32_t j = 0; j < old_cnt; ++j)
                                                            s += static_cast<double>(P_iso[a * old_cnt + i]) *
                                                                 static_cast<double>(mo.Q_form[i * ContextBank::kMaxBilinOps + j]) *
                                                                 static_cast<double>(P_iso[c * old_cnt + j]);
                                                    Q_new[a * ContextBank::kMaxBilinOps + c] = v4_clamp(static_cast<float>(s), -5.0f, 5.0f);
                                                }
                                            }
                                            // Self-monitored Grassmannian curvature tau_grass = 1 - ||Pi Q_old Pi||_F^2 / ||Q_old||_F^2
                                            double q_norm2 = 0.0, proj_norm2 = 0.0;
                                            for (uint32_t i = 0; i < old_cnt; ++i) {
                                                for (uint32_t j = 0; j < old_cnt; ++j) {
                                                    const double qij = static_cast<double>(mo.Q_form[i * ContextBank::kMaxBilinOps + j]);
                                                    q_norm2 += qij * qij;
                                                    double pr = 0.0;
                                                    for (uint32_t p = 0; p < old_cnt; ++p)
                                                        for (uint32_t q = 0; q < old_cnt; ++q)
                                                            pr += static_cast<double>(Pi_keep[i * old_cnt + p]) *
                                                                  static_cast<double>(mo.Q_form[p * ContextBank::kMaxBilinOps + q]) *
                                                                  static_cast<double>(Pi_keep[q * old_cnt + j]);
                                                    proj_norm2 += pr * pr;
                                                }
                                            }
                                            const double tau_g = (q_norm2 > 1e-12) ? (1.0 - proj_norm2 / q_norm2) : 0.0;
                                            std::memcpy(mo.Q_form, Q_new, sizeof(mo.Q_form));
                                            mo.trans_loss = v4_clamp(static_cast<float>(tau_g), 0.0f, 1.0f);
                                            stats_.c09_covariant_transports += 1ULL;
                                        }
                                    } else {
                                        // Complete orthogonal subspace drift (kept == 0): invalidate stale-basis Q_form cleanly!
                                        for (uint32_t mp = 0; mp < b.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
                                            auto& mo = b.meta_phi_ops[mp];
                                            mo.active = 0u;
                                            std::memset(mo.Q_form, 0, sizeof(mo.Q_form));
                                            mo.trans_loss = 1.0f;
                                        }
                                    }
                                } else if (!cfg_.c09_op_sham && old_cnt < 2u && b.meta_phi_count > 0u) {
                                    // Previous Stage-1 rank dropped < 2; clear stale Meta-Phi before replacing basis
                                    for (uint32_t mp = 0; mp < b.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
                                        auto& mo = b.meta_phi_ops[mp];
                                        mo.active = 0u;
                                        std::memset(mo.Q_form, 0, sizeof(mo.Q_form));
                                        mo.trans_loss = 1.0f;
                                    }
                                }
                                for (uint32_t m = 0; m < ContextBank::kMaxBilinOps; ++m) b.bilin_ops[m] = new_ops[m];
                                b.bilin_op_count = new_cnt;
                                b.c10_geom_basis_gen += 1ULL;
                                // B2: Invalidate cached geometric inquiry proposals whenever Stage-1 basis changes!
                                b.c09_blind_spot_active = 0u;
                                b.c09_blind_spot_score = 0.0f;
                                b.c10_bs_source_seq = 0ULL;
                                b.c10_bs_basis_gen = 0ULL;
                                b.c10_cf_hole_active = 0u;
                                b.c10_cf_hole_score = 0.0f;
                                b.c10_cf_source_seq = 0ULL;
                                b.c10_cf_basis_gen = 0ULL;
                                b.meta_phi_dirty = 1u;
                                if (b.c09_retro_archive.size() >= 24u) b.c09_retro_dirty = 1u;
                                std::memset(b.comm_J, 0, sizeof(b.comm_J));
                                for (uint32_t m = 0; m < new_cnt; ++m) {
                                    for (uint32_t n = 0; n < new_cnt; ++n) {
                                        b.comm_J[m * ContextBank::kMaxBilinOps + n] =
                                            dot_n(b.bilin_ops[n].v_dom, b.bilin_ops[m].u_eff, kCDim);
                                    }
                                }
                                c08_acted = true;
                                bank_version_.fetch_add(1ULL, std::memory_order_release);
                            } else if (b.bilin_op_count >= 2u) {
                                // B2: c09_raw_obs changed without replacing Stage-1 basis; re-evaluate I88/I96 so stale cues clear!
                                b.meta_phi_dirty = 1u;
                            }
                        }
                    }

                    // C09 (V4SF v13.1, I79+I84): Live Stage-2 Meta-Phi Nonlinear Extraction on Phi^(1) (x) Phi^(1)!
                    // Runs ONLY during genuine silence (sensory_drive_ema < 0.25f) after Stage-1 bilinear ops mature (M >= 2).
                    // Uses EXACT Gram-Schmidt OLS residualization (R_res _|_ span(1, Phi^(1))) so zero Stage-1 linear/cone
                    // signal leaks into Stage-2, plus rectangular Ginibre (1.50x) + deflated split-half OOF t-gate (t >= 2.5)!
                    if (cfg_.c09_func_geom && b.meta_phi_dirty && b.sensory_drive_ema < 0.25f &&
                        b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 14u) {
                        b.meta_phi_dirty = 0u;
                        const uint32_t M_s1 = std::min<uint32_t>(b.bilin_op_count, 4u); // top-4 Stage-1 ops -> compact P_dim <= 10!
                        const uint32_t P_dim = (M_s1 * (M_s1 + 1u)) / 2u; // <= 10
                        const size_t Ntr = b.c09_raw_obs.size();
                        std::vector<float> D_raw;
                        std::vector<float> Phi_raw;
                        std::vector<size_t> idx_map;
                        D_raw.reserve(Ntr * kCDim);
                        Phi_raw.reserve(Ntr * M_s1);
                        idx_map.reserve(Ntr);
                        // PI Concern 2: Iterate in strict oldest->newest chronological order even after ring-buffer wrap!
                        const size_t raw_start = (Ntr == ContextBank::kMaxObsTransitions)
                            ? (b.c09_raw_cursor % ContextBank::kMaxObsTransitions) : 0u;
                        uint64_t max_eligible_seq = 0ULL;
                        for (size_t k_ord = 0; k_ord < Ntr; ++k_ord) {
                            const size_t i = (raw_start + k_ord) % Ntr;
                            const auto& ot = b.c09_raw_obs[i];
                            if (ot.is_observed == 0u) continue;
                            if (seq_cap > 0ULL && ot.dst_seq > seq_cap) continue;
                            const float pr = dot_n(ot.delta, ot.x_prev, kCDim);
                            float dor[kCDim]{};
                            for (uint32_t d = 0; d < kCDim; ++d) dor[d] = ot.delta[d] - pr * ot.x_prev[d];
                            if (norm_n(dor, kCDim) < 0.15f) continue;
                            normalize_n(dor, kCDim);
                            for (uint32_t d = 0; d < kCDim; ++d) D_raw.push_back(dor[d]);
                            for (uint32_t m = 0; m < M_s1; ++m) {
                                const float pm = b.bilin_ops[m].active ? dot_n(b.bilin_ops[m].v_dom, ot.x_prev, kCDim) : 0.0f;
                                Phi_raw.push_back(pm);
                            }
                            if (ot.dst_seq > max_eligible_seq) max_eligible_seq = ot.dst_seq;
                            idx_map.push_back(i);
                        }
                        const size_t Nv = idx_map.size();
                        if (Nv >= 14u && P_dim >= 3u) {
                            // Build orthonormal basis Q_lin [1 + M_s1 columns, each length Nv] via Modified Gram-Schmidt
                            // to perform EXACT OLS residualization R_res _|_ span(1, Phi^(1)) (zero linear/cone leakage!)
                            const uint32_t K_lin = 1u + M_s1;
                            std::vector<std::vector<double>> Q_lin;
                            Q_lin.reserve(K_lin);
                            for (uint32_t col = 0; col < K_lin; ++col) {
                                std::vector<double> q(Nv, 0.0);
                                if (col == 0u) {
                                    for (size_t i = 0; i < Nv; ++i) q[i] = 1.0;
                                } else {
                                    const uint32_t m = col - 1u;
                                    for (size_t i = 0; i < Nv; ++i) q[i] = static_cast<double>(Phi_raw[i * M_s1 + m]);
                                }
                                for (const auto& prev_q : Q_lin) {
                                    double dp = 0.0;
                                    for (size_t i = 0; i < Nv; ++i) dp += q[i] * prev_q[i];
                                    for (size_t i = 0; i < Nv; ++i) q[i] -= dp * prev_q[i];
                                }
                                double n2 = 0.0;
                                for (size_t i = 0; i < Nv; ++i) n2 += q[i] * q[i];
                                if (n2 > 1e-10) {
                                    const double inv = 1.0 / std::sqrt(n2);
                                    for (size_t i = 0; i < Nv; ++i) q[i] *= inv;
                                    Q_lin.push_back(std::move(q));
                                }
                            }
                            // Project out span(Q_lin) from D_raw -> exact Stage-1 OLS residual R_res!
                            std::vector<float> R_res(Nv * kCDim, 0.0f);
                            for (uint32_t d = 0; d < kCDim; ++d) {
                                std::vector<double> col_d(Nv, 0.0);
                                for (size_t i = 0; i < Nv; ++i) col_d[i] = static_cast<double>(D_raw[i * kCDim + d]);
                                for (const auto& q : Q_lin) {
                                    double dp = 0.0;
                                    for (size_t i = 0; i < Nv; ++i) dp += col_d[i] * q[i];
                                    for (size_t i = 0; i < Nv; ++i) col_d[i] -= dp * q[i];
                                }
                                for (size_t i = 0; i < Nv; ++i) R_res[i * kCDim + d] = static_cast<float>(col_d[i]);
                            }
                            // Row-normalize R_res and build centered/standardized P_feat = Phi^(1) (x) Phi^(1)
                            std::vector<float> P_feat(Nv * P_dim, 0.0f);
                            for (size_t i = 0; i < Nv; ++i) {
                                normalize_n(&R_res[i * kCDim], kCDim);
                                uint32_t p = 0u;
                                for (uint32_t a = 0; a < M_s1; ++a)
                                    for (uint32_t c = a; c < M_s1; ++c)
                                        P_feat[i * P_dim + p++] = Phi_raw[i * M_s1 + a] * Phi_raw[i * M_s1 + c];
                            }
                            // Center, standardize columns, and unit-normalize pairwise product rows
                            std::vector<float> p_mean(P_dim, 0.0f), p_std(P_dim, 0.0f);
                            for (size_t i = 0; i < Nv; ++i)
                                for (uint32_t p = 0; p < P_dim; ++p) p_mean[p] += P_feat[i * P_dim + p] / static_cast<float>(Nv);
                            for (size_t i = 0; i < Nv; ++i)
                                for (uint32_t p = 0; p < P_dim; ++p) {
                                    const float df = P_feat[i * P_dim + p] - p_mean[p];
                                    p_std[p] += df * df / static_cast<float>(Nv);
                                }
                            for (uint32_t p = 0; p < P_dim; ++p) p_std[p] = std::sqrt(p_std[p]) + 1e-6f;
                            for (size_t i = 0; i < Nv; ++i) {
                                float* row = &P_feat[i * P_dim];
                                for (uint32_t p = 0; p < P_dim; ++p) row[p] = (row[p] - p_mean[p]) / p_std[p];
                                normalize_n(row, P_dim);
                            }
                            // Cross-covariance C2 [64 x P_dim]
                            std::vector<float> C2(kCDim * P_dim, 0.0f);
                            const float inv_nv = 1.0f / static_cast<float>(Nv);
                            for (size_t i = 0; i < Nv; ++i) {
                                const float* rr = &R_res[i * kCDim];
                                const float* pp = &P_feat[i * P_dim];
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    const float rd = rr[d] * inv_nv;
                                    float* crow = &C2[d * P_dim];
                                    for (uint32_t p = 0; p < P_dim; ++p) crow[p] += rd * pp[p];
                                }
                            }
                            const float rect_gin = (std::sqrt(static_cast<float>(kCDim)) + std::sqrt(static_cast<float>(P_dim))) /
                                                   std::sqrt(static_cast<float>(Nv) * static_cast<float>(kCDim) * static_cast<float>(P_dim));
                            const float gate2 = 1.50f * rect_gin;
                            // Precompute earlier-half cross-covariance C2_A ONCE and deflate alongside C2 so rank k>=1
                            // is validated strictly against its own residual (independent deterministic seed!).
                            std::vector<float> C2_A(kCDim * P_dim, 0.0f);
                            const size_t nA = Nv / 2u;
                            if (Nv >= 24u) {
                                const float inv_nA = 1.0f / static_cast<float>(std::max<size_t>(1u, nA));
                                for (size_t i = 0; i < nA; ++i) {
                                    const float* rr = &R_res[i * kCDim];
                                    const float* pp = &P_feat[i * P_dim];
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const float rd = rr[d] * inv_nA;
                                        float* crow = &C2_A[d * P_dim];
                                        for (uint32_t p = 0; p < P_dim; ++p) crow[p] += rd * pp[p];
                                    }
                                }
                            }
                            for (uint32_t k = 0; k < 2u; ++k) {
                                float w_p[36]{}, u_m[kCDim]{};
                                for (uint32_t p = 0; p < P_dim; ++p) w_p[p] = std::cos(static_cast<float>((k + 1u) * 13u + p * 5u) * 0.41f);
                                normalize_n(w_p, P_dim);
                                float sig2 = 0.0f;
                                for (int it = 0; it < 16; ++it) {
                                    for (uint32_t d = 0; d < kCDim; ++d) u_m[d] = dot_n(&C2[d * P_dim], w_p, P_dim);
                                    sig2 = norm_n(u_m, kCDim);
                                    if (sig2 < 1e-7f) break;
                                    normalize_n(u_m, kCDim);
                                    std::memset(w_p, 0, sizeof(float) * P_dim);
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const float ud = u_m[d];
                                        const float* crow = &C2[d * P_dim];
                                        for (uint32_t p = 0; p < P_dim; ++p) w_p[p] += ud * crow[p];
                                    }
                                    sig2 = norm_n(w_p, P_dim);
                                    if (sig2 < 1e-7f) break;
                                    normalize_n(w_p, P_dim);
                                }
                                if (sig2 < gate2) break;
                                // C09 (I84): Self-calibrated prospective temporal split-half OOF validation (deflated per rank k!).
                                if (Nv >= 24u) {
                                    float wA[36]{}, uA[kCDim]{};
                                    for (uint32_t p = 0; p < P_dim; ++p) wA[p] = std::sin(static_cast<float>((k + 1u) * 19u + p * 7u) * 0.37f);
                                    normalize_n(wA, P_dim);
                                    float sigA = 0.0f;
                                    for (int it = 0; it < 16; ++it) {
                                        for (uint32_t d = 0; d < kCDim; ++d) uA[d] = dot_n(&C2_A[d * P_dim], wA, P_dim);
                                        sigA = norm_n(uA, kCDim);
                                        if (sigA < 1e-7f) break;
                                        normalize_n(uA, kCDim);
                                        std::memset(wA, 0, sizeof(float) * P_dim);
                                        for (uint32_t d = 0; d < kCDim; ++d) {
                                            const float ud = uA[d];
                                            const float* crow = &C2_A[d * P_dim];
                                            for (uint32_t p = 0; p < P_dim; ++p) wA[p] += ud * crow[p];
                                        }
                                        sigA = norm_n(wA, P_dim);
                                        if (sigA < 1e-7f) break;
                                        normalize_n(wA, P_dim);
                                    }
                                    double sumB = 0.0, sumB2 = 0.0;
                                    size_t nB = 0u;
                                    for (size_t i = nA; i < Nv; ++i) {
                                        const double prod = static_cast<double>(dot_n(&R_res[i * kCDim], uA, kCDim)) *
                                                            static_cast<double>(dot_n(&P_feat[i * P_dim], wA, P_dim));
                                        sumB += prod;
                                        sumB2 += prod * prod;
                                        ++nB;
                                    }
                                    const double meanB = (nB > 1u) ? (sumB / static_cast<double>(nB)) : 0.0;
                                    const double varB = (nB > 1u) ? std::max(1e-12, (sumB2 / static_cast<double>(nB)) - meanB * meanB) : 1.0;
                                    const double t_oof = meanB / std::sqrt(varB / static_cast<double>(std::max<size_t>(1u, nB)));
                                    if (t_oof < 2.5) break;
                                    // Deflate C2_A so k == 1 is validated strictly against its own residual!
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const float suA = sigA * uA[d];
                                        float* crow = &C2_A[d * P_dim];
                                        for (uint32_t p = 0; p < P_dim; ++p) crow[p] -= suA * wA[p];
                                    }
                                }
                                // Deflate C2
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    const float su = sig2 * u_m[d];
                                    float* crow = &C2[d * P_dim];
                                    for (uint32_t p = 0; p < P_dim; ++p) crow[p] -= su * w_p[p];
                                }
                                // Check empirical support & build 256D tangential u_meta_256
                                uint32_t sup2 = 0u;
                                float u256_m[V4_DIM]{};
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float ap = dot_n(&P_feat[i * P_dim], w_p, P_dim);
                                    const float au = dot_n(&R_res[i * kCDim], u_m, kCDim);
                                    if (ap * au > 0.04f) {
                                        ++sup2;
                                        for (uint32_t d = 0; d < V4_DIM; ++d)
                                            u256_m[d] += ap * b.c09_raw_obs[idx_map[i]].z_delta_256[d];
                                    }
                                }
                                if (sup2 < 5u) continue;
                                normalize_n(u256_m, V4_DIM);
                                // Avoid duplicating an already-transported MetaPhiNode with same u_meta
                                bool dup_m = false;
                                for (uint32_t em = 0; em < b.meta_phi_count && em < ContextBank::kMaxMetaPhiOps; ++em) {
                                    if (b.meta_phi_ops[em].active && std::fabs(dot_n(b.meta_phi_ops[em].u_meta, u_m, kCDim)) >= 0.80f) {
                                        dup_m = true; break;
                                    }
                                }
                                if (dup_m) continue;
                                uint32_t mslot = b.meta_phi_count;
                                if (mslot >= ContextBank::kMaxMetaPhiOps) {
                                    mslot = 0u;
                                    for (uint32_t em = 1u; em < ContextBank::kMaxMetaPhiOps; ++em)
                                        if (b.meta_phi_ops[em].sigma < b.meta_phi_ops[mslot].sigma) mslot = em;
                                } else {
                                    b.meta_phi_count += 1u;
                                }
                                auto& mo = b.meta_phi_ops[mslot];
                                mo = ContextBank::MetaPhiNode{};
                                uint32_t pidx = 0u;
                                for (uint32_t a = 0; a < M_s1; ++a) {
                                    for (uint32_t c = a; c < M_s1; ++c) {
                                        const float wv = w_p[pidx++];
                                        if (a == c) {
                                            mo.Q_form[a * ContextBank::kMaxBilinOps + c] = wv;
                                        } else {
                                            mo.Q_form[a * ContextBank::kMaxBilinOps + c] = 0.5f * wv;
                                            mo.Q_form[c * ContextBank::kMaxBilinOps + a] = 0.5f * wv;
                                        }
                                    }
                                }
                                if (cfg_.c09_op_sham) {
                                    rand_unit_vec(sham_rng_, mo.u_meta, kCDim);
                                    rand_unit_vec(sham_rng_, mo.u_meta_256, V4_DIM);
                                } else {
                                    std::memcpy(mo.u_meta, u_m, sizeof(mo.u_meta));
                                    std::memcpy(mo.u_meta_256, u256_m, sizeof(mo.u_meta_256));
                                }
                                mo.sigma = sig2;
                                mo.mp_ratio = sig2 / v4_maxf(1e-6f, rect_gin);
                                mo.op_id = b.next_op_id++;
                                mo.is_observed = 0u; // STRICT non-circularity invariant!
                                mo.active = 1u;
                                b.c10_geom_basis_gen += 1ULL;
                                c08_acted = true;
                                bank_version_.fetch_add(1ULL, std::memory_order_release);
                            }
                            // C10 (I88): Full-Tower Residualization + Anisotropy- & AR(1)-Invariant Blind-Spot Monitor!
                            // 1) Project R_res orthogonal to ALL active Stage-2 meta_phi_ops (so solved conjunctive laws never re-trigger!)
                            // 2) Exact anisotropic trace-moment z_aniso = (||g||^2 - tr(Cx)) / sqrt(2*tr(Cx^2))
                            // 3) Circular-shift temporal permutation z_circ (B=24 shifts, defeating AR(1) autocorrelation & anisotropic cones!)
                            // B2: Only direct-observed banks (scope_bucket == 1u) with valid provenance (max_eligible_seq > 0) may activate!
                            if (!cfg_.c09_op_sham && b.scope_bucket == 1u && max_eligible_seq > 0ULL && Nv >= 32u) {
                                std::vector<float> R_bs = R_res;
                                // Full-tower residualization against active Stage-2 meta_phi_ops
                                if (b.meta_phi_count > 0u) {
                                    std::vector<std::vector<double>> s2_cols;
                                    for (uint32_t mp = 0; mp < b.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
                                        const auto& mo = b.meta_phi_ops[mp];
                                        if (!mo.active || mo.is_observed != 0u) continue;
                                        std::vector<double> col(Nv, 0.0);
                                        for (size_t i = 0; i < Nv; ++i) {
                                            double qv = 0.0;
                                            for (uint32_t a = 0; a < M_s1; ++a)
                                                for (uint32_t c = 0; c < M_s1; ++c)
                                                    qv += static_cast<double>(Phi_raw[i * M_s1 + a]) *
                                                          static_cast<double>(mo.Q_form[a * ContextBank::kMaxBilinOps + c]) *
                                                          static_cast<double>(Phi_raw[i * M_s1 + c]);
                                            col[i] = qv;
                                        }
                                        // MGS orthogonalize col against previous s2_cols + intercept
                                        double cmu = 0.0;
                                        for (size_t i = 0; i < Nv; ++i) cmu += col[i] / static_cast<double>(Nv);
                                        for (size_t i = 0; i < Nv; ++i) col[i] -= cmu;
                                        for (const auto& prev_c : s2_cols) {
                                            double pr = 0.0;
                                            for (size_t i = 0; i < Nv; ++i) pr += col[i] * prev_c[i];
                                            for (size_t i = 0; i < Nv; ++i) col[i] -= pr * prev_c[i];
                                        }
                                        double cnm = 0.0;
                                        for (size_t i = 0; i < Nv; ++i) cnm += col[i] * col[i];
                                        cnm = std::sqrt(cnm);
                                        if (cnm > 1e-7) {
                                            for (size_t i = 0; i < Nv; ++i) col[i] /= cnm;
                                            for (uint32_t d = 0; d < kCDim; ++d) {
                                                double pr = 0.0;
                                                for (size_t i = 0; i < Nv; ++i) pr += col[i] * static_cast<double>(R_bs[i * kCDim + d]);
                                                for (size_t i = 0; i < Nv; ++i) R_bs[i * kCDim + d] -= static_cast<float>(pr * col[i]);
                                            }
                                            s2_cols.push_back(std::move(col));
                                        }
                                    }
                                }
                                float C_rr[kCDim * kCDim]{};
                                const float inv_nv2 = 1.0f / static_cast<float>(Nv);
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float* rr = &R_bs[i * kCDim];
                                    for (uint32_t a = 0; a < kCDim; ++a) {
                                        const float ra = rr[a] * inv_nv2;
                                        float* crow = &C_rr[a * kCDim];
                                        for (uint32_t c = 0; c < kCDim; ++c) crow[c] += ra * rr[c];
                                    }
                                }
                                double tr_c = 0.0;
                                for (uint32_t d = 0; d < kCDim; ++d) tr_c += static_cast<double>(C_rr[d * kCDim + d]);
                                float u_bs[kCDim]{};
                                for (uint32_t d = 0; d < kCDim; ++d) u_bs[d] = std::sin(static_cast<float>(d * 11u + 3u) * 0.29f);
                                normalize_n(u_bs, kCDim);
                                float lam_max = 0.0f;
                                for (int it = 0; it < 18; ++it) {
                                    float nxt[kCDim]{};
                                    for (uint32_t a = 0; a < kCDim; ++a) nxt[a] = dot_n(&C_rr[a * kCDim], u_bs, kCDim);
                                    lam_max = norm_n(nxt, kCDim);
                                    if (lam_max < 1e-8f) break;
                                    normalize_n(nxt, kCDim);
                                    std::memcpy(u_bs, nxt, sizeof(u_bs));
                                }
                                const double gamma = static_cast<double>(kCDim) / static_cast<double>(Nv);
                                const double lam_mp = (tr_c / static_cast<double>(kCDim)) * (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
                                const float mp_rat = (lam_mp > 1e-9) ? static_cast<float>(static_cast<double>(lam_max) / lam_mp) : 0.0f;
                                // Stabilized log-residual energy q_i along u_bs
                                std::vector<double> r_pr(Nv, 0.0), q_en(Nv, 0.0);
                                double r_var = 0.0;
                                for (size_t i = 0; i < Nv; ++i) {
                                    r_pr[i] = static_cast<double>(dot_n(&R_bs[i * kCDim], u_bs, kCDim));
                                    r_var += r_pr[i] * r_pr[i] / static_cast<double>(Nv);
                                }
                                const double eps_q = std::max(1e-4, 0.15 * r_var);
                                double q_mu = 0.0, q_v = 0.0;
                                for (size_t i = 0; i < Nv; ++i) {
                                    q_en[i] = std::log(r_pr[i] * r_pr[i] + eps_q);
                                    q_mu += q_en[i];
                                }
                                q_mu /= static_cast<double>(Nv);
                                for (size_t i = 0; i < Nv; ++i) { q_en[i] -= q_mu; q_v += q_en[i] * q_en[i]; }
                                const double q_sd = std::sqrt(q_v / static_cast<double>(Nv) + 1e-12);
                                for (size_t i = 0; i < Nv; ++i) q_en[i] /= q_sd;

                                // Standardized cue matrix Xz [Nv x kCDim]
                                double x_mu[kCDim]{}, x_sd[kCDim]{};
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float* xp = b.c09_raw_obs[idx_map[i]].x_prev;
                                    for (uint32_t d = 0; d < kCDim; ++d) x_mu[d] += static_cast<double>(xp[d]) / static_cast<double>(Nv);
                                }
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float* xp = b.c09_raw_obs[idx_map[i]].x_prev;
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const double df = static_cast<double>(xp[d]) - x_mu[d];
                                        x_sd[d] += df * df / static_cast<double>(Nv);
                                    }
                                }
                                for (uint32_t d = 0; d < kCDim; ++d) x_sd[d] = std::sqrt(x_sd[d] + 1e-12);
                                std::vector<float> Xz(Nv * kCDim, 0.0f);
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float* xp = b.c09_raw_obs[idx_map[i]].x_prev;
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        Xz[i * kCDim + d] = static_cast<float>((static_cast<double>(xp[d]) - x_mu[d]) / x_sd[d]);
                                }
                                // Cue-to-log-energy gradient g = (1/sqrt(Nv)) Xz^T q_en
                                double g_vec[kCDim]{};
                                double g_norm2 = 0.0;
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    double gd = 0.0;
                                    for (size_t i = 0; i < Nv; ++i) gd += q_en[i] * static_cast<double>(Xz[i * kCDim + d]);
                                    gd /= std::sqrt(static_cast<double>(Nv));
                                    g_vec[d] = gd;
                                    g_norm2 += gd * gd;
                                }
                                // Exact anisotropic trace-moment variance: Var(||g||^2) = 2 * tr(C_x^2)
                                float C_x[kCDim * kCDim]{};
                                for (size_t i = 0; i < Nv; ++i) {
                                    const float* xi = &Xz[i * kCDim];
                                    for (uint32_t a = 0; a < kCDim; ++a) {
                                        const float xa = xi[a] * inv_nv2;
                                        float* crow = &C_x[a * kCDim];
                                        for (uint32_t c = 0; c < kCDim; ++c) crow[c] += xa * xi[c];
                                    }
                                }
                                double tr_cx = 0.0, tr_cx2 = 0.0;
                                for (uint32_t a = 0; a < kCDim; ++a) {
                                    tr_cx += static_cast<double>(C_x[a * kCDim + a]);
                                    for (uint32_t c = 0; c < kCDim; ++c)
                                        tr_cx2 += static_cast<double>(C_x[a * kCDim + c]) * static_cast<double>(C_x[a * kCDim + c]);
                                }
                                const float z_aniso = static_cast<float>((g_norm2 - tr_cx) / std::sqrt(2.0 * tr_cx2 + 1e-12));

                                // Circular-shift temporal permutation null (B=24 shifts -> defeats AR(1) & anisotropic cones!)
                                float z_circ = 0.0f;
                                if (mp_rat > 1.25f && z_aniso > 3.2f) {
                                    constexpr int kBPerm = 24;
                                    double pv[kBPerm]{}, pmu = 0.0, pvr = 0.0;
                                    const size_t min_sh = std::max<size_t>(4u, Nv / 12u);
                                    const size_t span_sh = std::max<size_t>(1u, Nv - 2u * min_sh);
                                    for (int bp = 0; bp < kBPerm; ++bp) {
                                        const size_t sh = min_sh + (static_cast<size_t>(bp) * span_sh) / static_cast<size_t>(kBPerm);
                                        double gn2 = 0.0;
                                        for (uint32_t d = 0; d < kCDim; ++d) {
                                            double gd = 0.0;
                                            for (size_t i = 0; i < Nv; ++i)
                                                gd += q_en[(i + sh) % Nv] * static_cast<double>(Xz[i * kCDim + d]);
                                            gd /= std::sqrt(static_cast<double>(Nv));
                                            gn2 += gd * gd;
                                        }
                                        pv[bp] = gn2;
                                        pmu += gn2 / static_cast<double>(kBPerm);
                                    }
                                    for (int bp = 0; bp < kBPerm; ++bp)
                                        pvr += (pv[bp] - pmu) * (pv[bp] - pmu) / static_cast<double>(kBPerm - 1);
                                    z_circ = static_cast<float>((g_norm2 - pmu) / std::sqrt(pvr + 1e-12));
                                }

                                if (mp_rat > 1.25f && z_aniso > 3.2f && z_circ > 3.0f) {
                                    const uint8_t was_active = b.c09_blind_spot_active;
                                    float new_v[kCDim]{};
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        new_v[d] = static_cast<float>(g_vec[d] / x_sd[d]);
                                    normalize_n(new_v, kCDim);
                                    const bool novel_bs = (was_active == 0u) || (std::fabs(dot_n(b.c10_bs_v, new_v, kCDim)) < 0.70f);
                                    b.c09_blind_spot_active = 1u;
                                    b.c09_blind_spot_score = (mp_rat - 1.0f) * z_aniso;
                                    b.c10_bs_source_seq = max_eligible_seq;
                                    b.c10_bs_basis_gen = b.c10_geom_basis_gen;
                                    std::memcpy(b.c10_bs_u, u_bs, sizeof(b.c10_bs_u));
                                    std::memcpy(b.c10_bs_v, new_v, sizeof(b.c10_bs_v));
                                    // Exact 4-fold Hadamard lift of c10_bs_v (matching c09_raw_obs stationary Hadamard-64 coordinates!)
                                    float lifted[V4_DIM]{};
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const float val = 0.5f * b.c10_bs_v[d];
                                        lifted[d] = val;
                                        lifted[d + 64u] = val;
                                        lifted[d + 128u] = val;
                                        lifted[d + 192u] = val;
                                    }
                                    v4_normalize_safe(lifted, lifted, V4_DIM);
                                    std::memcpy(b.c10_bs_cue_256, lifted, sizeof(b.c10_bs_cue_256));
                                    // Only reset revisit satiation on a newly detected or geometrically distinct blind spot!
                                    if (novel_bs) b.c10_bs_revisits = 0u;
                                } else {
                                    b.c09_blind_spot_active = 0u;
                                    b.c09_blind_spot_score = 0.0f;
                                    b.c10_bs_source_seq = 0ULL;
                                    b.c10_bs_basis_gen = 0ULL;
                                }
                            } else {
                                b.c09_blind_spot_active = 0u;
                                b.c09_blind_spot_score = 0.0f;
                                b.c10_bs_source_seq = 0ULL;
                                b.c10_bs_basis_gen = 0ULL;
                            }
                            // C10 (I96): Pure-Silence Counterfactual Support-Hole Detector in Phi^(1) x Phi^(1)!
                            // Scans acquired bilinear operator pairs (m, n) for never-co-observed combinations
                            // (E[(p_m * p_n)^2] / (E[p_m^2]*E[p_n^2]) < 0.25) even when passive residual error is ZERO!
                            // B2: Only direct-observed banks (scope_bucket == 1u) with valid provenance (max_eligible_seq > 0) may activate!
                            if (!cfg_.c09_op_sham && b.scope_bucket == 1u && max_eligible_seq > 0ULL && M_s1 >= 2u && Nv >= 64u) {
                                float min_qjsr = 10.0f;
                                uint32_t best_m = 0u, best_n = 1u;
                                float best_pm = 0.7071f, best_pn = 0.7071f;
                                bool found_hole = false;
                                for (uint32_t m = 0; m < M_s1; ++m) {
                                    if (!b.bilin_ops[m].active || b.bilin_ops[m].mp_ratio < 1.35f) continue;
                                    for (uint32_t n = m + 1u; n < M_s1; ++n) {
                                        if (!b.bilin_ops[n].active || b.bilin_ops[n].mp_ratio < 1.35f) continue;
                                        double mu_m = 0.0, mu_n = 0.0;
                                        for (size_t i = 0; i < Nv; ++i) {
                                            mu_m += static_cast<double>(Phi_raw[i * M_s1 + m]);
                                            mu_n += static_cast<double>(Phi_raw[i * M_s1 + n]);
                                        }
                                        mu_m /= static_cast<double>(Nv);
                                        mu_n /= static_cast<double>(Nv);
                                        double vm = 0.0, vn = 0.0, cmn = 0.0;
                                        for (size_t i = 0; i < Nv; ++i) {
                                            const double pm = static_cast<double>(Phi_raw[i * M_s1 + m]) - mu_m;
                                            const double pn = static_cast<double>(Phi_raw[i * M_s1 + n]) - mu_n;
                                            vm += pm * pm / static_cast<double>(Nv);
                                            vn += pn * pn / static_cast<double>(Nv);
                                            cmn += pm * pn / static_cast<double>(Nv);
                                        }
                                        if (vm < 1e-8 || vn < 1e-8) continue;
                                        const double rho = cmn / std::sqrt(vm * vn);
                                        if (rho * rho > 0.85) continue;
                                        const double sm = std::sqrt(vm), sn = std::sqrt(vn);
                                        const double inv_sm = 1.0 / sm, inv_sn = 1.0 / sn;
                                        const double ort = std::sqrt(1.0 - rho * rho);
                                        const double inv_ort = 1.0 / ort;
                                        // Rotation-invariant 4-quadrant support-hole scan in whitened (u, w) plane!
                                        // Detects ANY unvisited corner (not just all-4-empty), enabling systematic
                                        // multi-corner exploration followed by automatic quiet once all 4 are covered!
                                        for (int k_ang = 0; k_ang < 6; ++k_ang) {
                                            const double th = static_cast<double>(k_ang) * (3.14159265358979323846 / 12.0);
                                            const double ct = std::cos(th), st = std::sin(th);
                                            double q_den[4]{0.0, 0.0, 0.0, 0.0};
                                            for (size_t i = 0; i < Nv; ++i) {
                                                const double u = (static_cast<double>(Phi_raw[i * M_s1 + m]) - mu_m) * inv_sm;
                                                const double w = ((static_cast<double>(Phi_raw[i * M_s1 + n]) - mu_n) * inv_sn - rho * u) * inv_ort;
                                                const double ur = u * ct + w * st;
                                                const double wr = -u * st + w * ct;
                                                const int qid = (ur >= 0.0 ? (wr >= 0.0 ? 0 : 3) : (wr >= 0.0 ? 1 : 2));
                                                q_den[qid] += (ur * wr) * (ur * wr) / static_cast<double>(Nv);
                                            }
                                            const float jsr_tot = static_cast<float>(q_den[0] + q_den[1] + q_den[2] + q_den[3]);
                                            if (jsr_tot < min_qjsr) {
                                                min_qjsr = jsr_tot;
                                                best_m = m;
                                                best_n = n;
                                                int best_q = 0;
                                                for (int qid = 1; qid < 4; ++qid)
                                                    if (q_den[qid] < q_den[best_q]) best_q = qid;
                                                // Exact diagonal of emptiest quadrant in rotated whitened plane,
                                                // mapped back via exact inverse whitening to (v_dom[m], v_dom[n])!
                                                const double q_ang = 0.7853981633974483 + static_cast<double>(best_q) * 1.5707963267948966;
                                                const double ur_t = std::cos(q_ang), wr_t = std::sin(q_ang);
                                                const double u_t  =  ur_t * ct - wr_t * st;
                                                const double w_t  =  ur_t * st + wr_t * ct;
                                                best_pm = static_cast<float>(sm * u_t);
                                                best_pn = static_cast<float>(sn * (rho * u_t + ort * w_t));
                                                found_hole = (jsr_tot < 0.25f);
                                            }
                                        }
                                    }
                                }
                                if (found_hole) {
                                    float v_cf[kCDim]{};
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        v_cf[d] = best_pm * b.bilin_ops[best_m].v_dom[d] + best_pn * b.bilin_ops[best_n].v_dom[d];
                                    normalize_n(v_cf, kCDim);
                                    float lifted_cf[V4_DIM]{};
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        const float val = 0.5f * v_cf[d];
                                        lifted_cf[d] = val; lifted_cf[d + 64u] = val;
                                        lifted_cf[d + 128u] = val; lifted_cf[d + 192u] = val;
                                    }
                                    v4_normalize_safe(lifted_cf, lifted_cf, V4_DIM);
                                    // Signed cosine check: opposite corners (-v_cf) count as NOVEL holes!
                                    const bool novel_cf = (b.c10_cf_hole_active == 0u) ||
                                                          (dot_n(b.c10_cf_cue_256, lifted_cf, V4_DIM) < 0.75f);
                                    b.c10_cf_hole_active = 1u;
                                    b.c10_cf_hole_score = v4_clamp(1.0f - min_qjsr, 0.0f, 1.0f);
                                    b.c10_cf_source_seq = max_eligible_seq;
                                    b.c10_cf_basis_gen = b.c10_geom_basis_gen;
                                    std::memcpy(b.c10_cf_cue_256, lifted_cf, sizeof(b.c10_cf_cue_256));
                                    if (novel_cf) b.c10_cf_revisits = 0u;
                                } else {
                                    b.c10_cf_hole_active = 0u;
                                    b.c10_cf_hole_score = 0.0f;
                                    b.c10_cf_source_seq = 0ULL;
                                    b.c10_cf_basis_gen = 0ULL;
                                }
                            } else {
                                b.c10_cf_hole_active = 0u;
                                b.c10_cf_hole_score = 0.0f;
                                b.c10_cf_source_seq = 0ULL;
                                b.c10_cf_basis_gen = 0ULL;
                            }
                        } else {
                            b.c09_blind_spot_active = 0u;
                            b.c09_blind_spot_score = 0.0f;
                            b.c10_bs_source_seq = 0ULL;
                            b.c10_bs_basis_gen = 0ULL;
                            b.c10_cf_hole_active = 0u;
                            b.c10_cf_hole_score = 0.0f;
                            b.c10_cf_source_seq = 0ULL;
                            b.c10_cf_basis_gen = 0ULL;
                        }
                    }

                    // C09 (I85): Live Retroactive Re-Interpretation of Archived Earlier-Era Memories!
                    // During genuine silence after Stage-1 basis expands/changes, re-project stored c09_retro_archive
                    // through the NEW Stage-1 lens using the exact same MGS OLS + 1.50x Ginibre + split-half OOF gate!
                    if (cfg_.c09_func_geom && !cfg_.c09_op_sham && b.c09_retro_dirty &&
                        b.sensory_drive_ema < 0.25f && b.bilin_op_count >= 2u && b.c09_retro_archive.size() >= 24u) {
                        b.c09_retro_dirty = 0u;
                        const uint32_t M_s1 = std::min<uint32_t>(b.bilin_op_count, 4u);
                        const uint32_t P_dim = (M_s1 * (M_s1 + 1u)) / 2u;
                        const size_t Ntr = b.c09_retro_archive.size();
                        std::vector<float> D_raw, Phi_raw;
                        std::vector<size_t> idx_map;
                        D_raw.reserve(Ntr * kCDim); Phi_raw.reserve(Ntr * M_s1); idx_map.reserve(Ntr);
                        // PI Concern 2 + C10 (I91): Sort stratified archive by dst_seq for strict oldest->newest chronological order!
                        std::vector<size_t> arch_ord(Ntr);
                        for (size_t k_ord = 0; k_ord < Ntr; ++k_ord) arch_ord[k_ord] = k_ord;
                        std::sort(arch_ord.begin(), arch_ord.end(), [&](size_t a, size_t b_idx) {
                            return b.c09_retro_archive[a].dst_seq < b.c09_retro_archive[b_idx].dst_seq;
                        });
                        for (size_t k_ord = 0; k_ord < Ntr; ++k_ord) {
                            const size_t i = arch_ord[k_ord];
                            const auto& ot = b.c09_retro_archive[i];
                            if (ot.is_observed == 0u) continue;
                            if (seq_cap > 0ULL && ot.dst_seq > seq_cap) continue;
                            const float pr = dot_n(ot.delta, ot.x_prev, kCDim);
                            float dor[kCDim]{};
                            for (uint32_t d = 0; d < kCDim; ++d) dor[d] = ot.delta[d] - pr * ot.x_prev[d];
                            if (norm_n(dor, kCDim) < 0.15f) continue;
                            normalize_n(dor, kCDim);
                            for (uint32_t d = 0; d < kCDim; ++d) D_raw.push_back(dor[d]);
                            for (uint32_t m = 0; m < M_s1; ++m)
                                Phi_raw.push_back(b.bilin_ops[m].active ? dot_n(b.bilin_ops[m].v_dom, ot.x_prev, kCDim) : 0.0f);
                            idx_map.push_back(i);
                        }
                        const size_t Nv = idx_map.size();
                        if (Nv >= 24u && P_dim >= 3u) {
                            const uint32_t K_lin = 1u + M_s1;
                            std::vector<std::vector<double>> Q_lin;
                            Q_lin.reserve(K_lin);
                            for (uint32_t col = 0; col < K_lin; ++col) {
                                std::vector<double> q(Nv, 0.0);
                                if (col == 0u) for (size_t i = 0; i < Nv; ++i) q[i] = 1.0;
                                else for (size_t i = 0; i < Nv; ++i) q[i] = static_cast<double>(Phi_raw[i * M_s1 + (col - 1u)]);
                                for (const auto& pq : Q_lin) {
                                    double dp = 0.0;
                                    for (size_t i = 0; i < Nv; ++i) dp += q[i] * pq[i];
                                    for (size_t i = 0; i < Nv; ++i) q[i] -= dp * pq[i];
                                }
                                double n2 = 0.0; for (size_t i = 0; i < Nv; ++i) n2 += q[i] * q[i];
                                if (n2 > 1e-10) {
                                    const double inv = 1.0 / std::sqrt(n2);
                                    for (size_t i = 0; i < Nv; ++i) q[i] *= inv;
                                    Q_lin.push_back(std::move(q));
                                }
                            }
                            std::vector<float> R_res(Nv * kCDim, 0.0f);
                            for (uint32_t d = 0; d < kCDim; ++d) {
                                std::vector<double> col_d(Nv, 0.0);
                                for (size_t i = 0; i < Nv; ++i) col_d[i] = static_cast<double>(D_raw[i * kCDim + d]);
                                for (const auto& q : Q_lin) {
                                    double dp = 0.0;
                                    for (size_t i = 0; i < Nv; ++i) dp += col_d[i] * q[i];
                                    for (size_t i = 0; i < Nv; ++i) col_d[i] -= dp * q[i];
                                }
                                for (size_t i = 0; i < Nv; ++i) R_res[i * kCDim + d] = static_cast<float>(col_d[i]);
                            }
                            std::vector<float> P_feat(Nv * P_dim, 0.0f);
                            for (size_t i = 0; i < Nv; ++i) {
                                normalize_n(&R_res[i * kCDim], kCDim);
                                uint32_t p = 0u;
                                for (uint32_t a = 0; a < M_s1; ++a)
                                    for (uint32_t c = a; c < M_s1; ++c)
                                        P_feat[i * P_dim + p++] = Phi_raw[i * M_s1 + a] * Phi_raw[i * M_s1 + c];
                            }
                            std::vector<float> p_mean(P_dim, 0.0f), p_std(P_dim, 0.0f);
                            for (size_t i = 0; i < Nv; ++i)
                                for (uint32_t p = 0; p < P_dim; ++p) p_mean[p] += P_feat[i * P_dim + p] / static_cast<float>(Nv);
                            for (size_t i = 0; i < Nv; ++i)
                                for (uint32_t p = 0; p < P_dim; ++p) {
                                    const float df = P_feat[i * P_dim + p] - p_mean[p];
                                    p_std[p] += df * df / static_cast<float>(Nv);
                                }
                            for (uint32_t p = 0; p < P_dim; ++p) p_std[p] = std::sqrt(p_std[p]) + 1e-6f;
                            for (size_t i = 0; i < Nv; ++i) {
                                float* row = &P_feat[i * P_dim];
                                for (uint32_t p = 0; p < P_dim; ++p) row[p] = (row[p] - p_mean[p]) / p_std[p];
                                normalize_n(row, P_dim);
                            }
                            std::vector<float> C2(kCDim * P_dim, 0.0f), C2_A(kCDim * P_dim, 0.0f);
                            const size_t nA = Nv / 2u;
                            const float inv_nv = 1.0f / static_cast<float>(Nv);
                            const float inv_nA = 1.0f / static_cast<float>(std::max<size_t>(1u, nA));
                            for (size_t i = 0; i < Nv; ++i) {
                                const float* rr = &R_res[i * kCDim];
                                const float* pp = &P_feat[i * P_dim];
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    const float rd = rr[d] * inv_nv;
                                    float* crow = &C2[d * P_dim];
                                    for (uint32_t p = 0; p < P_dim; ++p) crow[p] += rd * pp[p];
                                    if (i < nA) {
                                        const float rdA = rr[d] * inv_nA;
                                        float* crowA = &C2_A[d * P_dim];
                                        for (uint32_t p = 0; p < P_dim; ++p) crowA[p] += rdA * pp[p];
                                    }
                                }
                            }
                            const float rect_gin = (std::sqrt(static_cast<float>(kCDim)) + std::sqrt(static_cast<float>(P_dim))) /
                                                   std::sqrt(static_cast<float>(Nv) * static_cast<float>(kCDim) * static_cast<float>(P_dim));
                            const float gate2 = 1.50f * rect_gin;
                            float w_p[36]{}, u_m[kCDim]{}, wA[36]{}, uA[kCDim]{};
                            for (uint32_t p = 0; p < P_dim; ++p) {
                                w_p[p] = std::cos(static_cast<float>(13u + p * 5u) * 0.41f);
                                wA[p]  = std::sin(static_cast<float>(19u + p * 7u) * 0.37f);
                            }
                            normalize_n(w_p, P_dim); normalize_n(wA, P_dim);
                            float sig2 = 0.0f, sigA = 0.0f;
                            for (int it = 0; it < 16; ++it) {
                                for (uint32_t d = 0; d < kCDim; ++d) u_m[d] = dot_n(&C2[d * P_dim], w_p, P_dim);
                                sig2 = norm_n(u_m, kCDim); if (sig2 < 1e-7f) break; normalize_n(u_m, kCDim);
                                std::memset(w_p, 0, sizeof(float) * P_dim);
                                for (uint32_t d = 0; d < kCDim; ++d)
                                    for (uint32_t p = 0; p < P_dim; ++p) w_p[p] += u_m[d] * C2[d * P_dim + p];
                                sig2 = norm_n(w_p, P_dim); if (sig2 < 1e-7f) break; normalize_n(w_p, P_dim);
                                for (uint32_t d = 0; d < kCDim; ++d) uA[d] = dot_n(&C2_A[d * P_dim], wA, P_dim);
                                sigA = norm_n(uA, kCDim); if (sigA < 1e-7f) break; normalize_n(uA, kCDim);
                                std::memset(wA, 0, sizeof(float) * P_dim);
                                for (uint32_t d = 0; d < kCDim; ++d)
                                    for (uint32_t p = 0; p < P_dim; ++p) wA[p] += uA[d] * C2_A[d * P_dim + p];
                                sigA = norm_n(wA, P_dim); if (sigA < 1e-7f) break; normalize_n(wA, P_dim);
                            }
                            if (sig2 >= gate2) {
                                double sumB = 0.0, sumB2 = 0.0; size_t nB = 0u;
                                for (size_t i = nA; i < Nv; ++i) {
                                    const double prod = static_cast<double>(dot_n(&R_res[i * kCDim], uA, kCDim)) *
                                                        static_cast<double>(dot_n(&P_feat[i * P_dim], wA, P_dim));
                                    sumB += prod; sumB2 += prod * prod; ++nB;
                                }
                                const double meanB = (nB > 1u) ? (sumB / static_cast<double>(nB)) : 0.0;
                                const double varB = (nB > 1u) ? std::max(1e-12, (sumB2 / static_cast<double>(nB)) - meanB * meanB) : 1.0;
                                const double t_oof = meanB / std::sqrt(varB / static_cast<double>(std::max<size_t>(1u, nB)));
                                if (t_oof >= 2.5) {
                                    uint32_t sup2 = 0u;
                                    float u256_m[V4_DIM]{};
                                    for (size_t i = 0; i < Nv; ++i) {
                                        const float ap = dot_n(&P_feat[i * P_dim], w_p, P_dim);
                                        const float au = dot_n(&R_res[i * kCDim], u_m, kCDim);
                                        if (ap * au > 0.04f) {
                                            ++sup2;
                                            for (uint32_t d = 0; d < V4_DIM; ++d)
                                                u256_m[d] += ap * b.c09_retro_archive[idx_map[i]].z_delta_256[d];
                                        }
                                    }
                                    bool dup_m = false;
                                    for (uint32_t em = 0; em < b.meta_phi_count && em < ContextBank::kMaxMetaPhiOps; ++em)
                                        if (b.meta_phi_ops[em].active && std::fabs(dot_n(b.meta_phi_ops[em].u_meta, u_m, kCDim)) >= 0.80f) { dup_m = true; break; }
                                    if (sup2 >= 5u && !dup_m) {
                                        normalize_n(u256_m, V4_DIM);
                                        uint32_t mslot = b.meta_phi_count;
                                        if (mslot >= ContextBank::kMaxMetaPhiOps) {
                                            mslot = 0u;
                                            for (uint32_t em = 1u; em < ContextBank::kMaxMetaPhiOps; ++em)
                                                if (b.meta_phi_ops[em].sigma < b.meta_phi_ops[mslot].sigma) mslot = em;
                                        } else {
                                            b.meta_phi_count += 1u;
                                        }
                                        auto& mo = b.meta_phi_ops[mslot];
                                        mo = ContextBank::MetaPhiNode{};
                                        uint32_t pidx = 0u;
                                        for (uint32_t a = 0; a < M_s1; ++a) {
                                            for (uint32_t c = a; c < M_s1; ++c) {
                                                const float wv = w_p[pidx++];
                                                if (a == c) mo.Q_form[a * ContextBank::kMaxBilinOps + c] = wv;
                                                else {
                                                    mo.Q_form[a * ContextBank::kMaxBilinOps + c] = 0.5f * wv;
                                                    mo.Q_form[c * ContextBank::kMaxBilinOps + a] = 0.5f * wv;
                                                }
                                            }
                                        }
                                        std::memcpy(mo.u_meta, u_m, sizeof(mo.u_meta));
                                        std::memcpy(mo.u_meta_256, u256_m, sizeof(mo.u_meta_256));
                                        mo.sigma = sig2;
                                        mo.mp_ratio = sig2 / v4_maxf(1e-6f, rect_gin);
                                        mo.op_id = b.next_op_id++;
                                        mo.is_observed = 0u;
                                        mo.active = 1u;
                                        // B2: Stage-2 retro unlock changes full-tower residualization -> invalidate stale I88!
                                        b.c10_geom_basis_gen += 1ULL;
                                        b.c09_blind_spot_active = 0u;
                                        b.c09_blind_spot_score = 0.0f;
                                        b.c10_bs_source_seq = 0ULL;
                                        b.c10_bs_basis_gen = 0ULL;
                                        b.meta_phi_dirty = 1u;
                                        stats_.c09_retro_unlocks += 1ULL;
                                        c08_acted = true;
                                        bank_version_.fetch_add(1ULL, std::memory_order_release);
                                    }
                                }
                            }
                        }
                    }

                    // C11 (I104): Endogenous Predictive Interference, Archive Self-Inquiry & Mutual Transformation!
                    // Runs in pure silence (zero labels, zero external teacher) on Stage-1 residuals:
                    //   Regime 1 (t_oof >= 3.0): discovers separating context c_sep in acquired Phi^(1) lens space
                    //     via Lens-Polarity scan and mutually transforms competing processes -> ReflectiveBifurcNode (is_observed=0)!
                    //   (Note: Regime 2 temporal-era inadequacy / origin=3 population is wired in V4SF v17 scaffolding
                    //    and validated in Track-A / Tier-2 labs, with live V4SF population deferred to Campaign 12 v18.)
                    //   Regime 3 (noise/compatible): earned quiet (0% FP)!
                    // C11 (I104/B1/B2/I118): Endogenous Predictive Interference & Unified Reflective Cascade!
                    // Strictly guarded by b.sensory_drive_ema < 0.25f (pure silence only, B2) and ro.is_observed == 1u!
                    if (cfg_.c11_reflective && !cfg_.c09_op_sham && b.c11_refl_dirty &&
                        b.sensory_drive_ema < 0.25f &&
                        b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 48u) {
                        b.c11_refl_dirty = 0u;
                        std::vector<size_t> ridx;
                        ridx.reserve(b.c09_raw_obs.size());
                        const size_t nraw = b.c09_raw_obs.size();
                        const size_t rstart = (nraw == ContextBank::kMaxObsTransitions)
                            ? (b.c09_raw_cursor % ContextBank::kMaxObsTransitions) : 0u;
                        uint64_t max_rseq = 0ULL;
                        for (size_t k = 0; k < nraw; ++k) {
                            const size_t i = (rstart + k) % nraw;
                            const auto& ro = b.c09_raw_obs[i];
                            if (ro.is_observed != 1u) continue;
                            if (seq_cap > 0ULL && ro.dst_seq > seq_cap) continue;
                            ridx.push_back(i);
                            if (ro.dst_seq > max_rseq) max_rseq = ro.dst_seq;
                        }
                        const size_t Nr = ridx.size();
                        if (Nr >= 48u) {
                            // 1. Center x and compute tangential delta (d_orth perpendicular to x_prev,
                            //    matching Stage-1/Stage-2 so spherical radial mean-reversion never masks conflict!)
                            float mx[kCDim]{}, mdy[kCDim]{};
                            std::vector<float> Xc(Nr * kCDim), R64(Nr * kCDim);
                            for (size_t k = 0; k < Nr; ++k) {
                                const auto& ro = b.c09_raw_obs[ridx[k]];
                                const float rad = dot_n(ro.delta, ro.x_prev, kCDim);
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    const float xv = ro.x_prev[d];
                                    const float dv = ro.delta[d] - rad * xv;
                                    Xc[k * kCDim + d]  = xv;
                                    R64[k * kCDim + d] = dv;
                                    mx[d]  += xv;
                                    mdy[d] += dv;
                                }
                            }
                            const float invNr = 1.0f / static_cast<float>(Nr);
                            for (uint32_t d = 0; d < kCDim; ++d) { mx[d] *= invNr; mdy[d] *= invNr; }
                            for (size_t k = 0; k < Nr; ++k) {
                                for (uint32_t d = 0; d < kCDim; ++d) {
                                    Xc[k * kCDim + d]  -= mx[d];
                                    R64[k * kCDim + d] -= mdy[d];
                                }
                            }
                            // 2. Exact Modified Gram-Schmidt OLS Stage-1 residualization across [1, Phi^(1)]!
                            // (Eliminates correlated-cone Stage-1 leakage into R64 on narrow prose embeddings!)
                            const uint32_t Ms1 = std::min<uint32_t>(b.bilin_op_count, 4u);
                            std::vector<std::vector<float>> Q_mgs;
                            Q_mgs.reserve(Ms1 + 1u);
                            {
                                std::vector<float> q0(Nr, 1.0f / std::sqrt(static_cast<float>(Nr)));
                                Q_mgs.push_back(std::move(q0));
                                for (uint32_t m = 0; m < Ms1; ++m) {
                                    if (!b.bilin_ops[m].active) continue;
                                    std::vector<float> q(Nr, 0.0f);
                                    for (size_t k = 0; k < Nr; ++k) q[k] = dot_n(&Xc[k * kCDim], b.bilin_ops[m].v_dom, kCDim);
                                    for (const auto& prev : Q_mgs) {
                                        double dp = 0.0;
                                        for (size_t k = 0; k < Nr; ++k) dp += static_cast<double>(q[k]) * static_cast<double>(prev[k]);
                                        for (size_t k = 0; k < Nr; ++k) q[k] -= static_cast<float>(dp) * prev[k];
                                    }
                                    double n2 = 0.0;
                                    for (size_t k = 0; k < Nr; ++k) n2 += static_cast<double>(q[k]) * static_cast<double>(q[k]);
                                    if (n2 > 1e-8) {
                                        const float inv_n = 1.0f / static_cast<float>(std::sqrt(n2));
                                        for (size_t k = 0; k < Nr; ++k) q[k] *= inv_n;
                                        Q_mgs.push_back(std::move(q));
                                    }
                                }
                                for (const auto& q : Q_mgs) {
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        double dp = 0.0;
                                        for (size_t k = 0; k < Nr; ++k) dp += static_cast<double>(R64[k * kCDim + d]) * static_cast<double>(q[k]);
                                        for (size_t k = 0; k < Nr; ++k) R64[k * kCDim + d] -= static_cast<float>(dp) * q[k];
                                    }
                                }
                            }
                            // B1: Also Stage-1-residualize 256D deltas using the EXACT same orthonormal Q_mgs
                            // so reflective pole readouts u_a_256 / u_b_256 never duplicate Stage-1 bilinear operators!
                            std::vector<float> R256(Nr * V4_DIM, 0.0f);
                            for (size_t k = 0; k < Nr; ++k) {
                                std::memcpy(&R256[k * V4_DIM], b.c09_raw_obs[ridx[k]].z_delta_256, sizeof(float) * V4_DIM);
                            }
                            for (const auto& q : Q_mgs) {
                                for (uint32_t d = 0; d < V4_DIM; ++d) {
                                    double dp = 0.0;
                                    for (size_t k = 0; k < Nr; ++k) dp += static_cast<double>(R256[k * V4_DIM + d]) * static_cast<double>(q[k]);
                                    for (size_t k = 0; k < Nr; ++k) R256[k * V4_DIM + d] -= static_cast<float>(dp) * q[k];
                                }
                            }
                            // Project Xc into the individual's OWN acquired Stage-1 functional subspace span(bilin_ops[0..Ms1-1].v_dom)!
                            // (Eliminates 64D ambient overfitting when N~192 and directly operationalizes
                            //  existing acquired lenses challenging & transforming one another!)
                            float phi_basis[6][kCDim]{};
                            uint32_t npb = 0u;
                            for (uint32_t m = 0; m < Ms1 && npb < 4u; ++m) {
                                if (!b.bilin_ops[m].active) continue;
                                float bv[kCDim]{};
                                std::memcpy(bv, b.bilin_ops[m].v_dom, sizeof(bv));
                                for (uint32_t e = 0; e < npb; ++e) {
                                    const float ce = dot_n(bv, phi_basis[e], kCDim);
                                    for (uint32_t d = 0; d < kCDim; ++d) bv[d] -= ce * phi_basis[e][d];
                                }
                                if (norm_n(bv, kCDim) > 0.15f) {
                                    normalize_n(bv, kCDim);
                                    std::memcpy(phi_basis[npb++], bv, sizeof(bv));
                                }
                            }
                            // C12 (I123): Level-crossing strange loop — when re-opened by reframed subspace drift,
                            // augment candidate lens pool with up to 2 orthonormalized reframed asm_subspaces[k].U[0]!
                            if (cfg_.c12_self_transform && b.c12_sloop_active) {
                                const size_t Ksub = std::min(b.assemblies.size(), kSigMaxAssemblies);
                                for (size_t k = 0; k < Ksub && npb < 6u; ++k) {
                                    if (!b.asm_subspaces[k].init) continue;
                                    float bv[kCDim]{};
                                    std::memcpy(bv, b.asm_subspaces[k].U[0], sizeof(bv));
                                    for (uint32_t e = 0; e < npb; ++e) {
                                        const float ce = dot_n(bv, phi_basis[e], kCDim);
                                        for (uint32_t d = 0; d < kCDim; ++d) bv[d] -= ce * phi_basis[e][d];
                                    }
                                    if (norm_n(bv, kCDim) > 0.25f) {
                                        normalize_n(bv, kCDim);
                                        std::memcpy(phi_basis[npb++], bv, sizeof(bv));
                                    }
                                }
                            }
                            const bool was_sloop_scan = (cfg_.c12_self_transform && b.c12_sloop_active != 0u);
                            b.c12_sloop_active = 0u;
                            if (npb >= 2u) {
                                for (size_t k = 0; k < Nr; ++k) {
                                    float xp_proj[kCDim]{};
                                    for (uint32_t e = 0; e < npb; ++e) {
                                        const float ce = dot_n(&Xc[k * kCDim], phi_basis[e], kCDim);
                                        for (uint32_t d = 0; d < kCDim; ++d) xp_proj[d] += ce * phi_basis[e][d];
                                    }
                                    std::memcpy(&Xc[k * kCDim], xp_proj, sizeof(xp_proj));
                                }
                            }
                            // 3. Lens-Polarity Reflective Conflict Scan (ZERO labels, ZERO parity cancellation!):
                            // For each acquired Stage-1 lens m in 0..npb-1, compare the residual process Ta acquired
                            // in the positive pole (phi_m >= 0) vs Tb in the negative pole (phi_m < 0).
                            //   - On linear worlds (REAL_LIN_PROSE): residuals are noise -> t_oof ~ 0 (0 FP!)
                            //   - On shuffled/null worlds: t_oof ~ 0 (0 FP!)
                            //   - On genuine conjunctive conflicts (REAL_CONJ_PROSE): Ta and Tb oppose strongly
                            //     along another lens phi_n, validated strictly by temporal split-half OOF (t_oof >= 3.0)!
                            float best_t_oof = 0.0f;
                            float best_conf = 0.0f;
                            float best_va[kCDim]{}, best_ua[kCDim]{}, best_ua256[V4_DIM]{}, best_siga = 0.0f;
                            float best_vb[kCDim]{}, best_ub[kCDim]{}, best_ub256[V4_DIM]{}, best_sigb = 0.0f;
                            float best_csep[kCDim]{}, best_cmean = 0.0f, best_cstd = 1.0f;
                            bool  found_bifurc = false;
                            // C12 (I104 Regime 2): Track highest-conflict non-bifurcated bimodal candidate
                            float best_inad_conf = 0.0f;
                            float best_inad_kurt = 9.9f;
                            float best_inad_csep[kCDim]{};
                            bool  found_inad = false;

                            for (uint32_t lm = 0; lm < npb; ++lm) {
                                const float* c_cand = phi_basis[lm];
                                auto fit_pole_op = [&](bool pos_pole, float vo[kCDim], float uo[kCDim], float u256o[V4_DIM], float& sigo) {
                                    float M[kCDim * kCDim]{};
                                    float cnt = 0.0f;
                                    for (size_t k = 0; k < Nr; ++k) {
                                        const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                        if ((pos_pole && pc >= 0.0f) || (!pos_pole && pc < 0.0f)) {
                                            cnt += 1.0f;
                                            for (uint32_t i = 0; i < kCDim; ++i)
                                                for (uint32_t j = 0; j < kCDim; ++j)
                                                    M[i * kCDim + j] += R64[k * kCDim + i] * Xc[k * kCDim + j];
                                        }
                                    }
                                    if (cnt < 12.0f) { sigo = 0.0f; return; }
                                    for (uint32_t d = 0; d < kCDim; ++d) vo[d] = (d % 2u == 0u) ? 1.0f : -0.5f;
                                    normalize_n(vo, kCDim);
                                    for (int it = 0; it < 20; ++it) {
                                        for (uint32_t i = 0; i < kCDim; ++i) uo[i] = dot_n(&M[i * kCDim], vo, kCDim);
                                        const float nu = norm_n(uo, kCDim);
                                        if (nu < 1e-7f) break;
                                        for (uint32_t i = 0; i < kCDim; ++i) uo[i] /= nu;
                                        for (uint32_t j = 0; j < kCDim; ++j) {
                                            float s = 0.0f;
                                            for (uint32_t i = 0; i < kCDim; ++i) s += M[i * kCDim + j] * uo[i];
                                            vo[j] = s;
                                        }
                                        const float nv = norm_n(vo, kCDim);
                                        if (nv < 1e-7f) break;
                                        for (uint32_t j = 0; j < kCDim; ++j) vo[j] /= nv;
                                    }
                                    float p2 = 1e-6f, num = 0.0f;
                                    std::memset(u256o, 0, sizeof(float) * V4_DIM);
                                    for (size_t k = 0; k < Nr; ++k) {
                                        const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                        if ((pos_pole && pc >= 0.0f) || (!pos_pole && pc < 0.0f)) {
                                            const float ph = dot_n(vo, &Xc[k * kCDim], kCDim);
                                            p2 += ph * ph;
                                            num += ph * dot_n(&R64[k * kCDim], uo, kCDim);
                                            for (uint32_t d = 0; d < V4_DIM; ++d) u256o[d] += ph * R256[k * V4_DIM + d];
                                        }
                                    }
                                    sigo = num / p2;
                                    const float invp = 1.0f / p2;
                                    for (uint32_t d = 0; d < V4_DIM; ++d) u256o[d] = v4_clamp(u256o[d] * invp, -3.0f, 3.0f);
                                };

                                // Strictly fit (Ta, Tb) on FIRST HALF [0..Nr/2) and evaluate OOF on SECOND HALF [Nr/2..Nr)!
                                const size_t half = Nr / 2u;
                                float va_h[kCDim]{}, ua_h[kCDim]{}, vb_h[kCDim]{}, ub_h[kCDim]{};
                                float siga_h = 0.0f, sigb_h = 0.0f;
                                {
                                    auto fit_half = [&](bool pos_pole, float vo[kCDim], float uo[kCDim], float& sigo) {
                                        float M[kCDim * kCDim]{};
                                        float cnt = 0.0f;
                                        for (size_t k = 0; k < half; ++k) {
                                            const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                            if ((pos_pole && pc >= 0.0f) || (!pos_pole && pc < 0.0f)) {
                                                cnt += 1.0f;
                                                for (uint32_t i = 0; i < kCDim; ++i)
                                                    for (uint32_t j = 0; j < kCDim; ++j)
                                                        M[i * kCDim + j] += R64[k * kCDim + i] * Xc[k * kCDim + j];
                                            }
                                        }
                                        if (cnt < 8.0f) { sigo = 0.0f; return; }
                                        for (uint32_t d = 0; d < kCDim; ++d) vo[d] = (d % 2u == 0u) ? 1.0f : -0.5f;
                                        normalize_n(vo, kCDim);
                                        for (int it = 0; it < 18; ++it) {
                                            for (uint32_t i = 0; i < kCDim; ++i) uo[i] = dot_n(&M[i * kCDim], vo, kCDim);
                                            const float nu = norm_n(uo, kCDim);
                                            if (nu < 1e-7f) break;
                                            for (uint32_t i = 0; i < kCDim; ++i) uo[i] /= nu;
                                            for (uint32_t j = 0; j < kCDim; ++j) {
                                                float s = 0.0f;
                                                for (uint32_t i = 0; i < kCDim; ++i) s += M[i * kCDim + j] * uo[i];
                                                vo[j] = s;
                                            }
                                            const float nv = norm_n(vo, kCDim);
                                            if (nv < 1e-7f) break;
                                            for (uint32_t j = 0; j < kCDim; ++j) vo[j] /= nv;
                                        }
                                        float p2 = 1e-6f, num = 0.0f;
                                        for (size_t k = 0; k < half; ++k) {
                                            const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                            if ((pos_pole && pc >= 0.0f) || (!pos_pole && pc < 0.0f)) {
                                                const float ph = dot_n(vo, &Xc[k * kCDim], kCDim);
                                                p2 += ph * ph;
                                                num += ph * dot_n(&R64[k * kCDim], uo, kCDim);
                                            }
                                        }
                                        sigo = num / p2;
                                    };
                                    fit_half(true,  va_h, ua_h, siga_h);
                                    fit_half(false, vb_h, ub_h, sigb_h);
                                }
                                if (std::fabs(siga_h) < 1e-4f || std::fabs(sigb_h) < 1e-4f) continue;
                                const float vsgn = (dot_n(va_h, vb_h, kCDim) >= 0.0f) ? 1.0f : -1.0f;
                                const float u_align = vsgn * dot_n(ua_h, ub_h, kCDim);
                                if (u_align > 0.50f) continue; // Compatible/agreeing poles -> quiet!

                                // Strictly prospective temporal OOF validation on SECOND HALF [half..Nr):
                                // Does routing (Ta vs Tb) by c_cand beat their linear average 0.5*(Ta + Tb)?
                                const float uab_h = dot_n(ua_h, ub_h, kCDim);
                                // C12 (Wave 2B-v2): In-sample scale for symmetric Huber clipping (zero test leakage!)
                                double huber_clip = 1e9;
                                if (cfg_.c12_self_transform) {
                                    double tr_sq = 0.0;
                                    size_t ntr = 0u;
                                    for (size_t k = 0; k < half; ++k) {
                                        const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                        const float ca = siga_h * dot_n(va_h, &Xc[k * kCDim], kCDim);
                                        const float cb = sigb_h * dot_n(vb_h, &Xc[k * kCDim], kCDim);
                                        const float dm = std::sqrt(v4_maxf(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_h));
                                        if (dm > 1e-4f) {
                                            const float d_ua = dot_n(ua_h, &R64[k * kCDim], kCDim);
                                            const float d_ub = dot_n(ub_h, &R64[k * kCDim], kCDim);
                                            const float spk = (ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm;
                                            const double pr = static_cast<double>(pc) * static_cast<double>(spk);
                                            tr_sq += pr * pr; ++ntr;
                                        }
                                    }
                                    if (ntr >= 8u) {
                                        huber_clip = 2.5 * std::sqrt(tr_sq / static_cast<double>(ntr) + 1e-12);
                                    }
                                }
                                double sz = 0.0, sz2 = 0.0;
                                double st1 = 0.0, st2 = 0.0, st4 = 0.0, sum_dm = 0.0; // For C12 Regime-2 scale-normalized bimodality (D002)
                                size_t nte = 0u, nst = 0u, nst_clip = 0u;
                                float sum_dis = 0.0f;
                                for (size_t k = half; k < Nr; ++k) {
                                    const float pc = dot_n(&Xc[k * kCDim], c_cand, kCDim);
                                    const float ca = siga_h * dot_n(va_h, &Xc[k * kCDim], kCDim);
                                    const float cb = sigb_h * dot_n(vb_h, &Xc[k * kCDim], kCDim);
                                    const float dm = std::sqrt(v4_maxf(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_h));
                                    const float pm = v4_maxf(1e-6f, 0.5f * (std::fabs(ca) + std::fabs(cb)));
                                    sum_dis += dm / pm;
                                    if (dm > 1e-4f) {
                                        const float d_ua = dot_n(ua_h, &R64[k * kCDim], kCDim);
                                        const float d_ub = dot_n(ub_h, &R64[k * kCDim], kCDim);
                                        const float spk = (ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm;
                                        double pr = static_cast<double>(pc) * static_cast<double>(spk);
                                        if (cfg_.c12_self_transform) {
                                            if (pr > huber_clip) pr = huber_clip;
                                            else if (pr < -huber_clip) pr = -huber_clip;
                                            // Scale-normalized preference s_tilde in [-3, 3] for Regime-2 kurtosis check
                                            const double raw_st = static_cast<double>(spk) / (0.5 * static_cast<double>(dm) + 1e-4);
                                            if (std::fabs(raw_st) >= 2.95) ++nst_clip;
                                            const double stilde = std::clamp(raw_st, -3.0, 3.0);
                                            st1 += stilde; st2 += stilde * stilde; sum_dm += dm; ++nst;
                                        }
                                        sz += pr; sz2 += pr * pr; ++nte;
                                    }
                                }
                                if (nte < 16u) continue;
                                const double mz = sz / static_cast<double>(nte);
                                const double vz = std::max(1e-12, (sz2 / static_cast<double>(nte)) - mz * mz);
                                const float t_oof = static_cast<float>(mz / std::sqrt(vz / static_cast<double>(nte)));
                                const float conf_sc = sum_dis / static_cast<float>(Nr - half);

                                // C12 Live Regime-2 Epistemic Inadequacy check (unresolvable bimodal conflict, D002):
                                // Guard against noise-induced clip-bimodality by requiring real pole signal (siga_h, sigb_h > 0.15),
                                // non-trivial separation (mean_dm > 0.15), strong opposition (conf_sc > 0.65), and <12% clipping!
                                if (cfg_.c12_self_transform && t_oof < 3.0f && conf_sc > 0.65f && u_align <= 0.35f &&
                                    std::fabs(siga_h) > 0.15f && std::fabs(sigb_h) > 0.15f &&
                                    nst >= 16u && (sum_dm / static_cast<double>(nst)) > 0.15 &&
                                    (static_cast<double>(nst_clip) / static_cast<double>(nst)) < 0.12) {
                                    const double mst = st1 / static_cast<double>(nst);
                                    const double vst = std::max(1e-6, (st2 / static_cast<double>(nst)) - mst * mst);
                                    if (vst > 0.35) {
                                        st4 = 0.0;
                                        for (size_t k = half; k < Nr; ++k) {
                                            const float ca = siga_h * dot_n(va_h, &Xc[k * kCDim], kCDim);
                                            const float cb = sigb_h * dot_n(vb_h, &Xc[k * kCDim], kCDim);
                                            const float dm = std::sqrt(v4_maxf(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_h));
                                            if (dm > 1e-4f) {
                                                const float d_ua = dot_n(ua_h, &R64[k * kCDim], kCDim);
                                                const float d_ub = dot_n(ub_h, &R64[k * kCDim], kCDim);
                                                const float spk = (ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm;
                                                const double stilde = std::clamp(static_cast<double>(spk) / (0.5 * static_cast<double>(dm) + 1e-4), -3.0, 3.0);
                                                const double d0 = stilde - mst;
                                                st4 += d0 * d0 * d0 * d0;
                                            }
                                        }
                                        const float kurt = static_cast<float>((st4 / static_cast<double>(nst)) / (vst * vst));
                                        if (kurt < 1.85f && conf_sc > best_inad_conf) {
                                            best_inad_conf = conf_sc;
                                            best_inad_kurt = kurt;
                                            std::memcpy(best_inad_csep, c_cand, sizeof(best_inad_csep));
                                            found_inad = true;
                                        }
                                    }
                                }

                                const float eff_t_gate = cfg_.c12_self_transform ? ((lm >= 4u) ? 3.5f : 3.25f) : 3.0f;
                                if (t_oof >= eff_t_gate && conf_sc > 0.40f && t_oof > best_t_oof) {
                                    float va[kCDim]{}, ua[kCDim]{}, ua256[V4_DIM]{}, siga = 0.0f;
                                    float vb[kCDim]{}, ub[kCDim]{}, ub256[V4_DIM]{}, sigb = 0.0f;
                                    fit_pole_op(true,  va, ua, ua256, siga);
                                    fit_pole_op(false, vb, ub, ub256, sigb);
                                    double cm = 0.0, cm2 = 0.0;
                                    for (size_t k = 0; k < Nr; ++k) {
                                        const double p = static_cast<double>(dot_n(c_cand, &Xc[k * kCDim], kCDim));
                                        cm += p; cm2 += p * p;
                                    }
                                    cm *= invNr;
                                    best_t_oof = t_oof;
                                    best_conf = conf_sc;
                                    std::memcpy(best_va, va, sizeof(best_va));
                                    std::memcpy(best_ua, ua, sizeof(best_ua));
                                    std::memcpy(best_ua256, ua256, sizeof(best_ua256));
                                    best_siga = siga;
                                    std::memcpy(best_vb, vb, sizeof(best_vb));
                                    std::memcpy(best_ub, ub, sizeof(best_ub));
                                    std::memcpy(best_ub256, ub256, sizeof(best_ub256));
                                    best_sigb = sigb;
                                    std::memcpy(best_csep, c_cand, sizeof(best_csep));
                                    best_cmean = static_cast<float>(cm);
                                    best_cstd = static_cast<float>(std::sqrt(std::max(1e-6, cm2 * invNr - cm * cm)));
                                    found_bifurc = true;
                                }
                            }

                            bool added_d1 = false;
                            if (found_bifurc) {
                                bool dup_r = false;
                                for (uint32_t rn = 0; rn < b.c11_refl_count && rn < ContextBank::kMaxReflNodes; ++rn) {
                                    if (b.c11_refl_nodes[rn].active &&
                                        std::fabs(dot_n(b.c11_refl_nodes[rn].c_sep, best_csep, kCDim)) > 0.85f) {
                                        dup_r = true; break;
                                    }
                                }
                                if (!dup_r) {
                                    added_d1 = true;
                                    uint32_t rslot = b.c11_refl_count;
                                    if (rslot >= ContextBank::kMaxReflNodes) {
                                        rslot = 0u;
                                        for (uint32_t rn = 1u; rn < ContextBank::kMaxReflNodes; ++rn)
                                            if (b.c11_refl_nodes[rn].t_oof < b.c11_refl_nodes[rslot].t_oof) rslot = rn;
                                        const uint64_t evicted_id = b.c11_refl_nodes[rslot].op_id;
                                        if (evicted_id != 0ULL) {
                                            for (uint32_t rn = 0u; rn < b.c11_refl_count && rn < ContextBank::kMaxReflNodes; ++rn) {
                                                if (rn != rslot && b.c11_refl_nodes[rn].parent_op_id == evicted_id) {
                                                    b.c11_refl_nodes[rn].active = 0u;
                                                }
                                            }
                                        }
                                    } else {
                                        b.c11_refl_count += 1u;
                                    }
                                    auto& rf = b.c11_refl_nodes[rslot];
                                    rf = ContextBank::ReflectiveBifurcNode{};
                                    std::memcpy(rf.v_a, best_va, sizeof(rf.v_a));
                                    std::memcpy(rf.u_a, best_ua, sizeof(rf.u_a));
                                    std::memcpy(rf.u_a_256, best_ua256, sizeof(rf.u_a_256));
                                    rf.sigma_a = best_siga;
                                    std::memcpy(rf.v_b, best_vb, sizeof(rf.v_b));
                                    std::memcpy(rf.u_b, best_ub, sizeof(rf.u_b));
                                    std::memcpy(rf.u_b_256, best_ub256, sizeof(rf.u_b_256));
                                    rf.sigma_b = best_sigb;
                                    std::memcpy(rf.c_sep, best_csep, sizeof(rf.c_sep));
                                    std::memcpy(rf.c_mx, mx, sizeof(rf.c_mx));
                                    rf.c_mean = best_cmean;
                                    rf.c_std = best_cstd;
                                    rf.t_oof = best_t_oof;
                                    rf.conflict_score = best_conf;
                                    rf.op_id = b.next_op_id++;
                                    rf.parent_op_id = 0ULL;
                                    rf.regime = 1u;
                                    rf.is_observed = 0u;
                                    rf.active = 1u;
                                    rf.depth = 1u;
                                    rf.settled = 0u; // I118: schedule ONE endogenous Depth-2/Regime-2 inspection on next silent sweep!
                                    rf.parent_side = 0u;
                                    b.c11_refl_dirty = 1u; // Endogenous self-trigger (bounded depth<=2, strictly settled!)
                                    b.c11_refl_inadequacy_active = 0u;
                                    b.c11_refl_inad_score = 0.0f;
                                    // C12 (Wave 8A): Compute native 256D c_sep_256 directly from 256D archive cues!
                                    if (cfg_.c12_self_transform && b.c12_raw_z_prev_256.size() == Nr) {
                                        float mx256[V4_DIM]{};
                                        for (size_t k = 0; k < Nr; ++k)
                                            for (uint32_t d = 0; d < V4_DIM; ++d) mx256[d] += b.c12_raw_z_prev_256[k][d];
                                        for (uint32_t d = 0; d < V4_DIM; ++d) mx256[d] *= static_cast<float>(invNr);
                                        float c256[V4_DIM]{};
                                        for (size_t k = 0; k < Nr; ++k) {
                                            const float sgn = (dot_n(&Xc[k * kCDim], best_csep, kCDim) >= 0.0f) ? 1.0f : -1.0f;
                                            for (uint32_t d = 0; d < V4_DIM; ++d) {
                                                c256[d] += sgn * (b.c12_raw_z_prev_256[k][d] - mx256[d]);
                                            }
                                        }
                                        if (norm_n(c256, V4_DIM) > 1e-6f) {
                                            normalize_n(c256, V4_DIM);
                                            std::memcpy(b.c12_refl_c_sep_256[rslot], c256, sizeof(c256));
                                            b.c12_refl_has_csep256[rslot] = 1u;
                                        }
                                    }
                                    if (cfg_.c12_self_transform && was_sloop_scan) {
                                        stats_.c12_sloop_unlocks += 1ULL;
                                    }
                                    // C12 (I132): Earned Reciprocal Self-Renewal (ZERO hardcoded < 3 cap!)
                                    // A verified new reflective split transforms the residual space -> lawfully re-enables
                                    // the next order of local reflection until OOF verification genuinely exhausts!
                                    if (cfg_.c12_self_transform && b.c11_refl_count < ContextBank::kMaxReflNodes) {
                                        b.c11_refl_dirty = 1u;
                                        b.c12_sloop_active = 1u;
                                        b.c12_endo_ready = 1u;
                                        b.c12_sloop_reopens += 1u;
                                        stats_.c12_sloop_reopens += 1ULL;
                                    }
                                    // Reciprocal modulation feedback: settle regional tension & boost learning progress!
                                    for (size_t k = 0; k < K; ++k) {
                                        if (b.asm_reg_init[k]) {
                                            b.asm_m_endo[k][0] = v4_maxf(0.10f, b.asm_m_endo[k][0] * 0.85f);
                                            b.asm_m_endo[k][1] = v4_minf(1.0f, b.asm_m_endo[k][1] + 0.18f);
                                        }
                                    }
                                    c08_acted = true;
                                    bank_version_.fetch_add(1ULL, std::memory_order_release);
                                }
                            }
                            if (!added_d1) {
                                // C12 Live Regime-2 Epistemic Inadequacy activation (origin=3) when bimodal conflict
                                // is unresolvable in observed Xc!
                                if (cfg_.c12_self_transform && found_inad && best_inad_kurt < 1.85f &&
                                    b.scope_bucket == 1u && b.max_public_release_seq > 0ULL) {
                                    float q256[V4_DIM]{};
                                    if (b.c12_raw_z_prev_256.size() == Nr) {
                                        float mx256[V4_DIM]{};
                                        for (size_t k = 0; k < Nr; ++k)
                                            for (uint32_t d = 0; d < V4_DIM; ++d) mx256[d] += b.c12_raw_z_prev_256[k][d];
                                        for (uint32_t d = 0; d < V4_DIM; ++d) mx256[d] *= static_cast<float>(invNr);
                                        for (size_t k = 0; k < Nr; ++k) {
                                            const float sgn = (dot_n(&Xc[k * kCDim], best_inad_csep, kCDim) >= 0.0f) ? 1.0f : -1.0f;
                                            for (uint32_t d = 0; d < V4_DIM; ++d) {
                                                q256[d] += sgn * (b.c12_raw_z_prev_256[k][d] - mx256[d]);
                                            }
                                        }
                                    } else {
                                        float z0[V4_DIM]{};
                                        lift_to_256(b, best_inad_csep, z0, q256);
                                    }
                                    if (norm_n(q256, V4_DIM) > 1e-6f) {
                                        normalize_n(q256, V4_DIM);
                                        std::memcpy(b.c11_refl_query_256, q256, sizeof(q256));
                                        b.c11_refl_inadequacy_active = 1u;
                                        b.c11_refl_inad_score = v4_clamp(best_inad_conf, 0.0f, 1.0f);
                                        b.c11_refl_source_seq = b.max_public_release_seq;
                                        b.c11_refl_basis_gen = b.c10_geom_basis_gen;
                                        b.c11_refl_revisits = 0u;
                                        stats_.c12_regime2_inad_triggers += 1ULL;
                                        c08_acted = true;
                                    }
                                }
                                // I118: Endogenous Depth-2 Recursive Reflective Cascade on unsettled Depth-1 nodes!
                                // Strictly operates on immutable is_observed==1 archive residuals after subtracting parent rf,
                                // and marks each inspected parent settled=1 so genuine earned quiet always terminates!
                                for (uint32_t pn = 0; pn < b.c11_refl_count && pn < ContextBank::kMaxReflNodes; ++pn) {
                                    auto& prf = b.c11_refl_nodes[pn];
                                    if (!prf.active || prf.depth != 1u || prf.settled != 0u) continue;
                                    prf.settled = 1u; // Mark settled unconditionally so loop strictly terminates!
                                    // Per-pole univariate least-squares deflation R_after = R64 - pole_proj(prf) on immutable observed archive
                                    // using prf's exact training-frame center prf.c_mx (consistent even if new obs arrived!)
                                    std::vector<float> R_after = R64;
                                    std::vector<float> R256_after = R256;
                                    double num_a = 0.0, den_a = 1e-6, num_b = 0.0, den_b = 1e-6;
                                    for (size_t k = 0; k < Nr; ++k) {
                                        float pxk[kCDim];
                                        for (uint32_t d = 0; d < kCDim; ++d) pxk[d] = Xc[k * kCDim + d] + mx[d] - prf.c_mx[d];
                                        const float zc = (dot_n(prf.c_sep, pxk, kCDim) - prf.c_mean) / v4_maxf(1e-4f, prf.c_std);
                                        const float ga = 1.0f / (1.0f + std::exp(-v4_clamp(2.2f * zc, -12.0f, 12.0f)));
                                        const float gb = 1.0f - ga;
                                        const double fa = static_cast<double>(ga * dot_n(prf.v_a, pxk, kCDim));
                                        const double fb = static_cast<double>(gb * dot_n(prf.v_b, pxk, kCDim));
                                        num_a += fa * static_cast<double>(dot_n(prf.u_a, &R64[k * kCDim], kCDim));
                                        den_a += fa * fa;
                                        num_b += fb * static_cast<double>(dot_n(prf.u_b, &R64[k * kCDim], kCDim));
                                        den_b += fb * fb;
                                    }
                                    const float ols_a = static_cast<float>(num_a / den_a);
                                    const float ols_b = static_cast<float>(num_b / den_b);
                                    for (size_t k = 0; k < Nr; ++k) {
                                        float pxk[kCDim];
                                        for (uint32_t d = 0; d < kCDim; ++d) pxk[d] = Xc[k * kCDim + d] + mx[d] - prf.c_mx[d];
                                        const float zc = (dot_n(prf.c_sep, pxk, kCDim) - prf.c_mean) / v4_maxf(1e-4f, prf.c_std);
                                        const float ga = 1.0f / (1.0f + std::exp(-v4_clamp(2.2f * zc, -12.0f, 12.0f)));
                                        const float gb = 1.0f - ga;
                                        const float pa = ga * ols_a * dot_n(prf.v_a, pxk, kCDim);
                                        const float pb = gb * ols_b * dot_n(prf.v_b, pxk, kCDim);
                                        for (uint32_t d = 0; d < kCDim; ++d)
                                            R_after[k * kCDim + d] -= pa * prf.u_a[d] + pb * prf.u_b[d];
                                        const float pa2 = ga * dot_n(prf.v_a, pxk, kCDim);
                                        const float pb2 = gb * dot_n(prf.v_b, pxk, kCDim);
                                        for (uint32_t d = 0; d < V4_DIM; ++d)
                                            R256_after[k * V4_DIM + d] -= pa2 * prf.u_a_256[d] + pb2 * prf.u_b_256[d];
                                    }
                                    // Try each parent branch (side=0 pos, side=1 neg) in prf's exact training-frame center prf.c_mx!
                                    for (uint8_t side = 0u; side < 2u; ++side) {
                                        std::vector<size_t> bidx;
                                        for (size_t k = 0; k < Nr; ++k) {
                                            float pxk[kCDim];
                                            for (uint32_t d = 0; d < kCDim; ++d) pxk[d] = Xc[k * kCDim + d] + mx[d] - prf.c_mx[d];
                                            const float pc = dot_n(prf.c_sep, pxk, kCDim) - prf.c_mean;
                                            if ((side == 0u && pc >= 0.0f) || (side == 1u && pc < 0.0f)) bidx.push_back(k);
                                        }
                                        if (bidx.size() < 48u || npb < 2u) continue;
                                        const size_t Nb = bidx.size(), hb = Nb / 2u;
                                        // Unified cross-covariance bifurcation law (same mathematical principle as Depth-1!)
                                        auto fit_branch_pole = [&](const std::vector<size_t>& sub_idx,
                                                                   float out_u[kCDim], float out_v[kCDim], float& out_s) {
                                            std::vector<float> M(kCDim * kCDim, 0.0f);
                                            const float inv_n = 1.0f / static_cast<float>(sub_idx.size());
                                            for (size_t k : sub_idx) {
                                                const float* xk = &Xc[k * kCDim];
                                                const float* rk = &R_after[k * kCDim];
                                                for (uint32_t i = 0; i < kCDim; ++i)
                                                    for (uint32_t j = 0; j < kCDim; ++j)
                                                        M[i * kCDim + j] += rk[i] * xk[j];
                                            }
                                            for (float& m : M) m *= inv_n;
                                            for (uint32_t j = 0; j < kCDim; ++j) out_v[j] = 1.0f / std::sqrt(static_cast<float>(kCDim));
                                            for (int it = 0; it < 12; ++it) {
                                                for (uint32_t i = 0; i < kCDim; ++i) {
                                                    float s = 0.0f;
                                                    for (uint32_t j = 0; j < kCDim; ++j) s += M[i * kCDim + j] * out_v[j];
                                                    out_u[i] = s;
                                                }
                                                out_s = norm_n(out_u, kCDim);
                                                if (out_s < 1e-6f) break;
                                                for (uint32_t i = 0; i < kCDim; ++i) out_u[i] /= out_s;
                                                for (uint32_t j = 0; j < kCDim; ++j) {
                                                    float s = 0.0f;
                                                    for (uint32_t i = 0; i < kCDim; ++i) s += M[i * kCDim + j] * out_u[i];
                                                    out_v[j] = s;
                                                }
                                                const float vn = norm_n(out_v, kCDim);
                                                if (vn < 1e-6f) break;
                                                for (uint32_t j = 0; j < kCDim; ++j) out_v[j] /= vn;
                                            }
                                        };
                                        float b_best_t = 0.0f, b_best_conf = 0.0f, b_best_cm = 0.0f, b_best_cs = 1.0f;
                                        uint32_t b_best_lm = 0u;
                                        bool found_d2 = false;
                                        for (uint32_t lm = 0; lm < npb; ++lm) {
                                            if (std::fabs(dot_n(phi_basis[lm], prf.c_sep, kCDim)) > 0.85f) continue;
                                            const float* cc = phi_basis[lm];
                                            double cm = 0.0, cs2 = 0.0;
                                            for (size_t k : bidx) { const double p = dot_n(&Xc[k * kCDim], cc, kCDim); cm += p; cs2 += p * p; }
                                            cm /= static_cast<double>(Nb);
                                            const float c_mean = static_cast<float>(cm);
                                            const float c_std = static_cast<float>(std::sqrt(std::max(1e-6, cs2 / Nb - cm * cm)));
                                            std::vector<size_t> tr_a, tr_b;
                                            for (size_t j = 0; j < hb; ++j) {
                                                const size_t k = bidx[j];
                                                if (dot_n(&Xc[k * kCDim], cc, kCDim) >= c_mean) tr_a.push_back(k);
                                                else tr_b.push_back(k);
                                            }
                                            if (tr_a.size() < 10u || tr_b.size() < 10u) continue;
                                            float ua[kCDim]{}, va[kCDim]{}, ub[kCDim]{}, vb[kCDim]{}, up[kCDim]{}, vp[kCDim]{};
                                            float sa = 0.0f, sb = 0.0f, sp = 0.0f;
                                            fit_branch_pole(tr_a, ua, va, sa);
                                            fit_branch_pole(tr_b, ub, vb, sb);
                                            if (v4_maxf(sa, sb) < 0.10f) continue;
                                            // True bifurcation requires genuine pole disagreement (not a shared linear residual!)
                                            const float pole_agree = dot_n(ua, ub, kCDim) * dot_n(va, vb, kCDim);
                                            if (pole_agree > 0.35f) continue;
                                            std::vector<size_t> tr_all(bidx.begin(), bidx.begin() + hb);
                                            fit_branch_pole(tr_all, up, vp, sp);
                                            // OOF paired error-reduction t-stat AND >=10% relative variance reduction beyond pooled linear fit!
                                            double sd = 0.0, sd2 = 0.0, se0 = 0.0;
                                            uint32_t nte = 0u;
                                            for (size_t j = hb; j < Nb; ++j) {
                                                const size_t k = bidx[j];
                                                const float* xk = &Xc[k * kCDim];
                                                const float* rk = &R_after[k * kCDim];
                                                const float zc = (dot_n(cc, xk, kCDim) - c_mean) / v4_maxf(1e-4f, c_std);
                                                const float ga = 1.0f / (1.0f + std::exp(-v4_clamp(2.2f * zc, -12.0f, 12.0f)));
                                                const float gb = 1.0f - ga;
                                                const float pa = ga * sa * dot_n(va, xk, kCDim);
                                                const float pb = gb * sb * dot_n(vb, xk, kCDim);
                                                const float pp = sp * dot_n(vp, xk, kCDim);
                                                double e0 = 0.0, e1 = 0.0;
                                                for (uint32_t d = 0; d < kCDim; ++d) {
                                                    const double r0 = rk[d] - static_cast<double>(pp * up[d]);
                                                    const double r1 = rk[d] - static_cast<double>(pa * ua[d] + pb * ub[d]);
                                                    e0 += r0 * r0;
                                                    e1 += r1 * r1;
                                                }
                                                const double imp = e0 - e1;
                                                sd += imp; sd2 += imp * imp; se0 += e0; ++nte;
                                            }
                                            if (nte < 16u) continue;
                                            const double md = sd / nte;
                                            const double me0 = se0 / nte;
                                            if (me0 < 0.02 || (md / me0) < 0.10) continue;
                                            const double vd = std::max(1e-12, sd2 / nte - md * md);
                                            const float t2 = static_cast<float>(md / std::sqrt(vd / nte));
                                            if (t2 >= 3.2f && t2 > b_best_t) {
                                                b_best_t = t2;
                                                b_best_conf = 0.5f * (sa + sb);
                                                b_best_cm = c_mean; b_best_cs = c_std;
                                                b_best_lm = lm;
                                                found_d2 = true;
                                            }
                                        }
                                        if (found_d2 && b.c11_refl_count < ContextBank::kMaxReflNodes) {
                                            const float* cc = phi_basis[b_best_lm];
                                            std::vector<size_t> all_a, all_b;
                                            for (size_t k : bidx) {
                                                if (dot_n(&Xc[k * kCDim], cc, kCDim) >= b_best_cm) all_a.push_back(k);
                                                else all_b.push_back(k);
                                            }
                                            if (all_a.size() >= 10u && all_b.size() >= 10u) {
                                                auto& crf = b.c11_refl_nodes[b.c11_refl_count++];
                                                crf = ContextBank::ReflectiveBifurcNode{};
                                                std::memcpy(crf.c_sep, cc, sizeof(crf.c_sep));
                                                std::memcpy(crf.c_mx, mx, sizeof(crf.c_mx));
                                                fit_branch_pole(all_a, crf.u_a, crf.v_a, crf.sigma_a);
                                                fit_branch_pole(all_b, crf.u_b, crf.v_b, crf.sigma_b);
                                                // Fit 256D residualized pole outputs on R256_after
                                                double da_den = 1e-6, db_den = 1e-6;
                                                for (size_t k : all_a) {
                                                    const float q = dot_n(crf.v_a, &Xc[k * kCDim], kCDim);
                                                    da_den += static_cast<double>(q) * q;
                                                    for (uint32_t d = 0; d < V4_DIM; ++d) crf.u_a_256[d] += q * R256_after[k * V4_DIM + d];
                                                }
                                                for (size_t k : all_b) {
                                                    const float q = dot_n(crf.v_b, &Xc[k * kCDim], kCDim);
                                                    db_den += static_cast<double>(q) * q;
                                                    for (uint32_t d = 0; d < V4_DIM; ++d) crf.u_b_256[d] += q * R256_after[k * V4_DIM + d];
                                                }
                                                for (uint32_t d = 0; d < V4_DIM; ++d) {
                                                    crf.u_a_256[d] = v4_clamp(crf.u_a_256[d] / static_cast<float>(da_den), -3.0f, 3.0f);
                                                    crf.u_b_256[d] = v4_clamp(crf.u_b_256[d] / static_cast<float>(db_den), -3.0f, 3.0f);
                                                }
                                                crf.c_mean = b_best_cm; crf.c_std = b_best_cs;
                                                crf.t_oof = b_best_t; crf.conflict_score = b_best_conf;
                                                crf.op_id = b.next_op_id++;
                                                crf.parent_op_id = prf.op_id;
                                                crf.regime = 1u; crf.is_observed = 0u; crf.active = 1u;
                                                crf.depth = 2u; crf.settled = 1u; crf.parent_side = side;
                                                c08_acted = true;
                                                bank_version_.fetch_add(1ULL, std::memory_order_release);
                                                break;
                                            }
                                        }
                                    }
                                    // Re-queue if another unsettled Depth-1 node still awaits inspection!
                                    for (uint32_t pn2 = pn + 1u; pn2 < b.c11_refl_count && pn2 < ContextBank::kMaxReflNodes; ++pn2) {
                                        if (b.c11_refl_nodes[pn2].active && b.c11_refl_nodes[pn2].depth == 1u &&
                                            b.c11_refl_nodes[pn2].settled == 0u) {
                                            b.c11_refl_dirty = 1u;
                                            break;
                                        }
                                    }
                                    break; // Inspect at most one unsettled Depth-1 node per sweep
                                }
                            }
                        }
                    }

                    // C08 Wave 12 (V4SF v11, I74+I75): Per-region lazy init + asynchronous local FitzHugh-Nagumo sleep-wake!
                    for (size_t k = 0; k < K; ++k) {
                        if (b.asm_wake_cooldown[k] > 0u) b.asm_wake_cooldown[k] -= 1u;
                        if (!b.asm_reg_init[k]) {
                            std::memcpy(b.asm_theta_reg[k], b.theta_reg, sizeof(b.theta_reg));
                            b.asm_m_endo[k][0] = 0.45f; b.asm_m_endo[k][1] = 0.40f;
                            b.asm_m_endo[k][2] = 0.05f + 0.04f * static_cast<float>(k % 5u); // Natural phase diversity
                            b.asm_m_endo[k][3] = 0.15f;
                            b.asm_lp_base[k] = 0.12f;
                            b.asm_resting[k] = 0u;
                            b.asm_reg_init[k] = 1u;
                            b.asm_wake_cooldown[k] = 0u;
                        }
                        if (b.asm_resting[k]) {
                            b.asm_m_endo[k][2] = v4_maxf(0.0f, b.asm_m_endo[k][2] - 0.015f);
                            if (has_struct > 0.5f) {
                                b.asm_m_endo[k][0] = v4_minf(1.0f, b.asm_m_endo[k][0] + 0.012f);
                                b.asm_m_endo[k][3] = v4_minf(1.0f, b.asm_m_endo[k][3] + 0.014f);
                                if (b.asm_m_endo[k][2] <= 0.22f) b.asm_resting[k] = 0u;
                            } else {
                                b.asm_m_endo[k][0] *= 0.95f; b.asm_m_endo[k][1] *= 0.95f; b.asm_m_endo[k][3] *= 0.95f;
                            }
                        }
                    }

                    // C10 (I103) + C11 (I105): Homeostatic Synaptic Downscaling (SHY) during grounded multi-book silence!
                    // Under --c11-reflective, gate SHY strictly on real physical elapsed time (>= 1600 ms) instead of
                    // raw tick count so faster GPU/CPU metabolism NEVER causes false-aging erasure!
                    const bool shy_novel_active = !cfg_.c12_self_transform ||
                        (b.c12_last_novel_ms > 0ULL && lifetime_ms <= b.c12_last_novel_ms + 45000ULL);
                    const bool shy_due = cfg_.c11_reflective
                        ? (shy_novel_active && (b.c11_last_shy_ms == 0ULL || lifetime_ms >= b.c11_last_shy_ms + 1600ULL))
                        : ((b.wlc_tick & 15ULL) == 0ULL);
                    auto joint_trace_redundancy = [&](uint32_t idx) -> float {
                        float di[kCDim]{};
                        for (uint32_t d = 0; d < kCDim; ++d) di[d] = b.durable_bank[idx].val[d] - b.durable_bank[idx].key[d];
                        const bool has_di = (norm_n(di, kCDim) > 1e-4f);
                        if (has_di) normalize_n(di, kCDim);
                        float red = 0.0f;
                        for (uint32_t sj = 0; sj < ContextBank::kMaxDurableTraces; ++sj) {
                            if (sj == idx || !b.durable_bank[sj].active) continue;
                            const float kov = std::fabs(dot_n(b.durable_bank[idx].key, b.durable_bank[sj].key, kCDim));
                            if (kov <= 0.50f) continue;
                            float dov = 1.0f;
                            if (has_di) {
                                float dj[kCDim]{};
                                for (uint32_t d = 0; d < kCDim; ++d) dj[d] = b.durable_bank[sj].val[d] - b.durable_bank[sj].key[d];
                                if (norm_n(dj, kCDim) > 1e-4f) {
                                    normalize_n(dj, kCDim);
                                    dov = dot_n(di, dj, kCDim); // SIGNED alignment: opposite laws on same key have ZERO redundancy!
                                }
                            }
                            const float ov = kov * dov - 0.50f;
                            if (ov > 0.0f) red += ov;
                        }
                        return red;
                    };
                    if (cfg_.c09_func_geom && !cfg_.c08_op_sham && !cfg_.c09_op_sham &&
                        has_struct > 0.5f && b.durable_count >= ContextBank::kMaxDurableTraces && shy_due) {
                        b.c11_last_shy_ms = lifetime_ms;
                        for (uint32_t si = 0; si < ContextBank::kMaxDurableTraces; ++si) {
                            if (!b.durable_bank[si].active) continue;
                            if (cfg_.c12_self_transform) {
                                // C12 (I131v2): Joint key x signed-delta redundancy-weighted SHY — protects both
                                // unique distant-era traces AND functionally distinct/contradictory laws sharing keys!
                                const float red = joint_trace_redundancy(si);
                                const float scale = 0.996f - 0.004f * v4_minf(6.0f, red);
                                b.durable_bank[si].strength = v4_maxf(0.15f, b.durable_bank[si].strength * scale);
                            } else {
                                b.durable_bank[si].strength = v4_maxf(0.15f, b.durable_bank[si].strength * 0.985f);
                            }
                        }
                    }

                    // Helper: Sparse non-interfering durable consolidation (I74) + cross-region wake pulse (I75)
                    // + C11 (I103) 64-bit SimHash novelty vs re-admission turnover separation!
                    auto consolidate_durable = [&](const float key64[kCDim], const float val64[kCDim],
                                                   uint32_t src_r, uint32_t dst_r, uint8_t gdepth) -> bool {
                        for (uint32_t si = 0; si < b.durable_count; ++si) {
                            auto& dt = b.durable_bank[si];
                            if (!dt.active) continue;
                            if (dot_n(dt.key, key64, kCDim) >= 0.78f && dot_n(dt.val, val64, kCDim) >= 0.78f) {
                                dt.strength = v4_minf(10.0f, dt.strength + 0.25f);
                                return false; // Already durably consolidated -> ZERO rediscovery!
                            }
                        }
                        uint32_t slot = b.durable_count;
                        if (slot >= ContextBank::kMaxDurableTraces) {
                            float min_s = 1e9f; slot = 0u;
                            for (uint32_t si = 0; si < ContextBank::kMaxDurableTraces; ++si) {
                                if (b.durable_bank[si].strength < min_s) { min_s = b.durable_bank[si].strength; slot = si; }
                            }
                            // Wave 15 longevity fix: when full of fresh silence discoveries (all strength >= 0.99),
                            // refuse circular overwrite thrashing so multi-day silence stays bounded & O(1)!
                            if (min_s >= 0.99f) return false;
                            if (cfg_.c12_self_transform) {
                                // C12 (I131v2): Evict slot maximizing (joint_key_delta_redundancy - 0.8 * strength)
                                float best_ev = -1e9f;
                                for (uint32_t si = 0; si < ContextBank::kMaxDurableTraces; ++si) {
                                    if (!b.durable_bank[si].active) { slot = si; break; }
                                    if (b.durable_bank[si].strength >= 0.99f) continue;
                                    const float ev = joint_trace_redundancy(si) - 0.8f * b.durable_bank[si].strength;
                                    if (ev > best_ev) { best_ev = ev; slot = si; }
                                }
                            }
                        } else {
                            b.durable_count += 1u;
                        }
                        // C11 SimHash novelty vs re-admission tracking
                        uint64_t tsig = 0ULL;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            if (key64[j] + key64[j + 32u] >= 0.0f) tsig |= (1ULL << j);
                            if (val64[j] + val64[j + 32u] >= 0.0f) tsig |= (1ULL << (32u + j));
                        }
                        bool seen_before = false;
                        for (uint32_t si = 0; si < b.c11_seen_sig_count && si < ContextBank::kMaxSeenSigs; ++si) {
                            if (__builtin_popcountll(tsig ^ b.c11_seen_sigs[si]) <= 6) {
                                seen_before = true; break;
                            }
                        }
                        if (seen_before) {
                            stats_.c11_readmission_turnover += 1ULL;
                        } else {
                            stats_.c11_novel_consolidations += 1ULL;
                            b.c12_last_novel_ms = lifetime_ms;
                            if (cfg_.c12_self_transform) b.c12_endo_ready = 1u;
                            b.c11_seen_sigs[b.c11_seen_sig_cursor % ContextBank::kMaxSeenSigs] = tsig;
                            b.c11_seen_sig_cursor += 1u;
                            if (b.c11_seen_sig_count < ContextBank::kMaxSeenSigs) b.c11_seen_sig_count += 1u;
                        }
                        auto& dt = b.durable_bank[slot];
                        dt = ContextBank::DurableTrace{};
                        std::memcpy(dt.key, key64, sizeof(dt.key));
                        std::memcpy(dt.val, val64, sizeof(dt.val));
                        dt.strength = 1.0f;
                        dt.src_region = src_r;
                        dt.dst_region = dst_r;
                        dt.gen_depth = gdepth;
                        dt.is_observed = 0u; // STRICT non-circularity invariant!
                        dt.active = 1u;
                        b.c12_slot_fatigue[slot] = 0.0f; // S4: clear stale fatigue on slot replacement!
                        // Reciprocal cross-region wake pulse: discovery targeting a resting region wakes it!
                        // C09 (I78): Refractory cooldown prevents runaway wake storms (0% runaway vs 34% without!).
                        if (!cfg_.c08_op_sham && !cfg_.c09_op_sham && dst_r < K && dst_r != src_r &&
                            b.asm_reg_init[dst_r] && b.asm_resting[dst_r] && b.asm_wake_cooldown[dst_r] == 0u) {
                            b.asm_m_endo[dst_r][0] = v4_minf(1.0f, b.asm_m_endo[dst_r][0] + 0.35f);
                            b.asm_m_endo[dst_r][2] = v4_maxf(0.0f, b.asm_m_endo[dst_r][2] - 0.45f);
                            if (b.asm_m_endo[dst_r][2] <= 0.35f) {
                                b.asm_resting[dst_r] = 0u;
                                b.asm_wake_cooldown[dst_r] = 12u;
                                stats_.c08_cross_region_wakes += 1ULL;
                                if (cfg_.c12_self_transform) b.c12_endo_ready = 1u;
                            }
                        }
                        return true;
                    };

                    // Pick least-fatigued AWAKE region via WLC (if all regions resting or no structure -> global rest!)
                    size_t pick_k_awake = K;
                    float best_kx_awake = -1e9f;
                    if (has_struct > 0.5f) {
                        for (size_t k = 0; k < K; ++k) {
                            if (seq_cap > 0ULL && b.assemblies[k].release_seq > seq_cap) continue;
                            if (b.asm_resting[k]) continue;
                            const float ex = (1.0f - b.asm_wlc_fatigue[k]) +
                                             0.14f * static_cast<float>(std::sin(0.37 * static_cast<double>(k) +
                                                 std::fmod(0.13 * static_cast<double>(b.wlc_tick), 6.2831853071795864769)));
                            if (ex > best_kx_awake) { best_kx_awake = ex; pick_k_awake = k; }
                        }
                    }

                    const bool currently_resting = (b.w_reg[3] > 0.5f);
                    // C09 (I78): Under --c09-func-geom, remove bank-global m_sat nap lock so regions
                    // rest/wake asynchronously via their own local FitzHugh-Nagumo dynamics!
                    bool enter_rest = cfg_.c09_func_geom
                        ? ((has_struct < 0.5f) || (pick_k_awake >= K))
                        : ((has_struct < 0.5f) || (pick_k_awake >= K) ||
                           (currently_resting ? (m_sat > 0.22f) : (m_sat >= 0.78f)));

                    if (enter_rest) {
                        b.w_reg[0] = 0.0f; b.w_reg[1] = 0.0f; b.w_reg[2] = 0.0f; b.w_reg[3] = 1.0f;
                        // Regime 3: Legitimate Consolidation Rest (low compute, full sleep-pressure drain!)
                        stats_.c08_rest_ticks += 1ULL;
                        m_sat = v4_maxf(0.0f, m_sat - 0.015f);
                        if (has_struct > 0.5f) {
                            // Slow intrinsic aperture & tension recovery during sleep -> wakes refreshed into next wave!
                            m_ap  = v4_minf(1.0f, m_ap  + 0.014f);
                            m_ten = v4_minf(1.0f, m_ten + 0.012f);
                        } else {
                            m_ten *= 0.95f; m_lp *= 0.95f; m_ap *= 0.95f;
                        }
                    } else {
                        // Awake: use selected region pick_k_awake's OWN plastic asm_theta_reg[pick_k] & asm_m_endo[pick_k]!
                        const size_t pick_k = pick_k_awake;
                        float* rk_m = b.asm_m_endo[pick_k];
                        float logits[3]{};
                        for (int r = 0; r < 3; ++r) {
                            float s = 0.0f;
                            for (int c = 0; c < 4; ++c) s += b.asm_theta_reg[pick_k][r][c] * rk_m[c];
                            logits[r] = s;
                        }
                        logits[2] -= 1.5f * (1.0f - has_synth);
                        float ml = v4_maxf(v4_maxf(logits[0], logits[1]), logits[2]);
                        float es = 0.0f;
                        for (int r = 0; r < 3; ++r) { b.w_reg[r] = std::exp(logits[r] - ml); es += b.w_reg[r]; }
                        for (int r = 0; r < 3; ++r) b.w_reg[r] /= v4_maxf(1e-8f, es);
                        b.w_reg[3] = 0.0f;
                        float lp_gain_tick = 0.0f;
                    // C12 (I129d): Exact unclamped continuous-time dt_wlc (analytical exp(-dt/tau) for ANY gap!)
                    const float dt_wlc = (cfg_.c12_self_transform && c12_prev_wlc_ms > 0ULL && lifetime_ms > c12_prev_wlc_ms)
                        ? v4_clamp(static_cast<float>(lifetime_ms - c12_prev_wlc_ms) * 0.001f, 0.0f, 3600.0f)
                        : 0.10f;
                    if (cfg_.c12_self_transform) {
                        const uint64_t prev_fat_ms = (b.c12_last_fatigue_ms > 0ULL) ? b.c12_last_fatigue_ms : c12_prev_wlc_ms;
                        const float dt_fat = (prev_fat_ms > 0ULL && lifetime_ms > prev_fat_ms)
                            ? v4_clamp(static_cast<float>(lifetime_ms - prev_fat_ms) * 0.001f, 0.0f, 3600.0f)
                            : 0.0f;
                        b.c12_last_fatigue_ms = lifetime_ms;
                        if (dt_fat > 0.0f) {
                            const float slot_decay = std::exp(-dt_fat / 45.0f);
                            for (uint32_t si = 0; si < b.durable_count && si < ContextBank::kMaxDurableTraces; ++si) {
                                b.c12_slot_fatigue[si] *= slot_decay;
                            }
                        }
                    }
                    const float dt_scale = dt_wlc * 10.0f; // 1.0 at 10 Hz, scales smoothly at 1-2 Hz!
                    // Homeostatic metabolic sleep pressure builds gently on bank AND locally on region pick_k!
                    if (cfg_.c12_self_transform) {
                        m_sat = 1.0f - (1.0f - m_sat) * std::exp(-dt_wlc / 7.0f);
                        m_ten *= std::exp(-dt_wlc / 6.6f);
                        rk_m[2] = 1.0f - (1.0f - rk_m[2]) * std::exp(-dt_wlc / 2.2f);
                        if (rk_m[2] >= 0.78f) b.asm_resting[pick_k] = 1u;
                        rk_m[0] *= std::exp(-dt_wlc / 6.6f);
                        b.asm_wlc_fatigue[pick_k] = v4_minf(1.0f, b.asm_wlc_fatigue[pick_k] + 0.60f * v4_minf(dt_scale, 1.5f));
                    } else {
                        m_sat = v4_minf(1.0f, m_sat + 0.014f);
                        m_ten *= 0.985f;
                        rk_m[2] = v4_minf(1.0f, rk_m[2] + 0.045f);
                        if (rk_m[2] >= 0.78f) b.asm_resting[pick_k] = 1u;
                        rk_m[0] *= 0.985f;
                        b.asm_wlc_fatigue[pick_k] = v4_minf(1.0f, b.asm_wlc_fatigue[pick_k] + 0.60f);
                    }

                        uint32_t pick_m = 0u; float best_mx = -1e9f;
                        for (uint32_t m = 0; m < b.op_node_count; ++m) {
                            if (!b.op_nodes[m].active) continue;
                            const float ox = (1.0f - b.op_fatigue[m]) +
                                             0.12f * static_cast<float>(std::cos(0.53 * static_cast<double>(m) +
                                                 std::fmod(0.09 * static_cast<double>(b.wlc_tick), 6.2831853071795864769)));
                            if (ox > best_mx) { best_mx = ox; pick_m = m; }
                        }
                        b.op_fatigue[pick_m] = v4_minf(1.0f, b.op_fatigue[pick_m] + 0.52f);

                        // C11 (B3): Precision-safe 64-bit golden-ratio Weyl QMC (zero float32 collapse even at 10^15 ticks!)
                        const float u_qmc = precision_safe_qmc(b.wlc_tick);
                        const int   chosen_r   = (u_qmc < b.w_reg[0]) ? 0 : ((u_qmc < b.w_reg[0] + b.w_reg[1]) ? 1 : 2);
                        stats_.c11_qmc_regime_hist[chosen_r] += 1ULL;
                        const bool  is_reframe = (chosen_r == 2);
                        const bool  is_comp    = (chosen_r == 1);

                        if (is_reframe) {
                            // Regime 2: Tethered Geometric Re-Framing (I69) + Live Contrastive Mitosis (I72) + 2nd-Order Meta-Ops (I70)!
                            bool did_reframe = false;
                            if (b.synth_count > 0u) {
                                const uint32_t si = static_cast<uint32_t>(b.wlc_tick % b.synth_count);
                                const auto& sn = b.synth_pool[si];
                                if (sn.active && sn.src_a < K) {
                                    auto& sub = b.asm_subspaces[sn.src_a];
                                    if (!cfg_.c08_op_sham) {
                                        // Tethered Sanger rotation toward grounded SynthNode (keeps empirical anchor!)
                                        update_subspace_sanger(sub.U, sub.lp_ema, sub.init, sn.z, 0.14f, sham_rng_);
                                        if (!b.obs_transitions.empty()) {
                                            const auto& ot = b.obs_transitions[b.wlc_tick % b.obs_transitions.size()];
                                            update_subspace_sanger(sub.U, sub.lp_ema, sub.init, ot.delta, 0.06f, sham_rng_);
                                        }
                                        stats_.c08_reframes += 1ULL;
                                    }
                                    did_reframe = true;
                                }
                            }
                            // I72: Live Contrastive Operator-Induced Assembly Morphogenesis (Hit vs Miss Split!)
                            if (!cfg_.c08_op_sham && b.obs_transitions.size() >= 14u &&
                                b.mitosis_count < ContextBank::kMaxMitosisAxes && b.op_nodes[pick_m].active) {
                                const size_t Ntr_m = b.obs_transitions.size();
                                std::vector<size_t> hits_idx, miss_idx;
                                hits_idx.reserve(Ntr_m); miss_idx.reserve(Ntr_m);
                                for (size_t i = 0; i < Ntr_m; ++i) {
                                    const auto& ot = b.obs_transitions[i];
                                    if (ot.is_observed == 0u) continue;
                                    if (seq_cap > 0ULL && ot.dst_seq > seq_cap) continue;
                                    const float al = dot_n(ot.delta, b.op_nodes[pick_m].dir, kCDim);
                                    if (al >= 0.32f) hits_idx.push_back(i);
                                    else if (al < 0.18f) miss_idx.push_back(i);
                                }
                                if (hits_idx.size() >= 5u && miss_idx.size() >= 5u) {
                                    // Leave-half-out cross-validated Welch's t-test on hit vs miss source anchors
                                    float mu_htr[kCDim]{}, mu_mtr[kCDim]{};
                                    size_t n_htr = 0u, n_mtr = 0u;
                                    for (size_t k_i = 0; k_i < hits_idx.size(); k_i += 2u) {
                                        for (uint32_t d = 0; d < kCDim; ++d) mu_htr[d] += b.obs_transitions[hits_idx[k_i]].x_prev[d];
                                        ++n_htr;
                                    }
                                    for (size_t k_i = 0; k_i < miss_idx.size(); k_i += 2u) {
                                        for (uint32_t d = 0; d < kCDim; ++d) mu_mtr[d] += b.obs_transitions[miss_idx[k_i]].x_prev[d];
                                        ++n_mtr;
                                    }
                                    float u_cv[kCDim]{};
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        u_cv[d] = (mu_htr[d] / static_cast<float>(n_htr)) - (mu_mtr[d] / static_cast<float>(n_mtr));
                                    if (norm_n(u_cv, kCDim) > 1e-4f) {
                                        normalize_n(u_cv, kCDim);
                                        double mh = 0.0, mm = 0.0, vh = 0.0, vm = 0.0;
                                        size_t n_hte = 0u, n_mte = 0u;
                                        for (size_t k_i = 1; k_i < hits_idx.size(); k_i += 2u) {
                                            mh += dot_n(b.obs_transitions[hits_idx[k_i]].x_prev, u_cv, kCDim); ++n_hte;
                                        }
                                        for (size_t k_i = 1; k_i < miss_idx.size(); k_i += 2u) {
                                            mm += dot_n(b.obs_transitions[miss_idx[k_i]].x_prev, u_cv, kCDim); ++n_mte;
                                        }
                                        if (n_hte >= 2u && n_mte >= 2u) {
                                            mh /= static_cast<double>(n_hte);
                                            mm /= static_cast<double>(n_mte);
                                            for (size_t k_i = 1; k_i < hits_idx.size(); k_i += 2u) {
                                                double df = dot_n(b.obs_transitions[hits_idx[k_i]].x_prev, u_cv, kCDim) - mh;
                                                vh += df * df;
                                            }
                                            for (size_t k_i = 1; k_i < miss_idx.size(); k_i += 2u) {
                                                double df = dot_n(b.obs_transitions[miss_idx[k_i]].x_prev, u_cv, kCDim) - mm;
                                                vm += df * df;
                                            }
                                            vh /= static_cast<double>(n_hte - 1u);
                                            vm /= static_cast<double>(n_mte - 1u);
                                            const double t_cv = std::fabs(mh - mm) /
                                                std::sqrt(vh / static_cast<double>(n_hte) + vm / static_cast<double>(n_mte) + 1e-9);
                                            if (t_cv >= 2.2) {
                                                // Full contrastive axis u_split = unit(mu_hits - mu_misses)
                                                float mu_h[kCDim]{}, mu_m[kCDim]{}, u_split[kCDim]{};
                                                for (size_t idx : hits_idx)
                                                    for (uint32_t d = 0; d < kCDim; ++d) mu_h[d] += b.obs_transitions[idx].x_prev[d] / static_cast<float>(hits_idx.size());
                                                for (size_t idx : miss_idx)
                                                    for (uint32_t d = 0; d < kCDim; ++d) mu_m[d] += b.obs_transitions[idx].x_prev[d] / static_cast<float>(miss_idx.size());
                                                for (uint32_t d = 0; d < kCDim; ++d) u_split[d] = mu_h[d] - mu_m[d];
                                                normalize_n(u_split, kCDim);
                                                bool dup_ax = false;
                                                for (uint32_t ai = 0; ai < b.mitosis_count; ++ai) {
                                                    if (std::fabs(dot_n(u_split, b.mitosis_axes[ai], kCDim)) >= 0.78f) { dup_ax = true; break; }
                                                }
                                                if (!dup_ax) {
                                                    std::memcpy(b.mitosis_axes[b.mitosis_count], u_split, sizeof(u_split));
                                                    b.mitosis_count += 1u;
                                                    stats_.c08_mitosis_events += 1ULL;
                                                    // Differentiate specialized local subspace & reciprocally modulate wider field M_wide!
                                                    size_t target_k = pick_k;
                                                    if (b.assemblies.size() < kSigMaxAssemblies) {
                                                        AssemblySlot child{};
                                                        normalize_n(mu_m, kCDim);
                                                        std::memcpy(child.proto, mu_m, sizeof(child.proto));
                                                        lift_to_256(b, mu_m, b.assemblies[pick_k].z_anchor, child.z_anchor);
                                                        child.activity_ema = 0.35f;
                                                        child.m_slow[2] = 0.35f; // Epistemic specialization
                                                        child.m_hist[2] = 0.35f;
                                                        child.rec_r[2] = 0.50f;
                                                        child.has_hist = 1u;
                                                        child.last_ms = lifetime_ms;
                                                        child.last_decay_ms = lifetime_ms;
                                                        child.release_seq = b.max_public_release_seq;
                                                        child.anchor_release_seq = b.assemblies[pick_k].anchor_release_seq;
                                                        b.assemblies.push_back(child);
                                                        target_k = b.assemblies.size() - 1u;
                                                        b.asm_ids[target_k] = b.next_asm_id++;
                                                        b.asm_slot_init[target_k] = 1u;
                                                        b.asm_reg_init[target_k] = 0u;
                                                    }
                                                    auto& csub = b.asm_subspaces[target_k];
                                                    std::memcpy(csub.U[0], u_split, sizeof(u_split));
                                                    // Orthogonal second basis vector from miss centroid
                                                    float u2[kCDim]{};
                                                    float p0 = dot_n(mu_m, u_split, kCDim);
                                                    for (uint32_t d = 0; d < kCDim; ++d) u2[d] = mu_m[d] - p0 * u_split[d];
                                                    if (norm_n(u2, kCDim) > 1e-4f) {
                                                        normalize_n(u2, kCDim);
                                                        std::memcpy(csub.U[1], u2, sizeof(u2));
                                                    }
                                                    csub.init = 1u;
                                                    // Reciprocal upward influence on wider collective modulation field M_wide!
                                                    b.M_wide[2] = v4_clamp(b.M_wide[2] + 0.08f, -1.0f, 1.0f);
                                                    lp_gain_tick = v4_maxf(lp_gain_tick, 0.55f);
                                                    m_ten = v4_minf(1.0f, m_ten + 0.30f);
                                                    m_lp  = v4_minf(1.0f, m_lp  + 0.35f);
                                                    c08_acted = true;
                                                    bank_version_.fetch_add(1ULL, std::memory_order_release);

                                                    // Extract conditional local operator T_cond strictly inside miss_idx (MP-gated)!
                                                    if (miss_idx.size() >= 8u) {
                                                        float cand_c[kCDim]{};
                                                        std::memcpy(cand_c, b.obs_transitions[miss_idx[0]].delta, sizeof(cand_c));
                                                        normalize_n(cand_c, kCDim);
                                                        for (int it = 0; it < 12; ++it) {
                                                            float w_c[kCDim]{};
                                                            for (size_t idx : miss_idx) {
                                                                const float c = dot_n(b.obs_transitions[idx].delta, cand_c, kCDim);
                                                                for (uint32_t d = 0; d < kCDim; ++d) w_c[d] += c * b.obs_transitions[idx].delta[d];
                                                            }
                                                            if (norm_n(w_c, kCDim) < 1e-6f) break;
                                                            normalize_n(w_c, kCDim);
                                                            std::memcpy(cand_c, w_c, sizeof(cand_c));
                                                        }
                                                        float sgn_c = 0.0f, sum_sq_c = 0.0f;
                                                        for (size_t idx : miss_idx) {
                                                            const float al = dot_n(b.obs_transitions[idx].delta, cand_c, kCDim);
                                                            sgn_c += al; sum_sq_c += al * al;
                                                        }
                                                        if (sgn_c < 0.0f) for (uint32_t d = 0; d < kCDim; ++d) cand_c[d] = -cand_c[d];
                                                        const float rnd_c = static_cast<float>(miss_idx.size()) / static_cast<float>(kCDim);
                                                        const float mp_c = (1.0f + std::sqrt(rnd_c)) * (1.0f + std::sqrt(rnd_c));
                                                        if (sum_sq_c / v4_maxf(1.0f, mp_c) >= 1.25f) {
                                                            bool dup_op = false;
                                                            for (uint32_t om = 0; om < b.op_node_count; ++om) {
                                                                if (b.op_nodes[om].active && std::fabs(dot_n(cand_c, b.op_nodes[om].dir, kCDim)) >= 0.78f) {
                                                                    dup_op = true; break;
                                                                }
                                                            }
                                                            if (!dup_op) {
                                                                uint32_t slot = b.op_node_count;
                                                                if (slot >= ContextBank::kMaxOpNodes) {
                                                                    slot = 0u;
                                                                    for (uint32_t om = 1u; om < ContextBank::kMaxOpNodes; ++om)
                                                                        if (b.op_nodes[om].loo_coh < b.op_nodes[slot].loo_coh) slot = om;
                                                                } else {
                                                                    b.op_node_count += 1u;
                                                                }
                                                                auto& opn = b.op_nodes[slot];
                                                                opn = ContextBank::OpNode{};
                                                                std::memcpy(opn.dir, cand_c, sizeof(opn.dir));
                                                                for (size_t idx : miss_idx) {
                                                                    const float al = dot_n(b.obs_transitions[idx].delta, cand_c, kCDim);
                                                                    if (al > 0.25f) {
                                                                        for (uint32_t d = 0; d < V4_DIM; ++d)
                                                                            opn.dir_256[d] += al * b.obs_transitions[idx].z_delta_256[d];
                                                                    }
                                                                }
                                                                normalize_n(opn.dir_256, V4_DIM);
                                                                opn.loo_coh = v4_clamp(std::sqrt(sum_sq_c / static_cast<float>(miss_idx.size())), 0.0f, 1.0f);
                                                                opn.support_count = static_cast<uint32_t>(miss_idx.size());
                                                                opn.op_id = b.next_op_id++;
                                                                opn.is_observed = 0u; // STRICT invariant!
                                                                opn.active = 1u;
                                                                stats_.c08_cond_ops += 1ULL;
                                                                stats_.c08_ops_extracted += 1ULL;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // I70: Second-order Meta-Operator M = unit(T_b - T_a) applied to T_c -> T_c'
                            if (b.op_node_count >= 3u) {
                                const uint32_t ia = pick_m;
                                const uint32_t ib = (pick_m + 1u) % b.op_node_count;
                                const uint32_t ic = (pick_m + 2u) % b.op_node_count;
                                float meta_M[kCDim]{}, derived_T[kCDim]{};
                                for (uint32_t d = 0; d < kCDim; ++d) meta_M[d] = b.op_nodes[ib].dir[d] - b.op_nodes[ia].dir[d];
                                if (norm_n(meta_M, kCDim) > 0.35f) {
                                    normalize_n(meta_M, kCDim);
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        derived_T[d] = 0.72f * b.op_nodes[ic].dir[d] + 0.69f * meta_M[d];
                                    normalize_n(derived_T, kCDim);
                                    if (cfg_.c08_op_sham) rand_unit_vec(sham_rng_, derived_T, kCDim);
                                    // Test derived_T on pick_k via Empirical Witness Gate!
                                    float pred_m[kCDim]{};
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        pred_m[d] = 0.72f * b.assemblies[pick_k].proto[d] + 0.68f * derived_T[d];
                                    normalize_n(pred_m, kCDim);
                                    int best_j = -1; float best_sc = 0.38f;
                                    const auto& sub_k = b.asm_subspaces[pick_k];
                                    for (size_t j = 0; j < K; ++j) {
                                        if (j == pick_k) continue;
                                        if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                                        if (dot_n(b.assemblies[pick_k].proto, b.assemblies[j].proto, kCDim) >= 0.32f) continue;
                                        const float rc = dot_n(pred_m, b.assemblies[j].proto, kCDim);
                                        if (rc < 0.30f) continue; // Strict 64D empirical floor (prevents 2D subspace noise!)
                                        const float sc = sub_k.init
                                            ? (0.75f * rc + 0.25f * subspace_cos_n(sub_k.U, 0.50f, pred_m, b.assemblies[j].proto, kCDim))
                                            : rc;
                                        if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
                                    }
                                    if (best_j >= 0) {
                                        const uint64_t mhash = (static_cast<uint64_t>(pick_k) << 32) |
                                                               (static_cast<uint64_t>(best_j) << 16) |
                                                               (static_cast<uint64_t>(ia) << 8) |
                                                               (static_cast<uint64_t>(ib) << 4) | 2ULL;
                                        bool mseen = false;
                                        for (size_t hi = 0; hi < ContextBank::kSeenPairRing; ++hi)
                                            if (b.seen_pair_hashes[hi] == mhash) { mseen = true; break; }
                                        if (!mseen) {
                                        b.seen_pair_hashes[b.seen_hash_cursor % ContextBank::kSeenPairRing] = mhash;
                                        b.seen_hash_cursor += 1u;
                                        // Durable consolidation of grounded 2nd-order Meta-Operator discovery!
                                        const bool dur_meta = consolidate_durable(
                                            b.assemblies[pick_k].proto, b.assemblies[best_j].proto,
                                            static_cast<uint32_t>(pick_k), static_cast<uint32_t>(best_j), 3u);
                                        stats_.c08_meta_ops += 1ULL;
                                        stats_.c08_remote_awakenings += 1ULL;
                                        if (dur_meta) {
                                            stats_.c08_novel_discoveries += 1ULL;
                                            lp_gain_tick = v4_maxf(lp_gain_tick, 0.48f);
                                            rk_m[1] = v4_minf(1.0f, rk_m[1] + 0.30f);
                                            float zj_c256[V4_DIM]{};
                                            center_256(b, b.assemblies[best_j].z_anchor, zj_c256);
                                            gated_delta_write(b.W_endo_256, b.assemblies[pick_k].proto, zj_c256,
                                                              V4_DIM, kCDim, cfg_.alpha_endo, 0.30f);
                                            cap_frob(b.W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
                                            endo_update_assemblies_locked(b, b.assemblies[best_j].z_anchor, pred_m,
                                                                          0.38f, 0.30f, lifetime_ms, b.max_public_release_seq);
                                            if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                                                (void)b.recon.propose_endogenous_hypothesis(derived_T, b.next_op_id++, b.scope_bucket, lifetime_ms);
                                            }
                                            m_ten = v4_minf(1.0f, m_ten + 0.25f);
                                            m_lp  = v4_minf(1.0f, m_lp  + 0.30f);
                                            c08_acted = true;
                                            bank_version_.fetch_add(1ULL, std::memory_order_release);
                                        } else {
                                            stats_.c08_rehearsals += 1ULL;
                                            rk_m[1] *= 0.88f;
                                            m_lp *= 0.90f;
                                        }
                                        }
                                    }
                                }
                            }
                            // C09 (I77): Gauge-Invariant Operator-Affordance Commutator Chaining A_n A_m = J[m,n] u_n v_m^T!
                            if (cfg_.c09_func_geom && b.bilin_op_count >= 2u) {
                                const uint32_t bm = static_cast<uint32_t>(b.wlc_tick % b.bilin_op_count);
                                if (b.bilin_ops[bm].active) {
                                    uint32_t best_bn = bm;
                                    float best_abs_j = 0.26f;
                                    for (uint32_t bn = 0; bn < b.bilin_op_count; ++bn) {
                                        if (bn == bm || !b.bilin_ops[bn].active) continue;
                                        const float aj = std::fabs(b.comm_J[bm * ContextBank::kMaxBilinOps + bn]);
                                        if (aj > best_abs_j) { best_abs_j = aj; best_bn = bn; }
                                    }
                                    if (best_bn != bm) {
                                        const float jval = b.comm_J[bm * ContextBank::kMaxBilinOps + best_bn];
                                        const float app_k = dot_n(b.bilin_ops[bm].v_dom, b.assemblies[pick_k].proto, kCDim);
                                        if (std::fabs(app_k) > 0.12f) {
                                            float pred_c[kCDim]{};
                                            const float sgn = (app_k >= 0.0f) ? 1.0f : -1.0f;
                                            for (uint32_t d = 0; d < kCDim; ++d) {
                                                pred_c[d] = b.assemblies[pick_k].proto[d] +
                                                            0.50f * sgn * b.bilin_ops[bm].u_eff[d] +
                                                            0.50f * sgn * jval * b.bilin_ops[best_bn].u_eff[d];
                                            }
                                            normalize_n(pred_c, kCDim);
                                            int cj = -1; float csc = 0.38f;
                                            for (size_t j = 0; j < K; ++j) {
                                                if (j == pick_k) continue;
                                                if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                                                if (dot_n(b.assemblies[pick_k].proto, b.assemblies[j].proto, kCDim) >= 0.35f) continue;
                                                const float rc = dot_n(pred_c, b.assemblies[j].proto, kCDim);
                                                if (rc > csc) { csc = rc; cj = static_cast<int>(j); }
                                            }
                                            if (cj >= 0) {
                                                if (consolidate_durable(b.assemblies[pick_k].proto, b.assemblies[cj].proto,
                                                                        static_cast<uint32_t>(pick_k), static_cast<uint32_t>(cj), 3u)) {
                                                    stats_.c09_comm_links += 1ULL;
                                                    stats_.c08_chained_discoveries += 1ULL;
                                                    stats_.c08_novel_discoveries += 1ULL;
                                                    stats_.c08_remote_awakenings += 1ULL;
                                                    lp_gain_tick = v4_maxf(lp_gain_tick, 0.55f);
                                                    rk_m[1] = v4_minf(1.0f, rk_m[1] + 0.35f);
                                                    if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                                                        float chain_dir[kCDim]{};
                                                        for (uint32_t d = 0; d < kCDim; ++d) {
                                                            chain_dir[d] = b.bilin_ops[bm].u_eff[d] + jval * b.bilin_ops[best_bn].u_eff[d];
                                                        }
                                                        normalize_n(chain_dir, kCDim);
                                                        (void)b.recon.propose_endogenous_hypothesis(chain_dir, b.next_op_id++, b.scope_bucket, lifetime_ms);
                                                    }
                                                    c08_acted = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // C09 (I78): Dual-Gated Redundant-Region Merge (high proto cos + high law agreement -> merge weaker into stronger!)
                            if (cfg_.c09_func_geom && !cfg_.c09_op_sham && (b.wlc_tick % 32ULL) == 0ULL && b.assemblies.size() >= 4u) {
                                const size_t curK = std::min(b.assemblies.size(), kSigMaxAssemblies);
                                int m_keep = -1, m_drop = -1;
                                const float m_nom_m[4] = {0.50f, 0.30f, 0.30f, 0.50f};
                                for (size_t i = 0; i < curK && m_drop < 0; ++i) {
                                    if (!b.asm_reg_init[i]) continue;
                                    for (size_t j = i + 1u; j < curK; ++j) {
                                        if (!b.asm_reg_init[j]) continue;
                                        if (dot_n(b.assemblies[i].proto, b.assemblies[j].proto, kCDim) < 0.88f) continue;
                                        // Check per-region metaregulatory law agreement (TV <= 0.12)
                                        float pi[3]{}, pj[3]{}, mli = -1e9f, mlj = -1e9f, esi = 0.0f, esj = 0.0f;
                                        for (int r = 0; r < 3; ++r) {
                                            for (int c = 0; c < 4; ++c) {
                                                pi[r] += b.asm_theta_reg[i][r][c] * m_nom_m[c];
                                                pj[r] += b.asm_theta_reg[j][r][c] * m_nom_m[c];
                                            }
                                            mli = v4_maxf(mli, pi[r]); mlj = v4_maxf(mlj, pj[r]);
                                        }
                                        for (int r = 0; r < 3; ++r) { pi[r] = std::exp(pi[r] - mli); esi += pi[r]; pj[r] = std::exp(pj[r] - mlj); esj += pj[r]; }
                                        float tv_ij = 0.0f;
                                        for (int r = 0; r < 3; ++r) tv_ij += 0.5f * std::fabs(pi[r] / v4_maxf(1e-8f, esi) - pj[r] / v4_maxf(1e-8f, esj));
                                        if (tv_ij <= 0.12f) {
                                            const bool i_stronger = (b.assemblies[i].exposure_count >= b.assemblies[j].exposure_count);
                                            m_keep = static_cast<int>(i_stronger ? i : j);
                                            m_drop = static_cast<int>(i_stronger ? j : i);
                                            break;
                                        }
                                    }
                                }
                                if (m_keep >= 0 && m_drop >= 0 &&
                                    m_drop != static_cast<int>(pick_k) &&
                                    static_cast<int>(b.assemblies.size() - 1u) != static_cast<int>(pick_k)) {
                                    const size_t kk = static_cast<size_t>(m_keep);
                                    const size_t dd = static_cast<size_t>(m_drop);
                                    const size_t last = b.assemblies.size() - 1u;
                                    // Blend prototype gently & preserve survivor m_hist immutably
                                    for (uint32_t d = 0; d < kCDim; ++d) {
                                        b.assemblies[kk].proto[d] = 0.75f * b.assemblies[kk].proto[d] + 0.25f * b.assemblies[dd].proto[d];
                                    }
                                    normalize_n(b.assemblies[kk].proto, kCDim);
                                    b.assemblies[kk].exposure_count += b.assemblies[dd].exposure_count;
                                    // Cleanly swap-remove slot dd with last slot, updating all parallel arrays & invalidating stale rel_nodes & synth_pool
                                    for (uint32_t r = 0; r < b.rel_node_count; ++r) {
                                        auto& rn = b.rel_nodes[r];
                                        if (rn.active && (rn.src_a == dd || rn.src_b == dd || rn.src_a == last || rn.src_b == last)) {
                                            std::memset(rn.proto_delta, 0, sizeof(rn.proto_delta));
                                            rn.src_id_a = 0ULL; rn.src_id_b = 0ULL; rn.active = 0u; rn.g2_mask = 0u;
                                            const uint32_t cbit = ~(1u << r);
                                            for (uint32_t q = 0; q < b.rel_node_count; ++q) b.rel_nodes[q].g2_mask &= cbit;
                                        }
                                    }
                                    for (uint32_t si = 0; si < b.synth_count && si < ContextBank::kMaxSynthNodes; ++si) {
                                        auto& sn = b.synth_pool[si];
                                        if (!sn.active) continue;
                                        if (sn.src_a == static_cast<uint32_t>(dd)) {
                                            sn.active = 0u;
                                        } else if (dd != last && sn.src_a == static_cast<uint32_t>(last)) {
                                            sn.src_a = static_cast<uint32_t>(dd);
                                        }
                                    }
                                    if (dd != last) {
                                        b.assemblies[dd] = b.assemblies[last];
                                        b.asm_ids[dd] = b.asm_ids[last];
                                        b.asm_phase[dd] = b.asm_phase[last];
                                        b.asm_omega[dd] = b.asm_omega[last];
                                        b.asm_fatigue[dd] = b.asm_fatigue[last];
                                        b.asm_slot_init[dd] = b.asm_slot_init[last];
                                        b.asm_subspaces[dd] = b.asm_subspaces[last];
                                        b.asm_wlc_fatigue[dd] = b.asm_wlc_fatigue[last];
                                        std::memcpy(b.asm_theta_reg[dd], b.asm_theta_reg[last], sizeof(b.asm_theta_reg[dd]));
                                        std::memcpy(b.asm_m_endo[dd], b.asm_m_endo[last], sizeof(b.asm_m_endo[dd]));
                                        b.asm_lp_base[dd] = b.asm_lp_base[last];
                                        b.asm_resting[dd] = b.asm_resting[last];
                                        b.asm_reg_init[dd] = b.asm_reg_init[last];
                                        b.asm_wake_cooldown[dd] = b.asm_wake_cooldown[last];
                                        for (size_t j = 0; j < kSigMaxAssemblies; ++j) {
                                            b.C_couple[dd * kSigMaxAssemblies + j] = b.C_couple[last * kSigMaxAssemblies + j];
                                            b.C_couple[j * kSigMaxAssemblies + dd] = b.C_couple[j * kSigMaxAssemblies + last];
                                        }
                                        b.C_couple[dd * kSigMaxAssemblies + dd] = 0.0f;
                                    }
                                    b.assemblies.pop_back();
                                    b.asm_ids[last] = 0ULL;
                                    b.asm_phase[last] = 0.0f;
                                    b.asm_omega[last] = 0.0f;
                                    b.asm_fatigue[last] = 0.0f;
                                    b.asm_slot_init[last] = 0u;
                                    b.asm_subspaces[last] = ContextBank::AsmSubspace{};
                                    b.asm_wlc_fatigue[last] = 0.0f;
                                    std::memset(b.asm_theta_reg[last], 0, sizeof(b.asm_theta_reg[last]));
                                    std::memset(b.asm_m_endo[last], 0, sizeof(b.asm_m_endo[last]));
                                    b.asm_lp_base[last] = 0.0f;
                                    b.asm_resting[last] = 0u;
                                    b.asm_reg_init[last] = 0u;
                                    b.asm_wake_cooldown[last] = 0u;
                                    for (size_t j = 0; j < kSigMaxAssemblies; ++j) {
                                        b.C_couple[last * kSigMaxAssemblies + j] = 0.0f;
                                        b.C_couple[j * kSigMaxAssemblies + last] = 0.0f;
                                    }
                                    stats_.c09_region_merges += 1ULL;
                                    c08_acted = true;
                                    bank_version_.fetch_add(1ULL, std::memory_order_release);
                                }
                            }
                            if (did_reframe) {
                                // Never drain metabolic sleep pressure m_sat during active reframing!
                                // Decay m_ap & m_lp so the NEXT wake enters Concrete/Compositional exploration!
                                m_ap = v4_maxf(0.05f, m_ap * 0.82f);
                                m_lp = v4_maxf(0.0f, m_lp * 0.94f);
                                m_sat = v4_minf(1.0f, m_sat + 0.025f);
                                c08_acted = true;
                            } else {
                                m_sat = v4_minf(1.0f, m_sat + 0.05f);
                            }
                        } else {
                            // Regime 0 (Concrete 1-hop) or Regime 1 (Compositional T_a+T_b & Counterfactual Inverse -T_m)
                            float pred[kCDim]{};
                            if (is_comp) {
                                if ((b.wlc_tick & 1ULL) == 0ULL) {
                                    // Counterfactual inverse: p_k - T_m
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        pred[d] = 0.72f * b.assemblies[pick_k].proto[d] - 0.68f * b.op_nodes[pick_m].dir[d];
                                } else {
                                    // 2-hop composition: p_k + 0.55*T_a + 0.55*T_b
                                    const uint32_t m2 = (pick_m + 1u + static_cast<uint32_t>(b.wlc_tick % std::max<uint32_t>(1u, b.op_node_count - 1u))) % b.op_node_count;
                                    for (uint32_t d = 0; d < kCDim; ++d)
                                        pred[d] = 0.58f * b.assemblies[pick_k].proto[d] + 0.55f * b.op_nodes[pick_m].dir[d] + 0.55f * b.op_nodes[m2].dir[d];
                                }
                            } else {
                                for (uint32_t d = 0; d < kCDim; ++d)
                                    pred[d] = 0.72f * b.assemblies[pick_k].proto[d] + 0.68f * b.op_nodes[pick_m].dir[d];
                            }
                            normalize_n(pred, kCDim);

                            // Empirical Witness Gate against distinct remote observed assemblies AND Hot-64 observed cues!
                            int best_j = -1; bool best_is_cue = false; float best_sc = 0.38f;
                            const auto& sub_k = b.asm_subspaces[pick_k];
                            for (size_t j = 0; j < K; ++j) {
                                if (j == pick_k) continue;
                                if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                                const float rc = dot_n(b.assemblies[pick_k].proto, b.assemblies[j].proto, kCDim);
                                if (rc >= 0.35f) continue;
                                const float prc = dot_n(pred, b.assemblies[j].proto, kCDim);
                                if (prc < 0.30f) continue; // Strict 64D empirical floor!
                                const float sc = sub_k.init
                                    ? (0.75f * prc + 0.25f * subspace_cos_n(sub_k.U, 0.50f, pred, b.assemblies[j].proto, kCDim))
                                    : prc;
                                if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); best_is_cue = false; }
                            }
                            // Also check Hot-64 observed cues (expands grounded manifold 30x in O(1) ~4us!)
                            if (best_j < 0 && !b.cues.empty()) {
                                const size_t nc = b.cues.size();
                                const size_t c0 = static_cast<size_t>(b.wlc_tick % nc);
                                const size_t probe_n = std::min<size_t>(nc, 16u);
                                for (size_t off_c = 0; off_c < probe_n; ++off_c) {
                                    const size_t ci = (c0 + off_c) % nc;
                                    const auto& cq = b.cues[ci];
                                    if (seq_cap > 0ULL && cq.release_seq > seq_cap) continue;
                                    const float rc = dot_n(b.assemblies[pick_k].proto, cq.key_to, kCDim);
                                    if (rc >= 0.35f) continue;
                                    const float prc = dot_n(pred, cq.key_to, kCDim);
                                    if (prc < 0.32f) continue; // Strict 64D empirical floor!
                                    const float sc = sub_k.init
                                        ? (0.75f * prc + 0.25f * subspace_cos_n(sub_k.U, 0.50f, pred, cq.key_to, kCDim))
                                        : prc;
                                    if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(ci); best_is_cue = true; }
                                }
                            }

                            if (best_j >= 0) {
                                const uint64_t phash = (static_cast<uint64_t>(pick_k) << 32) |
                                                       (static_cast<uint64_t>(best_j) << 16) |
                                                       (static_cast<uint64_t>(pick_m) << 4) |
                                                       (best_is_cue ? 8ULL : 0ULL) |
                                                       (is_comp ? 1ULL : 0ULL);
                                bool seen = false;
                                for (size_t hi = 0; hi < ContextBank::kSeenPairRing; ++hi) {
                                    if (b.seen_pair_hashes[hi] == phash) { seen = true; break; }
                                }
                                if (!seen) {
                                    b.seen_pair_hashes[b.seen_hash_cursor % ContextBank::kSeenPairRing] = phash;
                                    b.seen_hash_cursor += 1u;
                                    const uint32_t sslot = (b.synth_count < ContextBank::kMaxSynthNodes)
                                        ? b.synth_count++
                                        : (b.synth_cursor++ % ContextBank::kMaxSynthNodes);
                                    auto& sn = b.synth_pool[sslot];
                                    sn = ContextBank::SynthNode{};
                                    std::memcpy(sn.z, pred, sizeof(sn.z));
                                    sn.op_id = b.op_nodes[pick_m].op_id;
                                    sn.src_a = static_cast<uint32_t>(pick_k);
                                    sn.src_b = static_cast<uint32_t>(best_j);
                                    sn.gen_depth = is_comp ? 2u : 1u;
                                    sn.is_observed = 0u;
                                    sn.active = 1u;

                                    stats_.c08_remote_awakenings += 1ULL;
                                    if (is_comp) stats_.c08_comp_discoveries += 1ULL;
                                    const float* witness_z256 = best_is_cue ? b.cues[best_j].z_to : b.assemblies[best_j].z_anchor;
                                    float zj_c256[V4_DIM]{};
                                    center_256(b, witness_z256, zj_c256);
                                    // C08 Wave 12 (V4SF v11, I74): Sparse Non-Interfering Durable Consolidation Gate!
                                    // Checks durable_bank FIRST (zero linear interference!), then checks W_endo_256!
                                    const float* wit64 = best_is_cue ? b.cues[best_j].key_to : b.assemblies[best_j].proto;
                                    const uint32_t dst_reg = best_is_cue ? static_cast<uint32_t>(K) : static_cast<uint32_t>(best_j);
                                    const bool dur_new = consolidate_durable(
                                        b.assemblies[pick_k].proto, wit64,
                                        static_cast<uint32_t>(pick_k), dst_reg, is_comp ? 2u : 1u);
                                    if (dur_new) {
                                        stats_.c08_novel_discoveries += 1ULL;
                                        gated_delta_write(b.W_endo_256, b.assemblies[pick_k].proto, zj_c256,
                                                          V4_DIM, kCDim, cfg_.alpha_endo, 0.25f);
                                        cap_frob(b.W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
                                        endo_update_assemblies_locked(b, witness_z256, pred,
                                                                      0.35f, 0.28f, lifetime_ms, b.max_public_release_seq);
                                        m_ten = v4_minf(1.0f, m_ten + 0.22f);
                                        m_lp  = v4_minf(1.0f, m_lp  + 0.28f);
                                        rk_m[0] = v4_minf(1.0f, rk_m[0] + 0.22f);
                                        rk_m[1] = v4_minf(1.0f, rk_m[1] + 0.28f);
                                        lp_gain_tick = v4_maxf(lp_gain_tick, 0.35f);
                                    } else {
                                        // Already durably consolidated -> Rehearsal (ZERO LP inflation!)
                                        stats_.c08_rehearsals += 1ULL;
                                        m_lp *= 0.88f;
                                        m_ap  = v4_minf(1.0f, m_ap + 0.06f);
                                        m_sat = v4_minf(1.0f, m_sat + 0.03f);
                                        rk_m[1] *= 0.85f;
                                        rk_m[3] = v4_minf(1.0f, rk_m[3] + 0.08f);
                                    }
                                    // Emergent Durable Chaining (I74): use durable discoveries as foundations for 2-hop chains!
                                    if (!cfg_.c08_op_sham && b.durable_count >= 2u && (is_comp || is_reframe)) {
                                        for (uint32_t s1 = 0; s1 < b.durable_count; ++s1) {
                                            if (!b.durable_bank[s1].active || dot_n(b.durable_bank[s1].key, b.assemblies[pick_k].proto, kCDim) < 0.65f) continue;
                                            for (uint32_t s2 = 0; s2 < b.durable_count; ++s2) {
                                                if (s2 == s1 || !b.durable_bank[s2].active) continue;
                                                if (dot_n(b.durable_bank[s2].key, b.durable_bank[s1].val, kCDim) < 0.55f) continue;
                                                // Check if s2.val is empirically witnessed by a remote real assembly!
                                                int wj = -1; float wsc = 0.42f;
                                                for (size_t j = 0; j < K; ++j) {
                                                    if (j == pick_k) continue;
                                                    if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                                                    if (dot_n(b.assemblies[pick_k].proto, b.assemblies[j].proto, kCDim) >= 0.35f) continue;
                                                    const float sc = dot_n(b.durable_bank[s2].val, b.assemblies[j].proto, kCDim);
                                                    if (sc > wsc) { wsc = sc; wj = static_cast<int>(j); }
                                                }
                                                if (wj >= 0) {
                                                    const uint8_t ng = static_cast<uint8_t>(std::min<int>(3, std::max<int>(b.durable_bank[s1].gen_depth, b.durable_bank[s2].gen_depth) + 1));
                                                    if (consolidate_durable(b.assemblies[pick_k].proto, b.assemblies[wj].proto,
                                                                            static_cast<uint32_t>(pick_k), static_cast<uint32_t>(wj), ng)) {
                                                        stats_.c08_chained_discoveries += 1ULL;
                                                        if (cfg_.c12_self_transform && !cfg_.c09_op_sham &&
                                                            b.c11_refl_dirty == 0u && b.bilin_op_count >= 2u &&
                                                            b.c09_raw_obs.size() >= 48u &&
                                                            b.c11_refl_count < ContextBank::kMaxReflNodes) {
                                                            // C12 (I132): Earned self-renewal on verified chained discovery (ZERO <3 cap!)
                                                            b.c12_sloop_reopens += 1u;
                                                            b.c12_sloop_active = 1u;
                                                            b.c11_refl_dirty = 1u;
                                                            b.c12_endo_ready = 1u;
                                                            stats_.c12_sloop_reopens += 1ULL;
                                                        }
                                                        stats_.c08_novel_discoveries += 1ULL;
                                                        stats_.c08_remote_awakenings += 1ULL;
                                                        lp_gain_tick = v4_maxf(lp_gain_tick, 0.52f);
                                                        rk_m[1] = v4_minf(1.0f, rk_m[1] + 0.35f);
                                                    }
                                                    break;
                                                }
                                            }
                                            break;
                                        }
                                    }
                                    c08_acted = true;
                                    bank_version_.fetch_add(1ULL, std::memory_order_release);
                                } else {
                                    m_sat = v4_minf(1.0f, m_sat + 0.05f);
                                    m_lp *= 0.94f;
                                    m_ap  = v4_minf(1.0f, m_ap + 0.04f);
                                }
                            } else {
                                m_sat = v4_minf(1.0f, m_sat + 0.04f);
                                m_ten *= 0.97f;
                                m_lp  *= 0.95f;
                                m_ap   = v4_minf(1.0f, m_ap + 0.025f);
                            }
                        }
                        // C08 Wave 12 (V4SF v11, I75): Per-region online adaptation of asm_theta_reg[pick_k][3x4]!
                        // Each region evolves its OWN computational law from genuine non-redundant LP!
                        if (!cfg_.c08_op_sham) {
                            const float radv = lp_gain_tick - b.asm_lp_base[pick_k];
                            b.asm_lp_base[pick_k] = v4_clamp(0.92f * b.asm_lp_base[pick_k] + 0.08f * lp_gain_tick, 0.0f, 1.0f);
                            const float adv = lp_gain_tick - b.lp_baseline;
                            b.lp_baseline = v4_clamp(0.94f * b.lp_baseline + 0.06f * lp_gain_tick, 0.0f, 1.0f);
                            for (int r = 0; r < 3; ++r) {
                                const float grad = ((r == chosen_r) ? 1.0f : 0.0f) - b.w_reg[r];
                                for (int c = 0; c < 4; ++c) {
                                    b.asm_theta_reg[pick_k][r][c] = v4_clamp(
                                        b.asm_theta_reg[pick_k][r][c] + 0.14f * radv * grad * rk_m[c], -3.0f, 3.0f);
                                    b.theta_reg[r][c] = v4_clamp(
                                        b.theta_reg[r][c] + 0.06f * adv * grad * b.m_endo[c], -3.0f, 3.0f);
                                }
                            }
                            // C12 (I127, replacing cloning-pull I121): STC-Faithful Non-Cloning Excitability Catalysis!
                            // Donor pick_k's grounded PRP (radv > 0.02) does NOT copy asm_theta_reg[pick_k] into j
                            // (which contracted LawTV 0.0298->0.0109 in Wave 3A!). Instead, it boosts tagged neighbor j's
                            // LOCAL exploratory aperture (asm_m_endo[j][3]) and relieves satiation (asm_m_endo[j][2])
                            // with convergence immunity (skip already-thriving j), preserving 100% regional LawTV!
                            if (cfg_.c12_self_transform && !cfg_.c12_disable_catalysis && !cfg_.c09_op_sham && radv > 0.02f) {
                                const float prp = v4_clamp(radv * 2.5f, 0.0f, 1.0f);
                                for (size_t j = 0; j < K; ++j) {
                                    if (j == pick_k || !b.asm_reg_init[j]) continue;
                                    const float ov = v4_maxf(0.0f, dot_n(b.assemblies[pick_k].proto, b.assemblies[j].proto, kCDim) - 0.15f);
                                    const float c_link = v4_maxf(std::fabs(b.C_couple[pick_k * kSigMaxAssemblies + j]), ov);
                                    if (c_link <= 0.04f) continue;
                                    // Local STC eligibility + convergence immunity: unresolved tension & not outperforming pick_k
                                    if (b.asm_m_endo[j][0] <= 0.10f || b.asm_m_endo[j][1] > rk_m[1] + 0.05f) continue;
                                    const float exc_boost = 0.12f * prp * v4_minf(1.0f, c_link * 2.0f);
                                    if (exc_boost > 1e-4f) {
                                        // Boost j's OWN exploratory aperture & relieve satiation (ZERO weight cloning!)
                                        b.asm_m_endo[j][3] = v4_minf(1.0f, b.asm_m_endo[j][3] + exc_boost);
                                        b.asm_m_endo[j][2] = v4_maxf(0.0f, b.asm_m_endo[j][2] - 0.8f * exc_boost);
                                        if (b.asm_resting[j] && b.asm_m_endo[j][2] <= 0.35f && b.asm_wake_cooldown[j] == 0u) {
                                            b.asm_resting[j] = 0u;
                                            b.asm_wake_cooldown[j] = 12u;
                                            stats_.c08_cross_region_wakes += 1ULL;
                                            b.c12_endo_ready = 1u; // Grounded neighbor wake lawfully schedules local event!
                                        }
                                        stats_.c12_catalytic_transfers += 1ULL;
                                    }
                                }
                            }
                            // C12 (I130 + I133): Deterministic Geometry- & Fatigue-Guided Associative Competition
                            // (ZERO modulo clock AND ZERO QMC coin-flip starvation!). Runs on every event sweep
                            // while unexhausted slots exist; each attempted focus slot raises local refractory fatigue
                            // so settled banks naturally exhaust to 0.000 Hz without any periodic heartbeat!
                            if (cfg_.c12_self_transform && !cfg_.c09_op_sham && b.durable_count >= 6u) {
                                const uint32_t nd = std::min<uint32_t>(b.durable_count, static_cast<uint32_t>(ContextBank::kMaxDurableTraces));
                                const bool has_sub = (pick_k < kSigMaxAssemblies && b.asm_subspaces[pick_k].init);
                                // Try up to 4 unexhausted focus slots per event sweep (bounded O(1) per event)
                                for (int assoc_try = 0; assoc_try < 4; ++assoc_try) {
                                    uint32_t s1 = nd;
                                    float best_sc1 = 0.15f; // require unexhausted slot excitability!
                                    float d1_best[kCDim]{};
                                    for (uint32_t i = 0; i < nd; ++i) {
                                        if (!b.durable_bank[i].active || b.c12_slot_fatigue[i] >= 0.70f) continue;
                                        float di[kCDim]{};
                                        for (uint32_t d = 0; d < kCDim; ++d) di[d] = b.durable_bank[i].val[d] - b.durable_bank[i].key[d];
                                        if (norm_n(di, kCDim) <= 0.15f) continue;
                                        normalize_n(di, kCDim);
                                        const float g_align = has_sub ? std::fabs(dot_n(di, b.asm_subspaces[pick_k].U[0], kCDim)) : 0.5f;
                                        const float sc = (0.35f + 0.65f * g_align) * b.durable_bank[i].strength * (1.0f - b.c12_slot_fatigue[i]);
                                        if (sc > best_sc1) {
                                            best_sc1 = sc;
                                            s1 = i;
                                            std::memcpy(d1_best, di, sizeof(d1_best));
                                        }
                                    }
                                    if (s1 >= nd) break; // All slots fatigued -> clean 0 Hz termination!
                                    uint32_t s2 = nd;
                                    float best_sc2 = 0.72f;
                                    float d2_best[kCDim]{};
                                    for (uint32_t j = 0; j < nd; ++j) {
                                        if (j == s1 || !b.durable_bank[j].active) continue;
                                        if (b.durable_bank[j].src_region == b.durable_bank[s1].src_region) continue;
                                        if (std::fabs(dot_n(b.durable_bank[s1].key, b.durable_bank[j].key, kCDim)) >= 0.35f) continue;
                                        float dj[kCDim]{};
                                        for (uint32_t d = 0; d < kCDim; ++d) dj[d] = b.durable_bank[j].val[d] - b.durable_bank[j].key[d];
                                        if (norm_n(dj, kCDim) <= 0.15f) continue;
                                        normalize_n(dj, kCDim);
                                        const float rel_cos = dot_n(d1_best, dj, kCDim);
                                        const float sc2 = rel_cos * (1.0f - 0.5f * b.c12_slot_fatigue[j]);
                                        if (rel_cos > 0.72f && sc2 > best_sc2) {
                                            best_sc2 = sc2;
                                            s2 = j;
                                            std::memcpy(d2_best, dj, sizeof(d2_best));
                                        }
                                    }
                                    b.c12_slot_fatigue[s1] = v4_minf(0.98f, b.c12_slot_fatigue[s1] + 0.90f);
                                    b.c12_endo_ready = 1u; // Continue hardware-speed event pass until all unexhausted slots are scanned -> then 0 Hz!
                                    if (s2 < nd) {
                                        b.c12_slot_fatigue[s2] = v4_minf(0.98f, b.c12_slot_fatigue[s2] + 0.50f);
                                        float bridged_val[kCDim]{};
                                        for (uint32_t d = 0; d < kCDim; ++d) {
                                            bridged_val[d] = b.durable_bank[s2].key[d] + 0.5f * (d1_best[d] + d2_best[d]);
                                        }
                                        normalize_n(bridged_val, kCDim);
                                        const uint64_t prev_nov = stats_.c11_novel_consolidations;
                                        if (consolidate_durable(b.durable_bank[s2].key, bridged_val,
                                                                b.durable_bank[s1].src_region,
                                                                b.durable_bank[s2].dst_region, 3u) &&
                                            stats_.c11_novel_consolidations > prev_nov) {
                                            stats_.c12_analogy_bridges += 1ULL;
                                            if (pick_k < kSigMaxAssemblies) {
                                                float bdir[kCDim]{};
                                                for (uint32_t d = 0; d < kCDim; ++d) bdir[d] = 0.5f * (d1_best[d] + d2_best[d]);
                                                if (norm_n(bdir, kCDim) > 1e-4f) {
                                                    normalize_n(bdir, kCDim);
                                                    auto& sub = b.asm_subspaces[pick_k];
                                                    update_subspace_sanger(sub.U, sub.lp_ema, sub.init, bdir, 0.20f, sham_rng_);
                                                }
                                            }
                                            if (b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 48u &&
                                                b.c11_refl_count < ContextBank::kMaxReflNodes) {
                                                b.c11_refl_dirty = 1u;
                                                b.c12_sloop_active = 1u;
                                                b.c12_sloop_reopens += 1u;
                                                stats_.c12_sloop_reopens += 1ULL;
                                            }
                                            b.c12_endo_ready = 1u;
                                            b.c12_last_novel_ms = lifetime_ms;
                                            c08_acted = true;
                                            break; // Verified bridge transforms Phi -> self-renews next event sweep!
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. Unstarve ReflectiveInterestField sweeps whenever any interest is AWAKE!
                if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.mode != SigLawMode::SHAM_CMOD &&
                    b.recon.stats().active_awake > 0u) {
                    ReconConfig rcfg{};
                    rcfg.law = cfg_.c07_recon_law;
                    rcfg.birth_conflict = 0.28f;
                    rcfg.wake_sim = 0.34f;
                    rcfg.calibrated_fixed_point = (cfg_.c08_calibrated_recon || cfg_.c08_self_dev) ? 1u : 0u;
                    b.recon.set_config(rcfg);
                    if (b.recon.silence_sweep(lifetime_ms, b.max_public_release_seq,
                                              static_cast<uint64_t>(cfg_.sham_seed)) > 0u) {
                        c08_acted = true;
                    }
                }
            }
        }
        if (c08_acted) {
            stats_.c11_productive_sweeps += 1ULL;
            last_sweep_ms_ = lifetime_ms;
            refresh_stats_locked();
            return out;
        }
        if (cfg_.c08_self_dev) {
            refresh_stats_locked();
        }
        // C07 Wave 15 (I63): Even when all C05 concerns are habituated (where V4 previously hit
        // retSk = 5,846 and froze!), advance supercritical Kuramoto-fatigue phase dynamics across
        // acquired assemblies. Zero timers, zero random noise, zero W_fwd/W_rev/m_hist mutation!
        if (cfg_.c07_phase_ctc && cfg_.disp_law == DispositionLaw::MULTISCALE_FULL &&
            !cfg_.sever_coupling && !cfg_.freeze_disposition) {
            constexpr float kTwoPi = 6.283185307f;
            bool any_burst = false;
            for (auto& b : banks_) {
                // PI B3: Conservative causal release watermark gate when seq_cap is nonzero
                if (seq_cap > 0ULL && b.max_public_release_seq > seq_cap) continue;
                const size_t K = std::min(b.assemblies.size(), kSigMaxAssemblies);
                if (K < 3u) continue;
                // PI B2: Ensure every occupied slot has initialized identity and Kuramoto phase/omega
                for (size_t k = 0; k < K; ++k) {
                    if (b.asm_ids[k] == 0ULL) b.asm_ids[k] = b.next_asm_id++;
                    if (!b.asm_slot_init[k] || b.asm_omega[k] <= 0.0f) {
                        b.asm_omega[k] = 0.11f + 0.13f * (static_cast<float>((k * 7u + 1u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
                        b.asm_phase[k] = kTwoPi * (static_cast<float>((b.asm_ids[k] * 13u) % kSigMaxAssemblies) / static_cast<float>(kSigMaxAssemblies));
                        b.asm_fatigue[k] = 0.0f;
                        b.asm_slot_init[k] = 1u;
                    }
                }
                b.asm_phase_init = 1u;
                // Advance coupled Kuramoto phase + slow fatigue recovery
                float dphi[kSigMaxAssemblies]{};
                for (size_t k = 0; k < K; ++k) {
                    dphi[k] = b.asm_omega[k];
                    for (size_t j = 0; j < K; ++j) {
                        if (j == k) continue;
                        const float ckj = b.C_couple[k * kSigMaxAssemblies + j];
                        if (ckj > 0.04f) {
                            dphi[k] += 0.55f * ckj * std::sin(b.asm_phase[j] - b.asm_phase[k]);
                        }
                    }
                }
                for (size_t k = 0; k < K; ++k) {
                    b.asm_phase[k] += dphi[k];
                    if (b.asm_phase[k] >= kTwoPi) b.asm_phase[k] -= kTwoPi;
                    if (b.asm_phase[k] < 0.0f) b.asm_phase[k] += kTwoPi;
                    b.asm_fatigue[k] = v4_maxf(0.0f, b.asm_fatigue[k] * 0.94f - 0.01f);
                }
                // Detect transient supercritical phase-alignment windows between weakly-linked assemblies
                int new_br = 0;
                size_t last_bk = 0u, last_bj = 0u;
                for (size_t k = 0; k < K && new_br < 2; ++k) {
                    if (seq_cap > 0ULL && b.assemblies[k].release_seq > seq_cap) continue;
                    for (size_t j = k + 1u; j < K && new_br < 2; ++j) {
                        if (seq_cap > 0ULL && b.assemblies[j].release_seq > seq_cap) continue;
                        const float coh = std::cos(b.asm_phase[k] - b.asm_phase[j]);
                        if (coh <= 0.72f) continue;
                        const float ready = (1.0f - b.asm_fatigue[k]) * (1.0f - b.asm_fatigue[j]);
                        if (ready <= 0.25f) continue;
                        float& ckj = b.C_couple[k * kSigMaxAssemblies + j];
                        float& cjk = b.C_couple[j * kSigMaxAssemblies + k];
                        if (std::fabs(ckj) >= 0.08f) continue;
                        const float sim = dot_n(b.assemblies[k].proto, b.assemblies[j].proto, kCDim);
                        if (sim <= 0.14f) continue;

                        // Brand-new phase-gated bridge! Shift phases & build fatigue so the NEXT burst explores elsewhere!
                        const float w_new = v4_clamp(0.10f * coh + 0.16f * sim, 0.04f, 0.45f);
                        ckj = w_new; cjk = w_new;
                        b.asm_fatigue[k] = v4_minf(1.0f, b.asm_fatigue[k] + 0.55f);
                        b.asm_fatigue[j] = v4_minf(1.0f, b.asm_fatigue[j] + 0.55f);
                        b.asm_phase[k] += 0.42f;
                        b.asm_phase[j] -= 0.42f;
                        if (b.asm_phase[k] >= kTwoPi) b.asm_phase[k] -= kTwoPi;
                        if (b.asm_phase[j] < 0.0f) b.asm_phase[j] += kTwoPi;
                        // Cascade back into living engine: wake resonant concern/interest & perturb m_ret (m_hist immutable!)
                        for (uint32_t d = 0; d < kSigDispDim; ++d) {
                            b.assemblies[k].m_ret[d] = v4_clamp(0.75f * b.assemblies[k].m_ret[d] + 0.25f * b.assemblies[j].m_slow[d], -1.0f, 1.0f);
                            b.assemblies[j].m_ret[d] = v4_clamp(0.75f * b.assemblies[j].m_ret[d] + 0.25f * b.assemblies[k].m_slow[d], -1.0f, 1.0f);
                        }
                        if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                            (void)b.recon.on_internal_collision(b.assemblies[k].proto, b.assemblies[j].proto,
                                                                v4_clamp(coh * (0.4f + sim), 0.36f, 1.0f), 1u, lifetime_ms);
                        }
                        for (auto& c : b.concerns) {
                            if (dot_n(c.dir, b.assemblies[k].proto, kCDim) > 0.25f ||
                                dot_n(c.dir, b.assemblies[j].proto, kCDim) > 0.25f) {
                                c.hab *= 0.65f;
                            }
                        }

                        // C07 Wave 20 (I64A): Synthesize a bounded Gen-1 relational CHANGE vector
                        // delta_kj = unit(proto_j - proto_k) (STRICTLY is_observed = 0!) and collide it
                        // against existing disjoint Gen-1 nodes to uncover Gen-2 signed geometric contrasts.
                        if (cfg_.c07_adj_rel) {
                            float diff[kCDim]{};
                            float dsq = 0.0f;
                            for (uint32_t d = 0; d < kCDim; ++d) {
                                diff[d] = b.assemblies[j].proto[d] - b.assemblies[k].proto[d];
                                dsq += diff[d] * diff[d];
                            }
                            const float dnorm = std::sqrt(v4_maxf(0.0f, dsq));
                            if (dnorm > 0.38f) {
                                const float inv = 1.0f / dnorm;
                                for (uint32_t d = 0; d < kCDim; ++d) diff[d] *= inv;
                                bool dup = false;
                                for (uint32_t r = 0; r < b.rel_node_count; ++r) {
                                    if (b.rel_nodes[r].active &&
                                        std::fabs(dot_n(diff, b.rel_nodes[r].proto_delta, kCDim)) > 0.96f) {
                                        dup = true; break;
                                    }
                                }
                                if (!dup) {
                                    // Reuse an invalidated slot (even when rel_node_count == kSigMaxRelNodes!)
                                    uint32_t ri = b.rel_node_count;
                                    for (uint32_t slot = 0; slot < b.rel_node_count; ++slot) {
                                        if (!b.rel_nodes[slot].active) { ri = slot; break; }
                                    }
                                    if (ri == b.rel_node_count && b.rel_node_count < ContextBank::kSigMaxRelNodes) {
                                        b.rel_node_count++;
                                    }
                                    if (ri < ContextBank::kSigMaxRelNodes) {
                                    // Clear recycled slot bit from all other nodes' dedup masks
                                    const uint32_t clear_ri = ~(1u << ri);
                                    for (uint32_t q = 0; q < b.rel_node_count; ++q) b.rel_nodes[q].g2_mask &= clear_ri;
                                    auto& rn = b.rel_nodes[ri];
                                    std::memcpy(rn.proto_delta, diff, sizeof(diff));
                                    rn.src_a = static_cast<uint8_t>(k);
                                    rn.src_b = static_cast<uint8_t>(j);
                                    rn.src_id_a = b.asm_ids[k];
                                    rn.src_id_b = b.asm_ids[j];
                                    rn.is_observed = 0u; // STRICT non-circularity invariant!
                                    rn.active = 1u;
                                    rn.g2_mask = 0u;
                                    stats_.c07_rel_gen1 += 1ULL;

                                    // Check for signed Gen-2 geometric contrast (+T same / -T opposite) against live disjoint nodes
                                    for (uint32_t r = 0; r < b.rel_node_count; ++r) {
                                        if (r == ri) continue;
                                        auto& prev = b.rel_nodes[r];
                                        if (!prev.active) continue;
                                        // PI B2: Verify live endpoint identity (never match stale recycled slots!)
                                        if (prev.src_a >= K || prev.src_b >= K ||
                                            prev.src_id_a == 0ULL || prev.src_id_b == 0ULL ||
                                            prev.src_id_a != b.asm_ids[prev.src_a] ||
                                            prev.src_id_b != b.asm_ids[prev.src_b]) {
                                            prev.active = 0u;
                                            prev.src_id_a = 0ULL;
                                            prev.src_id_b = 0ULL;
                                            prev.g2_mask = 0u;
                                            const uint32_t clear_r = ~(1u << r);
                                            for (uint32_t q = 0; q < b.rel_node_count; ++q) b.rel_nodes[q].g2_mask &= clear_r;
                                            continue;
                                        }
                                        if (prev.src_a == k || prev.src_a == j || prev.src_b == k || prev.src_b == j) continue;
                                        if ((prev.g2_mask & (1u << ri)) != 0u) continue;
                                        const float raw_dot = dot_n(rn.proto_delta, prev.proto_delta, kCDim);
                                        const float asim = std::fabs(raw_dot);
                                        if (asim < 0.48f) continue;

                                        prev.g2_mask |= (1u << ri);
                                        rn.g2_mask   |= (1u << r);
                                        const bool is_rev = (raw_dot <= -0.48f);
                                        if (is_rev) {
                                            // I65A: Signed REVERSAL (-T)! Compute second-order meta-residual Delta^(2)
                                            // and re-sensitize resonant dormant concerns more strongly than routine analogy!
                                            stats_.c07_rel_rev += 1ULL;
                                            float d2[kCDim]{};
                                            float d2sq = 0.0f;
                                            for (uint32_t d = 0; d < kCDim; ++d) {
                                                d2[d] = rn.proto_delta[d] - prev.proto_delta[d];
                                                d2sq += d2[d] * d2[d];
                                            }
                                            const float d2n = std::sqrt(v4_maxf(0.0f, d2sq));
                                            if (d2n > 1e-5f) {
                                                const float inv2 = 1.0f / d2n;
                                                for (uint32_t d = 0; d < kCDim; ++d) d2[d] *= inv2;
                                            }
                                            for (auto& c : b.concerns) {
                                                if (dot_n(c.dir, b.assemblies[k].proto, kCDim) > 0.22f ||
                                                    dot_n(c.dir, b.assemblies[prev.src_a].proto, kCDim) > 0.22f) {
                                                    c.hab *= 0.50f;
                                                }
                                            }
                                            if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                                                (void)b.recon.on_internal_collision(d2, rn.proto_delta,
                                                                                    v4_clamp(asim, 0.48f, 1.0f), 1u, lifetime_ms);
                                            }
                                        } else {
                                            stats_.c07_rel_gen2 += 1ULL;
                                            // Analogical structural coupling + reflective wakeup (m_hist/W_fwd/W_rev untouched!)
                                            const float aw = v4_clamp(0.08f * asim, 0.03f, 0.25f);
                                            float& ckra = b.C_couple[k * kSigMaxAssemblies + prev.src_a];
                                            float& crak = b.C_couple[prev.src_a * kSigMaxAssemblies + k];
                                            if (std::fabs(ckra) < 0.04f) { ckra = aw; crak = aw; }
                                            for (uint32_t d = 0; d < kSigDispDim; ++d) {
                                                b.assemblies[k].m_ret[d] = v4_clamp(0.80f * b.assemblies[k].m_ret[d] + 0.20f * b.assemblies[prev.src_a].m_slow[d], -1.0f, 1.0f);
                                                b.assemblies[prev.src_a].m_ret[d] = v4_clamp(0.80f * b.assemblies[prev.src_a].m_ret[d] + 0.20f * b.assemblies[k].m_slow[d], -1.0f, 1.0f);
                                            }
                                            if (cfg_.c07_recon_law != ReconLaw::OFF && cfg_.c07_recon_law != ReconLaw::EXPLANATORY_NO_SILENCE) {
                                                (void)b.recon.on_internal_collision(rn.proto_delta, prev.proto_delta,
                                                                                    v4_clamp(asim, 0.48f, 1.0f), 1u, lifetime_ms);
                                            }
                                        }
                                    }
                                    } // end if (ri < ContextBank::kSigMaxRelNodes)
                                }
                            }
                        }

                        last_bk = k; last_bj = j;
                        stats_.c07_ctc_bridges += 1ULL;
                        new_br += 1;
                    }
                }
                if (new_br > 0) {
                    stats_.c07_ctc_bursts += 1ULL;
                    any_burst = true;
                    bank_version_.fetch_add(1ULL, std::memory_order_release);
                    // Feed coalition relaxation from the ACTUAL newly bridged pair (fixing prior assemblies[0] bug!)
                    endo_update_assemblies_locked(b, b.assemblies[last_bk].z_anchor, b.assemblies[last_bk].proto,
                                                  0.45f, 0.35f, lifetime_ms, b.max_public_release_seq);
                    endo_update_assemblies_locked(b, b.assemblies[last_bj].z_anchor, b.assemblies[last_bj].proto,
                                                  0.40f, 0.30f, lifetime_ms, b.max_public_release_seq);
                }
            }
            if (any_burst) {
                last_sweep_ms_ = lifetime_ms;
                refresh_stats_locked();
                return out;
            }
        }
        stats_.retro_quiet_skips += 1ULL;
        refresh_stats_locked();
        return out;
    }

    // PI-1 Memory Safety: snapshot concern fields by value BEFORE any mutation of best_bank->concerns!
    const size_t con_idx = static_cast<size_t>(best_c_idx);
    const float con_sig = best_bank->concerns[con_idx].sig;
    const float con_cred = best_bank->concerns[con_idx].cred;
    const uint8_t con_has_target = best_bank->concerns[con_idx].has_target;
    float con_dir[kCDim]{};
    float con_z_anchor[V4_DIM]{};
    float con_z_target[V4_DIM]{};
    std::memcpy(con_dir, best_bank->concerns[con_idx].dir, sizeof(con_dir));
    std::memcpy(con_z_anchor, best_bank->concerns[con_idx].z_anchor, sizeof(con_z_anchor));
    std::memcpy(con_z_target, best_bank->concerns[con_idx].z_target, sizeof(con_z_target));

    float retro_a[kCDim]{};
    float rn = mat_vec(best_bank->W_rev, con_dir, retro_a, kCDim, kCDim);
    if (cfg_.mode == SigLawMode::SHAM_CMOD) {
        rand_unit_vec(sham_rng_, retro_a, kCDim);
        rn = 1.0f;
    }
    const float retro_conf = v4_clamp((rn - cfg_.retro_conf_floor) / 0.35f, 0.0f, 1.0f);
    if (retro_conf > 0.0f) normalize_n(retro_a, kCDim);

    DormantCue* best_cue_ptr = nullptr;
    bool from_deep = false;
    float best_sc = 0.0f;
    float best_xf[kCDim]{};

    auto eval_cue = [&](DormantCue& q, bool is_deep) {
        if (seq_cap > 0ULL && q.release_seq > seq_cap) return;
        float cxf[kCDim]{}, cxt[kCDim]{};
        cue_keys_readonly(*best_bank, q, cxf, cxt);
        if (dot_n(cxf, con_dir, kCDim) > 0.70f) return;
        const float align_retro = (retro_conf > 0.0f) ? retro_conf * v4_maxf(0.0f, dot_n(cxf, retro_a, kCDim)) : 0.0f;
        const float align_to    = v4_maxf(0.0f, dot_n(cxt, con_dir, kCDim));
        const float need = v4_maxf(align_retro, align_to);
        if (need < 0.35f) return;

        float gain = 1.0f;
        if (con_has_target) {
            float zt_c256[V4_DIM]{}, ep[V4_DIM]{};
            center_256(*best_bank, con_z_target, zt_c256);
            const float ne = mat_vec(best_bank->W_endo_256, cxf, ep, V4_DIM, kCDim);
            if (ne > 1e-4f) {
                normalize_n(ep, V4_DIM);
                gain = v4_clamp(1.0f - dot_n(ep, zt_c256, V4_DIM), 0.0f, 2.0f);
            }
        }
        const float sc = need * gain * (1.0f - v4_clamp(q.hab, 0.0f, 0.95f));
        if (sc > best_sc) {
            best_sc = sc;
            best_cue_ptr = &q;
            from_deep = is_deep;
            std::memcpy(best_xf, cxf, sizeof(best_xf));
        }
    };

    for (auto& q : best_bank->cues) eval_cue(q, false);
    if (cfg_.enable_deep_reservoir && !best_bank->deep_cues.empty()) {
        const size_t n_probe = std::min(best_bank->deep_cues.size(), kDeepProbeBudget);
        for (size_t k = 0; k < n_probe; ++k) {
            eval_cue(best_bank->deep_cues[(best_bank->deep_scan_cursor + k) % best_bank->deep_cues.size()], true);
        }
        best_bank->deep_scan_cursor = (best_bank->deep_scan_cursor + n_probe) % best_bank->deep_cues.size();
    }

    if (!best_cue_ptr || best_sc < cfg_.priority_threshold) {
        best_bank->concerns[con_idx].hab = v4_minf(0.95f, best_bank->concerns[con_idx].hab + 0.45f);
        stats_.retro_quiet_skips += 1ULL;
        if (cfg_.c10_learned_epist_disp && !cfg_.freeze_disposition && best_bank->c10_last_stance == 1u) {
            const float td = -0.12f - best_bank->c10_epist_q[1];
            best_bank->c10_epist_q[1] = v4_clamp(best_bank->c10_epist_q[1] + 0.25f * td, -2.0f, 2.0f);
            best_bank->c10_epist_surp_ema = v4_clamp(0.70f * best_bank->c10_epist_surp_ema + 0.30f * std::fabs(td), 0.0f, 2.0f);
            best_bank->c10_epist_updates += 1u;
            best_bank->c10_last_stance = 255u; // consume pending WAIT_INTERNAL credit once
        }
        refresh_stats_locked();
        return out;
    }

    // Direct-256D retrograde write (ZERO L_up blur!)
    float zt_c256[V4_DIM]{};
    if (cfg_.mode == SigLawMode::SHAM_CMOD) {
        rand_unit_vec(sham_rng_, zt_c256, V4_DIM);
    } else if (con_has_target) {
        center_256(*best_bank, con_z_target, zt_c256);
    } else {
        center_256(*best_bank, con_z_anchor, zt_c256);
    }
    gated_delta_write(best_bank->W_endo_256, best_xf, zt_c256, V4_DIM, kCDim, cfg_.alpha_endo, cfg_.eta_endo);
    cap_frob(best_bank->W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);

    float revived_z_copy[V4_DIM]{};
    const uint64_t revived_cue_seq = best_cue_ptr->release_seq;
    std::memcpy(revived_z_copy, best_cue_ptr->z_from, sizeof(revived_z_copy));
    best_cue_ptr->hab = v4_minf(0.95f, best_cue_ptr->hab + 0.65f);
    best_cue_ptr->last_ms = lifetime_ms;
    best_cue_ptr->last_decay_ms = lifetime_ms;
    const float open_t_now = cfg_.enable_tension_dynamics
                                 ? (best_bank->concerns[con_idx].tension * (1.0f - best_bank->concerns[con_idx].resolution))
                                 : 0.0f;
    best_bank->concerns[con_idx].hab = v4_minf(0.95f, best_bank->concerns[con_idx].hab + (open_t_now > 0.30f ? 0.22f : 0.45f));
    best_bank->concerns[con_idx].revisit_count += 1u;

    if (cfg_.mode != SigLawMode::SHAM_CMOD) {
        deposit_concern_locked(*best_bank, revived_z_copy, best_xf, 0.60f * con_sig, con_cred,
                               con_has_target ? con_z_target : nullptr,
                               true, lifetime_ms, best_bank->max_public_release_seq, 0.0f);
        // Wave 4: Silence revival perturbs assembly modulation & can trigger a Simmball reciprocal cascade!
        if (cfg_.disp_law != DispositionLaw::OFF) {
            endo_update_assemblies_locked(*best_bank, revived_z_copy, best_xf, con_sig, open_t_now,
                                          lifetime_ms, best_bank->max_public_release_seq);
        }
        // C07 (I56) + C08 (I68): Run bounded endogenous predictive reconsideration across AWAKE interests during silence!
        if (cfg_.c07_recon_law != ReconLaw::OFF) {
            ReconConfig rcfg{};
            rcfg.law = cfg_.c07_recon_law;
            rcfg.birth_conflict = 0.28f;
            rcfg.wake_sim = 0.34f;
            rcfg.calibrated_fixed_point = (cfg_.c08_calibrated_recon || cfg_.c08_self_dev) ? 1u : 0u;
            best_bank->recon.set_config(rcfg);
            best_bank->recon.silence_sweep(lifetime_ms, best_bank->max_public_release_seq,
                                           static_cast<uint64_t>(cfg_.sham_seed));
        }
    }
    last_sweep_ms_ = lifetime_ms;
    stats_.retro_sweeps += 1ULL;
    if (from_deep) stats_.deep_revivals += 1ULL;
    if (cfg_.c10_learned_epist_disp && !cfg_.freeze_disposition && best_bank->c10_last_stance == 1u) {
        const float td = 0.55f - best_bank->c10_epist_q[1];
        best_bank->c10_epist_q[1] = v4_clamp(best_bank->c10_epist_q[1] + 0.30f * td, -2.0f, 2.0f);
        best_bank->c10_epist_surp_ema = v4_clamp(0.70f * best_bank->c10_epist_surp_ema + 0.30f * std::fabs(td), 0.0f, 2.0f);
        best_bank->c10_epist_updates += 1u;
        best_bank->c10_last_stance = 255u; // consume pending WAIT_INTERNAL credit once
    }

    out.revived = true;
    out.from_deep_reservoir = from_deep;
    out.scope_bucket = best_bank->scope_bucket;
    out.time_domain_id = best_bank->time_domain_id;
    out.max_public_rel_seq = best_bank->max_public_release_seq;
    out.revived_cue_release_seq = revived_cue_seq;
    out.revival_score = best_sc;
    std::memcpy(out.revived_z, revived_z_copy, sizeof(out.revived_z));
    if (con_has_target) std::memcpy(out.target_z, con_z_target, sizeof(out.target_z));
    else std::memcpy(out.target_z, con_z_anchor, sizeof(out.target_z));

    refresh_stats_locked();
    return out;
}

NativeInquiryProposal SignificanceField::query_native_inquiry(uint64_t lifetime_ms,
                                                              uint32_t time_domain_id,
                                                              uint8_t scope_kind,
                                                              uint64_t seq_cap) {
    NativeInquiryProposal out{};
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || !cfg_.enable_tension_dynamics) return out;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    // C05/C10 (B2): Strictly exclude DEPICTED_MEDIA/FICTIONAL_WORLD (bucket 3) from native inquiry!
    if (sb == 3u) return out;
    ContextBank* bank = find_bank_locked(sb, td);
    if (!bank) return out;
    const bool geom_eligible = (sb == 1u && cfg_.c09_func_geom && !cfg_.c09_op_sham &&
                                (bank->c09_blind_spot_active || bank->c10_cf_hole_active ||
                                 (cfg_.c11_reflective && bank->c11_refl_inadequacy_active)));
    if (bank->concerns.empty() && !geom_eligible) {
        return out;
    }

    const float tau = v4_maxf(cfg_.hab_tau_sec, 1.0f);
    // C10 (I94): Learned 3-stance epistemic disposition gate (ASK_NOW=0, WAIT_INTERNAL=1, ABSTAIN_QUIET=2)
    // with LC-NE surprise-modulated Boltzmann temperature preventing softmax lock-in across regime shifts.
    auto check_i94_stance = [&](ContextBank& b, float cand_urg) -> bool {
        if (!cfg_.c10_learned_epist_disp) {
            out.epistemic_stance = 0u;
            return true;
        }
        const float beta = v4_clamp(6.0f / (1.0f + 5.0f * b.c10_epist_surp_ema), 1.0f, 6.0f);
        const float logits[3] = {
            b.c10_epist_q[0] + 0.15f * v4_clamp(cand_urg, 0.0f, 1.0f),
            b.c10_epist_q[1],
            b.c10_epist_q[2]
        };
        const float lmax = v4_maxf(logits[0], v4_maxf(logits[1], logits[2]));
        const float e0 = std::exp(beta * (logits[0] - lmax));
        const float e1 = std::exp(beta * (logits[1] - lmax));
        const float e2 = std::exp(beta * (logits[2] - lmax));
        const float esum = v4_maxf(1e-8f, e0 + e1 + e2);
        const float p0 = e0 / esum;
        const float p1 = e1 / esum;
        sham_rng_ ^= sham_rng_ << 13; sham_rng_ ^= sham_rng_ >> 7; sham_rng_ ^= sham_rng_ << 17;
        const float u = static_cast<float>(sham_rng_ & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        uint8_t st = (u < p0) ? 0u : ((u < p0 + p1) ? 1u : 2u);
        b.c10_last_stance = st;
        out.epistemic_stance = st;
        if (st == 1u) {
            stats_.c10_epist_waits += 1ULL;
            refresh_stats_locked();
            return false;
        }
        if (st == 2u) {
            if (!cfg_.freeze_disposition) {
                const float td = 0.02f - b.c10_epist_q[2];
                b.c10_epist_q[2] = v4_clamp(b.c10_epist_q[2] + 0.20f * td, -2.0f, 2.0f);
                b.c10_epist_surp_ema = v4_clamp(0.80f * b.c10_epist_surp_ema + 0.20f * std::fabs(td), 0.0f, 2.0f);
                b.c10_epist_updates += 1u;
            }
            b.c10_last_stance = 255u;
            stats_.c10_epist_abstains += 1ULL;
            refresh_stats_locked();
            return false;
        }
        return true;
    };
    ContextBank* best_bank = nullptr;
    int best_ci = -1;
    float best_urg = 0.0f;

    // C05: Consider DIRECT_OBSERVED (bucket 1) AND defeasible REPORTED_CLAIM leads (bucket 2)
    // for inquiry — strictly EXCLUDING DEPICTED_MEDIA/FICTIONAL_WORLD (bucket 3)!
    // Reported claims never overwrite direct facts, but can motivate checking a lead!
    auto scan_bank = [&](ContextBank* b, float lead_weight) {
        if (!b || b->concerns.empty()) return;
        for (size_t ci = 0; ci < b->concerns.size(); ++ci) {
            auto& c = b->concerns[ci];
            if (lifetime_ms > c.last_decay_ms) {
                const float dt_s = static_cast<float>(lifetime_ms - c.last_decay_ms) * 0.001f;
                const float open_t = c.tension * (1.0f - c.resolution);
                c.hab *= std::exp(-dt_s / (tau * (1.0f + 2.5f * open_t)));
                c.last_decay_ms = lifetime_ms;
            }
            if (seq_cap > 0ULL && c.release_seq > seq_cap) continue;
            if (c.is_secondary) continue;
            const float sat = std::exp(-static_cast<float>(c.revisit_count) / 8.0f);
            float disp_mult = 1.0f;
            if (cfg_.disp_law != DispositionLaw::OFF) {
                DispositionReadout dr{};
                eval_disposition_locked(*b, c.dir, dr);
                disp_mult = dr.inquiry_mult;
            }
            const float urg = lead_weight * disp_mult * c.tension * (1.0f - c.resolution) *
                              (1.0f - v4_clamp(c.hab, 0.0f, 0.95f)) * sat;
            if (urg > best_urg) {
                best_urg = urg;
                best_ci = static_cast<int>(ci);
                best_bank = b;
            }
        }
    };
    scan_bank(bank, 1.0f);
    if (sb == 1u) {
        if (ContextBank* rep_bank = find_bank_locked(2u, td)) {
            scan_bank(rep_bank, 0.92f);
        }
    }
    if (!best_bank || best_ci < 0 || best_urg < cfg_.inquiry_threshold) {
        // C10 (I88+I89, B2): Even when C05 ConcernSlot is quiet, check whether an active I88
        // anisotropy-invariant blind spot warrants a bounded native geometric inquiry!
        // Strictly scoped to DIRECT_OBSERVED (sb == 1u), valid causal provenance <= seq_cap,
        // and current basis generation — ineligible/stale cues abstain BEFORE stance/budget touch!
        if (sb == 1u && cfg_.c09_func_geom && !cfg_.c09_op_sham && bank && bank->c09_blind_spot_active &&
            bank->c10_bs_revisits < 3u &&
            bank->c10_bs_source_seq > 0ULL &&
            bank->c10_bs_source_seq <= bank->max_public_release_seq &&
            (seq_cap == 0ULL || bank->c10_bs_source_seq <= seq_cap) &&
            bank->c10_bs_basis_gen == bank->c10_geom_basis_gen) {
            const float bs_sat = std::exp(-static_cast<float>(bank->c10_bs_revisits) / 2.5f);
            const float bs_urg = v4_clamp(0.20f * bank->c09_blind_spot_score, 0.0f, 0.90f) * bs_sat;
            if (bs_urg >= cfg_.inquiry_threshold) {
                if (!check_i94_stance(*bank, bs_urg)) return out;
                out.wants_to_inquire = true;
                out.scope_bucket = bank->scope_bucket;
                out.time_domain_id = bank->time_domain_id;
                out.inquiry_origin = 1u; // I88_BLIND_SPOT
                out.urgency = bs_urg;
                out.tension = v4_minf(1.0f, 0.15f * bank->c09_blind_spot_score);
                out.habituation = 1.0f - bs_sat;
                out.source_cue_seq = bank->c10_bs_source_seq;
                std::memcpy(out.query_z256, bank->c10_bs_cue_256, sizeof(out.query_z256));
                bank->c10_bs_revisits += 1u;
                stats_.inquiry_proposals += 1ULL;
                stats_.c10_geom_inquiries += 1ULL;
                refresh_stats_locked();
                return out;
            }
        }
        // C10 (I96, B2): Pure-Silence Counterfactual Support-Hole Inquiry (origin == 2)!
        // Strictly scoped to DIRECT_OBSERVED (sb == 1u), valid causal provenance <= seq_cap,
        // and current basis generation — ineligible/stale cues abstain BEFORE stance/budget touch!
        if (sb == 1u && cfg_.c09_func_geom && !cfg_.c09_op_sham && bank && bank->c10_cf_hole_active &&
            bank->c10_cf_revisits < 3u &&
            bank->c10_cf_source_seq > 0ULL &&
            bank->c10_cf_source_seq <= bank->max_public_release_seq &&
            (seq_cap == 0ULL || bank->c10_cf_source_seq <= seq_cap) &&
            bank->c10_cf_basis_gen == bank->c10_geom_basis_gen) {
            const float cf_sat = std::exp(-static_cast<float>(bank->c10_cf_revisits) / 2.5f);
            const float cf_urg = v4_clamp(0.75f * bank->c10_cf_hole_score, 0.0f, 0.85f) * cf_sat;
            if (cf_urg >= cfg_.inquiry_threshold) {
                if (!check_i94_stance(*bank, cf_urg)) return out;
                out.wants_to_inquire = true;
                out.scope_bucket = bank->scope_bucket;
                out.time_domain_id = bank->time_domain_id;
                out.inquiry_origin = 2u; // I96_COUNTERFACTUAL_HOLE
                out.urgency = cf_urg;
                out.tension = bank->c10_cf_hole_score;
                out.habituation = 1.0f - cf_sat;
                out.source_cue_seq = bank->c10_cf_source_seq;
                std::memcpy(out.query_z256, bank->c10_cf_cue_256, sizeof(out.query_z256));
                bank->c10_cf_revisits += 1u;
                stats_.inquiry_proposals += 1ULL;
                stats_.c10_geom_inquiries += 1ULL;
                refresh_stats_locked();
                return out;
            }
        }
        // C11 (I104): Reflective Epistemic Inadequacy Inquiry (origin == 3)!
        if (sb == 1u && cfg_.c11_reflective && cfg_.c09_func_geom && !cfg_.c09_op_sham && bank &&
            bank->c11_refl_inadequacy_active && bank->c11_refl_revisits < 3u &&
            bank->c11_refl_source_seq > 0ULL &&
            bank->c11_refl_source_seq <= bank->max_public_release_seq &&
            (seq_cap == 0ULL || bank->c11_refl_source_seq <= seq_cap) &&
            bank->c11_refl_basis_gen == bank->c10_geom_basis_gen) {
            const float rf_sat = std::exp(-static_cast<float>(bank->c11_refl_revisits) / 2.5f);
            const float rf_urg = v4_clamp(0.80f * bank->c11_refl_inad_score, 0.0f, 0.88f) * rf_sat;
            if (rf_urg >= cfg_.inquiry_threshold) {
                if (!check_i94_stance(*bank, rf_urg)) return out;
                out.wants_to_inquire = true;
                out.scope_bucket = bank->scope_bucket;
                out.time_domain_id = bank->time_domain_id;
                out.inquiry_origin = 3u; // I104_REFL_INADEQUACY
                out.urgency = rf_urg;
                out.tension = bank->c11_refl_inad_score;
                out.habituation = 1.0f - rf_sat;
                out.source_cue_seq = bank->c11_refl_source_seq;
                std::memcpy(out.query_z256, bank->c11_refl_query_256, sizeof(out.query_z256));
                bank->c11_refl_revisits += 1u;
                stats_.inquiry_proposals += 1ULL;
                stats_.c10_geom_inquiries += 1ULL;
                stats_.c11_refl_inquiries += 1ULL;
                refresh_stats_locked();
                return out;
            }
        }
        return out;
    }

    if (!check_i94_stance(*best_bank, best_urg)) return out;
    auto& c = best_bank->concerns[static_cast<size_t>(best_ci)];
    out.wants_to_inquire = true;
    out.scope_bucket = best_bank->scope_bucket;
    out.time_domain_id = best_bank->time_domain_id;
    out.urgency = best_urg;
    out.tension = c.tension;
    out.habituation = c.hab;
    out.source_cue_seq = c.release_seq;

    // Build content-bearing native query vector from concern target/anchor + retrograde bridge,
    // with Inhibition of Return (IOR): softly subtract the already-checked anchor component
    // when z_target points to a distinct new lead!
    float q256[V4_DIM]{};
    if (cfg_.mode == SigLawMode::SHAM_CMOD || cfg_.mode == SigLawMode::META_SHAM) {
        rand_unit_vec(sham_rng_, q256, V4_DIM);
    } else {
        float retro256[V4_DIM]{};
        const float ne = mat_vec(best_bank->W_endo_256, c.dir, retro256, V4_DIM, kCDim);
        const bool has_r = (ne > 0.10f);
        if (has_r) normalize_n(retro256, V4_DIM);
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            float base = c.has_target ? (0.80f * c.z_target[i] + 0.20f * c.z_anchor[i]) : c.z_anchor[i];
            if (has_r) {
                const float r_world = (best_bank->mu_count >= 2ULL)
                                          ? (best_bank->mu256[i] + 0.46f * retro256[i])
                                          : retro256[i];
                base = 0.72f * base + 0.28f * r_world;
            }
            // C05 Wave 2: Native Inhibition of Return (IOR) — repel query away from previously checked empty locations!
            base -= 0.55f * c.ior_accum[i];
            q256[i] = base;
        }
        v4_normalize_safe(q256, q256, V4_DIM);
    }
    std::memcpy(out.query_z256, q256, sizeof(out.query_z256));
    c.revisit_count += 1u;
    c.hab = v4_minf(0.95f, c.hab + 0.30f);
    stats_.inquiry_proposals += 1ULL;
    refresh_stats_locked();
    return out;
}

float SignificanceField::record_inquiry_outcome(const float z_query[V4_DIM],
                                                const float z_obs[V4_DIM],
                                                uint32_t time_domain_id,
                                                uint8_t scope_kind,
                                                bool external_oracle_hint,
                                                uint64_t lifetime_ms,
                                                uint64_t public_release_seq,
                                                bool* out_recognized) {
    if (out_recognized) *out_recognized = false;
    if (!z_query || !z_obs) return 0.0f;

    float info_gain = 0.0f;
    bool recognized = false;

    {
        std::unique_lock<std::shared_mutex> lk(mu_);
        const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
        const uint8_t sb = scope_bucket_of(scope_kind);
        ContextBank* bank = find_bank_locked(sb, td);
        if (!bank) return 0.0f;

        float xq[kCDim]{}, xo[kCDim]{};
        proj_c(*bank, z_query, xq);
        proj_c(*bank, z_obs, xo);
        float zc_obs[V4_DIM]{};
        center_256(*bank, z_obs, zc_obs);

        // Locate the active open concern being investigated (check DIRECT then REPORTED leads)
        ContextBank* con_bank = bank;
        int best_ci = -1;
        float best_match = -1e9f;
        auto find_con = [&](ContextBank* b) {
            if (!b) return;
            for (size_t i = 0; i < b->concerns.size(); ++i) {
                const auto& c = b->concerns[i];
                const float open_t = c.tension * (1.0f - c.resolution);
                if (open_t < 0.05f || c.is_secondary) continue;
                const float sc = dot_n(c.dir, xq, kCDim) + 0.5f * open_t;
                if (sc > best_match) { best_match = sc; best_ci = static_cast<int>(i); con_bank = b; }
            }
        };
        find_con(bank);
        if (sb == 1u) find_con(find_bank_locked(2u, td));

        // 1. Relevance to ANY open concern (centered 256D cosine to anchor/target)
        // Also re-bind best_ci to the open concern that z_obs actually matches most strongly!
        float relev = 0.0f;
        auto scan_relev = [&](ContextBank* b) {
            if (!b) return;
            for (size_t i = 0; i < b->concerns.size(); ++i) {
                const auto& c = b->concerns[i];
                if (c.tension * (1.0f - c.resolution) < 0.08f || c.is_secondary) continue;
                float zc_anc[V4_DIM]{}, zc_tgt[V4_DIM]{};
                center_256(*bank, c.z_anchor, zc_anc);
                float r = v4_maxf(0.0f, dot_n(zc_obs, zc_anc, V4_DIM));
                if (c.has_target) {
                    center_256(*bank, c.z_target, zc_tgt);
                    r = v4_maxf(r, v4_maxf(0.0f, dot_n(zc_obs, zc_tgt, V4_DIM)));
                }
                if (r > relev) { relev = r; con_bank = b; best_ci = static_cast<int>(i); }
            }
        };
        scan_relev(bank);
        if (sb == 1u) scan_relev(find_bank_locked(2u, td));

        // 2. Novelty relative to existing memory cues (zero-oracle!)
        float max_mem_sim = 0.0f;
        for (const auto& q : bank->cues) {
            float kf[kCDim]{}, kt[kCDim]{};
            cue_keys_readonly(*bank, q, kf, kt);
            max_mem_sim = v4_maxf(max_mem_sim, v4_maxf(dot_n(xo, kf, kCDim), dot_n(xo, kt, kCDim)));
        }
        const float novelty = v4_clamp(1.0f - max_mem_sim, 0.0f, 1.0f);

        // 3. Forward surprise & 1-step Learning Progress (Oudeyer-Kaplan)
        float pred[kCDim]{};
        const float pn = mat_vec(bank->W_fwd, xq, pred, kCDim, kCDim);
        float surp = 0.5f;
        if (pn > 1e-4f) {
            normalize_n(pred, kCDim);
            surp = v4_clamp(1.0f - dot_n(pred, xo, kCDim), 0.0f, 2.0f);
        }

        // 4. Cause posterior entropy drop dH = H(z_query) - H(z_obs)
        auto cause_H = [&](const float x[kCDim]) -> float {
            if (bank->causes.size() < 2u) return 0.0f;
            float wsum = 0.0f, cw[kMaxCauses]{};
            for (size_t m = 0; m < bank->causes.size(); ++m) {
                float s = v4_maxf(0.0f, dot_n(x, bank->causes[m].key, kCDim));
                cw[m] = std::exp(2.0f * s + 0.3f * bank->causes[m].log_pi);
                wsum += cw[m];
            }
            if (wsum <= 1e-6f) return 0.0f;
            float h = 0.0f;
            for (size_t m = 0; m < bank->causes.size(); ++m) {
                const float p = cw[m] / wsum;
                if (p > 1e-5f) h -= p * std::log(p);
            }
            return v4_clamp(h / std::log(static_cast<float>(bank->causes.size())), 0.0f, 1.0f);
        };
        const float dh_signed = cause_H(xq) - cause_H(xo);
        const float dh_drop = v4_maxf(0.0f, dh_signed);

        // Self-calibrated native threshold: adapts automatically to any world's embedding scale!
        // Uses running bank EMA mean + 0.65 * std (floored at 0.15 to avoid noise triggers on early checks).
        const float ig_std = std::sqrt(v4_maxf(bank->ema_ig_var, 1e-4f));
        const float adaptive_thresh = (bank->ig_obs_count >= 3ULL)
                                          ? v4_maxf(0.15f, bank->ema_ig_mean + 0.65f * ig_std)
                                          : v4_maxf(0.15f, cfg_.info_gain_threshold * 0.85f);

        // Evaluate selected competing InfoGainLaw!
        if (cfg_.info_gain_law == InfoGainLaw::RELEVANCE_NOVELTY) {
            info_gain = relev * (0.35f + 0.65f * novelty) * (1.0f + 0.80f * dh_drop);
            recognized = (info_gain >= adaptive_thresh);
        } else if (cfg_.info_gain_law == InfoGainLaw::LEARNING_PROGRESS) {
            const float err_before = surp;
            const float err_after = err_before * (1.0f - v4_clamp(cfg_.eta_fwd * 0.5f, 0.1f, 0.7f));
            info_gain = (err_before - err_after) * (0.5f + 0.5f * novelty);
            recognized = (info_gain >= adaptive_thresh);
        } else if (cfg_.info_gain_law == InfoGainLaw::PURE_SURPRISE) {
            info_gain = surp * 0.5f;
            recognized = (info_gain >= adaptive_thresh);
        } else {
            info_gain = external_oracle_hint ? 1.0f : 0.0f;
            recognized = external_oracle_hint;
        }

        // Update self-calibrated baseline EMA AFTER decision (strictly causal, zero leak!)
        if (cfg_.info_gain_law != InfoGainLaw::ORACLE_EXTERNAL) {
            bank->ig_obs_count += 1ULL;
            const float alpha_ig = (bank->ig_obs_count <= 4ULL) ? 0.35f : 0.15f;
            const float diff_ig = info_gain - bank->ema_ig_mean;
            bank->ema_ig_mean += alpha_ig * diff_ig;
            bank->ema_ig_var = (1.0f - alpha_ig) * bank->ema_ig_var + alpha_ig * diff_ig * diff_ig;
        }

        // Wave 5: Differentiated, acquired epistemic appraisal law (theta_epist[3x4])!
        // Computes continuous [g_settle, g_deepen, g_disengage] from 4D internal evidence:
        //   Discovery with residual ambiguity or new competing hypotheses AMPLIFIES curiosity
        //   rather than prematurely extinguishing open tension!
        const float open_t_now = (con_bank && best_ci >= 0)
                                     ? (con_bank->concerns[static_cast<size_t>(best_ci)].tension *
                                        (1.0f - con_bank->concerns[static_cast<size_t>(best_ci)].resolution))
                                     : 0.5f;
        const float e_cond[4] = {relev, novelty, v4_clamp(dh_signed, -1.0f, 1.0f), open_t_now};
        float e_gates[3]{};
        const float e_bias[3] = {-0.85f, -0.55f, 0.35f};
        for (uint32_t r = 0; r < 3u; ++r) {
            float z = e_bias[r];
            for (uint32_t j = 0; j < 4u; ++j) z += bank->theta_epist[r * 4u + j] * e_cond[j];
            e_gates[r] = 1.0f / (1.0f + std::exp(-v4_clamp(z, -6.0f, 6.0f)));
        }
        std::memcpy(bank->last_epist_cond, e_cond, sizeof(e_cond));
        std::memcpy(bank->last_epist_gates, e_gates, sizeof(e_gates));
        bank->has_last_epist = 1u;

        if (cfg_.c10_learned_epist_disp && !cfg_.freeze_disposition) {
            const float u_ask = (recognized ? (0.45f + 0.55f * v4_clamp(info_gain, 0.0f, 1.0f)) : -0.35f) - 0.15f;
            const float td = u_ask - bank->c10_epist_q[0];
            bank->c10_epist_q[0] = v4_clamp(bank->c10_epist_q[0] + 0.30f * td, -2.0f, 2.0f);
            bank->c10_epist_surp_ema = v4_clamp(0.70f * bank->c10_epist_surp_ema + 0.30f * std::fabs(td), 0.0f, 2.0f);
            bank->c10_epist_updates += 1u;
            bank->c10_last_stance = 255u;
        }

        if (recognized) {
            stats_.native_info_discoveries += 1ULL;
            const float g_settle = e_gates[0];
            const float g_deepen = e_gates[1];
            // Non-overwriting epistemic consolidation into W_endo_256 + DormantCue (never W_fwd!)
            gated_delta_write(bank->W_endo_256, xq, zc_obs, V4_DIM, kCDim, cfg_.alpha_endo, 0.75f);
            if (con_bank && best_ci >= 0) {
                auto& c = con_bank->concerns[static_cast<size_t>(best_ci)];
                gated_delta_write(bank->W_endo_256, c.dir, zc_obs, V4_DIM, kCDim, cfg_.alpha_endo, 0.90f);
                std::memcpy(c.z_target, z_obs, sizeof(c.z_target));
                c.has_target = 1u;
                c.from_inquiry = 1u; // Strictly inquiry-derived provenance!
                if (g_deepen > g_settle && dh_signed <= 0.05f) {
                    // Curiosity-amplifying discovery: clue opens/deepens mystery instead of closing it!
                    c.tension = v4_clamp(c.tension + 0.25f * g_deepen, 0.0f, 1.0f);
                    c.hab *= (1.0f - 0.45f * g_deepen);
                    c.resolution = v4_clamp(c.resolution + 0.10f * g_settle, 0.0f, 0.60f);
                } else {
                    // Soft confidence-graded confirmatory settlement (proportional to g_settle!)
                    c.resolution = v4_clamp(c.resolution + 0.55f * g_settle, 0.0f, 1.0f);
                    c.tension *= (1.0f - 0.55f * g_settle);
                    if (g_settle >= 0.45f) stats_.tension_closures += 1ULL;
                }
            }
            cap_frob(bank->W_endo_256, V4_DIM * kCDim, cfg_.max_endo_frob_norm);
            DormantCue dc{};
            std::memcpy(dc.z_from, z_query, sizeof(dc.z_from));
            std::memcpy(dc.z_to, z_obs, sizeof(dc.z_to));
            std::memcpy(dc.key_from, xq, sizeof(dc.key_from));
            std::memcpy(dc.key_to, xo, sizeof(dc.key_to));
            dc.cached_mu_count = bank->mu_count;
            dc.salience = v4_clamp(0.65f + 0.30f * v4_maxf(g_settle, g_deepen), 0.50f, 1.0f);
            dc.last_ms = lifetime_ms;
            dc.last_decay_ms = lifetime_ms;
            dc.release_seq = public_release_seq;
            bank->cues.push_back(dc);
            if (bank->cues.size() > kHotCues) {
                DormantCue evicted = bank->cues.front();
                bank->cues.erase(bank->cues.begin());
                if (cfg_.enable_deep_reservoir) {
                    bank->deep_cues.push_back(evicted);
                    if (bank->deep_cues.size() > kDeepCues) {
                        bank->deep_cues.erase(bank->deep_cues.begin());
                    }
                }
            }
            if (public_release_seq > bank->max_public_release_seq) {
                bank->max_public_release_seq = public_release_seq;
            }
            // Gently update only strongly aligned concerns proportionally to g_settle (never blanket-extinguish!)
            if (g_settle > g_deepen) {
                for (auto& c : bank->concerns) {
                    if (dot_n(c.dir, xq, kCDim) > 0.45f || dot_n(c.dir, xo, kCDim) > 0.45f) {
                        c.resolution = v4_clamp(c.resolution + 0.40f * g_settle, 0.0f, 1.0f);
                        c.tension *= (1.0f - 0.40f * g_settle);
                    }
                }
            }
        } else {
            // Uninformative / empty check: DO NOT pollute W_fwd! Instead update native IOR repulsion!
            stats_.native_empty_rejects += 1ULL;
            const float g_dis = e_gates[2];
            if (con_bank && best_ci >= 0) {
                auto& c = con_bank->concerns[static_cast<size_t>(best_ci)];
                const float ior_w = v4_clamp(0.45f + 0.40f * g_dis, 0.30f, 0.85f);
                for (uint32_t i = 0; i < V4_DIM; ++i) {
                    c.ior_accum[i] = 0.75f * c.ior_accum[i] + ior_w * zc_obs[i];
                }
                const float inorm = norm_n(c.ior_accum, V4_DIM);
                if (inorm > 1.2f) {
                    const float inv = 1.2f / inorm;
                    for (uint32_t i = 0; i < V4_DIM; ++i) c.ior_accum[i] *= inv;
                }
                c.empty_checks += 1u;
                // Native unresolvable disengagement (modulated by acquired g_disengage)
                if (c.empty_checks >= 3u && g_dis >= 0.35f) {
                    c.tension *= (1.0f - 0.55f * g_dis);
                    c.hab = v4_maxf(c.hab, v4_clamp(0.65f + 0.25f * g_dis, 0.65f, 0.92f));
                    stats_.native_disengagements += 1ULL;
                }
            }
        }
        bank_version_.fetch_add(1ULL, std::memory_order_release);
        refresh_stats_locked();
    }

    if (out_recognized) *out_recognized = recognized;
    return info_gain;
}

void SignificanceField::query_frontier_priority_batch(const float* z_heads,
                                                      const uint32_t* time_domain_ids,
                                                      const uint8_t* scope_kinds,
                                                      size_t count,
                                                      float* out_priorities) const {
    if (!out_priorities || count == 0u) return;
    for (size_t i = 0; i < count; ++i) out_priorities[i] = 0.0f;
    if (cfg_.mode == SigLawMode::OFF || !z_heads) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    const bool use_causes = (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN ||
                             cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM);
    uint32_t last_td = 0u;
    uint8_t last_sb = 255u;
    const ContextBank* bank = nullptr;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t td = (time_domain_ids && time_domain_ids[i] != 0u) ? time_domain_ids[i] : 1u;
        const uint8_t sb = scope_kinds ? scope_bucket_of(scope_kinds[i]) : 0u;
        if (td != last_td || sb != last_sb) {
            bank = find_bank_locked(sb, td);
            last_td = td;
            last_sb = sb;
        }
        if (!bank || bank->obs_writes < 1ULL) continue;
        float xq[kCDim]{};
        proj_c(*bank, z_heads + i * V4_DIM, xq);
        float best = 0.0f;
        for (const auto& c : bank->concerns) {
            const float sim = dot_n(xq, c.dir, kCDim);
            if (sim > 0.35f) {
                const float open_t = cfg_.enable_tension_dynamics ? (c.tension * (1.0f - c.resolution)) : 0.0f;
                best = v4_maxf(best, sim * (c.sig + 0.50f * open_t) * (1.0f - 0.50f * c.hab));
            }
        }
        if (use_causes) {
            for (const auto& lc : bank->causes) {
                float s = dot_n(xq, lc.key, kCDim);
                for (uint32_t j = 0; j < lc.member_count; ++j) {
                    if (lc.cached_mu_count > 0ULL) {
                        s = v4_maxf(s, dot_n(xq, lc.member_key[j], kCDim));
                    } else {
                        float mk[kCDim]{};
                        proj_c(*bank, lc.member_z[j], mk);
                        s = v4_maxf(s, dot_n(xq, mk, kCDim));
                    }
                }
                if (s > 0.35f) best = v4_maxf(best, s * lc.sig * (1.0f - 0.50f * lc.hab));
            }
        }
        if (cfg_.disp_law != DispositionLaw::OFF) {
            DispositionReadout dr{};
            eval_disposition_locked(*bank, xq, dr);
            best = v4_clamp(best + dr.priority_boost, 0.0f, 1.0f);
        }
        out_priorities[i] = v4_clamp(best, 0.0f, 1.0f);
    }
}

float SignificanceField::query_frontier_priority(const float z_head[V4_DIM],
                                                 uint32_t time_domain_id,
                                                 uint8_t scope_kind) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || !z_head) return 0.0f;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 1ULL) return 0.0f;

    float xq[kCDim]{};
    proj_c(*bank, z_head, xq);
    float best = 0.0f;
    for (const auto& c : bank->concerns) {
        const float sim = dot_n(xq, c.dir, kCDim);
        if (sim > 0.35f) {
            const float open_t = cfg_.enable_tension_dynamics ? (c.tension * (1.0f - c.resolution)) : 0.0f;
            best = v4_maxf(best, sim * (c.sig + 0.50f * open_t) * (1.0f - 0.50f * c.hab));
        }
    }
    if (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN ||
        cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) {
        for (const auto& lc : bank->causes) {
            float s = dot_n(xq, lc.key, kCDim);
            for (uint32_t j = 0; j < lc.member_count; ++j) {
                if (lc.cached_mu_count > 0ULL) {
                    s = v4_maxf(s, dot_n(xq, lc.member_key[j], kCDim));
                } else {
                    float mk[kCDim]{};
                    proj_c(*bank, lc.member_z[j], mk);
                    s = v4_maxf(s, dot_n(xq, mk, kCDim));
                }
            }
            if (s > 0.35f) best = v4_maxf(best, s * lc.sig * (1.0f - 0.50f * lc.hab));
        }
    }
    if (cfg_.disp_law != DispositionLaw::OFF) {
        DispositionReadout dr{};
        eval_disposition_locked(*bank, xq, dr);
        best = v4_clamp(best + dr.priority_boost, 0.0f, 1.0f);
    }
    if (cfg_.c07_recon_law != ReconLaw::OFF) {
        best = v4_clamp(best + bank->recon.query_interest_bias(xq, 1u), 0.0f, 1.0f);
    }
    return v4_clamp(best, 0.0f, 1.0f);
}

DispositionReadout SignificanceField::query_disposition(const float z_cue[V4_DIM],
                                                        uint32_t time_domain_id,
                                                        uint8_t scope_kind,
                                                        uint64_t now_ms) const {
    DispositionReadout out{};
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (!z_cue) return out;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 1ULL) return out;
    float xq[kCDim]{};
    proj_c(*bank, z_cue, xq);
    eval_disposition_locked(*bank, xq, out, now_ms);
    return out;
}

NativeExpressionEvent SignificanceField::query_native_expression(uint64_t lifetime_ms,
                                                                 uint32_t time_domain_id,
                                                                 uint8_t scope_kind,
                                                                 uint64_t seq_cap) {
    NativeExpressionEvent out{};
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || cfg_.disp_law == DispositionLaw::OFF) return out;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->assemblies.empty()) {
        stats_.native_expr_quiet_skips += 1ULL;
        return out;
    }
    // Bank-level efference-copy refractory (prevents multi-assembly chattering, preserves legitimate quiet!)
    if (bank->last_expr_ms > 0ULL && lifetime_ms < bank->last_expr_ms + 6000ULL) {
        stats_.native_expr_quiet_skips += 1ULL;
        return out;
    }

    // Wave 4 (PI B2): 100% NON-MUTATING analytical lazy decay for M_wide and assemblies!
    // Polling query_native_expression NEVER alters last_decay_ms, m_fast, m_slow, or activity_ema!
    float m_wide_now[kSigDispDim]{};
    const float w_dec = (bank->last_wide_decay_ms > 0ULL && lifetime_ms > bank->last_wide_decay_ms)
                            ? std::exp(-static_cast<float>(lifetime_ms - bank->last_wide_decay_ms) * 0.001f / 30.0f)
                            : 1.0f;
    for (uint32_t d = 0; d < kSigDispDim; ++d) m_wide_now[d] = bank->M_wide[d] * w_dec;

    int best_k = -1;
    float best_drive = 0.0f;
    float best_hd = 0.0f;
    float best_loc[kSigDispDim]{};
    for (size_t k = 0; k < bank->assemblies.size(); ++k) {
        const auto& a = bank->assemblies[k];
        if (seq_cap > 0ULL && a.release_seq > seq_cap) continue;
        float df = 1.0f, ds = 1.0f;
        if (a.last_decay_ms > 0ULL && lifetime_ms > a.last_decay_ms) {
            const float dt_s = static_cast<float>(lifetime_ms - a.last_decay_ms) * 0.001f;
            df = std::exp(-dt_s / 20.0f);
            ds = std::exp(-dt_s / 600.0f);
        }
        float loc[kSigDispDim]{};
        float mf[kSigDispDim]{}, ms[kSigDispDim]{};
        double hd_sq = 0.0;
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            mf[d] = a.m_fast[d] * df;
            ms[d] = a.m_slow[d] * ds;
            const float ret_d = cfg_.sever_coupling
                                    ? std::tanh(a.rec_r[d] * m_wide_now[d])
                                    : (a.m_ret[d] * df);
            loc[d] = (cfg_.disp_law == DispositionLaw::GLOBAL_ONLY)
                         ? m_wide_now[d]
                         : (cfg_.disp_law == DispositionLaw::RECEPTOR_ONLY
                                ? std::tanh(a.rec_r[d] * m_wide_now[d])
                                : v4_clamp(0.45f * mf[d] + 0.55f * ms[d] + 0.30f * ret_d, -1.0f, 1.0f));
            const double diff = static_cast<double>(ms[d]) - static_cast<double>(a.has_hist ? a.m_hist[d] : ms[d]);
            hd_sq += diff * diff;
        }
        const float hd = static_cast<float>(std::sqrt(hd_sq));
        const float shift = std::fabs(mf[1] - ms[1]) + 0.5f * std::fabs(mf[0] - ms[0]);
        float open_c = 0.0f;
        for (const auto& c : bank->concerns) {
            if (dot_n(a.proto, c.dir, kCDim) > 0.35f) {
                open_c = v4_maxf(open_c, c.tension * (1.0f - c.resolution) * (1.0f - c.hab));
            }
        }
        const float synth_boost = a.has_endo_synth ? 0.14f : 0.0f;
        const float drive = v4_clamp(
            0.25f * shift + 0.45f * v4_maxf(0.0f, loc[1]) + 0.25f * v4_maxf(0.0f, -loc[0]) +
            0.35f * std::fabs(loc[3]) + 0.20f * hd + 0.35f * open_c + synth_boost - 0.70f * a.expr_hab,
            0.0f, 1.0f);
        if (drive > best_drive) {
            best_drive = drive;
            best_k = static_cast<int>(k);
            best_hd = hd;
            std::memcpy(best_loc, loc, sizeof(best_loc));
        }
    }

    if (best_k < 0 || best_drive < cfg_.expr_threshold) {
        stats_.native_expr_quiet_skips += 1ULL;
        return out;
    }

    auto& a = bank->assemblies[static_cast<size_t>(best_k)];
    out.wants_to_express = true;
    out.is_endo_synthesized = (a.has_endo_synth != 0u);
    out.scope_bucket = bank->scope_bucket;
    out.time_domain_id = bank->time_domain_id;
    out.assembly_id = best_k;
    out.partner_assembly_id = a.has_endo_synth ? static_cast<int>(a.endo_partner_id) : -1;
    out.drive = best_drive;
    out.hist_divergence = best_hd;
    out.anchor_release_seq = a.anchor_release_seq;
    out.partner_anchor_seq = a.has_endo_synth ? a.endo_partner_seq : 0ULL;
    out.source_cue_seq = a.release_seq;
    std::memcpy(out.local_m, best_loc, sizeof(out.local_m));
    std::memcpy(out.wide_m, m_wide_now, sizeof(out.wide_m));
    std::memcpy(out.hist_m, a.has_hist ? a.m_hist : a.m_slow, sizeof(out.hist_m));
    if (cfg_.disp_law == DispositionLaw::SHAM_DISP) {
        rand_unit_vec(sham_rng_, out.payload_z256, V4_DIM);
    } else if (a.has_endo_synth) {
        std::memcpy(out.payload_z256, a.z_endo_synth, sizeof(out.payload_z256));
        stats_.native_expr_endo_synth += 1ULL;
    } else {
        std::memcpy(out.payload_z256, a.z_anchor, sizeof(out.payload_z256));
    }
    // Event-driven efference-copy habituation: silences this assembly until genuinely new experience/cascade arrives!
    a.expr_hab = 1.0f;
    bank->last_expr_ms = lifetime_ms;
    stats_.native_expr_events += 1ULL;
    refresh_stats_locked();
    return out;
}

void SignificanceField::perturb_wide_disposition(uint32_t time_domain_id,
                                                 uint8_t scope_kind,
                                                 const float delta_m[kSigDispDim]) {
    if (!delta_m) return;
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    ContextBank* bank = find_bank_locked(sb, td);
    if (!bank) return;
    for (uint32_t d = 0; d < kSigDispDim; ++d) {
        bank->M_wide[d] = v4_clamp(bank->M_wide[d] + delta_m[d], -1.0f, 1.0f);
    }
    // Propagate macro perturbation immediately into receptive assembly m_ret!
    for (auto& a : bank->assemblies) {
        for (uint32_t d = 0; d < kSigDispDim; ++d) {
            a.m_ret[d] = std::tanh(a.rec_r[d] * bank->M_wide[d]);
        }
    }
    refresh_stats_locked();
}

bool SignificanceField::query_interpretation(const float z_head[V4_DIM],
                                             uint32_t time_domain_id,
                                             uint8_t scope_kind,
                                             float out_z256[V4_DIM],
                                             float& out_strength,
                                             float& out_concern_bias,
                                             uint64_t* out_watermark,
                                             bool in_silence,
                                             float* out_law_w) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out_strength = 0.0f;
    out_concern_bias = 0.0f;
    if (out_watermark) *out_watermark = 0ULL;
    if (cfg_.mode == SigLawMode::OFF || !z_head || !out_z256) return false;
    atomic_queries_.fetch_add(1ULL, std::memory_order_relaxed);

    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 1ULL) {
        if (stats_.obs_writes >= 1ULL) atomic_scope_rejects_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }

    // META_AUTO / META_SHAM: Shared intermediates + router-first sparse operator dispatch!
    if (cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) {
        float cond[kSigMetaCond]{};
        float xq[kCDim]{};
        float y_endo[V4_DIM]{};
        float ne = 0.0f;
        build_cond_vec_locked(*bank, z_head, in_silence, cond, xq, y_endo, &ne);
        if (cfg_.mode == SigLawMode::META_SHAM) {
            // Deterministic per-query permutation of non-bias features {0..8, 10..13} (preserves cond[9]=0.25f)
            uint64_t h = static_cast<uint64_t>(bank->obs_writes * 1315423911ULL) ^
                         static_cast<uint64_t>(std::fabs(z_head[0]) * 1e6f);
            const uint32_t idx_nb[kSigMetaCond - 1u] = {0,1,2,3,4,5,6,7,8,10,11,12,13};
            for (uint32_t i = kSigMetaCond - 2u; i > 0u; --i) {
                uint32_t j = static_cast<uint32_t>(splitmix64_next(h) % (i + 1u));
                std::swap(cond[idx_nb[i]], cond[idx_nb[j]]);
            }
        }
        float w[kSigMetaOps]{};
        route_meta_locked(*bank, cond, w);
        if (out_law_w) std::memcpy(out_law_w, w, sizeof(w));

        float ops[kSigMetaOps][V4_DIM]{};
        float cbias = 0.0f;
        eval_basis_ops_locked(*bank, z_head, ops, cbias, xq, y_endo, ne, w);

        std::memset(out_z256, 0, sizeof(float) * V4_DIM);
        for (uint32_t l = 0; l < kSigMetaOps; ++l) {
            for (uint32_t d = 0; d < V4_DIM; ++d) out_z256[d] += w[l] * ops[l][d];
        }
        v4_normalize_safe(out_z256, out_z256, V4_DIM);

        // Active non-inert weight controls strength (so high w[OP_INERT] yields legitimate quiet!)
        const float active_w = 1.0f - w[0];
        out_strength = v4_clamp(active_w, 0.10f, 1.0f);
        out_concern_bias = v4_clamp(cbias * (w[3] + w[4] + 0.5f * w[2]), 0.0f, 1.0f);
        if (out_watermark) *out_watermark = bank->max_public_release_seq;
        atomic_query_hits_.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }

    // Legacy CMOD_BIAST / LATENT_INTERP / HYBRID_DYN / SHAM_CMOD (now backed by blur-free W_endo_256!)
    float xq[kCDim]{};
    proj_c(*bank, z_head, xq);

    float best_cw = 0.0f;
    const ConcernSlot* matched_c = nullptr;
    for (const auto& c : bank->concerns) {
        const float sim = dot_n(xq, c.dir, kCDim);
        if (sim > 0.35f) {
            const float w = (sim - 0.28f) * c.sig;
            if (w > best_cw) { best_cw = w; matched_c = &c; }
        }
    }

    float best_lw = 0.0f;
    const LatentCauseSlot* matched_lc = nullptr;
    if (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN) {
        for (const auto& lc : bank->causes) {
            float sim = dot_n(xq, lc.key, kCDim);
            for (uint32_t j = 0; j < lc.member_count; ++j) {
                if (lc.cached_mu_count > 0ULL) {
                    sim = v4_maxf(sim, dot_n(xq, lc.member_key[j], kCDim));
                } else {
                    float mk[kCDim]{};
                    proj_c(*bank, lc.member_z[j], mk);
                    sim = v4_maxf(sim, dot_n(xq, mk, kCDim));
                }
            }
            if (sim > 0.32f) {
                const float w = (sim - 0.25f) * (0.30f + lc.sig) * (1.0f + 0.25f * lc.log_pi);
                if (w > best_lw) { best_lw = w; matched_lc = &lc; }
            }
        }
    }

    float c256[V4_DIM]{};
    const float ne = mat_vec(bank->W_endo_256, xq, c256, V4_DIM, kCDim);
    if (ne < 0.12f && !matched_c && !matched_lc) return false;

    float cand[V4_DIM]{};
    bool has_cand = false;
    if (ne >= 0.12f) {
        normalize_n(c256, V4_DIM);
        const bool uc = (bank->mu_count >= 2ULL);
        for (uint32_t i = 0; i < V4_DIM; ++i) cand[i] = uc ? (bank->mu256[i] + 0.46f * c256[i]) : c256[i];
        v4_normalize_safe(cand, cand, V4_DIM);
        has_cand = true;
    }

    if (matched_c && matched_c->has_target && cfg_.mode != SigLawMode::SHAM_CMOD) {
        const float g = v4_clamp(0.45f + 0.50f * matched_c->sig, 0.40f, 0.90f);
        if (has_cand) {
            for (uint32_t i = 0; i < V4_DIM; ++i) cand[i] = (1.0f - g) * cand[i] + g * matched_c->z_target[i];
        } else {
            std::memcpy(cand, matched_c->z_target, sizeof(cand));
            has_cand = true;
        }
        v4_normalize_safe(cand, cand, V4_DIM);
    }

    if (matched_lc && (cfg_.mode == SigLawMode::LATENT_INTERP || cfg_.mode == SigLawMode::HYBRID_DYN)) {
        const float w_lc = (cfg_.mode == SigLawMode::LATENT_INTERP)
                               ? v4_clamp(0.50f + 0.45f * matched_lc->sig, 0.40f, 0.95f)
                               : v4_clamp(0.35f * matched_lc->sig, 0.0f, 0.55f);
        if (has_cand) {
            for (uint32_t i = 0; i < V4_DIM; ++i) cand[i] = (1.0f - w_lc) * cand[i] + w_lc * matched_lc->delta_full[i];
        } else {
            std::memcpy(cand, matched_lc->delta_full, sizeof(cand));
            has_cand = true;
        }
        v4_normalize_safe(cand, cand, V4_DIM);
    }

    if (!has_cand) return false;
    std::memcpy(out_z256, cand, sizeof(float) * V4_DIM);
    out_strength = v4_clamp(v4_maxf(ne, v4_maxf(best_cw, best_lw)), 0.10f, 1.0f);
    out_concern_bias = v4_clamp(v4_maxf(best_cw, best_lw) * 1.5f, 0.0f, 1.0f);
    if (out_watermark) *out_watermark = bank->max_public_release_seq;
    atomic_query_hits_.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

void SignificanceField::query_interpretation_batch(const float* z_heads,
                                                   const uint32_t* time_domain_ids,
                                                   const uint8_t* scope_kinds,
                                                   size_t count,
                                                   bool in_silence,
                                                   uint8_t* out_valid,
                                                   float* out_z256,
                                                   float* out_strength,
                                                   float* out_concern_bias,
                                                   uint64_t* out_watermark,
                                                   uint8_t* out_from_epistemic) const {
    if (count == 0u || !out_valid || !out_z256 || !out_strength || !out_concern_bias) return;
    std::memset(out_valid, 0, count);
    if (out_from_epistemic) std::memset(out_from_epistemic, 0, count);
    if (cfg_.mode == SigLawMode::OFF || !z_heads) return;

    // Acquire shared_lock ONCE for the entire batch (zero per-item lock churn!)
    std::shared_lock<std::shared_mutex> lk(mu_);
    atomic_queries_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    uint64_t batch_hits = 0ULL;
    uint32_t last_td = 0u;
    uint8_t last_sb = 255u;
    const ContextBank* bank = nullptr;

    for (size_t bi = 0; bi < count; ++bi) {
        const float* z_head = z_heads + bi * V4_DIM;
        const uint32_t td = (time_domain_ids && time_domain_ids[bi] != 0u) ? time_domain_ids[bi] : 1u;
        const uint8_t sb = scope_kinds ? scope_bucket_of(scope_kinds[bi]) : 0u;
        if (td != last_td || sb != last_sb) {
            bank = find_bank_locked(sb, td);
            last_td = td;
            last_sb = sb;
        }
        if (!bank || bank->obs_writes < 1ULL) continue;

        float* dst_z = out_z256 + bi * V4_DIM;
        if (cfg_.mode == SigLawMode::META_AUTO || cfg_.mode == SigLawMode::META_SHAM) {
            float cond[kSigMetaCond]{};
            float xq[kCDim]{};
            float y_endo[V4_DIM]{};
            float ne = 0.0f;
            build_cond_vec_locked(*bank, z_head, in_silence, cond, xq, y_endo, &ne);
            if (cfg_.mode == SigLawMode::META_SHAM) {
                uint64_t h = static_cast<uint64_t>(bank->obs_writes * 1315423911ULL) ^
                             static_cast<uint64_t>(std::fabs(z_head[0]) * 1e6f);
                const uint32_t idx_nb[kSigMetaCond - 1u] = {0,1,2,3,4,5,6,7,8,10,11,12,13};
                for (uint32_t i = kSigMetaCond - 2u; i > 0u; --i) {
                    uint32_t j = static_cast<uint32_t>(splitmix64_next(h) % (i + 1u));
                    std::swap(cond[idx_nb[i]], cond[idx_nb[j]]);
                }
            }
            float w[kSigMetaOps]{};
            route_meta_locked(*bank, cond, w);

            float ops[kSigMetaOps][V4_DIM]{};
            float cbias = 0.0f;
            eval_basis_ops_locked(*bank, z_head, ops, cbias, xq, y_endo, ne, w);

            // Wave 5 (PI Instrumentation Fix): Strictly count ONLY genuinely inquiry-derived concerns
            // (c.from_inquiry == 1u), NEVER generic resolved narrative concerns!
            if (out_from_epistemic) {
                for (const auto& c : bank->concerns) {
                    if (c.from_inquiry && c.has_target && dot_n(xq, c.dir, kCDim) > 0.35f) {
                        out_from_epistemic[bi] = 1u;
                        break;
                    }
                }
            }

            std::memset(dst_z, 0, sizeof(float) * V4_DIM);
            for (uint32_t l = 0; l < kSigMetaOps; ++l) {
                for (uint32_t d = 0; d < V4_DIM; ++d) dst_z[d] += w[l] * ops[l][d];
            }
            v4_normalize_safe(dst_z, dst_z, V4_DIM);
            const float active_w = 1.0f - w[0];
            out_valid[bi] = 1u;
            out_strength[bi] = v4_clamp(active_w, 0.10f, 1.0f);
            out_concern_bias[bi] = v4_clamp(cbias * (w[3] + w[4] + 0.5f * w[2]), 0.0f, 1.0f);
            if (out_watermark) out_watermark[bi] = bank->max_public_release_seq;
            ++batch_hits;
        } else {
            // Fallback for non-meta modes
            lk.unlock();
            float s = 0.0f, b = 0.0f;
            uint64_t wm = 0ULL;
            if (query_interpretation(z_head, td, scope_kinds ? scope_kinds[bi] : 0u,
                                     dst_z, s, b, &wm, in_silence)) {
                out_valid[bi] = 1u;
                out_strength[bi] = s;
                out_concern_bias[bi] = b;
                if (out_watermark) out_watermark[bi] = wm;
            }
            lk.lock();
            bank = find_bank_locked(sb, td);
        }
    }
    if (batch_hits > 0ULL) atomic_query_hits_.fetch_add(batch_hits, std::memory_order_relaxed);
}

float SignificanceField::centered_cosine(const float a[V4_DIM],
                                         const float b[V4_DIM],
                                         uint32_t time_domain_id,
                                         uint8_t scope_kind) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (!a || !b) return 0.0f;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->mu_count < 2ULL) return dot_n(a, b, V4_DIM);
    float ca[V4_DIM]{}, cb[V4_DIM]{};
    center_256(*bank, a, ca);
    center_256(*bank, b, cb);
    return dot_n(ca, cb, V4_DIM);
}

SignificanceStats SignificanceField::stats() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    SignificanceStats s = stats_;
    s.queries += atomic_queries_.load(std::memory_order_relaxed);
    s.query_hits += atomic_query_hits_.load(std::memory_order_relaxed);
    s.scope_domain_rejects += atomic_scope_rejects_.load(std::memory_order_relaxed);
    s.c09_bilin_pred_hits += atomic_bilin_pred_hits_.load(std::memory_order_relaxed);
    s.c09_durable_read_hits += atomic_durable_read_hits_.load(std::memory_order_relaxed);
    s.c09_meta_phi_pred_hits += atomic_meta_phi_pred_hits_.load(std::memory_order_relaxed);
    s.c11_refl_pred_hits += atomic_c11_refl_pred_hits_.load(std::memory_order_relaxed);
    return s;
}

uint64_t SignificanceField::last_sweep_ms() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return last_sweep_ms_;
}

bool SignificanceField::export_device_snapshot(uint32_t time_domain_id,
                                               uint8_t scope_kind,
                                               DeviceSigBankSnapshot& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* bank = find_bank_locked(sb, td);
    if (!bank || bank->obs_writes < 1ULL) return false;
    out = DeviceSigBankSnapshot{};
    out.version = bank_version_.load(std::memory_order_acquire);
    out.mu_count = bank->mu_count;
    out.obs_writes = bank->obs_writes;
    out.max_public_rel_seq = bank->max_public_release_seq;
    out.time_domain_id = td;
    out.scope_bucket = sb;
    out.use_full256_proj = cfg_.use_full256_proj ? 1u : 0u;
    out.enable_tension_dyn = cfg_.enable_tension_dynamics ? 1u : 0u;
    out.disp_law = static_cast<uint8_t>(cfg_.disp_law);
    out.meta_temp = cfg_.meta_temp;
    std::memcpy(out.M_wide, bank->M_wide, sizeof(out.M_wide));
    const size_t na = std::min<size_t>(bank->assemblies.size(), kDevSigMaxAssemblies);
    out.n_assemblies = static_cast<uint8_t>(na);
    for (size_t k = 0; k < na; ++k) {
        const auto& a = bank->assemblies[k];
        std::memcpy(out.asm_proto[k], a.proto, sizeof(out.asm_proto[k]));
        std::memcpy(out.asm_rec_r[k], a.rec_r, sizeof(out.asm_rec_r[k]));
        for (uint32_t d = 0; d < kDevSigDispDim; ++d) {
            const float ret_d = cfg_.sever_coupling ? std::tanh(a.rec_r[d] * bank->M_wide[d]) : a.m_ret[d];
            out.asm_m_eff[k][d] = v4_clamp(0.45f * a.m_fast[d] + 0.55f * a.m_slow[d] + 0.30f * ret_d, -1.0f, 1.0f);
        }
    }
    std::memcpy(out.mu256, bank->mu256, sizeof(out.mu256));
    std::memcpy(out.W_fwd, bank->W_fwd, sizeof(out.W_fwd));
    std::memcpy(out.W_endo_256, bank->W_endo_256, sizeof(out.W_endo_256));
    std::memcpy(out.L_up, bank->L_up, sizeof(out.L_up));
    std::memcpy(out.theta_meta, bank->theta_meta, sizeof(out.theta_meta));
    // Export hot + deep probe cues for exact GPU detect_native_conflict_locked()
    uint32_t ci_out = 0u;
    for (size_t i = 0; i < bank->cues.size() && ci_out < kDevSigMaxCues; ++i, ++ci_out) {
        cue_keys_readonly(*bank, bank->cues[i], out.cue_key_from[ci_out], out.cue_key_to[ci_out]);
    }
    if (cfg_.enable_deep_reservoir) {
        const size_t nd = std::min<size_t>(bank->deep_cues.size(), 64u);
        for (size_t i = 0; i < nd && ci_out < kDevSigMaxCues; ++i, ++ci_out) {
            cue_keys_readonly(*bank, bank->deep_cues[i], out.cue_key_from[ci_out], out.cue_key_to[ci_out]);
        }
    }
    out.n_cues = static_cast<uint8_t>(ci_out);
    const size_t nc = std::min<size_t>(bank->concerns.size(), kDevSigMaxConcerns);
    out.n_concerns = static_cast<uint8_t>(nc);
    for (size_t i = 0; i < nc; ++i) {
        const auto& c = bank->concerns[i];
        std::memcpy(out.con_dir[i], c.dir, sizeof(out.con_dir[i]));
        std::memcpy(out.con_target[i], c.z_target, sizeof(out.con_target[i]));
        out.con_sig[i] = c.sig;
        out.con_hab[i] = c.hab;
        out.con_tension[i] = c.tension;
        out.con_resolution[i] = c.resolution;
        out.con_has_target[i] = c.has_target;
        out.con_is_secondary[i] = c.is_secondary;
        out.con_from_inquiry[i] = c.from_inquiry;
    }
    const size_t nl = std::min<size_t>(bank->causes.size(), kDevSigMaxCauses);
    out.n_causes = static_cast<uint8_t>(nl);
    for (size_t i = 0; i < nl; ++i) {
        const auto& lc = bank->causes[i];
        std::memcpy(out.cause_key[i], lc.key, sizeof(out.cause_key[i]));
        std::memcpy(out.cause_delta_full[i], lc.delta_full, sizeof(out.cause_delta_full[i]));
        out.cause_sig[i] = lc.sig;
        out.cause_hab[i] = lc.hab;
        out.cause_log_pi[i] = lc.log_pi;
        const uint32_t mc = std::min<uint32_t>(lc.member_count, kDevSigMaxMembers);
        out.cause_member_count[i] = static_cast<uint8_t>(mc);
        for (uint32_t j = 0; j < mc; ++j) {
            if (lc.cached_mu_count > 0ULL) {
                std::memcpy(out.cause_member_key[i][j], lc.member_key[j], sizeof(out.cause_member_key[i][j]));
            } else {
                proj_c(*bank, lc.member_z[j], out.cause_member_key[i][j]);
            }
        }
    }
    return true;
}

bool SignificanceField::query_meta_regime_profile(uint32_t time_domain_id,
                                                  uint8_t scope_kind,
                                                  float out_w[5][kSigMetaOps],
                                                  float& out_mean_tv) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out_mean_tv = 0.0f;
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* b = find_bank_locked(sb, td);
    if (!b) return false;
    // 5 canonical zero-centered internal condition probes (matching build_cond_vec_locked):
    // [fam, perr, conf, con_sig, cause_ent, retro_conf, con_hab, direct_scope, in_silence, bias=0.25, disp[0..3]]
    const float probes[5][kSigMetaCond] = {
        { 0.35f, -0.40f, -0.45f, -0.45f, -0.40f, -0.45f,  0.40f,  0.50f,  0.50f, 0.25f,  0.20f, -0.20f,  0.25f,  0.00f}, // 0: QUIET_HAB
        { 0.35f, -0.35f, -0.40f, -0.40f, -0.35f, -0.35f, -0.30f,  0.50f, -0.50f, 0.25f,  0.25f, -0.15f,  0.30f,  0.00f}, // 1: ROUTINE_FAM
        { 0.30f,  0.35f,  0.40f,  0.45f,  0.10f,  0.40f, -0.45f,  0.50f, -0.50f, 0.25f, -0.25f,  0.35f,  0.10f,  0.20f}, // 2: ACTIVE_CONCERN
        {-0.45f,  0.40f, -0.30f, -0.20f,  0.10f, -0.40f, -0.45f,  0.50f, -0.50f, 0.25f,  0.00f,  0.10f, -0.20f,  0.00f}, // 3: HIGH_NOVELTY
        { 0.10f,  0.10f,  0.00f,  0.15f,  0.45f,  0.10f, -0.20f,  0.50f, -0.50f, 0.25f, -0.10f,  0.25f,  0.00f,  0.15f}, // 4: HIGH_AMBIG
    };
    for (int r = 0; r < 5; ++r) route_meta_locked(*b, probes[r], out_w[r]);
    double tv_sum = 0.0;
    int pairs = 0;
    for (int a = 0; a < 5; ++a) {
        for (int c = a + 1; c < 5; ++c) {
            double tv = 0.0;
            for (uint32_t l = 0; l < kSigMetaOps; ++l) {
                tv += std::fabs(static_cast<double>(out_w[a][l]) - static_cast<double>(out_w[c][l]));
            }
            tv_sum += 0.5 * tv;
            ++pairs;
        }
    }
    out_mean_tv = (pairs > 0) ? static_cast<float>(tv_sum / static_cast<double>(pairs)) : 0.0f;
    return true;
}

void SignificanceField::serialize(std::vector<uint8_t>& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out.clear();
    SignificanceStats s = stats_;
    s.queries += atomic_queries_.load(std::memory_order_relaxed);
    s.query_hits += atomic_query_hits_.load(std::memory_order_relaxed);
    s.scope_domain_rejects += atomic_scope_rejects_.load(std::memory_order_relaxed);
    s.c09_bilin_pred_hits += atomic_bilin_pred_hits_.load(std::memory_order_relaxed);
    s.c09_durable_read_hits += atomic_durable_read_hits_.load(std::memory_order_relaxed);
    s.c09_meta_phi_pred_hits += atomic_meta_phi_pred_hits_.load(std::memory_order_relaxed);
    s.c11_refl_pred_hits += atomic_c11_refl_pred_hits_.load(std::memory_order_relaxed);

    append_bytes(out, &kV4SFMagic, sizeof(kV4SFMagic));
    append_bytes(out, &kV4SFVersion, sizeof(kV4SFVersion));
    append_bytes(out, &sham_rng_, sizeof(sham_rng_));
    append_bytes(out, &last_sweep_ms_, sizeof(last_sweep_ms_));
    constexpr size_t kV17CoreStatsBytes = offsetof(SignificanceStats, c11_depth2_bifurcations);
    append_bytes(out, &s, kV17CoreStatsBytes);
    const uint32_t n_banks = static_cast<uint32_t>(banks_.size());
    append_bytes(out, &n_banks, sizeof(n_banks));
    for (const auto& b : banks_) {
        append_bytes(out, &b.scope_bucket, sizeof(b.scope_bucket));
        append_bytes(out, &b.time_domain_id, sizeof(b.time_domain_id));
        append_bytes(out, &b.mu_count, sizeof(b.mu_count));
        append_bytes(out, &b.obs_writes, sizeof(b.obs_writes));
        append_bytes(out, &b.max_public_release_seq, sizeof(b.max_public_release_seq));
        append_bytes(out, b.mu256, sizeof(b.mu256));
        append_bytes(out, b.W_fwd, sizeof(b.W_fwd));
        append_bytes(out, b.W_rev, sizeof(b.W_rev));
        append_bytes(out, b.W_endo_256, sizeof(b.W_endo_256));
        append_bytes(out, b.L_up, sizeof(b.L_up));
        append_bytes(out, b.theta_meta, sizeof(b.theta_meta));
        append_bytes(out, b.theta_plast, sizeof(b.theta_plast));
        append_bytes(out, &b.ema_meta_err, sizeof(b.ema_meta_err));
        append_bytes(out, &b.ema_ig_mean, sizeof(b.ema_ig_mean));
        append_bytes(out, &b.ema_ig_var, sizeof(b.ema_ig_var));
        append_bytes(out, &b.ig_obs_count, sizeof(b.ig_obs_count));
        append_bytes(out, &b.last_eta_scale, sizeof(b.last_eta_scale));
        append_bytes(out, &b.last_hab_scale, sizeof(b.last_hab_scale));
        append_bytes(out, b.last_meta_w, sizeof(b.last_meta_w));
        const uint64_t cur = static_cast<uint64_t>(b.cue_cursor);
        const uint64_t dcur = static_cast<uint64_t>(b.deep_scan_cursor);
        append_bytes(out, &cur, sizeof(cur));
        append_bytes(out, &dcur, sizeof(dcur));
        const uint32_t nc = static_cast<uint32_t>(b.cues.size());
        append_bytes(out, &nc, sizeof(nc));
        if (nc > 0u) append_bytes(out, b.cues.data(), nc * sizeof(DormantCue));
        const uint32_t ndc = static_cast<uint32_t>(b.deep_cues.size());
        append_bytes(out, &ndc, sizeof(ndc));
        if (ndc > 0u) append_bytes(out, b.deep_cues.data(), ndc * sizeof(DormantCue));
        const uint32_t ncon = static_cast<uint32_t>(b.concerns.size());
        append_bytes(out, &ncon, sizeof(ncon));
        if (ncon > 0u) append_bytes(out, b.concerns.data(), ncon * sizeof(ConcernSlot));
        const uint32_t ncau = static_cast<uint32_t>(b.causes.size());
        append_bytes(out, &ncau, sizeof(ncau));
        if (ncau > 0u) append_bytes(out, b.causes.data(), ncau * sizeof(LatentCauseSlot));
        // C06 V4SF v6 (PI B2): Persist assemblies, wider field, couplings, refractory & pending epist credit!
        append_bytes(out, b.M_wide, sizeof(b.M_wide));
        append_bytes(out, b.C_couple, sizeof(b.C_couple));
        append_bytes(out, &b.last_wide_decay_ms, sizeof(b.last_wide_decay_ms));
        append_bytes(out, &b.last_expr_ms, sizeof(b.last_expr_ms));
        append_bytes(out, b.last_epist_cond, sizeof(b.last_epist_cond));
        append_bytes(out, b.last_epist_gates, sizeof(b.last_epist_gates));
        append_bytes(out, &b.has_last_epist, sizeof(b.has_last_epist));
        const uint32_t nasm = static_cast<uint32_t>(b.assemblies.size());
        append_bytes(out, &nasm, sizeof(nasm));
        if (nasm > 0u) append_bytes(out, b.assemblies.data(), nasm * sizeof(AssemblySlot));
    }
    // Wave 5 backward-compatible trailer ("V5EP") persisting acquired theta_epist[3x4] per bank!
    const uint32_t v5_magic = 0x50453556u; // "V5EP"
    append_bytes(out, &v5_magic, sizeof(v5_magic));
    for (const auto& b : banks_) {
        append_bytes(out, b.theta_epist, sizeof(b.theta_epist));
    }
    // C07 V4SF v7 trailer ("V7C7"): full behaviorally relevant C07 bank state
    // (collision cooldown, per-slot phase/omega/fatigue/init/ids, next_asm_id, rel_nodes, recon V4RI v2)
    const uint32_t v7c_magic = 0x37433756u; // "V7C7"
    append_bytes(out, &v7c_magic, sizeof(v7c_magic));
    for (const auto& b : banks_) {
        append_bytes(out, &b.last_coll_mod_ms, sizeof(b.last_coll_mod_ms));
        append_bytes(out, b.asm_phase, sizeof(b.asm_phase));
        append_bytes(out, b.asm_omega, sizeof(b.asm_omega));
        append_bytes(out, b.asm_fatigue, sizeof(b.asm_fatigue));
        append_bytes(out, b.asm_ids, sizeof(b.asm_ids));
        append_bytes(out, &b.next_asm_id, sizeof(b.next_asm_id));
        append_bytes(out, b.asm_slot_init, sizeof(b.asm_slot_init));
        append_bytes(out, &b.asm_phase_init, sizeof(b.asm_phase_init));
        const uint32_t nr = std::min<uint32_t>(b.rel_node_count, static_cast<uint32_t>(ContextBank::kSigMaxRelNodes));
        append_bytes(out, &nr, sizeof(nr));
        if (nr > 0u) append_bytes(out, b.rel_nodes, nr * sizeof(ContextBank::RelChangeNode));
    }
    // C08 V4SF v8 trailer ("V8C8"): persist observed transitions, acquired temporal operators,
    // per-assembly local subspaces, and remote awakening traces (fail-closed!)
    const uint32_t v8c_magic = 0x38433856u; // "V8C8"
    append_bytes(out, &v8c_magic, sizeof(v8c_magic));
    for (const auto& b : banks_) {
        const uint32_t ntr = static_cast<uint32_t>(std::min(b.obs_transitions.size(), ContextBank::kMaxObsTransitions));
        const uint64_t tcur = static_cast<uint64_t>(b.obs_trans_cursor % ContextBank::kMaxObsTransitions);
        append_bytes(out, &ntr, sizeof(ntr));
        append_bytes(out, &tcur, sizeof(tcur));
        if (ntr > 0u) append_bytes(out, b.obs_transitions.data(), ntr * sizeof(ContextBank::ObsTransition));
        const uint32_t nop = std::min<uint32_t>(b.op_node_count, static_cast<uint32_t>(ContextBank::kMaxOpNodes));
        append_bytes(out, &nop, sizeof(nop));
        if (nop > 0u) append_bytes(out, b.op_nodes, nop * sizeof(ContextBank::OpNode));
        append_bytes(out, &b.next_op_id, sizeof(b.next_op_id));
        append_bytes(out, &b.op_dirty, sizeof(b.op_dirty));
        append_bytes(out, &b.op_quiet, sizeof(b.op_quiet));
        append_bytes(out, &b.last_real_obs_ms, sizeof(b.last_real_obs_ms));
        append_bytes(out, &b.sensory_drive_ema, sizeof(b.sensory_drive_ema));
        append_bytes(out, b.asm_subspaces, sizeof(b.asm_subspaces));
        const uint32_t nrt = std::min<uint32_t>(b.remote_trace_count, static_cast<uint32_t>(ContextBank::kMaxRemoteTraces));
        append_bytes(out, &nrt, sizeof(nrt));
        if (nrt > 0u) append_bytes(out, b.remote_traces, nrt * sizeof(RemoteAwakenTrace));
    }
    // C08 Wave 5 V4SF v9 trailer ("V9C8"): persist 4D reciprocal modulation, WLC fatigue, SynthPool & seen-pair ring
    const uint32_t v9c_magic = 0x38433956u; // "V9C8"
    append_bytes(out, &v9c_magic, sizeof(v9c_magic));
    for (const auto& b : banks_) {
        append_bytes(out, b.m_endo, sizeof(b.m_endo));
        append_bytes(out, b.w_reg, sizeof(b.w_reg));
        append_bytes(out, b.op_fatigue, sizeof(b.op_fatigue));
        append_bytes(out, b.asm_wlc_fatigue, sizeof(b.asm_wlc_fatigue));
        append_bytes(out, &b.wlc_tick, sizeof(b.wlc_tick));
        const uint32_t nsy = std::min<uint32_t>(b.synth_count, static_cast<uint32_t>(ContextBank::kMaxSynthNodes));
        append_bytes(out, &nsy, sizeof(nsy));
        append_bytes(out, &b.synth_cursor, sizeof(b.synth_cursor));
        if (nsy > 0u) append_bytes(out, b.synth_pool, nsy * sizeof(ContextBank::SynthNode));
        append_bytes(out, b.seen_pair_hashes, sizeof(b.seen_pair_hashes));
        append_bytes(out, &b.seen_hash_cursor, sizeof(b.seen_hash_cursor));
    }
    // C08 Wave 9 V4SF v10 trailer ("V0C8"): persist plastic theta_reg[3x4], lp_baseline & mitosis_axes
    const uint32_t v10c_magic = 0x38433056u; // "V0C8"
    append_bytes(out, &v10c_magic, sizeof(v10c_magic));
    for (const auto& b : banks_) {
        append_bytes(out, b.theta_reg, sizeof(b.theta_reg));
        append_bytes(out, &b.lp_baseline, sizeof(b.lp_baseline));
        const uint32_t nma = std::min<uint32_t>(b.mitosis_count, static_cast<uint32_t>(ContextBank::kMaxMitosisAxes));
        append_bytes(out, &nma, sizeof(nma));
        if (nma > 0u) append_bytes(out, b.mitosis_axes, nma * kCDim * sizeof(float));
    }
    // C08 Wave 12 V4SF v11 trailer ("V1C8"): persist per-region metaregulation & sparse durable consolidation bank
    const uint32_t v11c_magic = 0x38433156u; // "V1C8"
    append_bytes(out, &v11c_magic, sizeof(v11c_magic));
    for (const auto& b : banks_) {
        const uint32_t ndb = std::min<uint32_t>(b.durable_count, static_cast<uint32_t>(ContextBank::kMaxDurableTraces));
        append_bytes(out, &ndb, sizeof(ndb));
        if (ndb > 0u) append_bytes(out, b.durable_bank, ndb * sizeof(ContextBank::DurableTrace));
        append_bytes(out, b.asm_theta_reg, sizeof(b.asm_theta_reg));
        append_bytes(out, b.asm_m_endo, sizeof(b.asm_m_endo));
        append_bytes(out, b.asm_lp_base, sizeof(b.asm_lp_base));
        append_bytes(out, b.asm_resting, sizeof(b.asm_resting));
        append_bytes(out, b.asm_reg_init, sizeof(b.asm_reg_init));
    }
    // C09 V4SF v12 trailer ("V2C9"): persist bilinear operators, commutator J & refractory cooldowns (fail-closed!)
    const uint32_t v12c_magic = 0x39433256u; // "V2C9"
    append_bytes(out, &v12c_magic, sizeof(v12c_magic));
    for (const auto& b : banks_) {
        const uint32_t nbo = std::min<uint32_t>(b.bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
        append_bytes(out, &nbo, sizeof(nbo));
        if (nbo > 0u) append_bytes(out, b.bilin_ops, nbo * sizeof(ContextBank::BilinOpNode));
        append_bytes(out, &b.bilin_dirty, sizeof(b.bilin_dirty));
        append_bytes(out, b.comm_J, sizeof(b.comm_J));
        append_bytes(out, b.asm_wake_cooldown, sizeof(b.asm_wake_cooldown));
    }
    // C10 V4SF v16 trailer ("VC10" v2): persist live Stage-2 Meta-Phi, I88/I96 provenance & basis-gen,
    // and full-phase I91 stratified archive cursor (fail-closed!)
    const uint32_t v15c_magic = 0x30314356u; // "VC10"
    const uint32_t vc10_ver = 2u;
    append_bytes(out, &v15c_magic, sizeof(v15c_magic));
    append_bytes(out, &vc10_ver, sizeof(vc10_ver));
    for (const auto& b : banks_) {
        const uint32_t nmp = std::min<uint32_t>(b.meta_phi_count, static_cast<uint32_t>(ContextBank::kMaxMetaPhiOps));
        append_bytes(out, &nmp, sizeof(nmp));
        if (nmp > 0u) append_bytes(out, b.meta_phi_ops, nmp * sizeof(ContextBank::MetaPhiNode));
        append_bytes(out, &b.meta_phi_dirty, sizeof(b.meta_phi_dirty));
        append_bytes(out, &b.c09_retro_dirty, sizeof(b.c09_retro_dirty));
        append_bytes(out, &b.c10_geom_basis_gen, sizeof(b.c10_geom_basis_gen));
        append_bytes(out, &b.c09_blind_spot_score, sizeof(b.c09_blind_spot_score));
        append_bytes(out, &b.c09_blind_spot_active, sizeof(b.c09_blind_spot_active));
        append_bytes(out, &b.c10_bs_revisits, sizeof(b.c10_bs_revisits));
        append_bytes(out, &b.c10_bs_source_seq, sizeof(b.c10_bs_source_seq));
        append_bytes(out, &b.c10_bs_basis_gen, sizeof(b.c10_bs_basis_gen));
        append_bytes(out, b.c10_bs_u, sizeof(b.c10_bs_u));
        append_bytes(out, b.c10_bs_v, sizeof(b.c10_bs_v));
        append_bytes(out, b.c10_bs_cue_256, sizeof(b.c10_bs_cue_256));
        append_bytes(out, &b.c10_cf_hole_score, sizeof(b.c10_cf_hole_score));
        append_bytes(out, &b.c10_cf_hole_active, sizeof(b.c10_cf_hole_active));
        append_bytes(out, &b.c10_cf_revisits, sizeof(b.c10_cf_revisits));
        append_bytes(out, &b.c10_cf_source_seq, sizeof(b.c10_cf_source_seq));
        append_bytes(out, &b.c10_cf_basis_gen, sizeof(b.c10_cf_basis_gen));
        append_bytes(out, b.c10_cf_cue_256, sizeof(b.c10_cf_cue_256));
        append_bytes(out, b.c10_epist_q, sizeof(b.c10_epist_q));
        append_bytes(out, &b.c10_epist_surp_ema, sizeof(b.c10_epist_surp_ema));
        append_bytes(out, &b.c10_last_stance, sizeof(b.c10_last_stance));
        append_bytes(out, &b.c10_epist_updates, sizeof(b.c10_epist_updates));
        // PI Concern 1 + C10 (I91, B1): Persist c09_raw_obs (mod-256 FIFO contract preserved) &
        // stratified c09_retro_archive with FULL cursor (preserving % 20 diversity & % 32 recent-slot phases)!
        const uint32_t n_raw = static_cast<uint32_t>(std::min(b.c09_raw_obs.size(), ContextBank::kMaxObsTransitions));
        const uint64_t rcur = static_cast<uint64_t>(b.c09_raw_cursor % ContextBank::kMaxObsTransitions);
        append_bytes(out, &n_raw, sizeof(n_raw));
        append_bytes(out, &rcur, sizeof(rcur));
        if (n_raw > 0u) append_bytes(out, b.c09_raw_obs.data(), n_raw * sizeof(ContextBank::RawObsPair));
        const uint32_t n_ret = static_cast<uint32_t>(std::min(b.c09_retro_archive.size(), ContextBank::kMaxObsTransitions));
        const uint64_t tcur = static_cast<uint64_t>(b.c09_retro_cursor);
        append_bytes(out, &n_ret, sizeof(n_ret));
        append_bytes(out, &tcur, sizeof(tcur));
        if (n_ret > 0u) append_bytes(out, b.c09_retro_archive.data(), n_ret * sizeof(ContextBank::RawObsPair));
    }
    // C11 V4SF v17 trailer ("VC11" v2): persist live I104/B1/I118 ReflectiveBifurcNodes (incl. c_mx & depth/settled),
    // epistemic inadequacy provenance, physical-time SHY timestamp, and SimHash novelty ring (fail-closed!)
    const uint32_t vc11_magic = 0x31314356u; // "VC11"
    const uint32_t vc11_ver = 2u;
    append_bytes(out, &vc11_magic, sizeof(vc11_magic));
    append_bytes(out, &vc11_ver, sizeof(vc11_ver));
    append_bytes(out, &s.c11_depth2_bifurcations, sizeof(s.c11_depth2_bifurcations));
    append_bytes(out, &s.c11_productive_sweeps, sizeof(s.c11_productive_sweeps));
    append_bytes(out, s.c11_qmc_regime_hist, sizeof(s.c11_qmc_regime_hist));
    append_bytes(out, s.c11_elig_reason_counts, sizeof(s.c11_elig_reason_counts));
    for (const auto& b : banks_) {
        const uint32_t nrf = std::min<uint32_t>(b.c11_refl_count, static_cast<uint32_t>(ContextBank::kMaxReflNodes));
        append_bytes(out, &nrf, sizeof(nrf));
        if (nrf > 0u) append_bytes(out, b.c11_refl_nodes, nrf * sizeof(ContextBank::ReflectiveBifurcNode));
        append_bytes(out, &b.c11_refl_dirty, sizeof(b.c11_refl_dirty));
        append_bytes(out, &b.c11_refl_inadequacy_active, sizeof(b.c11_refl_inadequacy_active));
        append_bytes(out, &b.c11_refl_inad_score, sizeof(b.c11_refl_inad_score));
        append_bytes(out, &b.c11_refl_revisits, sizeof(b.c11_refl_revisits));
        append_bytes(out, &b.c11_refl_source_seq, sizeof(b.c11_refl_source_seq));
        append_bytes(out, &b.c11_refl_basis_gen, sizeof(b.c11_refl_basis_gen));
        append_bytes(out, b.c11_refl_query_256, sizeof(b.c11_refl_query_256));
        append_bytes(out, &b.c11_last_shy_ms, sizeof(b.c11_last_shy_ms));
        append_bytes(out, &b.c11_seen_sig_count, sizeof(b.c11_seen_sig_count));
        append_bytes(out, &b.c11_seen_sig_cursor, sizeof(b.c11_seen_sig_cursor));
        if (b.c11_seen_sig_count > 0u) {
            const uint32_t ns = std::min<uint32_t>(b.c11_seen_sig_count, static_cast<uint32_t>(ContextBank::kMaxSeenSigs));
            append_bytes(out, b.c11_seen_sigs, ns * sizeof(uint64_t));
        }
    }
    // C07/C08 trailer ("V7RI") persisting ReflectiveInterestField (V4RI v3) per bank
    if (cfg_.c07_recon_law != ReconLaw::OFF) {
        const uint32_t v7_magic = 0x49523756u; // "V7RI"
        append_bytes(out, &v7_magic, sizeof(v7_magic));
        for (const auto& b : banks_) {
            std::vector<uint8_t> rblob;
            b.recon.serialize(rblob);
            const uint32_t rlen = static_cast<uint32_t>(rblob.size());
            append_bytes(out, &rlen, sizeof(rlen));
            if (rlen > 0u) append_bytes(out, rblob.data(), rlen);
        }
    }
    // C12 optional trailer ("VC12" v3; v1/v2 backward-compatible): persists full developmental state
    // including c12_analogy_bridges, c12_slot_fatigue, c12_last_wlc_ms, c12_last_fatigue_ms & c12_endo_ready!
    if (cfg_.c12_self_transform) {
        const uint32_t vc12_magic = 0x32314356u; // "VC12"
        const uint32_t vc12_ver = 3u;
        append_bytes(out, &vc12_magic, sizeof(vc12_magic));
        append_bytes(out, &vc12_ver, sizeof(vc12_ver));
        append_bytes(out, &s.c12_catalytic_transfers, sizeof(s.c12_catalytic_transfers));
        append_bytes(out, &s.c12_sloop_reopens, sizeof(s.c12_sloop_reopens));
        append_bytes(out, &s.c12_sloop_unlocks, sizeof(s.c12_sloop_unlocks));
        append_bytes(out, &s.c12_regime2_inad_triggers, sizeof(s.c12_regime2_inad_triggers));
        append_bytes(out, &s.c12_analogy_bridges, sizeof(s.c12_analogy_bridges));
        for (const auto& b : banks_) {
            append_bytes(out, b.c12_refl_has_csep256, sizeof(b.c12_refl_has_csep256));
            for (size_t rn = 0; rn < ContextBank::kMaxReflNodes; ++rn) {
                if (b.c12_refl_has_csep256[rn]) {
                    append_bytes(out, b.c12_refl_c_sep_256[rn], sizeof(b.c12_refl_c_sep_256[rn]));
                }
            }
            append_bytes(out, &b.c12_sloop_reopens, sizeof(b.c12_sloop_reopens));
            append_bytes(out, &b.c12_subspace_drift_acc, sizeof(b.c12_subspace_drift_acc));
            append_bytes(out, &b.c12_sloop_active, sizeof(b.c12_sloop_active));
            append_bytes(out, &b.c12_last_novel_ms, sizeof(b.c12_last_novel_ms));
            append_bytes(out, &b.c12_last_wlc_ms, sizeof(b.c12_last_wlc_ms));
            append_bytes(out, &b.c12_last_fatigue_ms, sizeof(b.c12_last_fatigue_ms));
            append_bytes(out, &b.c12_endo_ready, sizeof(b.c12_endo_ready));
            append_bytes(out, b.c12_slot_fatigue, sizeof(b.c12_slot_fatigue));
            const uint32_t nzp = static_cast<uint32_t>(std::min(b.c12_raw_z_prev_256.size(), ContextBank::kMaxObsTransitions));
            append_bytes(out, &nzp, sizeof(nzp));
            if (nzp > 0u) append_bytes(out, b.c12_raw_z_prev_256.data(), nzp * sizeof(std::array<float, V4_DIM>));
        }
    }
}

bool SignificanceField::deserialize(const uint8_t* data, size_t len) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (!data || len < 16u) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!read_pod(data, len, off, magic) || !read_pod(data, len, off, ver)) return false;
    const bool is_v16_migration = (magic == kV4SFMagic && ver == kV4SFPrevVer && cfg_.c11_allow_v16_migration);
    if (magic != kV4SFMagic || (ver != kV4SFVersion && !is_v16_migration)) return false;

    uint64_t sham_rng = 0, last_sw = 0;
    SignificanceStats st{};
    uint32_t n_banks = 0;
    if (!read_pod(data, len, off, sham_rng)) return false;
    if (!read_pod(data, len, off, last_sw)) return false;
    if (is_v16_migration) {
        constexpr size_t kV16StatsBytes = offsetof(SignificanceStats, c11_refl_bifurcations);
        if (off + kV16StatsBytes > len) return false;
        std::memcpy(static_cast<void*>(&st), data + off, kV16StatsBytes);
        off += kV16StatsBytes;
        st.c11_migrated_from_v16 = 1u;
    } else {
        constexpr size_t kV17CoreStatsBytes = offsetof(SignificanceStats, c11_depth2_bifurcations);
        if (off + kV17CoreStatsBytes > len) return false;
        std::memcpy(static_cast<void*>(&st), data + off, kV17CoreStatsBytes);
        off += kV17CoreStatsBytes;
    }
    if (!read_pod(data, len, off, n_banks) || n_banks > kMaxBanks) return false;

    std::vector<ContextBank> loaded;
    loaded.reserve(n_banks);
    for (uint32_t bi = 0; bi < n_banks; ++bi) {
        ContextBank b{};
        uint64_t cur = 0, dcur = 0;
        uint32_t nc = 0, ndc = 0, ncon = 0, ncau = 0;
        if (!read_pod(data, len, off, b.scope_bucket)) return false;
        if (!read_pod(data, len, off, b.time_domain_id)) return false;
        if (!read_pod(data, len, off, b.mu_count)) return false;
        if (!read_pod(data, len, off, b.obs_writes)) return false;
        if (!read_pod(data, len, off, b.max_public_release_seq)) return false;
        const size_t mat_bytes = sizeof(b.mu256) + sizeof(b.W_fwd) + sizeof(b.W_rev) +
                                 sizeof(b.W_endo_256) + sizeof(b.L_up) +
                                 sizeof(b.theta_meta) + sizeof(b.theta_plast) +
                                 sizeof(b.ema_meta_err) + sizeof(b.ema_ig_mean) +
                                 sizeof(b.ema_ig_var) + sizeof(b.ig_obs_count) +
                                 sizeof(b.last_eta_scale) +
                                 sizeof(b.last_hab_scale) + sizeof(b.last_meta_w);
        if (off + mat_bytes > len) return false;
        std::memcpy(b.mu256, data + off, sizeof(b.mu256)); off += sizeof(b.mu256);
        std::memcpy(b.W_fwd, data + off, sizeof(b.W_fwd)); off += sizeof(b.W_fwd);
        std::memcpy(b.W_rev, data + off, sizeof(b.W_rev)); off += sizeof(b.W_rev);
        std::memcpy(b.W_endo_256, data + off, sizeof(b.W_endo_256)); off += sizeof(b.W_endo_256);
        std::memcpy(b.L_up, data + off, sizeof(b.L_up)); off += sizeof(b.L_up);
        std::memcpy(b.theta_meta, data + off, sizeof(b.theta_meta)); off += sizeof(b.theta_meta);
        std::memcpy(b.theta_plast, data + off, sizeof(b.theta_plast)); off += sizeof(b.theta_plast);
        std::memcpy(&b.ema_meta_err, data + off, sizeof(b.ema_meta_err)); off += sizeof(b.ema_meta_err);
        std::memcpy(&b.ema_ig_mean, data + off, sizeof(b.ema_ig_mean)); off += sizeof(b.ema_ig_mean);
        std::memcpy(&b.ema_ig_var, data + off, sizeof(b.ema_ig_var)); off += sizeof(b.ema_ig_var);
        std::memcpy(&b.ig_obs_count, data + off, sizeof(b.ig_obs_count)); off += sizeof(b.ig_obs_count);
        std::memcpy(&b.last_eta_scale, data + off, sizeof(b.last_eta_scale)); off += sizeof(b.last_eta_scale);
        std::memcpy(&b.last_hab_scale, data + off, sizeof(b.last_hab_scale)); off += sizeof(b.last_hab_scale);
        std::memcpy(b.last_meta_w, data + off, sizeof(b.last_meta_w)); off += sizeof(b.last_meta_w);
        if (!read_pod(data, len, off, cur)) return false;
        if (!read_pod(data, len, off, dcur)) return false;
        if (!read_pod(data, len, off, nc) || nc > kHotCues) return false;
        if (off + nc * sizeof(DormantCue) > len) return false;
        b.cues.resize(nc);
        if (nc > 0u) { std::memcpy(b.cues.data(), data + off, nc * sizeof(DormantCue)); off += nc * sizeof(DormantCue); }
        b.cue_cursor = static_cast<size_t>(cur % kHotCues);
        if (!read_pod(data, len, off, ndc) || ndc > kDeepCues) return false;
        if (off + ndc * sizeof(DormantCue) > len) return false;
        b.deep_cues.resize(ndc);
        if (ndc > 0u) { std::memcpy(b.deep_cues.data(), data + off, ndc * sizeof(DormantCue)); off += ndc * sizeof(DormantCue); }
        b.deep_scan_cursor = ndc > 0u ? static_cast<size_t>(dcur % ndc) : 0u;
        if (!read_pod(data, len, off, ncon) || ncon > kMaxConcerns) return false;
        if (off + ncon * sizeof(ConcernSlot) > len) return false;
        b.concerns.resize(ncon);
        if (ncon > 0u) { std::memcpy(b.concerns.data(), data + off, ncon * sizeof(ConcernSlot)); off += ncon * sizeof(ConcernSlot); }
        if (!read_pod(data, len, off, ncau) || ncau > kMaxCauses) return false;
        if (off + ncau * sizeof(LatentCauseSlot) > len) return false;
        b.causes.resize(ncau);
        if (ncau > 0u) { std::memcpy(b.causes.data(), data + off, ncau * sizeof(LatentCauseSlot)); off += ncau * sizeof(LatentCauseSlot); }
        // C06 V4SF v6 (PI B2): Restore assemblies, wider field, couplings, refractory & pending epist credit!
        const size_t disp_bytes = sizeof(b.M_wide) + sizeof(b.C_couple) + sizeof(b.last_wide_decay_ms) +
                                  sizeof(b.last_expr_ms) + sizeof(b.last_epist_cond) +
                                  sizeof(b.last_epist_gates) + sizeof(b.has_last_epist);
        if (off + disp_bytes > len) return false;
        std::memcpy(b.M_wide, data + off, sizeof(b.M_wide)); off += sizeof(b.M_wide);
        std::memcpy(b.C_couple, data + off, sizeof(b.C_couple)); off += sizeof(b.C_couple);
        std::memcpy(&b.last_wide_decay_ms, data + off, sizeof(b.last_wide_decay_ms)); off += sizeof(b.last_wide_decay_ms);
        std::memcpy(&b.last_expr_ms, data + off, sizeof(b.last_expr_ms)); off += sizeof(b.last_expr_ms);
        std::memcpy(b.last_epist_cond, data + off, sizeof(b.last_epist_cond)); off += sizeof(b.last_epist_cond);
        std::memcpy(b.last_epist_gates, data + off, sizeof(b.last_epist_gates)); off += sizeof(b.last_epist_gates);
        std::memcpy(&b.has_last_epist, data + off, sizeof(b.has_last_epist)); off += sizeof(b.has_last_epist);
        uint32_t nasm = 0u;
        if (!read_pod(data, len, off, nasm) || nasm > kSigMaxAssemblies) return false;
        if (off + nasm * sizeof(AssemblySlot) > len) return false;
        b.assemblies.resize(nasm);
        if (nasm > 0u) { std::memcpy(b.assemblies.data(), data + off, nasm * sizeof(AssemblySlot)); off += nasm * sizeof(AssemblySlot); }
        loaded.push_back(std::move(b));
    }

    // Optional Wave 5 backward-compatible trailer ("V5EP") for theta_epist[3x4]
    if (off + sizeof(uint32_t) <= len) {
        uint32_t v5_magic = 0;
        std::memcpy(&v5_magic, data + off, sizeof(uint32_t));
        if (v5_magic == 0x50453556u) {
            off += sizeof(uint32_t);
            const size_t ep_bytes = loaded.size() * sizeof(ContextBank::theta_epist);
            if (off + ep_bytes > len) return false;
            for (auto& b : loaded) {
                std::memcpy(b.theta_epist, data + off, sizeof(b.theta_epist));
                off += sizeof(b.theta_epist);
            }
        }
    }
    // Required V4SF v7 trailer ("V7C7"): restore full C07 bank state with strict bounds & non-circularity check
    uint32_t v7c_magic = 0u;
    if (!read_pod(data, len, off, v7c_magic) || v7c_magic != 0x37433756u) return false;
    for (auto& b : loaded) {
        const size_t ph_bytes = sizeof(b.last_coll_mod_ms) + sizeof(b.asm_phase) + sizeof(b.asm_omega) +
                                sizeof(b.asm_fatigue) + sizeof(b.asm_ids) + sizeof(b.next_asm_id) +
                                sizeof(b.asm_slot_init) + sizeof(b.asm_phase_init);
        if (off + ph_bytes > len) return false;
        std::memcpy(&b.last_coll_mod_ms, data + off, sizeof(b.last_coll_mod_ms)); off += sizeof(b.last_coll_mod_ms);
        std::memcpy(b.asm_phase, data + off, sizeof(b.asm_phase)); off += sizeof(b.asm_phase);
        std::memcpy(b.asm_omega, data + off, sizeof(b.asm_omega)); off += sizeof(b.asm_omega);
        std::memcpy(b.asm_fatigue, data + off, sizeof(b.asm_fatigue)); off += sizeof(b.asm_fatigue);
        std::memcpy(b.asm_ids, data + off, sizeof(b.asm_ids)); off += sizeof(b.asm_ids);
        std::memcpy(&b.next_asm_id, data + off, sizeof(b.next_asm_id)); off += sizeof(b.next_asm_id);
        std::memcpy(b.asm_slot_init, data + off, sizeof(b.asm_slot_init)); off += sizeof(b.asm_slot_init);
        std::memcpy(&b.asm_phase_init, data + off, sizeof(b.asm_phase_init)); off += sizeof(b.asm_phase_init);
        if (b.next_asm_id == 0ULL) return false;
        uint32_t nr = 0u;
        if (!read_pod(data, len, off, nr) || nr > ContextBank::kSigMaxRelNodes) return false;
        const size_t rbytes = nr * sizeof(ContextBank::RelChangeNode);
        if (off + rbytes > len) return false;
        if (nr > 0u) {
            std::memcpy(b.rel_nodes, data + off, rbytes);
            off += rbytes;
        }
        b.rel_node_count = nr;
        for (uint32_t r = 0; r < nr; ++r) {
            // Fail closed if any serialized relational node claims to be observed or references OOB/stale endpoint
            const auto& rn = b.rel_nodes[r];
            if (rn.is_observed != 0u) return false;
            if (rn.active) {
                if (rn.src_a >= b.assemblies.size() || rn.src_b >= b.assemblies.size()) return false;
                if (rn.src_id_a == 0ULL || rn.src_id_b == 0ULL) return false;
                if (rn.src_id_a != b.asm_ids[rn.src_a] || rn.src_id_b != b.asm_ids[rn.src_b]) return false;
            }
        }
    }
    // Required V4SF v8 trailer ("V8C8"): restore C08 temporal operators, subspaces & traces fail-closed!
    uint32_t v8c_magic = 0u;
    if (!read_pod(data, len, off, v8c_magic) || v8c_magic != 0x38433856u) return false;
    for (auto& b : loaded) {
        uint32_t ntr = 0u; uint64_t tcur = 0ULL;
        if (!read_pod(data, len, off, ntr) || ntr > ContextBank::kMaxObsTransitions) return false;
        if (!read_pod(data, len, off, tcur)) return false;
        if (off + ntr * sizeof(ContextBank::ObsTransition) > len) return false;
        b.obs_transitions.resize(ntr);
        if (ntr > 0u) {
            std::memcpy(b.obs_transitions.data(), data + off, ntr * sizeof(ContextBank::ObsTransition));
            off += ntr * sizeof(ContextBank::ObsTransition);
        }
        for (const auto& ot : b.obs_transitions) if (ot.is_observed != 1u) return false;
        b.obs_trans_cursor = static_cast<size_t>(tcur % ContextBank::kMaxObsTransitions);
        uint32_t nop = 0u;
        if (!read_pod(data, len, off, nop) || nop > ContextBank::kMaxOpNodes) return false;
        if (off + nop * sizeof(ContextBank::OpNode) > len) return false;
        if (nop > 0u) {
            std::memcpy(b.op_nodes, data + off, nop * sizeof(ContextBank::OpNode));
            off += nop * sizeof(ContextBank::OpNode);
        }
        b.op_node_count = nop;
        for (uint32_t m = 0; m < nop; ++m) if (b.op_nodes[m].is_observed != 0u) return false;
        if (!read_pod(data, len, off, b.next_op_id) || b.next_op_id == 0ULL) return false;
        if (!read_pod(data, len, off, b.op_dirty)) return false;
        if (!read_pod(data, len, off, b.op_quiet)) return false;
        if (!read_pod(data, len, off, b.last_real_obs_ms)) return false;
        if (!read_pod(data, len, off, b.sensory_drive_ema)) return false;
        if (off + sizeof(b.asm_subspaces) > len) return false;
        std::memcpy(b.asm_subspaces, data + off, sizeof(b.asm_subspaces));
        off += sizeof(b.asm_subspaces);
        uint32_t nrt = 0u;
        if (!read_pod(data, len, off, nrt) || nrt > ContextBank::kMaxRemoteTraces) return false;
        if (off + nrt * sizeof(RemoteAwakenTrace) > len) return false;
        if (nrt > 0u) {
            std::memcpy(b.remote_traces, data + off, nrt * sizeof(RemoteAwakenTrace));
            off += nrt * sizeof(RemoteAwakenTrace);
        }
        b.remote_trace_count = nrt;
    }
    // Required V4SF v9 trailer ("V9C8"): restore 4D reciprocal modulation, WLC fatigue & SynthPool fail-closed!
    uint32_t v9c_magic = 0u;
    if (!read_pod(data, len, off, v9c_magic) || v9c_magic != 0x38433956u) return false;
    for (auto& b : loaded) {
        const size_t mod_bytes = sizeof(b.m_endo) + sizeof(b.w_reg) + sizeof(b.op_fatigue) +
                                 sizeof(b.asm_wlc_fatigue) + sizeof(b.wlc_tick);
        if (off + mod_bytes > len) return false;
        std::memcpy(b.m_endo, data + off, sizeof(b.m_endo)); off += sizeof(b.m_endo);
        std::memcpy(b.w_reg, data + off, sizeof(b.w_reg)); off += sizeof(b.w_reg);
        std::memcpy(b.op_fatigue, data + off, sizeof(b.op_fatigue)); off += sizeof(b.op_fatigue);
        std::memcpy(b.asm_wlc_fatigue, data + off, sizeof(b.asm_wlc_fatigue)); off += sizeof(b.asm_wlc_fatigue);
        std::memcpy(&b.wlc_tick, data + off, sizeof(b.wlc_tick)); off += sizeof(b.wlc_tick);
        for (float v : b.m_endo)          if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
        for (float v : b.w_reg)           if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
        for (float v : b.op_fatigue)      if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
        for (float v : b.asm_wlc_fatigue) if (!std::isfinite(v) || v < 0.0f || v > 1.0f) return false;
        uint32_t nsy = 0u;
        if (!read_pod(data, len, off, nsy) || nsy > ContextBank::kMaxSynthNodes) return false;
        if (!read_pod(data, len, off, b.synth_cursor)) return false;
        if (off + nsy * sizeof(ContextBank::SynthNode) > len) return false;
        if (nsy > 0u) {
            std::memcpy(b.synth_pool, data + off, nsy * sizeof(ContextBank::SynthNode));
            off += nsy * sizeof(ContextBank::SynthNode);
        }
        b.synth_count = nsy;
        for (uint32_t si = 0; si < nsy; ++si) {
            if (b.synth_pool[si].is_observed != 0u) return false;
            for (uint32_t d = 0; d < kCDim; ++d) {
                if (!std::isfinite(b.synth_pool[si].z[d])) return false;
            }
        }
        if (off + sizeof(b.seen_pair_hashes) > len) return false;
        std::memcpy(b.seen_pair_hashes, data + off, sizeof(b.seen_pair_hashes));
        off += sizeof(b.seen_pair_hashes);
        if (!read_pod(data, len, off, b.seen_hash_cursor)) return false;
    }
    // Required V4SF v10 trailer ("V0C8"): restore plastic theta_reg, lp_baseline & mitosis_axes fail-closed!
    uint32_t v10c_magic = 0u;
    if (!read_pod(data, len, off, v10c_magic) || v10c_magic != 0x38433056u) return false;
    for (auto& b : loaded) {
        if (off + sizeof(b.theta_reg) + sizeof(b.lp_baseline) > len) return false;
        std::memcpy(b.theta_reg, data + off, sizeof(b.theta_reg)); off += sizeof(b.theta_reg);
        std::memcpy(&b.lp_baseline, data + off, sizeof(b.lp_baseline)); off += sizeof(b.lp_baseline);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                if (!std::isfinite(b.theta_reg[r][c]) || b.theta_reg[r][c] < -3.01f || b.theta_reg[r][c] > 3.01f) return false;
        if (!std::isfinite(b.lp_baseline) || b.lp_baseline < 0.0f || b.lp_baseline > 1.0f) return false;
        uint32_t nma = 0u;
        if (!read_pod(data, len, off, nma) || nma > ContextBank::kMaxMitosisAxes) return false;
        if (off + nma * kCDim * sizeof(float) > len) return false;
        if (nma > 0u) {
            std::memcpy(b.mitosis_axes, data + off, nma * kCDim * sizeof(float));
            off += nma * kCDim * sizeof(float);
            for (uint32_t ai = 0; ai < nma; ++ai)
                for (uint32_t d = 0; d < kCDim; ++d)
                    if (!std::isfinite(b.mitosis_axes[ai][d])) return false;
        }
        b.mitosis_count = nma;
    }
    // Required V4SF v11 trailer ("V1C8"): restore per-region metaregulation & sparse durable consolidation bank fail-closed!
    uint32_t v11c_magic = 0u;
    if (!read_pod(data, len, off, v11c_magic) || v11c_magic != 0x38433156u) return false;
    for (auto& b : loaded) {
        uint32_t ndb = 0u;
        if (!read_pod(data, len, off, ndb) || ndb > ContextBank::kMaxDurableTraces) return false;
        if (off + ndb * sizeof(ContextBank::DurableTrace) > len) return false;
        if (ndb > 0u) {
            std::memcpy(b.durable_bank, data + off, ndb * sizeof(ContextBank::DurableTrace));
            off += ndb * sizeof(ContextBank::DurableTrace);
            for (uint32_t si = 0; si < ndb; ++si) {
                const auto& dt = b.durable_bank[si];
                if (dt.is_observed != 0u) return false;
                if (dt.active > 1u || dt.gen_depth < 1u || dt.gen_depth > 3u) return false;
                if (!std::isfinite(dt.strength) || dt.strength < 0.0f || dt.strength > 10.01f) return false;
                for (uint32_t d = 0; d < kCDim; ++d)
                    if (!std::isfinite(dt.key[d]) || !std::isfinite(dt.val[d])) return false;
            }
        }
        b.durable_count = ndb;
        const size_t reg_bytes = sizeof(b.asm_theta_reg) + sizeof(b.asm_m_endo) +
                                 sizeof(b.asm_lp_base) + sizeof(b.asm_resting) + sizeof(b.asm_reg_init);
        if (off + reg_bytes > len) return false;
        std::memcpy(b.asm_theta_reg, data + off, sizeof(b.asm_theta_reg)); off += sizeof(b.asm_theta_reg);
        std::memcpy(b.asm_m_endo, data + off, sizeof(b.asm_m_endo)); off += sizeof(b.asm_m_endo);
        std::memcpy(b.asm_lp_base, data + off, sizeof(b.asm_lp_base)); off += sizeof(b.asm_lp_base);
        std::memcpy(b.asm_resting, data + off, sizeof(b.asm_resting)); off += sizeof(b.asm_resting);
        std::memcpy(b.asm_reg_init, data + off, sizeof(b.asm_reg_init)); off += sizeof(b.asm_reg_init);
        for (size_t k = 0; k < kSigMaxAssemblies; ++k) {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c)
                    if (!std::isfinite(b.asm_theta_reg[k][r][c]) || b.asm_theta_reg[k][r][c] < -3.01f || b.asm_theta_reg[k][r][c] > 3.01f) return false;
            for (int c = 0; c < 4; ++c)
                if (!std::isfinite(b.asm_m_endo[k][c]) || b.asm_m_endo[k][c] < 0.0f || b.asm_m_endo[k][c] > 1.0f) return false;
            if (!std::isfinite(b.asm_lp_base[k]) || b.asm_lp_base[k] < 0.0f || b.asm_lp_base[k] > 1.0f) return false;
            if (b.asm_resting[k] > 1u || b.asm_reg_init[k] > 1u) return false;
        }
    }
    // Required V4SF v12 trailer ("V2C9"): restore bilinear operators, commutator J & wake cooldowns fail-closed!
    uint32_t v12c_magic = 0u;
    if (!read_pod(data, len, off, v12c_magic) || v12c_magic != 0x39433256u) return false;
    for (auto& b : loaded) {
        uint32_t nbo = 0u;
        if (!read_pod(data, len, off, nbo) || nbo > ContextBank::kMaxBilinOps) return false;
        if (off + nbo * sizeof(ContextBank::BilinOpNode) > len) return false;
        if (nbo > 0u) {
            std::memcpy(b.bilin_ops, data + off, nbo * sizeof(ContextBank::BilinOpNode));
            off += nbo * sizeof(ContextBank::BilinOpNode);
            for (uint32_t m = 0; m < nbo; ++m) {
                const auto& bo = b.bilin_ops[m];
                if (bo.is_observed != 0u) return false;
                if (bo.active > 1u || bo.proposed_recon > 1u) return false;
                if (!std::isfinite(bo.sigma) || bo.sigma < 0.0f || bo.sigma > 10.0f) return false;
                if (!std::isfinite(bo.mp_ratio) || bo.mp_ratio < 0.0f || bo.mp_ratio > 1000.0f) return false;
                if (!std::isfinite(bo.phi_w) || bo.phi_w < -2.01f || bo.phi_w > 2.01f) return false;
                for (uint32_t d = 0; d < kCDim; ++d)
                    if (!std::isfinite(bo.v_dom[d]) || !std::isfinite(bo.u_eff[d])) return false;
                for (uint32_t d = 0; d < V4_DIM; ++d)
                    if (!std::isfinite(bo.u_eff_256[d])) return false;
            }
        }
        b.bilin_op_count = nbo;
        if (!read_pod(data, len, off, b.bilin_dirty) || b.bilin_dirty > 1u) return false;
        if (off + sizeof(b.comm_J) + sizeof(b.asm_wake_cooldown) > len) return false;
        std::memcpy(b.comm_J, data + off, sizeof(b.comm_J)); off += sizeof(b.comm_J);
        std::memcpy(b.asm_wake_cooldown, data + off, sizeof(b.asm_wake_cooldown)); off += sizeof(b.asm_wake_cooldown);
        for (float jv : b.comm_J)
            if (!std::isfinite(jv) || jv < -1.01f || jv > 1.01f) return false;
    }
    // Required V4SF v16 trailer ("VC10" v2): restore live Stage-2 Meta-Phi, I88/I96 provenance & full-phase I91 archive fail-closed!
    uint32_t v15c_magic = 0u, vc10_ver = 0u;
    if (!read_pod(data, len, off, v15c_magic) || v15c_magic != 0x30314356u) return false;
    if (!read_pod(data, len, off, vc10_ver) || vc10_ver != 2u) return false;
    for (auto& b : loaded) {
        uint32_t nmp = 0u;
        if (!read_pod(data, len, off, nmp) || nmp > ContextBank::kMaxMetaPhiOps) return false;
        if (off + nmp * sizeof(ContextBank::MetaPhiNode) > len) return false;
        if (nmp > 0u) {
            std::memcpy(b.meta_phi_ops, data + off, nmp * sizeof(ContextBank::MetaPhiNode));
            off += nmp * sizeof(ContextBank::MetaPhiNode);
            for (uint32_t m = 0; m < nmp; ++m) {
                const auto& mo = b.meta_phi_ops[m];
                if (mo.is_observed != 0u) return false;
                if (mo.active > 1u) return false;
                if (!std::isfinite(mo.sigma) || mo.sigma < 0.0f || mo.sigma > 10.0f) return false;
                if (!std::isfinite(mo.mp_ratio) || mo.mp_ratio < 0.0f || mo.mp_ratio > 1000.0f) return false;
                if (!std::isfinite(mo.trans_loss) || mo.trans_loss < 0.0f || mo.trans_loss > 10.01f) return false;
                for (float qv : mo.Q_form) if (!std::isfinite(qv) || qv < -5.01f || qv > 5.01f) return false;
                for (uint32_t d = 0; d < kCDim; ++d) if (!std::isfinite(mo.u_meta[d])) return false;
                for (uint32_t d = 0; d < V4_DIM; ++d) if (!std::isfinite(mo.u_meta_256[d])) return false;
            }
        }
        b.meta_phi_count = nmp;
        if (!read_pod(data, len, off, b.meta_phi_dirty) || b.meta_phi_dirty > 1u) return false;
        if (!read_pod(data, len, off, b.c09_retro_dirty) || b.c09_retro_dirty > 1u) return false;
        if (!read_pod(data, len, off, b.c10_geom_basis_gen)) return false;
        if (!read_pod(data, len, off, b.c09_blind_spot_score) || !std::isfinite(b.c09_blind_spot_score) || b.c09_blind_spot_score < 0.0f) return false;
        if (!read_pod(data, len, off, b.c09_blind_spot_active) || b.c09_blind_spot_active > 1u) return false;
        if (!read_pod(data, len, off, b.c10_bs_revisits)) return false;
        if (!read_pod(data, len, off, b.c10_bs_source_seq)) return false;
        if (!read_pod(data, len, off, b.c10_bs_basis_gen)) return false;
        if (b.c09_blind_spot_active == 1u) {
            if (b.scope_bucket != 1u || b.c10_bs_source_seq == 0ULL ||
                b.c10_bs_source_seq > b.max_public_release_seq ||
                b.c10_bs_basis_gen > b.c10_geom_basis_gen) return false;
        }
        if (off + sizeof(b.c10_bs_u) + sizeof(b.c10_bs_v) + sizeof(b.c10_bs_cue_256) > len) return false;
        std::memcpy(b.c10_bs_u, data + off, sizeof(b.c10_bs_u)); off += sizeof(b.c10_bs_u);
        std::memcpy(b.c10_bs_v, data + off, sizeof(b.c10_bs_v)); off += sizeof(b.c10_bs_v);
        std::memcpy(b.c10_bs_cue_256, data + off, sizeof(b.c10_bs_cue_256)); off += sizeof(b.c10_bs_cue_256);
        for (float v : b.c10_bs_u) if (!std::isfinite(v)) return false;
        for (float v : b.c10_bs_v) if (!std::isfinite(v)) return false;
        for (float v : b.c10_bs_cue_256) if (!std::isfinite(v)) return false;
        if (!read_pod(data, len, off, b.c10_cf_hole_score) || !std::isfinite(b.c10_cf_hole_score) || b.c10_cf_hole_score < 0.0f || b.c10_cf_hole_score > 1.01f) return false;
        if (!read_pod(data, len, off, b.c10_cf_hole_active) || b.c10_cf_hole_active > 1u) return false;
        if (!read_pod(data, len, off, b.c10_cf_revisits)) return false;
        if (!read_pod(data, len, off, b.c10_cf_source_seq)) return false;
        if (!read_pod(data, len, off, b.c10_cf_basis_gen)) return false;
        if (b.c10_cf_hole_active == 1u) {
            if (b.scope_bucket != 1u || b.c10_cf_source_seq == 0ULL ||
                b.c10_cf_source_seq > b.max_public_release_seq ||
                b.c10_cf_basis_gen > b.c10_geom_basis_gen) return false;
        }
        if (off + sizeof(b.c10_cf_cue_256) > len) return false;
        std::memcpy(b.c10_cf_cue_256, data + off, sizeof(b.c10_cf_cue_256)); off += sizeof(b.c10_cf_cue_256);
        for (float v : b.c10_cf_cue_256) if (!std::isfinite(v)) return false;
        if (off + sizeof(b.c10_epist_q) > len) return false;
        std::memcpy(b.c10_epist_q, data + off, sizeof(b.c10_epist_q)); off += sizeof(b.c10_epist_q);
        for (float v : b.c10_epist_q) if (!std::isfinite(v) || v < -2.01f || v > 2.01f) return false;
        if (!read_pod(data, len, off, b.c10_epist_surp_ema) || !std::isfinite(b.c10_epist_surp_ema) ||
            b.c10_epist_surp_ema < 0.0f || b.c10_epist_surp_ema > 2.01f) return false;
        if (!read_pod(data, len, off, b.c10_last_stance) || (b.c10_last_stance > 2u && b.c10_last_stance != 255u)) return false;
        if (!read_pod(data, len, off, b.c10_epist_updates)) return false;
        // PI Concern 1 + C10 (I91, B1): Fail-closed restore of c09_raw_obs (mod-256 FIFO) & c09_retro_archive (full cursor phase)
        auto read_raw_vec = [&](std::vector<ContextBank::RawObsPair>& dst, size_t& dst_cur, bool wrap_mod_max) -> bool {
            uint32_t cnt = 0u;
            uint64_t cur = 0ULL;
            if (!read_pod(data, len, off, cnt) || cnt > ContextBank::kMaxObsTransitions) return false;
            if (!read_pod(data, len, off, cur)) return false;
            if (!wrap_mod_max && cnt < ContextBank::kMaxObsTransitions && cur != 0ULL) return false;
            if (off + static_cast<size_t>(cnt) * sizeof(ContextBank::RawObsPair) > len) return false;
            dst.resize(cnt);
            if (cnt > 0u) {
                std::memcpy(dst.data(), data + off, static_cast<size_t>(cnt) * sizeof(ContextBank::RawObsPair));
                off += static_cast<size_t>(cnt) * sizeof(ContextBank::RawObsPair);
                for (const auto& ro : dst) {
                    if (ro.is_observed != 1u) return false;
                    if (!std::isfinite(ro.leverage) || ro.leverage < 0.0f) return false;
                    for (uint32_t d = 0; d < kCDim; ++d)
                        if (!std::isfinite(ro.x_prev[d]) || !std::isfinite(ro.delta[d])) return false;
                    for (uint32_t d = 0; d < V4_DIM; ++d)
                        if (!std::isfinite(ro.z_delta_256[d])) return false;
                }
            }
            dst_cur = wrap_mod_max
                ? static_cast<size_t>(cur % ContextBank::kMaxObsTransitions)
                : static_cast<size_t>(cur);
            return true;
        };
        if (!read_raw_vec(b.c09_raw_obs, b.c09_raw_cursor, true)) return false;
        if (!read_raw_vec(b.c09_retro_archive, b.c09_retro_cursor, false)) return false;
    }
    // Required V4SF v17 trailer ("VC11" v2) unless explicitly migrating from V4SF v16!
    if (!is_v16_migration) {
        uint32_t vc11_magic = 0u, vc11_ver = 0u;
        if (!read_pod(data, len, off, vc11_magic) || vc11_magic != 0x31314356u) return false;
        if (!read_pod(data, len, off, vc11_ver) || vc11_ver != 2u) return false;
        if (!read_pod(data, len, off, st.c11_depth2_bifurcations)) return false;
        if (!read_pod(data, len, off, st.c11_productive_sweeps)) return false;
        if (off + sizeof(st.c11_qmc_regime_hist) + sizeof(st.c11_elig_reason_counts) > len) return false;
        std::memcpy(st.c11_qmc_regime_hist, data + off, sizeof(st.c11_qmc_regime_hist));
        off += sizeof(st.c11_qmc_regime_hist);
        std::memcpy(st.c11_elig_reason_counts, data + off, sizeof(st.c11_elig_reason_counts));
        off += sizeof(st.c11_elig_reason_counts);
        for (auto& b : loaded) {
            uint32_t nrf = 0u;
            if (!read_pod(data, len, off, nrf) || nrf > ContextBank::kMaxReflNodes) return false;
            if (off + nrf * sizeof(ContextBank::ReflectiveBifurcNode) > len) return false;
            if (nrf > 0u) {
                std::memcpy(b.c11_refl_nodes, data + off, nrf * sizeof(ContextBank::ReflectiveBifurcNode));
                off += nrf * sizeof(ContextBank::ReflectiveBifurcNode);
                for (uint32_t r = 0; r < nrf; ++r) {
                    const auto& rf = b.c11_refl_nodes[r];
                    if (rf.is_observed != 0u || rf.active > 1u || rf.regime > 2u ||
                        rf.depth == 0u || rf.depth > 2u || rf.settled > 1u || rf.parent_side > 1u) return false;
                    if (!std::isfinite(rf.sigma_a) || !std::isfinite(rf.sigma_b) ||
                        !std::isfinite(rf.c_mean) || !std::isfinite(rf.c_std) || rf.c_std <= 0.0f ||
                        !std::isfinite(rf.t_oof) || !std::isfinite(rf.conflict_score)) return false;
                    for (uint32_t d = 0; d < kCDim; ++d) {
                        if (!std::isfinite(rf.v_a[d]) || !std::isfinite(rf.u_a[d]) ||
                            !std::isfinite(rf.v_b[d]) || !std::isfinite(rf.u_b[d]) ||
                            !std::isfinite(rf.c_sep[d]) || !std::isfinite(rf.c_mx[d])) return false;
                    }
                    for (uint32_t d = 0; d < V4_DIM; ++d) {
                        if (!std::isfinite(rf.u_a_256[d]) || !std::isfinite(rf.u_b_256[d])) return false;
                    }
                }
            }
            b.c11_refl_count = nrf;
            if (!read_pod(data, len, off, b.c11_refl_dirty) || b.c11_refl_dirty > 1u) return false;
            if (!read_pod(data, len, off, b.c11_refl_inadequacy_active) || b.c11_refl_inadequacy_active > 1u) return false;
            if (!read_pod(data, len, off, b.c11_refl_inad_score) || !std::isfinite(b.c11_refl_inad_score) ||
                b.c11_refl_inad_score < 0.0f || b.c11_refl_inad_score > 1.01f) return false;
            if (!read_pod(data, len, off, b.c11_refl_revisits)) return false;
            if (!read_pod(data, len, off, b.c11_refl_source_seq)) return false;
            if (!read_pod(data, len, off, b.c11_refl_basis_gen)) return false;
            if (b.c11_refl_inadequacy_active == 1u) {
                if (b.scope_bucket != 1u || b.c11_refl_source_seq == 0ULL ||
                    b.c11_refl_source_seq > b.max_public_release_seq ||
                    b.c11_refl_basis_gen > b.c10_geom_basis_gen) return false;
            }
            if (off + sizeof(b.c11_refl_query_256) > len) return false;
            std::memcpy(b.c11_refl_query_256, data + off, sizeof(b.c11_refl_query_256)); off += sizeof(b.c11_refl_query_256);
            for (float v : b.c11_refl_query_256) if (!std::isfinite(v)) return false;
            if (!read_pod(data, len, off, b.c11_last_shy_ms)) return false;
            if (!read_pod(data, len, off, b.c11_seen_sig_count) || b.c11_seen_sig_count > ContextBank::kMaxSeenSigs) return false;
            if (!read_pod(data, len, off, b.c11_seen_sig_cursor)) return false;
            if (b.c11_seen_sig_count > 0u) {
                if (off + static_cast<size_t>(b.c11_seen_sig_count) * sizeof(uint64_t) > len) return false;
                std::memcpy(b.c11_seen_sigs, data + off, static_cast<size_t>(b.c11_seen_sig_count) * sizeof(uint64_t));
                off += static_cast<size_t>(b.c11_seen_sig_count) * sizeof(uint64_t);
            }
        }
    } else {
        // Audited v16->v17 migration: mark reflective dirty so restored v16 individual can reflect on its preserved archive!
        for (auto& b : loaded) {
            b.c11_refl_dirty = (b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 48u) ? 1u : 0u;
            b.c11_last_shy_ms = last_sw;
        }
    }
    // C07/C08 trailer ("V7RI") for ReflectiveInterestField (V4RI v3) per bank
    bool saw_v7ri = false;
    if (off + sizeof(uint32_t) <= len) {
        uint32_t v7_magic = 0;
        std::memcpy(&v7_magic, data + off, sizeof(uint32_t));
        if (v7_magic == 0x49523756u) {
            saw_v7ri = true;
            off += sizeof(uint32_t);
            for (auto& b : loaded) {
                uint32_t rlen = 0u;
                if (!read_pod(data, len, off, rlen) || off + rlen > len) return false;
                if (rlen == 0u && cfg_.c07_recon_law != ReconLaw::OFF) return false;
                if (rlen > 0u && !b.recon.deserialize(data + off, rlen)) return false;
                off += rlen;
            }
        }
    }
    if (cfg_.c07_recon_law != ReconLaw::OFF && !saw_v7ri) {
        // Fail closed if active C07 config requires V7RI trailer and none is present
        return false;
    }
    // C12 optional trailer ("VC12" v3; v1/v2 backward-compatible): fail-closed if present & malformed;
    // absent allowed for clean v17->v19 forks (initializes c12_last_novel_ms from last_real_obs_ms!).
    if (off + sizeof(uint32_t) <= len) {
        uint32_t vc12_magic = 0u, vc12_ver = 0u;
        if (!read_pod(data, len, off, vc12_magic) || vc12_magic != 0x32314356u) return false;
        if (!read_pod(data, len, off, vc12_ver) || (vc12_ver < 1u || vc12_ver > 3u)) return false;
        if (!read_pod(data, len, off, st.c12_catalytic_transfers)) return false;
        if (!read_pod(data, len, off, st.c12_sloop_reopens)) return false;
        if (!read_pod(data, len, off, st.c12_sloop_unlocks)) return false;
        if (!read_pod(data, len, off, st.c12_regime2_inad_triggers)) return false;
        if (vc12_ver >= 3u) {
            if (!read_pod(data, len, off, st.c12_analogy_bridges)) return false;
        }
        for (auto& b : loaded) {
            if (off + sizeof(b.c12_refl_has_csep256) > len) return false;
            std::memcpy(b.c12_refl_has_csep256, data + off, sizeof(b.c12_refl_has_csep256));
            off += sizeof(b.c12_refl_has_csep256);
            for (size_t rn = 0; rn < ContextBank::kMaxReflNodes; ++rn) {
                if (b.c12_refl_has_csep256[rn] > 1u) return false;
                if (b.c12_refl_has_csep256[rn] == 1u) {
                    if (off + sizeof(b.c12_refl_c_sep_256[rn]) > len) return false;
                    std::memcpy(b.c12_refl_c_sep_256[rn], data + off, sizeof(b.c12_refl_c_sep_256[rn]));
                    off += sizeof(b.c12_refl_c_sep_256[rn]);
                    for (float v : b.c12_refl_c_sep_256[rn]) if (!std::isfinite(v)) return false;
                }
            }
            if (!read_pod(data, len, off, b.c12_sloop_reopens)) return false;
            if (!read_pod(data, len, off, b.c12_subspace_drift_acc) || !std::isfinite(b.c12_subspace_drift_acc)) return false;
            if (!read_pod(data, len, off, b.c12_sloop_active) || b.c12_sloop_active > 1u) return false;
            if (vc12_ver >= 2u) {
                if (!read_pod(data, len, off, b.c12_last_novel_ms)) return false;
            } else {
                b.c12_last_novel_ms = b.last_real_obs_ms;
            }
            if (vc12_ver >= 3u) {
                if (!read_pod(data, len, off, b.c12_last_wlc_ms)) return false;
                if (!read_pod(data, len, off, b.c12_last_fatigue_ms)) return false;
                if (!read_pod(data, len, off, b.c12_endo_ready) || b.c12_endo_ready > 1u) return false;
                if (off + sizeof(b.c12_slot_fatigue) > len) return false;
                std::memcpy(b.c12_slot_fatigue, data + off, sizeof(b.c12_slot_fatigue));
                off += sizeof(b.c12_slot_fatigue);
                for (float fv : b.c12_slot_fatigue) if (!std::isfinite(fv) || fv < 0.0f || fv > 1.0f) return false;
            }
            uint32_t nzp = 0u;
            if (!read_pod(data, len, off, nzp) || nzp > ContextBank::kMaxObsTransitions) return false;
            b.c12_raw_z_prev_256.resize(nzp);
            if (nzp > 0u) {
                const size_t nbytes = static_cast<size_t>(nzp) * sizeof(std::array<float, V4_DIM>);
                if (off + nbytes > len) return false;
                std::memcpy(b.c12_raw_z_prev_256.data(), data + off, nbytes);
                off += nbytes;
                for (const auto& arr : b.c12_raw_z_prev_256) {
                    for (float v : arr) if (!std::isfinite(v)) return false;
                }
            }
        }
    } else if (cfg_.c12_self_transform) {
        // Clean v17->v19 fork: initialize novelty watermark from last real observation & schedule initial event check
        for (auto& b : loaded) {
            b.c12_last_novel_ms = b.last_real_obs_ms;
            if (b.obs_writes > 0ULL) b.c12_endo_ready = 1u;
        }
    }
    if (off != len) return false;
    banks_ = std::move(loaded);
    bank_version_.fetch_add(1ULL, std::memory_order_release);
    sham_rng_ = sham_rng;
    last_sweep_ms_ = last_sw;
    stats_ = st;
    atomic_queries_.store(0ULL, std::memory_order_relaxed);
    atomic_query_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_scope_rejects_.store(0ULL, std::memory_order_relaxed);
    atomic_bilin_pred_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_durable_read_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_meta_phi_pred_hits_.store(0ULL, std::memory_order_relaxed);
    atomic_c11_refl_pred_hits_.store(0ULL, std::memory_order_relaxed);
    refresh_stats_locked();
    return true;
}

bool SignificanceField::inspect_bank_operators(uint32_t time_domain_id,
                                               uint8_t scope_kind,
                                               BankOperatorDiag& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out = BankOperatorDiag{};
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* b = find_bank_locked(sb, td);
    if (!b) return false;
    out.n_obs_transitions = static_cast<uint32_t>(b->obs_transitions.size());
    out.n_ops = std::min<uint32_t>(b->op_node_count, 6u);
    out.n_remote_traces = std::min<uint32_t>(b->remote_trace_count, 16u);
    out.op_quiet = b->op_quiet;
    out.sensory_drive_ema = b->sensory_drive_ema;
    for (uint32_t m = 0; m < out.n_ops; ++m) {
        const auto& op = b->op_nodes[m];
        out.ops[m].op_id = op.op_id;
        out.ops[m].top_src_seq_a = op.top_src_seq_a;
        out.ops[m].top_dst_seq_a = op.top_dst_seq_a;
        out.ops[m].top_src_seq_b = op.top_src_seq_b;
        out.ops[m].top_dst_seq_b = op.top_dst_seq_b;
        out.ops[m].loo_coh = op.loo_coh;
        out.ops[m].support_count = op.support_count;
        out.ops[m].is_observed = op.is_observed;
        out.ops[m].active = op.active;
    }
    for (uint32_t t = 0; t < out.n_remote_traces; ++t) {
        out.traces[t] = b->remote_traces[t];
    }
    return true;
}

bool SignificanceField::inspect_bank_bilinear(uint32_t time_domain_id,
                                              uint8_t scope_kind,
                                              BankBilinDiag& out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    out = BankBilinDiag{};
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    const ContextBank* b = find_bank_locked(sb, td);
    if (!b) return false;
    out.n_bilin_ops = std::min<uint32_t>(b->bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
    uint32_t act_cnt = 0u;
    for (uint32_t m = 0; m < out.n_bilin_ops; ++m) {
        const auto& bo = b->bilin_ops[m];
        out.ops[m].op_id         = bo.op_id;
        out.ops[m].top_src_seq_a = bo.top_src_seq_a;
        out.ops[m].top_dst_seq_a = bo.top_dst_seq_a;
        out.ops[m].top_src_seq_b = bo.top_src_seq_b;
        out.ops[m].top_dst_seq_b = bo.top_dst_seq_b;
        out.ops[m].sigma         = bo.sigma;
        out.ops[m].mp_ratio      = bo.mp_ratio;
        out.ops[m].phi_w         = bo.phi_w;
        out.ops[m].support_count = bo.support_count;
        out.ops[m].is_observed   = bo.is_observed;
        out.ops[m].active        = bo.active;
        if (bo.active) ++act_cnt;
    }
    out.phi_dim = 2u * act_cnt;
    std::memcpy(out.comm_J, b->comm_J, sizeof(out.comm_J));
    return true;
}

bool SignificanceField::ablate_bilinear_op(uint32_t time_domain_id,
                                           uint8_t scope_kind,
                                           uint32_t op_idx) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    const uint8_t sb = scope_bucket_of(scope_kind);
    ContextBank* b = find_bank_locked(sb, td);
    if (!b || op_idx >= b->bilin_op_count || op_idx >= ContextBank::kMaxBilinOps) return false;
    b->bilin_ops[op_idx].active = 0u;
    b->bilin_ops[op_idx].phi_w = 0.0f;
    for (uint32_t j = 0; j < ContextBank::kMaxBilinOps; ++j) {
        b->comm_J[op_idx * ContextBank::kMaxBilinOps + j] = 0.0f;
        b->comm_J[j * ContextBank::kMaxBilinOps + op_idx] = 0.0f;
    }
    // B2: Ablating a Stage-1 operator changes the basis -> invalidate cached I88/I96 proposals!
    b->c10_geom_basis_gen += 1ULL;
    b->c09_blind_spot_active = 0u;
    b->c09_blind_spot_score = 0.0f;
    b->c10_bs_source_seq = 0ULL;
    b->c10_bs_basis_gen = 0ULL;
    b->c10_cf_hole_active = 0u;
    b->c10_cf_hole_score = 0.0f;
    b->c10_cf_source_seq = 0ULL;
    b->c10_cf_basis_gen = 0ULL;
    b->meta_phi_dirty = 1u;
    for (auto& rf : b->c11_refl_nodes) rf = ContextBank::ReflectiveBifurcNode{};
    b->c11_refl_count = 0u;
    b->c11_refl_inadequacy_active = 0u;
    b->c11_refl_dirty = 1u;
    bank_version_.fetch_add(1ULL, std::memory_order_release);
    refresh_stats_locked();
    return true;
}

bool SignificanceField::transplant_part(const uint8_t* donor_data, size_t donor_len, SigTransplantPart part) {
    if (part == SigTransplantPart::FULL) return deserialize(donor_data, donor_len);
    SignificanceField donor(cfg_);
    if (!donor.deserialize(donor_data, donor_len)) return false;
    std::unique_lock<std::shared_mutex> lk(mu_);
    for (const auto& db : donor.banks_) {
        ContextBank* rb = find_bank_locked(db.scope_bucket, db.time_domain_id);
        if (!rb) continue;
        if (part == SigTransplantPart::WENDO_ONLY || part == SigTransplantPart::ENDO_ALL) {
            std::memcpy(rb->W_endo_256, db.W_endo_256, sizeof(rb->W_endo_256));
        }
        if (part == SigTransplantPart::CONCERNS_ONLY || part == SigTransplantPart::ENDO_ALL) {
            rb->concerns = db.concerns;
        }
        if (part == SigTransplantPart::CAUSES_ONLY || part == SigTransplantPart::ENDO_ALL) {
            rb->causes = db.causes;
        }
        if (part == SigTransplantPart::META_ONLY) {
            std::memcpy(rb->theta_meta, db.theta_meta, sizeof(rb->theta_meta));
            std::memcpy(rb->theta_plast, db.theta_plast, sizeof(rb->theta_plast));
            rb->ema_meta_err = db.ema_meta_err;
            rb->last_eta_scale = db.last_eta_scale;
            rb->last_hab_scale = db.last_hab_scale;
            std::memcpy(rb->last_meta_w, db.last_meta_w, sizeof(rb->last_meta_w));
        }
        if (part == SigTransplantPart::DISP_LOCAL_M_ONLY) {
            // Surgical: transplant ONLY local m_fast/m_slow/m_hist/m_ret onto nearest matching recipient assembly!
            for (auto& ra : rb->assemblies) {
                float best_s = 0.25f;
                const AssemblySlot* best_da = nullptr;
                for (const auto& da : db.assemblies) {
                    const float s = dot_n(ra.proto, da.proto, kCDim);
                    if (s > best_s) { best_s = s; best_da = &da; }
                }
                if (best_da) {
                    std::memcpy(ra.m_fast, best_da->m_fast, sizeof(ra.m_fast));
                    std::memcpy(ra.m_slow, best_da->m_slow, sizeof(ra.m_slow));
                    std::memcpy(ra.m_hist, best_da->m_hist, sizeof(ra.m_hist));
                    std::memcpy(ra.m_ret,  best_da->m_ret,  sizeof(ra.m_ret));
                    ra.has_hist = best_da->has_hist;
                }
            }
        }
        if (part == SigTransplantPart::DISP_RECEPTORS_ONLY) {
            for (auto& ra : rb->assemblies) {
                float best_s = 0.25f;
                const AssemblySlot* best_da = nullptr;
                for (const auto& da : db.assemblies) {
                    const float s = dot_n(ra.proto, da.proto, kCDim);
                    if (s > best_s) { best_s = s; best_da = &da; }
                }
                if (best_da) std::memcpy(ra.rec_r, best_da->rec_r, sizeof(ra.rec_r));
            }
        }
        if (part == SigTransplantPart::DISP_COUPLING_ONLY) {
            std::memcpy(rb->C_couple, db.C_couple, sizeof(rb->C_couple));
        }
        if (part == SigTransplantPart::DISP_WIDE_ONLY) {
            std::memcpy(rb->M_wide, db.M_wide, sizeof(rb->M_wide));
        }
        if (part == SigTransplantPart::BILIN_OPS_ONLY) {
            std::memcpy(rb->bilin_ops, db.bilin_ops, sizeof(rb->bilin_ops));
            rb->bilin_op_count = db.bilin_op_count;
            rb->bilin_dirty = 0u;
            std::memcpy(rb->comm_J, db.comm_J, sizeof(rb->comm_J));
            // Clear pre-existing recipient Meta-Phi ops so they are never orphaned against donor basis
            for (uint32_t m = 0; m < ContextBank::kMaxMetaPhiOps; ++m) rb->meta_phi_ops[m] = ContextBank::MetaPhiNode{};
            rb->meta_phi_count = 0u;
            rb->meta_phi_dirty = 1u;
            // B2: Basis transplant invalidates cached I88/I96 proposals computed on pre-transplant basis!
            rb->c10_geom_basis_gen += 1ULL;
            rb->c09_blind_spot_active = 0u;
            rb->c09_blind_spot_score = 0.0f;
            rb->c10_bs_source_seq = 0ULL;
            rb->c10_bs_basis_gen = 0ULL;
            rb->c10_cf_hole_active = 0u;
            rb->c10_cf_hole_score = 0.0f;
            rb->c10_cf_source_seq = 0ULL;
            rb->c10_cf_basis_gen = 0ULL;
            bank_version_.fetch_add(1ULL, std::memory_order_release);
        }
    }
    refresh_stats_locked();
    return true;
}

// C09 (I86): Zero-Memory Inter-Individual Polar Grafting with Pre-Graft Geometric Readiness Gate!
SignificanceField::GraftReport SignificanceField::graft_meta_phi_from(
    const SignificanceField& donor, float max_tau_grass) {
    GraftReport rep{};
    if (&donor == this) return rep;
    // Deadlock-free ordered lock acquisition
    std::unique_lock<std::shared_mutex> lk_self(mu_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lk_donor(donor.mu_, std::defer_lock);
    if (this < &donor) { lk_self.lock(); lk_donor.lock(); }
    else               { lk_donor.lock(); lk_self.lock(); }

    for (const auto& db : donor.banks_) {
        if (db.bilin_op_count < 2u || db.meta_phi_count == 0u) continue;
        ContextBank* rb = nullptr;
        for (auto& b : banks_) {
            if (b.time_domain_id == db.time_domain_id && b.scope_bucket == db.scope_bucket) { rb = &b; break; }
        }
        if (!rb || rb->bilin_op_count < 2u) continue;

        const uint32_t na = std::min<uint32_t>(db.bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
        const uint32_t nb = std::min<uint32_t>(rb->bilin_op_count, static_cast<uint32_t>(ContextBank::kMaxBilinOps));
        float R_ov[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{}; // [nb x na] = V_B^T V_A
        for (uint32_t b_i = 0; b_i < nb; ++b_i)
            for (uint32_t a_i = 0; a_i < na; ++a_i)
                R_ov[b_i * na + a_i] = dot_n(rb->bilin_ops[b_i].v_dom, db.bilin_ops[a_i].v_dom, kCDim);

        float P_050[64]{}, Pi_050[64]{}, P_025[64]{}, Pi_025[64]{};
        const uint32_t k050 = polar_partial_isometry_small(R_ov, nb, na, 0.50f, P_050, Pi_050);
        const uint32_t k025 = polar_partial_isometry_small(R_ov, nb, na, 0.25f, P_025, Pi_025);

        for (uint32_t mp = 0; mp < db.meta_phi_count && mp < ContextBank::kMaxMetaPhiOps; ++mp) {
            const auto& dmo = db.meta_phi_ops[mp];
            if (!dmo.active || dmo.is_observed != 0u) continue;
            // Compute pre-graft tau_grass_050 and readiness_smooth
            double q_norm2 = 0.0, proj050_norm2 = 0.0;
            for (uint32_t i = 0; i < na; ++i) {
                for (uint32_t j = 0; j < na; ++j) {
                    const double qij = static_cast<double>(dmo.Q_form[i * ContextBank::kMaxBilinOps + j]);
                    q_norm2 += qij * qij;
                    double pr = 0.0;
                    for (uint32_t p = 0; p < na; ++p)
                        for (uint32_t q = 0; q < na; ++q)
                            pr += static_cast<double>(Pi_050[i * na + p]) *
                                  static_cast<double>(dmo.Q_form[p * ContextBank::kMaxBilinOps + q]) *
                                  static_cast<double>(Pi_050[q * na + j]);
                    proj050_norm2 += pr * pr;
                }
            }
            const float tau050 = (q_norm2 > 1e-12 && k050 > 0u)
                ? v4_clamp(static_cast<float>(1.0 - proj050_norm2 / q_norm2), 0.0f, 1.0f)
                : 1.0f;
            // Transport Q_B = P_025 Q_A P_025^T and compute readiness_smooth = ||R^T Q_B R||_F / ||Q_A||_F
            float Q_b[ContextBank::kMaxBilinOps * ContextBank::kMaxBilinOps]{};
            if (k025 > 0u) {
                for (uint32_t a = 0; a < nb; ++a)
                    for (uint32_t c = 0; c < nb; ++c) {
                        double s = 0.0;
                        for (uint32_t i = 0; i < na; ++i)
                            for (uint32_t j = 0; j < na; ++j)
                                s += static_cast<double>(P_025[a * na + i]) *
                                     static_cast<double>(dmo.Q_form[i * ContextBank::kMaxBilinOps + j]) *
                                     static_cast<double>(P_025[c * na + j]);
                        Q_b[a * ContextBank::kMaxBilinOps + c] = v4_clamp(static_cast<float>(s), -5.0f, 5.0f);
                    }
            }
            double rec_norm2 = 0.0;
            for (uint32_t i = 0; i < na; ++i)
                for (uint32_t j = 0; j < na; ++j) {
                    double rec = 0.0;
                    for (uint32_t a = 0; a < nb; ++a)
                        for (uint32_t c = 0; c < nb; ++c)
                            rec += static_cast<double>(R_ov[a * na + i]) *
                                   static_cast<double>(Q_b[a * ContextBank::kMaxBilinOps + c]) *
                                   static_cast<double>(R_ov[c * na + j]);
                    rec_norm2 += rec * rec;
                }
            const float rsmooth = (q_norm2 > 1e-12) ? v4_clamp(static_cast<float>(std::sqrt(rec_norm2 / q_norm2)), 0.0f, 1.0f) : 0.0f;
            rep.tau_grass_050 = tau050;
            rep.readiness_smooth = rsmooth;

            if (tau050 <= max_tau_grass && k025 > 0u) {
                bool dup_m = false;
                for (uint32_t em = 0; em < rb->meta_phi_count && em < ContextBank::kMaxMetaPhiOps; ++em)
                    if (rb->meta_phi_ops[em].active && std::fabs(dot_n(rb->meta_phi_ops[em].u_meta, dmo.u_meta, kCDim)) >= 0.80f) { dup_m = true; break; }
                if (!dup_m) {
                    uint32_t mslot = rb->meta_phi_count;
                    if (mslot >= ContextBank::kMaxMetaPhiOps) {
                        mslot = 0u;
                        for (uint32_t em = 1u; em < ContextBank::kMaxMetaPhiOps; ++em)
                            if (rb->meta_phi_ops[em].sigma < rb->meta_phi_ops[mslot].sigma) mslot = em;
                    } else {
                        rb->meta_phi_count += 1u;
                    }
                    auto& rmo = rb->meta_phi_ops[mslot];
                    rmo = dmo;
                    std::memcpy(rmo.Q_form, Q_b, sizeof(rmo.Q_form));
                    rmo.trans_loss = tau050;
                    rmo.op_id = rb->next_op_id++;
                    rmo.is_observed = 0u;
                    rmo.active = 1u;
                    // B2: Grafting a Stage-2 Meta-Phi op changes full-tower residualization -> invalidate stale I88!
                    rb->c10_geom_basis_gen += 1ULL;
                    rb->c09_blind_spot_active = 0u;
                    rb->c09_blind_spot_score = 0.0f;
                    rb->c10_bs_source_seq = 0ULL;
                    rb->c10_bs_basis_gen = 0ULL;
                    rb->meta_phi_dirty = 1u;
                    rep.accepted = true;
                    rep.ops_grafted += 1u;
                    stats_.c09_grafts_accepted += 1ULL;
                    bank_version_.fetch_add(1ULL, std::memory_order_release);
                }
            } else {
                stats_.c09_grafts_rejected += 1ULL;
            }
        }
    }
    refresh_stats_locked();
    return rep;
}

bool SignificanceField::bank_has_lawful_work_locked(const ContextBank& b, uint64_t lifetime_ms,
                                                    uint8_t* out_reason) const {
    if (out_reason) *out_reason = 0u;
    if (b.obs_writes == 0ULL) return false;
    // C11 (I105/B2): Moderate unthrottled metabolic bursts during active sensory intake
    // (live_drive > 0.25, i.e. < ~5.55s since last observation) so online reading is not
    // over-consolidated mid-story; unleash full hardware-speed reflection once genuine silence begins!
    const float live_drive = (lifetime_ms > b.last_real_obs_ms)
        ? std::exp(-static_cast<float>(lifetime_ms - b.last_real_obs_ms) * 0.00025f)
        : b.sensory_drive_ema;
    if (live_drive > 0.25f) return false;
    // 1. Dirty Stage-1 / Meta-Phi / Retro basis (only when minimum sample thresholds & sweep guards match!)
    if ((cfg_.c09_func_geom && b.bilin_dirty && b.c09_raw_obs.size() >= 10u) ||
        (cfg_.c09_func_geom && !cfg_.c09_op_sham && b.meta_phi_dirty && b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 48u) ||
        (cfg_.c09_func_geom && !cfg_.c09_op_sham && b.c09_retro_dirty && b.bilin_op_count >= 2u && b.c09_retro_archive.size() >= 24u)) {
        if (out_reason) *out_reason = 1u;
        return true;
    }
    // 2. Dirty reflective interference / endogenous Depth-2 cascade (I104 / I118)
    if (cfg_.c11_reflective && !cfg_.c09_op_sham && b.c11_refl_dirty &&
        b.bilin_op_count >= 2u && b.c09_raw_obs.size() >= 48u) {
        if (out_reason) *out_reason = 2u;
        return true;
    }
    // 3. Physical-time SHY check due (every 1600 ms when bank is full & grounded structure exists)
    // (Note: unswept concerns are handled by the inquiry channel & 100ms heartbeat rather than fast-lane
    //  sweeps, because maybe_retrograde_sweep does not increment concern revisit_count — prevents stuck spin!)
    const bool has_struct = (b.op_node_count > 0u || b.bilin_op_count > 0u);
    const bool shy_novel_active = !cfg_.c12_self_transform ||
        (b.c12_last_novel_ms > 0ULL && lifetime_ms <= b.c12_last_novel_ms + 45000ULL);
    if (cfg_.c11_reflective && cfg_.c09_func_geom && !cfg_.c08_op_sham && !cfg_.c09_op_sham &&
        has_struct && shy_novel_active && b.durable_count >= ContextBank::kMaxDurableTraces &&
        (b.c11_last_shy_ms == 0ULL || lifetime_ms >= b.c11_last_shy_ms + 1600ULL)) {
        if (out_reason) *out_reason = 4u;
        return true;
    }
    // 4. C12 (I129d/I132): Pure event-driven local endogenous latch (set ONLY by verified discoveries,
    // grounded neighbor wakes, or incoming experience — cleared on sweep => literal 0 Hz when settled!)
    if (cfg_.c12_self_transform && b.c12_endo_ready != 0u) {
        if (out_reason) *out_reason = 3u;
        return true;
    }
    return false;
}

bool SignificanceField::has_lawful_internal_work(uint64_t lifetime_ms) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (cfg_.mode == SigLawMode::OFF || cfg_.inhibit_silence) return false;
    for (const auto& b : banks_) {
        if (bank_has_lawful_work_locked(b, lifetime_ms, nullptr)) return true;
    }
    return false;
}

bool SignificanceField::ablate_reflective_interference(uint8_t scope_bucket, uint32_t time_domain_id) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    ContextBank* b = find_bank_locked(scope_bucket, time_domain_id);
    if (!b) return false;
    bool had_any = (b->c11_refl_count > 0u || b->c11_refl_inadequacy_active != 0u);
    for (auto& rf : b->c11_refl_nodes) rf = ContextBank::ReflectiveBifurcNode{};
    b->c11_refl_count = 0u;
    b->c11_refl_dirty = 0u;
    b->c11_refl_inadequacy_active = 0u;
    b->c11_refl_inad_score = 0.0f;
    b->c11_refl_source_seq = 0ULL;
    b->c11_refl_basis_gen = 0ULL;
    bank_version_.fetch_add(1ULL, std::memory_order_release);
    refresh_stats_locked();
    return had_any;
}

bool SignificanceField::ablate_depth2_reflective(uint8_t scope_bucket, uint32_t time_domain_id) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint32_t td = (time_domain_id == 0u) ? 1u : time_domain_id;
    ContextBank* b = find_bank_locked(scope_bucket, td);
    if (!b) return false;
    bool any = false;
    for (uint32_t r = 0; r < b->c11_refl_count && r < ContextBank::kMaxReflNodes; ++r) {
        if (b->c11_refl_nodes[r].active && b->c11_refl_nodes[r].depth >= 2u) {
            b->c11_refl_nodes[r].active = 0u;
            any = true;
        }
    }
    if (any) {
        refresh_stats_locked();
        bank_version_.fetch_add(1ULL, std::memory_order_release);
    }
    return any;
}

uint64_t SignificanceField::latest_real_obs_lifetime_ms() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    uint64_t latest = 0ULL;
    for (const auto& b : banks_) {
        if (b.obs_writes > 0ULL && b.last_real_obs_ms > latest) {
            latest = b.last_real_obs_ms;
        }
    }
    return latest;
}

bool SignificanceField::get_reflective_c_sep_256(uint8_t scope_bucket, uint32_t time_domain_id,
                                                 float out_c256[V4_DIM]) const {
    if (!out_c256) return false;
    std::shared_lock<std::shared_mutex> lk(mu_);
    const ContextBank* b = nullptr;
    for (const auto& bk : banks_) {
        if (bk.scope_bucket == scope_bucket && bk.time_domain_id == time_domain_id) { b = &bk; break; }
    }
    if (!b || b->c11_refl_count == 0u) return false;
    for (uint32_t i = 0; i < b->c11_refl_count && i < ContextBank::kMaxReflNodes; ++i) {
        if (b->c11_refl_nodes[i].active) {
            if (b->c12_refl_has_csep256[i]) {
                std::memcpy(out_c256, b->c12_refl_c_sep_256[i], sizeof(float) * V4_DIM);
                return true;
            }
            float z0[V4_DIM]{};
            lift_to_256(*b, b->c11_refl_nodes[i].c_sep, z0, out_c256);
            return true;
        }
    }
    return false;
}

}  // namespace v4
