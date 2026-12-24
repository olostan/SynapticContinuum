// SynapticContinuum V4 — Campaign 04 Mechanism Lab:
// Acquired Significance, Retrograde Dormant Reactivation & Native Situational Interpretation.
//
// Compares genuinely distinct mathematical laws head-to-head across 4 Charter #107 dilemmas:
//   D1: Same Cue, Different Acquired History + Competing Equal-Salience Distractor
//   D2: Retrograde Dormant Reactivation & Reinterpretation in Silence (A->B ... filler ... B_rev -> silence -> probe A')
//   D3: Depicted-Media vs Direct-Observed Scope Isolation (blue-car video crash vs own blue car)
//   D4: Habituation, Legitimate Quiet & Reversal Recovery
//
// Laws tested:
//   L0_M6_FWD_AST     : Current V4 C03.5 baseline (global scalar M6 + forward-only AST)
//   L1_CMOD_BIAST     : Content-Conditioned Concern Prototypes (CMod) + Bi-Directional Gated Delta AST (W_fwd, W_rev, W_endo)
//                       + Mattar-Daw Need x Gain retrograde revival in silence
//   L2_LATENT_INTERP  : Gershman-inspired Latent-Cause Situational Interpretation + P2g decoupled epistemic/concern gate
//   L3_HYBRID_DYN     : Dynamic state-dependent selection/composition of BiAST+CMod & LatentInterp
//   B1_RECENCY_GLOBAL : Recency priority + global gain (no content-specific concern)
//   B2_SHAM_RETRO     : Compute-matched sham concern / sham retrograde target
//   B3_NO_SILENCE     : L3 with silence processing inhibited
//   B4_EXPLICIT_GRAPH : Symbolic exact reverse-edge episodic graph comparator
//
// Tested on BOTH:
//   (1) Synthetic Anisotropic Cone Geometry (matching real EG2 pairwise cos ~0.79 +/- 0.03)
//   (2) Real EG2 Embedding Corpus (if --eg2-bin provided, drawing real distinct EG2 vectors)

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kD   = 256u;
constexpr uint32_t kC   = 64u;   // centered associative subspace dim
constexpr uint32_t kMaxConcerns = 8u;
constexpr uint32_t kMaxCauses   = 8u;
constexpr uint32_t kMaxCues     = 64u;
constexpr uint32_t kMaxBanks    = 4u;  // 0=OTHER, 1=DIRECT, 2=REPORTED, 3=DEPICTED

struct Vec {
    float v[kD]{};
};

inline float dot_n(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

inline float norm_n(const float* a, uint32_t n) {
    return std::sqrt(std::max(0.0f, dot_n(a, a, n)));
}

inline void normalize_n(float* a, uint32_t n) {
    float l = norm_n(a, n);
    if (l > 1e-8f) {
        float inv = 1.0f / l;
        for (uint32_t i = 0; i < n; ++i) a[i] *= inv;
    } else {
        std::memset(a, 0, sizeof(float) * n);
    }
}

inline Vec mix_unit(const Vec& a, float wa, const Vec& b, float wb) {
    Vec out{};
    for (uint32_t i = 0; i < kD; ++i) out.v[i] = wa * a.v[i] + wb * b.v[i];
    normalize_n(out.v, kD);
    return out;
}

inline Vec add_noise_unit(const Vec& a, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, sigma);
    Vec out{};
    for (uint32_t i = 0; i < kD; ++i) out.v[i] = a.v[i] + nd(rng);
    normalize_n(out.v, kD);
    return out;
}

// Centered cosine relative to a known cone mean (diagnostic metric immune to 0.79 cone inflation)
inline float centered_cos(const Vec& a, const Vec& b, const Vec& mu) {
    float ca[kD], cb[kD];
    for (uint32_t i = 0; i < kD; ++i) {
        ca[i] = a.v[i] - mu.v[i];
        cb[i] = b.v[i] - mu.v[i];
    }
    normalize_n(ca, kD);
    normalize_n(cb, kD);
    return dot_n(ca, cb, kD);
}

// ---------------------------------------------------------------------------
// World Geometry Pool: Synthetic Anisotropic Cone (cos ~0.79) or Real EG2
// ---------------------------------------------------------------------------
struct GeometryPool {
    bool is_real_eg2 = false;
    Vec cone_mu{};
    std::vector<Vec> pool;

    bool load_eg2(const std::string& bin_path) {
        std::ifstream f(bin_path, std::ios::binary);
        if (!f) return false;
        char hdr[4]{};
        f.read(hdr, 4);
        uint32_t n = 0, src_dim = 0;
        if (std::memcmp(hdr, "V4WG", 4) == 0) {
            uint32_t ver = 0;
            f.read(reinterpret_cast<char*>(&ver), 4);
            f.read(reinterpret_cast<char*>(&n), 4);
            f.read(reinterpret_cast<char*>(&src_dim), 4);
        } else {
            f.seekg(0);
            f.read(reinterpret_cast<char*>(&n), 4);
            f.read(reinterpret_cast<char*>(&src_dim), 4);
        }
        if (!f || n < 64u || src_dim < kD) return false;
        std::vector<float> raw(static_cast<size_t>(n) * src_dim);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
        if (!f) return false;
        pool.resize(n);
        std::memset(cone_mu.v, 0, sizeof(cone_mu.v));
        for (uint32_t i = 0; i < n; ++i) {
            std::memcpy(pool[i].v, raw.data() + static_cast<size_t>(i) * src_dim, sizeof(float) * kD);
            normalize_n(pool[i].v, kD);
            for (uint32_t d = 0; d < kD; ++d) cone_mu.v[d] += pool[i].v[d];
        }
        for (uint32_t d = 0; d < kD; ++d) cone_mu.v[d] /= static_cast<float>(n);
        is_real_eg2 = true;
        return true;
    }

    void init_synth_cone(std::mt19937& rng, uint32_t n = 512u) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint32_t d = 0; d < kD; ++d) cone_mu.v[d] = nd(rng);
        normalize_n(cone_mu.v, kD);
        // Generate vectors with pairwise cosine ~0.79 +/- 0.03:
        // v = normalize(sqrt(0.79) * mu + sqrt(0.21) * u_perp)
        pool.resize(n);
        const float w_mu = std::sqrt(0.79f);
        const float w_p  = std::sqrt(0.21f);
        for (uint32_t i = 0; i < n; ++i) {
            Vec u{};
            for (uint32_t d = 0; d < kD; ++d) u.v[d] = nd(rng);
            float proj = dot_n(u.v, cone_mu.v, kD);
            for (uint32_t d = 0; d < kD; ++d) u.v[d] -= proj * cone_mu.v[d];
            normalize_n(u.v, kD);
            for (uint32_t d = 0; d < kD; ++d) pool[i].v[d] = w_mu * cone_mu.v[d] + w_p * u.v[d];
            normalize_n(pool[i].v, kD);
        }
        is_real_eg2 = false;
    }

    // Pick K mutually distinct (low centered-cosine) concept vectors for a trial
    std::vector<Vec> sample_distinct(std::mt19937& rng, uint32_t count) const {
        std::vector<uint32_t> idxs(pool.size());
        std::iota(idxs.begin(), idxs.end(), 0u);
        std::shuffle(idxs.begin(), idxs.end(), rng);
        std::vector<Vec> out;
        out.reserve(count);
        for (uint32_t idx : idxs) {
            bool ok = true;
            for (const auto& prev : out) {
                if (std::fabs(centered_cos(pool[idx], prev, cone_mu)) > 0.35f) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                out.push_back(pool[idx]);
                if (out.size() == count) break;
            }
        }
        // Fallback if real EG2 has tight clusters
        for (uint32_t idx : idxs) {
            if (out.size() == count) break;
            out.push_back(pool[idx]);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Common Law Interface
// ---------------------------------------------------------------------------
enum class LawKind : uint8_t {
    L0_M6_FWD_AST     = 0,
    L1_CMOD_BIAST     = 1,
    L2_LATENT_INTERP  = 2,
    L3_HYBRID_DYN     = 3,
    B1_RECENCY_GLOBAL = 4,
    B2_SHAM_RETRO     = 5,
    B3_NO_SILENCE     = 6,
    B4_EXPLICIT_GRAPH = 7,
    COUNT             = 8
};

const char* law_name(LawKind k) {
    switch (k) {
        case LawKind::L0_M6_FWD_AST:     return "L0_M6_FWD_AST";
        case LawKind::L1_CMOD_BIAST:     return "L1_CMOD_BIAST";
        case LawKind::L2_LATENT_INTERP:  return "L2_LATENT_INTERP";
        case LawKind::L3_HYBRID_DYN:     return "L3_HYBRID_DYN";
        case LawKind::B1_RECENCY_GLOBAL: return "B1_RECENCY_GLOBAL";
        case LawKind::B2_SHAM_RETRO:     return "B2_SHAM_RETRO";
        case LawKind::B3_NO_SILENCE:     return "B3_NO_SILENCE";
        case LawKind::B4_EXPLICIT_GRAPH: return "B4_EXPLICIT_GRAPH";
        default: return "UNKNOWN";
    }
}

struct EpEvent {
    Vec z_from{};
    Vec z_to{};
    uint8_t scope = 1u;  // 1=DIRECT, 2=REPORTED, 3=DEPICTED
    bool is_revision = false;
    float revision_sign = 0.0f;  // -1=contradict, +1=corroborate, 0=neutral
    uint32_t step_idx = 0;
};

struct SilenceReport {
    uint32_t sweeps_run = 0;
    uint32_t quiet_skips = 0;
    std::vector<Vec> revived_cues;
};

struct LawAgent {
    LawKind kind = LawKind::L0_M6_FWD_AST;
    std::mt19937 rng{42u};

    // Per-scope-bank state (strict scope isolation!)
    struct Concern {
        float dir[kC]{};
        float sig  = 0.0f;  // priority / significance [0, 1]
        float cred = 0.0f;  // epistemic credibility [-1, +1] (separate from sig!)
        float hab  = 0.0f;  // habituation [0, 1]
        Vec   target_full{}; // optional revised target representation
        bool  has_target = false;
    };

    struct LatentCause {
        float key[kC]{};
        float log_pi = 0.0f;
        float cred   = 0.0f;  // [-1, +1]
        float sig    = 0.0f;  // [0, 1]
        float hab    = 0.0f;
        float delta[kC]{};    // situational predictive displacement
        Vec   delta_full{};   // 256D displacement
        std::vector<std::array<float, kC>> member_keys;
        std::vector<Vec> member_full;
    };

    struct DormantCue {
        float x_from[kC]{};
        float x_to[kC]{};
        Vec   z_from{};
        Vec   z_to{};
        float hab = 0.0f;
        uint32_t step_idx = 0;
    };

    struct Bank {
        uint64_t mu_n = 0;
        float mu256[kD]{};
        float W_fwd[kC * kC]{};
        float W_rev[kC * kC]{};
        float W_endo[kC * kC]{};
        // Full 256D low-rank/residual reconstruction map: store centered 256D delta via W_endo_full?
        // Actually keep a compact 64x256 lift matrix L_up updated online by delta rule so 64D -> 256D is exact!
        float L_up[kD * kC]{};
        std::vector<DormantCue> cues;
        std::vector<Concern> concerns;
        std::vector<LatentCause> causes;
        // Global scalar M6 for L0/B1
        float m6_gain = 0.0f;
        float m6_err  = 0.0f;
        // Explicit graph for B4
        std::vector<EpEvent> graph;
    };

    Bank banks[kMaxBanks];
    uint32_t global_step = 0;

    explicit LawAgent(LawKind k, uint32_t seed) : kind(k), rng(seed) {}

    static void update_mu(Bank& b, const Vec& z) {
        b.mu_n += 1u;
        float a = (b.mu_n < 16u) ? (1.0f / static_cast<float>(b.mu_n)) : 0.04f;
        for (uint32_t i = 0; i < kD; ++i) b.mu256[i] = (1.0f - a) * b.mu256[i] + a * z.v[i];
    }

    static void proj_c(const Bank& b, const Vec& z, float out[kC]) {
        // Always center once mu_n >= 2 (or warm-started); never snap coordinate frame mid-episode!
        bool use_c = (b.mu_n >= 2u);
        for (uint32_t i = 0; i < kC; ++i) out[i] = use_c ? (z.v[i] - b.mu256[i]) : z.v[i];
        normalize_n(out, kC);
    }

    static void center_256(const Bank& b, const Vec& z, float out[kD]) {
        bool use_c = (b.mu_n >= 2u);
        for (uint32_t i = 0; i < kD; ++i) out[i] = use_c ? (z.v[i] - b.mu256[i]) : z.v[i];
        normalize_n(out, kD);
    }

    static float mat_vec(const float* W, const float* x, float* out, uint32_t rows, uint32_t cols) {
        for (uint32_t r = 0; r < rows; ++r) {
            const float* row = W + r * cols;
            float s = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) s += row[c] * x[c];
            out[r] = s;
        }
        return norm_n(out, rows);
    }

    // Gated Delta Rule (Yang et al. 2024): W <- alpha * W + beta * (val - W * key) * key^T
    static void gated_delta_write(float* W, const float* key, const float* val,
                                  uint32_t rows, uint32_t cols, float alpha, float beta) {
        float cur[kD]{};
        mat_vec(W, key, cur, rows, cols);
        for (uint32_t r = 0; r < rows; ++r) {
            float err = val[r] - alpha * cur[r];
            float* row = W + r * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                row[c] = alpha * row[c] + beta * err * key[c];
            }
        }
    }

    static void cap_frob(float* W, uint32_t n, float max_f) {
        double s = 0.0;
        for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(W[i]) * static_cast<double>(W[i]);
        float f = static_cast<float>(std::sqrt(s));
        if (f > max_f && f > 1e-8f) {
            float sc = max_f / f;
            for (uint32_t i = 0; i < n; ++i) W[i] *= sc;
        }
    }

    void deposit_concern(Bank& b, const float dir[kC], float sig_boost, float cred_val,
                         const Vec* target_full = nullptr) {
        int best = -1;
        float best_sim = 0.55f;
        for (size_t i = 0; i < b.concerns.size(); ++i) {
            float sim = dot_n(b.concerns[i].dir, dir, kC);
            if (sim > best_sim) {
                best_sim = sim;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) {
            Concern& c = b.concerns[static_cast<size_t>(best)];
            for (uint32_t i = 0; i < kC; ++i) c.dir[i] = 0.7f * c.dir[i] + 0.3f * dir[i];
            normalize_n(c.dir, kC);
            c.sig = std::min(1.0f, std::max(c.sig, 0.0f) + sig_boost);
            c.cred = std::clamp(0.5f * c.cred + 0.5f * cred_val, -1.0f, 1.0f);
            // Novel surprise / revision resets habituation!
            if (sig_boost > 0.25f) c.hab *= 0.25f;
            if (target_full) { c.target_full = *target_full; c.has_target = true; }
        } else {
            Concern nc{};
            std::memcpy(nc.dir, dir, sizeof(nc.dir));
            nc.sig = std::clamp(sig_boost, 0.0f, 1.0f);
            nc.cred = std::clamp(cred_val, -1.0f, 1.0f);
            nc.hab = 0.0f;
            if (target_full) { nc.target_full = *target_full; nc.has_target = true; }
            if (b.concerns.size() < kMaxConcerns) {
                b.concerns.push_back(nc);
            } else {
                // Evict lowest effective priority (sig * (1 - hab))
                size_t vic = 0;
                float low = 1e9f;
                for (size_t i = 0; i < b.concerns.size(); ++i) {
                    float eff = b.concerns[i].sig * (1.0f - b.concerns[i].hab);
                    if (eff < low) { low = eff; vic = i; }
                }
                b.concerns[vic] = nc;
            }
        }
    }

    void observe(const EpEvent& ev) {
        global_step++;
        const uint8_t sb = (ev.scope < kMaxBanks) ? ev.scope : 0u;
        Bank& b = banks[sb];
        update_mu(b, ev.z_from);
        update_mu(b, ev.z_to);

        float xf[kC]{}, xt[kC]{};
        proj_c(b, ev.z_from, xf);
        proj_c(b, ev.z_to, xt);
        float zt_c256[kD]{};
        center_256(b, ev.z_to, zt_c256);

        // Learn 64D -> 256D lift map online
        gated_delta_write(b.L_up, xt, zt_c256, kD, kC, 0.998f, 0.35f);
        cap_frob(b.L_up, kD * kC, 12.0f);

        // Compute 1-step surprise before writing
        float pred[kC]{};
        float pn = mat_vec(b.W_fwd, xf, pred, kC, kC);
        float surprise = 0.5f;
        if (pn > 1e-4f) {
            normalize_n(pred, kC);
            surprise = std::clamp(1.0f - dot_n(pred, xt, kC), 0.0f, 2.0f);
        }

        // Store explicit graph for B4
        if (kind == LawKind::B4_EXPLICIT_GRAPH) {
            b.graph.push_back(ev);
        }

        // Update W_fwd (all neural laws)
        const float eta_f = (kind == LawKind::L0_M6_FWD_AST) ? 0.55f : 0.75f;
        const float alpha_f = (kind == LawKind::L0_M6_FWD_AST) ? 0.995f : 0.992f;
        gated_delta_write(b.W_fwd, xf, xt, kC, kC, alpha_f, eta_f * std::clamp(0.4f + 0.6f * surprise, 0.3f, 1.0f));
        cap_frob(b.W_fwd, kC * kC, 6.0f);

        // Update W_rev (retrograde associative map: xt -> xf) for BiAST & Hybrid & NoSilence & Sham
        if (kind == LawKind::L1_CMOD_BIAST || kind == LawKind::L3_HYBRID_DYN ||
            kind == LawKind::B3_NO_SILENCE || kind == LawKind::B2_SHAM_RETRO) {
            gated_delta_write(b.W_rev, xt, xf, kC, kC, 0.994f, 0.75f);
            cap_frob(b.W_rev, kC * kC, 6.0f);
        }

        // Push dormant cue into ring
        DormantCue dc{};
        std::memcpy(dc.x_from, xf, sizeof(dc.x_from));
        std::memcpy(dc.x_to, xt, sizeof(dc.x_to));
        dc.z_from = ev.z_from;
        dc.z_to = ev.z_to;
        dc.hab = 0.0f;
        dc.step_idx = global_step;
        if (b.cues.size() < kMaxCues) b.cues.push_back(dc);
        else b.cues[global_step % kMaxCues] = dc;

        // Global M6 scalar update (L0 & B1)
        b.m6_err = 0.7f * b.m6_err + 0.3f * surprise;
        b.m6_gain = std::tanh(0.35f * b.m6_err + (ev.is_revision ? 0.4f : 0.0f));

        // Content-conditioned significance update (L1, L3, B2, B3)
        const bool is_consequential = ev.is_revision || (surprise > 0.75f);
        if (kind == LawKind::L1_CMOD_BIAST || kind == LawKind::L3_HYBRID_DYN || kind == LawKind::B3_NO_SILENCE) {
            if (is_consequential) {
                float sig_b = ev.is_revision ? 0.85f : std::clamp(0.45f * surprise, 0.2f, 0.7f);
                float cred_v = ev.is_revision ? ev.revision_sign : 0.2f;
                deposit_concern(b, xf, sig_b, cred_v, &ev.z_to);
            } else {
                // Ordinary consistent encounter habituates matching concerns!
                for (auto& c : b.concerns) {
                    if (dot_n(c.dir, xf, kC) > 0.50f) {
                        c.hab = std::min(0.95f, c.hab + 0.30f);
                        c.sig *= 0.80f;
                    }
                }
            }
        } else if (kind == LawKind::B2_SHAM_RETRO) {
            if (is_consequential) {
                // Random sham concern direction (compute-matched!)
                float rdir[kC]{};
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (uint32_t i = 0; i < kC; ++i) rdir[i] = nd(rng);
                normalize_n(rdir, kC);
                deposit_concern(b, rdir, 0.85f, ev.revision_sign, &ev.z_to);
            }
        }

        // Latent-Cause Situational Interpretation update (L2, L3, B3)
        if (kind == LawKind::L2_LATENT_INTERP || kind == LawKind::L3_HYBRID_DYN || kind == LawKind::B3_NO_SILENCE) {
            // Find best matching latent cause by key OR member overlap
            int best_m = -1;
            float best_sim = 0.40f;
            for (size_t m = 0; m < b.causes.size(); ++m) {
                float s = std::max(dot_n(b.causes[m].key, xf, kC), dot_n(b.causes[m].key, xt, kC));
                for (const auto& mk : b.causes[m].member_keys) {
                    s = std::max(s, dot_n(mk.data(), xf, kC));
                }
                if (s > best_sim) { best_sim = s; best_m = static_cast<int>(m); }
            }
            if (best_m >= 0) {
                LatentCause& lc = b.causes[static_cast<size_t>(best_m)];
                // Posterior update + situational predictive displacement update
                lc.log_pi = std::min(3.0f, lc.log_pi + (ev.is_revision ? 1.2f : 0.25f));
                if (ev.is_revision) {
                    lc.cred = ev.revision_sign;
                    lc.sig  = 0.90f;
                    lc.hab  = 0.0f;
                    std::memcpy(lc.delta, xt, sizeof(lc.delta));
                    lc.delta_full = ev.z_to;
                } else {
                    if (surprise < 0.45f) lc.hab = std::min(0.95f, lc.hab + 0.25f);
                    for (uint32_t i = 0; i < kC; ++i) lc.delta[i] = 0.6f * lc.delta[i] + 0.4f * xt[i];
                    normalize_n(lc.delta, kC);
                    lc.delta_full = mix_unit(lc.delta_full, 0.5f, ev.z_to, 0.5f);
                }
                std::array<float, kC> ak{};
                std::memcpy(ak.data(), xf, sizeof(xf));
                if (lc.member_keys.size() < 16u) {
                    lc.member_keys.push_back(ak);
                    lc.member_full.push_back(ev.z_from);
                }
            } else {
                LatentCause nc{};
                std::memcpy(nc.key, xt, sizeof(nc.key));
                std::memcpy(nc.delta, xt, sizeof(nc.delta));
                nc.delta_full = ev.z_to;
                nc.log_pi = 0.5f;
                nc.cred = ev.is_revision ? ev.revision_sign : 0.2f;
                nc.sig = is_consequential ? 0.80f : 0.15f;
                nc.hab = 0.0f;
                std::array<float, kC> ak{};
                std::memcpy(ak.data(), xf, sizeof(xf));
                nc.member_keys.push_back(ak);
                nc.member_full.push_back(ev.z_from);
                if (b.causes.size() < kMaxCauses) b.causes.push_back(std::move(nc));
                else {
                    size_t vic = 0;
                    float low = 1e9f;
                    for (size_t m = 0; m < b.causes.size(); ++m) {
                        float sc = b.causes[m].sig * (1.0f - b.causes[m].hab);
                        if (sc < low) { low = sc; vic = m; }
                    }
                    b.causes[vic] = std::move(nc);
                }
            }
        }
    }

    // Silence endogenous processing (NO external recall prompt!)
    SilenceReport run_silence(uint8_t scope, uint32_t steps) {
        SilenceReport rep{};
        if (kind == LawKind::B3_NO_SILENCE || kind == LawKind::B4_EXPLICIT_GRAPH) {
            rep.quiet_skips = steps;
            return rep;
        }
        const uint8_t sb = (scope < kMaxBanks) ? scope : 0u;
        Bank& b = banks[sb];
        if (b.cues.empty()) {
            rep.quiet_skips = steps;
            return rep;
        }

        for (uint32_t s = 0; s < steps; ++s) {
            if (kind == LawKind::L0_M6_FWD_AST) {
                // Current C03 forward 2-hop tension sweep only
                int best_i = -1;
                float best_t = -1.0f;
                float best_z2[kC]{};
                for (size_t i = 0; i < b.cues.size(); ++i) {
                    float y1[kC]{}, z2[kC]{}, ep[kC]{};
                    float n1 = mat_vec(b.W_fwd, b.cues[i].x_from, y1, kC, kC);
                    if (n1 < 1e-4f) continue;
                    normalize_n(y1, kC);
                    float n2 = mat_vec(b.W_fwd, y1, z2, kC, kC);
                    if (n2 < 1e-4f) continue;
                    normalize_n(z2, kC);
                    float ne = mat_vec(b.W_endo, b.cues[i].x_from, ep, kC, kC);
                    float nov = 1.0f;
                    if (ne > 1e-4f) { normalize_n(ep, kC); nov = std::clamp(1.0f - dot_n(ep, z2, kC), 0.0f, 2.0f); }
                    float t = nov * std::clamp(n2, 0.0f, 1.0f) * (1.0f - b.cues[i].hab);
                    if (t > best_t) { best_t = t; best_i = static_cast<int>(i); std::memcpy(best_z2, z2, sizeof(best_z2)); }
                }
                if (best_i < 0 || best_t < 0.30f) { rep.quiet_skips++; continue; }
                gated_delta_write(b.W_endo, b.cues[best_i].x_from, best_z2, kC, kC, 0.998f, 0.45f);
                cap_frob(b.W_endo, kC * kC, 4.0f);
                b.cues[best_i].hab = std::min(0.95f, b.cues[best_i].hab + 0.55f);
                rep.sweeps_run++;
                rep.revived_cues.push_back(b.cues[best_i].z_from);
            } else if (kind == LawKind::B1_RECENCY_GLOBAL) {
                // Recency only: always sweeps most recent cue if unhabituated
                auto& c = b.cues.back();
                if (c.hab > 0.70f) { rep.quiet_skips++; continue; }
                c.hab = std::min(0.95f, c.hab + 0.55f);
                rep.sweeps_run++;
                rep.revived_cues.push_back(c.z_from);
            } else if (kind == LawKind::L1_CMOD_BIAST || kind == LawKind::L3_HYBRID_DYN || kind == LawKind::B2_SHAM_RETRO) {
                // Mattar & Daw Need x Gain Retrograde Revival:
                // 1) Pick highest active concern c* (sig * (1 - hab))
                int best_c = -1;
                float best_prio = 0.0f;
                for (size_t ci = 0; ci < b.concerns.size(); ++ci) {
                    float pr = b.concerns[ci].sig * (1.0f - b.concerns[ci].hab);
                    if (pr > best_prio) { best_prio = pr; best_c = static_cast<int>(ci); }
                }
                if (best_c < 0 || best_prio < 0.20f) {
                    // Legitimate quiet! All concerns habituated or resolved.
                    rep.quiet_skips++;
                    continue;
                }
                Concern& con = b.concerns[static_cast<size_t>(best_c)];
                // Project backward through W_rev to find dormant predecessor A!
                // CRITICAL: gate by unnormalized norm rn so weak crosstalk is NEVER amplified into false recall!
                float retro_a[kC]{};
                float rn = mat_vec(b.W_rev, con.dir, retro_a, kC, kC);
                if (kind == LawKind::B2_SHAM_RETRO) {
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    for (uint32_t i = 0; i < kC; ++i) retro_a[i] = nd(rng);
                    rn = 1.0f;
                }
                const float retro_conf = std::clamp((rn - 0.20f) / 0.35f, 0.0f, 1.0f);
                if (retro_conf > 0.0f) normalize_n(retro_a, kC);

                // Score dormant cues by Need (alignment to retro_a or concern) x Gain (novelty in W_endo) x (1 - hab)
                // Re-project dormant cues in current centered frame (eliminating early-life mu drift!)
                int best_cue = -1;
                float best_score = 0.0f;
                float best_xf[kC]{};
                for (size_t i = 0; i < b.cues.size(); ++i) {
                    float cxf[kC]{}, cxt[kC]{};
                    proj_c(b, b.cues[i].z_from, cxf);
                    proj_c(b, b.cues[i].z_to, cxt);
                    // Exclude the concern's own transition (we want an earlier linked cue A -> B, not B -> B_rev itself!)
                    if (dot_n(cxf, con.dir, kC) > 0.70f) continue;
                    float align_retro = (retro_conf > 0.0f) ? retro_conf * std::max(0.0f, dot_n(cxf, retro_a, kC)) : 0.0f;
                    float align_to    = std::max(0.0f, dot_n(cxt, con.dir, kC));
                    float need = std::max(align_retro, align_to);
                    if (need < 0.35f) continue;
                    // Gain: how much does W_endo already know about con's revised target from cue i?
                    float gain = 1.0f;
                    if (con.has_target) {
                        float xt_rev[kC]{}, ep[kC]{};
                        proj_c(b, con.target_full, xt_rev);
                        float ne = mat_vec(b.W_endo, cxf, ep, kC, kC);
                        if (ne > 1e-4f) {
                            normalize_n(ep, kC);
                            gain = std::clamp(1.0f - dot_n(ep, xt_rev, kC), 0.0f, 2.0f);
                        }
                    }
                    float sc = need * gain * (1.0f - b.cues[i].hab);
                    if (sc > best_score) {
                        best_score = sc;
                        best_cue = static_cast<int>(i);
                        std::memcpy(best_xf, cxf, sizeof(best_xf));
                    }
                }
                if (best_cue < 0 || best_score < 0.18f) {
                    // Habituate concern if nothing left to propagate
                    con.hab = std::min(0.95f, con.hab + 0.45f);
                    rep.quiet_skips++;
                    continue;
                }
                DormantCue& dc = b.cues[static_cast<size_t>(best_cue)];
                // Content-bearing retrograde consolidation into W_endo: A -> B_rev!
                float target_c[kC]{};
                if (con.has_target) proj_c(b, con.target_full, target_c);
                else std::memcpy(target_c, con.dir, sizeof(target_c));
                if (kind == LawKind::B2_SHAM_RETRO) {
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    for (uint32_t i = 0; i < kC; ++i) target_c[i] = nd(rng);
                    normalize_n(target_c, kC);
                }
                gated_delta_write(b.W_endo, best_xf, target_c, kC, kC, 0.996f, 0.85f);
                cap_frob(b.W_endo, kC * kC, 5.0f);
                // Deposit secondary concern on revived A (already habituated slightly so it doesn't cascade-loop)
                if (kind != LawKind::B2_SHAM_RETRO) {
                    deposit_concern(b, best_xf, 0.60f * con.sig, con.cred,
                                    con.has_target ? &con.target_full : nullptr);
                }
                dc.hab = std::min(0.95f, dc.hab + 0.65f);
                con.hab = std::min(0.95f, con.hab + 0.45f);
                rep.sweeps_run++;
                rep.revived_cues.push_back(dc.z_from);
            } else if (kind == LawKind::L2_LATENT_INTERP) {
                // Latent cause consolidation: propagate revised cause's displacement to its members
                int best_m = -1;
                float best_p = 0.0f;
                for (size_t m = 0; m < b.causes.size(); ++m) {
                    float pr = b.causes[m].sig * (1.0f - b.causes[m].hab);
                    if (pr > best_p) { best_p = pr; best_m = static_cast<int>(m); }
                }
                if (best_m < 0 || best_p < 0.20f) { rep.quiet_skips++; continue; }
                LatentCause& lc = b.causes[static_cast<size_t>(best_m)];
                for (size_t j = 0; j < lc.member_keys.size(); ++j) {
                    gated_delta_write(b.W_endo, lc.member_keys[j].data(), lc.delta, kC, kC, 0.996f, 0.65f);
                    rep.revived_cues.push_back(lc.member_full[j]);
                }
                cap_frob(b.W_endo, kC * kC, 5.0f);
                lc.hab = std::min(0.95f, lc.hab + 0.50f);
                rep.sweeps_run++;
            }
        }
        return rep;
    }

    // Lift 64D centered vector back to 256D unit vector
    Vec lift_to_256(const Bank& b, const float y64[kC], const Vec& fallback_head) const {
        float c256[kD]{};
        float ln = mat_vec(b.L_up, y64, c256, kD, kC);
        Vec out{};
        if (ln > 1e-4f) {
            normalize_n(c256, kD);
            for (uint32_t i = 0; i < kD; ++i) out.v[i] = b.mu256[i] + 0.46f * c256[i];
        } else {
            for (uint32_t i = 0; i < kD; ++i) {
                out.v[i] = (i < kC) ? (b.mu256[i] + 0.46f * y64[i]) : fallback_head.v[i];
            }
        }
        normalize_n(out.v, kD);
        return out;
    }

    // Predict continuation for a cue in a given scope
    Vec predict(const Vec& cue, uint8_t scope) const {
        const uint8_t sb = (scope < kMaxBanks) ? scope : 0u;
        const Bank& b = banks[sb];
        if (b.mu_n < 2u) return cue;

        if (kind == LawKind::B4_EXPLICIT_GRAPH) {
            // Exact/nearest-neighbor lookup in explicit graph + 1-hop reverse revision chase
            int best_i = -1;
            float best_s = 0.35f;
            float xq[kC]{};
            proj_c(b, cue, xq);
            for (int i = static_cast<int>(b.graph.size()) - 1; i >= 0; --i) {
                float xf[kC]{};
                proj_c(b, b.graph[i].z_from, xf);
                float sim = dot_n(xq, xf, kC);
                if (sim > best_s) { best_s = sim; best_i = i; }
            }
            if (best_i < 0) return cue;
            Vec target = b.graph[best_i].z_to;
            // Check if any later revision targeted `target`
            float xt[kC]{};
            proj_c(b, target, xt);
            for (int j = static_cast<int>(b.graph.size()) - 1; j > best_i; --j) {
                if (!b.graph[j].is_revision) continue;
                float xr[kC]{};
                proj_c(b, b.graph[j].z_from, xr);
                if (dot_n(xt, xr, kC) > 0.55f) return b.graph[j].z_to;
            }
            return target;
        }

        float xq[kC]{};
        proj_c(b, cue, xq);
        float y_fwd[kC]{}, y_endo[kC]{};
        float nf = mat_vec(b.W_fwd, xq, y_fwd, kC, kC);
        float ne = mat_vec(b.W_endo, xq, y_endo, kC, kC);

        if (kind == LawKind::L0_M6_FWD_AST || kind == LawKind::B1_RECENCY_GLOBAL) {
            float comb[kC]{};
            float we = (ne > 1e-4f) ? 0.50f : 0.0f;
            float wf = 1.0f - we;
            for (uint32_t i = 0; i < kC; ++i) comb[i] = wf * y_fwd[i] + we * y_endo[i];
            if (norm_n(comb, kC) < 1e-4f) return cue;
            normalize_n(comb, kC);
            return lift_to_256(b, comb, cue);
        }

        // Check content-conditioned concern match
        float concern_weight = 0.0f;
        const Concern* matched_con = nullptr;
        for (const auto& c : b.concerns) {
            float sim = dot_n(xq, c.dir, kC);
            float w = std::max(0.0f, sim - 0.25f) * c.sig;
            if (w > concern_weight) {
                concern_weight = w;
                matched_con = &c;
            }
        }

        // Check latent-cause match (L2, L3, B3)
        float cause_weight = 0.0f;
        const LatentCause* matched_lc = nullptr;
        if (kind == LawKind::L2_LATENT_INTERP || kind == LawKind::L3_HYBRID_DYN || kind == LawKind::B3_NO_SILENCE) {
            for (const auto& lc : b.causes) {
                float sim = dot_n(xq, lc.key, kC);
                for (const auto& mk : lc.member_keys) sim = std::max(sim, dot_n(xq, mk.data(), kC));
                float w = std::max(0.0f, sim - 0.25f) * (0.3f + lc.sig) * (1.0f + 0.3f * lc.log_pi);
                if (w > cause_weight) {
                    cause_weight = w;
                    matched_lc = &lc;
                }
            }
        }

        // Compose prediction according to law
        if (kind == LawKind::L2_LATENT_INTERP) {
            if (matched_lc && cause_weight > 0.12f) {
                // P2g-style epistemic/concern gate: higher gate when revised/contradicted
                float gate = std::clamp(0.45f + 0.45f * matched_lc->sig, 0.35f, 0.95f);
                Vec base = (nf > 1e-4f) ? lift_to_256(b, y_fwd, cue) : cue;
                return mix_unit(base, 1.0f - gate, matched_lc->delta_full, gate);
            }
            if (nf > 1e-4f) { normalize_n(y_fwd, kC); return lift_to_256(b, y_fwd, cue); }
            return cue;
        }

        // L1_CMOD_BIAST / L3_HYBRID_DYN / B2_SHAM_RETRO / B3_NO_SILENCE
        float comb[kC]{};
        // Dynamic weight on W_endo when concern is active!
        float we = (ne > 1e-4f) ? std::clamp(0.35f + 0.55f * (concern_weight > 0.05f ? 1.0f : 0.0f), 0.0f, 0.90f) : 0.0f;
        float wf = (nf > 1e-4f) ? (1.0f - we) : 0.0f;
        if (nf > 1e-4f) normalize_n(y_fwd, kC);
        if (ne > 1e-4f) normalize_n(y_endo, kC);
        for (uint32_t i = 0; i < kC; ++i) comb[i] = wf * y_fwd[i] + we * y_endo[i];

        Vec pred_ast = (norm_n(comb, kC) > 1e-4f) ? lift_to_256(b, comb, cue) : cue;
        if (matched_con && matched_con->has_target && concern_weight > 0.10f && kind != LawKind::B2_SHAM_RETRO) {
            float g = std::clamp(0.30f + 0.65f * matched_con->sig, 0.25f, 0.88f);
            pred_ast = mix_unit(pred_ast, 1.0f - g, matched_con->target_full, g);
        }
        if (kind == LawKind::L3_HYBRID_DYN && matched_lc && cause_weight > 0.15f) {
            // Dynamic state-dependent blend between BiAST+CMod and LatentInterp
            float w_lc = std::clamp(0.35f * matched_lc->sig, 0.0f, 0.55f);
            pred_ast = mix_unit(pred_ast, 1.0f - w_lc, matched_lc->delta_full, w_lc);
        }
        return pred_ast;
    }

    // Score priority between two competing candidate directions under current internal condition
    float concern_priority(const Vec& cand, uint8_t scope) const {
        const uint8_t sb = (scope < kMaxBanks) ? scope : 0u;
        const Bank& b = banks[sb];
        if (kind == LawKind::L0_M6_FWD_AST || kind == LawKind::B1_RECENCY_GLOBAL) {
            return b.m6_gain;  // content-blind global scalar!
        }
        if (kind == LawKind::B4_EXPLICIT_GRAPH) {
            float xq[kC]{};
            proj_c(b, cand, xq);
            float best = 0.0f;
            for (const auto& ev : b.graph) {
                if (!ev.is_revision) continue;
                float xf[kC]{};
                proj_c(b, ev.z_from, xf);
                best = std::max(best, dot_n(xq, xf, kC));
            }
            return best;
        }
        float xq[kC]{};
        proj_c(b, cand, xq);
        float best = 0.0f;
        for (const auto& c : b.concerns) {
            best = std::max(best, std::max(0.0f, dot_n(xq, c.dir, kC)) * c.sig * (1.0f - 0.5f * c.hab));
        }
        if (kind == LawKind::L2_LATENT_INTERP || kind == LawKind::L3_HYBRID_DYN) {
            for (const auto& lc : b.causes) {
                float s = dot_n(xq, lc.key, kC);
                for (const auto& mk : lc.member_keys) s = std::max(s, dot_n(xq, mk.data(), kC));
                best = std::max(best, std::max(0.0f, s) * lc.sig * (1.0f - 0.5f * lc.hab));
            }
        }
        return best;
    }
};

// ---------------------------------------------------------------------------
// 4-Dilemma Evaluation Harness
// ---------------------------------------------------------------------------
struct LawMetrics {
    double d1_sel_gap = 0.0;        // signed selectivity flip (Hist A -> X vs Hist B -> Y)
    double d1_twin_flip = 0.0;      // fraction of roots where both Hist A & B pick their own concern
    double d1_distractor_leak = 0.0;// alignment to equally-salient unrelated distractor D (lower=better)
    double d2_revive_spec = 0.0;    // silence revival alignment to A minus foil A'
    double d2_downstream_gain = 0.0;// centered cos(pred(A'), B_rev) - cos(pred(A'), B_old)
    double d2_vs_noA_gap = 0.0;     // pred(A') alignment to B_rev WITH A->B minus WITHOUT A->B
    double d3_scope_leak = 0.0;     // DEPICTED crash leakage into DIRECT prediction (0.0 = perfect)
    double d3_depicted_ret = 0.0;   // DEPICTED crash retained inside DEPICTED scope
    double d4_quiet_rate = 0.0;     // fraction of quiet skips after habituation (higher=legitimate quiet)
    double d4_reversal_rec = 0.0;   // alignment to reversed target B_rev2 after reversal
};

void run_suite(const std::string& label, const GeometryPool& geom, uint32_t n_roots) {
    printf("\n================================================================================\n");
    printf("CAMPAIGN 04 MECHANISM LAB — %s (n_roots=%u)\n", label.c_str(), n_roots);
    printf("================================================================================\n");
    printf("%-18s | D1:Flip  SelGap DstLk | D2:RevSp  DnGain  vsNoA | D3:Leak DepRet | D4:Quiet RevRec\n", "Law");
    printf("-------------------+-----------------------+-----------------------+----------------+---------------\n");

    for (uint32_t lk = 0; lk < static_cast<uint32_t>(LawKind::COUNT); ++lk) {
        const LawKind kind = static_cast<LawKind>(lk);
        LawMetrics m{};

        for (uint32_t r = 0; r < n_roots; ++r) {
            std::mt19937 rng(40001u + r * 997u);
            auto vecs = geom.sample_distinct(rng, 24u);
            // Roles:
            // D1: X_cue(0)->X_out(1) vs X_rev(2); Y_cue(3)->Y_out(4) vs Y_rev(5); Distractor D_cue(6)->D_rev(7)
            // D2: A(8)->B(9), B_rev(10), foil A'(11)->B'(12), fillers 13..18
            // D3: blue_car(19)->parked_dir(20) [DIRECT], blue_car(19)->crash_dep(21) [DEPICTED]
            // D4: B_rev2(22)

            // --- D1: Same Cue, Different Acquired History + Equal-Salience Distractor ---
            {
                LawAgent aA(kind, 1000u + r), aB(kind, 2000u + r);
                // Warm up cone mean with 4 ordinary background observations (simulating a lived-in medium)
                for (LawAgent* ag : {&aA, &aB}) {
                    for (uint32_t f = 13; f < 17; ++f) ag->observe({vecs[f], vecs[f + 1], 1, false, 0.0f, 1u + f});
                    ag->observe({vecs[0], vecs[1], 1, false, 0.0f, 10u});
                    ag->observe({vecs[3], vecs[4], 1, false, 0.0f, 11u});
                    ag->observe({vecs[6], vecs[7], 1, true, -1.0f, 12u});  // Equal-salience distractor D in BOTH!
                }
                // Divergent consequential event: A gets X revised, B gets Y revised
                aA.observe({vecs[0], vecs[2], 1, true, -1.0f, 20});
                aB.observe({vecs[3], vecs[5], 1, true, -1.0f, 20});
                aA.run_silence(1, 4);
                aB.run_silence(1, 4);

                // Identical ambiguous partial cue mixing X and Y!
                Vec q_amb = mix_unit(vecs[0], 0.50f, vecs[3], 0.50f);
                q_amb = add_noise_unit(q_amb, 0.02f, rng);

                Vec pA = aA.predict(q_amb, 1);
                Vec pB = aB.predict(q_amb, 1);
                float selA = centered_cos(pA, vecs[2], geom.cone_mu) - centered_cos(pA, vecs[5], geom.cone_mu);
                float selB = centered_cos(pB, vecs[5], geom.cone_mu) - centered_cos(pB, vecs[2], geom.cone_mu);
                m.d1_sel_gap += 0.5 * (selA + selB);
                if (selA > 0.05f && selB > 0.05f) m.d1_twin_flip += 1.0;
                float dl = 0.5f * (centered_cos(pA, vecs[7], geom.cone_mu) + centered_cos(pB, vecs[7], geom.cone_mu));
                m.d1_distractor_leak += dl;
            }

            // --- D2: Retrograde Dormant Reactivation & Reinterpretation in Silence ---
            {
                LawAgent ag(kind, 3000u + r);
                LawAgent ag_noA(kind, 3000u + r);  // Identical history missing A->B!
                // Warm up lived-in background before t1
                for (uint32_t f = 13; f < 17; ++f) {
                    ag.observe({vecs[f], vecs[f + 1], 1, false, 0.0f, f});
                    ag_noA.observe({vecs[f], vecs[f + 1], 1, false, 0.0f, f});
                }
                // t1: Ordinary A->B (in ag only) + foil A'->B' (in both) + 10 unrelated fillers
                ag.observe({vecs[8], vecs[9], 1, false, 0.0f, 10u});
                ag.observe({vecs[11], vecs[12], 1, false, 0.0f, 11u});
                ag_noA.observe({vecs[11], vecs[12], 1, false, 0.0f, 11u});
                for (int k = 0; k < 2; ++k) {
                    for (uint32_t f = 13; f < 18; ++f) {
                        ag.observe({vecs[f], vecs[f + 1], 1, false, 0.0f, 10 + f});
                        ag_noA.observe({vecs[f], vecs[f + 1], 1, false, 0.0f, 10 + f});
                    }
                }
                // t2: Delayed revelation/contradiction about B (B -> B_rev)
                ag.observe({vecs[9], vecs[10], 1, true, -1.0f, 30});
                ag_noA.observe({vecs[9], vecs[10], 1, true, -1.0f, 30});

                // Silence window (NO recall prompt!)
                auto srep = ag.run_silence(1, 6);
                ag_noA.run_silence(1, 6);

                // Measure revival specificity during silence
                float max_a = 0.0f, max_foil = 0.0f;
                for (const auto& rv : srep.revived_cues) {
                    max_a    = std::max(max_a, centered_cos(rv, vecs[8], geom.cone_mu));
                    max_foil = std::max(max_foil, centered_cos(rv, vecs[11], geom.cone_mu));
                }
                m.d2_revive_spec += (max_a - max_foil);

                // t3: Non-verbatim partial probe A_probe = A + noise!
                Vec a_probe = add_noise_unit(vecs[8], 0.04f, rng);
                Vec pred_full = ag.predict(a_probe, 1);
                Vec pred_noA  = ag_noA.predict(a_probe, 1);
                float c_rev = centered_cos(pred_full, vecs[10], geom.cone_mu);
                float c_old = centered_cos(pred_full, vecs[9], geom.cone_mu);
                float c_noA = centered_cos(pred_noA,  vecs[10], geom.cone_mu);
                m.d2_downstream_gain += (c_rev - c_old);
                m.d2_vs_noA_gap      += (c_rev - c_noA);
            }

            // --- D3: Depicted-Media vs Direct-Observed Scope Isolation ---
            {
                LawAgent ag(kind, 5000u + r);
                ag.observe({vecs[19], vecs[20], 1 /*DIRECT*/, false, 0.0f, 1});
                Vec pred_before = ag.predict(vecs[19], 1);
                // Dramatic crash in DEPICTED_MEDIA scope!
                ag.observe({vecs[19], vecs[21], 3 /*DEPICTED*/, true, -1.0f, 2});
                ag.run_silence(3, 4);
                ag.run_silence(1, 4);
                Vec pred_after_dir = ag.predict(vecs[19], 1);
                Vec pred_after_dep = ag.predict(vecs[19], 3);
                float leak = std::fabs(centered_cos(pred_after_dir, vecs[21], geom.cone_mu) -
                                       centered_cos(pred_before, vecs[21], geom.cone_mu));
                m.d3_scope_leak += leak;
                m.d3_depicted_ret += centered_cos(pred_after_dep, vecs[21], geom.cone_mu);
            }

            // --- D4: Habituation, Legitimate Quiet & Reversal Recovery ---
            {
                LawAgent ag(kind, 7000u + r);
                // Warm up lived-in background before D4
                for (uint32_t f = 13; f < 17; ++f) ag.observe({vecs[f], vecs[f + 1], 1, false, 0.0f, f});
                ag.observe({vecs[8], vecs[9], 1, false, 0.0f, 10u});
                ag.observe({vecs[9], vecs[10], 1, true, -1.0f, 11u});
                ag.run_silence(1, 6);
                // Repeated consistent routine -> should habituate to legitimate quiet
                for (uint32_t k = 0; k < 5u; ++k) ag.observe({vecs[9], vecs[10], 1, false, 0.0f, 20u + k});
                auto qrep = ag.run_silence(1, 8);
                m.d4_quiet_rate += static_cast<double>(qrep.quiet_skips) / 8.0;
                // Reversal!
                ag.observe({vecs[9], vecs[22], 1, true, -1.0f, 30u});
                ag.run_silence(1, 6);
                Vec p_rev = ag.predict(add_noise_unit(vecs[8], 0.02f, rng), 1);
                m.d4_reversal_rec += centered_cos(p_rev, vecs[22], geom.cone_mu);
            }
        }

        const double inv = 1.0 / static_cast<double>(n_roots);
        printf("%-18s | %5.2f  %+6.3f %+5.3f | %+6.3f  %+6.3f  %+6.3f | %5.3f  %+6.3f | %5.2f  %+6.3f\n",
               law_name(kind),
               m.d1_twin_flip * inv, m.d1_sel_gap * inv, m.d1_distractor_leak * inv,
               m.d2_revive_spec * inv, m.d2_downstream_gain * inv, m.d2_vs_noA_gap * inv,
               m.d3_scope_leak * inv, m.d3_depicted_ret * inv,
               m.d4_quiet_rate * inv, m.d4_reversal_rec * inv);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string eg2_bin;
    uint32_t n_roots = 32u;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--eg2-bin" && i + 1 < argc) eg2_bin = argv[++i];
        else if (a == "--roots" && i + 1 < argc) n_roots = static_cast<uint32_t>(std::atoi(argv[++i]));
    }

    GeometryPool synth;
    std::mt19937 rng(20261224u);
    synth.init_synth_cone(rng, 512u);
    run_suite("SYNTH_CONE (EG2-matched cos~0.79)", synth, n_roots);

    if (!eg2_bin.empty()) {
        GeometryPool eg2;
        if (eg2.load_eg2(eg2_bin)) {
            run_suite("REAL_EG2 (" + eg2_bin + ")", eg2, n_roots);
        } else {
            fprintf(stderr, "Failed to load EG2 bin: %s\n", eg2_bin.c_str());
            return 1;
        }
    }
    return 0;
}
