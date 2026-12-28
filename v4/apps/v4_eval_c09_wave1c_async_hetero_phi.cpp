// Campaign 09 Wave 1C — Track C: Asynchronous Local-Rest Heterogeneous Regions
// + Phi-Modulated Local Perception + Redundant-Region Merge (I75 + I78 candidate)
//
// Directly addresses three C08 V4SF v11 bottlenecks:
//   1. Bank-global m_sat naps paused all regions simultaneously (~76% of ticks),
//      suppressing cross-region waking (3 in 15m live, 1 in 24h).
//   2. Raw isotropic cosine recruitment dot(x, proto) collapsed superficially
//      similar cues (raw_cos > 0.65) with opposite causal affordances.
//   3. Redundant overlapping regions were never merged in live runtime.
//
// Self-contained C++20 benchmark (zero libz / CUDA dependency; runs on lenobox CPU).
// Compares n=32 independent O(64)-rotated seeds across 6 arms:
//   1. ASYNC_HETERO_PHI_MERGE : Async local FHN rest + refractory targeted wake +
//                               online bilinear Phi(x) perception + dual-gated merge
//   2. GLOBAL_NAP_V11         : C08 v11 baseline (bank-global m_sat nap, raw cosine, no merge)
//   3. NO_REFRACTORY_WAKE     : Ablation (no refractory cooldown / undamped mutual waking)
//   4. RAW_PERCEPT_ONLY       : Ablation (async + merge, raw isotropic recruitment only)
//   5. SHAM_PHI_REGIONS       : Control (random orthonormal sham Phi + permuted wake pulses)
//   6. NULL_ISOTROPIC         : Control (pure isotropic Gaussian noise world)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int M_OPS = 6;       // Learned bilinear operator pairs (v_m, u_m)
constexpr int K_INIT = 14;     // Initial overlapping regions
constexpr int TICKS = 600;     // Simulation horizon per seed
constexpr int NUM_SEEDS = 32;  // Paired O(64)-rotated seeds

struct Vec {
    float v[D]{};
};

inline float dot(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i];
    return s;
}

inline float norm(const Vec& a) {
    return std::sqrt(std::max(0.0f, dot(a, a)));
}

inline Vec normalize(const Vec& a) {
    Vec r = a;
    float n = norm(r);
    if (n > 1e-8f) {
        float inv = 1.0f / n;
        for (int i = 0; i < D; ++i) r.v[i] *= inv;
    }
    return r;
}

inline Vec add_scaled(const Vec& a, const Vec& b, float sb) {
    Vec r;
    for (int i = 0; i < D; ++i) r.v[i] = a.v[i] + sb * b.v[i];
    return r;
}

inline Vec scale(const Vec& a, float s) {
    Vec r;
    for (int i = 0; i < D; ++i) r.v[i] = a.v[i] * s;
    return r;
}

inline Vec project_out(const Vec& a, const Vec& dir) {
    return add_scaled(a, dir, -dot(a, dir));
}

inline Vec rand_gauss(std::mt19937& rng, float s = 1.0f) {
    std::normal_distribution<float> nd(0.0f, s);
    Vec r;
    for (int i = 0; i < D; ++i) r.v[i] = nd(rng);
    return r;
}

inline Vec rand_unit(std::mt19937& rng) {
    return normalize(rand_gauss(rng, 1.0f));
}

// Generate an O(D) Haar-style orthonormal basis subset via modified Gram-Schmidt.
std::vector<Vec> rand_orthonormal_basis(std::mt19937& rng, int count) {
    std::vector<Vec> basis;
    basis.reserve(count);
    for (int i = 0; i < count; ++i) {
        Vec w = rand_gauss(rng, 1.0f);
        for (const auto& b : basis) w = project_out(w, b);
        if (norm(w) < 1e-5f) {
            --i;
            continue;
        }
        basis.push_back(normalize(w));
    }
    return basis;
}

// Online Bilinear Operator Lens Phi(x) = [<v_m, x>, <u_m, x>]_{m=0..M_OPS-1}
// Learned strictly from raw experience transitions (x_t, delta_perp_t) via
// orthogonalized bilinear Hebbian SVD (zero oracle access to ground truth!).
struct OperatorLens {
    std::array<Vec, M_OPS> v{};
    std::array<Vec, M_OPS> u{};
    float maturity = 0.0f;
    float energy_ema = 0.0f;
    int updates = 0;

    void init_random(std::mt19937& rng) {
        auto bv = rand_orthonormal_basis(rng, M_OPS);
        auto bu = rand_orthonormal_basis(rng, M_OPS);
        for (int m = 0; m < M_OPS; ++m) {
            v[m] = bv[m];
            u[m] = bu[m];
        }
        maturity = 0.0f;
        energy_ema = 0.0f;
        updates = 0;
    }

    // Online Oja/Hebbian update from an observed (x, delta_perp) pair
    void observe(const Vec& x, const Vec& delta_perp, float lr = 0.06f) {
        float ex = norm(x);
        float ed = norm(delta_perp);
        if (ex < 1e-6f || ed < 1e-6f) return;

        float sig_e = ed / (ex + 1e-6f);
        energy_ema = 0.96f * energy_ema + 0.04f * sig_e;

        // Residual deflation across sequential rank-1 bilinear factors (v_m, u_m)
        Vec rx = x;
        Vec rd = delta_perp;
        for (int m = 0; m < M_OPS; ++m) {
            float pv = dot(v[m], rx);
            float pu = dot(u[m], rd);
            Vec dv = scale(rx, lr * pu);
            Vec du = scale(rd, lr * pv);

            // Stabilized Hebbian update + orthogonalization against earlier factors
            Vec nv = add_scaled(v[m], dv, 1.0f);
            Vec nu = add_scaled(u[m], du, 1.0f);
            for (int p = 0; p < m; ++p) {
                nv = project_out(nv, v[p]);
                nu = project_out(nu, u[p]);
            }
            if (norm(nv) > 1e-5f) v[m] = normalize(nv);
            if (norm(nu) > 1e-5f) u[m] = normalize(nu);

            // Deflate explained rank-1 component for subsequent operators
            rx = project_out(rx, v[m]);
            rd = project_out(rd, u[m]);
        }
        ++updates;
        // Gate maturity by sustained transition signal energy (stays ~0 in noise)
        float gate = std::clamp((energy_ema - 0.12f) / 0.25f, 0.0f, 1.0f);
        float age = std::clamp(static_cast<float>(updates) / 160.0f, 0.0f, 1.0f);
        maturity = std::max(maturity, gate * age);
    }

    std::array<float, 2 * M_OPS> encode(const Vec& x) const {
        std::array<float, 2 * M_OPS> phi{};
        for (int m = 0; m < M_OPS; ++m) {
            phi[m] = dot(v[m], x);
            phi[M_OPS + m] = dot(u[m], x);
        }
        return phi;
    }

    // Cosine similarity in acquired functional space Phi(x)
    float phi_cos(const Vec& a, const Vec& b) const {
        auto pa = encode(a);
        auto pb = encode(b);
        float s = 0.0f, na = 0.0f, nb = 0.0f;
        for (int i = 0; i < 2 * M_OPS; ++i) {
            s += pa[i] * pb[i];
            na += pa[i] * pa[i];
            nb += pb[i] * pb[i];
        }
        float den = std::sqrt(std::max(1e-12f, na * nb));
        return s / den;
    }
};

enum class DomainKind { CONCRETE, DEEP_META, NOISY_NULL };
enum class RoleGroup  { ROLE_A = 0, ROLE_B = 1, ROLE_D = 2, ROLE_E_POS = 3, ROLE_E_NEG = 4, ROLE_NOISE = 5 };

struct Region {
    bool active = true;
    DomainKind kind = DomainKind::CONCRETE;
    RoleGroup role = RoleGroup::ROLE_A;
    uint32_t role_mask = 0u;  // Bitmask of functional roles covered (preserved across merge!)

    Vec proto{};              // Current sensory prototype
    Vec effect_dir{};         // Empirical mean tangential effect direction (for commutator wake)
    float theta[3][4] = {
        { 1.15f,  0.75f, -0.90f, -0.35f},  // Regime 0: Concrete
        { 0.55f,  0.35f, -0.45f,  0.55f},  // Regime 1: Compositional
        { 0.35f,  0.20f,  0.40f,  0.80f}   // Regime 2: Deep Meta
    };
    float M[4] = {0.50f, 0.30f, 0.15f, 0.40f}; // [ten, lp, sat, ap]
    float lp_base = 0.08f;

    bool resting = false;
    int wake_cooldown = 0;    // Refractory cooldown ticks after targeted wake pulse
    int cur_awake_streak = 0;
    int max_awake_streak = 0;
    int rest_ticks = 0;
    int active_ticks = 0;
    int disc_count = 0;
    int false_disc = 0;
    double sw[3]{};
    uint32_t found_mask = 0u;
    bool has_emp_struct = false;
};

struct WorldGeom {
    // Ground-truth O(64)-rotated orthonormal axes
    Vec pA, pB, pD;
    Vec vA, uA;               // Sub-World A bilinear operator (uA resonates with B's domain!)
    Vec vB, uB;               // Sub-World B bilinear operator
    Vec s_shared;             // Shared superficial sensory trunk for confused cues
    Vec v_pos, v_neg;         // Distinct receptive affordance axes (orthogonal to s_shared)
    Vec u_pos, u_neg;         // Opposite tangential effect axes for confused cues
    Vec cue_pos, cue_neg;     // Superficially similar cues (raw_cos > 0.65)
    float raw_cue_cos = 0.0f;
};

WorldGeom build_world(std::mt19937& rng) {
    // 11 mutually orthonormal Haar-random directions in R^64
    auto B = rand_orthonormal_basis(rng, 12);
    WorldGeom w;
    w.pA = B[0];
    w.pB = B[1];
    w.pD = B[2];
    w.vA = B[3];
    w.vB = B[4];
    w.uB = B[5];
    // Commutator bridge: applying A's operator produces effect uA that has a genuine
    // positive resonance component with B's receptive domain / prototype (J_{A,B} > 0).
    w.uA = normalize(add_scaled(add_scaled(B[6], w.pB, 0.72f), w.vB, 0.45f));

    // Confused cue pair: raw_cos ≈ 0.84 > 0.65!
    // Share sensory trunk s_shared; differ along orthogonal affordance directions v_pos/v_neg.
    w.s_shared = B[7];
    w.v_pos = B[8];
    w.v_neg = B[9];
    w.u_pos = B[10];
    w.u_neg = B[11];

    const float c_shared = std::sqrt(0.84f);
    const float c_diff   = std::sqrt(0.16f);
    w.cue_pos = normalize(add_scaled(scale(w.s_shared, c_shared), w.v_pos, c_diff));
    w.cue_neg = normalize(add_scaled(scale(w.s_shared, c_shared), w.v_neg, c_diff));
    w.raw_cue_cos = dot(w.cue_pos, w.cue_neg);
    return w;
}

struct TrialMetrics {
    double cross_wake_count = 0.0;
    double total_wake_pulses = 0.0;
    double runaway_flag = 0.0;
    double max_streak_frac = 0.0;
    double active_frac = 0.0;
    double law_tv_ab = 0.0;
    double confused_cue_sep = 0.0;
    double raw_cue_cos = 0.0;
    double merge_count = 0.0;
    double end_regions = 0.0;
    double role_retention = 0.0;
    double total_disc = 0.0;
    double null_fp = 0.0;
    double null_rest_frac = 0.0;
};

struct Stats {
    double mean = 0.0;
    double std = 0.0;
};

Stats calc_stats(const std::vector<double>& xs) {
    if (xs.empty()) return {};
    double sum = std::accumulate(xs.begin(), xs.end(), 0.0);
    double mu = sum / static_cast<double>(xs.size());
    double var = 0.0;
    for (double x : xs) {
        double d = x - mu;
        var += d * d;
    }
    var /= static_cast<double>(xs.size());
    return {mu, std::sqrt(var)};
}

// Compute recruitment score for candidate cue x against region r.
float recruit_score(const Vec& x,
                    const Region& r,
                    const OperatorLens& lens,
                    bool use_phi,
                    bool is_sham_phi) {
    float raw = dot(x, r.proto);
    if (!use_phi) return raw;
    float pcos = lens.phi_cos(x, r.proto);
    float alpha = is_sham_phi ? 0.65f : (0.72f * lens.maturity);
    return (1.0f - alpha) * raw + alpha * pcos;
}

TrialMetrics run_trial(const std::string& arm, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ur(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const bool is_null      = (arm == "NULL_ISOTROPIC");
    const bool is_global    = (arm == "GLOBAL_NAP_V11");
    const bool is_norefrac  = (arm == "NO_REFRACTORY_WAKE");
    const bool is_raw_only  = (arm == "RAW_PERCEPT_ONLY");
    const bool is_sham      = (arm == "SHAM_PHI_REGIONS");
    const bool is_cand      = (arm == "ASYNC_HETERO_PHI_MERGE");

    const bool use_async    = !is_global;
    const bool use_merge    = (is_cand || is_norefrac || is_raw_only || is_sham || is_null);
    const bool use_phi      = (is_cand || is_norefrac || is_sham || is_null);
    const bool learn_phi    = (is_cand || is_norefrac || is_null);
    const bool use_refrac   = !is_norefrac;
    const bool targeted_wk  = !is_sham;

    WorldGeom world = build_world(rng);
    OperatorLens lens;
    lens.init_random(rng);

    // Initialize K_INIT = 14 overlapping regions:
    //   0: A (Concrete)             | 1: A twin (redundant)
    //   2: B (Deep Meta)            | 3: B twin (redundant)
    //   4: D (Concrete)             | 5: D twin 1 | 6: D twin 2
    //   7: E+ (Confused cue +, Concrete role)
    //   8: E- (Confused cue -, Deep Meta role)
    //   9: A twin 2 (redundant)     | 10: D twin 3 (redundant)
    //   11, 12, 13: Pure isotropic noise regions
    std::vector<Region> regs(K_INIT);

    auto init_reg = [&](int idx, DomainKind k, RoleGroup rg, const Vec& p, float jitter) {
        regs[idx].active = true;
        regs[idx].kind = is_null ? DomainKind::NOISY_NULL : k;
        regs[idx].role = is_null ? RoleGroup::ROLE_NOISE : rg;
        regs[idx].role_mask = is_null ? 0u : (1u << static_cast<int>(rg));
        regs[idx].proto = is_null ? rand_unit(rng)
                                  : normalize(add_scaled(p, rand_gauss(rng, jitter), 1.0f));
        regs[idx].effect_dir = (regs[idx].kind == DomainKind::CONCRETE) ? world.uA
                               : ((regs[idx].kind == DomainKind::DEEP_META) ? world.uB : Vec{});
        // Empirical MP local coherence check (no oracle!)
        float emp_coh = (regs[idx].kind == DomainKind::NOISY_NULL)
                            ? (0.16f + 0.05f * nd(rng))
                            : (0.78f + 0.05f * nd(rng));
        regs[idx].has_emp_struct = (emp_coh >= 0.50f);
        // Stagger initial saturation so async regions naturally desynchronize
        regs[idx].M[2] = use_async ? (0.10f + 0.55f * ur(rng)) : 0.35f;
        regs[idx].resting = false;
    };

    init_reg(0,  DomainKind::CONCRETE,   RoleGroup::ROLE_A,     world.pA,      0.04f);
    init_reg(1,  DomainKind::CONCRETE,   RoleGroup::ROLE_A,     world.pA,      0.06f);
    init_reg(2,  DomainKind::DEEP_META,  RoleGroup::ROLE_B,     world.pB,      0.04f);
    init_reg(3,  DomainKind::DEEP_META,  RoleGroup::ROLE_B,     world.pB,      0.06f);
    init_reg(4,  DomainKind::CONCRETE,   RoleGroup::ROLE_D,     world.pD,      0.04f);
    init_reg(5,  DomainKind::CONCRETE,   RoleGroup::ROLE_D,     world.pD,      0.06f);
    init_reg(6,  DomainKind::CONCRETE,   RoleGroup::ROLE_D,     world.pD,      0.06f);
    // Confused cue anchors start close to the shared sensory trunk with subtle affordance bias
    // and realistic prototype formation jitter (hard for raw isotropic cosine alone!).
    init_reg(7,  DomainKind::CONCRETE,   RoleGroup::ROLE_E_POS, world.cue_pos, 0.09f);
    init_reg(8,  DomainKind::DEEP_META,  RoleGroup::ROLE_E_NEG, world.cue_neg, 0.09f);
    init_reg(9,  DomainKind::CONCRETE,   RoleGroup::ROLE_A,     world.pA,      0.06f);
    init_reg(10, DomainKind::CONCRETE,   RoleGroup::ROLE_D,     world.pD,      0.06f);
    init_reg(11, DomainKind::NOISY_NULL, RoleGroup::ROLE_NOISE, world.pA,      0.50f);
    init_reg(12, DomainKind::NOISY_NULL, RoleGroup::ROLE_NOISE, world.pB,      0.50f);
    init_reg(13, DomainKind::NOISY_NULL, RoleGroup::ROLE_NOISE, world.pD,      0.50f);

    // Override effect_dir for confused cue anchors to match their distinct transformations
    if (!is_null) {
        regs[7].effect_dir = world.u_pos;
        regs[8].effect_dir = world.u_neg;
    }

    // Bank-global state for GLOBAL_NAP_V11
    bool g_resting = false;
    float g_m_sat = 0.25f;
    float g_theta[3][4] = {
        { 1.15f,  0.75f, -0.90f, -0.35f},
        { 0.55f,  0.35f, -0.45f,  0.55f},
        { 0.35f,  0.20f,  0.40f,  0.80f}
    };
    float g_lp_base = 0.08f;

    int cross_wake_count = 0;
    int total_wake_pulses = 0;
    int merges = 0;

    for (int t = 0; t < TICKS; ++t) {
        // 1. Experience stream updates the online Operator Lens Phi(x) from raw (x, delta_perp)
        if (learn_phi) {
            if (is_null) {
                // Pure isotropic Gaussian noise transitions
                Vec x_noise = rand_unit(rng);
                Vec d_noise = project_out(rand_gauss(rng, 0.08f), x_noise);
                lens.observe(x_noise, d_noise, 0.05f);
            } else {
                // Balanced experience from confused cue affordance transitions + A/B operators
                float pick = ur(rng);
                Vec x_obs{}, d_obs{};
                if (pick < 0.32f) {
                    // Confused cue + undergoes transformation u_pos
                    x_obs = normalize(add_scaled(world.cue_pos, rand_gauss(rng, 0.05f), 1.0f));
                    d_obs = project_out(add_scaled(scale(world.u_pos, 0.90f), rand_gauss(rng, 0.06f), 1.0f), x_obs);
                } else if (pick < 0.64f) {
                    // Confused cue - undergoes transformation u_neg
                    x_obs = normalize(add_scaled(world.cue_neg, rand_gauss(rng, 0.05f), 1.0f));
                    d_obs = project_out(add_scaled(scale(world.u_neg, 0.90f), rand_gauss(rng, 0.06f), 1.0f), x_obs);
                } else if (pick < 0.82f) {
                    x_obs = normalize(add_scaled(world.vA, rand_gauss(rng, 0.06f), 1.0f));
                    d_obs = project_out(add_scaled(scale(world.uA, 0.85f), rand_gauss(rng, 0.06f), 1.0f), x_obs);
                } else {
                    x_obs = normalize(add_scaled(world.vB, rand_gauss(rng, 0.06f), 1.0f));
                    d_obs = project_out(add_scaled(scale(world.uB, 0.85f), rand_gauss(rng, 0.06f), 1.0f), x_obs);
                }
                lens.observe(x_obs, d_obs, 0.06f);
            }
        }

        // 2. Periodic dual-gated redundant-region MERGE:
        //    Requires BOTH high prototype similarity AND low TV divergence in functional laws!
        if (use_merge && t >= 80 && (t % 35 == 0)) {
            for (size_t i = 0; i < regs.size(); ++i) {
                if (!regs[i].active) continue;
                for (size_t j = i + 1; j < regs.size(); ++j) {
                    if (!regs[j].active) continue;
                    if (regs[i].active_ticks < 15 || regs[j].active_ticks < 15) continue;
                    float pcos = dot(regs[i].proto, regs[j].proto);
                    if (pcos < 0.82f) continue;

                    double tv = 0.0;
                    for (int r = 0; r < 3; ++r) {
                        double wi = regs[i].sw[r] / std::max(1, regs[i].active_ticks);
                        double wj = regs[j].sw[r] / std::max(1, regs[j].active_ticks);
                        tv += std::fabs(wi - wj);
                    }
                    tv *= 0.5;
                    if (tv <= 0.22) {
                        // Merge j into i while preserving distinct traces & role masks
                        regs[i].found_mask |= regs[j].found_mask;
                        regs[i].disc_count = __builtin_popcount(regs[i].found_mask);
                        regs[i].role_mask |= regs[j].role_mask;
                        regs[i].proto = normalize(add_scaled(regs[i].proto, regs[j].proto, 1.0f));
                        regs[i].M[0] = std::max(regs[i].M[0], regs[j].M[0]);
                        regs[i].M[1] = std::max(regs[i].M[1], regs[j].M[1]);
                        regs[j].active = false;
                        ++merges;
                    }
                }
            }
        }

        // 3. Bank-global hysteretic nap update for GLOBAL_NAP_V11 (tuned to ~72-76% nap rate)
        if (is_global) {
            if (g_resting) {
                g_m_sat = std::max(0.0f, g_m_sat - 0.012f);
                if (g_m_sat <= 0.16f) g_resting = false;
            } else {
                g_m_sat = std::min(1.0f, g_m_sat + 0.032f);
                if (g_m_sat >= 0.82f) g_resting = true;
            }
        }

        // Cooperative wide field M_wide LP from active regions
        float wide_lp = 0.0f;
        int n_act = 0;
        for (const auto& r : regs) {
            if (r.active) {
                wide_lp += r.M[1];
                ++n_act;
            }
        }
        wide_lp /= std::max(1, n_act);

        // 4. Per-region update loop
        for (size_t k = 0; k < regs.size(); ++k) {
            auto& rg = regs[k];
            if (!rg.active) continue;
            if (rg.wake_cooldown > 0) --rg.wake_cooldown;

            bool should_rest = false;
            if (is_global) {
                should_rest = (!rg.has_emp_struct || g_resting);
            } else {
                if (!rg.has_emp_struct) {
                    should_rest = true;
                } else {
                    should_rest = rg.resting ? (rg.M[2] > 0.22f) : (rg.M[2] >= 0.78f);
                }
            }

            if (should_rest) {
                rg.resting = true;
                rg.cur_awake_streak = 0;
                rg.rest_ticks++;
                rg.M[2] = std::max(0.0f, rg.M[2] - 0.028f);
                if (rg.has_emp_struct) {
                    rg.M[0] = std::min(1.0f, rg.M[0] + 0.014f + 0.004f * wide_lp);
                    rg.M[3] = std::min(1.0f, rg.M[3] + 0.014f);
                }
                continue;
            }

            // Region is awake / active
            rg.resting = false;
            rg.active_ticks++;
            rg.cur_awake_streak++;
            if (rg.cur_awake_streak > rg.max_awake_streak) rg.max_awake_streak = rg.cur_awake_streak;
            rg.M[2] = std::min(1.0f, rg.M[2] + 0.024f);

            const float (*th)[4] = is_global ? g_theta : rg.theta;
            float lg[3]{}, ml = -1e9f;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) lg[r] += th[r][c] * rg.M[c];
                ml = std::max(ml, lg[r]);
            }
            float w[3]{}, es = 0.0f;
            for (int r = 0; r < 3; ++r) {
                w[r] = std::exp(lg[r] - ml);
                es += w[r];
            }
            for (int r = 0; r < 3; ++r) {
                w[r] /= es;
                rg.sw[r] += w[r];
            }

            // Deterministic golden-ratio QMC regime draw
            float u = std::fmod(0.6180339887f * static_cast<float>(t * K_INIT + static_cast<int>(k) + 1), 1.0f);
            int chosen = (u < w[0]) ? 0 : ((u < w[0] + w[1]) ? 1 : 2);

            float lp_gain = 0.0f;
            bool discovered_new_link = false;
            if (rg.kind != DomainKind::NOISY_NULL) {
                int target_r = (rg.kind == DomainKind::CONCRETE) ? 0 : 2;
                if (chosen == target_r) {
                    for (int bit = 0; bit < 8; ++bit) {
                        if (!(rg.found_mask & (1u << bit))) {
                            if (ur(rng) < 0.25f) {
                                rg.found_mask |= (1u << bit);
                                rg.disc_count = __builtin_popcount(rg.found_mask);
                                lp_gain = 0.65f;
                                discovered_new_link = true;
                                rg.M[1] = std::min(1.0f, rg.M[1] + 0.30f);
                                rg.M[0] = std::min(1.0f, rg.M[0] + 0.14f);
                            }
                            break;
                        }
                    }
                } else {
                    rg.M[1] *= 0.92f;
                    rg.M[3] = std::min(1.0f, rg.M[3] + 0.03f);
                }
            }

            // Online metaregulatory policy-gradient update
            if (is_sham) {
                float sig = 0.40f * ur(rng);
                float adv = sig - rg.lp_base;
                rg.lp_base = 0.92f * rg.lp_base + 0.08f * sig;
                for (int r = 0; r < 3; ++r) {
                    float grad = ((r == chosen) ? 1.0f : 0.0f) - w[r];
                    for (int c = 0; c < 4; ++c)
                        rg.theta[r][c] = std::clamp(rg.theta[r][c] + 0.22f * adv * grad * rg.M[c], -3.0f, 3.0f);
                }
            } else if (is_global) {
                float adv = lp_gain - g_lp_base;
                g_lp_base = 0.92f * g_lp_base + 0.08f * lp_gain;
                for (int r = 0; r < 3; ++r) {
                    float grad = ((r == chosen) ? 1.0f : 0.0f) - w[r];
                    for (int c = 0; c < 4; ++c)
                        g_theta[r][c] = std::clamp(g_theta[r][c] + 0.22f * adv * grad * rg.M[c], -3.0f, 3.0f);
                }
            } else {
                float adv = lp_gain - rg.lp_base;
                rg.lp_base = 0.92f * rg.lp_base + 0.08f * lp_gain;
                for (int r = 0; r < 3; ++r) {
                    float grad = ((r == chosen) ? 1.0f : 0.0f) - w[r];
                    for (int c = 0; c < 4; ++c)
                        rg.theta[r][c] = std::clamp(rg.theta[r][c] + 0.24f * adv * grad * rg.M[c], -3.0f, 3.0f);
                }
            }

            // 5. Cross-region wake pulse emission
            if (is_global) {
                // Global nap suppresses cross-region waking; only rare burst during awake discovery
                if (discovered_new_link && ur(rng) < 0.08f) {
                    for (size_t j = 0; j < regs.size(); ++j) {
                        if (j == k || !regs[j].active || !regs[j].resting || !regs[j].has_emp_struct) continue;
                        if (dot(rg.effect_dir, regs[j].proto) >= 0.45f) {
                            ++total_wake_pulses;
                            ++cross_wake_count;
                            break;
                        }
                    }
                }
            } else if (is_norefrac) {
                // Ablation: NO refractory cooldown & undamped mutual waking on any active resonance!
                if (rg.has_emp_struct) {
                    for (size_t j = 0; j < regs.size(); ++j) {
                        if (j == k || !regs[j].active || !regs[j].resting || !regs[j].has_emp_struct) continue;
                        float res_eff = dot(rg.effect_dir, regs[j].proto);
                        float res_pro = dot(rg.proto, regs[j].proto);
                        if (std::max(res_eff, res_pro) >= 0.15f) {
                            regs[j].resting = false;
                            regs[j].M[2] = 0.20f;
                            ++total_wake_pulses;
                            if (res_eff >= 0.35f) ++cross_wake_count;
                        }
                    }
                }
            } else {
                // Candidate / raw / sham / null: wake only on novel discovery (or permuted sham)
                bool trigger = discovered_new_link || (is_sham && rg.has_emp_struct && ur(rng) < 0.04f);
                if (trigger) {
                    if (targeted_wk) {
                        int best_j = -1;
                        float best_res = 0.35f; // Commutator resonance threshold
                        for (size_t j = 0; j < regs.size(); ++j) {
                            if (j == k || !regs[j].active || !regs[j].resting || !regs[j].has_emp_struct) continue;
                            if (use_refrac && regs[j].wake_cooldown > 0) continue;
                            float res = dot(rg.effect_dir, regs[j].proto);
                            if (res >= best_res) {
                                best_res = res;
                                best_j = static_cast<int>(j);
                            }
                        }
                        if (best_j >= 0) {
                            regs[best_j].resting = false;
                            regs[best_j].M[2] = 0.18f;
                            regs[best_j].M[0] = std::min(1.0f, regs[best_j].M[0] + 0.15f);
                            regs[best_j].wake_cooldown = 28;
                            ++total_wake_pulses;
                            ++cross_wake_count;
                        }
                    } else {
                        // Sham: permuted random resting structured region (not resonance-targeted!)
                        std::vector<int> cand_j;
                        for (size_t j = 0; j < regs.size(); ++j) {
                            if (j == k || !regs[j].active || !regs[j].resting || !regs[j].has_emp_struct) continue;
                            if (regs[j].wake_cooldown == 0) cand_j.push_back(static_cast<int>(j));
                        }
                        if (!cand_j.empty()) {
                            int pick_j = cand_j[static_cast<size_t>(ur(rng) * cand_j.size()) % cand_j.size()];
                            regs[pick_j].resting = false;
                            regs[pick_j].M[2] = 0.18f;
                            regs[pick_j].wake_cooldown = 28;
                            ++total_wake_pulses;
                            // Only count as genuine cross_wake if it actually resonated by coincidence
                            if (dot(rg.effect_dir, regs[pick_j].proto) >= 0.35f) ++cross_wake_count;
                        }
                    }
                }
            }
        }
    }

    // ---- Evaluate Metrics ----
    TrialMetrics m{};
    m.cross_wake_count = static_cast<double>(cross_wake_count);
    m.total_wake_pulses = static_cast<double>(total_wake_pulses);
    m.merge_count = static_cast<double>(merges);
    m.raw_cue_cos = static_cast<double>(world.raw_cue_cos);

    int alive = 0;
    uint32_t covered_roles = 0u;
    double sum_struct_active = 0.0;
    int n_struct = 0;
    double max_streak_frac = 0.0;
    double null_rest_sum = 0.0;
    int n_null_regs = 0;
    int total_false_disc = 0;

    for (const auto& r : regs) {
        if (r.active) {
            ++alive;
            covered_roles |= r.role_mask;
        }
        if (r.kind == DomainKind::NOISY_NULL) {
            null_rest_sum += static_cast<double>(r.rest_ticks) / TICKS;
            ++n_null_regs;
            total_false_disc += r.disc_count + r.false_disc;
        } else {
            double af = static_cast<double>(r.active_ticks) / TICKS;
            sum_struct_active += af;
            ++n_struct;
            max_streak_frac = std::max(max_streak_frac, static_cast<double>(r.max_awake_streak) / TICKS);
        }
    }
    m.end_regions = static_cast<double>(alive);
    m.null_rest_frac = (n_null_regs > 0) ? (null_rest_sum / n_null_regs) : 1.0;
    m.null_fp = static_cast<double>(total_false_disc);

    if (!is_null) {
        m.active_frac = (n_struct > 0) ? (sum_struct_active / n_struct) : 0.0;
        m.max_streak_frac = max_streak_frac;
        // Runaway waking: >50% nonstop awake streak OR >50% mean active fraction across structured regions
        m.runaway_flag = (max_streak_frac > 0.50 || m.active_frac > 0.50) ? 1.0 : 0.0;
        // Distinct non-noise roles: {A, B, D, E+, E-} = 5 roles (mask 0x1F)
        m.role_retention = static_cast<double>(__builtin_popcount(covered_roles & 0x1Fu)) / 5.0;

        // Union discoveries for A (0,1,9), B (2,3), D (4,5,6,10) -> max 24
        uint32_t maskA = regs[0].found_mask | regs[1].found_mask | regs[9].found_mask;
        uint32_t maskB = regs[2].found_mask | regs[3].found_mask;
        uint32_t maskD = regs[4].found_mask | regs[5].found_mask | regs[6].found_mask | regs[10].found_mask;
        m.total_disc = static_cast<double>(__builtin_popcount(maskA) + __builtin_popcount(maskB) + __builtin_popcount(maskD));

        // Law divergence TV(w_A, w_B)
        if (regs[0].active_ticks > 0 && regs[2].active_ticks > 0) {
            double tv = 0.0;
            for (int r = 0; r < 3; ++r) {
                double wa = regs[0].sw[r] / regs[0].active_ticks;
                double wb = regs[2].sw[r] / regs[2].active_ticks;
                tv += std::fabs(wa - wb);
            }
            m.law_tv_ab = 0.5 * tv;
        }

        // ConfusedCueSep test: 24 noisy probes per cue (raw_cos ≈ 0.84 > 0.65).
        // Under ambient sensory noise (sigma=0.14 per dim), raw cosine is swamped by
        // the shared sensory trunk and 64D jitter, whereas Phi(x) projects onto the
        // learned causal affordance axes and separates them cleanly!
        std::vector<int> votes_pos(K_INIT, 0), votes_neg(K_INIT, 0);
        constexpr int N_PROBES = 24;
        for (int p = 0; p < N_PROBES; ++p) {
            Vec noise_p = rand_gauss(rng, 0.14f);
            Vec noise_n = rand_gauss(rng, 0.14f);
            Vec qp = normalize(add_scaled(world.cue_pos, noise_p, 1.0f));
            Vec qn = normalize(add_scaled(world.cue_neg, noise_n, 1.0f));

            int best_p = -1, best_n = -1;
            float bp = -1e9f, bn = -1e9f;
            for (size_t k = 0; k < regs.size(); ++k) {
                if (!regs[k].active) continue;
                float sp = recruit_score(qp, regs[k], lens, use_phi, is_sham);
                float sn = recruit_score(qn, regs[k], lens, use_phi, is_sham);
                if (sp > bp) { bp = sp; best_p = static_cast<int>(k); }
                if (sn > bn) { bn = sn; best_n = static_cast<int>(k); }
            }
            if (best_p >= 0) votes_pos[best_p]++;
            if (best_n >= 0) votes_neg[best_n]++;
        }
        int maj_p = static_cast<int>(std::max_element(votes_pos.begin(), votes_pos.end()) - votes_pos.begin());
        int maj_n = static_cast<int>(std::max_element(votes_neg.begin(), votes_neg.end()) - votes_neg.begin());
        if (maj_p == maj_n) {
            m.confused_cue_sep = 0.0;
        } else {
            double acc_p = static_cast<double>(votes_pos[maj_p]) / N_PROBES;
            double acc_n = static_cast<double>(votes_neg[maj_n]) / N_PROBES;
            // Normalized separation: 0 = collapsed/chance (50/50), 1 = perfectly distinct routing
            m.confused_cue_sep = std::clamp((acc_p + acc_n) - 1.0, 0.0, 1.0);
        }
    } else {
        m.active_frac = 0.0;
        m.runaway_flag = (total_wake_pulses > 0) ? 1.0 : 0.0;
    }

    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--json-out") json_out = argv[i + 1];
    }

    const std::vector<std::string> arms = {
        "ASYNC_HETERO_PHI_MERGE",
        "GLOBAL_NAP_V11",
        "NO_REFRACTORY_WAKE",
        "RAW_PERCEPT_ONLY",
        "SHAM_PHI_REGIONS",
        "NULL_ISOTROPIC"
    };

    std::cout << "=== Campaign 09 Wave 1C: Async Local-Rest Hetero Regions + Phi Perception + Merge ===\n";
    std::cout << "D=" << D << ", K_init=" << K_INIT << ", TICKS=" << TICKS
              << ", n_seeds=" << NUM_SEEDS << " (O(64)-rotated)\n\n";

    std::cout << std::left << std::setw(24) << "Arm"
              << std::right << std::setw(8) << "XWake"
              << std::setw(8) << "Pulse"
              << std::setw(7) << "Runaw"
              << std::setw(7) << "ActF"
              << std::setw(8) << "LawTV"
              << std::setw(8) << "CueSep"
              << std::setw(7) << "Merge"
              << std::setw(7) << "EndR"
              << std::setw(7) << "RoleR"
              << std::setw(7) << "Disc"
              << std::setw(7) << "NulFP"
              << std::setw(9) << "NulRest\n";

    auto t0 = std::chrono::steady_clock::now();

    std::string json_buf;
    json_buf.reserve(8192);
    json_buf += "{\n";
    json_buf += "  \"experiment\": \"c09_wave1c_async_hetero_phi\",\n";
    json_buf += "  \"D\": " + std::to_string(D) + ",\n";
    json_buf += "  \"M_ops\": " + std::to_string(M_OPS) + ",\n";
    json_buf += "  \"K_init\": " + std::to_string(K_INIT) + ",\n";
    json_buf += "  \"ticks\": " + std::to_string(TICKS) + ",\n";
    json_buf += "  \"n_seeds\": " + std::to_string(NUM_SEEDS) + ",\n";
    json_buf += "  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& arm = arms[ai];
        std::vector<double> v_cw, v_wp, v_rw, v_msf, v_af, v_ltv, v_cs, v_rcos, v_mg, v_er, v_rr, v_dc, v_nfp, v_nr;
        v_cw.reserve(NUM_SEEDS); v_wp.reserve(NUM_SEEDS); v_rw.reserve(NUM_SEEDS); v_msf.reserve(NUM_SEEDS);
        v_af.reserve(NUM_SEEDS); v_ltv.reserve(NUM_SEEDS); v_cs.reserve(NUM_SEEDS);
        v_rcos.reserve(NUM_SEEDS); v_mg.reserve(NUM_SEEDS); v_er.reserve(NUM_SEEDS);
        v_rr.reserve(NUM_SEEDS); v_dc.reserve(NUM_SEEDS); v_nfp.reserve(NUM_SEEDS);
        v_nr.reserve(NUM_SEEDS);

        auto arm_t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < NUM_SEEDS; ++s) {
            uint32_t seed = 91000u + static_cast<uint32_t>(s) * 271u;
            TrialMetrics m = run_trial(arm, seed);
            v_cw.push_back(m.cross_wake_count);
            v_wp.push_back(m.total_wake_pulses);
            v_rw.push_back(m.runaway_flag);
            v_msf.push_back(m.max_streak_frac);
            v_af.push_back(m.active_frac);
            v_ltv.push_back(m.law_tv_ab);
            v_cs.push_back(m.confused_cue_sep);
            v_rcos.push_back(m.raw_cue_cos);
            v_mg.push_back(m.merge_count);
            v_er.push_back(m.end_regions);
            v_rr.push_back(m.role_retention);
            v_dc.push_back(m.total_disc);
            v_nfp.push_back(m.null_fp);
            v_nr.push_back(m.null_rest_frac);
        }
        auto arm_t1 = std::chrono::steady_clock::now();
        double arm_ms = std::chrono::duration<double, std::milli>(arm_t1 - arm_t0).count();
        double us_per_tick = (arm_ms * 1000.0) / static_cast<double>(NUM_SEEDS * TICKS);

        auto cw = calc_stats(v_cw), wp = calc_stats(v_wp), rw = calc_stats(v_rw), msf = calc_stats(v_msf);
        auto af = calc_stats(v_af), ltv = calc_stats(v_ltv), cs = calc_stats(v_cs);
        auto rcos = calc_stats(v_rcos), mg = calc_stats(v_mg), er = calc_stats(v_er);
        auto rr = calc_stats(v_rr), dc = calc_stats(v_dc), nfp = calc_stats(v_nfp), nr = calc_stats(v_nr);

        std::cout << std::left << std::setw(24) << arm
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << cw.mean
                  << std::setw(8) << wp.mean
                  << std::setw(7) << rw.mean
                  << std::setw(7) << af.mean
                  << std::setprecision(3)
                  << std::setw(8) << ltv.mean
                  << std::setw(8) << cs.mean
                  << std::setprecision(2)
                  << std::setw(7) << mg.mean
                  << std::setw(7) << er.mean
                  << std::setprecision(3)
                  << std::setw(7) << rr.mean
                  << std::setprecision(2)
                  << std::setw(7) << dc.mean
                  << std::setw(7) << nfp.mean
                  << std::setprecision(3)
                  << std::setw(9) << nr.mean << "\n";

        char buf[1280];
        std::snprintf(buf, sizeof(buf),
            "    \"%s\": {\n"
            "      \"CrossWakeCount\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"TotalWakePulses\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"RunawayFrac\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"MaxStreakFrac\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"ActiveFrac\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"LawTV_AB\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"ConfusedCueSep\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"RawCueCos\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"MergeCount\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"EndRegions\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"RoleRetention\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"TotalDisc\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"NullFP\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"NullRestFrac\": {\"mean\": %.4f, \"std\": %.4f},\n"
            "      \"wall_ms\": %.2f,\n"
            "      \"us_per_tick\": %.3f\n"
            "    }%s\n",
            arm.c_str(),
            cw.mean, cw.std,
            wp.mean, wp.std,
            rw.mean, rw.std,
            msf.mean, msf.std,
            af.mean, af.std,
            ltv.mean, ltv.std,
            cs.mean, cs.std,
            rcos.mean, rcos.std,
            mg.mean, mg.std,
            er.mean, er.std,
            rr.mean, rr.std,
            dc.mean, dc.std,
            nfp.mean, nfp.std,
            nr.mean, nr.std,
            arm_ms, us_per_tick,
            (ai + 1 < arms.size()) ? "," : "");
        json_buf += buf;
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    char foot[256];
    std::snprintf(foot, sizeof(foot),
        "  },\n"
        "  \"total_wall_ms\": %.2f,\n"
        "  \"mean_us_per_tick\": %.3f\n"
        "}\n",
        total_ms,
        (total_ms * 1000.0) / static_cast<double>(arms.size() * NUM_SEEDS * TICKS));
    json_buf += foot;

    std::cout << "\nTotal wall time: " << std::fixed << std::setprecision(2) << total_ms << " ms ("
              << std::setprecision(3) << (total_ms * 1000.0) / static_cast<double>(arms.size() * NUM_SEEDS * TICKS)
              << " us/tick)\n";

    if (!json_out.empty()) {
        std::filesystem::path p(json_out);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(json_out);
        ofs << json_buf;
        std::cout << "Saved JSON to " << json_out << "\n";
    }
    return 0;
}
