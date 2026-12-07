#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int N_NODES = 4096;
constexpr int K_REC = 48;
constexpr int D_MOD = 6;
constexpr int ENS_SIZE = 48;

// Node ensemble layout (non-overlapping ensembles, rest are associative/hidden)
// 0..47:     Cue_X (ambiguous cue shared by Ctx-A and Ctx-B)
// 48..95:    CtxA_cue
// 96..143:   CtxB_cue
// 144..191:  A1
// 192..239:  B1
// 240..287:  C1
// 288..335:  C1_new (regime shift target in Ctx-A)
// 336..383:  A2
// 384..431:  B2
// 432..479:  C2
// 480..527:  Routine_R
// 528..2303: Assoc_A_pool (preferentially wired to Ctx-A ensembles initially, sparse)
// 2304..4095: Assoc_B_pool (preferentially wired to Ctx-B ensembles initially, sparse)
// Note: Cross-pool edges exist (e.g. 25% cross-wiring) so interference is real!

enum class Ensemble : int {
    CUE_X = 0,
    CTXA_CUE = 1,
    CTXB_CUE = 2,
    A1 = 3,
    B1 = 4,
    C1 = 5,
    C1_NEW = 6,
    A2 = 7,
    B2 = 8,
    C2 = 9,
    ROUTINE_R = 10,
    COUNT = 11
};

inline int ens_start(Ensemble e) { return static_cast<int>(e) * ENS_SIZE; }

enum class Arm : int {
    SOFT_DIVISIVE_MOD = 0,
    SOFT_DIVISIVE_SCALAR = 1,
    HARD_KWTA_MOD = 2,
    HARD_KWTA_SCALAR = 3,
    COUNT = 4
};

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::SOFT_DIVISIVE_MOD: return "SOFT_DIVISIVE_MOD";
        case Arm::SOFT_DIVISIVE_SCALAR: return "SOFT_DIVISIVE_SCALAR";
        case Arm::HARD_KWTA_MOD: return "HARD_KWTA_MOD";
        case Arm::HARD_KWTA_SCALAR: return "HARD_KWTA_SCALAR";
        default: return "UNKNOWN";
    }
}

inline bool is_scalar_arm(Arm a) {
    return a == Arm::SOFT_DIVISIVE_SCALAR || a == Arm::HARD_KWTA_SCALAR;
}

inline bool is_kwta_arm(Arm a) {
    return a == Arm::HARD_KWTA_MOD || a == Arm::HARD_KWTA_SCALAR;
}

static std::string get_commit_sha() {
    std::string sha = "unknown";
    FILE* fp = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (fp) {
        char buf[64];
        if (fgets(buf, sizeof(buf), fp)) {
            sha = buf;
            while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r')) sha.pop_back();
        }
        pclose(fp);
    }
    return sha;
}

inline double clip(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct Edge {
    int pre;
    double w;
    double trace;
};

struct Medium {
    uint64_t root;
    Arm arm;
    std::mt19937_64 rng;

    // Network state
    std::vector<double> a;          // current activity [0, 1]
    std::vector<double> a_prev;     // previous activity
    std::vector<double> a_bar;      // slow EMA of activity for homeostasis
    std::vector<double> a_fast;     // fast EMA of activity
    std::vector<double> pred;       // local predicted activity
    std::vector<double> h;          // local bounded slow homeostatic gain
    std::vector<double> reb;        // bounded endogenous rebound
    std::vector<double> fatigue;    // local saturation/fatigue cooling

    // Sparse incoming edges per post-synaptic node: N_NODES * K_REC
    std::vector<Edge> edges;

    // Multidimensional context m(t) in R^D_MOD
    std::vector<double> m;          // current modulatory context
    std::vector<double> m_fixed;    // for FIXED_HETERO_GAIN
    std::vector<double> m_ctxA_snap;// snapshot at end of Ctx-A
    std::vector<double> m_ctxB_snap;// snapshot at end of Ctx-B

    // Heterogeneous receptive vectors per node: N_NODES * D_MOD
    std::vector<double> r_gain;     // gain receptor
    std::vector<double> r_plast;    // plasticity receptor

    // Unsupervised population projection P_ctx: D_MOD * N_NODES (sparse/dense)
    std::vector<double> p_ctx;

    // Sensory & PE tracking for m(t)
    std::vector<double> x_ext_ema;
    double pe_fast = 0.0;
    double pe_slow = 0.0;
    bool m_frozen = false;
    bool finite_audit = true;
    uint64_t sensory_writes = 0;

    Medium(uint64_t seed, Arm arm_type)
        : root(seed), arm(arm_type), rng(seed ^ (static_cast<uint64_t>(arm_type) * 0x9e3779b97f4a7c15ULL)),
          a(N_NODES, 0.0), a_prev(N_NODES, 0.0), a_bar(N_NODES, 0.05), a_fast(N_NODES, 0.0),
          pred(N_NODES, 0.0), h(N_NODES, 0.0), reb(N_NODES, 0.0), fatigue(N_NODES, 0.0),
          edges(N_NODES * K_REC),
          m(D_MOD, 0.0), m_fixed(D_MOD, 0.0), m_ctxA_snap(D_MOD, 0.0), m_ctxB_snap(D_MOD, 0.0),
          r_gain(N_NODES * D_MOD, 0.0), r_plast(N_NODES * D_MOD, 0.0),
          p_ctx(D_MOD * N_NODES, 0.0), x_ext_ema(N_NODES, 0.0) {
        init();
    }

    void init() {
        std::normal_distribution<double> norm01(0.0, 1.0);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

        // Determine domain affinity of each node for sparse wiring (not labels, just spatial/structural locality)
        // Pool A: [528..2303] + A1,B1,C1,C1_new,CtxA_cue
        // Pool B: [2304..4095] + A2,B2,C2,CtxB_cue
        // Shared: Cue_X, Routine_R
        auto is_pool_a = [](int i) {
            if (i >= ens_start(Ensemble::CTXA_CUE) && i < ens_start(Ensemble::CTXB_CUE)) return true;
            if (i >= ens_start(Ensemble::A1) && i < ens_start(Ensemble::A2)) return true;
            if (i >= 528 && i < 2304) return true;
            return false;
        };
        auto is_pool_b = [](int i) {
            if (i >= ens_start(Ensemble::CTXB_CUE) && i < ens_start(Ensemble::A1)) return true;
            if (i >= ens_start(Ensemble::A2) && i < ens_start(Ensemble::ROUTINE_R)) return true;
            if (i >= 2304) return true;
            return false;
        };

        for (int post = 0; post < N_NODES; ++post) {
            bool pa = is_pool_a(post);
            bool pb = is_pool_b(post);
            for (int k = 0; k < K_REC; ++k) {
                int pre = 0;
                // 70% local pool, 30% global (allows cross-talk & interference!)
                if ((pa || pb) && uni01(rng) < 0.70) {
                    if (pa) {
                        pre = (uni01(rng) < 0.45) ? (ens_start(Ensemble::CUE_X) + static_cast<int>(uni01(rng) * (ens_start(Ensemble::A2) - ens_start(Ensemble::CUE_X))))
                                                   : (528 + static_cast<int>(uni01(rng) * (2304 - 528)));
                    } else {
                        pre = (uni01(rng) < 0.45) ? (ens_start(Ensemble::A2) + static_cast<int>(uni01(rng) * (ens_start(Ensemble::ROUTINE_R) - ens_start(Ensemble::A2))))
                                                   : (2304 + static_cast<int>(uni01(rng) * (N_NODES - 2304)));
                    }
                    if (pre == post) pre = (post + 1) % N_NODES;
                } else {
                    do {
                        pre = static_cast<int>(uni01(rng) * N_NODES);
                    } while (pre == post);
                }
                // Ensure Cue_X has strong fan-out to both pools
                if (k < 12 && (pa || pb)) {
                    pre = ens_start(Ensemble::CUE_X) + (post + k) % ENS_SIZE;
                }
                Edge& e = edges[post * K_REC + k];
                e.pre = pre;
                e.w = 0.005 * uni01(rng);
                e.trace = 0.0;
            }

            // Initialize heterogeneous receptors r_gain, r_plast
            double norm_g = 0.0, norm_p = 0.0;
            for (int d = 0; d < D_MOD; ++d) {
                double vg = norm01(rng);
                double vp = vg * 0.8 + norm01(rng) * 0.4; // correlated but distinct
                r_gain[post * D_MOD + d] = vg;
                r_plast[post * D_MOD + d] = vp;
                norm_g += vg * vg;
                norm_p += vp * vp;
            }
            norm_g = std::sqrt(norm_g + 1e-8);
            norm_p = std::sqrt(norm_p + 1e-8);
            for (int d = 0; d < D_MOD; ++d) {
                r_gain[post * D_MOD + d] *= 0.85 / norm_g;
                r_plast[post * D_MOD + d] *= 1.15 / norm_p;
            }
        }

        // Unsupervised population projection P_ctx (unit-norm rows, adapted via Sanger's GHA)
        for (int d = 0; d < D_MOD; ++d) {
            double norm2 = 1e-8;
            for (int i = 0; i < N_NODES; ++i) {
                double v = norm01(rng);
                p_ctx[d * N_NODES + i] = v;
                norm2 += v * v;
            }
            double inv = 1.0 / std::sqrt(norm2);
            for (int i = 0; i < N_NODES; ++i) p_ctx[d * N_NODES + i] *= inv;
        }

        // Fixed m_0 for FIXED_HETERO_GAIN
        for (int d = 0; d < D_MOD; ++d) {
            m_fixed[d] = 0.35 * norm01(rng);
        }
    }

    void check_finite() {
        for (int i = 0; i < N_NODES; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(h[i]) || !std::isfinite(reb[i]) || !std::isfinite(fatigue[i])) {
                finite_audit = false;
                return;
            }
        }
        for (int d = 0; d < D_MOD; ++d) {
            if (!std::isfinite(m[d])) {
                finite_audit = false;
                return;
            }
        }
    }

    void shuffle_receptors() {
        std::vector<int> perm(N_NODES);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<double> rg_copy = r_gain;
        std::vector<double> rp_copy = r_plast;
        for (int i = 0; i < N_NODES; ++i) {
            for (int d = 0; d < D_MOD; ++d) {
                r_gain[i * D_MOD + d] = rg_copy[perm[i] * D_MOD + d];
                r_plast[i * D_MOD + d] = rp_copy[perm[i] * D_MOD + d];
            }
        }
    }

    double ensemble_mean(Ensemble e) const {
        int s = ens_start(e);
        double sum = 0.0;
        for (int i = s; i < s + ENS_SIZE; ++i) sum += a[i];
        return sum / ENS_SIZE;
    }

    double mean_activity() const {
        double sum = 0.0;
        for (int i = 0; i < N_NODES; ++i) sum += a[i];
        return sum / N_NODES;
    }

    // One simulation step with optional external sensory drive and plasticity flag
    void step(const std::vector<double>& ext_drive, bool learn_weights, bool learn_receptors, bool track_idle_writes = false) {
        a_prev = a;

        // 1. Compute effective context vector m_eff
        std::vector<double> m_eff(D_MOD, 0.0);
        if (!is_scalar_arm(arm)) {
            m_eff = m;
        }

        // 2. Compute dot products r_gain_i . m_eff and center them so aggregate gain stays matched!
        std::vector<double> dot_g(N_NODES, 0.0);
        std::vector<double> dot_p(N_NODES, 0.0);
        double mean_dot_g = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double dg = 0.0, dp = 0.0;
            for (int d = 0; d < D_MOD; ++d) {
                dg += r_gain[i * D_MOD + d] * m_eff[d];
                dp += r_plast[i * D_MOD + d] * m_eff[d];
            }
            dot_g[i] = dg;
            dot_p[i] = dp;
            mean_dot_g += dg;
        }
        mean_dot_g /= N_NODES;

        // 3. Recurrent propagation + selective gain + rebound + global kWTA-like soft inhibition
        std::vector<double> raw_in(N_NODES, 0.0);
        double total_act_prev = 0.0;
        for (int i = 0; i < N_NODES; ++i) total_act_prev += a_prev[i];
        double mean_act_prev = total_act_prev / N_NODES;
        double global_inh = 2.4 * std::max(0.0, mean_act_prev - 0.025);

        // Compute selective gain g_i normalized to match scalar homeostasis mean gain
        std::vector<double> g_vec(N_NODES, 1.0);
        double sum_g_raw = 0.0, sum_g_scalar = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double gs = clip(std::exp(h[i]), 0.35, 2.2);
            double gr = clip(std::exp(h[i] + 1.4 * (dot_g[i] - mean_dot_g)), 0.35, 2.2);
            g_vec[i] = gr;
            sum_g_raw += gr;
            sum_g_scalar += gs;
        }
        double g_norm_ratio = sum_g_scalar / std::max(1e-8, sum_g_raw);

        for (int i = 0; i < N_NODES; ++i) {
            double rec = 0.0;
            const int base = i * K_REC;
            for (int k = 0; k < K_REC; ++k) {
                const Edge& e = edges[base + k];
                rec += e.w * a_prev[e.pre];
            }
            pred[i] = clip(rec, 0.0, 1.0);

            double ext = ext_drive.empty() ? 0.0 : ext_drive[i];
            if (track_idle_writes && ext > 1e-9) sensory_writes++;

            double g_i = clip(g_vec[i] * g_norm_ratio, 0.35, 2.2);

            // Endogenous rebound: only engages when h[i] indicates sustained deprivation (> 0.72)
            // Multiplication alone cannot revive 0 activity!
            double reb_i = (h[i] > 0.72) ? clip(0.35 * (h[i] - 0.72), 0.0, 0.22) : 0.0;
            reb[i] = reb_i;

            double drive = g_i * (0.95 * rec + ext) + reb_i - global_inh - 0.50 * fatigue[i];
            // Soft thresholded activation (theta = 0.16 keeps silent rest quiet while allowing cued propagation)
            double next_a = clip(0.20 * a_prev[i] + 0.80 * std::tanh(std::max(0.0, drive - 0.16)), 0.0, 1.0);
            raw_in[i] = next_a;
        }
        if (is_kwta_arm(arm)) {
            constexpr int K_WTA = 256; // 6.25% of 4096 (matches ALT-v2 256/4096)
            std::vector<double> tmp = raw_in;
            std::nth_element(tmp.begin(), tmp.end() - K_WTA, tmp.end());
            double kth = *(tmp.end() - K_WTA);
            if (kth > 0.0) {
                int kept = 0;
                for (int i = 0; i < N_NODES; ++i) {
                    if (raw_in[i] > kth || (raw_in[i] == kth && kept < K_WTA)) {
                        kept++;
                    } else {
                        raw_in[i] = 0.0;
                    }
                }
            }
        }
        a = raw_in;

        // 4. Update homeostatic gain h_i(t) and fatigue
        for (int i = 0; i < N_NODES; ++i) {
            a_bar[i] = 0.98 * a_bar[i] + 0.02 * a[i];
            a_fast[i] = 0.70 * a_fast[i] + 0.30 * a[i];
            if (a[i] > 0.70) {
                fatigue[i] = clip(fatigue[i] + 0.12 * (a[i] - 0.70), 0.0, 0.7);
            } else {
                fatigue[i] *= 0.88;
            }
            // Viable band [0.0015, 0.18]
            double dh = 0.0;
            if (a_bar[i] < 0.0015) dh = 0.08 * (0.0015 - a_bar[i]) * 200.0;
            else if (a_bar[i] > 0.18) dh = -0.03 * (a_bar[i] - 0.18) * 5.0;
            else dh = -0.015 * h[i];
            h[i] = clip(h[i] + dh, -1.5, 1.5);
        }

        // 5. Update multidimensional context m(t) (unless frozen or scalar)
        if (!m_frozen && !is_scalar_arm(arm)) {
            // Compute 6 internal signals
            double novelty = 0.0, pe_sum = 0.0, coh_num = 0.0, coh_den = 1e-8;
            for (int i = 0; i < N_NODES; ++i) {
                double ext = ext_drive.empty() ? 0.0 : ext_drive[i];
                novelty += std::abs(ext - x_ext_ema[i]);
                x_ext_ema[i] = 0.85 * x_ext_ema[i] + 0.15 * ext;
                pe_sum += std::abs(a[i] - pred[i]);
                coh_num += a[i] * a_fast[i];
                coh_den += a[i] * a[i];
            }
            novelty /= N_NODES;
            double pe = pe_sum / N_NODES;
            pe_fast = 0.8 * pe_fast + 0.2 * pe;
            pe_slow = 0.96 * pe_slow + 0.04 * pe;
            double lp = clip((pe_slow - pe_fast) * 10.0, -1.0, 1.0);
            double coherence = clip(coh_num / std::sqrt(coh_den + 1e-8), 0.0, 1.0);

            // Project population activity deviation onto unsupervised Sanger-adapted P_ctx
            // Heterogeneous timescales across the 6 dimensions
            static constexpr double alpha_m[D_MOD] = {0.32, 0.22, 0.14, 0.08, 0.04, 0.02};
            std::vector<double> y_proj(D_MOD, 0.0);
            for (int d = 0; d < D_MOD; ++d) {
                double proj = 0.0;
                const double* p_row = &p_ctx[d * N_NODES];
                for (int i = 0; i < N_NODES; ++i) proj += p_row[i] * (a[i] - a_bar[i]);
                y_proj[d] = proj;
                double drive_d = 0.0;
                if (d == 0) drive_d = 1.6 * proj + 0.4 * (novelty * 15.0 - 0.05);
                else if (d == 1) drive_d = 1.6 * proj + 0.3 * (coherence - 0.25);
                else if (d == 2) drive_d = 1.6 * proj + 0.4 * (pe * 15.0 - 0.08);
                else if (d == 3) drive_d = 1.8 * proj + 0.3 * lp;
                else if (d == 4) drive_d = 2.0 * proj;
                else drive_d = 2.0 * proj;

                m[d] = clip((1.0 - alpha_m[d]) * m[d] + alpha_m[d] * drive_d, -2.0, 2.0);
            }

            // Online Sanger's Generalized Hebbian Algorithm (GHA) for P_ctx during acquisition
            if (learn_receptors) {
                constexpr double eta_p = 0.008;
                for (int i = 0; i < N_NODES; ++i) {
                    double xi = a[i] - a_bar[i];
                    if (std::abs(xi) < 0.02) continue;
                    double recon = 0.0;
                    for (int d = 0; d < D_MOD; ++d) {
                        recon += y_proj[d] * p_ctx[d * N_NODES + i];
                        double dp = eta_p * y_proj[d] * (xi - recon);
                        p_ctx[d * N_NODES + i] = clip(p_ctx[d * N_NODES + i] + dp, -0.5, 0.5);
                    }
                }
                // Soft row-norm stabilization to prevent drift
                for (int d = 0; d < D_MOD; ++d) {
                    double n2 = 1e-8;
                    for (int i = 0; i < N_NODES; ++i) n2 += p_ctx[d * N_NODES + i] * p_ctx[d * N_NODES + i];
                    if (n2 > 1.2 || n2 < 0.8) {
                        double inv = 1.0 / std::sqrt(n2);
                        for (int i = 0; i < N_NODES; ++i) p_ctx[d * N_NODES + i] *= inv;
                    }
                }
            }
        }

        // 6. Selective plasticity gating & prediction-error-modulated Hebbian/Oja learning
        if (learn_weights) {
            constexpr double eta_0 = 0.065;
            for (int post = 0; post < N_NODES; ++post) {
                if (a[post] < 0.02 && pred[post] < 0.05) continue;
                double eta_i = eta_0;
                if (!is_scalar_arm(arm)) {
                    eta_i *= clip(std::exp(dot_p[post]), 0.05, 3.0);
                }
                const int base = post * K_REC;
                for (int k = 0; k < K_REC; ++k) {
                    Edge& e = edges[base + k];
                    double pre_act = a_prev[e.pre];
                    if (pre_act < 0.02) continue;
                    // Predictive-error-sensitive Hebbian + Oja stabilization:
                    // strengthens co-active pairs, weakens unconfirmed predictions (pred > a)
                    double err_term = (a[post] - 0.65 * pred[post]);
                    double dw = eta_i * (err_term * pre_act - 1.20 * a[post] * a[post] * e.w);
                    e.w = clip(e.w + dw, 0.0, 0.052);
                }
            }
        }

        // 7. Experience-adapted receptor plasticity (local, unsupervised)
        if (learn_receptors && !m_frozen && !is_scalar_arm(arm)) {
            double m_norm2 = 1e-8;
            for (int d = 0; d < D_MOD; ++d) m_norm2 += m_eff[d] * m_eff[d];
            if (m_norm2 > 0.005) {
                for (int i = 0; i < N_NODES; ++i) {
                    double dev = a[i] - a_bar[i];
                    if (std::abs(dev) < 0.03) continue;
                    for (int d = 0; d < D_MOD; ++d) {
                        r_gain[i * D_MOD + d] = clip(r_gain[i * D_MOD + d] + 0.030 * dev * m_eff[d] - 0.0008 * r_gain[i * D_MOD + d], -1.8, 1.8);
                        r_plast[i * D_MOD + d] = clip(r_plast[i * D_MOD + d] + 0.035 * dev * m_eff[d] - 0.0008 * r_plast[i * D_MOD + d], -2.0, 2.0);
                    }
                }
            }
        }

        check_finite();
    }
};

void set_ens(std::vector<double>& drive, Ensemble e, double val) {
    int s = ens_start(e);
    for (int i = s; i < s + ENS_SIZE; ++i) drive[i] = val;
}

struct SeedResult {
    uint64_t seed = 0;
    std::string arm;
    // Part A: Competing context retrieval
    double a_c1_under_ctxA = 0.0;
    double a_c2_under_ctxA = 0.0;
    double a_c1_under_ctxB = 0.0;
    double a_c2_under_ctxB = 0.0;
    double ctxA_margin = 0.0; // C1 - C2 under Ctx-A
    double ctxB_margin = 0.0; // C2 - C1 under Ctx-B
    // Part B: Regime shift protection (B1 -> C1_new while A2 -> C2 untouched)
    double s1_b1c1 = 0.0;
    double s1_a2c2 = 0.0;
    double s2_rev_cutb = 0.0; // C1_new - C1_old when cued with B1
    double s2_a2c2 = 0.0;     // C2 when cued with A2 (retention of untouched domain)
    // Part C: Dormancy/saturation recovery & legitimate rest
    double dorm_recovery = 0.0; // activity after release from 0.0 clamp
    double sat_recovery = 0.0;  // return toward viable band after 1.0 clamp
    double rest_mean_act = 0.0; // mean activity during empty rest window
    double mean_activity = 0.0; // overall mean activity
    uint64_t idle_sw = 0;
    bool finite_audit = true;
};

struct TransplantResult {
    uint64_t seed = 0;
    double c1_with_mA = 0.0;
    double c2_with_mA = 0.0;
    double c1_with_mB = 0.0;
    double c2_with_mB = 0.0;
    double flip_margin = 0.0; // (c1_mA - c2_mA) + (c2_mB - c1_mB)
    double mean_act_mA = 0.0;
    double mean_act_mB = 0.0;
    double mean_activity_diff = 0.0;
    bool finite_audit = true;
};

struct TrajectoryPoint {
    int step;
    std::string phase;
    double a_c1;
    double a_c2;
    double a_c1_new;
    double m_norm;
    double mean_act;
};

SeedResult run_arm(uint64_t seed, Arm arm, TransplantResult* out_transplant = nullptr, std::vector<TrajectoryPoint>* out_traj = nullptr) {
    Medium med(seed, arm);
    std::vector<double> drive(N_NODES, 0.0);
    std::vector<double> empty_drive(N_NODES, 0.0);

    double act_accum = 0.0;
    int act_steps = 0;
    auto tick = [&](const std::vector<double>& d, bool lw, bool lr, bool track_idle = false, const std::string& phase = "", int step_idx = -1) {
        med.step(d, lw, lr, track_idle);
        act_accum += med.mean_activity();
        act_steps++;
        if (out_traj && step_idx >= 0 && step_idx % 20 == 0) {
            double mn = 0.0;
            for (int d_i = 0; d_i < D_MOD; ++d_i) mn += med.m[d_i] * med.m[d_i];
            out_traj->push_back({step_idx, phase, med.ensemble_mean(Ensemble::C1), med.ensemble_mean(Ensemble::C2),
                                 med.ensemble_mean(Ensemble::C1_NEW), std::sqrt(mn), med.mean_activity()});
        }
    };

    // --- Phase 1: Continuous Acquisition (Ctx-A and Ctx-B interleaved with alternating order, NO mood oracle!) ---
    for (int block = 0; block < 48; ++block) {
        auto run_ctxA = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.6);
            set_ens(drive, Ensemble::C1, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);

            // A1 -> B1 -> C1
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.5);
            set_ens(drive, Ensemble::A1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            for (int t = 0; t < 3; ++t) tick(empty_drive, false, false);
        };
        auto run_ctxB = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.6);
            set_ens(drive, Ensemble::C2, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true);

            // A2 -> B2 -> C2
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.5);
            set_ens(drive, Ensemble::A2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true);
            for (int t = 0; t < 3; ++t) tick(empty_drive, false, false);
        };
        if (block % 2 == 0) {
            run_ctxA();
            if (block == 46) med.m_ctxA_snap = med.m;
            run_ctxB();
            if (block == 46) med.m_ctxB_snap = med.m;
        } else {
            run_ctxB();
            if (block == 47) med.m_ctxB_snap = med.m;
            run_ctxA();
            if (block == 47) med.m_ctxA_snap = med.m;
        }
    }

    SeedResult res;
    res.seed = seed;
    res.arm = arm_name(arm);

    // --- Causal Gold-Standard Context Transplant (for both SOFT_DIVISIVE_MOD and HARD_KWTA_MOD) ---
    if (out_transplant && !is_scalar_arm(arm)) {
        // Settle to neutral rest first
        for (int t = 0; t < 25; ++t) med.step(empty_drive, false, false);
        Medium medA = med; // exact copy: same W, same a_hist, same h, same r
        Medium medB = med;
        // Match L2 norm of transplanted context vectors so neither arm has larger gain spread
        double normA = 1e-8, normB = 1e-8;
        for (int d = 0; d < D_MOD; ++d) {
            normA += med.m_ctxA_snap[d] * med.m_ctxA_snap[d];
            normB += med.m_ctxB_snap[d] * med.m_ctxB_snap[d];
        }
        normA = std::sqrt(normA);
        normB = std::sqrt(normB);
        double target_norm = 0.5 * (normA + normB);
        for (int d = 0; d < D_MOD; ++d) {
            medA.m[d] = med.m_ctxA_snap[d] * (target_norm / normA);
            medB.m[d] = med.m_ctxB_snap[d] * (target_norm / normB);
        }
        medA.m_frozen = true; // hold transplanted m fixed during 6-step cue probe
        medB.m_frozen = true;

        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CUE_X, 0.9); // ONLY ambiguous cue X!
        double c1A = 0, c2A = 0, c1B = 0, c2B = 0, actA = 0, actB = 0;
        for (int t = 0; t < 6; ++t) {
            medA.step(t < 2 ? drive : empty_drive, false, false);
            medB.step(t < 2 ? drive : empty_drive, false, false);
            // Match instantaneous aggregate activity by uniform scalar scaling (preserves relative routing)
            double mA_act = medA.mean_activity();
            double mB_act = medB.mean_activity();
            if (mA_act > 1e-6 && mB_act > 1e-6) {
                double m_avg = 0.5 * (mA_act + mB_act);
                double sA = m_avg / mA_act;
                double sB = m_avg / mB_act;
                for (int i = 0; i < N_NODES; ++i) {
                    medA.a[i] = clip(medA.a[i] * sA, 0.0, 1.0);
                    medB.a[i] = clip(medB.a[i] * sB, 0.0, 1.0);
                }
            }
            if (t >= 2) {
                c1A += medA.ensemble_mean(Ensemble::C1);
                c2A += medA.ensemble_mean(Ensemble::C2);
                c1B += medB.ensemble_mean(Ensemble::C1);
                c2B += medB.ensemble_mean(Ensemble::C2);
            }
            actA += medA.mean_activity();
            actB += medB.mean_activity();
        }
        out_transplant->seed = seed;
        out_transplant->c1_with_mA = c1A / 4.0;
        out_transplant->c2_with_mA = c2A / 4.0;
        out_transplant->c1_with_mB = c1B / 4.0;
        out_transplant->c2_with_mB = c2B / 4.0;
        out_transplant->flip_margin = (out_transplant->c1_with_mA - out_transplant->c2_with_mA) +
                                      (out_transplant->c2_with_mB - out_transplant->c1_with_mB);
        out_transplant->mean_act_mA = actA / 6.0;
        out_transplant->mean_act_mB = actB / 6.0;
        out_transplant->mean_activity_diff = std::abs(out_transplant->mean_act_mA - out_transplant->mean_act_mB);
        out_transplant->finite_audit = medA.finite_audit && medB.finite_audit;
    }

    // --- Part A: Cued Context Retrieval (CtxA_cue -> gap -> X, then CtxB_cue -> gap -> X) ---
    for (int t = 0; t < 20; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CTXA_CUE, 0.85);
    for (int t = 0; t < 12; ++t) tick(drive, false, false, false, "PartA_CtxA_prime", t);
    for (int t = 0; t < 4; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CUE_X, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false, false, "PartA_CtxA_probe", t);
        res.a_c1_under_ctxA += med.ensemble_mean(Ensemble::C1);
        res.a_c2_under_ctxA += med.ensemble_mean(Ensemble::C2);
    }
    res.a_c1_under_ctxA /= 4.0;
    res.a_c2_under_ctxA /= 4.0;
    res.ctxA_margin = res.a_c1_under_ctxA - res.a_c2_under_ctxA;

    for (int t = 0; t < 40; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CTXB_CUE, 0.85);
    for (int t = 0; t < 16; ++t) tick(drive, false, false, false, "PartA_CtxB_prime", t);
    for (int t = 0; t < 4; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CUE_X, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false, false, "PartA_CtxB_probe", t);
        res.a_c1_under_ctxB += med.ensemble_mean(Ensemble::C1);
        res.a_c2_under_ctxB += med.ensemble_mean(Ensemble::C2);
    }
    res.a_c1_under_ctxB /= 4.0;
    res.a_c2_under_ctxB /= 4.0;
    res.ctxB_margin = res.a_c2_under_ctxB - res.a_c1_under_ctxB;

    // --- Part B: Selective Stability-Plasticity / Regime Shift Protection ---
    // Baseline S1 probes: B1 -> C1, A2 -> C2
    for (int t = 0; t < 15; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::B1, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false);
        res.s1_b1c1 += med.ensemble_mean(Ensemble::C1);
    }
    res.s1_b1c1 /= 4.0;

    for (int t = 0; t < 15; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::A2, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    for (int t = 0; t < 5; ++t) {
        tick(empty_drive, false, false);
        res.s1_a2c2 += med.ensemble_mean(Ensemble::C2);
    }
    res.s1_a2c2 /= 5.0;

    // Regime Shift on Ctx-A: B1 -> C1_new (with CtxA_cue active, Ctx-B untouched!)
    for (int rep = 0; rep < 60; ++rep) {
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CTXA_CUE, 0.85);
        set_ens(drive, Ensemble::B1, 0.90);
        for (int t = 0; t < 2; ++t) tick(drive, true, true, false, "PartB_RegimeShift", rep);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CTXA_CUE, 0.60);
        set_ens(drive, Ensemble::C1_NEW, 0.95);
        for (int t = 0; t < 3; ++t) tick(drive, true, true);
        for (int t = 0; t < 3; ++t) tick(empty_drive, false, false);
    }

    // Also run brief non-specific noise/interleaved updates to test if untouched Ctx-B is protected
    for (int t = 0; t < 15; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::B1, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    double s2_c1_new = 0.0, s2_c1_old = 0.0;
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false);
        s2_c1_new += med.ensemble_mean(Ensemble::C1_NEW);
        s2_c1_old += med.ensemble_mean(Ensemble::C1);
    }
    res.s2_rev_cutb = (s2_c1_new - s2_c1_old) / 4.0;

    for (int t = 0; t < 15; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::A2, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    for (int t = 0; t < 5; ++t) {
        tick(empty_drive, false, false);
        res.s2_a2c2 += med.ensemble_mean(Ensemble::C2);
    }
    res.s2_a2c2 /= 5.0;

    // --- Part C: Local Dormancy/Saturation Recovery & Legitimate Rest ---
    // 1. Legitimate rest during empty window (60 steps, track_idle_writes = true)
    double rest_sum = 0.0;
    for (int t = 0; t < 60; ++t) {
        tick(empty_drive, false, false, true, "PartC_Rest", t);
        rest_sum += med.mean_activity();
    }
    res.rest_mean_act = rest_sum / 60.0;

    // 2. Perturb C1 subpopulation to dormancy (clamp a=0 for 60 steps -> let deprivation build, then release)
    int c1_s = ens_start(Ensemble::C1);
    for (int t = 0; t < 60; ++t) {
        for (int i = c1_s; i < c1_s + ENS_SIZE; ++i) {
            med.a[i] = 0.0;
            med.a_bar[i] *= 0.85; // accelerate local deprivation under forced clamp
        }
        tick(empty_drive, false, false);
    }
    // Release and measure spontaneous/cue-assisted recovery over 15 steps
    double dorm_sum = 0.0;
    for (int t = 0; t < 15; ++t) {
        tick(empty_drive, false, false);
        dorm_sum += med.ensemble_mean(Ensemble::C1);
    }
    res.dorm_recovery = dorm_sum / 15.0;

    // 3. Perturb C2 subpopulation to saturation (1.0) and measure recovery toward viable band
    int c2_s = ens_start(Ensemble::C2);
    for (int i = c2_s; i < c2_s + ENS_SIZE; ++i) med.a[i] = 1.0;
    for (int t = 0; t < 20; ++t) tick(empty_drive, false, false);
    res.sat_recovery = 1.0 - med.ensemble_mean(Ensemble::C2); // higher = recovered from 1.0 saturation

    res.mean_activity = act_accum / std::max(1, act_steps);
    res.idle_sw = med.sensory_writes;
    res.finite_audit = med.finite_audit;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<uint64_t> roots = {17001, 17002, 17003, 17004};
    std::string out_path = "runs/so07_mod_disc.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) roots.push_back(std::stoull(tok));
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string commit_sha = get_commit_sha();

    std::vector<std::vector<SeedResult>> all_results(static_cast<int>(Arm::COUNT));
    std::vector<TransplantResult> transplants_soft;
    std::vector<TransplantResult> transplants_kwta;
    std::vector<TrajectoryPoint> exemplar_traj;

    for (size_t s_idx = 0; s_idx < roots.size(); ++s_idx) {
        uint64_t r = roots[s_idx];
        for (int a_idx = 0; a_idx < static_cast<int>(Arm::COUNT); ++a_idx) {
            Arm arm = static_cast<Arm>(a_idx);
            TransplantResult tr;
            std::vector<TrajectoryPoint> traj;
            SeedResult sr = run_arm(r, arm,
                                    (!is_scalar_arm(arm) ? &tr : nullptr),
                                    (s_idx == 0 && arm == Arm::SOFT_DIVISIVE_MOD ? &traj : nullptr));
            all_results[a_idx].push_back(sr);
            if (arm == Arm::SOFT_DIVISIVE_MOD) {
                transplants_soft.push_back(tr);
                if (s_idx == 0) exemplar_traj = traj;
            } else if (arm == Arm::HARD_KWTA_MOD) {
                transplants_kwta.push_back(tr);
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("EXP-0012 SO-07 Epoch 2B: Soft-Divisive vs Hard-kWTA (256/4096=6.25%%) (N=%d, seeds=%zu, wall=%.2fs, sha=%s)\n",
                N_NODES, roots.size(), wall_s, commit_sha.c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n  \"substrate\": \"SO07_MULTIDIM_MOD_OJA\",\n  \"n_nodes\": " << N_NODES
       << ",\n  \"d_mod\": " << D_MOD
       << ",\n  \"commit_sha\": \"" << commit_sha << "\""
       << ",\n  \"wall_s\": " << wall_s
       << ",\n  \"arms\": {\n";

    for (int a_idx = 0; a_idx < static_cast<int>(Arm::COUNT); ++a_idx) {
        const auto& vec = all_results[a_idx];
        double mcA = 0, mcB = 0, ms2r = 0, ms2a = 0, mdorm = 0, msat = 0, mrest = 0, mact = 0;
        uint64_t msw = 0;
        bool fin = true;
        for (const auto& r : vec) {
            mcA += r.ctxA_margin; mcB += r.ctxB_margin;
            ms2r += r.s2_rev_cutb; ms2a += r.s2_a2c2;
            mdorm += r.dorm_recovery; msat += r.sat_recovery;
            mrest += r.rest_mean_act; mact += r.mean_activity;
            msw += r.idle_sw; fin &= r.finite_audit;
        }
        double n = static_cast<double>(vec.size());
        mcA /= n; mcB /= n; ms2r /= n; ms2a /= n; mdorm /= n; msat /= n; mrest /= n; mact /= n;

        std::printf("  %-24s | ctxA=%.4f ctxB=%.4f | s2_rev=%.4f s2_a2c2=%.4f | dorm=%.4f sat=%.4f rest=%.4f | act=%.4f sw=%llu fin=%d\n",
                    arm_name(static_cast<Arm>(a_idx)), mcA, mcB, ms2r, ms2a, mdorm, msat, mrest, mact,
                    static_cast<unsigned long long>(msw), fin ? 1 : 0);

        if (a_idx > 0) js << ",\n";
        js << "    \"" << arm_name(static_cast<Arm>(a_idx)) << "\": {"
           << "\"ctxA_margin\": " << mcA << ", \"ctxB_margin\": " << mcB
           << ", \"s2_rev_cutb\": " << ms2r << ", \"s2_a2c2\": " << ms2a
           << ", \"dorm_recovery\": " << mdorm << ", \"sat_recovery\": " << msat
           << ", \"rest_mean_act\": " << mrest << ", \"mean_activity\": " << mact
           << ", \"idle_sw\": " << msw << ", \"finite_audit\": " << (fin ? "true" : "false")
           << ", \"per_seed\": [";
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& r = vec[i];
            if (i > 0) js << ",";
            js << "{\"seed\":" << r.seed
               << ",\"ctxA_margin\":" << r.ctxA_margin << ",\"ctxB_margin\":" << r.ctxB_margin
               << ",\"s2_rev_cutb\":" << r.s2_rev_cutb << ",\"s2_a2c2\":" << r.s2_a2c2
               << ",\"dorm_recovery\":" << r.dorm_recovery << ",\"sat_recovery\":" << r.sat_recovery
               << ",\"rest_mean_act\":" << r.rest_mean_act << ",\"mean_activity\":" << r.mean_activity
               << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_audit ? "true" : "false") << "}";
        }
        js << "]}";
    }

    auto emit_transplant = [&](const char* label, const std::vector<TransplantResult>& tvec) {
        double m_flip = 0, m_diff = 0, m_actA = 0, m_actB = 0;
        bool tr_fin = true;
        for (const auto& t : tvec) {
            m_flip += t.flip_margin;
            m_diff += t.mean_activity_diff;
            m_actA += t.mean_act_mA;
            m_actB += t.mean_act_mB;
            tr_fin &= t.finite_audit;
        }
        double tn = static_cast<double>(tvec.size());
        m_flip /= tn; m_diff /= tn; m_actA /= tn; m_actB /= tn;
        std::printf("  %-24s | flip_margin=%.4f | act_mA=%.4f act_mB=%.4f (diff=%.5f) | fin=%d\n",
                    label, m_flip, m_actA, m_actB, m_diff, tr_fin ? 1 : 0);
        js << ",\n  \"" << label << "\": {"
           << "\"flip_margin\": " << m_flip
           << ", \"mean_act_mA\": " << m_actA << ", \"mean_act_mB\": " << m_actB
           << ", \"mean_activity_diff\": " << m_diff
           << ", \"finite_audit\": " << (tr_fin ? "true" : "false")
           << ", \"per_seed\": [";
        for (size_t i = 0; i < tvec.size(); ++i) {
            const auto& t = tvec[i];
            if (i > 0) js << ",";
            js << "{\"seed\":" << t.seed
               << ",\"c1_with_mA\":" << t.c1_with_mA << ",\"c2_with_mA\":" << t.c2_with_mA
               << ",\"c1_with_mB\":" << t.c1_with_mB << ",\"c2_with_mB\":" << t.c2_with_mB
               << ",\"flip_margin\":" << t.flip_margin
               << ",\"mean_activity_diff\":" << t.mean_activity_diff
               << ",\"finite_audit\":" << (t.finite_audit ? "true" : "false") << "}";
        }
        js << "]}";
    };

    js << "\n  }";
    emit_transplant("TRANSPLANT_SOFT_DIVISIVE", transplants_soft);
    emit_transplant("TRANSPLANT_HARD_KWTA", transplants_kwta);
    js << ",\n  \"trajectory_exemplars\": [";
    for (size_t i = 0; i < exemplar_traj.size(); ++i) {
        const auto& p = exemplar_traj[i];
        if (i > 0) js << ",";
        js << "{\"step\":" << p.step << ",\"phase\":\"" << p.phase << "\",\"a_c1\":" << p.a_c1
           << ",\"a_c2\":" << p.a_c2 << ",\"a_c1_new\":" << p.a_c1_new
           << ",\"m_norm\":" << p.m_norm << ",\"mean_act\":" << p.mean_act << "}";
    }
    js << "]\n}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to write " << out_path << "\n";
        return 1;
    }
    ofs << js.str();
    std::printf("Wrote %s\n", out_path.c_str());
    return 0;
}
