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

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int N_NODES = 4096;
constexpr int K_REC = 48;
constexpr int D_MOD = 6;
constexpr int ENS_SIZE = 48;
constexpr int K_WTA = 256;       // 6.25% of 4096
constexpr int N_COLS = 64;       // 64 micro-columns
constexpr int COL_SIZE = 64;     // 64 nodes per micro-column (64 * 64 = 4096)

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

enum class CompLaw : int {
    SOFT_DIVISIVE = 0,
    LOCAL_COLUMN_SOFTMAX = 1,
    LEAKY_SOFT_KWTA = 2,
    HARD_GLOBAL_KWTA = 3,
    COUNT = 4
};

const char* comp_name(CompLaw c) {
    switch (c) {
        case CompLaw::SOFT_DIVISIVE: return "SOFT_DIVISIVE";
        case CompLaw::LOCAL_COLUMN_SOFTMAX: return "LOCAL_COLUMN_SOFTMAX";
        case CompLaw::LEAKY_SOFT_KWTA: return "LEAKY_SOFT_KWTA";
        case CompLaw::HARD_GLOBAL_KWTA: return "HARD_GLOBAL_KWTA";
        default: return "UNKNOWN";
    }
}

enum class ModMode : int {
    DYNAMIC_MOD = 0,
    SCALAR_ONLY = 1,
    SHUFFLED_M = 2,
    COUNT = 3
};

const char* mod_name(ModMode m) {
    switch (m) {
        case ModMode::DYNAMIC_MOD: return "DYNAMIC_MOD";
        case ModMode::SCALAR_ONLY: return "SCALAR_ONLY";
        case ModMode::SHUFFLED_M: return "SHUFFLED_M";
        default: return "UNKNOWN";
    }
}

enum class AdaptMode : int {
    BOTH_LEARNED = 0,
    FIXED_RECEPTORS_LEARNED_PCTX = 1,
    LEARNED_RECEPTORS_FIXED_PCTX = 2,
    BOTH_FIXED = 3,
    COUNT = 4
};

const char* adapt_name(AdaptMode a) {
    switch (a) {
        case AdaptMode::BOTH_LEARNED: return "BOTH_LEARNED";
        case AdaptMode::FIXED_RECEPTORS_LEARNED_PCTX: return "FIXED_RECEPTORS_LEARNED_PCTX";
        case AdaptMode::LEARNED_RECEPTORS_FIXED_PCTX: return "LEARNED_RECEPTORS_FIXED_PCTX";
        case AdaptMode::BOTH_FIXED: return "BOTH_FIXED";
        default: return "UNKNOWN";
    }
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
    CompLaw comp_law = CompLaw::SOFT_DIVISIVE;
    ModMode mod_mode = ModMode::DYNAMIC_MOD;
    AdaptMode adapt_mode = AdaptMode::BOTH_LEARNED;

    // Separate RNG for SHUFFLED_M so base initialization & sensory streams never diverge
    std::mt19937_64 shuffle_rng;

    // Network state
    std::vector<double> a;
    std::vector<double> a_prev;
    std::vector<double> a_bar;
    std::vector<double> a_fast;
    std::vector<double> pred;
    std::vector<double> h;
    std::vector<double> reb;
    std::vector<double> fatigue;

    std::vector<Edge> edges;

    std::vector<double> m;
    std::vector<double> m_ctxA_snap;
    std::vector<double> m_ctxB_snap;

    std::vector<double> r_gain;
    std::vector<double> r_plast;
    std::vector<double> p_ctx;

    std::vector<double> x_ext_ema;
    double pe_fast = 0.0;
    double pe_slow = 0.0;
    bool m_frozen = false;
    bool finite_audit = true;
    uint64_t sensory_writes = 0;
    int kwta_max_kept = 0;

    explicit Medium(uint64_t seed)
        : root(seed),
          shuffle_rng(seed ^ 0x517cc1b727220a95ULL),
          a(N_NODES, 0.0), a_prev(N_NODES, 0.0), a_bar(N_NODES, 0.05), a_fast(N_NODES, 0.0),
          pred(N_NODES, 0.0), h(N_NODES, 0.0), reb(N_NODES, 0.0), fatigue(N_NODES, 0.0),
          edges(N_NODES * K_REC),
          m(D_MOD, 0.0), m_ctxA_snap(D_MOD, 0.0), m_ctxB_snap(D_MOD, 0.0),
          r_gain(N_NODES * D_MOD, 0.0), r_plast(N_NODES * D_MOD, 0.0),
          p_ctx(D_MOD * N_NODES, 0.0), x_ext_ema(N_NODES, 0.0) {
        init(seed);
    }

    void init(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> norm01(0.0, 1.0);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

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
                if ((pa || pb) && uni01(rng) < 0.70) {
                    if (pa) {
                        pre = (uni01(rng) < 0.45)
                                  ? (ens_start(Ensemble::CUE_X) + static_cast<int>(uni01(rng) * (ens_start(Ensemble::A2) - ens_start(Ensemble::CUE_X))))
                                  : (528 + static_cast<int>(uni01(rng) * (2304 - 528)));
                    } else {
                        pre = (uni01(rng) < 0.45)
                                  ? (ens_start(Ensemble::A2) + static_cast<int>(uni01(rng) * (ens_start(Ensemble::ROUTINE_R) - ens_start(Ensemble::A2))))
                                  : (2304 + static_cast<int>(uni01(rng) * (N_NODES - 2304)));
                    }
                    if (pre == post) pre = (post + 1) % N_NODES;
                } else {
                    do {
                        pre = static_cast<int>(uni01(rng) * N_NODES);
                    } while (pre == post);
                }
                if (k < 12 && (pa || pb)) {
                    pre = ens_start(Ensemble::CUE_X) + (post + k) % ENS_SIZE;
                }
                Edge& e = edges[post * K_REC + k];
                e.pre = pre;
                e.w = 0.005 * uni01(rng);
                e.trace = 0.0;
            }

            double norm_g = 0.0, norm_p = 0.0;
            for (int d = 0; d < D_MOD; ++d) {
                double vg = norm01(rng);
                double vp = vg * 0.8 + norm01(rng) * 0.4;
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

    void step(const std::vector<double>& ext_drive, bool learn_weights, bool learn_ctx, bool track_idle_writes = false) {
        a_prev = a;

        // 1. Effective context vector m_eff
        std::vector<double> m_eff(D_MOD, 0.0);
        if (mod_mode == ModMode::SCALAR_ONLY) {
            // m_eff stays 0
        } else if (mod_mode == ModMode::SHUFFLED_M) {
            std::vector<int> perm(D_MOD);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), shuffle_rng);
            for (int d = 0; d < D_MOD; ++d) m_eff[d] = m[perm[d]];
        } else {
            m_eff = m;
        }

        // 2. Receptor dot products
        std::vector<double> dot_g(N_NODES, 0.0);
        std::vector<double> dot_p(N_NODES, 0.0);
        double mean_dot_g = 0.0;
        for (int i = 0; i < N_NODES; ++i) {
            double dg = 0.0, dp = 0.0;
            const int base = i * D_MOD;
            for (int d = 0; d < D_MOD; ++d) {
                dg += r_gain[base + d] * m_eff[d];
                dp += r_plast[base + d] * m_eff[d];
            }
            dot_g[i] = dg;
            dot_p[i] = dp;
            mean_dot_g += dg;
        }
        mean_dot_g /= N_NODES;

        // 3. Recurrent propagation + Competition Law
        double total_act_prev = 0.0;
        for (int i = 0; i < N_NODES; ++i) total_act_prev += a_prev[i];
        double mean_act_prev = total_act_prev / N_NODES;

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

        std::vector<double> raw_in(N_NODES, 0.0);
        double global_inh_kwta = 2.4 * std::max(0.0, mean_act_prev - 0.025);

        for (int i = 0; i < N_NODES; ++i) {
            double rec = 0.0;
            double local_act = 0.0;
            const int base = i * K_REC;
            for (int k = 0; k < K_REC; ++k) {
                const Edge& e = edges[base + k];
                double ap = a_prev[e.pre];
                rec += e.w * ap;
                local_act += ap;
            }
            local_act /= K_REC;
            pred[i] = clip(rec, 0.0, 1.0);

            double ext = ext_drive.empty() ? 0.0 : ext_drive[i];
            if (track_idle_writes && ext > 1e-9) sensory_writes++;

            double g_i = clip(g_vec[i] * g_norm_ratio, 0.35, 2.2);
            double reb_i = (h[i] > 0.72) ? clip(0.35 * (h[i] - 0.72), 0.0, 0.22) : 0.0;
            reb[i] = reb_i;

            double exc = g_i * (0.95 * rec + ext) + reb_i - 0.50 * fatigue[i];
            double drive = 0.0;
            if (comp_law == CompLaw::SOFT_DIVISIVE) {
                // Canonical local divisive normalization (Carandini & Heeger 2012)
                // Calibrated so mean_train_act matches ~0.024 without global k-WTA
                double pool = 0.25 * local_act + 0.75 * mean_act_prev;
                drive = exc / (1.0 + 3.5 * pool);
                raw_in[i] = clip(0.20 * a_prev[i] + 0.80 * std::tanh(std::max(0.0, drive - 0.16)), 0.0, 1.0);
            } else if (comp_law == CompLaw::LOCAL_COLUMN_SOFTMAX) {
                // Local pre-competition drive with mild local divisive stabilization
                drive = exc / (1.0 + 1.2 * local_act);
                raw_in[i] = clip(0.20 * a_prev[i] + 0.80 * std::tanh(std::max(0.0, drive - 0.16)), 0.0, 1.0);
            } else {
                // LEAKY_SOFT_KWTA & HARD_GLOBAL_KWTA share the same pre-WTA drive
                drive = exc - global_inh_kwta;
                raw_in[i] = clip(0.20 * a_prev[i] + 0.80 * std::tanh(std::max(0.0, drive - 0.16)), 0.0, 1.0);
            }
        }

        // Apply competition post-transform
        if (comp_law == CompLaw::LOCAL_COLUMN_SOFTMAX) {
            constexpr double temp = 0.28;
            constexpr double c_col = 0.015;
            constexpr double col_scale = 1.25;
            for (int c = 0; c < N_COLS; ++c) {
                int s = c * COL_SIZE;
                double col_sum = 0.0;
                double max_r = 0.0;
                for (int i = s; i < s + COL_SIZE; ++i) {
                    col_sum += raw_in[i];
                    if (raw_in[i] > max_r) max_r = raw_in[i];
                }
                if (col_sum <= 1e-12) {
                    for (int i = s; i < s + COL_SIZE; ++i) raw_in[i] = 0.0;
                    continue;
                }
                double sum_w = 0.0;
                double w_buf[COL_SIZE];
                for (int j = 0; j < COL_SIZE; ++j) {
                    double r = raw_in[s + j];
                    if (r > 0.0) {
                        double wj = std::exp((r - max_r) / temp);
                        w_buf[j] = wj;
                        sum_w += wj;
                    } else {
                        w_buf[j] = 0.0;
                    }
                }
                double col_budget = col_scale * col_sum / (1.0 + c_col * col_sum);
                double inv_w = 1.0 / std::max(1e-12, sum_w);
                for (int j = 0; j < COL_SIZE; ++j) {
                    raw_in[s + j] = clip(col_budget * (w_buf[j] * inv_w), 0.0, 1.0);
                }
            }
        } else if (comp_law == CompLaw::LEAKY_SOFT_KWTA || comp_law == CompLaw::HARD_GLOBAL_KWTA) {
            std::vector<double> tmp = raw_in;
            std::nth_element(tmp.begin(), tmp.end() - K_WTA, tmp.end());
            double kth = *(tmp.end() - K_WTA);
            if (kth > 0.0) {
                int n_gt = 0;
                for (int i = 0; i < N_NODES; ++i) {
                    if (raw_in[i] > kth) n_gt++;
                }
                int ties_allowed = std::max(0, K_WTA - n_gt);
                int ties_kept = 0;
                int kept = 0;
                double sub_scale = (comp_law == CompLaw::LEAKY_SOFT_KWTA) ? 0.15 : 0.0;
                for (int i = 0; i < N_NODES; ++i) {
                    if (raw_in[i] > kth) {
                        kept++;
                    } else if (raw_in[i] == kth && ties_kept < ties_allowed) {
                        ties_kept++;
                        kept++;
                    } else {
                        raw_in[i] *= sub_scale;
                    }
                }
                if (kept > kwta_max_kept) kwta_max_kept = kept;
            }
        }
        a = raw_in;

        // 4. Homeostatic gain h_i(t) and fatigue
        for (int i = 0; i < N_NODES; ++i) {
            a_bar[i] = 0.98 * a_bar[i] + 0.02 * a[i];
            a_fast[i] = 0.70 * a_fast[i] + 0.30 * a[i];
            if (a[i] > 0.70) {
                fatigue[i] = clip(fatigue[i] + 0.12 * (a[i] - 0.70), 0.0, 0.7);
            } else {
                fatigue[i] *= 0.88;
            }
            double dh = 0.0;
            if (a_bar[i] < 0.0015) dh = 0.08 * (0.0015 - a_bar[i]) * 200.0;
            else if (a_bar[i] > 0.18) dh = -0.03 * (a_bar[i] - 0.18) * 5.0;
            else dh = -0.015 * h[i];
            h[i] = clip(h[i] + dh, -1.5, 1.5);
        }

        // 5. Multidimensional context m(t) + Sanger-Oja P_ctx
        bool learn_p_ctx = learn_ctx && (adapt_mode == AdaptMode::BOTH_LEARNED || adapt_mode == AdaptMode::FIXED_RECEPTORS_LEARNED_PCTX);
        bool learn_r = learn_ctx && (adapt_mode == AdaptMode::BOTH_LEARNED || adapt_mode == AdaptMode::LEARNED_RECEPTORS_FIXED_PCTX);

        if (!m_frozen && mod_mode != ModMode::SCALAR_ONLY) {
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
                else drive_d = 2.0 * proj;

                m[d] = clip((1.0 - alpha_m[d]) * m[d] + alpha_m[d] * drive_d, -2.0, 2.0);
            }

            if (learn_p_ctx) {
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
                if (mod_mode != ModMode::SCALAR_ONLY) {
                    eta_i *= clip(std::exp(dot_p[post]), 0.05, 3.0);
                }
                const int base = post * K_REC;
                for (int k = 0; k < K_REC; ++k) {
                    Edge& e = edges[base + k];
                    double pre_act = a_prev[e.pre];
                    if (pre_act < 0.02) continue;
                    double err_term = (a[post] - 0.65 * pred[post]);
                    double dw = eta_i * (err_term * pre_act - 1.20 * a[post] * a[post] * e.w);
                    e.w = clip(e.w + dw, 0.0, 0.052);
                }
            }
        }

        // 7. Experience-adapted receptor plasticity
        if (learn_r && !m_frozen && mod_mode != ModMode::SCALAR_ONLY) {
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

struct TransplantResult {
    uint64_t seed = 0;
    double c1_with_mA = 0.0;
    double c2_with_mA = 0.0;
    double c1_with_mB = 0.0;
    double c2_with_mB = 0.0;
    double flip_margin = 0.0;
    double mean_act_mA = 0.0;
    double mean_act_mB = 0.0;
    double mean_activity_diff = 0.0;
    bool correct_sign = false;
    bool finite_audit = true;
};

struct SeedResult {
    uint64_t seed = 0;
    std::string arm_key;
    double ctxA_margin = 0.0;
    double ctxB_margin = 0.0;
    bool both_pos = false;
    double s1_b1c1 = 0.0;
    double s1_a2c2 = 0.0;
    double s2_rev_cutb = 0.0;
    double s2_a2c2 = 0.0;
    double dorm_recovery = 0.0;
    double sat_recovery = 0.0;
    double rest_mean_act = 0.0;
    double mean_train_act = 0.0;
    double mean_activity = 0.0;
    uint64_t idle_sw = 0;
    int kwta_max_kept = 0;
    bool finite_audit = true;

    bool has_transplant = false;
    TransplantResult tr_natural;
    TransplantResult tr_matched;
};

TransplantResult run_transplant_probe(const Medium& med_settled, bool match_activity) {
    Medium medA = med_settled;
    Medium medB = med_settled;

    double normA = 1e-8, normB = 1e-8;
    for (int d = 0; d < D_MOD; ++d) {
        normA += med_settled.m_ctxA_snap[d] * med_settled.m_ctxA_snap[d];
        normB += med_settled.m_ctxB_snap[d] * med_settled.m_ctxB_snap[d];
    }
    normA = std::sqrt(normA);
    normB = std::sqrt(normB);
    double target_norm = 0.5 * (normA + normB);
    for (int d = 0; d < D_MOD; ++d) {
        medA.m[d] = med_settled.m_ctxA_snap[d] * (target_norm / normA);
        medB.m[d] = med_settled.m_ctxB_snap[d] * (target_norm / normB);
    }
    medA.m_frozen = true;
    medB.m_frozen = true;

    std::vector<double> drive(N_NODES, 0.0);
    std::vector<double> empty_drive(N_NODES, 0.0);
    set_ens(drive, Ensemble::CUE_X, 0.9);

    double c1A = 0, c2A = 0, c1B = 0, c2B = 0, actA = 0, actB = 0;
    for (int t = 0; t < 6; ++t) {
        medA.step(t < 2 ? drive : empty_drive, false, false);
        medB.step(t < 2 ? drive : empty_drive, false, false);
        if (match_activity) {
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

    TransplantResult tr;
    tr.seed = med_settled.root;
    tr.c1_with_mA = c1A / 4.0;
    tr.c2_with_mA = c2A / 4.0;
    tr.c1_with_mB = c1B / 4.0;
    tr.c2_with_mB = c2B / 4.0;
    tr.flip_margin = (tr.c1_with_mA - tr.c2_with_mA) + (tr.c2_with_mB - tr.c1_with_mB);
    tr.mean_act_mA = actA / 6.0;
    tr.mean_act_mB = actB / 6.0;
    tr.mean_activity_diff = std::abs(tr.mean_act_mA - tr.mean_act_mB);
    tr.correct_sign = (tr.c1_with_mA > tr.c2_with_mA) && (tr.c2_with_mB > tr.c1_with_mB);
    tr.finite_audit = medA.finite_audit && medB.finite_audit;
    return tr;
}

SeedResult run_arm_from_base(const Medium& base, CompLaw claw, ModMode mmode, AdaptMode amode, const std::string& key, bool do_transplant) {
    // Paired fork: exact copy of base graph, weights, receptors, P_ctx, and RNG state
    Medium med = base;
    med.comp_law = claw;
    med.mod_mode = mmode;
    med.adapt_mode = amode;

    std::vector<double> drive(N_NODES, 0.0);
    std::vector<double> empty_drive(N_NODES, 0.0);

    double act_accum = 0.0;
    int act_steps = 0;
    double train_act_accum = 0.0;
    int train_act_steps = 0;

    auto tick = [&](const std::vector<double>& d, bool lw, bool lc, bool track_idle = false, bool is_train = false) {
        med.step(d, lw, lc, track_idle);
        double ma = med.mean_activity();
        act_accum += ma;
        act_steps++;
        if (is_train) {
            train_act_accum += ma;
            train_act_steps++;
        }
    };

    // Phase 1: Continuous Acquisition (48 interleaved blocks)
    for (int block = 0; block < 48; ++block) {
        auto run_ctxA = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.6);
            set_ens(drive, Ensemble::C1, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true, false, true);

            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXA_CUE, 0.5);
            set_ens(drive, Ensemble::A1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C1, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            for (int t = 0; t < 3; ++t) tick(empty_drive, false, false, false, true);
        };
        auto run_ctxB = [&]() {
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.9);
            set_ens(drive, Ensemble::CUE_X, 0.9);
            for (int t = 0; t < 3; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.6);
            set_ens(drive, Ensemble::C2, 0.95);
            for (int t = 0; t < 3; ++t) tick(drive, true, true, false, true);

            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::CTXB_CUE, 0.5);
            set_ens(drive, Ensemble::A2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::B2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            std::fill(drive.begin(), drive.end(), 0.0);
            set_ens(drive, Ensemble::C2, 0.9);
            for (int t = 0; t < 2; ++t) tick(drive, true, true, false, true);
            for (int t = 0; t < 3; ++t) tick(empty_drive, false, false, false, true);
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
    res.seed = base.root;
    res.arm_key = key;

    if (do_transplant) {
        Medium med_settled = med;
        for (int t = 0; t < 25; ++t) med_settled.step(empty_drive, false, false);
        res.has_transplant = true;
        res.tr_natural = run_transplant_probe(med_settled, false);
        res.tr_matched = run_transplant_probe(med_settled, true);
    }

    // Part A: Cued Context Retrieval
    for (int t = 0; t < 20; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CTXA_CUE, 0.85);
    for (int t = 0; t < 12; ++t) tick(drive, false, false);
    for (int t = 0; t < 4; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CUE_X, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    double c1A = 0.0, c2A = 0.0;
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false);
        c1A += med.ensemble_mean(Ensemble::C1);
        c2A += med.ensemble_mean(Ensemble::C2);
    }
    res.ctxA_margin = (c1A - c2A) / 4.0;

    for (int t = 0; t < 40; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CTXB_CUE, 0.85);
    for (int t = 0; t < 16; ++t) tick(drive, false, false);
    for (int t = 0; t < 4; ++t) tick(empty_drive, false, false);
    std::fill(drive.begin(), drive.end(), 0.0);
    set_ens(drive, Ensemble::CUE_X, 0.90);
    for (int t = 0; t < 2; ++t) tick(drive, false, false);
    double c1B = 0.0, c2B = 0.0;
    for (int t = 0; t < 4; ++t) {
        tick(empty_drive, false, false);
        c1B += med.ensemble_mean(Ensemble::C1);
        c2B += med.ensemble_mean(Ensemble::C2);
    }
    res.ctxB_margin = (c2B - c1B) / 4.0;
    res.both_pos = (res.ctxA_margin > 0.0 && res.ctxB_margin > 0.0);

    // Part B: Selective Stability-Plasticity / Regime Shift Protection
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

    for (int rep = 0; rep < 60; ++rep) {
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CTXA_CUE, 0.85);
        set_ens(drive, Ensemble::B1, 0.90);
        for (int t = 0; t < 2; ++t) tick(drive, true, true);
        std::fill(drive.begin(), drive.end(), 0.0);
        set_ens(drive, Ensemble::CTXA_CUE, 0.60);
        set_ens(drive, Ensemble::C1_NEW, 0.95);
        for (int t = 0; t < 3; ++t) tick(drive, true, true);
        for (int t = 0; t < 3; ++t) tick(empty_drive, false, false);
    }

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

    // Part C: Local Dormancy/Saturation Recovery & Legitimate Rest
    double rest_sum = 0.0;
    for (int t = 0; t < 60; ++t) {
        tick(empty_drive, false, false, true);
        rest_sum += med.mean_activity();
    }
    res.rest_mean_act = rest_sum / 60.0;

    int c1_s = ens_start(Ensemble::C1);
    for (int t = 0; t < 60; ++t) {
        for (int i = c1_s; i < c1_s + ENS_SIZE; ++i) {
            med.a[i] = 0.0;
            med.a_bar[i] *= 0.85;
        }
        tick(empty_drive, false, false);
    }
    double dorm_sum = 0.0;
    for (int t = 0; t < 15; ++t) {
        tick(empty_drive, false, false);
        dorm_sum += med.ensemble_mean(Ensemble::C1);
    }
    res.dorm_recovery = dorm_sum / 15.0;

    int c2_s = ens_start(Ensemble::C2);
    for (int i = c2_s; i < c2_s + ENS_SIZE; ++i) med.a[i] = 1.0;
    for (int t = 0; t < 20; ++t) tick(empty_drive, false, false);
    res.sat_recovery = 1.0 - med.ensemble_mean(Ensemble::C2);

    res.mean_train_act = train_act_accum / std::max(1, train_act_steps);
    res.mean_activity = act_accum / std::max(1, act_steps);
    res.idle_sw = med.sensory_writes;
    res.kwta_max_kept = med.kwta_max_kept;
    res.finite_audit = med.finite_audit;
    return res;
}

struct ArmSpec {
    std::string key;
    CompLaw claw;
    ModMode mmode;
    AdaptMode amode;
    bool do_transplant;
};

} // namespace

int main(int argc, char** argv) {
    std::vector<uint64_t> roots = {17301, 17302, 17303, 17304};
    std::string out_path = "runs/so07_e3_comp_mod_disc.json";
    std::string commit_sha_arg = "";
    CompLaw factor_law = CompLaw::LEAKY_SOFT_KWTA;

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
        } else if (arg == "--commit-sha" && i + 1 < argc) {
            commit_sha_arg = argv[++i];
        } else if (arg == "--factor-law" && i + 1 < argc) {
            std::string fl = argv[++i];
            if (fl == "SOFT_DIVISIVE") factor_law = CompLaw::SOFT_DIVISIVE;
            else if (fl == "LOCAL_COLUMN_SOFTMAX") factor_law = CompLaw::LOCAL_COLUMN_SOFTMAX;
            else if (fl == "LEAKY_SOFT_KWTA") factor_law = CompLaw::LEAKY_SOFT_KWTA;
            else if (fl == "HARD_GLOBAL_KWTA") factor_law = CompLaw::HARD_GLOBAL_KWTA;
        }
    }

    std::string commit_sha = commit_sha_arg.empty() ? get_commit_sha() : commit_sha_arg;
    auto t0 = std::chrono::steady_clock::now();

    // Build 18 paired-fork arms:
    // 4 Competition Laws x 3 ModModes (12 arms) + 3 Factoring P_ctx vs Receptors arms on BOTH SOFT_DIVISIVE and LEAKY_SOFT_KWTA
    std::vector<ArmSpec> specs;
    for (int c = 0; c < static_cast<int>(CompLaw::COUNT); ++c) {
        CompLaw claw = static_cast<CompLaw>(c);
        for (int m = 0; m < static_cast<int>(ModMode::COUNT); ++m) {
            ModMode mm = static_cast<ModMode>(m);
            std::string key = std::string(comp_name(claw)) + "__" + mod_name(mm);
            specs.push_back({key, claw, mm, AdaptMode::BOTH_LEARNED, mm == ModMode::DYNAMIC_MOD});
        }
    }
    for (CompLaw fl : {CompLaw::SOFT_DIVISIVE, CompLaw::LEAKY_SOFT_KWTA}) {
        specs.push_back({std::string(comp_name(fl)) + "__FIXED_RECEPTORS_LEARNED_PCTX",
                         fl, ModMode::DYNAMIC_MOD, AdaptMode::FIXED_RECEPTORS_LEARNED_PCTX, false});
        specs.push_back({std::string(comp_name(fl)) + "__LEARNED_RECEPTORS_FIXED_PCTX",
                         fl, ModMode::DYNAMIC_MOD, AdaptMode::LEARNED_RECEPTORS_FIXED_PCTX, false});
        specs.push_back({std::string(comp_name(fl)) + "__BOTH_FIXED",
                         fl, ModMode::DYNAMIC_MOD, AdaptMode::BOTH_FIXED, false});
    }

    // Pre-build one base Medium per root so every arm starts from the EXACT SAME graph, weights, and RNG
    std::vector<Medium> bases;
    bases.reserve(roots.size());
    for (uint64_t r : roots) bases.emplace_back(r);

    const size_t n_roots = roots.size();
    const size_t n_arms = specs.size();
    std::vector<SeedResult> flat_results(n_roots * n_arms);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < n_roots * n_arms; ++idx) {
        size_t s_idx = idx / n_arms;
        size_t a_idx = idx % n_arms;
        const ArmSpec& sp = specs[a_idx];
        flat_results[idx] = run_arm_from_base(bases[s_idx], sp.claw, sp.mmode, sp.amode, sp.key, sp.do_transplant);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::printf("EXP-0012 SO-07 E3-A Matched-Graph CompMod Lab (N=%d, seeds=%zu, arms=%zu, wall=%.2fs, sha=%s)\n",
                N_NODES, n_roots, n_arms, wall_s, commit_sha.c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"substrate\": \"SO07_E3_COMP_MOD\",\n"
       << "  \"n_nodes\": " << N_NODES << ",\n"
       << "  \"d_mod\": " << D_MOD << ",\n"
       << "  \"k_wta\": " << K_WTA << ",\n"
       << "  \"factor_law\": \"" << comp_name(factor_law) << "\",\n"
       << "  \"commit_sha\": \"" << commit_sha << "\",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"roots\": [";
    for (size_t i = 0; i < n_roots; ++i) {
        if (i > 0) js << ", ";
        js << roots[i];
    }
    js << "],\n  \"arms\": {\n";

    std::vector<std::string> tr_jsons;

    for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
        double mcA = 0, mcB = 0, ms2r = 0, ms2a = 0, mdorm = 0, msat = 0, mrest = 0, mtrain = 0, mact = 0;
        uint64_t msw = 0;
        int both_pos_cnt = 0;
        int max_kept = 0;
        bool fin = true;

        for (size_t s_idx = 0; s_idx < n_roots; ++s_idx) {
            const auto& r = flat_results[s_idx * n_arms + a_idx];
            mcA += r.ctxA_margin; mcB += r.ctxB_margin;
            if (r.both_pos) both_pos_cnt++;
            ms2r += r.s2_rev_cutb; ms2a += r.s2_a2c2;
            mdorm += r.dorm_recovery; msat += r.sat_recovery;
            mrest += r.rest_mean_act; mtrain += r.mean_train_act; mact += r.mean_activity;
            msw += r.idle_sw;
            if (r.kwta_max_kept > max_kept) max_kept = r.kwta_max_kept;
            fin &= r.finite_audit;
        }
        double n = static_cast<double>(n_roots);
        mcA /= n; mcB /= n; ms2r /= n; ms2a /= n; mdorm /= n; msat /= n; mrest /= n; mtrain /= n; mact /= n;

        std::printf("  %-44s | ctxA=%.4f ctxB=%.4f pos=%d/%zu | s2_rev=%.4f s2_a2c2=%.4f | train_act=%.4f rest=%.4f | sw=%llu kept=%d fin=%d\n",
                    specs[a_idx].key.c_str(), mcA, mcB, both_pos_cnt, n_roots, ms2r, ms2a, mtrain, mrest,
                    static_cast<unsigned long long>(msw), max_kept, fin ? 1 : 0);

        if (a_idx > 0) js << ",\n";
        js << "    \"" << specs[a_idx].key << "\": {"
           << "\"ctxA_margin\": " << mcA << ", \"ctxB_margin\": " << mcB
           << ", \"both_pos_roots\": " << both_pos_cnt
           << ", \"s2_rev_cutb\": " << ms2r << ", \"s2_a2c2\": " << ms2a
           << ", \"dorm_recovery\": " << mdorm << ", \"sat_recovery\": " << msat
           << ", \"rest_mean_act\": " << mrest << ", \"mean_train_act\": " << mtrain
           << ", \"mean_activity\": " << mact
           << ", \"idle_sw\": " << msw << ", \"kwta_max_kept\": " << max_kept
           << ", \"finite_audit\": " << (fin ? "true" : "false")
           << ", \"per_seed\": [";
        for (size_t s_idx = 0; s_idx < n_roots; ++s_idx) {
            const auto& r = flat_results[s_idx * n_arms + a_idx];
            if (s_idx > 0) js << ",";
            js << "{\"seed\":" << r.seed
               << ",\"ctxA_margin\":" << r.ctxA_margin << ",\"ctxB_margin\":" << r.ctxB_margin
               << ",\"both_pos\":" << (r.both_pos ? "true" : "false")
               << ",\"s2_rev_cutb\":" << r.s2_rev_cutb << ",\"s2_a2c2\":" << r.s2_a2c2
               << ",\"dorm_recovery\":" << r.dorm_recovery << ",\"sat_recovery\":" << r.sat_recovery
               << ",\"rest_mean_act\":" << r.rest_mean_act << ",\"mean_train_act\":" << r.mean_train_act
               << ",\"mean_activity\":" << r.mean_activity
               << ",\"idle_sw\":" << r.idle_sw << ",\"kwta_max_kept\":" << r.kwta_max_kept
               << ",\"finite_audit\":" << (r.finite_audit ? "true" : "false") << "}";
        }
        js << "]}";

        if (specs[a_idx].do_transplant) {
            auto format_tr = [&](bool matched) {
                double m_flip = 0, m_diff = 0, m_actA = 0, m_actB = 0;
                int corr_cnt = 0;
                bool tfin = true;
                for (size_t s_idx = 0; s_idx < n_roots; ++s_idx) {
                    const auto& tr = matched ? flat_results[s_idx * n_arms + a_idx].tr_matched
                                             : flat_results[s_idx * n_arms + a_idx].tr_natural;
                    m_flip += tr.flip_margin;
                    m_diff += tr.mean_activity_diff;
                    m_actA += tr.mean_act_mA;
                    m_actB += tr.mean_act_mB;
                    if (tr.correct_sign) corr_cnt++;
                    tfin &= tr.finite_audit;
                }
                m_flip /= n; m_diff /= n; m_actA /= n; m_actB /= n;
                const char* cname = comp_name(specs[a_idx].claw);
                std::printf("    TRANSPLANT_%-7s %-24s | flip=%.4f corr=%d/%zu | actA=%.4f actB=%.4f (diff=%.5f) | fin=%d\n",
                            matched ? "MATCHED" : "NATURAL", cname, m_flip, corr_cnt, n_roots, m_actA, m_actB, m_diff, tfin ? 1 : 0);

                std::ostringstream tjs;
                tjs << std::fixed << std::setprecision(6);
                tjs << "    \"" << cname << "_" << (matched ? "MATCHED" : "NATURAL") << "\": {"
                    << "\"comp_law\": \"" << cname << "\", \"matched\": " << (matched ? "true" : "false")
                    << ", \"flip_margin\": " << m_flip << ", \"both_correct_sign_roots\": " << corr_cnt
                    << ", \"mean_act_mA\": " << m_actA << ", \"mean_act_mB\": " << m_actB
                    << ", \"mean_activity_diff\": " << m_diff << ", \"finite_audit\": " << (tfin ? "true" : "false")
                    << ", \"per_seed\": [";
                for (size_t s_idx = 0; s_idx < n_roots; ++s_idx) {
                    const auto& tr = matched ? flat_results[s_idx * n_arms + a_idx].tr_matched
                                             : flat_results[s_idx * n_arms + a_idx].tr_natural;
                    if (s_idx > 0) tjs << ",";
                    tjs << "{\"seed\":" << tr.seed
                        << ",\"c1_with_mA\":" << tr.c1_with_mA << ",\"c2_with_mA\":" << tr.c2_with_mA
                        << ",\"c1_with_mB\":" << tr.c1_with_mB << ",\"c2_with_mB\":" << tr.c2_with_mB
                        << ",\"flip_margin\":" << tr.flip_margin
                        << ",\"mean_activity_diff\":" << tr.mean_activity_diff
                        << ",\"correct_sign\":" << (tr.correct_sign ? "true" : "false")
                        << ",\"finite_audit\":" << (tr.finite_audit ? "true" : "false") << "}";
                }
                tjs << "]}";
                tr_jsons.push_back(tjs.str());
            };
            format_tr(false);
            format_tr(true);
        }
    }

    js << "\n  },\n  \"CONTEXT_TRANSPLANT\": {\n";
    for (size_t i = 0; i < tr_jsons.size(); ++i) {
        if (i > 0) js << ",\n";
        js << tr_jsons[i];
    }
    js << "\n  }\n}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to write " << out_path << "\n";
        return 1;
    }
    ofs << js.str();
    std::printf("Wrote %s\n", out_path.c_str());
    return 0;
}
